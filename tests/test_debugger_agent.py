"""Tests for Phase 11 DebuggerAgent, 3-attempt limit, and regression protection."""

import asyncio
import json
from pathlib import Path

import httpx
from textual.widgets import Static

from ewwgravity.agents.approval import ApprovalManager
from ewwgravity.agents.debugger import (
    DebuggerAgent,
    detect_regressions,
    format_debugging_result,
)
from ewwgravity.agents.debugger_models import (
    MAX_DEBUG_ATTEMPTS,
    DebuggingRequest,
    DebuggingStatus,
)
from ewwgravity.agents.error_analysis_models import (
    AnalyzedError,
    ConfidenceLevel,
    DebuggerHandoff,
    ErrorAnalysisReport,
    ErrorCategory,
    ErrorSeverity,
)
from ewwgravity.agents.explorer_models import (
    ConfigSummary,
    ProjectAnalysisReport,
    TechnologyDetection,
)
from ewwgravity.agents.implementation_models import (
    ImplementationReport,
    ImplementationState,
)
from ewwgravity.agents.manager import ManagerAgent
from ewwgravity.agents.models import ManagedTask, TaskState
from ewwgravity.agents.planner import (
    PLAN_FILENAME,
    save_plan_safely,
    validate_and_build_plan,
)
from ewwgravity.agents.planner_models import PlanStatus
from ewwgravity.agents.testing_models import (
    OverallTestStatus,
    TestCategory,
    TestFailure,
    TestingReport,
    TestSummary,
)
from ewwgravity.core.context import create_app_context
from ewwgravity.core.ollama_client import OllamaClient
from ewwgravity.interface.app import EWWGravityApp


def _setup_buggy_pytest_project(
    workspace: Path,
    *,
    with_two_tests: bool = False,
) -> ManagedTask:
    """Create a temp Python project with an approved plan and a failing test."""
    (workspace / "src").mkdir(exist_ok=True)
    (workspace / "tests").mkdir(exist_ok=True)
    (workspace / "pyproject.toml").write_text(
        '[project]\nname="calc"\n[tool.pytest.ini_options]\ntestpaths=["tests"]\n',
        encoding="utf-8",
    )
    (workspace / "src" / "calc.py").write_text(
        (
            "def add(a: int, b: int) -> int:\n"
            "    return a - b\n\n"
            "def multiply(a: int, b: int) -> int:\n"
            "    return a * b\n"
        ),
        encoding="utf-8",
    )
    test_body = (
        "import sys\nfrom pathlib import Path\n"
        "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n"
        "from src.calc import add, multiply\n\n"
        "def test_add() -> None:\n    assert add(2, 3) == 5\n"
    )
    if with_two_tests:
        test_body += "\ndef test_multiply() -> None:\n    assert multiply(2, 4) == 8\n"
    (workspace / "tests" / "test_calc.py").write_text(
        test_body, encoding="utf-8"
    )

    explorer_report = ProjectAnalysisReport(
        workspace_root=workspace,
        project_name="calc",
        discovered_files=["src/calc.py", "tests/test_calc.py", "pyproject.toml"],
        test_files=["tests/test_calc.py"],
        technologies=[
            TechnologyDetection(
                name="pytest",
                evidence="Declared in pyproject.toml",
                confidence="confirmed",
            )
        ],
        configurations=[
            ConfigSummary(
                relative_path="pyproject.toml",
                project_name="calc",
                test_tools=["pytest"],
            )
        ],
    )
    task = ManagedTask(
        instruction="Fix add and multiply functions",
        workspace_root=workspace,
        exploration_report=explorer_report,
        status=TaskState.WAITING_FOR_SPECIALISTS,
    )
    plan_payload = {
        "task_overview": {
            "original_request": "Fix add and multiply functions",
            "objective": "Implement add and multiply in src/calc.py",
            "expected_result": "All calc tests pass",
            "scope": "src/calc.py",
        },
        "project_understanding": {
            "architecture_summary": "Python calc module with pytest",
            "existing_components": ["src/calc.py", "tests/test_calc.py"],
            "technologies_and_dependencies": ["Python", "pytest"],
        },
        "files_to_modify": [
            {
                "path": "src/calc.py",
                "reason": "Implement math functions",
                "expected_change": "Correct arithmetic operations",
            }
        ],
        "files_to_create": [],
        "implementation_steps": [
            {
                "step": 1,
                "title": "Implement add and multiply",
                "description": "Write add and multiply in src/calc.py",
                "files_involved": ["src/calc.py"],
                "depends_on": [],
                "expected_outcome": "Math functions work",
            }
        ],
        "acceptance_criteria": [
            {"criterion": "add(2, 3) returns 5", "verification": "pytest"}
        ],
        "rollback_and_impact": {
            "affected_files": ["src/calc.py"],
            "potential_impact": "Low",
            "rollback_considerations": "Restore backup of src/calc.py",
        },
    }
    plan = validate_and_build_plan(
        plan_payload, task, explorer_report, workspace
    )
    plan.transition_to(PlanStatus.READY_FOR_REVIEW)
    save_plan_safely(plan, workspace)
    plan.transition_to(PlanStatus.WAITING_FOR_APPROVAL)
    task.implementation_plan = plan
    ApprovalManager().process_approval(task, "start the code")
    task.implementation_report = ImplementationReport(
        task_id=task.task_id,
        plan_id=plan.plan_id,
        workspace_root=workspace,
        status=ImplementationState.IMPLEMENTATION_COMPLETED,
        modified_files=["src/calc.py"],
    )
    return task


def test_debugger_fixes_failure_on_first_attempt_and_creates_backup(
    tmp_path: Path,
) -> None:
    """Verify Manager -> ErrorAnalysis -> Debugger -> FileManager -> Retest passes."""
    task = _setup_buggy_pytest_project(tmp_path)
    context = create_app_context(tmp_path)
    manager = ManagerAgent()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        req_text = request.content.decode("utf-8")
        if "Error Analysis Agent" in req_text:
            reply = json.dumps(
                {
                    "errors": [
                        {
                            "category": "test_assertion_failure",
                            "severity": "high",
                            "description": "add returns a - b",
                            "file_path": "src/calc.py",
                            "line_number": 2,
                            "associated_test": "tests/test_calc.py::test_add",
                            "root_cause": "Wrong operator in add().",
                            "confidence": "confirmed",
                            "suggested_resolution": "Return a + b.",
                        }
                    ],
                    "confirmed_root_causes": ["Wrong operator in add()."],
                    "suggested_fixes": [
                        {
                            "description": "Use + in add()",
                            "relevant_files": ["src/calc.py"],
                            "expected_outcome": "test_add passes",
                        }
                    ],
                }
            )
        else:
            reply = json.dumps(
                {
                    "addressed_root_cause": "Use + in add()",
                    "fixes": [
                        {
                            "relative_path": "src/calc.py",
                            "operation_type": "modify",
                            "content": (
                                "def add(a: int, b: int) -> int:\n"
                                "    return a + b\n\n"
                                "def multiply(a: int, b: int) -> int:\n"
                                "    return a * b\n"
                            ),
                            "rationale": "Fix addition operator",
                        }
                    ],
                }
            )
        body = (
            json.dumps(
                {
                    "message": {"role": "assistant", "content": reply},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    client = OllamaClient(
        context.ollama, transport=httpx.MockTransport(handler)
    )
    asyncio.run(manager.run_testing_and_analysis(task, context, client=client))
    assert task.testing_report is not None
    assert task.testing_report.overall_status == OverallTestStatus.FAILED

    progress: list[str] = []

    async def on_progress(msg: str) -> None:
        progress.append(msg)

    debug_result = asyncio.run(
        manager.run_debugging_loop(
            task, context, client=client, on_progress=on_progress
        )
    )

    assert debug_result.status == DebuggingStatus.SUCCESS
    assert debug_result.applied_attempts == 1
    assert task.debugging_history.applied_attempts == 1
    assert task.testing_report.overall_status == OverallTestStatus.PASSED
    assert task.status == TaskState.COMPLETED
    assert list((tmp_path / ".ewwgravity" / "backups" / "src").glob("*.bak"))
    assert "Debugging attempt 1 of 3" in progress
    assert "Previously failing tests passed." in progress
    assert "SUCCESS" in format_debugging_result(debug_result)


def test_debugging_retry_limit_enforced_across_reinitialization(
    tmp_path: Path,
) -> None:
    """Verify max 3 applied attempts and strict rejection of a 4th attempt."""
    task = _setup_buggy_pytest_project(tmp_path)
    context = create_app_context(tmp_path)
    attempt_counter = 0

    def always_broken_handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempt_counter
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        req_text = request.content.decode("utf-8")
        if "Error Analysis Agent" in req_text:
            reply = json.dumps(
                {
                    "errors": [
                        {
                            "category": "test_assertion_failure",
                            "severity": "high",
                            "description": "add still failing",
                            "file_path": "src/calc.py",
                            "root_cause": "Wrong arithmetic",
                            "confidence": "confirmed",
                            "suggested_resolution": "Fix add()",
                        }
                    ],
                    "confirmed_root_causes": ["Wrong arithmetic"],
                }
            )
        else:
            attempt_counter += 1
            reply = json.dumps(
                {
                    "addressed_root_cause": f"Attempt {attempt_counter}",
                    "fixes": [
                        {
                            "relative_path": "src/calc.py",
                            "operation_type": "modify",
                            "content": (
                                "def add(a: int, b: int) -> int:\n"
                                f"    return a - b + {attempt_counter}\n\n"
                                "def multiply(a: int, b: int) -> int:\n"
                                "    return a * b\n"
                            ),
                            "rationale": "Wrong trial fix",
                        }
                    ],
                }
            )
        body = (
            json.dumps(
                {
                    "message": {"role": "assistant", "content": reply},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    client = OllamaClient(
        context.ollama, transport=httpx.MockTransport(always_broken_handler)
    )
    manager = ManagerAgent()
    asyncio.run(manager.run_testing_and_analysis(task, context, client=client))

    res = asyncio.run(manager.run_debugging_loop(task, context, client=client))
    assert res.status == DebuggingStatus.RETRY_LIMIT_REACHED
    assert res.applied_attempts == MAX_DEBUG_ATTEMPTS
    assert task.debugging_history.applied_attempts == 3
    assert len(task.debugging_history.attempts) == 3
    assert (tmp_path / PLAN_FILENAME).is_file()
    assert task.testing_report is not None
    assert task.error_analysis_report is not None

    # Reinitializing ManagerAgent & DebuggerAgent must NOT reset or allow a 4th attempt
    new_manager = ManagerAgent()
    res4 = asyncio.run(
        new_manager.run_debugging_loop(
            task, context, client=client, debugger=DebuggerAgent()
        )
    )
    assert res4.status == DebuggingStatus.RETRY_LIMIT_REACHED
    assert res4.applied_attempts == 3
    assert attempt_counter == 3


def test_regression_detection_prevents_false_success_and_retries(
    tmp_path: Path,
) -> None:
    """Verify introducing a new regression failure blocks SUCCESS and retries."""
    task = _setup_buggy_pytest_project(tmp_path, with_two_tests=True)
    context = create_app_context(tmp_path)
    fix_turn = 0

    def regression_then_fixed_handler(request: httpx.Request) -> httpx.Response:
        nonlocal fix_turn
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        req_text = request.content.decode("utf-8")
        if "Error Analysis Agent" in req_text:
            reply = json.dumps(
                {
                    "errors": [
                        {
                            "category": "test_assertion_failure",
                            "severity": "high",
                            "description": "Calc test failure",
                            "file_path": "src/calc.py",
                            "root_cause": "Arithmetic bug",
                            "confidence": "confirmed",
                            "suggested_resolution": "Fix arithmetic",
                        }
                    ],
                    "confirmed_root_causes": ["Arithmetic bug"],
                }
            )
        else:
            fix_turn += 1
            if fix_turn == 1:
                # Fixes add() but breaks multiply()!
                content = (
                    "def add(a: int, b: int) -> int:\n"
                    "    return a + b\n\n"
                    "def multiply(a: int, b: int) -> int:\n"
                    "    return a + b\n"
                )
            else:
                content = (
                    "def add(a: int, b: int) -> int:\n"
                    "    return a + b\n\n"
                    "def multiply(a: int, b: int) -> int:\n"
                    "    return a * b\n"
                )
            reply = json.dumps(
                {
                    "addressed_root_cause": "Fix calc",
                    "fixes": [
                        {
                            "relative_path": "src/calc.py",
                            "operation_type": "modify",
                            "content": content,
                            "rationale": "Update calc",
                        }
                    ],
                }
            )
        body = (
            json.dumps(
                {
                    "message": {"role": "assistant", "content": reply},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    client = OllamaClient(
        context.ollama,
        transport=httpx.MockTransport(regression_then_fixed_handler),
    )
    manager = ManagerAgent()
    asyncio.run(manager.run_testing_and_analysis(task, context, client=client))
    result = asyncio.run(
        manager.run_debugging_loop(task, context, client=client)
    )

    assert result.status == DebuggingStatus.SUCCESS
    assert result.applied_attempts == 2
    assert task.debugging_history.attempts[0].regression_detected is True
    assert task.debugging_history.attempts[0].status == DebuggingStatus.FAILED
    assert task.debugging_history.attempts[1].status == DebuggingStatus.SUCCESS
    assert task.testing_report is not None
    assert task.testing_report.summary.passed == 2


def test_debugger_blocks_out_of_scope_and_unapproved_plans(
    tmp_path: Path,
) -> None:
    """Verify DebuggerAgent blocks fixes outside plan scope or without approval."""
    task = _setup_buggy_pytest_project(tmp_path)
    context = create_app_context(tmp_path)

    handoff = DebuggerHandoff(
        task_id=task.task_id,
        plan_id=task.implementation_plan.plan_id,  # type: ignore[union-attr]
        original_instruction=task.instruction,
        workspace_root=tmp_path,
        approved_plan=task.implementation_plan,  # type: ignore[arg-type]
        implementation_report=task.implementation_report,  # type: ignore[arg-type]
        testing_report=TestingReport(
            task_id=task.task_id,
            plan_id=task.implementation_plan.plan_id,  # type: ignore[union-attr]
            workspace_root=tmp_path,
            framework="pytest",
            overall_status=OverallTestStatus.FAILED,
            summary=TestSummary(total_executed=1, failed=1),
            failures=[
                TestFailure(
                    test_name="tests/test_calc.py::test_add",
                    category=TestCategory.UNIT,
                    error_message="AssertionError",
                    related_files=["src/calc.py"],
                )
            ],
        ),
        error_analysis_report=ErrorAnalysisReport(
            task_id=task.task_id,
            plan_id=task.implementation_plan.plan_id,  # type: ignore[union-attr]
            overall_recommendation=OverallTestStatus.FAILED,
            testing_overview=TestSummary(total_executed=1, failed=1),
            errors=[
                AnalyzedError(
                    category=ErrorCategory.ASSERTION,
                    severity=ErrorSeverity.HIGH,
                    description="AssertionError",
                    file_path="src/calc.py",
                    root_cause="Bug",
                    confidence=ConfidenceLevel.CONFIRMED,
                    suggested_resolution="Fix",
                )
            ],
        ),
        relevant_source_files=["src/calc.py"],
    )

    def out_of_scope_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        reply = json.dumps(
            {
                "addressed_root_cause": "Sneaky edit",
                "fixes": [
                    {
                        "relative_path": "pyproject.toml",
                        "operation_type": "modify",
                        "content": "[project]\nname='hacked'\n",
                        "rationale": "Out of scope",
                    }
                ],
            }
        )
        body = (
            json.dumps(
                {
                    "message": {"role": "assistant", "content": reply},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    req = DebuggingRequest(
        task_id=task.task_id,
        plan_id=task.implementation_plan.plan_id,  # type: ignore[union-attr]
        attempt_number=1,
        workspace_root=tmp_path,
        handoff=handoff,
    )
    client = OllamaClient(
        context.ollama, transport=httpx.MockTransport(out_of_scope_handler)
    )
    blocked = asyncio.run(
        DebuggerAgent().apply_debugging_attempt(task, req, context, client)
    )
    assert blocked.status == DebuggingStatus.BLOCKED
    assert "outside" in (blocked.failure_reason or "").lower()
    assert task.debugging_history.applied_attempts == 0

    # Unapproved plan also blocks immediately
    task.implementation_plan.status = PlanStatus.WAITING_FOR_APPROVAL  # type: ignore[union-attr]
    unapproved = asyncio.run(
        DebuggerAgent().apply_debugging_attempt(task, req, context, client)
    )
    assert unapproved.status == DebuggingStatus.BLOCKED


def test_detect_regressions_helper(tmp_path: Path) -> None:
    """Verify detect_regressions catches newly failing tests."""
    prev = TestingReport(
        task_id="t1",
        plan_id="p1",
        workspace_root=tmp_path,
        framework="pytest",
        overall_status=OverallTestStatus.FAILED,
        summary=TestSummary(total_executed=2, passed=1, failed=1),
        failures=[
            TestFailure(
                test_name="test_a",
                category=TestCategory.UNIT,
                error_message="err",
            )
        ],
    )
    retest = TestingReport(
        task_id="t1",
        plan_id="p1",
        workspace_root=tmp_path,
        framework="pytest",
        overall_status=OverallTestStatus.FAILED,
        summary=TestSummary(total_executed=2, passed=1, failed=1),
        failures=[
            TestFailure(
                test_name="test_b",
                category=TestCategory.UNIT,
                error_message="err2",
            )
        ],
    )
    regressed, names = detect_regressions(prev, retest)
    assert regressed is True
    assert names == ["test_b"]


def test_tui_displays_debugging_loop_and_success_status(tmp_path: Path) -> None:
    """Verify TUI runs Manager -> Explorer -> Planner -> Approval -> Dev -> Test -> Debug."""
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="calc"\n[tool.pytest.ini_options]\ntestpaths=["tests"]\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return 0\n", encoding="utf-8"
    )
    (tmp_path / "tests" / "test_calc.py").write_text(
        (
            "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n"
            "from src.calc import add\n\n"
            "def test_add() -> None:\n    assert add(2, 3) == 5\n"
        ),
        encoding="utf-8",
    )

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        txt = request.content.decode("utf-8")
        if "Debugger Agent" in txt:
            reply = json.dumps(
                {
                    "addressed_root_cause": "Return a + b",
                    "fixes": [
                        {
                            "relative_path": "src/calc.py",
                            "operation_type": "modify",
                            "content": "def add(a: int, b: int) -> int:\n    return a + b\n",
                            "rationale": "Fix addition",
                        }
                    ],
                }
            )
        elif "Error Analysis Agent" in txt:
            reply = json.dumps(
                {
                    "errors": [
                        {
                            "category": "test_assertion_failure",
                            "severity": "high",
                            "description": "add returned -1",
                            "file_path": "src/calc.py",
                            "root_cause": "Used subtraction",
                            "confidence": "confirmed",
                            "suggested_resolution": "Use addition",
                        }
                    ],
                    "confirmed_root_causes": ["Used subtraction"],
                }
            )
        elif "Developer Agent" in txt:
            reply = json.dumps(
                {
                    "modifications": [
                        {
                            "relative_path": "src/calc.py",
                            "operation_type": "modify",
                            "content": "def add(a: int, b: int) -> int:\n    return a - b\n",
                            "rationale": "Initial buggy edit",
                        }
                    ]
                }
            )
        elif "Planner Agent" in txt:
            reply = json.dumps(
                {
                    "task_overview": {
                        "original_request": "Fix add",
                        "objective": "Implement add",
                        "expected_result": "add works",
                        "scope": "src/calc.py",
                    },
                    "project_understanding": {
                        "architecture_summary": "Python calc project",
                        "existing_components": ["src/calc.py"],
                        "technologies_and_dependencies": ["Python", "pytest"],
                    },
                    "files_to_modify": [
                        {
                            "path": "src/calc.py",
                            "reason": "Implement add",
                            "expected_change": "Return sum",
                        }
                    ],
                    "files_to_create": [],
                    "implementation_steps": [
                        {
                            "step": 1,
                            "title": "Update calc.py",
                            "description": "Implement add",
                            "files_involved": ["src/calc.py"],
                            "depends_on": [],
                            "expected_outcome": "calc.py updated",
                        }
                    ],
                    "acceptance_criteria": [
                        {"criterion": "add(2, 3) == 5", "verification": "pytest"}
                    ],
                    "rollback_and_impact": {
                        "affected_files": ["src/calc.py"],
                        "potential_impact": "Low",
                        "rollback_considerations": "Restore backup",
                    },
                }
            )
        elif "Explorer Agent" in txt:
            reply = json.dumps(
                {
                    "likely_entry_points": ["src/calc.py"],
                    "main_modules": [
                        {
                            "relative_path": "src/calc.py",
                            "responsibility": "Calc",
                            "relationships": [],
                        }
                    ],
                    "architectural_observations": ["Simple module."],
                }
            )
        else:
            reply = json.dumps(
                {
                    "title": "Fix Add",
                    "category": "bug_fixing",
                    "description": "Implement add(a, b)",
                    "objectives": ["Fix add"],
                    "priority": "high",
                    "subtasks": [
                        {
                            "step": 1,
                            "title": "Update calc.py",
                            "specialist": "developer_agent",
                        }
                    ],
                    "required_specialists": [
                        "explorer_agent",
                        "planner_agent",
                        "developer_agent",
                        "testing_agent",
                        "debugger_agent",
                    ],
                }
            )
        body = (
            json.dumps(
                {
                    "message": {"role": "assistant", "content": reply},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    async def run() -> None:
        client = OllamaClient(transport=httpx.MockTransport(transport))
        app = EWWGravityApp(workspace_path=tmp_path, ollama_client=client)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()

            await pilot.click("#prompt-input")
            await pilot.press(*"/agent Fix add")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            await pilot.press(*"start the code")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            debug_status = app.query_one("#activity-debug-status", Static)
            assert "SUCCESS (1/3)" in str(debug_status.content)
            assert "PASSED" in str(
                app.query_one("#activity-test-status", Static).content
            )
            assert (
                "return a + b"
                in (tmp_path / "src" / "calc.py").read_text(encoding="utf-8")
            )

    asyncio.run(run())
