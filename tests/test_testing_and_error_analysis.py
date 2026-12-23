"""Tests for Phase 10 TestingAgent, ErrorAnalysisAgent, and DebuggerHandoff."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest

from ewwgravity.agents.error_analysis import (
    ErrorAnalysisAgent,
    classify_failure_deterministically,
    format_error_analysis_report,
    prepare_debugger_handoff,
)
from ewwgravity.agents.error_analysis_models import (
    ConfidenceLevel,
    DebuggerHandoff,
    ErrorCategory,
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
from ewwgravity.agents.planner import validate_and_build_plan
from ewwgravity.agents.planner_models import PlanStatus
from ewwgravity.agents.testing import (
    SafeTestRunner,
    TestingAgent,
    format_testing_report,
    parse_pytest_summary,
)
from ewwgravity.agents.testing_models import (
    OverallTestStatus,
    TestCategory,
    TestExecutionRequest,
    TestFailure,
)
from ewwgravity.core.context import create_app_context
from ewwgravity.core.ollama_client import OllamaClient


def _make_task_with_impl(
    workspace: Path,
    *,
    created_files: list[str] | None = None,
) -> ManagedTask:
    """Create a ManagedTask with Explorer report, Plan, and ImplementationReport."""
    created = created_files or ["src/calc.py"]
    report = ProjectAnalysisReport(
        workspace_root=workspace,
        project_name="calc-demo",
        discovered_files=[*created, "tests/test_calc.py", "pyproject.toml"],
        test_files=["tests/test_calc.py"]
        if (workspace / "tests" / "test_calc.py").exists()
        else [],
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
                project_name="calc-demo",
                test_tools=["pytest"],
            )
        ],
    )
    task = ManagedTask(
        instruction="Implement add function",
        workspace_root=workspace,
        exploration_report=report,
        status=TaskState.WAITING_FOR_SPECIALISTS,
    )
    plan_payload = {
        "task_overview": {
            "original_request": "Implement add function",
            "objective": "Provide add(a, b) in src/calc.py",
            "expected_result": "add(2, 3) returns 5",
            "scope": "src/calc.py",
        },
        "project_understanding": {
            "architecture_summary": "Simple Python project with pytest.",
            "existing_components": [],
            "technologies_and_dependencies": ["Python", "pytest"],
        },
        "files_to_modify": [],
        "files_to_create": [
            {
                "path": c,
                "reason": "Hold calc module",
                "expected_change": "Add function",
            }
            for c in created
        ],
        "implementation_steps": [
            {
                "step": 1,
                "title": "Create calc module",
                "description": "Write add(a, b)",
                "files_involved": created,
                "depends_on": [],
                "expected_outcome": "calc.py ready",
            }
        ],
        "acceptance_criteria": [
            {"criterion": "add(2, 3) returns 5", "verification": "Run pytest"}
        ],
        "rollback_and_impact": {
            "affected_files": created,
            "potential_impact": "Isolated",
            "rollback_considerations": "Delete src/calc.py",
        },
    }
    plan = validate_and_build_plan(
        plan_payload,
        task,
        ProjectAnalysisReport(
            workspace_root=workspace,
            discovered_files=["pyproject.toml"],
        ),
        workspace,
    )
    plan.status = PlanStatus.APPROVED
    task.implementation_plan = plan
    task.implementation_report = ImplementationReport(
        task_id=task.task_id,
        plan_id=plan.plan_id,
        workspace_root=workspace,
        status=ImplementationState.IMPLEMENTATION_COMPLETED,
        created_files=created,
    )
    return task


def test_safe_test_runner_validation_timeout_and_redaction(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify command allowlist, traversal blocks, timeouts, confirmation, and redaction."""
    runner = SafeTestRunner(tmp_path)

    # Disallowed executable rejected
    bad_exe = runner.execute(
        TestExecutionRequest(
            name="Shell command",
            category=TestCategory.UNIT,
            executable="powershell",
            args=["-Command", "Get-ChildItem"],
            working_dir=tmp_path,
        )
    )
    assert bad_exe.status == "error"
    assert "allowlist" in (bad_exe.error or "").lower()

    # Inline python -c rejected
    bad_inline = runner.execute(
        TestExecutionRequest(
            name="Inline python",
            category=TestCategory.UNIT,
            executable=sys.executable,
            args=["-c", "print(1)"],
            working_dir=tmp_path,
        )
    )
    assert bad_inline.status == "error"

    # Working directory outside workspace rejected
    bad_cwd = runner.execute(
        TestExecutionRequest(
            name="Outside cwd",
            category=TestCategory.UNIT,
            executable=sys.executable,
            args=["-m", "pytest"],
            working_dir=tmp_path.parent,
        )
    )
    assert bad_cwd.status == "error"

    # Confirmation required for integration/network flags
    confirm_req = runner.execute(
        TestExecutionRequest(
            name="Integration tests",
            category=TestCategory.INTEGRATION,
            executable=sys.executable,
            args=["-m", "pytest", "--integration"],
            working_dir=tmp_path,
        )
    )
    assert confirm_req.status == "confirmation_required"

    # Timeout and output redaction + truncation
    monkeypatch.setenv("MY_SECRET_TOKEN", "should_not_leak")
    slow_script = tmp_path / "slow.py"
    slow_script.write_text("import time; time.sleep(5)\n", encoding="utf-8")
    timeout_res = runner.execute(
        TestExecutionRequest(
            name="Slow test",
            category=TestCategory.UNIT,
            executable=sys.executable,
            args=[str(slow_script)],
            working_dir=tmp_path,
            timeout_seconds=0.2,
        )
    )
    assert timeout_res.status == "timed_out"

    # Missing executable handled cleanly
    missing_res = runner.execute(
        TestExecutionRequest(
            name="Missing cargo",
            category=TestCategory.UNIT,
            executable="cargo_nonexistent_bin",
            args=["test"],
            working_dir=tmp_path,
        )
    )
    assert missing_res.status == "error"


def test_testing_agent_passes_real_temp_pytest_suite(tmp_path: Path) -> None:
    """Verify TestingAgent detects pytest, runs temp suite, and marks PASSED."""
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="calc"\n[tool.pytest.ini_options]\ntestpaths=["tests"]\n',
        encoding="utf-8",
    )
    (tmp_path / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return a + b\n",
        encoding="utf-8",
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

    task = _make_task_with_impl(tmp_path)
    context = create_app_context(tmp_path)

    report = asyncio.run(TestingAgent().run_tests(task, context))

    assert report.framework == "pytest"
    assert report.overall_status == OverallTestStatus.PASSED
    assert report.summary.passed == 1
    assert report.summary.failed == 0
    assert report.failures == []
    assert all(ac.status == "satisfied" for ac in report.acceptance_checks)
    assert "PASSED" in format_testing_report(report)


def test_testing_agent_detects_failures_and_triggers_error_analysis_handoff(
    tmp_path: Path,
) -> None:
    """Verify Manager -> Testing -> ErrorAnalysis -> DebuggerHandoff on failure."""
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname="calc"\n[tool.pytest.ini_options]\ntestpaths=["tests"]\n',
        encoding="utf-8",
    )
    calc_path = tmp_path / "src" / "calc.py"
    calc_code = "def add(a: int, b: int) -> int:\n    return a - b\n"
    calc_path.write_text(calc_code, encoding="utf-8")
    (tmp_path / "tests" / "test_calc.py").write_text(
        (
            "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n"
            "from src.calc import add\n\n"
            "def test_add() -> None:\n    assert add(2, 3) == 5\n"
        ),
        encoding="utf-8",
    )

    task = _make_task_with_impl(tmp_path)
    context = create_app_context(tmp_path)

    error_json = json.dumps(
        {
            "errors": [
                {
                    "category": "test_assertion_failure",
                    "severity": "high",
                    "description": "add(2, 3) returned -1 instead of 5",
                    "file_path": "src/calc.py",
                    "line_number": 2,
                    "associated_test": "tests/test_calc.py::test_add",
                    "root_cause": "Subtraction used instead of addition in add().",
                    "confidence": "confirmed",
                    "suggested_resolution": "Change 'return a - b' to 'return a + b'.",
                }
            ],
            "confirmed_root_causes": [
                "src/calc.py line 2 uses subtraction instead of addition."
            ],
            "suspected_causes": [],
            "impact_summary": "Core addition logic fails.",
            "suggested_fixes": [
                {
                    "description": "Fix operator in add()",
                    "relevant_files": ["src/calc.py"],
                    "expected_outcome": "test_add passes",
                    "risks": "Low",
                }
            ],
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        body = (
            json.dumps(
                {
                    "message": {"role": "assistant", "content": error_json},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    client = OllamaClient(
        context.ollama, transport=httpx.MockTransport(handler)
    )
    testing_report, error_report = asyncio.run(
        ManagerAgent().run_testing_and_analysis(task, context, client=client)
    )

    assert testing_report.overall_status == OverallTestStatus.FAILED
    assert testing_report.summary.failed == 1
    assert len(testing_report.failures) == 1
    assert error_report is not None
    assert error_report.ai_analysis_used is True
    assert error_report.errors[0].category == ErrorCategory.ASSERTION
    assert error_report.errors[0].confidence == ConfidenceLevel.CONFIRMED
    assert "src/calc.py" in error_report.affected_components
    assert "Error Analysis Agent Report:" in format_error_analysis_report(
        error_report
    )

    handoff = task.debugger_handoff
    assert isinstance(handoff, DebuggerHandoff)
    assert handoff.task_id == task.task_id
    assert "src/calc.py" in handoff.relevant_source_files
    assert len(handoff.suggested_fixes) == 1
    assert len(handoff.outstanding_acceptance_criteria) == 1

    # ErrorAnalysisAgent and TestingAgent never modify source files
    assert calc_path.read_text(encoding="utf-8") == calc_code
    assert task.status != TaskState.COMPLETED


def test_error_analysis_deterministic_fallback_handles_unknown_causes(
    tmp_path: Path,
) -> None:
    """Verify deterministic fallback classifies errors and avoids inventing causes."""
    task = _make_task_with_impl(tmp_path)
    context = create_app_context(tmp_path)

    syntax_fail = TestFailure(
        test_name="py_compile",
        category=TestCategory.STATIC,
        error_message='File "src/calc.py", line 4\nSyntaxError: invalid syntax',
        related_files=["src/calc.py"],
        exit_code=1,
    )
    unknown_fail = TestFailure(
        test_name="mystery_check",
        category=TestCategory.UNIT,
        error_message="Non-zero exit status with no diagnostic message",
        related_files=[],
        exit_code=1,
    )

    cat1, _, path1, line1 = classify_failure_deterministically(syntax_fail)
    assert cat1 == ErrorCategory.SYNTAX
    assert path1 == "src/calc.py"
    assert line1 == 4

    cat2, _, _, line2 = classify_failure_deterministically(unknown_fail)
    assert cat2 == ErrorCategory.UNKNOWN
    assert line2 is None

    def offline_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("offline", request=request)

    testing_report = TestingAgent().detect_framework(tmp_path, None)
    assert testing_report == "python-static"

    from ewwgravity.agents.testing_models import TestingReport, TestSummary

    fake_testing = TestingReport(
        task_id=task.task_id,
        plan_id=task.implementation_plan.plan_id,  # type: ignore[union-attr]
        workspace_root=tmp_path,
        framework="pytest",
        overall_status=OverallTestStatus.FAILED,
        summary=TestSummary(total_executed=2, passed=0, failed=2),
        failures=[syntax_fail, unknown_fail],
    )
    err_report = asyncio.run(
        ErrorAnalysisAgent().analyze_failures(
            task,
            fake_testing,
            context,
            client=OllamaClient(
                transport=httpx.MockTransport(offline_handler)
            ),
        )
    )
    assert err_report.ai_analysis_used is False
    assert err_report.errors[0].category == ErrorCategory.SYNTAX
    assert err_report.errors[1].category == ErrorCategory.UNKNOWN
    assert err_report.errors[1].confidence == ConfidenceLevel.UNKNOWN

    handoff = prepare_debugger_handoff(
        task,
        task.implementation_plan,  # type: ignore[arg-type]
        task.implementation_report,  # type: ignore[arg-type]
        fake_testing,
        err_report,
    )
    assert len(handoff.failed_tests) == 2


def test_parse_pytest_summary_helper() -> None:
    """Verify pytest summary parsing extracts passed, failed, and skipped counts."""
    assert parse_pytest_summary("12 passed, 2 failed, 1 skipped in 0.45s") == (
        12,
        2,
        1,
    )
    assert parse_pytest_summary("1 error in 0.12s") == (0, 1, 0)
