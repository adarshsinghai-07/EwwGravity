"""Phase 12 end-to-end integration, persistence, cleanup, and safety tests."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from textual.widgets import Static

from ewwgravity.agents.manager import ManagerAgent
from ewwgravity.agents.models import FinalReviewStatus, TaskState
from ewwgravity.agents.planner import PLAN_FILENAME
from ewwgravity.agents.planner_models import PlanStatus
from ewwgravity.core.context import create_app_context
from ewwgravity.core.modes import ModeManager
from ewwgravity.core.ollama_client import OllamaClient
from ewwgravity.core.session import OperatingMode, SessionManager
from ewwgravity.database.storage import WorkflowStorage
from ewwgravity.interface.app import EWWGravityApp


def _setup_workspace(root: Path) -> None:
    """Create a minimal Python + pytest workspace inside a temp folder."""
    (root / "src").mkdir(exist_ok=True)
    (root / "tests").mkdir(exist_ok=True)
    (root / "pyproject.toml").write_text(
        '[project]\nname="app"\n[tool.pytest.ini_options]\ntestpaths=["tests"]\n',
        encoding="utf-8",
    )
    (root / "src" / "calc.py").write_text(
        "def add(a: int, b: int) -> int:\n    return 0\n",
        encoding="utf-8",
    )
    (root / "tests" / "test_calc.py").write_text(
        (
            "import sys\nfrom pathlib import Path\n"
            "sys.path.insert(0, str(Path(__file__).resolve().parent.parent))\n"
            "from src.calc import add\n\n"
            "def test_add() -> None:\n    assert add(2, 3) == 5\n"
        ),
        encoding="utf-8",
    )


def _full_pipeline_transport(request: httpx.Request) -> httpx.Response:
    """Mock Ollama responses across Manager, Explorer, Planner, Dev, Error, Debug."""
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
                        "rationale": "Fix add()",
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
                        "rationale": "Initial implementation",
                    }
                ]
            }
        )
    elif "Planner Agent" in txt:
        reply = json.dumps(
            {
                "task_overview": {
                    "original_request": "Implement add",
                    "objective": "Implement add(a, b)",
                    "expected_result": "add(2, 3) == 5",
                    "scope": "src/calc.py",
                },
                "project_understanding": {
                    "architecture_summary": "Python src/calc.py with pytest",
                    "existing_components": ["src/calc.py", "tests/test_calc.py"],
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
                        "title": "Implement add",
                        "description": "Return a + b in src/calc.py",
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
                        "responsibility": "Calculator",
                        "relationships": [],
                    }
                ],
                "architectural_observations": ["Simple Python module."],
            }
        )
    elif "read-only Chat Mode" in txt:
        reply = "Chat Mode response from local Qwen."
    else:
        reply = json.dumps(
            {
                "title": "Implement Add",
                "category": "bug_fixing",
                "description": "Implement add(a, b)",
                "objectives": ["Implement add"],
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
            {"message": {"role": "assistant", "content": reply}, "done": True}
        )
        + "\n"
    ).encode("utf-8")
    return httpx.Response(200, content=body)


def test_complete_end_to_end_workflow_final_review_and_safe_cleanup(
    tmp_path: Path,
) -> None:
    """Verify full workflow: Explorer->Planner->Approval->Dev->Test->Debug->Final->Cleanup."""
    _setup_workspace(tmp_path)

    async def run() -> None:
        client = OllamaClient(
            transport=httpx.MockTransport(_full_pipeline_transport)
        )
        app = EWWGravityApp(workspace_path=tmp_path, ollama_client=client)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()

            # Chat Mode works read-only first
            await pilot.click("#prompt-input")
            await pilot.press(*"/chat What does calc.py do?")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert app.context.mode == OperatingMode.CHAT

            # Switch to Agent Mode without restarting and run full workflow
            await pilot.press(*"/agent Implement add")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            plan_path = tmp_path / PLAN_FILENAME
            assert plan_path.is_file()
            task = app.session.managed_tasks[0]
            assert task.implementation_plan is not None
            assert task.implementation_plan.status == PlanStatus.WAITING_FOR_APPROVAL

            # Cleanup blocked before completion
            await pilot.press(*"/cleanup")
            await pilot.press("enter")
            await pilot.pause()
            assert plan_path.is_file()

            # Approve and execute Dev -> Test -> ErrorAnalysis -> Debug -> Retest -> Final Review
            await pilot.press(*"start the code")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            assert task.final_report is not None
            assert task.final_report.status == FinalReviewStatus.SUCCESS
            assert task.final_report.plan_cleanup_eligible is True
            assert task.status == TaskState.COMPLETED
            assert "SUCCESS" in str(
                app.query_one("#activity-final-status", Static).content
            )
            assert plan_path.is_file()

            # Explicit decline keeps EWW_GRAVITY_PLAN.md
            await pilot.press(*"/cleanup")
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press(*"no keep it")
            await pilot.press("enter")
            await pilot.pause()
            assert plan_path.is_file()

            # Explicit confirmation deletes EWW_GRAVITY_PLAN.md while preserving DB report
            await pilot.press(*"/cleanup")
            await pilot.press("enter")
            await pilot.pause()
            await pilot.press(*"confirm delete plan")
            await pilot.press("enter")
            await pilot.pause()
            assert not plan_path.exists()
            assert task.final_report.plan_cleaned_up is True

            assert app.storage is not None
            loaded = app.storage.load_task(task.task_id)
            assert loaded is not None
            assert loaded.final_report is not None
            assert loaded.final_report.plan_cleaned_up is True

    asyncio.run(run())


def test_workflow_storage_persistence_and_safe_resume_on_restart(
    tmp_path: Path,
) -> None:
    """Verify unfinished tasks persist across restarts and detect plan edits safely."""
    _setup_workspace(tmp_path)
    context = create_app_context(tmp_path)
    storage = WorkflowStorage(tmp_path)
    client = OllamaClient(
        context.ollama, transport=httpx.MockTransport(_full_pipeline_transport)
    )
    manager = ManagerAgent()

    task = asyncio.run(
        manager.analyze_instruction("Implement add", context, client)
    )
    asyncio.run(manager.dispatch_explorer(task, context, client=client))
    asyncio.run(manager.dispatch_planner(task, context, client=client))
    manager.approve_active_plan(task, "start the code")
    storage.save_task(task)

    # Simulate restart: DB detects 1 unfinished task without creating duplicates or writing code
    restarted_storage = WorkflowStorage(tmp_path)
    unfinished = restarted_storage.list_unfinished_tasks()
    assert len(unfinished) == 1
    assert unfinished[0].task_id == task.task_id

    # If plan was edited while offline, /resume detects hash mismatch & invalidates approval
    plan_file = tmp_path / PLAN_FILENAME
    plan_file.write_text(
        plan_file.read_text(encoding="utf-8") + "\n# Offline edit\n",
        encoding="utf-8",
    )

    new_ctx = create_app_context(tmp_path)
    mode_mgr = ModeManager(
        new_ctx, SessionManager(new_ctx.session), storage=restarted_storage
    )
    res = mode_mgr.handle_input("/resume")
    assert "invalidated" in res.message.lower()
    recovered = mode_mgr.session.managed_tasks[0]
    assert recovered.implementation_plan.status == PlanStatus.WAITING_FOR_APPROVAL
    assert recovered.approval_event is None


def test_cli_launches_independently_across_multiple_temp_workspaces(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify CLI entry point detects distinct external project directories."""
    from ewwgravity.cli.main import main

    ws_a = tmp_path / "project_alpha"
    ws_b = tmp_path / "project_beta"
    ws_a.mkdir()
    ws_b.mkdir()

    seen_workspaces: list[Path] = []

    def fake_run(self: EWWGravityApp) -> None:
        seen_workspaces.append(self.context.workspace_path)

    monkeypatch.setattr(EWWGravityApp, "run", fake_run)

    for ws in (ws_a, ws_b):
        monkeypatch.chdir(ws)
        main()

    assert seen_workspaces == [ws_a.resolve(), ws_b.resolve()]
