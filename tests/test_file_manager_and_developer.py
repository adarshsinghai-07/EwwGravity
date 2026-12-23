"""Tests for Phase 9 FileManagerAgent, DeveloperAgent, and workflow integration."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

import ewwgravity
from ewwgravity.agents.approval import ApprovalManager, compute_content_hash
from ewwgravity.agents.developer import (
    DeveloperAgent,
    PlanApprovalRequiredError,
    verify_approved_plan,
)
from ewwgravity.agents.explorer_models import ProjectAnalysisReport
from ewwgravity.agents.file_manager import FileManagerAgent
from ewwgravity.agents.implementation_models import (
    FileOperationStatus,
    FileReadRequest,
    FileWriteRequest,
    ImplementationState,
    StepExecutionStatus,
)
from ewwgravity.agents.manager import ManagerAgent
from ewwgravity.agents.models import ManagedTask
from ewwgravity.agents.planner import (
    PLAN_FILENAME,
    save_plan_safely,
    validate_and_build_plan,
)
from ewwgravity.agents.planner_models import PlanStatus
from ewwgravity.core.context import create_app_context
from ewwgravity.core.ollama_client import OllamaClient


def _sample_report(workspace: Path) -> ProjectAnalysisReport:
    return ProjectAnalysisReport(
        workspace_root=workspace,
        project_name="demo",
        discovered_files=["src/app.py"],
        important_files=["src/app.py"],
        programming_languages={"Python": 1},
    )


def _create_approved_task(
    workspace: Path,
    *,
    two_steps: bool = True,
) -> ManagedTask:
    """Create a task with a saved and explicitly approved ImplementationPlan."""
    (workspace / "src").mkdir(exist_ok=True)
    app_file = workspace / "src" / "app.py"
    if not app_file.exists():
        app_file.write_text("def main() -> str:\n    return 'v1'\n", encoding="utf-8")

    steps = [
        {
            "step": 1,
            "title": "Create helper module",
            "description": "Add src/helper.py",
            "files_involved": ["src/helper.py"],
            "depends_on": [],
            "expected_outcome": "src/helper.py exists",
        }
    ]
    files_to_modify = []
    if two_steps:
        steps.append(
            {
                "step": 2,
                "title": "Update app.py",
                "description": "Use helper in src/app.py",
                "files_involved": ["src/app.py"],
                "depends_on": [1],
                "expected_outcome": "src/app.py updated",
            }
        )
        files_to_modify.append(
            {
                "path": "src/app.py",
                "reason": "Import helper",
                "expected_change": "Call helper function",
            }
        )

    payload = {
        "task_overview": {
            "original_request": "Add helper feature",
            "objective": "Create helper and wire it into app",
            "expected_result": "Working helper integration",
            "scope": "src/helper.py and src/app.py",
        },
        "project_understanding": {
            "architecture_summary": "Python src package",
            "existing_components": ["src/app.py"],
            "technologies_and_dependencies": ["Python"],
        },
        "files_to_modify": files_to_modify,
        "files_to_create": [
            {
                "path": "src/helper.py",
                "reason": "Provide helper function",
                "expected_change": "Define helper()",
            }
        ],
        "implementation_steps": steps,
        "dependencies": [],
        "risks": [],
        "testing_strategy": [],
        "acceptance_criteria": [
            {"criterion": "helper() exists and is wired into app.py"}
        ],
        "rollback_and_impact": {
            "affected_files": ["src/helper.py", "src/app.py"],
            "potential_impact": "Minimal",
            "rollback_considerations": "Restore app.py backup and remove helper.py",
        },
    }

    task = ManagedTask(
        instruction="Add helper feature",
        workspace_root=workspace,
        exploration_report=_sample_report(workspace),
    )
    plan = validate_and_build_plan(
        payload, task, task.exploration_report, workspace
    )
    plan.transition_to(PlanStatus.READY_FOR_REVIEW)
    save_plan_safely(plan, workspace)
    plan.transition_to(PlanStatus.WAITING_FOR_APPROVAL)
    task.implementation_plan = plan
    ApprovalManager().process_approval(task, "start the code")
    return task


def test_file_manager_read_create_modify_mkdir_and_backups(tmp_path: Path) -> None:
    """Verify FileManagerAgent reads, creates, modifies, creates dirs, and backs up."""
    fm = FileManagerAgent(tmp_path)

    dir_res = fm.create_directory("pkg/sub")
    assert dir_res.status == FileOperationStatus.COMPLETED
    assert (tmp_path / "pkg" / "sub").is_dir()

    create_res = fm.create_file(
        FileWriteRequest(
            operation_type="create",
            relative_path="pkg/sub/mod.py",
            content="VALUE = 1\n",
        )
    )
    assert create_res.status == FileOperationStatus.COMPLETED
    assert fm.file_exists("pkg/sub/mod.py") is True

    # Creating an already-existing file must not silently overwrite
    dup_res = fm.create_file(
        FileWriteRequest(
            operation_type="create",
            relative_path="pkg/sub/mod.py",
            content="OVERWRITTEN\n",
        )
    )
    assert dup_res.status == FileOperationStatus.FAILED
    assert (tmp_path / "pkg" / "sub" / "mod.py").read_text(encoding="utf-8") == "VALUE = 1\n"

    read_res = fm.read_file(FileReadRequest(relative_path="pkg/sub/mod.py"))
    assert read_res.status == FileOperationStatus.COMPLETED
    assert read_res.content == "VALUE = 1\n"
    assert read_res.original_hash == compute_content_hash("VALUE = 1\n")

    # Modify with stale hash fails safely
    stale_res = fm.modify_file(
        FileWriteRequest(
            operation_type="modify",
            relative_path="pkg/sub/mod.py",
            content="VALUE = 2\n",
            expected_original_hash="wrong_hash",
        )
    )
    assert stale_res.status == FileOperationStatus.FAILED

    # Modify with matching hash succeeds and preserves backup
    mod_res = fm.modify_file(
        FileWriteRequest(
            operation_type="modify",
            relative_path="pkg/sub/mod.py",
            content="VALUE = 2\n",
            expected_original_hash=read_res.original_hash,
        )
    )
    assert mod_res.status == FileOperationStatus.COMPLETED
    assert mod_res.backup_path is not None
    backup_file = tmp_path / mod_res.backup_path
    assert backup_file.is_file()
    assert backup_file.read_text(encoding="utf-8") == "VALUE = 1\n"
    assert (tmp_path / "pkg" / "sub" / "mod.py").read_text(encoding="utf-8") == "VALUE = 2\n"


def test_file_manager_security_traversal_sensitive_and_recovery(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify workspace boundaries, sensitive blocks, symlink guards, and recovery."""
    outside = tmp_path / "outside.txt"
    outside.write_text("outside", encoding="utf-8")

    workspace = tmp_path / "project"
    workspace.mkdir()
    (workspace / ".env").write_text("SECRET=123\n", encoding="utf-8")
    target = workspace / "app.py"
    target.write_text("original\n", encoding="utf-8")

    fm = FileManagerAgent(workspace)

    # Path traversal and absolute paths rejected
    esc_read = fm.read_file(FileReadRequest(relative_path="../outside.txt"))
    assert esc_read.status == FileOperationStatus.FAILED
    assert "traversal" in (esc_read.error or "").lower()

    esc_create = fm.create_file(
        FileWriteRequest(
            operation_type="create",
            relative_path="../hacked.py",
            content="bad",
        )
    )
    assert esc_create.status == FileOperationStatus.FAILED
    assert not (tmp_path / "hacked.py").exists()

    # Sensitive file access blocked
    env_read = fm.read_file(FileReadRequest(relative_path=".env"))
    assert env_read.status == FileOperationStatus.FAILED
    assert "sensitive" in (env_read.error or "").lower()

    # Symlink path rejected
    link_file = workspace / "symlink.py"
    link_file.write_text("placeholder", encoding="utf-8")
    monkeypatch.setattr(
        Path,
        "is_symlink",
        lambda self: self == link_file,
    )
    sym_read = fm.read_file(FileReadRequest(relative_path="symlink.py"))
    assert sym_read.status == FileOperationStatus.FAILED
    assert "symbolic link" in (sym_read.error or "").lower()

    # Recovery after failed atomic write restores original file
    orig_hash = compute_content_hash("original\n")

    def failing_write(self_fm: FileManagerAgent, path: Path, text: str) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(FileManagerAgent, "_atomic_write_text", failing_write)
    fail_mod = fm.modify_file(
        FileWriteRequest(
            operation_type="modify",
            relative_path="app.py",
            content="corrupted\n",
            expected_original_hash=orig_hash,
        )
    )
    assert fail_mod.status == FileOperationStatus.FAILED
    assert fail_mod.recovered is True
    assert target.read_text(encoding="utf-8") == "original\n"


def test_file_manager_refuses_modifying_eww_gravity_source_from_other_workspace(
    tmp_path: Path,
) -> None:
    """Verify install root check prevents modifying EWW Gravity when active elsewhere."""
    install_root = Path(ewwgravity.__file__).resolve().parent.parent
    fm = FileManagerAgent(tmp_path)
    assert fm._install_root == install_root
    res = fm.create_file(
        FileWriteRequest(
            operation_type="create",
            relative_path=str(install_root / "evil.py"),
            content="x=1",
        )
    )
    assert res.status == FileOperationStatus.FAILED


def test_developer_agent_enforces_approved_plan_and_hash(tmp_path: Path) -> None:
    """Verify unapproved or modified plans are rejected before any file changes."""
    context = create_app_context(tmp_path)
    task = _create_approved_task(tmp_path, two_steps=False)
    assert task.implementation_plan is not None

    # Unapproved plan rejected
    task.implementation_plan.status = PlanStatus.WAITING_FOR_APPROVAL
    with pytest.raises(PlanApprovalRequiredError):
        verify_approved_plan(task, context)

    # Restore approval then tamper with EWW_GRAVITY_PLAN.md on disk
    task.implementation_plan.status = PlanStatus.APPROVED
    plan_file = tmp_path / PLAN_FILENAME
    plan_file.write_text(
        plan_file.read_text(encoding="utf-8") + "\n# Tampered\n",
        encoding="utf-8",
    )
    with pytest.raises(PlanApprovalRequiredError, match="changed"):
        verify_approved_plan(task, context)
    assert task.implementation_plan.status == PlanStatus.WAITING_FOR_APPROVAL
    assert task.approval_event is None
    assert not (tmp_path / "src" / "helper.py").exists()


def test_developer_agent_rejects_out_of_scope_file_changes(tmp_path: Path) -> None:
    """Verify DeveloperAgent stops if Ollama proposes files outside approved plan."""
    context = create_app_context(tmp_path)
    task = _create_approved_task(tmp_path, two_steps=False)

    out_of_scope_json = json.dumps(
        {
            "modifications": [
                {
                    "relative_path": "src/unapproved_extra.py",
                    "operation_type": "create",
                    "content": "print('sneaky')\n",
                    "rationale": "Unapproved extra file",
                }
            ]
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
                    "message": {"role": "assistant", "content": out_of_scope_json},
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    client = OllamaClient(
        context.ollama, transport=httpx.MockTransport(handler)
    )
    result = asyncio.run(
        DeveloperAgent().implement_plan(task, context, client)
    )

    assert result.status == ImplementationState.BLOCKED
    assert result.scope_violation is not None
    assert not (tmp_path / "src" / "unapproved_extra.py").exists()
    assert not (tmp_path / "src" / "helper.py").exists()


def test_manager_developer_file_manager_end_to_end_and_step_blocking(
    tmp_path: Path,
) -> None:
    """Verify Manager -> Developer -> FileManager execution and incomplete-step blocking."""
    context = create_app_context(tmp_path)
    task = _create_approved_task(tmp_path, two_steps=True)
    unrelated = tmp_path / "README.md"
    unrelated.write_text("keep untouched", encoding="utf-8")

    def success_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        req_text = request.content.decode("utf-8")
        if "Current Step (1)" in req_text:
            reply = json.dumps(
                {
                    "modifications": [
                        {
                            "relative_path": "src/helper.py",
                            "operation_type": "create",
                            "content": "def helper() -> str:\n    return 'ok'\n",
                            "rationale": "Create helper",
                        }
                    ]
                }
            )
        else:
            reply = json.dumps(
                {
                    "modifications": [
                        {
                            "relative_path": "src/app.py",
                            "operation_type": "modify",
                            "content": (
                                "from src.helper import helper\n\n"
                                "def main() -> str:\n    return helper()\n"
                            ),
                            "rationale": "Wire helper",
                        }
                    ]
                }
            )
        body = (
            json.dumps(
                {"message": {"role": "assistant", "content": reply}, "done": True}
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    progress: list[str] = []

    async def on_progress(msg: str) -> None:
        progress.append(msg)

    report = asyncio.run(
        ManagerAgent().execute_approved_plan(
            task,
            context,
            client=OllamaClient(
                context.ollama, transport=httpx.MockTransport(success_handler)
            ),
            on_progress=on_progress,
        )
    )

    assert report.status == ImplementationState.IMPLEMENTATION_COMPLETED
    assert report.created_files == ["src/helper.py"]
    assert report.modified_files == ["src/app.py"]
    assert len(report.backups_created) == 1
    assert (tmp_path / "src" / "helper.py").is_file()
    assert "return helper()" in (tmp_path / "src" / "app.py").read_text(
        encoding="utf-8"
    )
    assert unrelated.read_text(encoding="utf-8") == "keep untouched"
    assert len(progress) >= 4

    # Incomplete model output on step 1 blocks dependent step 2
    ws2 = tmp_path / "ws2"
    ws2.mkdir()
    ctx2 = create_app_context(ws2)
    task2 = _create_approved_task(ws2, two_steps=True)

    def broken_step1_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        body = (
            json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": '{"modifications": [{"relative_path": "src/helper.py", "operation_type": "create", "content": ""}]}',
                    },
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    report2 = asyncio.run(
        ManagerAgent().execute_approved_plan(
            task2,
            ctx2,
            client=OllamaClient(
                ctx2.ollama, transport=httpx.MockTransport(broken_step1_handler)
            ),
        )
    )
    assert report2.status == ImplementationState.FAILED
    assert report2.step_statuses[0].status == StepExecutionStatus.FAILED
    assert report2.step_statuses[1].status == StepExecutionStatus.BLOCKED
    assert not (ws2 / "src" / "helper.py").exists()
