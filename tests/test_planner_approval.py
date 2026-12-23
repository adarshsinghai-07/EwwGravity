"""Tests for Phase 8 Planner Agent, safe EWW_GRAVITY_PLAN.md, and approval."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

import ewwgravity
from ewwgravity.agents.approval import (
    ApprovalManager,
    compute_content_hash,
    is_exact_approval_phrase,
)
from ewwgravity.agents.explorer_models import ProjectAnalysisReport
from ewwgravity.agents.manager import ManagerAgent
from ewwgravity.agents.models import ManagedTask
from ewwgravity.agents.planner import (
    PLAN_FILENAME,
    PlannerAgent,
    PlanValidationError,
    PlanWriteError,
    render_plan_markdown,
    save_plan_safely,
    validate_and_build_plan,
)
from ewwgravity.agents.planner_models import (
    InvalidPlanTransitionError,
    PlanStatus,
)
from ewwgravity.core.context import create_app_context
from ewwgravity.core.modes import AgentModeHandler
from ewwgravity.core.ollama_client import OllamaClient
from ewwgravity.core.session import OperatingMode, SessionManager


def _valid_plan_payload() -> dict[str, object]:
    """Return a minimal valid Planner JSON payload."""
    return {
        "task_overview": {
            "original_request": "Add user auth",
            "objective": "Implement authentication endpoints and helpers",
            "expected_result": "Working auth module with tests",
            "scope": "Backend auth module and unit tests",
        },
        "project_understanding": {
            "architecture_summary": "Modular Python project with src/app.py.",
            "existing_components": ["src/app.py"],
            "technologies_and_dependencies": ["Python", "Pydantic"],
        },
        "files_to_modify": [
            {
                "path": "src/app.py",
                "reason": "Wire auth handler",
                "expected_change": "Register auth entry point",
            }
        ],
        "files_to_create": [
            {
                "path": "src/auth.py",
                "reason": "Isolate authentication logic",
                "expected_change": "Add password hashing and verification",
            }
        ],
        "implementation_steps": [
            {
                "step": 1,
                "title": "Create auth module",
                "description": "Implement core authentication helpers.",
                "files_involved": ["src/auth.py"],
                "depends_on": [],
                "expected_outcome": "Auth helpers ready",
            },
            {
                "step": 2,
                "title": "Integrate with app.py",
                "description": "Expose auth workflow in src/app.py.",
                "files_involved": ["src/app.py"],
                "depends_on": [1],
                "expected_outcome": "App integrates auth module",
            },
        ],
        "dependencies": [
            {
                "name": "pydantic",
                "kind": "existing",
                "reason": "Validate auth payloads",
            }
        ],
        "risks": [
            {
                "category": "security",
                "description": "Ensure secrets are never logged",
                "mitigation": "Use redacted fields",
            }
        ],
        "testing_strategy": [
            {
                "kind": "new",
                "target": "tests/test_auth.py",
                "expected_outcome": "Verify login success and failure paths",
            }
        ],
        "acceptance_criteria": [
            {
                "criterion": "Valid credentials authenticate successfully",
                "verification": "Run pytest",
            }
        ],
        "rollback_and_impact": {
            "affected_files": ["src/app.py", "src/auth.py"],
            "potential_impact": "Low impact isolated to auth flow",
            "rollback_considerations": "Revert src/app.py and remove src/auth.py",
        },
        "unknowns": ["Token expiration duration not specified by user."],
    }


def _sample_report(workspace: Path) -> ProjectAnalysisReport:
    """Create a deterministic ProjectAnalysisReport matching workspace files."""
    return ProjectAnalysisReport(
        workspace_root=workspace,
        project_name="demo",
        discovered_files=["src/app.py", "pyproject.toml"],
        important_files=["pyproject.toml"],
        programming_languages={"Python": 1},
    )


def test_plan_validation_rejects_missing_fields_duplicates_and_hallucinations(
    tmp_path: Path,
) -> None:
    """Verify strict validation blocks invalid paths, duplicates, and inventions."""
    task = ManagedTask(instruction="Add auth", workspace_root=tmp_path)
    report = _sample_report(tmp_path)

    valid = validate_and_build_plan(_valid_plan_payload(), task, report, tmp_path)
    assert valid.status == PlanStatus.VALIDATING
    assert valid.files_to_modify[0].exists_in_workspace is True

    bad_missing = _valid_plan_payload()
    del bad_missing["acceptance_criteria"]
    with pytest.raises(PlanValidationError, match="acceptance_criteria"):
        validate_and_build_plan(bad_missing, task, report, tmp_path)

    bad_hallucinated = _valid_plan_payload()
    bad_hallucinated["files_to_modify"] = [
        {
            "path": "src/nonexistent_invented.py",
            "reason": "Invented",
            "expected_change": "Edit",
        }
    ]
    with pytest.raises(PlanValidationError, match="Unsupported assumption"):
        validate_and_build_plan(bad_hallucinated, task, report, tmp_path)

    bad_dup = _valid_plan_payload()
    bad_dup["files_to_create"] = [
        {"path": "src/app.py", "reason": "Dup", "expected_change": "Dup"},
    ]
    with pytest.raises(PlanValidationError, match="both 'files_to_modify'"):
        validate_and_build_plan(bad_dup, task, report, tmp_path)

    bad_traversal = _valid_plan_payload()
    bad_traversal["files_to_create"] = [
        {"path": "../escape.py", "reason": "Bad", "expected_change": "Bad"}
    ]
    with pytest.raises(PlanValidationError, match="Path traversal"):
        validate_and_build_plan(bad_traversal, task, report, tmp_path)


def test_planner_controlled_correction_uses_existing_ollama_client(
    tmp_path: Path,
) -> None:
    """Verify invalid first model response triggers 1 controlled correction."""
    task = ManagedTask(instruction="Add auth", workspace_root=tmp_path)
    report = _sample_report(tmp_path)
    context = create_app_context(tmp_path)

    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        call_count += 1
        reply = (
            "{bad json"
            if call_count == 1
            else json.dumps(_valid_plan_payload())
        )
        body = (
            json.dumps(
                {"message": {"role": "assistant", "content": reply}, "done": True}
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    planner = PlannerAgent()
    client = OllamaClient(
        context.ollama, transport=httpx.MockTransport(handler)
    )
    plan = asyncio.run(
        planner.create_and_save_plan(task, report, context, client=client)
    )

    assert call_count == 2
    assert plan.status == PlanStatus.WAITING_FOR_APPROVAL
    assert plan.plan_file_path == tmp_path.resolve() / PLAN_FILENAME
    assert plan.plan_file_path.is_file()


def test_save_plan_safely_preserves_existing_and_blocks_traversal(
    tmp_path: Path,
) -> None:
    """Verify atomic write, existing plan backup, workspace isolation, and markdown."""
    install_dir = Path(ewwgravity.__file__).resolve().parent.parent
    workspace = tmp_path / "target_project"
    workspace.mkdir()

    existing_plan = workspace / PLAN_FILENAME
    existing_plan.write_text("# Old Plan\nDo not lose me.", encoding="utf-8")

    task = ManagedTask(instruction="Add auth", workspace_root=workspace)
    plan = validate_and_build_plan(
        _valid_plan_payload(), task, _sample_report(workspace), workspace
    )
    plan.transition_to(PlanStatus.READY_FOR_REVIEW)

    saved = save_plan_safely(plan, workspace)
    assert saved.plan_file_path == workspace.resolve() / PLAN_FILENAME
    assert saved.plan_file_path.parent != install_dir
    assert saved.archived_previous_plan is not None
    assert saved.archived_previous_plan.is_file()
    assert "Do not lose me." in saved.archived_previous_plan.read_text(
        encoding="utf-8"
    )

    md = saved.plan_file_path.read_text(encoding="utf-8")
    for heading in (
        "## A. Task Overview",
        "## B. Project Understanding",
        "## C. Files Affected",
        "## D. Implementation Steps",
        "## E. Dependencies",
        "## F. Risks and Considerations",
        "## G. Testing Strategy",
        "## H. Acceptance Criteria",
        "## I. Rollback and Impact",
    ):
        assert heading in md
    assert saved.content_hash == compute_content_hash(md)
    assert not list(workspace.glob(".eww_gravity_plan_*.tmp"))

    with pytest.raises(PlanWriteError):
        save_plan_safely(plan, workspace, filename="../EWW_GRAVITY_PLAN.md")


def test_approval_requires_exact_phrase_and_detects_edits(tmp_path: Path) -> None:
    """Verify approval rules, hash mismatch invalidation, and cancellation."""
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "app.py").write_text("x = 1\n", encoding="utf-8")

    task = ManagedTask(instruction="Add auth", workspace_root=tmp_path)
    plan = validate_and_build_plan(
        _valid_plan_payload(), task, _sample_report(tmp_path), tmp_path
    )
    plan.transition_to(PlanStatus.READY_FOR_REVIEW)
    save_plan_safely(plan, tmp_path)
    plan.transition_to(PlanStatus.WAITING_FOR_APPROVAL)
    task.implementation_plan = plan

    approval_mgr = ApprovalManager()
    assert is_exact_approval_phrase("start the code") is True
    assert is_exact_approval_phrase("looks good") is False

    for phrase in ("looks good", "okay", "continue", "yes", "start the code now"):
        res = approval_mgr.process_approval(task, phrase)
        assert res.approved is False
        assert plan.status == PlanStatus.WAITING_FOR_APPROVAL

    # External edit before approval invalidates stale hash
    plan_file = tmp_path / PLAN_FILENAME
    plan_file.write_text(
        plan_file.read_text(encoding="utf-8") + "\n# User edit\n",
        encoding="utf-8",
    )
    stale_res = approval_mgr.process_approval(task, "start the code")
    assert stale_res.approved is False
    assert "modified externally" in stale_res.message.lower()
    assert plan.status == PlanStatus.WAITING_FOR_APPROVAL

    # Reviewing and re-approving the updated file succeeds
    ok_res = approval_mgr.process_approval(task, "start the code")
    assert ok_res.approved is True
    assert plan.status == PlanStatus.APPROVED
    assert task.approval_event is not None

    # Editing an already-approved plan invalidates previous approval
    plan_file.write_text(
        plan_file.read_text(encoding="utf-8") + "\n# Post-approval edit\n",
        encoding="utf-8",
    )
    assert approval_mgr.invalidate_if_modified(plan) is True
    assert plan.status == PlanStatus.WAITING_FOR_APPROVAL

    # Cancellation preserves the plan file on disk
    cancelled = approval_mgr.cancel_plan(task)
    assert cancelled == PlanStatus.CANCELLED
    assert plan_file.is_file()

    with pytest.raises(InvalidPlanTransitionError):
        plan.transition_to(PlanStatus.APPROVED)


def test_end_to_end_manager_explorer_planner_no_coding(tmp_path: Path) -> None:
    """Verify full Manager -> Explorer -> Planner flow writes only the plan file."""
    (tmp_path / "src").mkdir()
    app_file = tmp_path / "src" / "app.py"
    app_file.write_text("print('unchanged')\n", encoding="utf-8")

    manager_json = json.dumps(
        {
            "title": "Add Auth Feature",
            "category": "new_feature_development",
            "description": "Add authentication support.",
            "objectives": ["Inspect project", "Plan auth changes"],
            "priority": "high",
            "subtasks": [
                {
                    "step": 1,
                    "title": "Inspect workspace",
                    "depends_on": [],
                    "specialist": "explorer_agent",
                },
                {
                    "step": 2,
                    "title": "Create plan",
                    "depends_on": [1],
                    "specialist": "planner_agent",
                },
            ],
            "required_specialists": ["explorer_agent", "planner_agent"],
        }
    )
    explorer_json = json.dumps(
        {
            "likely_entry_points": ["src/app.py"],
            "main_modules": [
                {
                    "relative_path": "src/app.py",
                    "responsibility": "App entry",
                    "relationships": [],
                }
            ],
            "architectural_observations": ["Single module layout."],
        }
    )
    planner_json = json.dumps(_valid_plan_payload())

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        req_text = request.content.decode("utf-8")
        if "Planner Agent" in req_text:
            reply = planner_json
        elif "Explorer Agent" in req_text:
            reply = explorer_json
        else:
            reply = manager_json
        body = (
            json.dumps(
                {"message": {"role": "assistant", "content": reply}, "done": True}
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    context = create_app_context(tmp_path)
    context.mode = OperatingMode.AGENT
    session = SessionManager(context.session)
    client = OllamaClient(
        context.ollama, transport=httpx.MockTransport(handler)
    )
    agent_handler = AgentModeHandler()

    task = asyncio.run(
        agent_handler.analyze_with_manager(
            "Add user auth",
            context,
            session,
            client,
            include_planner=True,
        )
    )

    assert task.exploration_report is not None
    assert task.implementation_plan is not None
    assert task.implementation_plan.status == PlanStatus.WAITING_FOR_APPROVAL

    # Only EWW_GRAVITY_PLAN.md was created; src/app.py was never touched and src/auth.py not created
    assert (tmp_path / PLAN_FILENAME).is_file()
    assert not (tmp_path / "src" / "auth.py").exists()
    assert app_file.read_text(encoding="utf-8") == "print('unchanged')\n"

    # Approving does not trigger code execution in Phase 8
    event = ManagerAgent().approve_active_plan(task, "start the code")
    assert event.approved is True
    assert task.implementation_plan.status == PlanStatus.APPROVED
    assert not (tmp_path / "src" / "auth.py").exists()
    assert app_file.read_text(encoding="utf-8") == "print('unchanged')\n"


def test_render_plan_markdown_smoke(tmp_path: Path) -> None:
    """Verify render_plan_markdown renders all core sections cleanly."""
    task = ManagedTask(instruction="Add auth", workspace_root=tmp_path)
    plan = validate_and_build_plan(
        _valid_plan_payload(), task, _sample_report(tmp_path), tmp_path
    )
    md = render_plan_markdown(plan)
    assert "Add auth" in md
    assert "Token expiration duration not specified by user." in md
