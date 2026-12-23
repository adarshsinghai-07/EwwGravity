"""Tests for Phase 6 Manager Agent, task lifecycle, and Agent Mode integration."""

import asyncio
import json
import subprocess
from pathlib import Path

import httpx
import pytest

from ewwgravity.agents.manager import (
    EmptyInstructionError,
    ManagerAgent,
    ManagerAnalysisError,
    format_manager_summary,
    parse_manager_payload,
)
from ewwgravity.agents.models import (
    SPECIALIST_REGISTRY,
    InvalidTaskTransitionError,
    ManagedTask,
    SpecialistRole,
    TaskCategory,
    TaskPriority,
    TaskState,
)
from ewwgravity.core.context import create_app_context
from ewwgravity.core.modes import AgentModeHandler, ChatModeHandler
from ewwgravity.core.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaModelNotFoundError,
    OllamaTimeoutError,
)
from ewwgravity.core.session import OperatingMode, SessionManager


def _ollama_chat_stream_response(payload_dict: dict[str, object]) -> httpx.Response:
    """Return a mock Ollama NDJSON /api/chat response containing JSON text."""
    json_text = json.dumps(payload_dict)
    midpoint = len(json_text) // 2
    body = (
        json.dumps(
            {"message": {"role": "assistant", "content": json_text[:midpoint]}, "done": False}
        )
        + "\n"
        + json.dumps(
            {"message": {"role": "assistant", "content": json_text[midpoint:]}, "done": False}
        )
        + "\n"
        + json.dumps({"message": {"role": "assistant", "content": ""}, "done": True})
        + "\n"
    ).encode("utf-8")
    return httpx.Response(200, content=body)


def test_manager_agent_initialization_and_specialist_registry() -> None:
    """Verify ManagerAgent initializes safely and all 7 specialists are ready."""
    manager = ManagerAgent()
    assert manager.read_only is True
    assert len(SPECIALIST_REGISTRY) == 7
    for role in SpecialistRole:
        descriptor = SPECIALIST_REGISTRY[role]
        assert descriptor.available is True
        assert descriptor.status == "available"


def test_empty_instruction_is_rejected(tmp_path: Path) -> None:
    """Verify blank instructions raise EmptyInstructionError."""
    manager = ManagerAgent()
    context = create_app_context(tmp_path)
    client = OllamaClient(context.ollama)

    async def run() -> None:
        with pytest.raises(EmptyInstructionError):
            await manager.analyze_instruction("   \n\t ", context, client)

    asyncio.run(run())


def test_task_classification_decomposition_and_specialists() -> None:
    """Verify classification, priority, subtasks, and specialist normalization."""
    manager = ManagerAgent()

    assert manager.classify_task("bugfix") == TaskCategory.BUG_FIX
    assert manager.classify_task("New Feature Development") == TaskCategory.NEW_FEATURE
    assert manager.classify_task("refactor") == TaskCategory.REFACTORING
    assert manager.classify_task("testing") == TaskCategory.TESTING
    assert manager.classify_task("unknown_label") == TaskCategory.OTHER

    assert manager.prioritize_task("critical", TaskCategory.OTHER) == TaskPriority.CRITICAL
    assert manager.prioritize_task("invalid", TaskCategory.BUG_FIX) == TaskPriority.HIGH
    assert manager.prioritize_task(None, TaskCategory.DOCUMENTATION) == TaskPriority.MEDIUM

    subtasks = manager.decompose_task(
        [
            {
                "step": 1,
                "title": "Inspect existing auth code",
                "description": "Review workspace layout.",
                "depends_on": [99],
                "specialist": "explorer_agent",
            },
            {
                "step": 2,
                "title": "Design auth plan",
                "depends_on": [1],
                "specialist": "planner",
            },
        ],
        "Build auth",
    )
    assert len(subtasks) == 2
    assert subtasks[0].depends_on == []
    assert subtasks[1].depends_on == [1]
    assert subtasks[1].specialist == SpecialistRole.PLANNER

    specialists = manager.select_specialists(
        ["developer_agent", "malicious_shell_agent", "testing"],
        subtasks,
        TaskCategory.NEW_FEATURE,
    )
    assert specialists == [
        SpecialistRole.DEVELOPER,
        SpecialistRole.TESTING,
        SpecialistRole.EXPLORER,
        SpecialistRole.PLANNER,
    ]


def test_task_state_transitions_are_controlled(tmp_path: Path) -> None:
    """Verify valid lifecycle edges succeed and premature completion is blocked."""
    task = ManagedTask(instruction="Fix login bug", workspace_root=tmp_path)
    assert task.status == TaskState.RECEIVED

    with pytest.raises(InvalidTaskTransitionError):
        task.transition_to(TaskState.COMPLETED)

    task.transition_to(TaskState.ANALYZING)
    task.transition_to(TaskState.UNDERSTOOD)
    with pytest.raises(InvalidTaskTransitionError):
        task.transition_to(TaskState.COMPLETED)

    task.transition_to(TaskState.DECOMPOSED)
    task.transition_to(TaskState.WAITING_FOR_SPECIALISTS)
    assert task.status == TaskState.WAITING_FOR_SPECIALISTS


def test_parse_manager_payload_handles_fences_and_invalid_json() -> None:
    """Verify markdown-wrapped JSON parses and invalid output raises cleanly."""
    fenced = 'Here is the analysis:\n```json\n{"title": "Auth system", "category": "new_feature_development"}\n```'
    parsed = parse_manager_payload(fenced)
    assert parsed["title"] == "Auth system"

    with pytest.raises(ManagerAnalysisError):
        parse_manager_payload("This is not JSON at all.")

    with pytest.raises(ManagerAnalysisError):
        parse_manager_payload("[1, 2, 3]")


def test_manager_agent_integration_with_agent_mode_is_safe(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Manager Agent analyzes via Ollama, stays pending, and touches nothing."""
    existing_file = tmp_path / "app.py"
    existing_file.write_text("print('ok')\n", encoding="utf-8")

    def forbid_subprocess(*args: object, **kwargs: object) -> None:
        raise AssertionError("Manager Agent must never run subprocesses")

    monkeypatch.setattr(subprocess, "run", forbid_subprocess)
    monkeypatch.setattr(subprocess, "Popen", forbid_subprocess)

    model_json = {
        "title": "Build User Authentication System",
        "category": "new_feature_development",
        "description": "Design and implement user registration and login.",
        "objectives": [
            "Review existing architecture",
            "Design authentication workflow",
            "Plan implementation and tests",
        ],
        "priority": "high",
        "dependencies": ["pydantic"],
        "subtasks": [
            {
                "step": 1,
                "title": "Understand existing application architecture",
                "depends_on": [],
                "specialist": "explorer_agent",
            },
            {
                "step": 2,
                "title": "Create authentication implementation plan",
                "depends_on": [1],
                "specialist": "planner_agent",
            },
            {
                "step": 3,
                "title": "Implement authentication modules",
                "depends_on": [2],
                "specialist": "developer_agent",
            },
            {
                "step": 4,
                "title": "Add authentication tests",
                "depends_on": [3],
                "specialist": "testing_agent",
            },
        ],
        "required_specialists": [
            "explorer_agent",
            "planner_agent",
            "developer_agent",
            "testing_agent",
        ],
    }

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        return _ollama_chat_stream_response(model_json)

    async def run() -> None:
        context = create_app_context(tmp_path)
        context.mode = OperatingMode.AGENT
        session = SessionManager(context.session)
        client = OllamaClient(
            context.ollama, transport=httpx.MockTransport(handler)
        )
        agent_handler = AgentModeHandler()
        progress_steps: list[str] = []

        async def record_progress(step: str) -> None:
            progress_steps.append(step)

        task = await agent_handler.analyze_with_manager(
            "Build a user authentication system",
            context,
            session,
            client,
            on_progress=record_progress,
        )

        assert task.instruction == "Build a user authentication system"
        assert task.title == "Build User Authentication System"
        assert task.category == TaskCategory.NEW_FEATURE
        assert task.priority == TaskPriority.HIGH
        assert task.status == TaskState.WAITING_FOR_SPECIALISTS
        assert len(task.subtasks) == 4
        assert SpecialistRole.EXPLORER in task.required_specialists
        assert SpecialistRole.PLANNER in task.required_specialists
        assert len(session.managed_tasks) == 1
        assert len(session.agent_tasks) == 1
        assert session.agent_tasks[0].status == "WAITING_FOR_SPECIALISTS"
        assert len(progress_steps) == 5

        summary = format_manager_summary(task)
        assert "WAITING_FOR_SPECIALISTS" in summary
        assert "[available]" in summary

        assert list(tmp_path.iterdir()) == [existing_file]
        assert existing_file.read_text(encoding="utf-8") == "print('ok')\n"

    asyncio.run(run())


def test_manager_agent_handles_ollama_failures_and_invalid_output(
    tmp_path: Path,
) -> None:
    """Verify connection errors, timeouts, missing model, and invalid JSON fail safely."""

    def connect_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    def timeout_fail(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    def missing_model(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    def invalid_json_stream(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        body = (
            json.dumps({"message": {"role": "assistant", "content": "not valid json"}, "done": True})
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    async def run() -> None:
        context = create_app_context(tmp_path)
        manager = ManagerAgent()

        with pytest.raises(OllamaConnectionError):
            await manager.analyze_instruction(
                "Build API",
                context,
                OllamaClient(transport=httpx.MockTransport(connect_fail)),
            )

        with pytest.raises(OllamaTimeoutError):
            await manager.analyze_instruction(
                "Build API",
                context,
                OllamaClient(transport=httpx.MockTransport(timeout_fail)),
            )

        with pytest.raises(OllamaModelNotFoundError):
            await manager.analyze_instruction(
                "Build API",
                context,
                OllamaClient(transport=httpx.MockTransport(missing_model)),
            )

        with pytest.raises(ManagerAnalysisError):
            await manager.analyze_instruction(
                "Build API",
                context,
                OllamaClient(transport=httpx.MockTransport(invalid_json_stream)),
            )

    asyncio.run(run())


def test_chat_mode_remains_unchanged_and_read_only(tmp_path: Path) -> None:
    """Verify Chat Mode still enforces read-only rules alongside Manager Agent."""
    chat_handler = ChatModeHandler()
    assert chat_handler.read_only is True

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        body = (
            json.dumps({"message": {"role": "assistant", "content": "Read-only answer."}, "done": True})
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    async def run() -> None:
        context = create_app_context(tmp_path)
        session = SessionManager(context.session)
        client = OllamaClient(
            context.ollama, transport=httpx.MockTransport(handler)
        )
        chunks = [
            chunk
            async for chunk in chat_handler.stream_response(
                "Explain project", context, session, client
            )
        ]
        assert "".join(chunks) == "Read-only answer."
        assert len(session.managed_tasks) == 0
        assert len(session.agent_tasks) == 0

    asyncio.run(run())
