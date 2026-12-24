"""Tests for the Phase 2 Textual terminal user interface."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest
from textual.containers import Horizontal
from textual.widgets import Input, Static

from ewwgravity import __version__
from ewwgravity.core.ollama_client import OllamaClient
from ewwgravity.interface.app import EWWGravityApp


def test_textual_app_can_be_imported() -> None:
    """Verify the Textual application and UI modules can be imported."""
    from ewwgravity.interface import (
        ActivityPanel,
        HeaderPanel,
        PromptInputPanel,
        WelcomePanel,
        WorkspacePanel,
    )
    from ewwgravity.interface import EWWGravityApp as ImportedApp

    assert ImportedApp is EWWGravityApp
    assert all(
        cls is not None
        for cls in (
            ActivityPanel,
            HeaderPanel,
            PromptInputPanel,
            WelcomePanel,
            WorkspacePanel,
        )
    )


def test_app_launches_and_displays_expected_sections(tmp_path: Path) -> None:
    """Verify header, welcome, workspace, activity, and input sections render."""

    async def run() -> None:
        app = EWWGravityApp(workspace_path=tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()

            header_title = app.query_one("#header-title", Static)
            header_version = app.query_one("#header-version", Static)
            assert str(header_title.content) == "EWW GRAVITY"
            assert str(header_version.content) == f"Version: {__version__}"

            welcome_title = app.query_one("#welcome-title", Static)
            welcome_subtitle = app.query_one("#welcome-subtitle", Static)
            assert str(welcome_title.content) == "Welcome to EWW Gravity!"
            assert str(welcome_subtitle.content) == (
                "Your autonomous AI coding assistant."
            )

            assert str(app.query_one("#cmd-example-chat", Static).content) == (
                "/chat Explain how this project works."
            )
            assert str(app.query_one("#cmd-example-agent", Static).content) == (
                "/agent Create a responsive login page."
            )
            assert str(app.query_one("#cmd-example-help", Static).content) == (
                "/help Show available commands."
            )

            workspace_title = app.query_one("#workspace-title", Static)
            workspace_path = app.query_one("#workspace-path", Static)
            assert str(workspace_title.content) == "Current Project:"
            assert str(workspace_path.content) == str(tmp_path)

            activity_empty = app.query_one("#activity-empty", Static)
            assert str(activity_empty.content) == "No recent activity."

            prompt_input = app.query_one("#prompt-input", Input)
            assert prompt_input.placeholder == "Write your prompt here..."
            assert prompt_input.has_focus

    asyncio.run(run())


def test_app_defaults_to_current_working_directory(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify WorkspacePanel displays resolved Path.cwd() and active status."""
    monkeypatch.chdir(tmp_path)

    async def run() -> None:
        app = EWWGravityApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            workspace_path = app.query_one("#workspace-path", Static)
            workspace_status = app.query_one("#workspace-status", Static)
            assert str(workspace_path.content) == str(tmp_path.resolve())
            assert workspace_status.has_class("workspace-ok")
            assert "Workspace detected and accessible." in str(
                workspace_status.content
            )

    asyncio.run(run())


def test_app_displays_invalid_workspace_status_and_long_paths(
    tmp_path: Path,
) -> None:
    """Verify invalid workspace errors and long paths render without crashing."""
    missing_dir = tmp_path / ("very_long_segment_" * 6) / "missing_project"

    async def run() -> None:
        app = EWWGravityApp(workspace_path=missing_dir)
        async with app.run_test(size=(90, 30)) as pilot:
            await pilot.pause()
            workspace_path = app.query_one("#workspace-path", Static)
            workspace_status = app.query_one("#workspace-status", Static)
            assert str(workspace_path.content) == str(missing_dir.resolve())
            assert workspace_status.has_class("workspace-error")
            assert "does not exist" in str(workspace_status.content)
            assert app.is_running

    asyncio.run(run())


def test_prompt_submission_displays_text_and_clears_input() -> None:
    """Verify submitting a prompt displays it in conversation and keeps running."""

    async def run() -> None:
        app = EWWGravityApp()
        async with app.run_test() as pilot:
            await pilot.pause()

            prompt_input = app.query_one("#prompt-input", Input)
            await pilot.click("#prompt-input")
            await pilot.press(*"Hello EWW Gravity")
            assert prompt_input.value == "Hello EWW Gravity"

            await pilot.press("enter")
            await pilot.pause()

            assert prompt_input.value == ""
            assert app.is_running

            prompts = [
                str(widget.content) for widget in app.query(".user-prompt")
            ]
            assert prompts == ["> Hello EWW Gravity"]
            assert len(app.query("#conversation-empty")) == 0

    asyncio.run(run())


def test_empty_prompt_submission_is_handled_safely() -> None:
    """Verify submitting an empty or whitespace prompt does not crash or log."""

    async def run() -> None:
        app = EWWGravityApp()
        async with app.run_test() as pilot:
            await pilot.pause()

            prompt_input = app.query_one("#prompt-input", Input)
            await pilot.press("enter")
            await pilot.press("space", "space", "enter")
            await pilot.pause()

            assert prompt_input.value == ""
            assert app.is_running
            assert len(app.query(".user-prompt")) == 0
            assert len(app.query("#conversation-empty")) == 1

    asyncio.run(run())


def test_responsive_layout_on_terminal_resize() -> None:
    """Verify narrow terminals toggle stacked layout without crashing."""

    async def run() -> None:
        app = EWWGravityApp()
        async with app.run_test(size=(120, 40)) as pilot:
            await pilot.pause()
            dashboard_row = app.query_one("#dashboard-row", Horizontal)
            assert not dashboard_row.has_class("narrow")

            await pilot.resize_terminal(70, 24)
            await pilot.pause()
            assert dashboard_row.has_class("narrow")

            await pilot.resize_terminal(100, 35)
            await pilot.pause()
            assert not dashboard_row.has_class("narrow")

    asyncio.run(run())


def test_app_exits_with_ctrl_q_and_ctrl_c() -> None:
    """Verify both Ctrl+Q and Ctrl+C exit the application cleanly."""

    async def run_ctrl_q() -> None:
        app = EWWGravityApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("ctrl+q")
        assert app.return_code == 0

    async def run_ctrl_c() -> None:
        app = EWWGravityApp()
        async with app.run_test() as pilot:
            await pilot.pause()
            await pilot.press("ctrl+c")
        assert app.return_code == 0

    asyncio.run(run_ctrl_q())
    asyncio.run(run_ctrl_c())


def test_tui_mode_switching_and_exit_command(tmp_path: Path) -> None:
    """Verify TUI updates mode badge, preserves history, and exits via /exit."""

    async def run() -> None:
        app = EWWGravityApp(workspace_path=tmp_path)
        async with app.run_test() as pilot:
            await pilot.pause()

            header_mode = app.query_one("#header-mode", Static)
            assert "Startup" in str(header_mode.content)

            await pilot.click("#prompt-input")
            await pilot.press(*"/chat Explain project")
            await pilot.press("enter")
            await pilot.pause()

            assert "Chat Mode" in str(header_mode.content)
            assert header_mode.has_class("mode-chat")

            await pilot.press(*"/agent Create login page")
            await pilot.press("enter")
            await pilot.pause()

            assert "Agent Mode" in str(header_mode.content)
            assert header_mode.has_class("mode-agent")

            prompts = [
                str(widget.content) for widget in app.query(".user-prompt")
            ]
            assert prompts == [
                "> /chat Explain project",
                "> /agent Create login page",
            ]

            activity_tasks = [
                str(widget.content) for widget in app.query(".activity-task")
            ]
            assert activity_tasks == ["[Queued] Create login page"]

            await pilot.press(*"/exit")
            await pilot.press("enter")

        assert app.return_code == 0

    asyncio.run(run())


def test_tui_streams_ollama_chat_response_and_handles_missing_model(
    tmp_path: Path,
) -> None:
    """Verify TUI streams Ollama chunks in Chat Mode and shows errors safely."""

    def success_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        body = (
            json.dumps({"message": {"role": "assistant", "content": "Chunk 1 "}, "done": False})
            + "\n"
            + json.dumps({"message": {"role": "assistant", "content": "Chunk 2"}, "done": True})
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    async def run_success() -> None:
        client = OllamaClient(transport=httpx.MockTransport(success_transport))
        app = EWWGravityApp(workspace_path=tmp_path, ollama_client=client)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()

            ollama_status = app.query_one("#ollama-status", Static)
            assert "Model available." in str(ollama_status.content)

            await pilot.click("#prompt-input")
            await pilot.press(*"/chat How are you?")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            responses = [
                str(w.content) for w in app.query(".assistant-response")
            ]
            assert responses == ["Chunk 1 Chunk 2"]
            assert len(app.query(".generating-indicator")) == 0
            assert "Response completed." in str(ollama_status.content)

    asyncio.run(run_success())

    def missing_model_transport(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    async def run_missing_model() -> None:
        client = OllamaClient(
            transport=httpx.MockTransport(missing_model_transport)
        )
        app = EWWGravityApp(workspace_path=tmp_path, ollama_client=client)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()

            await pilot.click("#prompt-input")
            await pilot.press(*"/chat Hello")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            errors = [str(w.content) for w in app.query(".error-note")]
            assert len(errors) == 1
            assert "ollama pull qwen2.5-coder:7b" in errors[0]
            assert app.is_running

    asyncio.run(run_missing_model())


def test_tui_agent_mode_runs_manager_agent_and_updates_activity(
    tmp_path: Path,
) -> None:
    """Verify /agent <instruction> displays Manager + Explorer summary and status."""
    (tmp_path / "main.py").write_text("print('hello')\n", encoding="utf-8")
    manager_json = json.dumps(
        {
            "title": "Build User Auth",
            "category": "new_feature_development",
            "description": "Analyze requirements for user authentication.",
            "objectives": ["Review architecture", "Plan auth modules"],
            "priority": "high",
            "subtasks": [
                {
                    "step": 1,
                    "title": "Inspect codebase",
                    "depends_on": [],
                    "specialist": "explorer_agent",
                },
                {
                    "step": 2,
                    "title": "Plan authentication flow",
                    "depends_on": [1],
                    "specialist": "planner_agent",
                },
            ],
            "required_specialists": ["explorer_agent", "planner_agent"],
        }
    )

    planner_json = json.dumps(
        {
            "task_overview": {
                "original_request": "Build a user authentication system",
                "objective": "Design modular authentication",
                "expected_result": "Auth plan ready for review",
                "scope": "Authentication modules",
            },
            "project_understanding": {
                "architecture_summary": "Python CLI project with main.py.",
                "existing_components": ["main.py"],
                "technologies_and_dependencies": ["Python"],
            },
            "files_to_modify": [
                {
                    "path": "main.py",
                    "reason": "Wire auth route",
                    "expected_change": "Register auth entry",
                }
            ],
            "files_to_create": [
                {
                    "path": "auth.py",
                    "reason": "Hold authentication helpers",
                    "expected_change": "User auth module",
                }
            ],
            "implementation_steps": [
                {
                    "step": 1,
                    "title": "Create auth module",
                    "description": "Add auth helpers",
                    "files_involved": ["auth.py"],
                    "depends_on": [],
                    "expected_outcome": "auth.py created",
                }
            ],
            "dependencies": [],
            "risks": [],
            "testing_strategy": [
                {
                    "kind": "new",
                    "target": "tests/test_auth.py",
                    "expected_outcome": "Auth tests pass",
                }
            ],
            "acceptance_criteria": [
                {
                    "criterion": "Users can authenticate",
                    "verification": "Run pytest",
                }
            ],
            "rollback_and_impact": {
                "affected_files": ["main.py", "auth.py"],
                "potential_impact": "Minimal",
                "rollback_considerations": "Revert main.py and remove auth.py",
            },
        }
    )

    developer_json = json.dumps(
        {
            "modifications": [
                {
                    "relative_path": "auth.py",
                    "operation_type": "create",
                    "content": "def authenticate(user: str) -> bool:\n    return bool(user)\n",
                    "rationale": "Create auth module",
                }
            ],
            "notes": "Auth module created",
        }
    )

    def transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        req_text = request.content.decode("utf-8")
        if "Developer Agent" in req_text:
            reply = developer_json
        elif "Planner Agent" in req_text:
            reply = planner_json
        else:
            reply = manager_json
        body = (
            json.dumps({"message": {"role": "assistant", "content": reply}, "done": True})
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
            await pilot.press(*"/agent Build a user authentication system")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()

            responses = [
                str(w.content) for w in app.query(".assistant-response")
            ]
            assert len(responses) == 1
            assert "Manager Agent:" in responses[0]
            assert "Build User Auth" in responses[0]
            assert "Explorer Agent Report:" in responses[0]
            assert "Planner Agent:" in responses[0]
            assert "start the code" in responses[0]
            assert "WAITING_FOR_SPECIALISTS" in responses[0]
            assert len(app.query(".generating-indicator")) == 0

            activity_tasks = [
                str(w.content) for w in app.query(".activity-task")
            ]
            assert activity_tasks == [
                "[WAITING_FOR_SPECIALISTS] Build a user authentication system"
            ]
            plan_status = app.query_one("#activity-plan-status", Static)
            assert "WAITING_FOR_APPROVAL" in str(plan_status.content)
            assert len(app.session.managed_tasks) == 1
            assert app.session.managed_tasks[0].exploration_report is not None
            assert app.session.managed_tasks[0].implementation_plan is not None
            assert (tmp_path / "EWW_GRAVITY_PLAN.md").is_file()

            await pilot.press(*"looks good")
            await pilot.press("enter")
            await pilot.pause()
            assert (
                app.session.managed_tasks[0].implementation_plan.status.value
                == "WAITING_FOR_APPROVAL"
            )

            await pilot.press(*"start the code")
            await pilot.press("enter")
            await pilot.pause()
            await app.workers.wait_for_complete()
            await pilot.pause()
            assert (
                app.session.managed_tasks[0].implementation_plan.status.value
                == "APPROVED"
            )
            assert "APPROVED" in str(
                app.query_one("#activity-plan-status", Static).content
            )
            assert (tmp_path / "auth.py").is_file()
            assert "IMPLEMENTATION_COMPLETED" in str(
                app.query_one("#activity-impl-status", Static).content
            )
            assert "Testing:" in str(
                app.query_one("#activity-test-status", Static).content
            )

    asyncio.run(run())


def test_white_box_live_trace_visible_during_processing_and_removed_after(
    tmp_path: Path,
) -> None:
    """Verify live file/code trace renders while running and disappears after response."""
    (tmp_path / "app").mkdir()
    (tmp_path / "app" / "orders.py").write_text(
        "@router.post('/orders')\n"
        "def create_order(payload: dict) -> dict:\n"
        "    return {'id': 1, 'payload': payload}\n",
        encoding="utf-8",
    )

    chat_started = asyncio.Event()
    allow_chat_finish = asyncio.Event()

    async def gated_transport(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={"models": [{"name": "qwen2.5-coder:7b"}]},
            )
        chat_started.set()
        await allow_chat_finish.wait()
        body = (
            json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": "create_order handles POST /orders in app/orders.py.",
                    },
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    async def scenario() -> None:
        client = OllamaClient(transport=httpx.MockTransport(gated_transport))
        app = EWWGravityApp(workspace_path=tmp_path, ollama_client=client)
        async with app.run_test() as pilot:
            await pilot.pause()
            await app.workers.wait_for_complete()

            await pilot.click("#prompt-input")
            await pilot.press(*"/chat how the create order api work")
            await pilot.press("enter")

            # Wait until context/investigation completed and Ollama call is in flight
            await asyncio.wait_for(chat_started.wait(), timeout=5.0)
            await pilot.pause(0.05)

            # While processing: white-box panel is visible with file & code trace lines
            trace_panels = app.query(".live-trace-panel")
            assert len(trace_panels) == 1
            trace_panel = trace_panels.first()
            trace_text = "\n".join(
                str(w.content)
                for w in trace_panel.query("Static")
            )
            assert any("[Intent]" in ev for ev in trace_panel.events)
            assert "[Scan]" in trace_text or "[Explore]" in trace_text
            assert "app/orders.py" in trace_text
            assert "create_order" in trace_text
            assert "[Model]" in trace_text

            # Release Ollama response and let worker finish
            allow_chat_finish.set()
            await pilot.pause(0.05)
            await app.workers.wait_for_complete()
            await pilot.pause()

            # After response completes: trace panel is gone, only final response remains
            assert len(app.query(".live-trace-panel")) == 0
            assert len(app.query(".live-trace-done")) == 0
            assert len(app.query(".generating-indicator")) == 0
            responses = [str(w.content) for w in app.query(".assistant-response")]
            assert responses == ["create_order handles POST /orders in app/orders.py."]

    asyncio.run(scenario())
