"""Tests for Phase 4 command parsing, mode switching, Chat Mode, and Agent Mode."""

from pathlib import Path

from ewwgravity.core.commands import CommandName, parse_input
from ewwgravity.core.context import create_app_context
from ewwgravity.core.modes import AgentModeHandler, ChatModeHandler, ModeManager
from ewwgravity.core.session import MessageRole, OperatingMode, SessionManager


def test_command_parser_parses_supported_commands_and_normal_messages() -> None:
    """Verify slash commands are parsed cleanly and normal text returns None."""
    assert parse_input("/chat") is not None
    assert parse_input("/chat").name == CommandName.CHAT  # type: ignore[union-attr]

    chat_with_arg = parse_input("  /CHAT   Explain this module  ")
    assert chat_with_arg is not None
    assert chat_with_arg.name == CommandName.CHAT
    assert chat_with_arg.argument == "Explain this module"

    agent_with_arg = parse_input("/agent Build a simple authentication system")
    assert agent_with_arg is not None
    assert agent_with_arg.name == CommandName.AGENT
    assert agent_with_arg.argument == "Build a simple authentication system"

    assert parse_input("/help").name == CommandName.HELP  # type: ignore[union-attr]
    assert parse_input("/status").name == CommandName.STATUS  # type: ignore[union-attr]
    assert parse_input("/exit").name == CommandName.EXIT  # type: ignore[union-attr]

    assert parse_input("How does this function work?") is None
    assert parse_input("   ") is None


def test_invalid_commands_are_handled_gracefully(tmp_path: Path) -> None:
    """Verify unknown slash commands return an error notice without crashing."""
    context = create_app_context(tmp_path)
    manager = ModeManager(context)

    unknown = manager.handle_input("/foobar")
    assert unknown.is_error is True
    assert "Unknown command '/foobar'" in unknown.message
    assert "/help" in unknown.message
    assert context.mode == OperatingMode.STARTUP

    bare_slash = manager.handle_input("/")
    assert bare_slash.is_error is True
    assert "Unknown command '/'" in bare_slash.message


def test_switch_to_chat_and_agent_modes_without_restarting(tmp_path: Path) -> None:
    """Verify live mode switching preserves session ID and history."""
    context = create_app_context(tmp_path)
    session = SessionManager(context.session)
    manager = ModeManager(context, session)
    original_session_id = context.session.session_id

    res_chat = manager.handle_input("/chat")
    assert res_chat.mode == OperatingMode.CHAT
    assert res_chat.mode_changed is True
    assert context.mode == OperatingMode.CHAT

    manager.handle_input("Explain the workspace structure.")
    chat_count = len(session.get_messages_for_mode(OperatingMode.CHAT))
    assert chat_count >= 2

    res_agent = manager.handle_input("/agent")
    assert res_agent.mode == OperatingMode.AGENT
    assert res_agent.mode_changed is True
    assert context.mode == OperatingMode.AGENT
    assert context.session.session_id == original_session_id

    manager.handle_input("Create login module")
    assert len(session.get_messages_for_mode(OperatingMode.CHAT)) == chat_count
    assert len(session.get_messages_for_mode(OperatingMode.AGENT)) >= 2

    res_back = manager.handle_input("/chat")
    assert res_back.mode == OperatingMode.CHAT
    assert context.mode == OperatingMode.CHAT
    assert len(session.messages) >= 6


def test_chat_mode_is_strictly_read_only(tmp_path: Path) -> None:
    """Verify Chat Mode never modifies files or queues agent tasks."""
    sample_file = tmp_path / "README.md"
    sample_file.write_text("original content", encoding="utf-8")

    context = create_app_context(tmp_path)
    session = SessionManager(context.session)
    chat_handler = ChatModeHandler()
    manager = ModeManager(context, session, chat_handler=chat_handler)

    assert chat_handler.read_only is True

    manager.handle_input("/chat")
    response = manager.handle_input("Please edit README.md and run pytest")

    assert response.mode == OperatingMode.CHAT
    assert response.role == MessageRole.ASSISTANT
    assert "Phase 5" in response.message
    assert "Ollama" in response.message
    assert len(session.agent_tasks) == 0
    assert list(tmp_path.iterdir()) == [sample_file]
    assert sample_file.read_text(encoding="utf-8") == "original content"


def test_agent_mode_stores_instruction_without_executing(tmp_path: Path) -> None:
    """Verify Agent Mode stores coding instructions without modifying files."""
    existing = tmp_path / "app.py"
    existing.write_text("# existing", encoding="utf-8")

    context = create_app_context(tmp_path)
    session = SessionManager(context.session)
    agent_handler = AgentModeHandler()
    manager = ModeManager(context, session, agent_handler=agent_handler)

    response = manager.handle_input(
        "/agent Build a simple authentication system"
    )

    assert context.mode == OperatingMode.AGENT
    assert response.mode == OperatingMode.AGENT
    assert "awaiting ai processing" in response.message.lower()
    assert len(session.agent_tasks) == 1
    assert (
        session.agent_tasks[0].instruction
        == "Build a simple authentication system"
    )
    assert session.agent_tasks[0].workspace_root == tmp_path.resolve()
    assert session.agent_tasks[0].status == "awaiting_ai_processing"
    assert list(tmp_path.iterdir()) == [existing]
    assert existing.read_text(encoding="utf-8") == "# existing"


def test_normal_messages_not_confused_with_commands(tmp_path: Path) -> None:
    """Verify normal messages containing words like chat or help route as text."""
    context = create_app_context(tmp_path)
    manager = ModeManager(context)
    manager.handle_input("/chat")

    response = manager.handle_input("help me understand /status in prose")
    assert response.is_error is False
    assert response.mode == OperatingMode.CHAT
    assert "Phase 5" in response.message


def test_help_and_status_commands_output(tmp_path: Path) -> None:
    """Verify /help and /status return complete, accurate information."""
    context = create_app_context(tmp_path)
    manager = ModeManager(context)

    help_res = manager.handle_input("/help")
    for cmd in ("/chat", "/agent", "/help", "/status", "/exit"):
        assert cmd in help_res.message

    manager.handle_input("/agent Build CLI")
    status_res = manager.handle_input("/status")
    assert "Agent Mode" in status_res.message
    assert str(tmp_path.resolve()) in status_res.message
    assert "qwen2.5-coder:7b" in status_res.message
    assert "Queued Tasks:   1" in status_res.message


def test_exit_command_signals_safe_shutdown(tmp_path: Path) -> None:
    """Verify /exit sets should_exit=True cleanly."""
    context = create_app_context(tmp_path)
    manager = ModeManager(context)

    exit_res = manager.handle_input("/exit")
    assert exit_res.should_exit is True
    assert exit_res.is_error is False
