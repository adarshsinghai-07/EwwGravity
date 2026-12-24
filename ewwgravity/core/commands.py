"""Slash command parser and help/status formatters for EWW Gravity."""

from enum import StrEnum

from pydantic import BaseModel

from ewwgravity.core.context import AppContext
from ewwgravity.core.session import OperatingMode, SessionManager


class CommandName(StrEnum):
    """Supported slash command identifiers."""

    CHAT = "chat"
    AGENT = "agent"
    HELP = "help"
    STATUS = "status"
    INDEX = "index"
    RESUME = "resume"
    CLEANUP = "cleanup"
    CANCEL = "cancel"
    EXIT = "exit"
    INVALID = "invalid"


class ParsedCommand(BaseModel):
    """Structured representation of a parsed user slash command."""

    name: CommandName
    raw_command: str
    argument: str = ""


_COMMAND_MAP: dict[str, CommandName] = {
    "chat": CommandName.CHAT,
    "agent": CommandName.AGENT,
    "help": CommandName.HELP,
    "status": CommandName.STATUS,
    "index": CommandName.INDEX,
    "resume": CommandName.RESUME,
    "cleanup": CommandName.CLEANUP,
    "cancel": CommandName.CANCEL,
    "exit": CommandName.EXIT,
}


def parse_input(raw_text: str) -> ParsedCommand | None:
    """Parse user input into a slash command, or return None for normal text.

    Inputs that do not begin with ``/`` are treated as regular messages or
    instructions rather than commands.
    """
    stripped = raw_text.strip()
    if not stripped or not stripped.startswith("/"):
        return None

    parts = stripped.split(maxsplit=1)
    token = parts[0][1:]
    argument = parts[1].strip() if len(parts) > 1 else ""

    if not token:
        return ParsedCommand(
            name=CommandName.INVALID,
            raw_command="",
            argument=argument,
        )

    command_name = _COMMAND_MAP.get(token.lower(), CommandName.INVALID)
    return ParsedCommand(
        name=command_name,
        raw_command=token,
        argument=argument,
    )


def format_mode_label(mode: OperatingMode) -> str:
    """Return a human-readable display label for an operating mode."""
    labels = {
        OperatingMode.STARTUP: "Startup (Select /chat or /agent)",
        OperatingMode.CHAT: "Chat Mode (Read-Only)",
        OperatingMode.AGENT: "Agent Mode (Coding Tasks)",
    }
    return labels[mode]


def format_help_text() -> str:
    """Return formatted help documentation for all Phase 4 commands."""
    return (
        "Available Commands:\n"
        "  /chat [message]       Switch to read-only Chat Mode for Q&A.\n"
        "  /agent [instruction]  Switch to Agent Mode for coding tasks.\n"
        "  /help                 Display available commands.\n"
        "  /status               Display current mode, workspace, and session info.\n"
        "  /index [full]         Index or incrementally refresh repository structure.\n"
        "  /resume               Inspect unfinished tasks from a previous session.\n"
        "  /cleanup              Safely delete EWW_GRAVITY_PLAN.md after completion.\n"
        "  /cancel               Cancel a pending plan without deleting the plan file.\n"
        "  /exit                 Exit EWW Gravity safely."
    )


def format_status_text(
    context: AppContext,
    session: SessionManager,
    ollama_status: str | None = None,
) -> str:
    """Return current application, workspace, Ollama, and session status."""
    workspace_state = "Valid" if context.workspace.is_valid else "Unavailable"
    runtime_state = ollama_status or "status pending"
    return "\n".join(
        [
            "Application Status:",
            f"  Version:        {context.app_version}",
            f"  Active Mode:    {format_mode_label(context.mode)}",
            f"  Workspace:      {context.workspace_path} ({workspace_state})",
            (
                f"  Ollama Runtime: {context.ollama.base_url} "
                f"(model: {context.ollama.model}, {runtime_state})"
            ),
            f"  Session ID:     {context.session.session_id}",
            f"  Messages:       {len(session.messages)}",
            f"  Queued Tasks:   {len(session.agent_tasks)}",
        ]
    )
