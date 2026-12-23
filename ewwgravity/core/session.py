"""Session history, message, and operating mode models for EWW Gravity."""

from datetime import UTC, datetime
from enum import StrEnum
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class OperatingMode(StrEnum):
    """Supported EWW Gravity operating modes."""

    STARTUP = "startup"
    CHAT = "chat"
    AGENT = "agent"


class MessageRole(StrEnum):
    """Author role for messages stored in a session."""

    USER = "user"
    ASSISTANT = "assistant"
    SYSTEM = "system"


class SessionMessage(BaseModel):
    """Single message recorded during the active terminal session."""

    role: MessageRole
    content: str
    mode: OperatingMode
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class AgentTask(BaseModel):
    """Coding instruction captured in Agent Mode awaiting future execution."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    instruction: str
    workspace_root: Path
    status: str = "awaiting_ai_processing"
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SessionInfo(BaseModel):
    """Runtime metadata and history for the current terminal session."""

    session_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    started_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    messages: list[SessionMessage] = Field(default_factory=list)
    agent_tasks: list[AgentTask] = Field(default_factory=list)
    managed_tasks: list[Any] = Field(default_factory=list)
    selected_context_file: str | None = None
    pending_file_choices: list[str] = Field(default_factory=list)
    pending_file_question: str | None = None
    active_source_view: dict[str, Any] | None = None


class SessionManager:
    """Manages session conversation messages and queued agent instructions."""

    def __init__(self, session: SessionInfo) -> None:
        """Bind the manager to an existing SessionInfo instance."""
        self._session = session

    @property
    def session(self) -> SessionInfo:
        """Return the underlying SessionInfo model."""
        return self._session

    @property
    def messages(self) -> list[SessionMessage]:
        """Return all messages recorded in the current session."""
        return list(self._session.messages)

    @property
    def agent_tasks(self) -> list[AgentTask]:
        """Return all Agent Mode instructions recorded in the current session."""
        return list(self._session.agent_tasks)

    @property
    def managed_tasks(self) -> list[Any]:
        """Return all structured Manager Agent tasks recorded in this session."""
        return list(self._session.managed_tasks)

    @property
    def selected_context_file(self) -> str | None:
        """Return the last explicitly resolved or user-selected workspace file."""
        return self._session.selected_context_file

    def set_selected_context_file(self, relative_path: str | None) -> None:
        """Persist the active file choice for follow-up questions in this session."""
        self._session.selected_context_file = relative_path

    def set_pending_file_disambiguation(
        self, question: str, choices: list[str]
    ) -> None:
        """Record an ambiguous file selection prompt awaiting user choice."""
        self._session.pending_file_question = question
        self._session.pending_file_choices = list(choices)

    def clear_pending_file_disambiguation(self) -> None:
        """Clear pending ambiguous file choices once resolved or cancelled."""
        self._session.pending_file_question = None
        self._session.pending_file_choices = []

    def set_active_source_view(
        self,
        *,
        relative_path: str,
        next_start_line: int,
        page_size: int,
        total_lines: int,
    ) -> None:
        """Track paginated source view position for Next Section navigation."""
        self._session.active_source_view = {
            "relative_path": relative_path,
            "next_start_line": next_start_line,
            "page_size": page_size,
            "total_lines": total_lines,
        }

    def clear_active_source_view(self) -> None:
        """Clear paginated source view state."""
        self._session.active_source_view = None

    def add_message(
        self,
        role: MessageRole,
        content: str,
        mode: OperatingMode,
    ) -> SessionMessage:
        """Append a message to the session history, skipping duplicate user turns."""
        entry = SessionMessage(role=role, content=content, mode=mode)
        self._session.messages.append(entry)
        return entry

    def add_agent_task(
        self,
        instruction: str,
        workspace_root: Path,
    ) -> AgentTask:
        """Store an Agent Mode coding instruction without executing it."""
        task = AgentTask(instruction=instruction, workspace_root=workspace_root)
        self._session.agent_tasks.append(task)
        return task

    def add_managed_task(self, task: Any) -> Any:
        """Store a structured Manager Agent task in the active session."""
        self._session.managed_tasks.append(task)
        return task

    def get_messages_for_mode(self, mode: OperatingMode) -> list[SessionMessage]:
        """Return session messages filtered to a specific operating mode."""
        return [msg for msg in self._session.messages if msg.mode == mode]

    def get_chat_context_messages(
        self,
        max_messages: int = 20,
    ) -> list[SessionMessage]:
        """Return chronological Chat Mode user/assistant turns for Ollama."""
        chat_turns = [
            msg
            for msg in self._session.messages
            if msg.mode == OperatingMode.CHAT
            and msg.role in (MessageRole.USER, MessageRole.ASSISTANT)
        ]
        if max_messages <= 0:
            return []
        return chat_turns[-max_messages:]

    def remove_last_unanswered_chat_user_message(self) -> None:
        """Remove a trailing unanswered Chat Mode user turn after an error."""
        if not self._session.messages:
            return
        last = self._session.messages[-1]
        if last.mode == OperatingMode.CHAT and last.role == MessageRole.USER:
            self._session.messages.pop()

    def clear_chat_history(self) -> int:
        """Explicitly clear Chat Mode messages while preserving Agent Mode tasks."""
        original_count = len(self._session.messages)
        self._session.messages = [
            msg for msg in self._session.messages if msg.mode != OperatingMode.CHAT
        ]
        self._session.selected_context_file = None
        self._session.pending_file_question = None
        self._session.pending_file_choices = []
        self._session.active_source_view = None
        return original_count - len(self._session.messages)
