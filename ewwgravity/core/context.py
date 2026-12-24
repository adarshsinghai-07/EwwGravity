"""Shared application context models for EWW Gravity."""

import os
from pathlib import Path

from pydantic import BaseModel, Field, field_validator

from ewwgravity import __version__
from ewwgravity.core.session import OperatingMode, SessionInfo
from ewwgravity.core.workspace import (
    WorkspaceInfo,
    WorkspaceValidationError,
    detect_workspace,
    resolve_workspace_path,
    validate_workspace,
)

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5-coder:7b"
DEFAULT_OLLAMA_STREAM = True
DEFAULT_OLLAMA_TEMPERATURE = 0.2
DEFAULT_OLLAMA_CONNECT_TIMEOUT = 5.0
DEFAULT_OLLAMA_READ_TIMEOUT = 120.0
DEFAULT_OLLAMA_CONTEXT_LIMIT = 8192
DEFAULT_OLLAMA_RESPONSE_RESERVE = 1500
DEFAULT_CHAT_SYSTEM_PROMPT = (
    "You are EWW Gravity, a helpful AI coding assistant running locally in "
    "read-only Chat Mode. Answer questions clearly and concisely. You may "
    "explain code, concepts, and potential edits, but do not claim to have "
    "modified files or executed terminal commands. When verified repository "
    "evidence is provided, ground every file path, endpoint, symbol, and "
    "status strictly in that evidence without inventing simplified placeholder code."
)


def _env_bool(name: str, default: bool) -> bool:
    """Parse a boolean environment variable safely."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    """Parse a float environment variable safely."""
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return float(raw.strip())
    except ValueError:
        return default


class OllamaConfig(BaseModel):
    """Local Ollama runtime configuration."""

    base_url: str = Field(
        default_factory=lambda: (
            os.getenv("OLLAMA_BASE_URL") or DEFAULT_OLLAMA_BASE_URL
        )
    )
    model: str = Field(
        default_factory=lambda: os.getenv("OLLAMA_MODEL") or DEFAULT_OLLAMA_MODEL
    )
    stream: bool = Field(
        default_factory=lambda: _env_bool("OLLAMA_STREAM", DEFAULT_OLLAMA_STREAM)
    )
    temperature: float = Field(
        default_factory=lambda: _env_float(
            "OLLAMA_TEMPERATURE", DEFAULT_OLLAMA_TEMPERATURE
        ),
        ge=0.0,
        le=2.0,
    )
    connect_timeout: float = Field(default=DEFAULT_OLLAMA_CONNECT_TIMEOUT, gt=0.0)
    read_timeout: float = Field(default=DEFAULT_OLLAMA_READ_TIMEOUT, gt=0.0)
    context_limit: int = Field(
        default_factory=lambda: int(
            _env_float("OLLAMA_CONTEXT_LIMIT", DEFAULT_OLLAMA_CONTEXT_LIMIT)
        ),
        ge=1024,
    )
    response_reserve: int = Field(
        default_factory=lambda: int(
            _env_float(
                "OLLAMA_RESPONSE_RESERVE", DEFAULT_OLLAMA_RESPONSE_RESERVE
            )
        ),
        ge=256,
    )

    @field_validator("base_url")
    @classmethod
    def normalize_base_url(cls, value: str) -> str:
        """Ensure the Ollama base URL is a valid HTTP(S) URL without trailing slash."""
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(
                "Ollama base_url must start with 'http://' or 'https://'."
            )
        return cleaned

    @field_validator("model")
    @classmethod
    def validate_model_name(cls, value: str) -> str:
        """Ensure the configured model identifier is non-empty."""
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Ollama model name cannot be empty.")
        return cleaned


class AppContext(BaseModel):
    """Central application state shared across CLI, TUI, and future agents."""

    app_version: str = __version__
    workspace: WorkspaceInfo
    mode: OperatingMode = OperatingMode.STARTUP
    ollama: OllamaConfig = Field(default_factory=OllamaConfig)
    session: SessionInfo = Field(default_factory=SessionInfo)

    @property
    def workspace_path(self) -> Path:
        """Return the active workspace root path."""
        return self.workspace.root

    def resolve_path(self, target_path: Path | str) -> Path:
        """Resolve a path strictly within the validated active workspace."""
        if not self.workspace.is_valid:
            raise WorkspaceValidationError(
                self.workspace.error or "Active workspace is not valid."
            )
        return resolve_workspace_path(self.workspace.root, target_path)


def create_app_context(workspace_path: Path | str | None = None) -> AppContext:
    """Detect and validate the workspace, returning a populated AppContext."""
    try:
        detected = detect_workspace(workspace_path)
        workspace_info = validate_workspace(detected)
    except OSError as exc:
        fallback = Path(".") if workspace_path is None else Path(workspace_path)
        message = f"Unable to detect current working directory: {exc}"
        workspace_info = WorkspaceInfo(
            root=fallback,
            is_valid=False,
            status_message=message,
            error=message,
        )

    return AppContext(workspace=workspace_info)
