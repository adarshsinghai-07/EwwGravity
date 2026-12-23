"""Workspace detection, validation, and path isolation for EWW Gravity."""

import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict


class WorkspaceError(Exception):
    """Base exception for workspace management errors."""


class WorkspaceValidationError(WorkspaceError):
    """Raised when a workspace directory is missing, invalid, or inaccessible."""


class PathTraversalError(WorkspaceError):
    """Raised when a path escapes the active workspace root."""


class WorkspaceInfo(BaseModel):
    """Validated metadata describing the active project workspace."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    root: Path
    is_valid: bool
    status_message: str
    error: str | None = None


def detect_workspace(target_path: Path | str | None = None) -> Path:
    """Detect and resolve the active workspace directory.

    Uses ``Path.cwd()`` when ``target_path`` is omitted and never falls back to
    the EWW Gravity package installation directory.
    """
    raw_path = Path.cwd() if target_path is None else Path(target_path)
    return raw_path.resolve()


def validate_workspace(workspace_path: Path | str) -> WorkspaceInfo:
    """Validate that a workspace directory exists and is accessible.

    Does not create or modify any files or directories in the target workspace.
    """
    try:
        resolved = Path(workspace_path).resolve()
    except OSError as exc:
        message = f"Unable to resolve workspace path '{workspace_path}': {exc}"
        return WorkspaceInfo(
            root=Path(workspace_path),
            is_valid=False,
            status_message=message,
            error=message,
        )

    if not resolved.exists():
        message = f"Workspace directory does not exist: {resolved}"
        return WorkspaceInfo(
            root=resolved,
            is_valid=False,
            status_message=message,
            error=message,
        )

    if not resolved.is_dir():
        message = f"Workspace path is not a directory: {resolved}"
        return WorkspaceInfo(
            root=resolved,
            is_valid=False,
            status_message=message,
            error=message,
        )

    try:
        with os.scandir(resolved) as entries:
            next(entries, None)
    except PermissionError:
        message = f"Permission denied accessing workspace directory: {resolved}"
        return WorkspaceInfo(
            root=resolved,
            is_valid=False,
            status_message=message,
            error=message,
        )
    except OSError as exc:
        message = f"Workspace directory is not accessible ({resolved}): {exc}"
        return WorkspaceInfo(
            root=resolved,
            is_valid=False,
            status_message=message,
            error=message,
        )

    return WorkspaceInfo(
        root=resolved,
        is_valid=True,
        status_message="Workspace detected and accessible.",
        error=None,
    )


def resolve_workspace_path(
    workspace_root: Path | str,
    target_path: Path | str,
) -> Path:
    """Resolve ``target_path`` relative to ``workspace_root`` with isolation.

    Rejects any absolute or relative path that resolves outside the workspace
    root, preventing directory traversal.
    """
    root = Path(workspace_root).resolve()
    candidate = Path(target_path)

    resolved = (
        candidate.resolve()
        if candidate.is_absolute()
        else (root / candidate).resolve()
    )

    if not resolved.is_relative_to(root):
        raise PathTraversalError(
            f"Path '{target_path}' escapes active workspace '{root}'."
        )

    return resolved
