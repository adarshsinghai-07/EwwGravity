"""Custom exceptions for the EWW Gravity Project Context Engine."""

from __future__ import annotations


class ContextEngineError(Exception):
    """Base exception for all Project Context Engine failures."""


class WorkspaceBoundaryError(ContextEngineError):
    """Raised when a requested path resolves outside the active workspace."""


class SensitiveFileAccessError(ContextEngineError):
    """Raised when attempting to read or expose a sensitive project file."""


class FileResolutionError(ContextEngineError):
    """Raised when a requested file cannot be found or accessed safely."""


class AmbiguousFileError(FileResolutionError):
    """Raised when multiple files match an ambiguous filename query."""

    def __init__(self, filename: str, matches: list[str]) -> None:
        self.filename = filename
        self.matches = matches
        super().__init__(
            f"Multiple workspace files match '{filename}': {', '.join(matches)}"
        )


class BinaryFileError(ContextEngineError):
    """Raised when attempting text inspection on a binary or unsupported file."""


class ContextBudgetExceededError(ContextEngineError):
    """Raised when required prompt data exceeds the available context budget."""
