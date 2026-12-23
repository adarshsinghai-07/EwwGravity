"""Exceptions for the Phase 14 Hybrid Intent Detection subsystem."""

from __future__ import annotations

from ewwgravity.context_engine.exceptions import ContextEngineError


class IntentError(ContextEngineError):
    """Base exception for hybrid intent detection and routing."""


class IntentClassificationError(IntentError):
    """Raised when local LLM intent classification fails unexpectedly."""


class IntentValidationError(IntentError):
    """Raised when a model classification payload fails schema validation."""


class IntentTimeoutError(IntentError):
    """Raised when local LLM intent classification exceeds its timeout."""
