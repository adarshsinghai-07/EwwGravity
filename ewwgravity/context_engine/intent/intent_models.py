"""Pydantic schemas and routing models for hybrid intent detection."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from ewwgravity.context_engine.models import DetectedIntent, IntentType

MAX_SEARCH_TERMS = 12
MAX_SEARCH_TERM_LEN = 64
MAX_FILE_REF_LEN = 260
MAX_SYMBOL_NAME_LEN = 120
MAX_REASON_LEN = 400


class ToolAction(str, Enum):
    """Application-controlled operations mapped from validated user intents."""

    READ_COMPLETE_SOURCE = "read_complete_source"
    EXPLAIN_FILE_CONTEXT = "explain_file_context"
    EXPLAIN_SYMBOL_CONTEXT = "explain_symbol_context"
    SUMMARIZE_FILE_CONTEXT = "summarize_file_context"
    SUMMARIZE_PROJECT_CONTEXT = "summarize_project_context"
    SEARCH_PROJECT_CODE = "search_project_code"
    NORMAL_CHAT = "normal_chat"


class IntentConfig(BaseModel):
    """Configuration thresholds, timeouts, and cache policy for intent routing."""

    min_deterministic_confidence: float = Field(default=0.85, ge=0.0, le=1.0)
    min_llm_confidence: float = Field(default=0.55, ge=0.0, le=1.0)
    classification_timeout_seconds: float = Field(default=8.0, ge=0.5, le=60.0)
    cache_max_entries: int = Field(default=128, ge=1, le=2048)
    cache_ttl_seconds: float = Field(default=600.0, ge=5.0, le=86400.0)
    schema_version: str = "14.0"


class ExtractedEntities(BaseModel):
    """Entities deterministically extracted or merged from a user request."""

    filename: str | None = None
    relative_path: str | None = None
    symbol_name: str | None = None
    line_start: int | None = None
    line_end: int | None = None
    search_terms: list[str] = Field(default_factory=list)
    references_previous_file: bool = False
    used_previous_file: bool = False


class DeterministicResult(BaseModel):
    """First-stage deterministic classification outcome."""

    intent: DetectedIntent
    entities: ExtractedEntities
    is_ambiguous: bool = False
    needs_llm_classification: bool = False
    ambiguity_reason: str | None = None


class IntentClassification(BaseModel):
    """Strict Pydantic schema for local Ollama intent classification JSON."""

    model_config = ConfigDict(extra="ignore")

    intent: IntentType
    file_reference: str | None = None
    symbol_name: str | None = None
    search_terms: list[str] = Field(default_factory=list)
    requires_project_context: bool = False
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str = ""

    @field_validator("file_reference", mode="before")
    @classmethod
    def _clean_file_reference(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip().strip("`'\"")
        if not text or text.lower() in {"null", "none", "n/a"}:
            return None
        return text[:MAX_FILE_REF_LEN]

    @field_validator("symbol_name", mode="before")
    @classmethod
    def _clean_symbol_name(cls, value: object) -> str | None:
        if value is None:
            return None
        text = str(value).strip().strip("`'\"")
        if not text or text.lower() in {"null", "none", "n/a"}:
            return None
        return text[:MAX_SYMBOL_NAME_LEN]

    @field_validator("search_terms", mode="before")
    @classmethod
    def _clean_search_terms(cls, value: object) -> list[str]:
        if not isinstance(value, list):
            return []
        cleaned: list[str] = []
        seen: set[str] = set()
        for item in value:
            term = str(item).strip()[:MAX_SEARCH_TERM_LEN]
            if term and term.lower() not in seen:
                seen.add(term.lower())
                cleaned.append(term)
            if len(cleaned) >= MAX_SEARCH_TERMS:
                break
        return cleaned

    @field_validator("reason", mode="before")
    @classmethod
    def _clean_reason(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()[:MAX_REASON_LEN]


class RoutingDecision(BaseModel):
    """Complete intent detection, tool routing, and diagnostics summary."""

    intent: DetectedIntent
    tool_action: ToolAction
    strategy: Literal[
        "deterministic",
        "llm_classified",
        "cached",
        "fallback",
        "clarification_required",
    ]
    used_llm: bool = False
    cache_hit: bool = False
    needs_clarification: bool = False
    clarification_message: str | None = None
    warning: str | None = None
    classification_reason: str | None = None
    latency_ms: float = 0.0
