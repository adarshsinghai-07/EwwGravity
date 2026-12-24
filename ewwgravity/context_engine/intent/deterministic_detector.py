"""Deterministic first-stage intent detector for clear code and file requests."""

from __future__ import annotations

import re

from ewwgravity.context_engine.intent.entity_extractor import EntityExtractor
from ewwgravity.context_engine.intent.intent_models import DeterministicResult
from ewwgravity.context_engine.models import DetectedIntent, IntentType

_COMPLETE_SOURCE_PHRASES = (
    "complete code",
    "full code",
    "entire code",
    "whole code",
    "complete source",
    "full source",
    "entire source",
    "complete file",
    "full file",
    "whole file",
    "show all of",
    "print the file",
    "print complete",
)

_DIRECT_CODE_PHRASES = (
    "give me the code of",
    "show me the code of",
    "code of ",
    "source of ",
    "contents of ",
    "content of ",
)

_EXPLAIN_BLOCKERS = (
    "explain",
    "describe",
    "analyze",
    "analyse",
    "review",
    "what does",
    "summarize",
)

_PROJECT_SUMMARY_PHRASES = (
    "summarize the project",
    "summarize this project",
    "summarize complete architecture",
    "summarize the complete architecture",
    "complete architecture of this project",
    "architecture of this project",
    "project architecture",
    "explain this project",
    "explain the project",
    "explain me about this project",
    "explain about this project",
    "overview of this project",
    "overview of the project",
    "how this project works",
    "how does this project work",
    "what does this project do",
    "describe this project",
)

_SUMMARIZE_FILE_PHRASES = (
    "summarize",
    "summary of",
    "explain the entire",
    "explain entire",
    "explain whole",
    "overview of",
    "high level of",
)

_SEARCH_PHRASES = (
    "find where",
    "where is",
    "where are",
    "search for",
    "locate ",
    "which file",
    "across the project",
    "give me the flow",
    "flow of",
    "how does",
    "how do",
)

_SEARCH_CONTEXT_HINTS = (
    "project",
    "where",
    "find",
    "locate",
    "across",
    "functionality",
    "connection",
    "database",
    "auth",
    "login",
    "api",
    "endpoint",
    "route",
    "flow",
)

_AMBIGUOUS_PROJECT_CUES = (
    "this app",
    "this application",
    "the application",
    "this project",
    "the project",
    "codebase",
    "repository",
    "this repo",
    "in here",
    "starts",
    "startup",
    "initialize",
    "initialization",
    "authentication",
    "authenticate",
    "logs in",
    "login",
    "credentials",
    "database",
    "connect to",
    "responsible for",
    "what happens when",
    "find the function",
    "which function",
    "which module",
    "endpoint",
    "route",
    "handler",
    "functionality",
    "api",
    "middleware",
    "refund",
    "called",
    "invoked",
    "starting to end",
    "start to end",
    "start to finish",
    "lifecycle",
    "workflow",
    "placed",
    "checkout",
    "order",
    "payment",
    "booking",
    "notification",
    "kitchen",
)

_FLOW_LIFECYCLE_PHRASES = (
    "starting to end",
    "start to end",
    "start to finish",
    "beginning to end",
    "end to end",
    "end-to-end",
    "from start to",
    "step by step",
    "step-by-step",
    "complete flow",
    "full flow",
    "entire flow",
    "lifecycle of",
)

_API_ENTITY_RE = re.compile(r"\b(?:api|apis|endpoint|endpoints|route|routes)\b", re.IGNORECASE)
_API_ACTION_RE = re.compile(
    r"\b(?:how|work|works|working|flow|trace|explain|handle|handles|handled|process|processes|when|where)\b",
    re.IGNORECASE,
)
_CONCEPTUAL_BLOCKERS = (
    "what is ",
    "what are ",
    "in general",
    "difference between ",
    "definition of ",
)


class DeterministicDetector:
    """Fast regex and phrase-based first-stage intent detector (zero LLM calls)."""

    def __init__(self, entity_extractor: EntityExtractor | None = None) -> None:
        self.entity_extractor = entity_extractor or EntityExtractor()

    def detect(
        self,
        query: str,
        *,
        previous_file: str | None = None,
    ) -> DeterministicResult:
        """Analyze query deterministically and signal when LLM disambiguation helps."""
        raw_query = query.strip()
        lowered = raw_query.lower()
        entities = self.entity_extractor.extract(raw_query, previous_file=previous_file)

        if not raw_query:
            return DeterministicResult(
                intent=DetectedIntent(
                    intent=IntentType.GENERAL_QUESTION,
                    raw_query=raw_query,
                    confidence=1.0,
                ),
                entities=entities,
            )

        has_file = bool(entities.filename or entities.relative_path)
        has_explain_verb = any(word in lowered for word in _EXPLAIN_BLOCKERS)

        # 1. Explicit complete-source or line-range display request
        wants_complete = any(phrase in lowered for phrase in _COMPLETE_SOURCE_PHRASES)
        wants_direct_code = any(phrase in lowered for phrase in _DIRECT_CODE_PHRASES)
        wants_show_lines = (
            entities.line_start is not None
            and any(verb in lowered for verb in ("show ", "print ", "display "))
            and not has_explain_verb
        )
        if has_file and (wants_complete or (wants_direct_code and not has_explain_verb) or wants_show_lines):
            return DeterministicResult(
                intent=DetectedIntent(
                    intent=IntentType.SHOW_COMPLETE_FILE,
                    raw_query=raw_query,
                    filename=entities.filename,
                    relative_path=entities.relative_path,
                    symbol_name=entities.symbol_name,
                    search_terms=entities.search_terms,
                    line_start=entities.line_start,
                    line_end=entities.line_end,
                    requires_complete_source=True,
                    confidence=0.98,
                    used_previous_file=entities.used_previous_file,
                ),
                entities=entities,
            )

        # 2. Whole-project summary / architecture request (only when no specific file named)
        if not has_file and any(phrase in lowered for phrase in _PROJECT_SUMMARY_PHRASES):
            return DeterministicResult(
                intent=DetectedIntent(
                    intent=IntentType.SUMMARIZE_PROJECT,
                    raw_query=raw_query,
                    search_terms=entities.search_terms,
                    confidence=0.95,
                ),
                entities=entities,
            )

        # 3. Specific symbol explanation request
        if entities.symbol_name and entities.symbol_name.lower() not in {
            "project",
            "file",
            "code",
            "architecture",
        }:
            return DeterministicResult(
                intent=DetectedIntent(
                    intent=IntentType.EXPLAIN_SYMBOL,
                    raw_query=raw_query,
                    filename=entities.filename,
                    relative_path=entities.relative_path,
                    symbol_name=entities.symbol_name,
                    search_terms=entities.search_terms,
                    line_start=entities.line_start,
                    line_end=entities.line_end,
                    confidence=0.95,
                    used_previous_file=entities.used_previous_file,
                ),
                entities=entities,
            )

        # 4. File-level summary ("summarize main.py", "explain the entire main.py")
        if has_file and any(phrase in lowered for phrase in _SUMMARIZE_FILE_PHRASES):
            return DeterministicResult(
                intent=DetectedIntent(
                    intent=IntentType.SUMMARIZE_FILE,
                    raw_query=raw_query,
                    filename=entities.filename,
                    relative_path=entities.relative_path,
                    search_terms=entities.search_terms,
                    line_start=entities.line_start,
                    line_end=entities.line_end,
                    confidence=0.93,
                    used_previous_file=entities.used_previous_file,
                ),
                entities=entities,
            )

        # 5. Explanation or inspection of a named file (including line ranges)
        if has_file:
            return DeterministicResult(
                intent=DetectedIntent(
                    intent=IntentType.EXPLAIN_FILE,
                    raw_query=raw_query,
                    filename=entities.filename,
                    relative_path=entities.relative_path,
                    search_terms=entities.search_terms,
                    line_start=entities.line_start,
                    line_end=entities.line_end,
                    confidence=0.93,
                    used_previous_file=entities.used_previous_file,
                ),
                entities=entities,
            )

        # 6. Clear keyword project search ("find where the database connection is initialized",
        #    casual workspace API questions like "how the create order api work",
        #    or start-to-end lifecycle flow questions)
        is_conceptual = any(blocker in lowered for blocker in _CONCEPTUAL_BLOCKERS)
        is_explicit_search = any(phrase in lowered for phrase in _SEARCH_PHRASES) and any(
            hint in lowered for hint in _SEARCH_CONTEXT_HINTS
        )
        is_casual_api_work_query = (
            bool(_API_ENTITY_RE.search(lowered))
            and bool(_API_ACTION_RE.search(lowered))
            and not is_conceptual
        )
        is_flow_lifecycle_query = (
            any(phrase in lowered for phrase in _FLOW_LIFECYCLE_PHRASES)
            and not is_conceptual
        )
        if is_explicit_search or is_casual_api_work_query or is_flow_lifecycle_query:
            return DeterministicResult(
                intent=DetectedIntent(
                    intent=IntentType.SEARCH_CODE,
                    raw_query=raw_query,
                    search_terms=entities.search_terms,
                    confidence=0.88,
                ),
                entities=entities,
            )

        # 7. Check whether general fallback is actually an ambiguous conceptual project query
        has_ambiguous_cue = (
            any(cue in lowered for cue in _AMBIGUOUS_PROJECT_CUES)
            or entities.references_previous_file
        ) and not is_conceptual
        return DeterministicResult(
            intent=DetectedIntent(
                intent=IntentType.GENERAL_QUESTION,
                raw_query=raw_query,
                search_terms=entities.search_terms,
                confidence=0.45 if has_ambiguous_cue else 0.92,
            ),
            entities=entities,
            is_ambiguous=has_ambiguous_cue,
            needs_llm_classification=has_ambiguous_cue,
            ambiguity_reason=(
                "Natural-language phrasing appears related to project behavior without an explicit file."
                if has_ambiguous_cue
                else None
            ),
        )
