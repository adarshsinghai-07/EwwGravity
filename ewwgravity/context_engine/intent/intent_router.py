"""Confidence-aware IntentRouter and application-controlled ToolRouter."""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from ewwgravity.context_engine.intent.deterministic_detector import (
    DeterministicDetector,
)
from ewwgravity.context_engine.intent.entity_extractor import EntityExtractor
from ewwgravity.context_engine.intent.exceptions import IntentError
from ewwgravity.context_engine.intent.intent_cache import IntentCache
from ewwgravity.context_engine.intent.intent_models import (
    DeterministicResult,
    ExtractedEntities,
    IntentClassification,
    IntentConfig,
    RoutingDecision,
    ToolAction,
)
from ewwgravity.context_engine.intent.llm_intent_classifier import LLMIntentClassifier
from ewwgravity.context_engine.models import DetectedIntent, IntentType

if TYPE_CHECKING:
    from ewwgravity.core.ollama_client import OllamaClient

_INTENT_TO_TOOL: dict[IntentType, ToolAction] = {
    IntentType.SHOW_COMPLETE_FILE: ToolAction.READ_COMPLETE_SOURCE,
    IntentType.EXPLAIN_FILE: ToolAction.EXPLAIN_FILE_CONTEXT,
    IntentType.EXPLAIN_SYMBOL: ToolAction.EXPLAIN_SYMBOL_CONTEXT,
    IntentType.SUMMARIZE_FILE: ToolAction.SUMMARIZE_FILE_CONTEXT,
    IntentType.SUMMARIZE_PROJECT: ToolAction.SUMMARIZE_PROJECT_CONTEXT,
    IntentType.SEARCH_CODE: ToolAction.SEARCH_PROJECT_CODE,
    IntentType.GENERAL_QUESTION: ToolAction.NORMAL_CHAT,
}


class ToolRouter:
    """Maps validated IntentType values strictly to predefined internal operations."""

    @staticmethod
    def resolve_tool_action(intent_type: IntentType) -> ToolAction:
        """Return the safe application-controlled action for a validated intent."""
        return _INTENT_TO_TOOL.get(intent_type, ToolAction.NORMAL_CHAT)


class IntentRouter:
    """Coordinates deterministic detection, Ollama classification, cache, and routing."""

    def __init__(
        self,
        *,
        config: IntentConfig | None = None,
        deterministic_detector: DeterministicDetector | None = None,
        entity_extractor: EntityExtractor | None = None,
        classifier: LLMIntentClassifier | None = None,
        cache: IntentCache | None = None,
    ) -> None:
        self.config = config or IntentConfig()
        self.entity_extractor = (
            entity_extractor if entity_extractor is not None else EntityExtractor()
        )
        self.deterministic_detector = (
            deterministic_detector
            if deterministic_detector is not None
            else DeterministicDetector(entity_extractor=self.entity_extractor)
        )
        self.classifier = (
            classifier
            if classifier is not None
            else LLMIntentClassifier(config=self.config)
        )
        self.cache = cache if cache is not None else IntentCache(config=self.config)
        self.tool_router = ToolRouter()

    async def route(
        self,
        query: str,
        *,
        previous_file: str | None = None,
        mode: str = "chat",
        workspace_root: str = "",
        ollama_client: OllamaClient | None = None,
        allow_llm: bool = True,
        conversation_context: str | None = None,
    ) -> RoutingDecision:
        """Determine final validated intent, entities, and ToolAction."""
        started = time.perf_counter()
        det = self.deterministic_detector.detect(query, previous_file=previous_file)

        # Case A: Clear deterministic recognition -> skip Ollama classification entirely.
        if not det.needs_llm_classification or not allow_llm:
            return self._finalize_decision(
                det=det,
                strategy="deterministic",
                used_llm=False,
                cache_hit=False,
                started=started,
            )

        cache_key = self.cache.build_key(
            query=query,
            mode=mode,
            previous_file=previous_file,
            workspace_root=workspace_root,
            conversation_context=conversation_context,
        )
        cached = self.cache.get(cache_key)
        if cached is not None:
            return self._apply_llm_classification(
                query=query,
                det=det,
                classification=cached,
                previous_file=previous_file,
                strategy="cached",
                used_llm=False,
                cache_hit=True,
                started=started,
            )

        # Case D (client missing) -> deterministic / safe clarification fallback.
        if ollama_client is None:
            return self._fallback_when_unavailable(
                det=det,
                reason="Local Ollama client is not available for intent classification.",
                started=started,
            )

        # Case B: Ambiguous natural-language prompt -> call Ollama Intent Classifier.
        try:
            classification = await self.classifier.classify(
                query,
                ollama_client=ollama_client,
                deterministic_hint=det.intent,
                previous_file=previous_file,
                conversation_context=conversation_context,
            )
        except IntentError as exc:
            # Never cache failed classifications; gracefully degrade to Case D.
            return self._fallback_when_unavailable(
                det=det,
                reason=str(exc),
                started=started,
            )

        self.cache.put(cache_key, classification)
        return self._apply_llm_classification(
            query=query,
            det=det,
            classification=classification,
            previous_file=previous_file,
            strategy="llm_classified",
            used_llm=True,
            cache_hit=False,
            started=started,
        )

    def _apply_llm_classification(
        self,
        *,
        query: str,
        det: DeterministicResult,
        classification: IntentClassification,
        previous_file: str | None,
        strategy: str,
        used_llm: bool,
        cache_hit: bool,
        started: float,
    ) -> RoutingDecision:
        """Merge LLM classification with safe entity rules and confidence thresholds."""
        merged_entities = self.entity_extractor.merge_with_llm(
            det.entities,
            classification,
            previous_file=previous_file,
        )

        chosen_intent = classification.intent
        requires_complete = chosen_intent == IntentType.SHOW_COMPLETE_FILE

        # Case C: Guard against incomplete or very low-confidence outcomes.
        if classification.confidence < self.config.min_llm_confidence:
            return RoutingDecision(
                intent=det.intent,
                tool_action=self.tool_router.resolve_tool_action(det.intent.intent),
                strategy="clarification_required",
                used_llm=used_llm,
                cache_hit=cache_hit,
                needs_clarification=True,
                clarification_message=(
                    "I want to make sure I inspect the right part of your project. "
                    "Could you clarify whether you want a specific file, symbol, or a project-wide search?"
                ),
                classification_reason=classification.reason or det.ambiguity_reason,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )

        if (
            chosen_intent
            in {IntentType.EXPLAIN_FILE, IntentType.SUMMARIZE_FILE, IntentType.SHOW_COMPLETE_FILE}
            and not (merged_entities.filename or merged_entities.relative_path)
            and not merged_entities.search_terms
        ):
            return RoutingDecision(
                intent=det.intent,
                tool_action=ToolAction.NORMAL_CHAT,
                strategy="clarification_required",
                used_llm=used_llm,
                cache_hit=cache_hit,
                needs_clarification=True,
                clarification_message=(
                    "Which workspace file should I inspect? Please provide a filename or relative path."
                ),
                classification_reason=classification.reason,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )

        final_detected = DetectedIntent(
            intent=chosen_intent,
            raw_query=query.strip(),
            filename=merged_entities.filename,
            relative_path=merged_entities.relative_path,
            symbol_name=merged_entities.symbol_name,
            search_terms=merged_entities.search_terms,
            line_start=merged_entities.line_start,
            line_end=merged_entities.line_end,
            requires_complete_source=requires_complete,
            confidence=classification.confidence,
            used_previous_file=merged_entities.used_previous_file,
        )
        return RoutingDecision(
            intent=final_detected,
            tool_action=self.tool_router.resolve_tool_action(chosen_intent),
            strategy=strategy,  # type: ignore[arg-type]
            used_llm=used_llm,
            cache_hit=cache_hit,
            classification_reason=classification.reason or None,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    def _finalize_decision(
        self,
        *,
        det: DeterministicResult,
        strategy: str,
        used_llm: bool,
        cache_hit: bool,
        started: float,
    ) -> RoutingDecision:
        return RoutingDecision(
            intent=det.intent,
            tool_action=self.tool_router.resolve_tool_action(det.intent.intent),
            strategy=strategy,  # type: ignore[arg-type]
            used_llm=used_llm,
            cache_hit=cache_hit,
            classification_reason=det.ambiguity_reason,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )

    def _fallback_when_unavailable(
        self,
        *,
        det: DeterministicResult,
        reason: str,
        started: float,
    ) -> RoutingDecision:
        """Fall back safely when Ollama cannot classify an ambiguous request."""
        # If deterministic extracted meaningful search terms + project context cue, stay safe or clarify.
        entities: ExtractedEntities = det.entities
        if det.is_ambiguous and not entities.search_terms:
            return RoutingDecision(
                intent=det.intent,
                tool_action=ToolAction.NORMAL_CHAT,
                strategy="clarification_required",
                used_llm=False,
                needs_clarification=True,
                clarification_message=(
                    f"{reason} Please specify a filename, symbol name, or search topic."
                ),
                warning=reason,
                latency_ms=round((time.perf_counter() - started) * 1000, 2),
            )

        return RoutingDecision(
            intent=det.intent,
            tool_action=self.tool_router.resolve_tool_action(det.intent.intent),
            strategy="fallback",
            used_llm=False,
            warning=reason,
            classification_reason=det.ambiguity_reason,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
        )
