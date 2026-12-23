"""Hybrid IntentDetector coordinating deterministic rules, Ollama, cache, and routing."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ewwgravity.context_engine.intent.deterministic_detector import (
    DeterministicDetector,
)
from ewwgravity.context_engine.intent.entity_extractor import EntityExtractor
from ewwgravity.context_engine.intent.intent_cache import IntentCache
from ewwgravity.context_engine.intent.intent_models import IntentConfig, RoutingDecision
from ewwgravity.context_engine.intent.intent_router import IntentRouter
from ewwgravity.context_engine.models import DetectedIntent

if TYPE_CHECKING:
    from ewwgravity.core.ollama_client import OllamaClient


class IntentDetector:
    """Central entry point for deterministic + hybrid Ollama intent detection."""

    def __init__(
        self,
        *,
        config: IntentConfig | None = None,
        cache: IntentCache | None = None,
        router: IntentRouter | None = None,
    ) -> None:
        self.config = config or IntentConfig()
        self.entity_extractor = EntityExtractor()
        self.deterministic_detector = DeterministicDetector(
            entity_extractor=self.entity_extractor
        )
        self.cache = cache if cache is not None else IntentCache(config=self.config)
        self.router = (
            router
            if router is not None
            else IntentRouter(
                config=self.config,
                deterministic_detector=self.deterministic_detector,
                entity_extractor=self.entity_extractor,
                cache=self.cache,
            )
        )

    def detect(
        self,
        query: str,
        *,
        previous_file: str | None = None,
    ) -> DetectedIntent:
        """Detect intent deterministically without calling Ollama."""
        return self.deterministic_detector.detect(
            query, previous_file=previous_file
        ).intent

    async def detect_hybrid(
        self,
        query: str,
        *,
        previous_file: str | None = None,
        mode: str = "chat",
        workspace_root: str = "",
        ollama_client: OllamaClient | None = None,
        allow_llm_fallback: bool = True,
        conversation_context: str | None = None,
    ) -> RoutingDecision:
        """Run deterministic-first hybrid detection with caching and ToolRouter output."""
        return await self.router.route(
            query,
            previous_file=previous_file,
            mode=mode,
            workspace_root=workspace_root,
            ollama_client=ollama_client,
            allow_llm=allow_llm_fallback,
            conversation_context=conversation_context,
        )

    async def detect_async(
        self,
        query: str,
        *,
        previous_file: str | None = None,
        ollama_client: OllamaClient | None = None,
        allow_llm_fallback: bool = False,
        mode: str = "chat",
        workspace_root: str = "",
        conversation_context: str | None = None,
    ) -> DetectedIntent:
        """Async compatibility entrypoint returning DetectedIntent."""
        decision = await self.detect_hybrid(
            query,
            previous_file=previous_file,
            mode=mode,
            workspace_root=workspace_root,
            ollama_client=ollama_client,
            allow_llm_fallback=allow_llm_fallback,
            conversation_context=conversation_context,
        )
        return decision.intent
