"""Bounded TTL + LRU intent cache keyed by prompt and session context."""

from __future__ import annotations

import time
from collections import OrderedDict

from ewwgravity.context_engine.intent.intent_models import (
    IntentClassification,
    IntentConfig,
)
from ewwgravity.context_engine.models import IntentType

CacheKey = tuple[str, str, str, str, str, str, str]


class IntentCache:
    """In-memory bounded cache storing only validated LLM classification results."""

    def __init__(
        self,
        config: IntentConfig | None = None,
        *,
        clock: object | None = None,
    ) -> None:
        cfg = config or IntentConfig()
        self.max_entries = cfg.cache_max_entries
        self.ttl_seconds = cfg.cache_ttl_seconds
        self.schema_version = cfg.schema_version
        self._now = clock if callable(clock) else time.monotonic
        self._entries: OrderedDict[CacheKey, tuple[float, IntentClassification]] = (
            OrderedDict()
        )
        self._intents_sig = ",".join(sorted(item.value for item in IntentType))

    def build_key(
        self,
        *,
        query: str,
        mode: str,
        previous_file: str | None,
        workspace_root: str,
        conversation_context: str | None = None,
    ) -> CacheKey:
        """Build a context-sensitive normalized cache key."""
        normalized_query = " ".join(query.strip().lower().split())
        normalized_conv = (
            " ".join(conversation_context.strip().lower().split())[:200]
            if conversation_context
            else ""
        )
        return (
            normalized_query,
            mode.lower(),
            previous_file or "",
            workspace_root,
            normalized_conv,
            self.schema_version,
            self._intents_sig,
        )

    def get(self, key: CacheKey) -> IntentClassification | None:
        """Return a non-expired cached IntentClassification, or None."""
        entry = self._entries.get(key)
        if entry is None:
            return None
        expires_at, classification = entry
        if self._now() >= expires_at:
            self._entries.pop(key, None)
            return None
        self._entries.move_to_end(key)
        return classification.model_copy(deep=True)

    def put(self, key: CacheKey, classification: IntentClassification) -> None:
        """Store a validated IntentClassification with expiration and LRU eviction."""
        expires_at = self._now() + self.ttl_seconds
        if key in self._entries:
            self._entries.move_to_end(key)
        self._entries[key] = (expires_at, classification.model_copy(deep=True))
        while len(self._entries) > self.max_entries:
            self._entries.popitem(last=False)

    def clear(self) -> None:
        """Clear all cached classifications."""
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
