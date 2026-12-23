"""Conservative local token estimation and context-budget calculations."""

from __future__ import annotations

import math

from ewwgravity.core.context import (
    DEFAULT_OLLAMA_CONTEXT_LIMIT,
    DEFAULT_OLLAMA_RESPONSE_RESERVE,
    OllamaConfig,
)

# Conservative character-to-token ratio for code-heavy prompts.
CHARS_PER_TOKEN_CODE = 3.5
CHARS_PER_TOKEN_PROSE = 4.0
MESSAGE_OVERHEAD_TOKENS = 8


class TokenEstimator:
    """Estimates token counts locally without relying on external tokenizers."""

    def __init__(
        self,
        context_limit: int = DEFAULT_OLLAMA_CONTEXT_LIMIT,
        response_reserve: int = DEFAULT_OLLAMA_RESPONSE_RESERVE,
    ) -> None:
        if context_limit < 512:
            raise ValueError("context_limit must be at least 512 tokens.")
        if response_reserve < 128 or response_reserve >= context_limit:
            raise ValueError(
                "response_reserve must be at least 128 and smaller than context_limit."
            )
        self.context_limit = context_limit
        self.response_reserve = response_reserve

    @classmethod
    def from_ollama_config(cls, config: OllamaConfig) -> TokenEstimator:
        """Create a TokenEstimator aligned with the active OllamaConfig."""
        return cls(
            context_limit=config.context_limit,
            response_reserve=config.response_reserve,
        )

    def estimate_text(self, text: str, *, is_code: bool = True) -> int:
        """Return a conservative upper-bound token estimate for text."""
        if not text:
            return 0
        divisor = CHARS_PER_TOKEN_CODE if is_code else CHARS_PER_TOKEN_PROSE
        # Include line breaks explicitly because code formatting creates extra tokens.
        line_bonus = text.count("\n") // 2
        return max(1, math.ceil(len(text) / divisor) + line_bonus)

    def estimate_messages(self, messages: list[dict[str, str]]) -> int:
        """Estimate total tokens across a sequence of chat messages."""
        total = 0
        for msg in messages:
            content = msg.get("content", "")
            total += MESSAGE_OVERHEAD_TOKENS + self.estimate_text(content, is_code=True)
        return total

    def available_for_context(
        self,
        *,
        system_base_tokens: int = 0,
        history_tokens: int = 0,
        user_query_tokens: int = 0,
    ) -> int:
        """Return remaining tokens safe to allocate for retrieved code context."""
        used = (
            self.response_reserve
            + system_base_tokens
            + history_tokens
            + user_query_tokens
            + 64  # safety margin for framing headers
        )
        return max(0, self.context_limit - used)

    def fits_budget(self, total_tokens: int) -> bool:
        """Check whether total_tokens leaves room for response_reserve."""
        return (total_tokens + self.response_reserve) <= self.context_limit
