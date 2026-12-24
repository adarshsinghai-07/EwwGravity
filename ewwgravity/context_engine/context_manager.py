"""Token-budgeted context assembly and multi-pass Map-Reduce summarization."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ewwgravity.context_engine.models import (
    ChunkSummary,
    CodeChunk,
    DetectedIntent,
    FileMetadata,
    FileStructure,
    IntentType,
    RankedChunk,
    RetrievalResult,
    TokenBudget,
)
from ewwgravity.context_engine.token_estimator import TokenEstimator
from ewwgravity.core.ollama_client import OllamaError, OllamaMessage

if TYPE_CHECKING:
    from ewwgravity.core.ollama_client import OllamaClient
    from ewwgravity.database.storage import WorkflowStorage

ProgressCallback = Callable[[str], Awaitable[None]]

CHUNK_MAP_SYSTEM_PROMPT = (
    "You are summarizing one source code chunk from a large file. "
    "Describe strictly what exists in the provided lines without guessing unseen code. "
    'Return ONLY JSON: {"summary": "concise explanation", "key_behaviors": ["item1", "item2"]}.'
)


class ContextManager:
    """Packs retrieved code into Ollama context limits and orchestrates Map-Reduce."""

    def __init__(
        self,
        estimator: TokenEstimator | None = None,
        *,
        large_file_line_threshold: int = 800,
        max_chunks_in_prompt: int = 12,
    ) -> None:
        self.estimator = estimator or TokenEstimator()
        self.large_file_line_threshold = large_file_line_threshold
        self.max_chunks_in_prompt = max_chunks_in_prompt

    def compute_budget(
        self,
        *,
        system_base_text: str,
        history_messages: list[dict[str, str]],
        user_query: str,
        used_context_tokens: int = 0,
    ) -> TokenBudget:
        """Compute token allocation preserving OllamaConfig.response_reserve."""
        system_tokens = self.estimator.estimate_text(system_base_text, is_code=False)
        history_tokens = self.estimator.estimate_messages(history_messages)
        query_tokens = self.estimator.estimate_text(user_query, is_code=False)
        available = self.estimator.available_for_context(
            system_base_tokens=system_tokens,
            history_tokens=history_tokens,
            user_query_tokens=query_tokens,
        )
        return TokenBudget(
            model_context_limit=self.estimator.context_limit,
            response_reserve=self.estimator.response_reserve,
            system_tokens=system_tokens,
            history_tokens=history_tokens,
            available_context_tokens=available,
            used_context_tokens=min(used_context_tokens, available),
        )

    def trim_history(
        self,
        history_messages: list[dict[str, str]],
        *,
        max_history_tokens: int,
    ) -> list[dict[str, str]]:
        """Keep the most recent messages fitting within max_history_tokens."""
        if max_history_tokens <= 0 or not history_messages:
            return []
        kept: list[dict[str, str]] = []
        running = 0
        for msg in reversed(history_messages):
            cost = self.estimator.estimate_messages([msg])
            if running + cost > max_history_tokens and kept:
                break
            if running + cost > max_history_tokens:
                continue
            kept.append(msg)
            running += cost
        kept.reverse()
        return kept

    def should_use_multi_pass(
        self,
        intent: DetectedIntent,
        metadata: FileMetadata | None,
        chunks: list[CodeChunk],
        available_context_tokens: int,
    ) -> bool:
        """Return True when whole-file comprehension exceeds a single prompt budget."""
        if metadata is None or not chunks:
            return False
        if intent.intent not in {IntentType.SUMMARIZE_FILE, IntentType.EXPLAIN_FILE}:
            return False
        if intent.line_start is not None or intent.symbol_name is not None:
            return False
        total_chunk_tokens = sum(c.estimated_tokens for c in chunks)
        return (
            metadata.line_count > self.large_file_line_threshold
            or total_chunk_tokens > available_context_tokens
        )

    async def summarize_chunks_multi_pass(
        self,
        chunks: list[CodeChunk],
        *,
        file_hash: str,
        ollama_client: OllamaClient | None,
        storage: WorkflowStorage | None = None,
        memory_cache: dict[tuple[str, str, str, str], ChunkSummary] | None = None,
        progress_callback: ProgressCallback | None = None,
        max_map_chunks: int = 40,
    ) -> list[ChunkSummary]:
        """Run Pass 1 Map summarization per chunk with hash caching and progress."""
        selected_chunks = self._sample_representative_chunks(chunks, max_map_chunks)
        total = len(selected_chunks)
        summaries: list[ChunkSummary] = []

        for index, chunk in enumerate(selected_chunks, start=1):
            cache_key = (chunk.relative_path, chunk.chunk_id, file_hash, chunk.chunk_hash)
            cached_summary: ChunkSummary | None = None

            if memory_cache is not None and cache_key in memory_cache:
                cached_summary = memory_cache[cache_key].model_copy(
                    update={"from_cache": True}
                )
            elif storage is not None:
                db_hit = storage.get_cached_chunk_summary(
                    chunk.relative_path, chunk.chunk_id, file_hash, chunk.chunk_hash
                )
                if db_hit is not None:
                    cached_summary = ChunkSummary(
                        chunk_id=chunk.chunk_id,
                        relative_path=chunk.relative_path,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        symbol_name=chunk.symbol_name,
                        summary=str(db_hit.get("summary", "")),
                        key_behaviors=[
                            str(b) for b in db_hit.get("key_behaviors", [])
                        ],
                        from_cache=True,
                    )

            if cached_summary is not None:
                summaries.append(cached_summary)
                if progress_callback is not None:
                    await progress_callback(
                        f"Summarizing large-file chunks... Processed: {index} / {total} chunks (cached)"
                    )
                continue

            generated = await self._summarize_single_chunk(chunk, ollama_client)
            summaries.append(generated)

            if memory_cache is not None:
                memory_cache[cache_key] = generated
            if storage is not None:
                storage.save_cached_chunk_summary(
                    chunk.relative_path,
                    chunk.chunk_id,
                    file_hash,
                    chunk.chunk_hash,
                    {
                        "summary": generated.summary,
                        "key_behaviors": generated.key_behaviors,
                    },
                )

            if progress_callback is not None:
                await progress_callback(
                    f"Summarizing large-file chunks... Processed: {index} / {total} chunks"
                )

        return summaries

    async def _summarize_single_chunk(
        self,
        chunk: CodeChunk,
        ollama_client: OllamaClient | None,
    ) -> ChunkSummary:
        """Summarize a single bounded chunk using local Ollama, with safe fallback."""
        label = chunk.symbol_name or f"lines {chunk.start_line}-{chunk.end_line}"
        fallback_summary = (
            f"Defines `{label}` in `{chunk.relative_path}` "
            f"(lines {chunk.start_line}-{chunk.end_line}, {chunk.estimated_tokens} est. tokens)."
        )
        if ollama_client is None:
            return ChunkSummary(
                chunk_id=chunk.chunk_id,
                relative_path=chunk.relative_path,
                start_line=chunk.start_line,
                end_line=chunk.end_line,
                symbol_name=chunk.symbol_name,
                summary=fallback_summary,
                key_behaviors=[],
                from_cache=False,
            )

        user_prompt = (
            f"File: {chunk.relative_path}\n"
            f"Symbol: {chunk.symbol_name or 'module_section'}\n"
            f"Lines: {chunk.start_line}-{chunk.end_line}\n\n"
            f"```code\n{chunk.content}\n```"
        )
        try:
            raw = await ollama_client.chat(
                [
                    OllamaMessage(role="system", content=CHUNK_MAP_SYSTEM_PROMPT),
                    OllamaMessage(role="user", content=user_prompt),
                ]
            )
            start = raw.find("{")
            end = raw.rfind("}")
            if start != -1 and end > start:
                parsed = json.loads(raw[start : end + 1])
                summary_text = str(parsed.get("summary", "")).strip()
                behaviors = [
                    str(item).strip()
                    for item in parsed.get("key_behaviors", [])
                    if str(item).strip()
                ]
                if summary_text:
                    return ChunkSummary(
                        chunk_id=chunk.chunk_id,
                        relative_path=chunk.relative_path,
                        start_line=chunk.start_line,
                        end_line=chunk.end_line,
                        symbol_name=chunk.symbol_name,
                        summary=summary_text,
                        key_behaviors=behaviors[:5],
                        from_cache=False,
                    )
            cleaned = raw.strip()
            if cleaned:
                return ChunkSummary(
                    chunk_id=chunk.chunk_id,
                    relative_path=chunk.relative_path,
                    start_line=chunk.start_line,
                    end_line=chunk.end_line,
                    symbol_name=chunk.symbol_name,
                    summary=cleaned[:400],
                    key_behaviors=[],
                    from_cache=False,
                )
        except (OllamaError, json.JSONDecodeError, TypeError, ValueError):
            pass

        return ChunkSummary(
            chunk_id=chunk.chunk_id,
            relative_path=chunk.relative_path,
            start_line=chunk.start_line,
            end_line=chunk.end_line,
            symbol_name=chunk.symbol_name,
            summary=fallback_summary,
            key_behaviors=[],
            from_cache=False,
        )

    def assemble_context_block(
        self,
        *,
        workspace_root: Path,
        intent: DetectedIntent,
        available_tokens: int,
        metadata: FileMetadata | None = None,
        structure: FileStructure | None = None,
        retrieval: RetrievalResult | None = None,
        chunk_summaries: list[ChunkSummary] | None = None,
        project_overview: str | None = None,
    ) -> tuple[str, int]:
        """Build a tightly budgeted, evidence-grounded context block for Ollama."""
        sections: list[str] = [
            "GROUNDED WORKSPACE CONTEXT (Read-Only Evidence):",
            f"Active Workspace: {workspace_root}",
            (
                "Grounding rules:\n"
                "- Base your answer strictly on the retrieved file evidence below.\n"
                "- Cite exact relative file paths and line ranges (e.g., main.py:10-42).\n"
                "- ONLY mention files, classes, and functions that appear verbatim below.\n"
                "- NEVER invent or assume unshown files or generic boilerplate modules.\n"
                "- If a symbol or detail is missing from the retrieved context, say so clearly."
            ),
        ]

        if metadata is not None:
            sections.append(
                f"Target File: {metadata.relative_path} | Language: {metadata.language} | "
                f"Lines: {metadata.line_count} | Size: {metadata.size_bytes} bytes | "
                f"Encoding: {metadata.encoding}"
            )

        if structure is not None:
            sections.append(self._format_structure_outline(structure))

        if project_overview:
            sections.append(project_overview)

        if retrieval and retrieval.missing_symbol:
            syms = ", ".join(retrieval.available_symbols[:25]) or "none detected"
            sections.append(
                f"NOTICE: Requested symbol '{retrieval.missing_symbol}' was NOT found. "
                f"Known symbols in file: {syms}"
            )

        used_tokens = self.estimator.estimate_text("\n\n".join(sections), is_code=True)
        remaining = max(0, available_tokens - used_tokens)

        if chunk_summaries:
            summary_lines = ["MULTI-PASS CHUNK SUMMARIES:"]
            for cs in chunk_summaries:
                line = (
                    f"- {cs.relative_path}:{cs.start_line}-{cs.end_line}"
                    f"{f' ({cs.symbol_name})' if cs.symbol_name else ''}: {cs.summary}"
                )
                cost = self.estimator.estimate_text(line, is_code=False)
                if cost > remaining:
                    break
                summary_lines.append(line)
                remaining -= cost
                used_tokens += cost
            if len(summary_lines) > 1:
                sections.append("\n".join(summary_lines))

        if retrieval is not None and remaining > 80:
            ranked_chunks = retrieval.all_ranked_chunks()[
                : max(24, self.max_chunks_in_prompt)
            ]
            selected_text = self._pack_ranked_chunks(ranked_chunks, remaining)
            if selected_text:
                sections.append(selected_text)
                used_tokens += self.estimator.estimate_text(selected_text, is_code=True)

        if retrieval is not None and retrieval.all_ranked_chunks():
            sections.append(
                "STRICT CITATION REMINDER: Cite ONLY exact file paths, classes, functions, "
                "and routes visible in RETRIEVED CODE SECTIONS above. Never write hypothetical "
                "or placeholder example code as if it exists in the project."
            )

        block = "\n\n".join(sections)
        return block, min(used_tokens, available_tokens)

    def _pack_ranked_chunks(
        self, ranked_chunks: list[RankedChunk], token_budget: int
    ) -> str:
        """Select highest-ranked chunks that fit inside token_budget."""
        if not ranked_chunks or token_budget <= 50:
            return ""
        blocks: list[str] = ["RETRIEVED CODE SECTIONS:"]
        remaining = token_budget - 64
        included = 0
        # Pass 1: diversify across distinct files first (up to 2 chunks per file max).
        per_file_counts: dict[str, int] = {}
        seen_ids: set[str] = set()
        per_file_picked: list[RankedChunk] = []
        for rc in ranked_chunks:
            path = rc.chunk.relative_path
            if per_file_counts.get(path, 0) == 0:
                per_file_counts[path] = 1
                seen_ids.add(rc.chunk.chunk_id)
                per_file_picked.append(rc)
        for rc in ranked_chunks:
            path = rc.chunk.relative_path
            if rc.chunk.chunk_id not in seen_ids and per_file_counts.get(path, 0) < 2:
                per_file_counts[path] = per_file_counts.get(path, 0) + 1
                seen_ids.add(rc.chunk.chunk_id)
                per_file_picked.append(rc)

        for rc in per_file_picked:
            ch = rc.chunk
            numbered = self._number_lines(ch.content, ch.start_line)
            snippet = (
                f"[{rc.match_category.upper()}] {ch.relative_path}:{ch.start_line}-{ch.end_line}"
                f"{f' symbol={ch.symbol_name}' if ch.symbol_name else ''}\n"
                f"```\n{numbered}\n```"
            )
            cost = self.estimator.estimate_text(snippet, is_code=True)
            if cost <= remaining:
                blocks.append(snippet)
                remaining -= cost
                included += 1
            elif included == 0 and remaining > 120:
                # Guarantee at least a trimmed preview of the top match.
                approx_chars = int(remaining * 3.0)
                trimmed = numbered[:approx_chars]
                blocks.append(
                    f"[{rc.match_category.upper()} - TRUNCATED TO BUDGET] "
                    f"{ch.relative_path}:{ch.start_line}-{ch.end_line}\n"
                    f"```\n{trimmed}\n```"
                )
                break
            else:
                continue
        return "\n\n".join(blocks) if included > 0 or len(blocks) > 1 else ""

    @staticmethod
    def _number_lines(content: str, start_line: int) -> str:
        lines = content.splitlines()
        return "\n".join(
            f"{start_line + offset:>5} | {line}" for offset, line in enumerate(lines)
        )

    @staticmethod
    def _format_structure_outline(structure: FileStructure) -> str:
        lines = [f"FILE STRUCTURE ({structure.relative_path}, {structure.language}):"]
        if structure.imports:
            lines.append("Imports: " + "; ".join(structure.imports[:15]))
        if structure.exports:
            lines.append("Exports: " + ", ".join(structure.exports[:15]))
        if structure.symbols:
            sym_strs = [
                (
                    f"{sym.kind.value} {f'{sym.parent}.' if sym.parent else ''}{sym.name}"
                    f" (L{sym.start_line}-L{sym.end_line})"
                )
                for sym in structure.symbols[:40]
            ]
            lines.append("Symbols: " + ", ".join(sym_strs))
        if structure.warnings:
            lines.append("Analysis warnings: " + "; ".join(structure.warnings))
        return "\n".join(lines)

    @staticmethod
    def _sample_representative_chunks(
        chunks: list[CodeChunk], max_chunks: int
    ) -> list[CodeChunk]:
        """Keep all chunks up to max_chunks, or evenly sample across the file."""
        if len(chunks) <= max_chunks:
            return chunks
        if max_chunks <= 2:
            return [chunks[0], chunks[-1]][:max_chunks]
        step = (len(chunks) - 1) / (max_chunks - 1)
        indices = sorted({round(i * step) for i in range(max_chunks)})
        return [chunks[i] for i in indices]
