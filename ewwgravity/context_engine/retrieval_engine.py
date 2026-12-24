"""Relevance-ranked symbol, keyword, and SQLite FTS5 code retrieval engine."""

from __future__ import annotations

import difflib
import re
import sqlite3
from pathlib import Path

from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.chunk_manager import ChunkManager
from ewwgravity.context_engine.code_analyzer import CodeAnalyzer
from ewwgravity.context_engine.exceptions import ContextEngineError
from ewwgravity.context_engine.file_resolver import FileResolver
from ewwgravity.context_engine.indexing.models import (
    ApiRouteRecord,
    ImportRecord,
    IndexedSymbol,
    IndexedSymbolKind,
    SymbolReference,
)
from ewwgravity.context_engine.indexing.models import (
    CallRelationship as IndexedCallRelationship,
)
from ewwgravity.context_engine.indexing.store import RepositoryIndexStore
from ewwgravity.context_engine.models import (
    CodeChunk,
    DetectedIntent,
    FileStructure,
    RankedChunk,
    RetrievalResult,
)


class RetrievalEngine:
    """Retrieves and ranks relevant CodeChunks across files or within a single file."""

    def __init__(
        self,
        *,
        file_resolver: FileResolver | None = None,
        code_analyzer: CodeAnalyzer | None = None,
        chunk_manager: ChunkManager | None = None,
        config: ExplorerConfig | None = None,
    ) -> None:
        self.config = config or ExplorerConfig()
        self.file_resolver = file_resolver or FileResolver(config=self.config)
        self.code_analyzer = code_analyzer or CodeAnalyzer(config=self.config)
        self.chunk_manager = chunk_manager or ChunkManager(config=self.config)

    def retrieve_for_file(
        self,
        workspace_root: Path | str,
        relative_path: str,
        intent: DetectedIntent,
        *,
        structure: FileStructure | None = None,
        chunks: list[CodeChunk] | None = None,
    ) -> RetrievalResult:
        """Retrieve relevant chunks within a resolved file, flagging missing symbols."""
        file_struct = structure or self.code_analyzer.analyze_file(
            workspace_root, relative_path
        )
        file_chunks = (
            chunks
            if chunks is not None
            else self.chunk_manager.chunk_file(workspace_root, relative_path, file_struct)
        )

        available_symbols = sorted(
            {
                sym.name
                for sym in file_struct.symbols
                if sym.name and not sym.name.startswith("__")
            }
        )

        ranked = [
            self._score_chunk(chunk, intent)
            for chunk in file_chunks
        ]

        direct: list[RankedChunk] = []
        related: list[RankedChunk] = []
        supporting: list[RankedChunk] = []
        uncertain: list[RankedChunk] = []

        target_symbol_found = False
        target_sym_lower = intent.symbol_name.lower() if intent.symbol_name else None

        for item in ranked:
            if (
                target_sym_lower
                and item.chunk.symbol_name
                and item.chunk.symbol_name.lower() == target_sym_lower
            ):
                target_symbol_found = True

            if item.match_category == "direct_match":
                direct.append(item)
            elif item.match_category == "related_chunk":
                related.append(item)
            elif item.match_category == "supporting_chunk":
                supporting.append(item)
            else:
                uncertain.append(item)

        for bucket in (direct, related, supporting, uncertain):
            bucket.sort(key=lambda r: (-r.score, r.chunk.start_line))

        missing_symbol: str | None = None
        warnings: list[str] = list(file_struct.warnings)
        if intent.symbol_name and not target_symbol_found:
            # Also check method/symbol definitions inside chunk bodies.
            exact_in_structure = any(
                sym.name.lower() == target_sym_lower for sym in file_struct.symbols
            )
            if not exact_in_structure:
                missing_symbol = intent.symbol_name
                warnings.append(
                    f"Requested symbol '{intent.symbol_name}' was not found in '{relative_path}'."
                )

        return RetrievalResult(
            query=intent.raw_query,
            target_file=relative_path,
            target_symbol=intent.symbol_name,
            direct_matches=direct,
            related_chunks=related,
            supporting_chunks=supporting,
            uncertain_matches=uncertain,
            missing_symbol=missing_symbol,
            available_symbols=available_symbols,
            warnings=warnings,
        )

    def search_workspace(
        self,
        workspace_root: Path | str,
        intent: DetectedIntent,
        *,
        max_files_to_scan: int = 100,
    ) -> RetrievalResult:
        """Search across workspace files using in-memory SQLite FTS5 + typo-aware scoring."""
        root = Path(workspace_root).resolve()
        all_files = self.file_resolver.list_workspace_files(root)
        expanded_terms = self._expand_search_terms(root, all_files, intent)
        effective_intent = intent.model_copy(update={"search_terms": expanded_terms})

        candidate_paths = self._prioritize_workspace_files(
            all_files, effective_intent
        )[:max_files_to_scan]

        all_chunks: list[CodeChunk] = []
        for rel in candidate_paths:
            try:
                struct = self.code_analyzer.analyze_file(root, rel)
                if struct.language == "Binary" or struct.line_count == 0:
                    continue
                chunks = self.chunk_manager.chunk_file(root, rel, struct)
                all_chunks.extend(chunks)
            except (ContextEngineError, OSError):
                continue

        fts_scores = self._fts5_rank_chunks(all_chunks, effective_intent)

        direct: list[RankedChunk] = []
        related: list[RankedChunk] = []
        supporting: list[RankedChunk] = []
        uncertain: list[RankedChunk] = []

        target_sym_lower = (
            effective_intent.symbol_name.lower()
            if effective_intent.symbol_name
            else None
        )
        symbol_found = False

        for chunk in all_chunks:
            fts_boost = fts_scores.get(chunk.chunk_id, 0.0)
            scored = self._score_chunk(
                chunk, effective_intent, extra_score=fts_boost
            )
            if scored.score <= 0.05:
                continue
            if (
                target_sym_lower
                and chunk.symbol_name
                and chunk.symbol_name.lower() == target_sym_lower
            ):
                symbol_found = True
            if scored.match_category == "direct_match":
                direct.append(scored)
            elif scored.match_category == "related_chunk":
                related.append(scored)
            elif scored.match_category == "supporting_chunk":
                supporting.append(scored)
            else:
                uncertain.append(scored)

        for bucket in (direct, related, supporting, uncertain):
            bucket.sort(
                key=lambda r: (
                    -r.score,
                    self._path_priority_tier(r.chunk.relative_path),
                    r.chunk.relative_path,
                    r.chunk.start_line,
                )
            )

        warnings: list[str] = []
        missing_symbol: str | None = None
        if intent.symbol_name and not symbol_found and not direct:
            missing_symbol = intent.symbol_name
            warnings.append(
                f"Symbol '{intent.symbol_name}' was not found across inspected workspace files."
            )

        return RetrievalResult(
            query=intent.raw_query,
            target_file=None,
            target_symbol=intent.symbol_name,
            direct_matches=direct[:12],
            related_chunks=related[:10],
            supporting_chunks=supporting[:6],
            uncertain_matches=uncertain[:4],
            missing_symbol=missing_symbol,
            warnings=warnings,
        )

    # ------------------------------------------------------------------
    # Phase 16 Structured Repository Index Retrieval Interfaces
    # ------------------------------------------------------------------

    def search_indexed_symbols(
        self,
        workspace_root: Path | str,
        query: str,
        *,
        kind: IndexedSymbolKind | None = None,
        limit: int = 50,
    ) -> list[IndexedSymbol]:
        """Search indexed symbol definitions inside workspace_root."""
        return RepositoryIndexStore(workspace_root).search_symbols(
            query=query, kind=kind, limit=limit
        )

    def find_indexed_definition(
        self,
        workspace_root: Path | str,
        symbol_name: str,
        *,
        file_path: str | None = None,
    ) -> list[IndexedSymbol]:
        """Locate exact indexed definitions matching ``symbol_name``."""
        matches = RepositoryIndexStore(workspace_root).search_symbols(
            query=symbol_name, file_path=file_path, limit=100
        )
        return [
            s
            for s in matches
            if s.name == symbol_name or s.qualified_name == symbol_name
        ]

    def find_indexed_references(
        self, workspace_root: Path | str, symbol_name: str
    ) -> list[SymbolReference]:
        """Find indexed symbol usages inside workspace_root."""
        return RepositoryIndexStore(workspace_root).find_references(symbol_name)

    def get_indexed_imports(
        self, workspace_root: Path | str, *, source_file: str | None = None
    ) -> list[ImportRecord]:
        """Return persisted import records for the workspace or a single file."""
        return RepositoryIndexStore(workspace_root).get_imports(
            source_file=source_file
        )

    def find_indexed_callers(
        self,
        workspace_root: Path | str,
        symbol_name: str,
        *,
        target_file: str | None = None,
    ) -> list[IndexedCallRelationship]:
        """Return indexed caller relationships targeting ``symbol_name``."""
        return RepositoryIndexStore(workspace_root).find_callers(
            symbol_name, target_file=target_file
        )

    def find_indexed_callees(
        self,
        workspace_root: Path | str,
        caller_symbol: str,
        *,
        caller_file: str | None = None,
    ) -> list[IndexedCallRelationship]:
        """Return indexed callee relationships originating from ``caller_symbol``."""
        return RepositoryIndexStore(workspace_root).find_callees(
            caller_symbol, caller_file=caller_file
        )

    def find_indexed_routes(
        self,
        workspace_root: Path | str,
        *,
        path_filter: str | None = None,
        method_filter: str | None = None,
    ) -> list[ApiRouteRecord]:
        """Return framework-discovered API routes stored in the index."""
        return RepositoryIndexStore(workspace_root).find_routes(
            path_filter=path_filter, method_filter=method_filter
        )

    def get_module_dependencies(
        self, workspace_root: Path | str, relative_path: str
    ) -> list[str]:
        """Return sorted unique resolved internal module dependencies for ``relative_path``."""
        imports = RepositoryIndexStore(workspace_root).get_imports(
            source_file=relative_path
        )
        return sorted(
            {
                imp.resolved_target_file
                for imp in imports
                if imp.resolved_target_file is not None
            }
        )

    @staticmethod
    def _expand_search_terms(
        root: Path,
        files: list[str],
        intent: DetectedIntent,
    ) -> list[str]:
        """Expand query keywords with fuzzy close matches against workspace paths and index."""
        base_terms = list(intent.search_terms)
        if intent.symbol_name and intent.symbol_name not in base_terms:
            base_terms.insert(0, intent.symbol_name)
        if not base_terms:
            return []

        vocab_set: set[str] = set()
        for rel in files:
            for part in re.split(r"[/\\._-]+", rel):
                low = part.lower()
                if len(low) >= 3:
                    vocab_set.add(low)

        # Include indexed symbol names when workspace index already exists
        store = RepositoryIndexStore(root)
        if store.get_metadata() is not None:
            for sym in store.search_symbols(limit=500):
                for part in re.split(r"[/\\._-]+", sym.name):
                    low = part.lower()
                    if len(low) >= 3:
                        vocab_set.add(low)

        vocab = sorted(vocab_set)
        expanded: list[str] = []
        seen: set[str] = set()

        def add_term(term: str) -> None:
            low = term.lower()
            if low and low not in seen:
                seen.add(low)
                expanded.append(term)

        for term in base_terms:
            add_term(term)
            low = term.lower()
            if len(low) < 4:
                continue
            close = difflib.get_close_matches(low, vocab, n=4, cutoff=0.72)
            for c in close:
                add_term(c)
            # Catch trailing character typos/plurals cleanly (e.g. tenante -> tenant / tenants)
            stem = low[:-1] if len(low) >= 5 else low
            for word in vocab:
                if word.startswith(stem) and abs(len(word) - len(low)) <= 2:
                    add_term(word)

        return expanded[:16]

    @staticmethod
    def _prioritize_workspace_files(
        files: list[str], intent: DetectedIntent
    ) -> list[str]:
        """Prioritize matching source modules above migrations, tests, and noise."""
        terms_lower = [t.lower() for t in intent.search_terms if len(t) >= 2]
        if intent.symbol_name:
            terms_lower.append(intent.symbol_name.lower())

        def sort_key(rel_path: str) -> tuple[int, int, int, int, str]:
            low = rel_path.lower()
            term_hits = sum(1 for t in terms_lower if t in low)
            is_migration = (
                "/alembic/" in f"/{low}"
                or "/migrations/" in f"/{low}"
                or "/versions/" in f"/{low}"
            )
            is_test = (
                "/test" in low or low.startswith("tests/") or "test_" in Path(low).name
            )
            is_core_app = any(
                seg in f"/{low}"
                for seg in ("/app/", "/src/", "/routers/", "/services/", "/models/", "/repositories/", "/core/")
            )
            return (
                -term_hits,
                1 if is_migration else 0,
                1 if is_test else 0,
                0 if is_core_app else 1,
                rel_path,
            )

        return sorted(files, key=sort_key)

    @staticmethod
    def _fts5_rank_chunks(
        chunks: list[CodeChunk], intent: DetectedIntent
    ) -> dict[str, float]:
        """Rank chunks using an isolated in-memory SQLite FTS5 index."""
        terms = [t for t in intent.search_terms if len(t) >= 2]
        if intent.symbol_name and intent.symbol_name not in terms:
            terms.insert(0, intent.symbol_name)
        if not chunks or not terms:
            return {}

        fts_query = " OR ".join(
            '"' + t.replace('"', "") + '"' for t in terms[:8]
        )
        if not fts_query.strip():
            return {}

        scores: dict[str, float] = {}
        try:
            conn = sqlite3.connect(":memory:")
            conn.execute(
                "CREATE VIRTUAL TABLE chunk_fts USING fts5("
                "chunk_id UNINDEXED, relative_path, symbol_name, content)"
            )
            conn.executemany(
                "INSERT INTO chunk_fts(chunk_id, relative_path, symbol_name, content) "
                "VALUES (?, ?, ?, ?)",
                [
                    (c.chunk_id, c.relative_path, c.symbol_name or "", c.content)
                    for c in chunks
                ],
            )
            rows = conn.execute(
                "SELECT chunk_id, bm25(chunk_fts) AS rank FROM chunk_fts "
                "WHERE chunk_fts MATCH ? ORDER BY rank LIMIT 25",
                (fts_query,),
            ).fetchall()
            conn.close()
        except sqlite3.Error:
            return {}

        if not rows:
            return {}

        # bm25 returns negative scores where more negative is better.
        best_abs = max(abs(float(r[1])) for r in rows) or 1.0
        for chunk_id, rank_val in rows:
            normalized = min(0.6, (abs(float(rank_val)) / best_abs) * 0.6)
            scores[str(chunk_id)] = max(normalized, 0.25)
        return scores

    @staticmethod
    def _path_priority_tier(rel_path: str) -> int:
        """Rank core application source above tests and database migration scripts."""
        low = f"/{rel_path.lower()}"
        if "/alembic/" in low or "/migrations/" in low or "/versions/" in low:
            return 2
        if "/tests/" in low or "/test/" in low or "test_" in Path(rel_path).name.lower():
            return 1
        if any(
            seg in low
            for seg in ("/app/", "/src/", "/routers/", "/services/", "/models/", "/repositories/", "/core/")
        ):
            return 0
        return 0

    @staticmethod
    def _score_chunk(
        chunk: CodeChunk,
        intent: DetectedIntent,
        *,
        extra_score: float = 0.0,
    ) -> RankedChunk:
        """Score a CodeChunk deterministically and assign a match category."""
        score = extra_score
        reasons: list[str] = []
        if extra_score > 0:
            reasons.append("fts5_keyword_match")

        # 1. Explicit line range overlap
        if intent.line_start is not None:
            req_end = intent.line_end or intent.line_start
            if chunk.start_line <= req_end and chunk.end_line >= intent.line_start:
                score += 1.0
                reasons.append(
                    f"overlaps_requested_lines_{intent.line_start}_{req_end}"
                )

        # 2. Exact / partial symbol match
        chunk_sym_low = (chunk.symbol_name or "").lower()
        chunk_parent_low = (chunk.parent_symbol or "").lower()
        if intent.symbol_name:
            target_low = intent.symbol_name.lower()
            if chunk_sym_low == target_low:
                score += 1.0
                reasons.append(f"exact_symbol:{intent.symbol_name}")
            elif chunk_parent_low == target_low:
                score += 0.65
                reasons.append(f"member_of_class:{intent.symbol_name}")
            elif target_low in chunk.content.lower():
                score += 0.55
                reasons.append(f"references_symbol:{intent.symbol_name}")

        # 3. Search term matches in symbol name, path, or body
        content_low = chunk.content.lower()
        path_low = chunk.relative_path.lower()
        if intent.search_terms:
            matched_terms = [
                t
                for t in intent.search_terms
                if t.lower() in content_low
                or t.lower() in chunk_sym_low
                or t.lower() in path_low
            ]
            if chunk_sym_low and any(
                t.lower() == chunk_sym_low for t in intent.search_terms
            ):
                score += 0.9
                reasons.append(f"exact_symbol_term:{chunk.symbol_name}")
            elif matched_terms:
                ratio = len(matched_terms) / len(intent.search_terms)
                score += round(0.55 * ratio, 3)
                reasons.append(f"keywords:{','.join(matched_terms[:4])}")
                if any(t.lower() in Path(path_low).name for t in matched_terms):
                    score += 0.3
                    reasons.append("filename_keyword_match")

        # Rank production code above migrations and test assertions in workspace search
        tier = RetrievalEngine._path_priority_tier(chunk.relative_path)
        if tier == 0 and score > 0.1:
            score += 0.2
        elif tier == 1:
            score = max(0.0, score - 0.15)
        elif tier == 2:
            score = max(0.0, score - 0.3)

        # 4. Module header / exports support file explanations
        if (
            chunk.symbol_kind in {"header", "class"}
            and score < 0.45
            and intent.filename
            and chunk.relative_path.endswith(intent.filename)
        ):
            score = max(score, 0.35)
            reasons.append("module_structure_header")

        if score >= 0.85:
            category = "direct_match"
        elif score >= 0.45:
            category = "related_chunk"
        elif score >= 0.25:
            category = "supporting_chunk"
        else:
            category = "uncertain_match"

        return RankedChunk(
            chunk=chunk,
            score=round(score, 3),
            match_category=category,
            match_reasons=reasons,
        )
