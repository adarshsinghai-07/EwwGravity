"""Central ProjectContextEngine facade and application-controlled context tools."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING

from ewwgravity.agents.explorer import collect_readonly_chat_context
from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.chunk_manager import ChunkManager
from ewwgravity.context_engine.code_analyzer import CodeAnalyzer
from ewwgravity.context_engine.context_manager import ContextManager
from ewwgravity.context_engine.exceptions import ContextEngineError
from ewwgravity.context_engine.file_inspector import (
    inspect_file as inspect_file_metadata,
)
from ewwgravity.context_engine.file_reader import (
    DEFAULT_PAGE_LINES,
    format_paginated_source_message,
    read_lines_range,
)
from ewwgravity.context_engine.file_resolver import FileResolver
from ewwgravity.context_engine.indexing import (
    IndexConfig,
    RepositoryIndexer,
    RepositoryIndexStats,
    RepositoryIndexStore,
    RepositoryMap,
    RepositoryMapGenerator,
)
from ewwgravity.context_engine.intent import (
    IntentConfig,
    IntentDetector,
    RoutingDecision,
    ToolAction,
)
from ewwgravity.context_engine.investigation import (
    InvestigationPipeline,
    InvestigationResult,
    InvestigationStatus,
    InvestigationType,
)
from ewwgravity.context_engine.models import (
    ChunkSummary,
    ContextResponse,
    ContextStatus,
    DetectedIntent,
    FileMatch,
    FileMetadata,
    FileResolutionResult,
    FileStructure,
    IntentType,
    PaginatedSourceView,
    RetrievalResult,
)
from ewwgravity.context_engine.retrieval_engine import RetrievalEngine
from ewwgravity.context_engine.token_estimator import TokenEstimator
from ewwgravity.core.workspace import validate_workspace
from ewwgravity.database.storage import WorkflowStorage

if TYPE_CHECKING:
    from ewwgravity.core.context import AppContext
    from ewwgravity.core.ollama_client import OllamaClient

ProgressCallback = Callable[[str], Awaitable[None]]


class ProjectContextEngine:
    """Reusable workspace-confined context retrieval and large-file engine."""

    def __init__(
        self,
        *,
        explorer_config: ExplorerConfig | None = None,
        storage: WorkflowStorage | None = None,
        enable_persistent_cache: bool = True,
        large_file_line_threshold: int = 800,
        intent_config: IntentConfig | None = None,
        index_config: IndexConfig | None = None,
    ) -> None:
        self.config = explorer_config or ExplorerConfig()
        self.storage = storage
        self.enable_persistent_cache = enable_persistent_cache
        self.large_file_line_threshold = large_file_line_threshold

        self.intent_detector = IntentDetector(config=intent_config)
        self.file_resolver = FileResolver(config=self.config)
        self.code_analyzer = CodeAnalyzer(config=self.config)
        self.investigation_pipeline = InvestigationPipeline(
            explorer_config=self.config
        )
        self.repository_indexer = RepositoryIndexer(config=index_config)
        self.repository_map_generator = RepositoryMapGenerator()
        self.last_routing_decision: RoutingDecision | None = None
        self.last_investigation_result: InvestigationResult | None = None
        self.last_index_stats: RepositoryIndexStats | None = None
        self._metadata_cache: dict[tuple[Path, str], FileMetadata] = {}
        self._chunk_summary_memory_cache: dict[
            tuple[str, str, str, str], ChunkSummary
        ] = {}

    # ------------------------------------------------------------------
    # Application-controlled tool surface (no arbitrary command execution)
    # ------------------------------------------------------------------

    def resolve_file(
        self,
        workspace_root: Path | str,
        filename_or_path: str,
        *,
        previous_file: str | None = None,
    ) -> FileResolutionResult:
        """Resolve a filename or relative path strictly within workspace_root."""
        return self.file_resolver.resolve(
            workspace_root, filename_or_path, previous_file=previous_file
        )

    def inspect_file(
        self, workspace_root: Path | str, relative_path: str
    ) -> FileMetadata:
        """Inspect file metadata and invalidate cached summaries if the file changed."""
        root = Path(workspace_root).resolve()
        meta = inspect_file_metadata(root, relative_path, config=self.config)
        cache_key = (root, meta.relative_path)
        prev = self._metadata_cache.get(cache_key)
        if prev is not None and (
            prev.content_hash != meta.content_hash
            or prev.modified_timestamp != meta.modified_timestamp
        ):
            self.invalidate_file_cache(root, meta.relative_path)
        self._metadata_cache[cache_key] = meta
        return meta

    def invalidate_file_cache(
        self, workspace_root: Path | str, relative_path: str
    ) -> None:
        """Invalidate both in-memory and SQLite chunk caches for a modified file."""
        stale_keys = [
            key
            for key in self._chunk_summary_memory_cache
            if key[0] == relative_path
        ]
        for key in stale_keys:
            self._chunk_summary_memory_cache.pop(key, None)

        storage = self._get_storage_if_initialized(Path(workspace_root))
        if storage is not None:
            storage.invalidate_file_cache(relative_path)

    def get_file_structure(
        self, workspace_root: Path | str, relative_path: str
    ) -> FileStructure:
        """Analyze functions, classes, imports, and line boundaries of a file."""
        return self.code_analyzer.analyze_file(workspace_root, relative_path)

    def find_symbol(
        self,
        workspace_root: Path | str,
        symbol_name: str,
        *,
        relative_path: str | None = None,
    ) -> RetrievalResult:
        """Find a named function, class, or method inside a file or workspace."""
        intent = DetectedIntent(
            intent=IntentType.EXPLAIN_SYMBOL,
            raw_query=f"Find symbol {symbol_name}",
            filename=Path(relative_path).name if relative_path else None,
            relative_path=relative_path,
            symbol_name=symbol_name,
            search_terms=[symbol_name],
        )
        retrieval_engine = RetrievalEngine(
            file_resolver=self.file_resolver,
            code_analyzer=self.code_analyzer,
            config=self.config,
        )
        if relative_path:
            return retrieval_engine.retrieve_for_file(
                workspace_root, relative_path, intent
            )
        return retrieval_engine.search_workspace(workspace_root, intent)

    def retrieve_code_chunks(
        self,
        workspace_root: Path | str,
        query: str,
        *,
        relative_path: str | None = None,
        previous_file: str | None = None,
    ) -> RetrievalResult:
        """Retrieve ranked code chunks matching a query inside the workspace."""
        intent = self.intent_detector.detect(query, previous_file=previous_file)
        retrieval_engine = RetrievalEngine(
            file_resolver=self.file_resolver,
            code_analyzer=self.code_analyzer,
            config=self.config,
        )
        if relative_path:
            return retrieval_engine.retrieve_for_file(
                workspace_root, relative_path, intent
            )
        return retrieval_engine.search_workspace(workspace_root, intent)

    def read_file_range(
        self,
        workspace_root: Path | str,
        relative_path: str,
        *,
        start_line: int = 1,
        end_line: int | None = None,
        max_lines: int = DEFAULT_PAGE_LINES,
    ) -> PaginatedSourceView:
        """Read a bounded line range safely within workspace_root."""
        return read_lines_range(
            workspace_root,
            relative_path,
            start_line=start_line,
            end_line=end_line,
            max_lines=max_lines,
            config=self.config,
        )

    # ------------------------------------------------------------------
    # High-level orchestration for Chat Mode & Agent Mode
    # ------------------------------------------------------------------

    async def classify_intent(
        self,
        query: str,
        *,
        context: AppContext,
        previous_file: str | None = None,
        ollama_client: OllamaClient | None = None,
        allow_llm_fallback: bool = True,
        conversation_context: str | None = None,
    ) -> RoutingDecision:
        """Classify user intent using the hybrid deterministic + Ollama router."""
        decision = await self.intent_detector.detect_hybrid(
            query,
            previous_file=previous_file,
            mode=context.mode.value,
            workspace_root=str(context.workspace_path.resolve()),
            ollama_client=ollama_client,
            allow_llm_fallback=allow_llm_fallback,
            conversation_context=conversation_context,
        )
        self.last_routing_decision = decision
        return decision

    async def run_investigation(
        self,
        query: str,
        *,
        context: AppContext,
        previous_file: str | None = None,
        ollama_client: OllamaClient | None = None,
        allow_llm_intent_fallback: bool = True,
        investigation_type: InvestigationType | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> InvestigationResult:
        """Run a structured read-only Phase 15 Investigation for a query."""
        workspace_info = validate_workspace(context.workspace_path)
        if not workspace_info.is_valid:
            raise ContextEngineError(workspace_info.status_message)

        decision = await self.classify_intent(
            query,
            context=context,
            previous_file=previous_file,
            ollama_client=ollama_client,
            allow_llm_fallback=allow_llm_intent_fallback,
        )
        estimator = TokenEstimator.from_ollama_config(context.ollama)
        ctx_mgr = ContextManager(estimator)
        budget = ctx_mgr.compute_budget(
            system_base_text="",
            history_messages=[],
            user_query=query,
        )
        result = await self.investigation_pipeline.run(
            query=query,
            intent=decision.intent,
            workspace_root=workspace_info.root,
            available_tokens=budget.available_context_tokens,
            previous_file=previous_file,
            investigation_type=investigation_type,
            progress_callback=progress_callback,
            estimator=estimator,
        )
        self.last_investigation_result = result
        return result

    async def index_repository(
        self,
        workspace_root: Path | str,
        *,
        full_reindex: bool = False,
        progress_callback: ProgressCallback | None = None,
        cancel_event: asyncio.Event | None = None,
    ) -> RepositoryIndexStats:
        """Index or incrementally update the repository structural index."""
        stats = await self.repository_indexer.index_workspace(
            workspace_root,
            full_reindex=full_reindex,
            store=RepositoryIndexStore(workspace_root),
            progress_callback=progress_callback,
            cancel_event=cancel_event,
        )
        self.last_index_stats = stats
        return stats

    def get_repository_map(
        self,
        workspace_root: Path | str,
        *,
        directory: str | None = None,
        language: str | None = None,
        module: str | None = None,
        symbol: str | None = None,
        route: str | None = None,
        max_tokens: int = 1200,
    ) -> RepositoryMap:
        """Generate a filterable, token-budget-aware repository map from SQLite."""
        return self.repository_map_generator.generate(
            workspace_root,
            directory=directory,
            language=language,
            module=module,
            symbol=symbol,
            route=route,
            max_tokens=max_tokens,
        )

    def verify_indexed_location(
        self,
        workspace_root: Path | str,
        relative_path: str,
        start_line: int,
        end_line: int,
        *,
        refresh_if_stale: bool = True,
    ) -> tuple[bool, str]:
        """Confirm indexed file existence, content hash freshness, and line range."""
        return self.repository_indexer.verify_location_freshness(
            workspace_root,
            relative_path,
            start_line,
            end_line,
            refresh_if_stale=refresh_if_stale,
        )

    async def prepare_context(
        self,
        query: str,
        *,
        context: AppContext,
        previous_file: str | None = None,
        selected_file_override: str | None = None,
        ollama_client: OllamaClient | None = None,
        history_messages: list[dict[str, str]] | None = None,
        system_base_text: str = "",
        progress_callback: ProgressCallback | None = None,
        allow_llm_intent_fallback: bool = False,
        preclassified_decision: RoutingDecision | None = None,
    ) -> ContextResponse:
        """Inspect user intent and build budgeted workspace context without modifying project files."""
        progress_events: list[str] = []

        async def emit(stage: str) -> None:
            progress_events.append(stage)
            if progress_callback is not None:
                await progress_callback(stage)

        workspace_info = validate_workspace(context.workspace_path)
        if not workspace_info.is_valid:
            return ContextResponse(
                intent=DetectedIntent(
                    intent=IntentType.GENERAL_QUESTION, raw_query=query.strip()
                ),
                status=ContextStatus.ERROR,
                direct_reply=workspace_info.status_message,
                progress_events=progress_events,
                requires_llm=False,
            )

        workspace_root = workspace_info.root
        estimator = TokenEstimator.from_ollama_config(context.ollama)
        ctx_mgr = ContextManager(
            estimator, large_file_line_threshold=self.large_file_line_threshold
        )
        chunk_mgr = ChunkManager(token_estimator=estimator, config=self.config)
        retrieval_engine = RetrievalEngine(
            file_resolver=self.file_resolver,
            code_analyzer=self.code_analyzer,
            chunk_manager=chunk_mgr,
            config=self.config,
        )

        await emit("[Intent] Analyzing request intent & extracting terms...")
        conv_hint = (
            history_messages[-1].get("content") if history_messages else None
        )
        decision = preclassified_decision or await self.classify_intent(
            query,
            context=context,
            previous_file=previous_file,
            ollama_client=ollama_client,
            allow_llm_fallback=allow_llm_intent_fallback,
            conversation_context=conv_hint,
        )
        intent = decision.intent
        terms_preview = ", ".join(intent.search_terms[:5])
        await emit(
            f"[Intent] {intent.intent.value} ({decision.strategy} -> {decision.tool_action.value})"
            f"{f' | terms: {terms_preview}' if terms_preview else ''}"
        )

        if selected_file_override and intent.intent == IntentType.GENERAL_QUESTION:
            intent = intent.model_copy(
                update={
                    "intent": IntentType.EXPLAIN_FILE,
                    "relative_path": selected_file_override,
                    "filename": Path(selected_file_override).name,
                }
            )
            decision = decision.model_copy(
                update={
                    "intent": intent,
                    "tool_action": ToolAction.EXPLAIN_FILE_CONTEXT,
                    "needs_clarification": False,
                }
            )

        if decision.needs_clarification and decision.clarification_message:
            return ContextResponse(
                intent=intent,
                status=ContextStatus.COMPLETED,
                direct_reply=decision.clarification_message,
                progress_events=progress_events,
                requires_llm=False,
                intent_strategy=decision.strategy,
                tool_action=decision.tool_action.value,
                intent_latency_ms=decision.latency_ms,
                intent_warning=decision.warning,
            )

        if decision.tool_action == ToolAction.NORMAL_CHAT:
            return ContextResponse(
                intent=intent,
                status=ContextStatus.COMPLETED,
                progress_events=progress_events,
                requires_llm=True,
                intent_strategy=decision.strategy,
                tool_action=decision.tool_action.value,
                intent_latency_ms=decision.latency_ms,
                intent_warning=decision.warning,
            )

        # Phase 15 Investigation Pipeline (Project Overview, API, Caller, Flow Analysis)
        inv_type = self.investigation_pipeline.detect_investigation_type(
            query, intent
        )
        if inv_type is not None and selected_file_override is None:
            await emit(
                f"[Strategy] Launching {inv_type.value} pipeline on '{workspace_root.name}'"
            )
            budget = ctx_mgr.compute_budget(
                system_base_text=system_base_text,
                history_messages=history_messages or [],
                user_query=intent.raw_query,
            )
            inv_result = await self.investigation_pipeline.run(
                query=query,
                intent=intent,
                workspace_root=workspace_root,
                available_tokens=budget.available_context_tokens,
                previous_file=previous_file,
                investigation_type=inv_type,
                progress_callback=emit,
                estimator=estimator,
            )
            self.last_investigation_result = inv_result
            if inv_result.status == InvestigationStatus.NEEDS_CLARIFICATION:
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.COMPLETED,
                    direct_reply=inv_result.plan.clarification_prompt
                    or inv_result.assembled_context_block,
                    progress_events=progress_events,
                    requires_llm=False,
                    intent_strategy=decision.strategy,
                    tool_action=decision.tool_action.value,
                    intent_latency_ms=decision.latency_ms,
                    investigation_type=inv_type.value,
                )

            used_tokens = min(
                estimator.estimate_text(
                    inv_result.assembled_context_block, is_code=True
                ),
                budget.available_context_tokens,
            )
            await emit(
                f"[Context] Packed {len(inv_result.routes)} route(s), "
                f"{len(inv_result.evidence)} excerpt(s) (~{used_tokens} tokens)"
            )
            return ContextResponse(
                intent=intent,
                status=ContextStatus.COMPLETED,
                system_context_block=inv_result.assembled_context_block,
                progress_events=progress_events,
                token_budget=budget.model_copy(
                    update={"used_context_tokens": used_tokens}
                ),
                requires_llm=True,
                intent_strategy=decision.strategy,
                tool_action=decision.tool_action.value,
                intent_latency_ms=decision.latency_ms,
                intent_warning=decision.warning,
                investigation_type=inv_type.value,
            )

        # Resolve target file when request names or selects one.
        resolved_rel: str | None = None
        resolution: FileResolutionResult | None = None
        target_ref = selected_file_override or intent.relative_path or intent.filename
        if target_ref:
            await emit(f"[Explore] Resolving file `{target_ref}` in workspace...")
            resolution = await asyncio.to_thread(
                self.resolve_file,
                workspace_root,
                target_ref,
                previous_file=previous_file,
            )
            if resolution.status == "ambiguous":
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.NEEDS_DISAMBIGUATION,
                    resolution=resolution,
                    direct_reply=resolution.message,
                    progress_events=progress_events,
                    requires_llm=False,
                    intent_strategy=decision.strategy,
                    tool_action=decision.tool_action.value,
                    intent_latency_ms=decision.latency_ms,
                )
            if resolution.status in {"not_found", "blocked"}:
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.ERROR,
                    resolution=resolution,
                    direct_reply=resolution.message,
                    progress_events=progress_events,
                    requires_llm=False,
                    intent_strategy=decision.strategy,
                    tool_action=decision.tool_action.value,
                    intent_latency_ms=decision.latency_ms,
                )
            resolved_rel = resolution.resolved_path

        # Resolve conceptual SHOW_COMPLETE_FILE ("complete code of the DB connection file")
        if (
            decision.tool_action == ToolAction.READ_COMPLETE_SOURCE
            and resolved_rel is None
        ):
            await emit(ContextStatus.RETRIEVING_CHUNKS.value)
            conceptual_search = await asyncio.to_thread(
                retrieval_engine.search_workspace, workspace_root, intent
            )
            candidate_files = list(
                dict.fromkeys(
                    rc.chunk.relative_path
                    for rc in (
                        conceptual_search.direct_matches
                        + conceptual_search.related_chunks
                    )
                )
            )
            if len(candidate_files) == 1:
                resolved_rel = candidate_files[0]
                resolution = FileResolutionResult(
                    status="resolved",
                    resolved_path=resolved_rel,
                    matches=[
                        FileMatch(
                            relative_path=resolved_rel,
                            absolute_path=str((workspace_root / resolved_rel).resolve()),
                            score=0.9,
                            reason="conceptual_retrieval_match",
                        )
                    ],
                )
            elif len(candidate_files) > 1:
                ambiguous_res = FileResolutionResult(
                    status="ambiguous",
                    matches=[
                        FileMatch(
                            relative_path=rel,
                            absolute_path=str((workspace_root / rel).resolve()),
                            score=0.8,
                            reason="conceptual_retrieval_candidate",
                        )
                        for rel in candidate_files[:6]
                    ],
                    message=self.file_resolver.format_ambiguous_message(
                        candidate_files[:6]
                    ),
                )
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.NEEDS_DISAMBIGUATION,
                    resolution=ambiguous_res,
                    direct_reply=ambiguous_res.message,
                    progress_events=progress_events,
                    requires_llm=False,
                    intent_strategy=decision.strategy,
                    tool_action=decision.tool_action.value,
                    intent_latency_ms=decision.latency_ms,
                )
            else:
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.ERROR,
                    direct_reply=(
                        "I could not identify a specific file matching that description in the active workspace. "
                        "Please provide a filename or relative path."
                    ),
                    progress_events=progress_events,
                    requires_llm=False,
                    intent_strategy=decision.strategy,
                    tool_action=decision.tool_action.value,
                    intent_latency_ms=decision.latency_ms,
                )

        # Paginated raw complete source display (never regenerated via LLM).
        if (
            decision.tool_action == ToolAction.READ_COMPLETE_SOURCE
            and resolved_rel is not None
        ):
            try:
                view = await asyncio.to_thread(
                    self.read_file_range,
                    workspace_root,
                    resolved_rel,
                    start_line=intent.line_start or 1,
                    end_line=intent.line_end,
                    max_lines=DEFAULT_PAGE_LINES,
                )
                meta = await asyncio.to_thread(
                    self.inspect_file, workspace_root, resolved_rel
                )
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.COMPLETED,
                    resolution=resolution,
                    metadata=meta,
                    source_view=view,
                    direct_reply=format_paginated_source_message(view),
                    progress_events=progress_events,
                    requires_llm=False,
                    intent_strategy=decision.strategy,
                    tool_action=decision.tool_action.value,
                    intent_latency_ms=decision.latency_ms,
                )
            except ContextEngineError as exc:
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.ERROR,
                    resolution=resolution,
                    direct_reply=str(exc),
                    progress_events=progress_events,
                    requires_llm=False,
                    intent_strategy=decision.strategy,
                    tool_action=decision.tool_action.value,
                    intent_latency_ms=decision.latency_ms,
                )

        budget = ctx_mgr.compute_budget(
            system_base_text=system_base_text,
            history_messages=history_messages or [],
            user_query=intent.raw_query,
        )

        metadata: FileMetadata | None = None
        structure: FileStructure | None = None
        retrieval: RetrievalResult | None = None
        chunk_summaries: list[ChunkSummary] = []
        used_multi_pass = False
        project_overview: str | None = None

        if resolved_rel is not None:
            try:
                await emit(f"[Read] Opening `./{resolved_rel}`...")
                metadata = await asyncio.to_thread(
                    self.inspect_file, workspace_root, resolved_rel
                )
                if metadata.is_binary:
                    return ContextResponse(
                        intent=intent,
                        status=ContextStatus.ERROR,
                        resolution=resolution,
                        metadata=metadata,
                        direct_reply=(
                            f"File './{resolved_rel}' is detected as binary "
                            f"({metadata.size_bytes} bytes) and cannot be inspected as source code."
                        ),
                        progress_events=progress_events,
                        requires_llm=False,
                    )

                structure = await asyncio.to_thread(
                    self.get_file_structure, workspace_root, resolved_rel
                )
                file_chunks = await asyncio.to_thread(
                    chunk_mgr.chunk_file, workspace_root, resolved_rel, structure
                )
                await emit(
                    f"[Analyze] `./{resolved_rel}` ({metadata.line_count} lines, "
                    f"{len(structure.symbols)} symbols, {len(file_chunks)} chunks)"
                )

                retrieval = retrieval_engine.retrieve_for_file(
                    workspace_root,
                    resolved_rel,
                    intent,
                    structure=structure,
                    chunks=file_chunks,
                )
                for rc in retrieval.all_ranked_chunks()[:4]:
                    ch = rc.chunk
                    await emit(
                        f"[Extract] `./{ch.relative_path}:{ch.start_line}-{ch.end_line}` "
                        f"({ch.symbol_name or ch.symbol_kind or 'block'})"
                    )

                if (
                    intent.intent == IntentType.EXPLAIN_SYMBOL
                    and retrieval.missing_symbol
                    and not retrieval.direct_matches
                    and not retrieval.related_chunks
                ):
                    syms = ", ".join(retrieval.available_symbols[:20]) or "none detected"
                    return ContextResponse(
                        intent=intent,
                        status=ContextStatus.COMPLETED,
                        resolution=resolution,
                        metadata=metadata,
                        structure=structure,
                        retrieval=retrieval,
                        direct_reply=(
                            f"Symbol `{retrieval.missing_symbol}` was not found in `./{resolved_rel}`.\n"
                            f"Detected symbols in `./{resolved_rel}`: {syms}."
                        ),
                        progress_events=progress_events,
                        requires_llm=False,
                    )

                if ctx_mgr.should_use_multi_pass(
                    intent, metadata, file_chunks, budget.available_context_tokens
                ):
                    used_multi_pass = True
                    await emit(ContextStatus.SUMMARIZING_CHUNKS.value)
                    storage = self._get_or_create_storage(workspace_root)
                    chunk_summaries = await ctx_mgr.summarize_chunks_multi_pass(
                        file_chunks,
                        file_hash=metadata.content_hash,
                        ollama_client=ollama_client,
                        storage=storage,
                        memory_cache=self._chunk_summary_memory_cache,
                        progress_callback=emit,
                    )
            except ContextEngineError as exc:
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.ERROR,
                    resolution=resolution,
                    direct_reply=str(exc),
                    progress_events=progress_events,
                    requires_llm=False,
                )
        else:
            # Cross-project search or full project architecture summary
            if intent.intent == IntentType.SUMMARIZE_PROJECT:
                await emit("[Explore] Scanning workspace layout and key configuration files...")
                project_overview = await asyncio.to_thread(
                    collect_readonly_chat_context, workspace_root, max_source_chars=3600
                )

            await emit(
                f"[Explore] Searching workspace code for: {', '.join(intent.search_terms[:5]) or query.strip()[:40]}"
            )
            retrieval = await asyncio.to_thread(
                retrieval_engine.search_workspace, workspace_root, intent
            )
            for rc in retrieval.all_ranked_chunks()[:5]:
                ch = rc.chunk
                await emit(
                    f"[Extract] `./{ch.relative_path}:{ch.start_line}-{ch.end_line}` "
                    f"({ch.symbol_name or ch.symbol_kind or 'chunk'}, score={rc.score})"
                )

            # Refuse to send empty context to Ollama for code-search questions
            if (
                intent.intent == IntentType.SEARCH_CODE
                and not retrieval.all_ranked_chunks()
            ):
                terms_str = ", ".join(intent.search_terms) or query.strip()
                return ContextResponse(
                    intent=intent,
                    status=ContextStatus.COMPLETED,
                    retrieval=retrieval,
                    direct_reply=(
                        f"No matching source files or symbols were found in '{workspace_root}' "
                        f"for: {terms_str}.\n"
                        "Please verify spelling or ask about a specific filename or relative path."
                    ),
                    progress_events=progress_events,
                    requires_llm=False,
                    intent_strategy=decision.strategy,
                    tool_action=decision.tool_action.value,
                    intent_latency_ms=decision.latency_ms,
                )

        context_block, used_tokens = ctx_mgr.assemble_context_block(
            workspace_root=workspace_root,
            intent=intent,
            available_tokens=budget.available_context_tokens,
            metadata=metadata,
            structure=structure,
            retrieval=retrieval,
            chunk_summaries=chunk_summaries,
            project_overview=project_overview,
        )
        final_budget = budget.model_copy(update={"used_context_tokens": used_tokens})
        await emit(f"[Context] Assembled {used_tokens} grounded context tokens")

        return ContextResponse(
            intent=intent,
            status=ContextStatus.COMPLETED,
            resolution=resolution,
            metadata=metadata,
            structure=structure,
            retrieval=retrieval,
            chunk_summaries=chunk_summaries,
            system_context_block=context_block,
            progress_events=progress_events,
            token_budget=final_budget,
            requires_llm=True,
            used_multi_pass=used_multi_pass,
            intent_strategy=decision.strategy,
            tool_action=decision.tool_action.value,
            intent_latency_ms=decision.latency_ms,
            intent_warning=decision.warning,
        )

    def _get_or_create_storage(self, workspace_root: Path) -> WorkflowStorage | None:
        if self.storage is not None:
            return self.storage
        if not self.enable_persistent_cache:
            return None
        try:
            self.storage = WorkflowStorage(workspace_root)
            return self.storage
        except OSError:
            return None

    def _get_storage_if_initialized(
        self, workspace_root: Path
    ) -> WorkflowStorage | None:
        if self.storage is not None:
            return self.storage
        db_file = workspace_root / ".ewwgravity" / "history.db"
        if db_file.exists():
            try:
                self.storage = WorkflowStorage(workspace_root)
                return self.storage
            except OSError:
                return None
        return None
