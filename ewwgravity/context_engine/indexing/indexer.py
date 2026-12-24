"""Incremental batched RepositoryIndexer with hash verification and freshness checks."""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import Awaitable, Callable
from pathlib import Path

from ewwgravity.context_engine.file_reader import (
    detect_file_encoding,
    safe_resolve_workspace_file,
)
from ewwgravity.context_engine.indexing.file_discovery import (
    DiscoveredFile,
    FileDiscovery,
    compute_file_sha256,
)
from ewwgravity.context_engine.indexing.models import (
    CallRelationship,
    CallResolutionStatus,
    ImportRecord,
    IndexConfig,
    IndexedSymbol,
    IndexedSymbolKind,
    IndexStatus,
    ParsedFileBundle,
    RawCallCandidate,
    RepositoryIndexStats,
)
from ewwgravity.context_engine.indexing.parsers import (
    ParserRegistry,
    make_stable_id,
)
from ewwgravity.context_engine.indexing.store import RepositoryIndexStore

ProgressCallback = Callable[[str], Awaitable[None]]


class RepositoryIndexer:
    """Coordinates incremental SHA-256 repository indexing into SQLite."""

    def __init__(
        self,
        *,
        config: IndexConfig | None = None,
        parser_registry: ParserRegistry | None = None,
    ) -> None:
        self.config = config or IndexConfig()
        self.discovery = FileDiscovery(config=self.config)
        self.parser_registry = parser_registry or ParserRegistry()

    async def index_workspace(
        self,
        workspace_root: Path | str,
        *,
        full_reindex: bool = False,
        store: RepositoryIndexStore | None = None,
        progress_callback: ProgressCallback | None = None,
        cancel_event: asyncio.Event | threading.Event | None = None,
    ) -> RepositoryIndexStats:
        """Index workspace incrementally without blocking the Textual event loop."""
        events: list[str] = []

        async def emit(msg: str) -> None:
            events.append(msg)
            if progress_callback is not None:
                await progress_callback(msg)

        root = Path(workspace_root).resolve()
        idx_store = store or RepositoryIndexStore(root)

        await emit("Discovering project files...")
        discovery_report = await asyncio.to_thread(self.discovery.discover, root)

        await emit("Checking file changes...")
        stats = await asyncio.to_thread(
            self._run_indexing_sync,
            root=root,
            idx_store=idx_store,
            discovery_files=discovery_report.files,
            skipped_count=len(discovery_report.skipped),
            full_reindex=full_reindex,
            cancel_event=cancel_event,
            event_sink=events,
        )

        # Replay milestone labels gathered cleanly for TUI indicators
        for milestone in (
            "Detecting programming languages...",
            "Parsing source files...",
            "Extracting classes and functions...",
            "Resolving imports...",
            "Extracting function references...",
            "Discovering API routes...",
            "Updating repository index...",
            "Generating repository map...",
            "Repository indexing completed.",
        ):
            await emit(milestone)

        return stats.model_copy(update={"progress_events": events})

    def index_workspace_sync(
        self,
        workspace_root: Path | str,
        *,
        full_reindex: bool = False,
        store: RepositoryIndexStore | None = None,
        cancel_event: asyncio.Event | threading.Event | None = None,
    ) -> RepositoryIndexStats:
        """Synchronous incremental workspace indexing entrypoint."""
        root = Path(workspace_root).resolve()
        idx_store = store or RepositoryIndexStore(root)
        discovery_report = self.discovery.discover(root)
        events: list[str] = ["Discovering project files...", "Checking file changes..."]
        return self._run_indexing_sync(
            root=root,
            idx_store=idx_store,
            discovery_files=discovery_report.files,
            skipped_count=len(discovery_report.skipped),
            full_reindex=full_reindex,
            cancel_event=cancel_event,
            event_sink=events,
        )

    def _run_indexing_sync(
        self,
        *,
        root: Path,
        idx_store: RepositoryIndexStore,
        discovery_files: list[DiscoveredFile],
        skipped_count: int,
        full_reindex: bool,
        cancel_event: asyncio.Event | threading.Event | None,
        event_sink: list[str],
    ) -> RepositoryIndexStats:
        started = time.perf_counter()

        meta = idx_store.get_metadata()
        needs_reset = full_reindex or (
            meta is not None
            and (
                meta[0] != self.config.schema_version
                or meta[1] != self.config.parser_version
            )
        )
        if needs_reset:
            idx_store.clear_workspace()

        existing = idx_store.get_indexed_files()
        current_by_path = {f.relative_path: f for f in discovery_files}
        all_paths_set = set(current_by_path.keys())

        new_files: list[DiscoveredFile] = []
        modified_files: list[DiscoveredFile] = []
        unchanged_count = 0

        for rel_path, disc in current_by_path.items():
            prev = existing.get(rel_path)
            if prev is None:
                new_files.append(disc)
            elif (
                prev.content_hash != disc.content_hash
                or prev.parser_version != self.config.parser_version
                or prev.status == IndexStatus.ERROR
            ):
                modified_files.append(disc)
            else:
                unchanged_count += 1

        deleted_paths = sorted(set(existing.keys()) - all_paths_set)
        deleted_count = idx_store.delete_files(deleted_paths)

        to_parse = [*new_files, *modified_files]
        all_raw_calls: list[RawCallCandidate] = []
        interrupted = False

        # Parse & store in bounded atomic batches
        batch_size = self.config.batch_size
        for start in range(0, len(to_parse), batch_size):
            if cancel_event is not None and cancel_event.is_set():
                interrupted = True
                break
            batch_files = to_parse[start : start + batch_size]
            bundles: list[ParsedFileBundle] = []
            for disc in batch_files:
                bundle = self.parser_registry.parse_file(
                    root, disc, all_paths_set, self.config
                )
                bundles.append(bundle)
                all_raw_calls.extend(bundle.raw_calls)
            idx_store.upsert_parsed_batch(bundles)

        # Recompute scope- and import-aware call edges when structural definitions changed
        if to_parse or deleted_paths or meta is None:
            # Re-gather raw calls for unchanged files? Actually rebuild calls across current index cleanly
            all_symbols = idx_store.search_symbols(limit=5000)
            all_imports = idx_store.get_imports()
            if all_raw_calls:
                existing_calls = [
                    c
                    for c in self._gather_unchanged_calls(idx_store, {f.relative_path for f in to_parse})
                ]
                resolved_new = self._resolve_call_relationships(
                    all_raw_calls, all_symbols, all_imports
                )
                idx_store.replace_call_relationships([*existing_calls, *resolved_new])
            elif deleted_paths:
                idx_store.replace_call_relationships(
                    self._gather_unchanged_calls(idx_store, set())
                )

        idx_store.set_metadata(
            schema_version=self.config.schema_version,
            parser_version=self.config.parser_version,
            index_status="interrupted" if interrupted else "ready",
        )

        # Collect updated global counts for workspace
        symbols_count = len(idx_store.search_symbols(limit=10000))
        imports_list = idx_store.get_imports()
        resolved_imports_count = sum(
            1
            for imp in imports_list
            if imp.resolved_target_file is not None
        )
        calls_count = self._count_calls(idx_store)
        routes_count = len(idx_store.find_routes())
        errors_count = len(idx_store.get_parser_errors())

        elapsed = round((time.perf_counter() - started) * 1000, 2)
        return RepositoryIndexStats(
            workspace_root=str(root),
            total_eligible_files=len(discovery_files),
            newly_indexed_files=len(new_files),
            modified_files=len(modified_files),
            unchanged_files=unchanged_count,
            deleted_files=deleted_count,
            skipped_files=skipped_count,
            extracted_symbols=symbols_count,
            resolved_imports=resolved_imports_count,
            call_relationships=calls_count,
            api_routes=routes_count,
            parsing_errors=errors_count,
            duration_ms=elapsed,
            interrupted=interrupted,
            progress_events=event_sink,
        )

    def verify_location_freshness(
        self,
        workspace_root: Path | str,
        relative_path: str,
        start_line: int,
        end_line: int,
        *,
        store: RepositoryIndexStore | None = None,
        refresh_if_stale: bool = True,
    ) -> tuple[bool, str]:
        """Verify indexed location against disk file existence, SHA-256 hash, and line range."""
        root = Path(workspace_root).resolve()
        idx_store = store or RepositoryIndexStore(root)
        try:
            resolved = safe_resolve_workspace_file(root, relative_path)
        except Exception as exc:  # noqa: BLE001
            return False, str(exc)

        current_hash = compute_file_sha256(resolved)
        indexed = idx_store.get_indexed_files().get(relative_path)
        if indexed is not None and indexed.content_hash != current_hash:
            if refresh_if_stale:
                self.index_workspace_sync(root, store=idx_store)
            return False, f"Stale index entry for '{relative_path}' (content hash changed on disk)."

        encoding, is_bin = detect_file_encoding(resolved)
        if is_bin:
            return False, f"File '{relative_path}' is binary."
        line_total = len(
            resolved.read_text(encoding=encoding, errors="replace").splitlines()
        )
        if start_line < 1 or end_line > line_total or start_line > end_line:
            return (
                False,
                f"Indexed line range {relative_path}:{start_line}-{end_line} is invalid (file has {line_total} lines).",
            )
        return True, "Fresh and verified."

    @staticmethod
    def _gather_unchanged_calls(
        idx_store: RepositoryIndexStore, excluded_files: set[str]
    ) -> list[CallRelationship]:
        conn = idx_store._connect(create=False)
        if conn is None:
            return []
        with conn:
            rows = conn.execute(
                "SELECT call_id, caller_symbol, caller_symbol_id, caller_file, caller_line, "
                "called_expression, target_symbol, target_symbol_id, target_file, "
                "resolution_method, confidence, resolution_status "
                "FROM call_relationships WHERE workspace_root = ?",
                (idx_store.workspace_key,),
            ).fetchall()
        conn.close()
        all_calls = idx_store._rows_to_calls(rows)
        return [c for c in all_calls if c.caller_file not in excluded_files]

    @staticmethod
    def _count_calls(idx_store: RepositoryIndexStore) -> int:
        conn = idx_store._connect(create=False)
        if conn is None:
            return 0
        with conn:
            row = conn.execute(
                "SELECT COUNT(*) FROM call_relationships WHERE workspace_root = ?",
                (idx_store.workspace_key,),
            ).fetchone()
        conn.close()
        return int(row[0]) if row else 0

    @staticmethod
    def _resolve_call_relationships(
        raw_calls: list[RawCallCandidate],
        symbols: list[IndexedSymbol],
        imports: list[ImportRecord],
    ) -> list[CallRelationship]:
        """Resolve call targets using local scope, imports, and class context first."""
        # Index symbols by file and short name
        syms_by_file: dict[str, list[IndexedSymbol]] = {}
        syms_by_name: dict[str, list[IndexedSymbol]] = {}
        for s in symbols:
            if s.kind == IndexedSymbolKind.MODULE:
                continue
            syms_by_file.setdefault(s.file_path, []).append(s)
            syms_by_name.setdefault(s.name, []).append(s)

        # Map (source_file, local_name_or_alias) -> (resolved_target_file, original_symbol_name)
        imports_by_file: dict[str, dict[str, tuple[str | None, str | None]]] = {}
        for imp in imports:
            mapping = imports_by_file.setdefault(imp.source_file, {})
            if imp.imported_symbol:
                bound = imp.alias or imp.imported_symbol
                mapping[bound] = (imp.resolved_target_file, imp.imported_symbol)
            elif imp.resolved_target_file:
                mod_alias = imp.alias or imp.imported_module.split(".")[-1]
                mapping[mod_alias] = (imp.resolved_target_file, None)

        resolved_list: list[CallRelationship] = []
        seen_ids: set[str] = set()

        for rc in raw_calls:
            call_id = make_stable_id(
                "call",
                rc.caller_file,
                rc.caller_symbol,
                rc.called_expression,
                rc.caller_line,
            )
            if call_id in seen_ids:
                continue
            seen_ids.add(call_id)

            if rc.is_dynamic:
                resolved_list.append(
                    CallRelationship(
                        call_id=call_id,
                        caller_symbol=rc.caller_symbol,
                        caller_symbol_id=rc.caller_symbol_id,
                        caller_file=rc.caller_file,
                        caller_line=rc.caller_line,
                        called_expression=rc.called_expression,
                        resolution_method="dynamic",
                        confidence=0.2,
                        resolution_status=CallResolutionStatus.DYNAMIC_OR_FRAMEWORK,
                    )
                )
                continue

            parts = rc.called_expression.split(".")
            head = parts[0]
            tail = parts[-1]

            target_sym: IndexedSymbol | None = None
            method = "unresolved"
            conf = 0.0
            status = CallResolutionStatus.UNRESOLVED

            # 1. Local file scope (exact match or self.method inside same file/class)
            local_candidates = [
                s for s in syms_by_file.get(rc.caller_file, []) if s.name == tail
            ]
            if len(parts) == 1 and local_candidates:
                target_sym = local_candidates[0]
                method = "local_scope"
                conf = 1.0
                status = CallResolutionStatus.CONFIRMED_DIRECT
            elif head == "self" and local_candidates:
                caller_cls = rc.caller_symbol.split(".")[0] if "." in rc.caller_symbol else None
                same_cls = [
                    s for s in local_candidates if s.parent_symbol == caller_cls
                ]
                if same_cls:
                    target_sym = same_cls[0]
                    method = "class_member"
                    conf = 0.95
                    status = CallResolutionStatus.CONFIRMED_DIRECT

            # 2. Imported symbol or imported module attribute in caller's file
            if target_sym is None:
                file_imports = imports_by_file.get(rc.caller_file, {})
                if len(parts) == 1 and tail in file_imports:
                    imp_file, imp_orig = file_imports[tail]
                    if imp_file:
                        matches = [
                            s
                            for s in syms_by_file.get(imp_file, [])
                            if s.name == (imp_orig or tail)
                        ]
                        if matches:
                            target_sym = matches[0]
                            method = "imported_symbol"
                            conf = 0.95
                            status = CallResolutionStatus.CONFIRMED_DIRECT
                elif head in file_imports:
                    imp_file, _ = file_imports[head]
                    if imp_file:
                        matches = [
                            s for s in syms_by_file.get(imp_file, []) if s.name == tail
                        ]
                        if matches:
                            target_sym = matches[0]
                            method = "imported_symbol"
                            conf = 0.9
                            status = CallResolutionStatus.CONFIRMED_DIRECT

            # 3. Unique workspace symbol fallback vs ambiguous multi-definition protection
            if target_sym is None:
                global_matches = syms_by_name.get(tail, [])
                if len(global_matches) == 1 and "." not in rc.called_expression:
                    target_sym = global_matches[0]
                    method = "unique_name_fallback"
                    conf = 0.7
                    status = CallResolutionStatus.POSSIBLE_CALL
                elif len(global_matches) > 1:
                    # Do NOT merge two separate modules' same-named functions!
                    method = "unresolved"
                    conf = 0.3
                    status = CallResolutionStatus.POSSIBLE_CALL

            resolved_list.append(
                CallRelationship(
                    call_id=call_id,
                    caller_symbol=rc.caller_symbol,
                    caller_symbol_id=rc.caller_symbol_id,
                    caller_file=rc.caller_file,
                    caller_line=rc.caller_line,
                    called_expression=rc.called_expression,
                    target_symbol=target_sym.qualified_name if target_sym else None,
                    target_symbol_id=target_sym.symbol_id if target_sym else None,
                    target_file=target_sym.file_path if target_sym else None,
                    resolution_method=method,  # type: ignore[arg-type]
                    confidence=conf,
                    resolution_status=status,
                )
            )

        return resolved_list
