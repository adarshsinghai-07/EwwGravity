"""Bounded InvestigationExecutor coordinating predefined read-only repository tools."""

from __future__ import annotations

import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
from pathlib import Path

from ewwgravity.agents.explorer import (
    ConfigurationInspector,
    TechnologyDetector,
    WorkspaceScanner,
    collect_readonly_chat_context,
)
from ewwgravity.agents.explorer_models import ExplorerConfig
from ewwgravity.context_engine.chunk_manager import ChunkManager
from ewwgravity.context_engine.code_analyzer import CodeAnalyzer
from ewwgravity.context_engine.file_reader import (
    detect_file_encoding,
    safe_resolve_workspace_file,
)
from ewwgravity.context_engine.file_resolver import FileResolver
from ewwgravity.context_engine.indexing.store import RepositoryIndexStore
from ewwgravity.context_engine.investigation.models import (
    CodeRelationship,
    EvidenceItem,
    EvidenceType,
    InvestigationFinding,
    InvestigationOperation,
    InvestigationPlan,
    InvestigationResult,
    InvestigationStatus,
    InvestigationType,
    RouteMatch,
)
from ewwgravity.context_engine.investigation.relationship_analyzer import (
    FileAnalysisArtifacts,
    RelationshipAnalyzer,
)
from ewwgravity.context_engine.models import DetectedIntent, IntentType
from ewwgravity.context_engine.retrieval_engine import RetrievalEngine

ProgressCallback = Callable[[str], Awaitable[None]]


class InvestigationExecutor:
    """Executes predefined Python investigation steps cleanly and without loops."""

    def __init__(
        self,
        *,
        explorer_config: ExplorerConfig | None = None,
        file_resolver: FileResolver | None = None,
        code_analyzer: CodeAnalyzer | None = None,
        chunk_manager: ChunkManager | None = None,
        retrieval_engine: RetrievalEngine | None = None,
        relationship_analyzer: RelationshipAnalyzer | None = None,
    ) -> None:
        self.config = explorer_config or ExplorerConfig()
        self.file_resolver = file_resolver or FileResolver(config=self.config)
        self.code_analyzer = code_analyzer or CodeAnalyzer(config=self.config)
        self.chunk_manager = chunk_manager or ChunkManager(config=self.config)
        self.retrieval_engine = retrieval_engine or RetrievalEngine(
            file_resolver=self.file_resolver,
            code_analyzer=self.code_analyzer,
            chunk_manager=self.chunk_manager,
            config=self.config,
        )
        self.relationship_analyzer = relationship_analyzer or RelationshipAnalyzer(
            config=self.config
        )

    async def execute(
        self,
        plan: InvestigationPlan,
        *,
        progress_callback: ProgressCallback | None = None,
    ) -> InvestigationResult:
        """Execute steps in ``plan`` safely within workspace and step budgets."""
        root = Path(plan.target.workspace_root).resolve()
        progress_events: list[str] = []

        async def emit(msg: str) -> None:
            progress_events.append(msg)
            if progress_callback is not None:
                await progress_callback(msg)

        if plan.needs_clarification:
            return InvestigationResult(
                plan=plan,
                status=InvestigationStatus.NEEDS_CLARIFICATION,
                missing_information=list(plan.uncertainties),
                progress_events=progress_events,
            )

        index_store = RepositoryIndexStore(root)
        indexed_files_map = index_store.get_indexed_files()
        raw_workspace_files = (
            sorted(indexed_files_map.keys())
            if indexed_files_map
            else self.file_resolver.list_workspace_files(root)
        )
        ranking_terms = list(plan.target.keywords or [])
        if plan.target.api_topic:
            ranking_terms.extend(
                part
                for part in plan.target.api_topic.replace("/", " ").split()
                if len(part) >= 2
            )
        if plan.target.symbol_name:
            ranking_terms.append(plan.target.symbol_name)
        workspace_files = self._rank_investigation_paths(
            raw_workspace_files,
            ranking_terms,
            route_bias=(
                plan.investigation_type
                in {
                    InvestigationType.API_ANALYSIS,
                    InvestigationType.EXECUTION_FLOW_ANALYSIS,
                }
            ),
        )[: max(plan.max_files_to_scan, 300)]
        await emit(
            f"[Scan] Discovered {len(raw_workspace_files)} files; exploring top {len(workspace_files)} prioritized paths"
        )
        state = _ExecutionState(
            root=root,
            workspace_files=workspace_files,
            analyzer=self.relationship_analyzer,
            config=self.config,
        )

        executed_ops: set[tuple[str, str]] = set()
        updated_steps = []
        steps_ran = 0
        total_planned_steps = min(len(plan.steps), plan.max_steps)

        for step in plan.steps:
            if steps_ran >= plan.max_steps:
                state.limitations.append(
                    f"Investigation stopped after reaching step limit ({plan.max_steps})."
                )
                updated_steps.append(step)
                continue

            target_sig = "|".join(
                [
                    plan.target.file_path or "",
                    plan.target.symbol_name or "",
                    plan.target.api_topic or "",
                ]
            )
            op_key = (step.operation.value, target_sig)
            if op_key in executed_ops:
                updated_steps.append(
                    step.model_copy(
                        update={
                            "status": InvestigationStatus.COMPLETED,
                            "notes": "Skipped duplicate search already performed.",
                        }
                    )
                )
                continue
            executed_ops.add(op_key)
            steps_ran += 1

            await emit(
                f"[Step {steps_ran}/{total_planned_steps}] "
                f"{self._progress_message_for_step(step.operation)}"
            )
            step_ev_ids = await asyncio.to_thread(
                self._run_operation, step.operation, plan, state
            )
            for trace_msg in state.drain_traces():
                await emit(trace_msg)
            step_status = (
                InvestigationStatus.COMPLETED
                if step_ev_ids or state.routes or state.relationships
                else InvestigationStatus.PARTIAL
            )
            updated_steps.append(
                step.model_copy(
                    update={"status": step_status, "evidence_ids": step_ev_ids}
                )
            )

        updated_plan = plan.model_copy(update={"steps": updated_steps})
        status = (
            InvestigationStatus.COMPLETED
            if state.evidence or state.routes or state.findings
            else InvestigationStatus.PARTIAL
        )

        return InvestigationResult(
            plan=updated_plan,
            status=status,
            evidence=state.evidence,
            relationships=self._dedupe_relationships(state.relationships),
            routes=state.routes,
            findings=state.findings,
            unsuccessful_searches=state.unsuccessful_searches,
            missing_information=state.missing_information,
            limitations=list(dict.fromkeys(state.limitations)),
            progress_events=progress_events,
        )

    def _run_operation(
        self,
        op: InvestigationOperation,
        plan: InvestigationPlan,
        state: _ExecutionState,
    ) -> list[str]:
        before_idx = len(state.evidence)

        if op == InvestigationOperation.INSPECT_PROJECT_STRUCTURE:
            self._op_inspect_project_structure(plan, state)
        elif op == InvestigationOperation.INSPECT_CONFIG_MANIFESTS:
            self._op_inspect_configs(state)
        elif op == InvestigationOperation.FIND_ENTRY_POINTS:
            self._op_find_entry_points(state)
        elif op == InvestigationOperation.RESOLVE_TARGET_FILE:
            self._op_resolve_target_file(plan, state)
        elif op == InvestigationOperation.SEARCH_ROUTES:
            self._op_search_routes(plan, state)
        elif op == InvestigationOperation.FIND_SYMBOL_DEFINITION:
            self._op_find_symbol_definition(plan, state)
        elif op == InvestigationOperation.FIND_SYMBOL_CALLERS:
            self._op_find_symbol_callers(plan, state)
        elif op == InvestigationOperation.TRACE_IMPORTS_AND_DEPS:
            self._op_trace_imports(plan, state)
        elif op == InvestigationOperation.TRACE_SERVICE_AND_DB:
            self._op_trace_service_and_db(plan, state)
        elif op == InvestigationOperation.FIND_MIDDLEWARE_AND_AUTH:
            self._op_find_middleware_and_auth(plan, state)
        elif op == InvestigationOperation.FIND_RESPONSE_AND_ERRORS:
            self._op_find_response_and_errors(plan, state)
        elif op == InvestigationOperation.FIND_RELATED_TESTS:
            self._op_find_related_tests(plan, state)
        elif op == InvestigationOperation.RETRIEVE_CODE_CONTEXT:
            self._op_retrieve_code_context(plan, state)

        return [ev.evidence_id for ev in state.evidence[before_idx:]]

    # ------------------------------------------------------------------
    # Predefined Python-only repository operations
    # ------------------------------------------------------------------

    def _op_inspect_project_structure(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        scanner = WorkspaceScanner(self.config)
        directories, files, _, scan_warnings, scan_limitations, _ = scanner.scan(
            state.root
        )
        state.limitations.extend([*scan_warnings, *scan_limitations])
        languages = dict(Counter(f.language for f in files if f.language))
        summary = collect_readonly_chat_context(state.root, max_source_chars=3000)
        state.project_overview_text = summary
        state.findings.append(
            InvestigationFinding(
                finding_id=f"find-{len(state.findings) + 1}",
                title="Project Structure & Languages",
                summary=(
                    f"Scanned {len(files)} files across {len(directories)} directories. "
                    f"Languages: {', '.join(f'{k} ({v})' for k, v in languages.items()) or 'None detected'}."
                ),
                confirmed=True,
            )
        )

    def _op_inspect_configs(self, state: _ExecutionState) -> None:
        scanner = WorkspaceScanner(self.config)
        _, files, _, _, _, _ = scanner.scan(state.root)
        languages = dict(Counter(f.language for f in files if f.language))
        cfg_inspector = ConfigurationInspector(self.config)
        configs, _, warnings = cfg_inspector.inspect_configs(state.root, files)
        state.limitations.extend(warnings)
        techs = TechnologyDetector().detect_technologies(files, configs, languages)

        for cfg in configs[:8]:
            state.trace(f"[Explore] Inspecting config manifest `./{cfg.relative_path}`")
            lines = state.get_lines(cfg.relative_path)
            if lines:
                state.add_evidence(
                    relative_path=cfg.relative_path,
                    start_line=1,
                    end_line=min(len(lines), 30),
                    symbol_name=None,
                    evidence_type=EvidenceType.CONFIGURATION,
                    reason=(
                        f"Project configuration manifest ({cfg.project_name or cfg.relative_path}; "
                        f"dependencies: {', '.join(cfg.dependencies[:8]) or 'none listed'})."
                    ),
                )

        if techs or configs:
            tech_list = ", ".join(t.name for t in techs) or "none detected"
            deps = []
            for cfg in configs:
                deps.extend(cfg.dependencies)
            state.findings.append(
                InvestigationFinding(
                    finding_id=f"find-{len(state.findings) + 1}",
                    title="Detected Technologies & Dependencies",
                    summary=(
                        f"Frameworks/Tools: {tech_list}. "
                        f"Declared dependencies: {', '.join(dict.fromkeys(deps[:15])) or 'none'}."
                    ),
                    confirmed=True,
                )
            )

    def _op_find_entry_points(self, state: _ExecutionState) -> None:
        entry_candidates = [
            rel
            for rel in state.workspace_files
            if Path(rel).name.lower()
            in {
                "main.py",
                "app.py",
                "server.py",
                "wsgi.py",
                "asgi.py",
                "manage.py",
                "index.js",
                "index.ts",
                "app.js",
                "app.ts",
                "server.js",
                "server.ts",
                "main.go",
                "main.rs",
                "cli.py",
            }
            or rel.endswith("/cli/main.py")
        ]
        for rel in entry_candidates[:6]:
            state.trace(f"[Explore] Inspecting entry point `./{rel}`")
            lines = state.get_lines(rel)
            if not lines:
                continue
            state.focus_files.append(rel)
            ev = state.add_evidence(
                relative_path=rel,
                start_line=1,
                end_line=min(len(lines), 35),
                symbol_name=None,
                evidence_type=EvidenceType.DEFINITION,
                reason=f"Application entry-point candidate `{rel}`.",
            )
            if ev:
                state.findings.append(
                    InvestigationFinding(
                        finding_id=f"find-{len(state.findings) + 1}",
                        title=f"Entry Point: {rel}",
                        summary=f"Identified `{rel}` ({len(lines)} lines) as an application entry point.",
                        confirmed=True,
                        evidence_ids=[ev.evidence_id],
                    )
                )

    def _op_resolve_target_file(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        if not plan.target.file_path:
            return
        res = self.file_resolver.resolve(state.root, plan.target.file_path)
        if res.status == "resolved" and res.resolved_path:
            state.focus_files.append(res.resolved_path)
        else:
            state.unsuccessful_searches.append(f"resolve:{plan.target.file_path}")
            state.missing_information.append(res.message)

    @staticmethod
    def _rank_investigation_paths(
        files: list[str], terms: list[str], *, route_bias: bool = False
    ) -> list[str]:
        """Prioritize core application files above scratch scripts, migrations, and tests."""
        low_terms = [t.lower() for t in terms if len(t) >= 2]
        route_hints = ("route", "router", "api", "controller", "view", "endpoint", "main")
        core_dirs = ("/app/", "/src/", "/api/", "/routers/", "/routes/", "/services/", "/repositories/", "/core/")
        scratch_prefixes = ("old_", "debug_", "check_", "tmp_", "test_", "verify_")
        backup_dir_cues = ("/new folder/", "/new_folder/", "/backup/", "/backups/", "/archive/", "/copy of ", "/old/")
        code_exts = {".py", ".ts", ".tsx", ".js", ".jsx", ".go", ".java", ".rs", ".rb", ".php", ".cs"}

        def sort_key(rel: str) -> tuple[int, int, int, int, str]:
            base_tier = RetrievalEngine._path_priority_tier(rel)
            low = f"/{rel.lower()}"
            name = Path(rel).name.lower()
            ext = Path(rel).suffix.lower()
            is_backup_dir = any(cue in low for cue in backup_dir_cues)
            is_scratch = any(name.startswith(pref) for pref in scratch_prefixes) or "/scripts/" in low
            in_core_dir = any(seg in low for seg in core_dirs)
            # Effective tier: 0 = core source dir, 1 = other code, 2 = scratch/backup/scripts, 3 = tests, 4 = migrations
            if base_tier == 2:
                eff_tier = 4
            elif base_tier == 1:
                eff_tier = 3
            elif is_backup_dir or is_scratch:
                eff_tier = 2
            elif in_core_dir:
                eff_tier = 0
            else:
                eff_tier = 1

            non_code_penalty = 0 if ext in code_exts else 1
            term_hits = sum(1 for t in low_terms if t in low)
            route_hit = (
                0
                if not route_bias
                else (0 if any(h in low for h in route_hints) else 1)
            )
            return (eff_tier, non_code_penalty, -term_hits, route_hit, rel)

        return sorted(files, key=sort_key)

    def _op_search_routes(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        stop_route_words = {
            "api",
            "apis",
            "endpoint",
            "endpoints",
            "route",
            "routes",
            "how",
            "work",
            "works",
            "working",
            "flow",
            "will",
            "would",
            "can",
            "should",
            "from",
            "starting",
            "start",
            "beginning",
            "to",
            "end",
            "finish",
            "get",
            "gets",
            "being",
            "been",
        }
        terms = [
            t.lower()
            for t in (plan.target.keywords or [])
            if len(t) >= 2 and t.lower() not in stop_route_words
        ]
        if plan.target.api_topic:
            for part in plan.target.api_topic.lower().replace("/", " ").split():
                if len(part) >= 2 and part not in terms and part not in stop_route_words:
                    terms.append(part)

        # Expand action verb aliases so "placed" also matches "create" handlers
        synonyms = {
            "placed": ("place", "create"),
            "place": ("placed", "create"),
            "created": ("create", "place"),
            "create": ("created", "place"),
            "paid": ("pay", "payment"),
            "pay": ("paid", "payment"),
        }
        search_terms = list(terms)
        for term in list(terms):
            for alias in synonyms.get(term, ()):
                if alias not in search_terms:
                    search_terms.append(alias)

        prioritized = self._rank_investigation_paths(
            state.workspace_files, search_terms, route_bias=True
        )[:140]

        scored_routes: list[tuple[tuple[int, int, int, int, int, int, str], RouteMatch]] = []
        write_intent = any(
            t in {"create", "created", "add", "new", "place", "placed", "submit", "post"}
            for t in search_terms
        )
        is_flow_mode = (
            plan.investigation_type == InvestigationType.EXECUTION_FLOW_ANALYSIS
        )
        lifecycle_route_hints = ("/status", "mark-paid", "mark_paid", "/kitchen", "create-payment")
        secondary_route_hints = (
            "split",
            "external",
            "arrive",
            "location",
            "share-receipt",
            "apply-coupon",
            "/reports/",
            "/move",
            "assign-vehicle",
            "order-issues",
        )
        # Explore prioritized route files and matched endpoints
        for idx, rel in enumerate(prioritized):
            if idx < 4:
                state.trace(f"[Explore] Scanning `./{rel}` for routes")
            artifacts = state.get_artifacts(rel)
            if not artifacts or not artifacts.routes:
                continue
            state.limitations.extend(artifacts.warnings)
            file_tier = 0 if any(seg in f"/{rel.lower()}" for seg in ("/app/", "/src/", "/api/", "/routers/")) else 1
            if any(Path(rel).name.lower().startswith(p) for p in ("old_", "debug_", "check_")):
                file_tier = 2
            for route in artifacts.routes:
                if plan.target.http_method and route.http_method != plan.target.http_method:
                    continue
                route_sig = f"{route.endpoint_path} {route.handler_name or ''}".lower()
                haystack = f"{route_sig} {rel}".lower()
                if not search_terms or any(t in haystack for t in search_terms):
                    distinct_hits = sum(1 for t in set(search_terms) if t in haystack)
                    handler_hits = sum(1 for t in set(search_terms) if t in route_sig)
                    if any(h in route_sig for h in secondary_route_hints) or (
                        write_intent and route.http_method == "GET" and not any(h in route_sig for h in lifecycle_route_hints)
                    ):
                        role_tier = 2
                    elif is_flow_mode and any(h in route_sig for h in lifecycle_route_hints):
                        role_tier = 0
                    else:
                        role_tier = 0
                    method_bonus = 0 if (write_intent and route.http_method == "POST") else 1
                    is_primary_create = 0 if any(h in route_sig for h in ("create", "place")) else 1
                    scored_routes.append(
                        (
                            (
                                role_tier,
                                is_primary_create if role_tier == 0 else 1,
                                -distinct_hits,
                                -handler_hits,
                                file_tier,
                                method_bonus,
                                f"{rel}:{route.start_line}",
                            ),
                            route,
                        )
                    )

        scored_routes.sort(key=lambda item: item[0])
        # When multi-term or domain-noun matches exist (e.g. matching both "create" and "order"),
        # drop routes that matched ONLY a generic CRUD verb like "create" or "get".
        generic_verbs = {
            "create",
            "created",
            "place",
            "placed",
            "get",
            "list",
            "update",
            "delete",
            "add",
            "edit",
            "show",
            "fetch",
        }
        non_generic_terms = {t for t in search_terms if t not in generic_verbs}
        if non_generic_terms:
            noun_matched = [
                item[1]
                for item in scored_routes
                if any(
                    nt in f"{item[1].endpoint_path} {item[1].handler_name or ''} {item[1].relative_path}".lower()
                    for nt in non_generic_terms
                )
            ]
            matched_routes = noun_matched or [item[1] for item in scored_routes]
        else:
            matched_routes = [item[1] for item in scored_routes]

        if not matched_routes:
            state.unsuccessful_searches.append(
                f"routes:{plan.target.api_topic or plan.target.query}"
            )
            state.missing_information.append(
                "No explicit HTTP route decorators matched the query; falling back to keyword/symbol retrieval."
            )
            self._op_retrieve_code_context(plan, state)
            return

        # Keep top matching endpoints distinct; cap heavy excerpts to top 5 routes
        for route_idx, route in enumerate(matched_routes[:10]):
            state.routes.append(route)
            if route_idx < 5:
                state.trace(
                    f"[Extract] Route `{route.http_method} {route.endpoint_path}` -> "
                    f"`{route.handler_name or 'anonymous'}` (`./{route.relative_path}:{route.start_line}-{route.end_line}`)"
                )
                if route.relative_path not in state.focus_files:
                    state.focus_files.append(route.relative_path)
                if route.handler_name and route.handler_name not in state.focus_symbols:
                    state.focus_symbols.append(route.handler_name)

            ev = (
                state.add_evidence(
                    relative_path=route.relative_path,
                    start_line=route.start_line,
                    end_line=min(route.end_line, route.start_line + 65),
                    symbol_name=route.handler_name,
                    evidence_type=EvidenceType.ROUTE,
                    reason=(
                        f"Route `{route.http_method} {route.endpoint_path}` handled by "
                        f"`{route.handler_name or 'anonymous'}`."
                    ),
                )
                if route_idx < 5
                else None
            )
            if ev:
                state.findings.append(
                    InvestigationFinding(
                        finding_id=f"find-{len(state.findings) + 1}",
                        title=f"Endpoint {route.http_method} {route.endpoint_path}",
                        summary=(
                            f"Defined in `{route.relative_path}:{route.start_line}-{route.end_line}` -> "
                            f"handler `{route.handler_name or 'unknown'}`"
                            f"{f' (middleware/deps: {route.middleware_or_deps})' if route.middleware_or_deps else ''}."
                        ),
                        confirmed=True,
                        evidence_ids=[ev.evidence_id],
                    )
                )

    def _op_find_symbol_definition(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        symbol = plan.target.symbol_name
        if not symbol:
            return
        short_sym = symbol.split(".")[-1]
        found_any = False

        candidates = (
            [plan.target.file_path]
            if plan.target.file_path
            else state.workspace_files[:120]
        )
        for rel in candidates:
            if not rel:
                continue
            artifacts = state.get_artifacts(rel)
            if not artifacts:
                continue
            for kind, s_ln, e_ln, name in artifacts.definitions:
                if name == symbol or name.split(".")[-1] == short_sym:
                    found_any = True
                    if rel not in state.focus_files:
                        state.focus_files.append(rel)
                    state.trace(
                        f"[Extract] Code `{name}` (`./{rel}:{s_ln}-{e_ln}`)"
                    )
                    if name not in state.focus_symbols:
                        state.focus_symbols.append(name)
                    ev = state.add_evidence(
                        relative_path=rel,
                        start_line=s_ln,
                        end_line=min(e_ln, s_ln + 35),
                        symbol_name=name,
                        evidence_type=EvidenceType.DEFINITION,
                        reason=f"Definition of {kind} `{name}`.",
                    )
                    if ev:
                        state.trace(
                            f"[Extract] Symbol `{name}` (`./{rel}:{s_ln}-{e_ln}`)"
                        )
                        state.findings.append(
                            InvestigationFinding(
                                finding_id=f"find-{len(state.findings) + 1}",
                                title=f"Definition of `{name}`",
                                summary=f"Defined as `{kind} {name}` at `{rel}:{s_ln}-{e_ln}`.",
                                confirmed=True,
                                evidence_ids=[ev.evidence_id],
                            )
                        )

        if not found_any:
            state.unsuccessful_searches.append(f"definition:{symbol}")
            state.missing_information.append(
                f"No static definition found for symbol `{symbol}` in scanned workspace files."
            )

    def _op_find_symbol_callers(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        symbol = plan.target.symbol_name
        if not symbol:
            return
        short_target = symbol.split(".")[-1]
        direct_callers: set[str] = set()

        for rel in state.workspace_files[:120]:
            artifacts = state.get_artifacts(rel)
            if not artifacts:
                continue
            for rel_ship in artifacts.relationships:
                if rel_ship.relationship_type not in {
                    "calls",
                    "delegates_to_service",
                    "queries_db",
                    "tests",
                }:
                    continue
                callee_short = rel_ship.target_symbol.split(".")[-1]
                if callee_short != short_target:
                    continue
                state.relationships.append(rel_ship)
                caller_short = rel_ship.source_symbol.split(".")[-1]
                if caller_short not in {"<module>", short_target}:
                    direct_callers.add(caller_short)
                ev_type = (
                    EvidenceType.TEST
                    if rel_ship.relationship_type == "tests"
                    else EvidenceType.CONDITION
                    if rel_ship.conditional
                    else EvidenceType.CALL_SITE
                )
                cond_note = (
                    f" under condition `{rel_ship.condition_summary}`"
                    if rel_ship.condition_summary
                    else ""
                )
                state.add_evidence(
                    relative_path=rel,
                    start_line=max(1, rel_ship.start_line - 2),
                    end_line=rel_ship.end_line + 3,
                    symbol_name=rel_ship.source_symbol,
                    evidence_type=ev_type,
                    reason=f"`{rel_ship.source_symbol}` calls `{rel_ship.target_symbol}`{cond_note}.",
                    confirmed=rel_ship.confirmed,
                )

            # Record indirect/callback/decorator references cleanly
            for ref_name, ln, desc in artifacts.indirect_references:
                if ref_name.split(".")[-1] == short_target or short_target in desc:
                    state.add_evidence(
                        relative_path=rel,
                        start_line=max(1, ln - 1),
                        end_line=ln + 4,
                        symbol_name=ref_name,
                        evidence_type=EvidenceType.CALL_SITE,
                        reason=f"Indirect/framework reference: {desc}",
                        confidence=0.8,
                        confirmed=False,
                    )

        # Trace 2nd-hop callers (e.g. checkout() -> process_cart() -> create_order())
        if direct_callers:
            for rel in state.workspace_files[:120]:
                artifacts = state.get_artifacts(rel)
                if not artifacts:
                    continue
                for rel_ship in artifacts.relationships:
                    if rel_ship.target_symbol.split(".")[-1] in direct_callers:
                        state.relationships.append(rel_ship)
                        state.add_evidence(
                            relative_path=rel,
                            start_line=max(1, rel_ship.start_line - 1),
                            end_line=rel_ship.end_line + 2,
                            symbol_name=rel_ship.source_symbol,
                            evidence_type=EvidenceType.CALL_SITE,
                            reason=(
                                f"Indirect caller `{rel_ship.source_symbol}` calls `{rel_ship.target_symbol}` "
                                f"which leads to `{symbol}`."
                            ),
                            confirmed=rel_ship.confirmed,
                        )
        else:
            state.unsuccessful_searches.append(f"direct_callers:{symbol}")

        # Always document static call-analysis boundary honestly
        state.limitations.append(
            "Static call analysis inspects direct calls, decorators, and common dispatchers; "
            "dynamic dispatch, reflection (getattr), or external framework triggers may invoke functions dynamically."
        )

    def _op_trace_imports(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        target_files = state.focus_files[:6] or state.workspace_files[:10]
        target_sym = (plan.target.symbol_name or "").split(".")[-1]

        files_to_check = list(dict.fromkeys([*target_files, *state.workspace_files[:60]]))
        for rel in files_to_check:
            artifacts = state.get_artifacts(rel)
            if not artifacts:
                continue
            for rel_ship in artifacts.relationships:
                if rel_ship.relationship_type not in {"imports", "inherits"}:
                    continue
                if rel in state.focus_files or (
                    target_sym and rel_ship.target_symbol.split(".")[-1] == target_sym
                ):
                    state.relationships.append(rel_ship)
                    state.add_evidence(
                        relative_path=rel,
                        start_line=rel_ship.start_line,
                        end_line=rel_ship.end_line,
                        symbol_name=rel_ship.target_symbol,
                        evidence_type=EvidenceType.IMPORT,
                        reason=(
                            f"`{rel}` {rel_ship.relationship_type} `{rel_ship.target_symbol}`."
                        ),
                        confirmed=rel_ship.confirmed,
                    )

    def _op_trace_service_and_db(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        """Trace calls starting from matched handlers/files into services and DB layers."""
        seed_symbols = set(state.focus_symbols)
        seed_files = list(dict.fromkeys(state.focus_files[:8]))
        if not seed_files:
            # Find candidate files matching API topic or keywords
            terms = [t.lower() for t in plan.target.keywords]
            for rel in state.workspace_files:
                if any(t in rel.lower() for t in terms):
                    seed_files.append(rel)
                    if len(seed_files) >= 6:
                        break

        next_hop_symbols: set[str] = set()
        for rel in seed_files:
            state.trace(f"[Explore] Tracing service & DB calls in `./{rel}`")
            artifacts = state.get_artifacts(rel)
            lines = state.get_lines(rel)
            if not artifacts or not lines:
                continue

            call_ev_count = 0
            for rel_ship in artifacts.relationships:
                if rel_ship.relationship_type in {"calls", "delegates_to_service", "queries_db"}:
                    src_short = rel_ship.source_symbol.split(".")[-1]
                    if not seed_symbols or src_short in seed_symbols:
                        state.relationships.append(rel_ship)
                        next_hop_symbols.add(rel_ship.target_symbol.split(".")[-1])
                        if call_ev_count < 4:
                            ev_type = (
                                EvidenceType.DATABASE_OPERATION
                                if rel_ship.relationship_type == "queries_db"
                                else EvidenceType.SERVICE_CALL
                                if rel_ship.relationship_type == "delegates_to_service"
                                else EvidenceType.CALL_SITE
                            )
                            added = state.add_evidence(
                                relative_path=rel,
                                start_line=max(1, rel_ship.start_line - 1),
                                end_line=rel_ship.end_line + 2,
                                symbol_name=rel_ship.source_symbol,
                                evidence_type=ev_type,
                                reason=f"`{rel_ship.source_symbol}` invokes `{rel_ship.target_symbol}`.",
                                confirmed=rel_ship.confirmed,
                            )
                            if added:
                                call_ev_count += 1

            seed_hits = 0
            for idx, line_text in enumerate(lines, start=1):
                if seed_hits >= 4:
                    break
                layer = RelationshipAnalyzer.classify_line_evidence_type(line_text)
                if layer in {EvidenceType.DATABASE_OPERATION, EvidenceType.SERVICE_CALL}:
                    added = state.add_evidence(
                        relative_path=rel,
                        start_line=max(1, idx - 1),
                        end_line=min(len(lines), idx + 2),
                        symbol_name=None,
                        evidence_type=layer,
                        reason=f"Detected {layer.value.lower().replace('_', ' ')} at line {idx}.",
                    )
                    if added:
                        seed_hits += 1

        # Follow callee definitions across modules up to 2 hops (controller -> service -> repo)
        seen_hop_symbols: set[str] = set()
        pending_symbols = set(next_hop_symbols)
        ranked_hop_files = self._rank_investigation_paths(
            state.workspace_files,
            [*plan.target.keywords, "service", "repository", "repo", "model"],
        )[:160]
        is_flow_mode = (
            plan.investigation_type == InvestigationType.EXECUTION_FLOW_ANALYSIS
        )
        lifecycle_siblings_added = 0
        for _depth in range(2):
            if not pending_symbols:
                break
            seen_hop_symbols.update(pending_symbols)
            newly_discovered: set[str] = set()
            for rel in ranked_hop_files:
                artifacts = state.get_artifacts(rel)
                lines = state.get_lines(rel)
                if not artifacts or not lines:
                    continue
                matched_this_file = False
                for kind, s_ln, e_ln, name in artifacts.definitions:
                    if kind == "class":
                        continue
                    short = name.split(".")[-1]
                    is_sibling_lifecycle = (
                        is_flow_mode
                        and matched_this_file
                        and lifecycle_siblings_added < 3
                        and any(
                            cue in short.lower()
                            for cue in ("transition_status", "mark_paid", "create_tickets", "confirm", "complete")
                        )
                        and short not in seen_hop_symbols
                    )
                    if short not in pending_symbols and not is_sibling_lifecycle:
                        continue
                    if short in pending_symbols:
                        matched_this_file = True
                    else:
                        lifecycle_siblings_added += 1
                    if rel not in state.focus_files:
                        state.focus_files.append(rel)
                    state.trace(
                        f"[Extract] Code `{name}` (`./{rel}:{s_ln}-{e_ln}`)"
                    )
                    span_len = e_ln - s_ln
                    if span_len <= 55:
                        state.add_evidence(
                            relative_path=rel,
                            start_line=s_ln,
                            end_line=e_ln,
                            symbol_name=name,
                            evidence_type=EvidenceType.SERVICE_CALL,
                            reason=f"Called implementation `{name}` ({kind}).",
                        )
                    else:
                        # Skip lengthy parameter lists/docstrings on long methods to highlight core flow logic
                        body_start = s_ln
                        doc_open = False
                        for probe in range(s_ln + 1, min(e_ln, s_ln + 38) + 1):
                            probe_txt = lines[probe - 1].strip()
                            if '"""' in probe_txt or "'''" in probe_txt:
                                quotes = probe_txt.count('"""') + probe_txt.count("'''")
                                if quotes >= 2:
                                    body_start = probe + 1
                                    break
                                if not doc_open:
                                    doc_open = True
                                else:
                                    body_start = probe + 1
                                    break
                        state.add_evidence(
                            relative_path=rel,
                            start_line=body_start,
                            end_line=min(e_ln, body_start + 52),
                            symbol_name=name,
                            evidence_type=EvidenceType.SERVICE_CALL,
                            reason=f"Core implementation logic inside `{name}` ({kind}).",
                        )
                        if e_ln - body_start > 95:
                            tail_start = max(body_start + 53, e_ln - 48)
                            state.add_evidence(
                                relative_path=rel,
                                start_line=tail_start,
                                end_line=e_ln,
                                symbol_name=name,
                                evidence_type=EvidenceType.SERVICE_CALL,
                                reason=f"Persistence and event completion inside `{name}`.",
                            )
                    db_hits = 0
                    for idx in range(s_ln, min(len(lines), e_ln) + 1):
                        if db_hits >= 2:
                            break
                        if (
                            RelationshipAnalyzer.classify_line_evidence_type(
                                lines[idx - 1]
                            )
                            == EvidenceType.DATABASE_OPERATION
                        ):
                            added = state.add_evidence(
                                relative_path=rel,
                                start_line=max(1, idx - 1),
                                end_line=min(len(lines), idx + 2),
                                symbol_name=name,
                                evidence_type=EvidenceType.DATABASE_OPERATION,
                                reason=f"Detected database operation inside `{name}` at line {idx}.",
                            )
                            if added:
                                db_hits += 1
                    for sub_rel in artifacts.relationships:
                        if sub_rel.source_symbol == name and sub_rel.relationship_type in {
                            "delegates_to_service",
                            "queries_db",
                            "calls",
                        }:
                            state.relationships.append(sub_rel)
                            sub_short = sub_rel.target_symbol.split(".")[-1]
                            if sub_short not in seen_hop_symbols:
                                newly_discovered.add(sub_short)
            pending_symbols = newly_discovered

    def _op_find_middleware_and_auth(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        files_to_scan = list(
            dict.fromkeys(
                [
                    *state.focus_files,
                    *[
                        rel
                        for rel in state.workspace_files
                        if any(
                            k in rel.lower()
                            for k in ("middleware", "auth", "permission", "security", "guard", "admin")
                        )
                    ],
                ]
            )
        )[:12]
        for route in state.routes:
            if route.middleware_or_deps:
                state.add_evidence(
                    relative_path=route.relative_path,
                    start_line=route.start_line,
                    end_line=min(route.end_line, route.start_line + 12),
                    symbol_name=route.handler_name,
                    evidence_type=EvidenceType.MIDDLEWARE,
                    reason=(
                        f"Route `{route.http_method} {route.endpoint_path}` uses dependencies/middleware: "
                        f"{', '.join(route.middleware_or_deps)}."
                    ),
                )

        mw_total = 0
        for rel in files_to_scan:
            if mw_total >= 6:
                break
            lines = state.get_lines(rel)
            if not lines:
                continue
            mw_file_hits = 0
            for idx, line_text in enumerate(lines, start=1):
                if mw_file_hits >= 2 or mw_total >= 6:
                    break
                if RelationshipAnalyzer.classify_line_evidence_type(line_text) == EvidenceType.MIDDLEWARE:
                    added = state.add_evidence(
                        relative_path=rel,
                        start_line=max(1, idx - 1),
                        end_line=min(len(lines), idx + 4),
                        symbol_name=None,
                        evidence_type=EvidenceType.MIDDLEWARE,
                        reason=f"Auth/middleware/permission check in `{rel}` line {idx}.",
                    )
                    if added:
                        mw_file_hits += 1
                        mw_total += 1

    def _op_find_response_and_errors(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        resp_total = 0
        for rel in state.focus_files[:8]:
            if resp_total >= 6:
                break
            lines = state.get_lines(rel)
            if not lines:
                continue
            resp_file_hits = 0
            for idx, line_text in enumerate(lines, start=1):
                if resp_file_hits >= 2 or resp_total >= 6:
                    break
                layer = RelationshipAnalyzer.classify_line_evidence_type(line_text)
                if layer in {
                    EvidenceType.RESPONSE,
                    EvidenceType.ERROR_HANDLER,
                    EvidenceType.CONDITION,
                }:
                    added = state.add_evidence(
                        relative_path=rel,
                        start_line=max(1, idx - 1),
                        end_line=min(len(lines), idx + 3),
                        symbol_name=None,
                        evidence_type=layer,
                        reason=f"{layer.value.lower().replace('_', ' ')} at `{rel}:{idx}`.",
                    )
                    if added:
                        resp_file_hits += 1
                        resp_total += 1

    def _op_find_related_tests(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        test_files = [
            rel
            for rel in state.workspace_files
            if "test" in Path(rel).name.lower()
            or "/tests/" in f"/{rel.lower()}"
            or "/test/" in f"/{rel.lower()}"
        ]
        terms = [t.lower() for t in (plan.target.keywords or []) if len(t) >= 3]
        if plan.target.symbol_name:
            terms.append(plan.target.symbol_name.lower())
        for route in state.routes:
            if route.handler_name:
                terms.append(route.handler_name.split(".")[-1].lower())
            terms.append(route.endpoint_path.lower())

        for rel in test_files[:30]:
            lines = state.get_lines(rel)
            if not lines:
                continue
            joined = "\n".join(lines).lower()
            if not any(term in joined for term in terms):
                continue
            for idx, line in enumerate(lines, start=1):
                low = line.lower()
                if any(term in low for term in terms) and (
                    "def test_" in low or "it(" in low or "test(" in low or "assert" in low or "client." in low
                ):
                    state.add_evidence(
                        relative_path=rel,
                        start_line=max(1, idx - 1),
                        end_line=min(len(lines), idx + 10),
                        symbol_name=None,
                        evidence_type=EvidenceType.TEST,
                        reason=f"Related test reference in `{rel}:{idx}`.",
                    )
                    break

    def _op_retrieve_code_context(
        self, plan: InvestigationPlan, state: _ExecutionState
    ) -> None:
        intent = DetectedIntent(
            intent=IntentType.SEARCH_CODE,
            raw_query=plan.target.query,
            symbol_name=plan.target.symbol_name,
            search_terms=plan.target.keywords,
        )
        retrieval = self.retrieval_engine.search_workspace(state.root, intent)
        for ranked in retrieval.all_ranked_chunks()[:6]:
            ch = ranked.chunk
            state.add_evidence(
                relative_path=ch.relative_path,
                start_line=ch.start_line,
                end_line=min(ch.end_line, ch.start_line + 30),
                symbol_name=ch.symbol_name,
                evidence_type=EvidenceType.DEFINITION,
                reason=f"Retrieved matching code chunk ({', '.join(ranked.match_reasons[:3]) or 'keyword match'}).",
                confidence=min(1.0, max(0.3, ranked.score)),
            )

    @staticmethod
    def _progress_message_for_step(op: InvestigationOperation) -> str:
        mapping = {
            InvestigationOperation.INSPECT_PROJECT_STRUCTURE: "Inspecting project structure...",
            InvestigationOperation.INSPECT_CONFIG_MANIFESTS: "Inspecting dependencies and configuration...",
            InvestigationOperation.FIND_ENTRY_POINTS: "Locating application entry points...",
            InvestigationOperation.RESOLVE_TARGET_FILE: "Resolving target file...",
            InvestigationOperation.SEARCH_ROUTES: "Searching for API routes...",
            InvestigationOperation.FIND_SYMBOL_DEFINITION: "Locating function definition...",
            InvestigationOperation.FIND_SYMBOL_CALLERS: "Finding function callers...",
            InvestigationOperation.TRACE_IMPORTS_AND_DEPS: "Tracing module imports and dependencies...",
            InvestigationOperation.TRACE_SERVICE_AND_DB: "Tracing service dependencies...",
            InvestigationOperation.FIND_MIDDLEWARE_AND_AUTH: "Inspecting authentication and middleware...",
            InvestigationOperation.FIND_RESPONSE_AND_ERRORS: "Checking responses and error handling...",
            InvestigationOperation.FIND_RELATED_TESTS: "Inspecting related tests...",
            InvestigationOperation.RETRIEVE_CODE_CONTEXT: "Retrieving relevant code...",
        }
        return mapping.get(op, "Investigating workspace...")

    @staticmethod
    def _dedupe_relationships(
        relationships: list[CodeRelationship],
    ) -> list[CodeRelationship]:
        seen: set[tuple[str, str, str, str, int]] = set()
        unique: list[CodeRelationship] = []
        for rel in relationships:
            key = (
                rel.source_file,
                rel.source_symbol,
                rel.target_symbol,
                rel.relationship_type,
                rel.start_line,
            )
            if key not in seen:
                seen.add(key)
                unique.append(rel)
        return unique[:60]


class _ExecutionState:
    """In-memory state shared across steps of one bounded InvestigationPlan run."""

    def __init__(
        self,
        *,
        root: Path,
        workspace_files: list[str],
        analyzer: RelationshipAnalyzer,
        config: ExplorerConfig,
    ) -> None:
        self.root = root
        self.workspace_files = workspace_files
        self.analyzer = analyzer
        self.config = config
        self.lines_cache: dict[str, list[str]] = {}
        self.artifacts_cache: dict[str, FileAnalysisArtifacts | None] = {}
        self.seen_evidence_keys: set[tuple[str, int, str]] = set()

        self.focus_files: list[str] = []
        self.focus_symbols: list[str] = []
        self.evidence: list[EvidenceItem] = []
        self.relationships: list[CodeRelationship] = []
        self.routes: list[RouteMatch] = []
        self.findings: list[InvestigationFinding] = []
        self.unsuccessful_searches: list[str] = []
        self.missing_information: list[str] = []
        self.limitations: list[str] = []
        self.project_overview_text: str | None = None
        self._trace_queue: list[str] = []
        self._seen_traces: set[str] = set()

    def trace(self, msg: str) -> None:
        cleaned = msg.strip()
        if cleaned and cleaned not in self._seen_traces and len(self._seen_traces) < 80:
            self._seen_traces.add(cleaned)
            self._trace_queue.append(cleaned)

    def drain_traces(self) -> list[str]:
        items = list(self._trace_queue)
        self._trace_queue.clear()
        return items

    def get_lines(self, relative_path: str) -> list[str]:
        if relative_path in self.lines_cache:
            return self.lines_cache[relative_path]
        try:
            resolved = safe_resolve_workspace_file(
                self.root, relative_path, config=self.config
            )
            if resolved.stat().st_size > 1_500_000:
                self.lines_cache[relative_path] = []
                return []
            encoding, is_bin = detect_file_encoding(resolved)
            if is_bin:
                self.lines_cache[relative_path] = []
                return []
            lines = resolved.read_text(encoding=encoding, errors="replace").splitlines()
            self.lines_cache[relative_path] = lines
            return lines
        except Exception:  # noqa: BLE001
            self.lines_cache[relative_path] = []
            return []

    def get_artifacts(self, relative_path: str) -> FileAnalysisArtifacts | None:
        if relative_path not in self.artifacts_cache:
            self.artifacts_cache[relative_path] = self.analyzer.analyze_file(
                self.root, relative_path
            )
        return self.artifacts_cache[relative_path]

    def add_evidence(
        self,
        *,
        relative_path: str,
        start_line: int,
        end_line: int,
        symbol_name: str | None,
        evidence_type: EvidenceType,
        reason: str,
        confidence: float = 0.95,
        confirmed: bool = True,
    ) -> EvidenceItem | None:
        if len(self.evidence) >= 75:
            return None
        lines = self.get_lines(relative_path)
        if not lines:
            return None
        dedupe_key = (relative_path, start_line, evidence_type.value)
        if dedupe_key in self.seen_evidence_keys:
            return None
        self.seen_evidence_keys.add(dedupe_key)

        item = RelationshipAnalyzer.make_evidence(
            evidence_id=f"ev-{len(self.evidence) + 1}",
            relative_path=relative_path,
            start_line=start_line,
            end_line=end_line,
            lines=lines,
            symbol_name=symbol_name,
            evidence_type=evidence_type,
            reason=reason,
            confidence=confidence,
            confirmed=confirmed,
        )
        self.evidence.append(item)
        return item
