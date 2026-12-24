"""Comprehensive tests for Phase 16 Repository Structural Indexing."""

from __future__ import annotations

import asyncio
import os
import threading
from pathlib import Path

import httpx
import pytest

from ewwgravity.agents.explorer import ExplorerAgent
from ewwgravity.agents.explorer_models import ExplorationRequest
from ewwgravity.context_engine import (
    CallResolutionStatus,
    FileDiscovery,
    FileResolver,
    ImportResolutionStatus,
    IndexConfig,
    IndexedSymbolKind,
    IndexStatus,
    ParserRegistry,
    ProjectContextEngine,
    RepositoryIndexer,
    RepositoryIndexStore,
    RetrievalEngine,
    RouteResolutionStatus,
)
from ewwgravity.core.context import OllamaConfig, create_app_context
from ewwgravity.core.modes import ModeManager
from ewwgravity.core.ollama_client import OllamaClient
from ewwgravity.interface.app import EWWGravityApp


def _create_multi_language_repo(root: Path) -> None:
    (root / ".git").mkdir()
    (root / ".git" / "config").write_text("git-internal\n", encoding="utf-8")
    (root / "node_modules").mkdir()
    (root / "node_modules" / "pkg.js").write_text("function noise() {}\n", encoding="utf-8")
    (root / "vendor").mkdir()
    (root / "vendor" / "third_party.py").write_text("def vendored(): pass\n", encoding="utf-8")
    (root / ".env").write_text("DB_PASS=super_secret_pw\n", encoding="utf-8")
    (root / ".env.example").write_text("OLLAMA_HOST=http://localhost:11434\n", encoding="utf-8")
    (root / "id_rsa").write_text("PRIVATE KEY\n", encoding="utf-8")

    (root / "pyproject.toml").write_text(
        '[project]\nname = "shop"\nversion = "0.1.0"\ndependencies = ["fastapi"]\n',
        encoding="utf-8",
    )

    (root / "app").mkdir()
    (root / "app" / "__init__.py").write_text("", encoding="utf-8")
    (root / "app" / "orders_a.py").write_text(
        "def create_order(item: str) -> dict:\n"
        "    return {'source': 'a', 'item': item}\n",
        encoding="utf-8",
    )
    (root / "app" / "orders_b.py").write_text(
        "def create_order(item: str) -> dict:\n"
        "    return {'source': 'b', 'item': item}\n",
        encoding="utf-8",
    )
    (root / "app" / "service.py").write_text(
        "import os\n"
        "import importlib\n"
        "from app.orders_a import create_order\n\n"
        "DEFAULT_LIMIT = 25\n"
        "OrderId = int\n\n"
        "class OrderService:\n"
        "    class Config:\n"
        "        retries = 3\n\n"
        "    @property\n"
        "    def service_tag(self) -> str:\n"
        "        return 'orders'\n\n"
        "    async def submit_order(self, item: str) -> dict:\n"
        "        def _validate() -> bool:\n"
        "            return bool(item)\n"
        "        if _validate():\n"
        "            return create_order(item)\n"
        "        return {}\n\n"
        "def api_route_helper(x: int) -> int:\n"
        "    return x + 1\n\n"
        "def dynamic_loader(name: str):\n"
        "    return importlib.import_module(name)\n",
        encoding="utf-8",
    )
    (root / "app" / "routes.py").write_text(
        "from fastapi import APIRouter, Depends\n"
        "from app.service import OrderService\n\n"
        "router = APIRouter(prefix='/api/v1')\n\n"
        "@router.post('/orders')\n"
        "async def create_order_route(user=Depends(lambda: 'ok')):\n"
        "    svc = OrderService()\n"
        "    return await svc.submit_order('book')\n",
        encoding="utf-8",
    )
    (root / "web").mkdir()
    (root / "web" / "helpers.ts").write_text(
        "export interface RefundDto { id: string; }\n"
        "export enum RefundState { PENDING, DONE }\n"
        "export const MAX_REFUND = 500;\n"
        "export function formatRefund(dto: RefundDto): string { return dto.id; }\n",
        encoding="utf-8",
    )
    (root / "web" / "refundController.ts").write_text(
        "import { formatRefund } from './helpers';\n"
        "@Controller('/refunds')\n"
        "export class RefundController {\n"
        "  @Get('/:id')\n"
        "  async getRefund(id: string): Promise<string> {\n"
        "    return formatRefund({ id });\n"
        "  }\n"
        "}\n"
        "router.post('/express-refund', authMw, handleExpressRefund);\n",
        encoding="utf-8",
    )
    (root / "cmd.go").write_text(
        'package main\nimport "fmt"\nfunc StartWorker(port int) { fmt.Println(port) }\n',
        encoding="utf-8",
    )
    (root / "broken.py").write_text(
        "def still_extractable():\n    return 1\n\ndef broken_syntax(:\n    pass\n",
        encoding="utf-8",
    )
    (root / "notes.unknownext").write_text("unrecognized extension\n", encoding="utf-8")


def test_file_discovery_exclusions_secrets_and_symlinks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _create_multi_language_repo(tmp_path)
    (tmp_path / "giant.py").write_text("x = 1\n" * 200, encoding="utf-8")

    cfg = IndexConfig(max_file_size_bytes=1024)
    report = FileDiscovery(config=cfg).discover(tmp_path)
    rels = {f.relative_path for f in report.files}

    assert "app/service.py" in rels
    assert "web/refundController.ts" in rels
    assert "cmd.go" in rels
    assert ".env.example" in rels
    assert not any(p.startswith((".git/", "node_modules/", "vendor/")) for p in rels)
    assert ".env" not in rels
    assert "id_rsa" not in rels
    assert "giant.py" not in rels

    skip_reasons = dict(report.skipped)
    assert skip_reasons[".env"] == "sensitive_file"
    assert skip_reasons["giant.py"] == "exceeds_max_file_size"

    # Reject outside symlink directories safely
    outside = tmp_path.parent / "escaped_dir"
    (tmp_path / "sym_out").mkdir()
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "sym_out")
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self, _orig=Path.resolve: (
            outside if self.name == "sym_out" else _orig(self)
        ),
    )
    (tmp_path / "sym_out" / "leak.py").write_text("secret=1\n", encoding="utf-8")
    report_sym = FileDiscovery(config=cfg).discover(tmp_path)
    assert "sym_out/leak.py" not in {f.relative_path for f in report_sym.files}


def test_multi_language_parsers_symbols_imports_calls_and_routes(
    tmp_path: Path,
) -> None:
    _create_multi_language_repo(tmp_path)
    indexer = RepositoryIndexer()
    store = RepositoryIndexStore(tmp_path)
    stats = indexer.index_workspace_sync(tmp_path, store=store)

    assert stats.total_eligible_files >= 9
    assert stats.newly_indexed_files == stats.total_eligible_files
    assert stats.parsing_errors == 1  # broken.py SyntaxError captured

    # 1. Python classes, nested symbols, methods, properties, constants
    syms = {
        (s.file_path, s.qualified_name, s.kind): s
        for s in store.search_symbols(limit=500)
    }
    assert ("app/service.py", "OrderService", IndexedSymbolKind.CLASS) in syms
    assert ("app/service.py", "OrderService.Config", IndexedSymbolKind.CLASS) in syms
    assert ("app/service.py", "OrderService.service_tag", IndexedSymbolKind.PROPERTY) in syms
    submit = syms[("app/service.py", "OrderService.submit_order", IndexedSymbolKind.METHOD)]
    assert submit.is_async is True
    assert submit.parameters == ["self", "item"]
    assert submit.return_annotation == "dict"
    assert ("app/service.py", "OrderService.submit_order._validate", IndexedSymbolKind.FUNCTION) in syms
    assert ("app/service.py", "DEFAULT_LIMIT", IndexedSymbolKind.CONSTANT) in syms

    # 2. JS/TS + Go symbols + broken fallback + unsupported metadata
    assert ("web/helpers.ts", "RefundDto", IndexedSymbolKind.INTERFACE) in syms
    assert ("web/helpers.ts", "RefundState", IndexedSymbolKind.ENUM) in syms
    assert ("web/helpers.ts", "MAX_REFUND", IndexedSymbolKind.CONSTANT) in syms
    assert ("web/refundController.ts", "RefundController.getRefund", IndexedSymbolKind.METHOD) in syms
    assert ("cmd.go", "StartWorker", IndexedSymbolKind.FUNCTION) in syms

    files_map = store.get_indexed_files()
    assert files_map["broken.py"].status == IndexStatus.PARTIAL
    assert files_map["notes.unknownext"].status == IndexStatus.UNSUPPORTED

    # 3. Imports resolution (internal vs stdlib vs dynamic)
    imports = store.get_imports(source_file="app/service.py")
    imp_status = {imp.imported_module: imp for imp in imports}
    assert imp_status["os"].resolution_status == ImportResolutionStatus.STDLIB
    assert imp_status["app.orders_a"].resolution_status == ImportResolutionStatus.RESOLVED_INTERNAL
    assert imp_status["app.orders_a"].resolved_target_file == "app/orders_a.py"
    assert imp_status["<dynamic>"].resolution_status == ImportResolutionStatus.DYNAMIC

    ts_imports = store.get_imports(source_file="web/refundController.ts")
    assert ts_imports[0].resolved_target_file == "web/helpers.ts"

    # 4. Call resolution distinguishes app/orders_a.py from app/orders_b.py via imports
    callers_a = store.find_callers("create_order", target_file="app/orders_a.py")
    confirmed_call = [
        c
        for c in callers_a
        if c.caller_file == "app/service.py"
        and c.resolution_status == CallResolutionStatus.CONFIRMED_DIRECT
    ]
    assert len(confirmed_call) == 1
    assert confirmed_call[0].target_file == "app/orders_a.py"
    assert confirmed_call[0].resolution_method == "imported_symbol"

    # 5. Framework-aware routes (and helper named api_route_helper is NOT marked a route)
    routes = store.find_routes()
    route_keys = {(r.http_method, r.route_path, r.framework) for r in routes}
    assert ("POST", "/api/v1/orders", "fastapi") in route_keys
    assert ("GET", "/refunds/:id", "nestjs") in route_keys
    assert ("POST", "/express-refund", "express") in route_keys
    assert not any("api_route_helper" in (r.handler_name or "") for r in routes)
    assert all(r.resolution_status in {RouteResolutionStatus.RESOLVED, RouteResolutionStatus.PARTIAL} for r in routes)


def test_incremental_indexing_deletion_cancellation_and_workspace_isolation(
    tmp_path: Path,
) -> None:
    ws_one = tmp_path / "repo_one"
    ws_two = tmp_path / "repo_two"
    ws_one.mkdir()
    ws_two.mkdir()
    (ws_one / "a.py").write_text("def alpha():\n    return 1\n", encoding="utf-8")
    (ws_one / "b.py").write_text("def beta():\n    return 2\n", encoding="utf-8")
    (ws_two / "other.py").write_text("def gamma():\n    return 3\n", encoding="utf-8")

    indexer = RepositoryIndexer(config=IndexConfig(batch_size=1))
    s1 = indexer.index_workspace_sync(ws_one)
    assert s1.newly_indexed_files == 2

    # Touch mtime without changing bytes -> 0 modified files!
    b_path = ws_one / "b.py"
    os.utime(b_path, (b_path.stat().st_atime + 20, b_path.stat().st_mtime + 20))
    s2 = indexer.index_workspace_sync(ws_one)
    assert s2.newly_indexed_files == 0
    assert s2.modified_files == 0
    assert s2.unchanged_files == 2

    # Edit b.py content + add c.py + delete a.py -> incremental diff
    b_path.write_text("def beta():\n    return 99\n\ndef beta_two():\n    return 100\n", encoding="utf-8")
    (ws_one / "c.py").write_text("def delta():\n    return 4\n", encoding="utf-8")
    (ws_one / "a.py").unlink()

    s3 = indexer.index_workspace_sync(ws_one)
    assert s3.newly_indexed_files == 1
    assert s3.modified_files == 1
    assert s3.unchanged_files == 0
    assert s3.deleted_files == 1

    store_one = RepositoryIndexStore(ws_one)
    sym_names = {s.name for s in store_one.search_symbols(limit=100)}
    assert "alpha" not in sym_names
    assert {"beta", "beta_two", "delta"}.issubset(sym_names)

    # Workspace two remains completely isolated
    indexer.index_workspace_sync(ws_two)
    store_two = RepositoryIndexStore(ws_two)
    assert {s.name for s in store_two.search_symbols(limit=100) if s.kind != IndexedSymbolKind.MODULE} == {"gamma"}

    # Interrupted indexing via cancel_event leaves consistent state
    cancel = threading.Event()
    cancel.set()
    interrupted_stats = indexer.index_workspace_sync(ws_one, full_reindex=True, cancel_event=cancel)
    assert interrupted_stats.interrupted is True
    assert store_one.get_metadata()[2] == "interrupted"


def test_repository_map_freshness_and_context_engine_integration(
    tmp_path: Path,
) -> None:
    _create_multi_language_repo(tmp_path)
    context = create_app_context(workspace_path=tmp_path)
    engine = ProjectContextEngine(enable_persistent_cache=False)

    async def scenario() -> None:
        progress: list[str] = []
        stats = await engine.index_repository(
            tmp_path, progress_callback=lambda m: _append_async(progress, m)
        )
        assert "Discovering project files..." in progress
        assert "Repository indexing completed." in progress
        assert stats.extracted_symbols > 0

        # Repository map filtering + token cap
        full_map = engine.get_repository_map(tmp_path, max_tokens=400)
        assert full_map.estimated_tokens <= 400
        assert "/api/v1/orders" in full_map.text

        ts_map = engine.get_repository_map(tmp_path, language="TypeScript", max_tokens=600)
        assert "web/helpers.ts" in ts_map.text
        assert "app/service.py" not in ts_map.text

        # RetrievalEngine structured queries
        retrieval = RetrievalEngine()
        defs = retrieval.find_indexed_definition(tmp_path, "OrderService")
        assert defs and defs[0].file_path == "app/service.py"
        deps = retrieval.get_module_dependencies(tmp_path, "app/service.py")
        assert deps == ["app/orders_a.py"]
        routes = retrieval.find_indexed_routes(tmp_path, method_filter="POST")
        assert any(r.route_path == "/api/v1/orders" for r in routes)
        sym_files = FileResolver().resolve_symbol_files(tmp_path, "formatRefund")
        assert sym_files == ["web/helpers.ts"]

        # Stale hash check detects file edit on disk and refreshes
        ok_before, _ = engine.verify_indexed_location(tmp_path, "app/orders_a.py", 1, 2)
        assert ok_before is True
        (tmp_path / "app" / "orders_a.py").write_text("def updated(): pass\n", encoding="utf-8")
        ok_after, reason = engine.verify_indexed_location(tmp_path, "app/orders_a.py", 1, 5)
        assert ok_after is False
        assert "stale" in reason.lower()

        # ExplorerAgent reuses active index cleanly without error
        def offline(req: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("offline", request=req)

        explorer_report = await ExplorerAgent().inspect_workspace(
            ExplorationRequest(task_id="t-1", instruction="inspect", workspace_root=tmp_path),
            context,
            client=OllamaClient(OllamaConfig(), transport=httpx.MockTransport(offline)),
        )
        assert explorer_report.scanned_file_count > 0

        # /index command works in ModeManager & non-blocking TUI worker
        mode_mgr = ModeManager(context)
        res = mode_mgr.handle_input("/index")
        assert "Total eligible files:" in res.message

        app = EWWGravityApp(
            context=create_app_context(tmp_path),
            ollama_client=OllamaClient(OllamaConfig(), transport=httpx.MockTransport(offline)),
        )
        async with app.run_test() as pilot:
            prompt = app.query_one("#prompt-input")
            prompt.value = "/index"
            await pilot.press("enter")
            await pilot.pause(0.15)
            await app.workers.wait_for_complete()
            system_msgs = [str(w.content) for w in app.query(".system-notification")]
            assert any("Extracted symbols:" in m for m in system_msgs)

    asyncio.run(scenario())


async def _append_async(sink: list[str], msg: str) -> None:
    sink.append(msg)


def test_supported_languages_only_claims_implemented_parsers() -> None:
    langs = ParserRegistry().supported_languages()
    assert {"Python", "JavaScript", "TypeScript", "Go", "Rust", "Java", "C#", "PHP", "C", "C++"} == set(langs)
