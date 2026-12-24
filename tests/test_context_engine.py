"""Comprehensive tests for Phase 13 Project Context Engine and integration."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

import httpx
import pytest
from textual.widgets import OptionList

from ewwgravity.agents.manager import ManagerAgent
from ewwgravity.context_engine import (
    ChunkManager,
    CodeAnalyzer,
    ContextManager,
    FileResolver,
    IntentDetector,
    IntentType,
    ProjectContextEngine,
    RetrievalEngine,
    SensitiveFileAccessError,
    TokenEstimator,
    WorkspaceBoundaryError,
    inspect_file,
    read_lines_range,
)
from ewwgravity.core.context import OllamaConfig, create_app_context
from ewwgravity.core.modes import ModeManager
from ewwgravity.core.ollama_client import OllamaClient
from ewwgravity.core.session import OperatingMode, SessionManager
from ewwgravity.database.storage import WorkflowStorage
from ewwgravity.interface.app import EWWGravityApp


def _build_mock_client(
    handler,
    *,
    model: str = "qwen2.5-coder:7b",
    stream: bool = False,
) -> OllamaClient:
    transport = httpx.MockTransport(handler)
    config = OllamaConfig(
        base_url="http://localhost:11434",
        model=model,
        stream=stream,
    )
    return OllamaClient(config=config, transport=transport)


def test_intent_detector_classifies_all_phase13_intents() -> None:
    detector = IntentDetector()

    i1 = detector.detect("Explain the code in backend/main.py")
    assert i1.intent == IntentType.EXPLAIN_FILE
    assert i1.relative_path == "backend/main.py"
    assert i1.filename == "main.py"

    i2 = detector.detect("Give me the complete code of main.py")
    assert i2.intent == IntentType.SHOW_COMPLETE_FILE
    assert i2.requires_complete_source is True
    assert i2.filename == "main.py"

    i3 = detector.detect("Explain the login function in main.py")
    assert i3.intent == IntentType.EXPLAIN_SYMBOL
    assert i3.symbol_name == "login"
    assert i3.filename == "main.py"

    i4 = detector.detect("What does the User class do in this file?", previous_file="models.py")
    assert i4.intent == IntentType.EXPLAIN_SYMBOL
    assert i4.symbol_name == "User"
    assert i4.relative_path == "models.py"
    assert i4.used_previous_file is True

    i5 = detector.detect("Find where the database connection is initialized")
    assert i5.intent == IntentType.SEARCH_CODE
    assert "database" in i5.search_terms

    i6 = detector.detect("Summarize the complete architecture of this project")
    assert i6.intent == IntentType.SUMMARIZE_PROJECT

    i7 = detector.detect("Summarize huge_module.py lines 10-50")
    assert i7.intent == IntentType.SUMMARIZE_FILE
    assert i7.line_start == 10
    assert i7.line_end == 50

    i8 = detector.detect("What is Python's GIL?")
    assert i8.intent == IntentType.GENERAL_QUESTION


def test_file_resolver_unique_ambiguous_missing_and_ignored(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "unique_service.py").write_text("def ping():\n    return 'ok'\n", encoding="utf-8")

    # Ignored directory noise should never pollute matches
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "unique_service.py").write_text("// ignored\n", encoding="utf-8")
    (tmp_path / "__pycache__").mkdir()
    (tmp_path / "__pycache__" / "unique_service.py").write_text("# cached\n", encoding="utf-8")

    # Multiple matches for main.py
    (tmp_path / "main.py").write_text("print('root')\n", encoding="utf-8")
    (tmp_path / "backend").mkdir()
    (tmp_path / "backend" / "main.py").write_text("print('backend')\n", encoding="utf-8")
    (tmp_path / "frontend").mkdir()
    (tmp_path / "frontend" / "main.py").write_text("print('frontend')\n", encoding="utf-8")

    resolver = FileResolver()

    unique_res = resolver.resolve(tmp_path, "unique_service.py")
    assert unique_res.status == "resolved"
    assert unique_res.resolved_path == "src/unique_service.py"

    ambig_res = resolver.resolve(tmp_path, "main.py")
    assert ambig_res.status == "ambiguous"
    assert [m.relative_path for m in ambig_res.matches] == [
        "main.py",
        "backend/main.py",
        "frontend/main.py",
    ]

    explicit_res = resolver.resolve(tmp_path, "backend/main.py")
    assert explicit_res.status == "resolved"
    assert explicit_res.resolved_path == "backend/main.py"

    missing_res = resolver.resolve(tmp_path, "maim.py")
    assert missing_res.status == "not_found"
    assert any("main.py" in s for s in missing_res.suggestions)


def test_workspace_security_blocks_traversal_sensitive_and_binary(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    (tmp_path / ".env").write_text("SECRET_KEY=supersecret\n", encoding="utf-8")
    (tmp_path / "notes.txt").write_text("hello world\n", encoding="utf-8")
    (tmp_path / "logo.png").write_bytes(b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR")

    resolver = FileResolver()
    assert resolver.resolve(tmp_path, ".env").status == "blocked"
    assert resolver.resolve(tmp_path, "../../etc/passwd").status == "blocked"

    with pytest.raises(SensitiveFileAccessError):
        read_lines_range(tmp_path, ".env")

    with pytest.raises(WorkspaceBoundaryError):
        read_lines_range(tmp_path, "../outside.py")

    meta_bin = inspect_file(tmp_path, "logo.png")
    assert meta_bin.is_binary is True
    assert meta_bin.is_supported_text is False

    # Symlink component escape protection (verified cleanly via monkeypatch as well)
    outside = tmp_path.parent / "escaped_target_file.txt"
    escaped_link = tmp_path / "linked_out" / "file.txt"
    escaped_link.parent.mkdir()
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "linked_out")
    monkeypatch.setattr(
        Path,
        "resolve",
        lambda self, _orig=Path.resolve: (
            outside if self.name == "linked_out" else _orig(self)
        ),
    )
    with pytest.raises(WorkspaceBoundaryError):
        read_lines_range(tmp_path, "linked_out/file.txt")


def test_code_analyzer_python_ast_fallback_and_js_markdown(tmp_path: Path) -> None:
    py_file = tmp_path / "auth.py"
    py_file.write_text(
        'import hashlib\n\n'
        '__all__ = ["User", "authenticate"]\n\n'
        'class User:\n'
        '    """User model."""\n'
        '    def verify_password(self, pw: str) -> bool:\n'
        '        return bool(pw)\n\n'
        'async def authenticate(username: str) -> bool:\n'
        '    return username != ""\n',
        encoding="utf-8",
    )
    broken_py = tmp_path / "broken.py"
    broken_py.write_text(
        "def intact_before_error(:\n    pass\n\ndef recoverable_fn():\n    return 1\n",
        encoding="utf-8",
    )
    js_file = tmp_path / "api.ts"
    js_file.write_text(
        "import { db } from './db';\n"
        "export class SessionService {\n"
        "  init() { return true; }\n"
        "}\n"
        "export async function handleLogin(req: Request) {\n"
        "  return db;\n"
        "}\n",
        encoding="utf-8",
    )

    analyzer = CodeAnalyzer()
    py_struct = analyzer.analyze_file(tmp_path, "auth.py")
    assert py_struct.parsed_with == "ast"
    assert "hashlib" in py_struct.imports
    assert py_struct.exports == ["User", "authenticate"]
    names = {s.name: s for s in py_struct.symbols}
    assert names["User"].start_line == 5
    assert names["verify_password"].parent == "User"
    assert names["authenticate"].start_line == 10

    broken_struct = analyzer.analyze_file(tmp_path, "broken.py")
    assert broken_struct.parsed_with == "fallback"
    assert any(s.name == "recoverable_fn" for s in broken_struct.symbols)

    ts_struct = analyzer.analyze_file(tmp_path, "api.ts")
    ts_names = {s.name for s in ts_struct.symbols}
    assert {"SessionService", "handleLogin"}.issubset(ts_names)


def test_chunk_manager_and_retrieval_missing_symbol(tmp_path: Path) -> None:
    huge_fn_lines = ["def giant_processor(items):"]
    for i in range(180):
        huge_fn_lines.append(f"    total_{i} = items.get('k_{i}', {i})")
    huge_fn_lines.append("    return total_0")
    huge_fn_lines.append("\ndef small_helper():\n    return 42\n")

    sample = tmp_path / "processor.py"
    sample.write_text("\n".join(huge_fn_lines), encoding="utf-8")

    analyzer = CodeAnalyzer()
    struct = analyzer.analyze_file(tmp_path, "processor.py")
    chunk_mgr = ChunkManager(max_chunk_tokens=300, line_chunk_size=60, overlap_lines=10)
    chunks = chunk_mgr.chunk_file(tmp_path, "processor.py", struct)

    giant_chunks = [c for c in chunks if c.symbol_name == "giant_processor"]
    helper_chunks = [c for c in chunks if c.symbol_name == "small_helper"]
    assert len(giant_chunks) >= 2
    assert any(c.overlap_lines == 10 for c in giant_chunks[1:])
    assert len(helper_chunks) == 1

    retrieval_engine = RetrievalEngine(code_analyzer=analyzer, chunk_manager=chunk_mgr)
    missing_res = retrieval_engine.retrieve_for_file(
        tmp_path,
        "processor.py",
        IntentDetector().detect("Explain the nonexistent_fn function in processor.py"),
        structure=struct,
        chunks=chunks,
    )
    assert missing_res.missing_symbol == "nonexistent_fn"
    assert "giant_processor" in missing_res.available_symbols
    assert "small_helper" in missing_res.available_symbols


def test_token_estimator_and_context_budget_limits() -> None:
    cfg = OllamaConfig(context_limit=2048, response_reserve=500)
    estimator = TokenEstimator.from_ollama_config(cfg)
    ctx_mgr = ContextManager(estimator)

    budget = ctx_mgr.compute_budget(
        system_base_text="System prompt rules",
        history_messages=[{"role": "user", "content": "Hello"}],
        user_query="Explain main.py",
    )
    assert budget.model_context_limit == 2048
    assert budget.response_reserve == 500
    assert budget.available_context_tokens < 2048 - 500

    trimmed = ctx_mgr.trim_history(
        [
            {"role": "user", "content": "x " * 600},
            {"role": "assistant", "content": "y " * 600},
            {"role": "user", "content": "recent question"},
        ],
        max_history_tokens=150,
    )
    assert trimmed[-1]["content"] == "recent question"
    assert estimator.estimate_messages(trimmed) <= 150


def test_large_file_multipass_and_sqlite_cache_invalidation(
    tmp_path: Path,
) -> None:
    async def scenario() -> None:
        # Create synthetic >10,000 line Python source file
        lines = ["\"\"\"Synthetic giant module.\"\"\"\n"]
        for idx in range(250):
            lines.append(f"def step_fn_{idx}(value: int) -> int:")
            lines.append(f'    """Handle stage {idx}."""')
            for j in range(40):
                lines.append(f"    v_{j} = value + {j}")
            lines.append("    return v_39\n")

        mega = tmp_path / "mega.py"
        mega.write_text("\n".join(lines), encoding="utf-8")
        assert inspect_file(tmp_path, "mega.py").line_count > 10_000

        map_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal map_calls
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
                )
            if request.url.path == "/api/chat":
                map_calls += 1
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "summary": f"Summarized chunk #{map_calls}",
                                    "key_behaviors": ["computes offsets"],
                                }
                            ),
                        }
                    },
                )
            return httpx.Response(404)

        client = _build_mock_client(handler)
        storage = WorkflowStorage(tmp_path)
        engine = ProjectContextEngine(storage=storage, large_file_line_threshold=800)
        context = create_app_context(workspace_path=tmp_path)
        context.ollama.stream = False
        progress_log: list[str] = []

        async def on_progress(msg: str) -> None:
            progress_log.append(msg)

        res1 = await engine.prepare_context(
            "Summarize mega.py",
            context=context,
            ollama_client=client,
            progress_callback=on_progress,
        )
        assert res1.used_multi_pass is True
        assert len(res1.chunk_summaries) > 0
        assert map_calls == len(res1.chunk_summaries)
        assert any("Processed:" in p for p in progress_log)
        assert res1.token_budget is not None
        assert (
            res1.token_budget.used_context_tokens
            <= res1.token_budget.available_context_tokens
        )

        # Second run against unchanged file reuses SQLite chunk cache (0 extra Ollama calls)
        calls_before_second = map_calls
        engine_reloaded = ProjectContextEngine(
            storage=storage, large_file_line_threshold=800
        )
        res2 = await engine_reloaded.prepare_context(
            "Summarize mega.py",
            context=context,
            ollama_client=client,
        )
        assert map_calls == calls_before_second
        assert all(cs.from_cache for cs in res2.chunk_summaries)

        # Modifying file invalidates stale cached chunk summaries on next inspection
        mega.write_text(
            mega.read_text(encoding="utf-8") + "\n# modified\n", encoding="utf-8"
        )
        os.utime(mega, (mega.stat().st_atime + 5, mega.stat().st_mtime + 5))
        res3 = await engine_reloaded.prepare_context(
            "Summarize mega.py",
            context=context,
            ollama_client=client,
        )
        assert map_calls > calls_before_second
        assert any(not cs.from_cache for cs in res3.chunk_summaries)

    asyncio.run(scenario())


def test_complete_source_pagination_without_llm(tmp_path: Path) -> None:
    async def scenario() -> None:
        content = "\n".join(f"line_var_{i} = {i}" for i in range(1, 521))
        target = tmp_path / "long_config.py"
        target.write_text(content, encoding="utf-8")

        llm_called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal llm_called
            llm_called = True
            return httpx.Response(500)

        client = _build_mock_client(handler)
        context = create_app_context(workspace_path=tmp_path)
        context.mode = OperatingMode.CHAT
        mode_mgr = ModeManager(context)

        chunks = []
        async for part in mode_mgr.chat_handler.stream_response(
            "Give me the complete code of long_config.py",
            context,
            mode_mgr.session,
            client,
        ):
            chunks.append(part)

        page1 = "".join(chunks)
        assert llm_called is False
        assert "lines 1–250 of 520" in page1
        assert "line_var_1 = 1" in page1
        assert "line_var_250 = 250" in page1

        page2 = mode_mgr.try_next_source_section("next section")
        assert page2 is not None
        assert "lines 251–500 of 520" in page2

        page3 = mode_mgr.try_next_source_section("next section")
        assert page3 is not None
        assert "lines 501–520 of 520" in page3
        assert mode_mgr.try_next_source_section("next section") is None

    asyncio.run(scenario())


def test_chat_and_agent_mode_context_integration(tmp_path: Path) -> None:
    async def scenario() -> None:
        (tmp_path / "db.py").write_text(
            "def init_database(url: str):\n    return {'connected_to': url}\n",
            encoding="utf-8",
        )
        (tmp_path / "auth.py").write_text(
            "def verify_token(token: str) -> bool:\n    return token.startswith('ok_')\n",
            encoding="utf-8",
        )

        recorded_system_prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
                )
            if request.url.path == "/api/chat":
                payload = json.loads(request.content.decode("utf-8"))
                recorded_system_prompts.append(payload["messages"][0]["content"])
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "Explained from grounded context.",
                        },
                        "done": True,
                    },
                )
            return httpx.Response(404)

        client = _build_mock_client(handler)
        context = create_app_context(workspace_path=tmp_path)
        context.mode = OperatingMode.CHAT
        session = SessionManager(context.session)
        mode_mgr = ModeManager(context, session=session)

        # 1. File-grounded Chat question
        reply_chunks = []
        async for ch in mode_mgr.chat_handler.stream_response(
            "Explain the code in auth.py", context, session, client
        ):
            reply_chunks.append(ch)
        assert "".join(reply_chunks) == "Explained from grounded context."
        assert session.selected_context_file == "auth.py"
        assert "verify_token" in recorded_system_prompts[0]
        assert "auth.py:1-2" in recorded_system_prompts[0]

        # 2. Follow-up referencing "this file" reuses auth.py automatically
        follow_chunks = []
        async for ch in mode_mgr.chat_handler.stream_response(
            "Explain the verify_token function in this file", context, session, client
        ):
            follow_chunks.append(ch)
        assert "verify_token" in recorded_system_prompts[1]

        # 3. Cross-project search finds db.py
        search_chunks = []
        async for ch in mode_mgr.chat_handler.stream_response(
            "Find where the database connection is initialized",
            context,
            session,
            client,
        ):
            search_chunks.append(ch)
        assert "init_database" in recorded_system_prompts[2]

        # Strictly read-only: workspace has only the two original files
        assert sorted(p.name for p in tmp_path.iterdir()) == ["auth.py", "db.py"]

        # Agent Mode read-only context retrieval helper
        manager = ManagerAgent()
        agent_ctx = await manager.gather_task_context(
            "Fix bug in verify_token in auth.py",
            context,
            client=client,
        )
        assert agent_ctx.retrieval is not None
        assert agent_ctx.retrieval.direct_matches[0].chunk.relative_path == "auth.py"

    asyncio.run(scenario())


def test_tui_ambiguous_file_disambiguation_flow(tmp_path: Path) -> None:
    async def scenario() -> None:
        (tmp_path / "main.py").write_text(
            "def root_main():\n    return 1\n", encoding="utf-8"
        )
        (tmp_path / "backend").mkdir()
        (tmp_path / "backend" / "main.py").write_text(
            "def backend_main():\n    return 2\n", encoding="utf-8"
        )

        recorded_system_prompts: list[str] = []

        def handler(request: httpx.Request) -> httpx.Response:
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
                )
            if request.url.path == "/api/chat":
                payload = json.loads(request.content.decode("utf-8"))
                recorded_system_prompts.append(payload["messages"][0]["content"])
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": "Explained backend/main.py.",
                        },
                        "done": True,
                    },
                )
            return httpx.Response(404)

        client = _build_mock_client(handler)
        context = create_app_context(workspace_path=tmp_path)
        app = EWWGravityApp(context=context, ollama_client=client)

        async with app.run_test() as pilot:
            prompt = app.query_one("#prompt-input")
            prompt.value = "/chat Explain main.py"
            await pilot.press("enter")
            await pilot.pause(0.15)

            option_lists = list(app.query(OptionList))
            assert len(option_lists) == 1
            assert app.session.session.pending_file_choices == [
                "main.py",
                "backend/main.py",
            ]

            # Select second file via user choice "2"
            prompt.value = "2"
            await pilot.press("enter")
            await pilot.pause(0.15)

            assert app.session.selected_context_file == "backend/main.py"
            assert len(recorded_system_prompts) == 1
            assert "backend_main" in recorded_system_prompts[0]

    asyncio.run(scenario())


def test_fuzzy_search_prioritizes_app_code_and_blocks_zero_evidence_llm(
    tmp_path: Path,
) -> None:
    (tmp_path / "alembic" / "versions").mkdir(parents=True)
    (tmp_path / "alembic" / "versions" / "001_tenant.py").write_text(
        "def upgrade():\n    pass\n", encoding="utf-8"
    )
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_tenant.py").write_text(
        "def test_tenant_create():\n    assert True\n", encoding="utf-8"
    )
    (tmp_path / "app" / "models").mkdir(parents=True)
    (tmp_path / "app" / "models" / "tenant.py").write_text(
        "class Tenant:\n    status = 'ACTIVE'\n", encoding="utf-8"
    )
    (tmp_path / "app" / "services").mkdir(parents=True)
    (tmp_path / "app" / "services" / "tenant_service.py").write_text(
        "def create_tenant(name: str) -> dict:\n    return {'name': name}\n",
        encoding="utf-8",
    )

    async def scenario() -> None:
        llm_called = False

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal llm_called
            llm_called = True
            return httpx.Response(500)

        engine = ProjectContextEngine(enable_persistent_cache=False)
        context = create_app_context(workspace_path=tmp_path)
        client = _build_client_unused = _build_mock_client(handler)
        _ = _build_client_unused

        # 1. Typo "tenante" expands to "tenant" and ranks app/ source above alembic & tests
        res_typo = await engine.prepare_context(
            "Find where tenante is handled across the project",
            context=context,
            ollama_client=client,
        )
        assert res_typo.requires_llm is True
        assert res_typo.retrieval is not None
        top_paths = [rc.chunk.relative_path for rc in res_typo.retrieval.direct_matches]
        assert top_paths[0].startswith("app/")
        assert "app/models/tenant.py" in res_typo.system_context_block
        assert "app/services/tenant_service.py" in res_typo.system_context_block

        # 2. Zero matching files refuses to send empty context to Ollama (zero hallucination)
        res_none = await engine.prepare_context(
            "Find where nonexistent_quantum_module is initialized",
            context=context,
            ollama_client=client,
        )
        assert res_none.requires_llm is False
        assert llm_called is False
        assert "no matching source files" in (res_none.direct_reply or "").lower()

    asyncio.run(scenario())
