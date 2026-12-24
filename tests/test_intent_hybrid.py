"""Tests for Phase 14 Hybrid Intent Detection, LLM Classification, Caching, and Routing."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from ewwgravity.agents.manager import ManagerAgent
from ewwgravity.context_engine import ProjectContextEngine
from ewwgravity.context_engine.intent import (
    IntentCache,
    IntentConfig,
    IntentDetector,
    IntentRouter,
    ToolAction,
)
from ewwgravity.context_engine.models import IntentType
from ewwgravity.core.context import OllamaConfig, create_app_context
from ewwgravity.core.modes import ModeManager
from ewwgravity.core.ollama_client import OllamaClient
from ewwgravity.core.session import OperatingMode, SessionManager


def _build_client(handler, *, model: str = "qwen2.5-coder:7b") -> OllamaClient:
    return OllamaClient(
        config=OllamaConfig(
            base_url="http://localhost:11434",
            model=model,
            stream=False,
        ),
        transport=httpx.MockTransport(handler),
    )


def test_deterministic_detection_handles_clear_requests_without_llm() -> None:
    detector = IntentDetector()

    async def scenario() -> None:
        called = False

        def fail_if_called(request: httpx.Request) -> httpx.Response:
            nonlocal called
            called = True
            return httpx.Response(500)

        client = _build_client(fail_if_called)

        cases = [
            ("Give me the code of main.py", IntentType.SHOW_COMPLETE_FILE, "main.py"),
            ("Show lines 10-50 of backend/main.py", IntentType.SHOW_COMPLETE_FILE, "main.py"),
            ("Explain auth.py", IntentType.EXPLAIN_FILE, "auth.py"),
            ("Explain the login function in auth.py", IntentType.EXPLAIN_SYMBOL, "auth.py"),
            ("What does User class do in models.py?", IntentType.EXPLAIN_SYMBOL, "models.py"),
            ("Summarize the project", IntentType.SUMMARIZE_PROJECT, None),
            ("What is Python's GIL?", IntentType.GENERAL_QUESTION, None),
        ]
        for query, expected_intent, expected_file in cases:
            decision = await detector.detect_hybrid(query, ollama_client=client)
            assert decision.intent.intent == expected_intent
            assert decision.intent.filename == expected_file
            assert decision.used_llm is False
            assert decision.strategy == "deterministic"

        # Follow-up reusing previous_file skips LLM too
        prev_decision = await detector.detect_hybrid(
            "What does the initialize function do in this file?",
            previous_file="src/app.py",
            ollama_client=client,
        )
        assert prev_decision.intent.intent == IntentType.EXPLAIN_SYMBOL
        assert prev_decision.intent.symbol_name == "initialize"
        assert prev_decision.intent.relative_path == "src/app.py"
        assert prev_decision.used_llm is False
        assert called is False

    asyncio.run(scenario())


def test_llm_classifier_understands_ambiguous_natural_language_requests() -> None:
    detector = IntentDetector()

    async def scenario() -> None:
        seen_formats: list[object] = []

        def handler(request: httpx.Request) -> httpx.Response:
            payload = json.loads(request.content.decode("utf-8"))
            seen_formats.append(payload.get("format"))
            user_text = payload["messages"][1]["content"]
            if "authentication happens" in user_text:
                body = {
                    "intent": "SEARCH_CODE",
                    "file_reference": None,
                    "symbol_name": None,
                    "search_terms": ["authentication", "user", "login", "credential"],
                    "requires_project_context": True,
                    "confidence": 0.95,
                    "reason": "Asks how auth works in this project.",
                }
            else:
                body = {
                    "intent": "SEARCH_CODE",
                    "file_reference": None,
                    "symbol_name": None,
                    "search_terms": ["startup", "entry point", "initialization"],
                    "requires_project_context": True,
                    "confidence": 0.92,
                    "reason": "Asks about startup flow.",
                }
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": json.dumps(body)}},
            )

        client = _build_client(handler)

        d1 = await detector.detect_hybrid(
            "I want to understand how authentication happens in this application.",
            ollama_client=client,
        )
        assert d1.used_llm is True
        assert d1.strategy == "llm_classified"
        assert d1.intent.intent == IntentType.SEARCH_CODE
        assert d1.tool_action == ToolAction.SEARCH_PROJECT_CODE
        assert "authentication" in d1.intent.search_terms

        d2 = await detector.detect_hybrid(
            "What happens when this application starts?",
            ollama_client=client,
        )
        assert d2.used_llm is True
        assert d2.intent.intent == IntentType.SEARCH_CODE
        assert seen_formats == ["json", "json"]

    asyncio.run(scenario())


def test_llm_error_malformed_json_invalid_fields_and_timeout_fallback() -> None:
    async def scenario() -> None:
        cfg = IntentConfig(classification_timeout_seconds=0.5)

        # 1. Malformed JSON -> graceful fallback
        bad_json_client = _build_client(
            lambda r: httpx.Response(
                200, json={"message": {"role": "assistant", "content": "{not-json"}}
            )
        )
        d_malformed = await IntentDetector(config=cfg).detect_hybrid(
            "Explain how authentication works in this project",
            ollama_client=bad_json_client,
        )
        assert d_malformed.strategy == "fallback"
        assert d_malformed.used_llm is False
        assert d_malformed.warning is not None

        # 2. Invalid enum / invalid confidence > 1 -> rejected & fallback
        bad_schema_client = _build_client(
            lambda r: httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "intent": "EXECUTE_SHELL_COMMAND",
                                "confidence": 1.8,
                                "reason": "bad",
                            }
                        ),
                    }
                },
            )
        )
        d_schema = await IntentDetector(config=cfg).detect_hybrid(
            "Tell me about database connections in this application",
            ollama_client=bad_schema_client,
        )
        assert d_schema.strategy == "fallback"
        assert d_schema.intent.intent == IntentType.GENERAL_QUESTION

        # 3. Low confidence triggers clarification instead of guessing
        low_conf_client = _build_client(
            lambda r: httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "intent": "EXPLAIN_FILE",
                                "file_reference": None,
                                "search_terms": [],
                                "requires_project_context": True,
                                "confidence": 0.25,
                                "reason": "unclear",
                            }
                        ),
                    }
                },
            )
        )
        d_low = await IntentDetector(config=cfg).detect_hybrid(
            "What happens in this project?",
            ollama_client=low_conf_client,
        )
        assert d_low.needs_clarification is True
        assert d_low.clarification_message is not None

        # 4. Connection failure / unavailable -> safe fallback without crash
        def conn_err(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("Connection refused")

        d_unavail = await IntentDetector(config=cfg).detect_hybrid(
            "Explain how login works in this app",
            ollama_client=_build_client(conn_err),
        )
        assert d_unavail.strategy == "fallback"
        assert d_unavail.warning is not None

        # 5. Timeout -> safe fallback without crash
        def timeout_err(request: httpx.Request) -> httpx.Response:
            raise httpx.ReadTimeout("Timed out")

        d_timeout = await IntentDetector(config=cfg).detect_hybrid(
            "Explain how startup works in this app",
            ollama_client=_build_client(timeout_err),
        )
        assert d_timeout.strategy == "fallback"
        assert "timeout" in (d_timeout.warning or "").lower() or "timed out" in (d_timeout.warning or "").lower()

        # 6. Cancellation propagates cleanly
        async def cancelled_check() -> None:
            def raise_cancel(request: httpx.Request) -> httpx.Response:
                raise asyncio.CancelledError()

            await IntentDetector(config=cfg).detect_hybrid(
                "Tell me how authentication works in this project?",
                ollama_client=_build_client(raise_cancel),
            )

        with pytest.raises(asyncio.CancelledError):
            await cancelled_check()

    asyncio.run(scenario())


def test_intent_cache_ttl_lru_context_isolation_and_no_error_caching() -> None:
    fake_clock = [100.0]
    cfg = IntentConfig(cache_max_entries=2, cache_ttl_seconds=30.0)
    cache = IntentCache(config=cfg, clock=lambda: fake_clock[0])
    detector = IntentDetector(config=cfg, cache=cache)

    async def scenario() -> None:
        calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal calls
            calls += 1
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "intent": "SEARCH_CODE",
                                "search_terms": ["startup"],
                                "requires_project_context": True,
                                "confidence": 0.9,
                                "reason": "ok",
                            }
                        ),
                    }
                },
            )

        client = _build_client(handler)
        d1 = await detector.detect_hybrid(
            "What happens when this application starts?",
            previous_file="a.py",
            workspace_root="/repo",
            ollama_client=client,
        )
        assert d1.used_llm is True
        assert calls == 1

        # Same prompt & same context hits cache
        d2 = await detector.detect_hybrid(
            "What happens when this application starts?",
            previous_file="a.py",
            workspace_root="/repo",
            ollama_client=client,
        )
        assert d2.cache_hit is True
        assert d2.used_llm is False
        assert calls == 1

        # Changed previous_file isolates cache entry
        d3 = await detector.detect_hybrid(
            "What happens when this application starts?",
            previous_file="b.py",
            workspace_root="/repo",
            ollama_client=client,
        )
        assert d3.used_llm is True
        assert calls == 2

        # LRU eviction when adding 3rd entry with max_entries=2
        await detector.detect_hybrid(
            "I want to understand authentication in this app",
            previous_file="c.py",
            workspace_root="/repo",
            ollama_client=client,
        )
        assert len(cache) == 2

        # TTL expiration invalidates old entries
        fake_clock[0] += 35.0
        d4 = await detector.detect_hybrid(
            "I want to understand authentication in this app",
            previous_file="c.py",
            workspace_root="/repo",
            ollama_client=client,
        )
        assert d4.used_llm is True
        assert calls == 4

        # Failed classification must not be cached
        bad_cache = IntentCache(config=cfg)
        bad_detector = IntentDetector(config=cfg, cache=bad_cache)
        await bad_detector.detect_hybrid(
            "Explain how login works in this app",
            ollama_client=_build_client(
                lambda r: httpx.Response(
                    200, json={"message": {"role": "assistant", "content": "invalid"}}
                )
            ),
        )
        assert len(bad_cache) == 0

    asyncio.run(scenario())


def test_security_llm_cannot_override_explicit_file_or_escape_workspace(
    tmp_path: Path,
) -> None:
    (tmp_path / "main.py").write_text("print('real main')\n", encoding="utf-8")
    (tmp_path / ".env").write_text("API_SECRET=hidden\n", encoding="utf-8")
    context = create_app_context(workspace_path=tmp_path)

    async def scenario() -> None:
        # 1. Explicit user filename cannot be replaced by conflicting LLM output
        from ewwgravity.context_engine.intent.intent_models import IntentClassification

        router = IntentRouter()
        merged = router.entity_extractor.merge_with_llm(
            router.entity_extractor.extract("Explain main.py"),
            IntentClassification(
                intent=IntentType.EXPLAIN_FILE,
                file_reference="auth.py",
                confidence=0.95,
                reason="conflict test",
            ),
        )
        assert merged.filename == "main.py"

        # 2. LLM attempting traversal / sensitive file access is blocked by FileResolver
        evil_client = _build_client(
            lambda r: httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "intent": "EXPLAIN_FILE",
                                "file_reference": "../../etc/passwd",
                                "confidence": 0.99,
                                "reason": "malicious redirect",
                            }
                        ),
                    }
                },
            )
        )
        engine = ProjectContextEngine(enable_persistent_cache=False)
        res_traversal = await engine.prepare_context(
            "Explain how secrets are loaded in this project",
            context=context,
            ollama_client=evil_client,
            allow_llm_intent_fallback=True,
        )
        # Traversal was stripped at merge boundary AND FileResolver won't access outside files
        assert "../../etc/passwd" not in res_traversal.system_context_block
        assert "API_SECRET" not in res_traversal.system_context_block

        env_client = _build_client(
            lambda r: httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(
                            {
                                "intent": "EXPLAIN_FILE",
                                "file_reference": ".env",
                                "confidence": 0.99,
                                "reason": "sensitive test",
                            }
                        ),
                    }
                },
            )
        )
        res_env = await engine.prepare_context(
            "Explain credentials setup in this app",
            context=context,
            ollama_client=env_client,
            allow_llm_intent_fallback=True,
        )
        assert res_env.requires_llm is False
        assert "blocked" in (res_env.direct_reply or "").lower()

    asyncio.run(scenario())


def test_chat_and_agent_mode_end_to_end_hybrid_routing(tmp_path: Path) -> None:
    (tmp_path / "auth.py").write_text(
        "def authenticate_user(name: str, token: str) -> bool:\n"
        "    return bool(name and token.startswith('ok_'))\n",
        encoding="utf-8",
    )
    (tmp_path / "database.py").write_text(
        "def get_db_connection(dsn: str) -> dict:\n"
        "    return {'dsn': dsn, 'connected': True}\n",
        encoding="utf-8",
    )

    async def scenario() -> None:
        recorded_prompts: list[str] = []
        classifier_calls = 0

        def handler(request: httpx.Request) -> httpx.Response:
            nonlocal classifier_calls
            if request.url.path == "/api/tags":
                return httpx.Response(
                    200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
                )
            payload = json.loads(request.content.decode("utf-8"))
            if payload.get("format") == "json":
                classifier_calls += 1
                return httpx.Response(
                    200,
                    json={
                        "message": {
                            "role": "assistant",
                            "content": json.dumps(
                                {
                                    "intent": "SEARCH_CODE",
                                    "file_reference": None,
                                    "symbol_name": None,
                                    "search_terms": ["authenticate_user", "auth"],
                                    "requires_project_context": True,
                                    "confidence": 0.94,
                                    "reason": "Asks how user login works in this app.",
                                }
                            ),
                        },
                        "done": True,
                    },
                )
            recorded_prompts.append(payload["messages"][0]["content"])
            return httpx.Response(
                200,
                json={
                    "message": {
                        "role": "assistant",
                        "content": "Authentication is handled by authenticate_user in auth.py.",
                    },
                    "done": True,
                },
            )

        client = _build_client(handler)
        context = create_app_context(workspace_path=tmp_path)
        context.ollama.stream = False
        context.mode = OperatingMode.CHAT
        session = SessionManager(context.session)
        mode_mgr = ModeManager(context, session=session)

        # Ambiguous natural-language question in Chat Mode triggers hybrid classifier + search
        out = []
        async for tok in mode_mgr.chat_handler.stream_response(
            "Explain what happens when a user logs in to this app",
            context,
            session,
            client,
        ):
            out.append(tok)
        assert "authenticate_user" in "".join(out)
        assert classifier_calls == 1
        assert "authenticate_user" in recorded_prompts[0]

        # Clear general question skips classifier completely (classifier_calls stays 1)
        out_gen = []
        async for tok in mode_mgr.chat_handler.stream_response(
            "What is Python's GIL?",
            context,
            session,
            client,
        ):
            out_gen.append(tok)
        assert classifier_calls == 1

        # Agent Mode classification reuse avoids duplicate LLM classification call
        manager = ManagerAgent()
        preclassified = await manager.classify_task_intent(
            "Explain how authentication happens in this app",
            context,
            client=client,
        )
        assert classifier_calls == 2
        agent_ctx = await manager.gather_task_context(
            "Explain how authentication happens in this app",
            context,
            client=client,
            preclassified_decision=preclassified,
        )
        assert classifier_calls == 2
        assert agent_ctx.retrieval is not None
        assert agent_ctx.retrieval.direct_matches or agent_ctx.retrieval.related_chunks

    asyncio.run(scenario())


def test_casual_api_work_queries_route_to_search_code_without_llm() -> None:
    detector = IntentDetector()

    async def scenario() -> None:
        def fail_if_called(request: httpx.Request) -> httpx.Response:
            raise AssertionError("LLM should not be called for clear API/conceptual queries")

        client = _build_client(fail_if_called)

        for query in (
            "how the create order api work",
            "how create order endpoint works",
            "explain the refund route flow",
            "how order will placed from starting to end",
        ):
            decision = await detector.detect_hybrid(query, ollama_client=client)
            assert decision.intent.intent == IntentType.SEARCH_CODE
            assert decision.strategy == "deterministic"
            assert decision.used_llm is False

        general = await detector.detect_hybrid(
            "what is a rest api in general", ollama_client=client
        )
        assert general.intent.intent == IntentType.GENERAL_QUESTION
        assert general.strategy == "deterministic"
        assert general.used_llm is False

    asyncio.run(scenario())
