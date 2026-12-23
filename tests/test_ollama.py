"""Tests for Phase 5 local Ollama client, streaming, and Chat Mode integration."""

import asyncio
import json
from pathlib import Path

import httpx
import pytest

from ewwgravity.core.context import (
    DEFAULT_OLLAMA_BASE_URL,
    DEFAULT_OLLAMA_MODEL,
    OllamaConfig,
    create_app_context,
)
from ewwgravity.core.modes import AgentModeHandler, ChatModeHandler
from ewwgravity.core.ollama_client import (
    OllamaClient,
    OllamaConnectionError,
    OllamaMessage,
    OllamaModelNotFoundError,
    OllamaResponseError,
    OllamaStatusState,
    OllamaTimeoutError,
)
from ewwgravity.core.session import MessageRole, OperatingMode, SessionManager


def _ndjson_stream(lines: list[dict[str, object]]) -> bytes:
    """Encode a list of dicts into Ollama NDJSON byte lines."""
    return ("\n".join(json.dumps(item) for item in lines) + "\n").encode("utf-8")


def test_ollama_config_and_client_initialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify OllamaConfig defaults and validation without cloud keys."""
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_STREAM", raising=False)
    monkeypatch.delenv("OLLAMA_TEMPERATURE", raising=False)

    client = OllamaClient()
    assert client.config.base_url == DEFAULT_OLLAMA_BASE_URL
    assert client.config.model == DEFAULT_OLLAMA_MODEL
    assert client.config.model == "qwen2.5-coder:7b"
    assert client.config.stream is True
    assert client.config.temperature == 0.2

    with pytest.raises(ValueError):
        OllamaConfig(base_url="ftp://localhost:11434")


def test_connection_and_exact_model_availability_checks() -> None:
    """Verify Ollama detects exact model match and rejects missing models."""

    def handler_with_qwen(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/tags"
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5-coder:7b"}, {"name": "llama3:8b"}]},
        )

    async def run_available() -> None:
        client = OllamaClient(transport=httpx.MockTransport(handler_with_qwen))
        assert await client.check_connection() is True
        assert await client.is_model_available() is True
        health = await client.check_health()
        assert health.is_available is True
        assert health.model_installed is True
        assert health.status == OllamaStatusState.MODEL_AVAILABLE

    asyncio.run(run_available())

    def handler_without_qwen(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen2.5-coder:14b"}, {"name": "llama3:8b"}]},
        )

    async def run_missing() -> None:
        client = OllamaClient(transport=httpx.MockTransport(handler_without_qwen))
        assert await client.is_model_available() is False
        health = await client.check_health()
        assert health.is_available is True
        assert health.model_installed is False
        assert health.status == OllamaStatusState.MODEL_MISSING
        assert "ollama pull qwen2.5-coder:7b" in health.detail

    asyncio.run(run_missing())


def test_request_formatting_and_non_streaming_response_parsing() -> None:
    """Verify Ollama /api/chat payload formatting and response parsing."""
    captured_payload: dict[str, object] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_payload
        assert request.url.path == "/api/chat"
        captured_payload = json.loads(request.content.decode("utf-8"))
        return httpx.Response(
            200,
            json={
                "model": "qwen2.5-coder:7b",
                "message": {"role": "assistant", "content": "Hello from Qwen!"},
                "done": True,
            },
        )

    async def run() -> None:
        client = OllamaClient(transport=httpx.MockTransport(handler))
        messages = [
            OllamaMessage(role="system", content="Read-only assistant."),
            OllamaMessage(role="user", content="Say hi"),
        ]
        reply = await client.chat(messages)
        assert reply == "Hello from Qwen!"
        assert captured_payload["model"] == "qwen2.5-coder:7b"
        assert captured_payload["stream"] is False
        assert captured_payload["options"] == {"temperature": 0.2}
        assert captured_payload["messages"] == [
            {"role": "system", "content": "Read-only assistant."},
            {"role": "user", "content": "Say hi"},
        ]

    asyncio.run(run())


def test_streaming_response_handling_and_interrupted_stream_errors() -> None:
    """Verify NDJSON streaming yields chunks and rejects interrupted/empty streams."""

    def good_stream_handler(request: httpx.Request) -> httpx.Response:
        body = _ndjson_stream(
            [
                {"message": {"role": "assistant", "content": "Hello "}, "done": False},
                {"message": {"role": "assistant", "content": "world!"}, "done": False},
                {"message": {"role": "assistant", "content": ""}, "done": True},
            ]
        )
        return httpx.Response(200, content=body)

    async def run_good() -> None:
        client = OllamaClient(transport=httpx.MockTransport(good_stream_handler))
        chunks = [
            chunk
            async for chunk in client.stream_chat(
                [OllamaMessage(role="user", content="Hi")]
            )
        ]
        assert chunks == ["Hello ", "world!"]

    asyncio.run(run_good())

    def interrupted_handler(request: httpx.Request) -> httpx.Response:
        body = _ndjson_stream(
            [{"message": {"role": "assistant", "content": "Partial"}, "done": False}]
        )
        return httpx.Response(200, content=body)

    async def run_interrupted() -> None:
        client = OllamaClient(transport=httpx.MockTransport(interrupted_handler))
        with pytest.raises(OllamaResponseError, match="before completion"):
            async for _ in client.stream_chat(
                [OllamaMessage(role="user", content="Hi")]
            ):
                pass

    asyncio.run(run_interrupted())

    def empty_handler(request: httpx.Request) -> httpx.Response:
        body = _ndjson_stream(
            [{"message": {"role": "assistant", "content": ""}, "done": True}]
        )
        return httpx.Response(200, content=body)

    async def run_empty() -> None:
        client = OllamaClient(transport=httpx.MockTransport(empty_handler))
        with pytest.raises(OllamaResponseError, match="empty response"):
            async for _ in client.stream_chat(
                [OllamaMessage(role="user", content="Hi")]
            ):
                pass

    asyncio.run(run_empty())


def test_connection_and_timeout_failures() -> None:
    """Verify ConnectError and TimeoutException map to clear Ollama errors."""

    def connect_error_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out", request=request)

    async def run() -> None:
        refused_client = OllamaClient(
            transport=httpx.MockTransport(connect_error_handler)
        )
        with pytest.raises(OllamaConnectionError):
            await refused_client.list_models()

        health_refused = await refused_client.check_health()
        assert health_refused.is_available is False
        assert health_refused.status == OllamaStatusState.UNAVAILABLE

        timeout_client = OllamaClient(
            transport=httpx.MockTransport(timeout_handler)
        )
        with pytest.raises(OllamaTimeoutError):
            await timeout_client.list_models()

        health_timeout = await timeout_client.check_health()
        assert health_timeout.is_available is False
        assert health_timeout.status == OllamaStatusState.CONNECTION_ERROR

    asyncio.run(run())


def test_chat_mode_integration_history_and_read_only_safety(tmp_path: Path) -> None:
    """Verify ChatModeHandler streams via Ollama, keeps history, and writes nothing."""
    sample = tmp_path / "code.py"
    sample.write_text("x = 1\n", encoding="utf-8")

    recorded_chat_requests: list[list[dict[str, str]]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        payload = json.loads(request.content.decode("utf-8"))
        recorded_chat_requests.append(payload["messages"])
        turn_index = len(recorded_chat_requests)
        body = _ndjson_stream(
            [
                {
                    "message": {
                        "role": "assistant",
                        "content": f"Answer {turn_index} ",
                    },
                    "done": False,
                },
                {
                    "message": {"role": "assistant", "content": "complete."},
                    "done": True,
                },
            ]
        )
        return httpx.Response(200, content=body)

    async def run() -> None:
        context = create_app_context(tmp_path)
        session = SessionManager(context.session)
        agent_handler = AgentModeHandler()
        agent_handler.handle("Build feature X", context, session)

        chat_handler = ChatModeHandler()
        assert chat_handler.read_only is True
        client = OllamaClient(
            context.ollama, transport=httpx.MockTransport(handler)
        )

        first_chunks = [
            c
            async for c in chat_handler.stream_response(
                "Explain x = 1", context, session, client
            )
        ]
        assert "".join(first_chunks) == "Answer 1 complete."

        second_chunks = [
            c
            async for c in chat_handler.stream_response(
                "What type is x?", context, session, client
            )
        ]
        assert "".join(second_chunks) == "Answer 2 complete."

        assert len(recorded_chat_requests) == 2
        second_payload = recorded_chat_requests[1]
        assert second_payload[0]["role"] == "system"
        assert [m["content"] for m in second_payload[1:]] == [
            "Explain x = 1",
            "Answer 1 complete.",
            "What type is x?",
        ]
        assert all("Build feature X" not in m["content"] for m in second_payload)

        assert len(session.agent_tasks) == 1
        assert list(tmp_path.iterdir()) == [sample]
        assert sample.read_text(encoding="utf-8") == "x = 1\n"

    asyncio.run(run())


def test_chat_mode_missing_model_rolls_back_history_and_raises(
    tmp_path: Path,
) -> None:
    """Verify missing model surfaces pull hint and keeps chat history clean."""

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"models": []})

    async def run() -> None:
        context = create_app_context(tmp_path)
        session = SessionManager(context.session)
        chat_handler = ChatModeHandler()
        client = OllamaClient(
            context.ollama, transport=httpx.MockTransport(handler)
        )

        with pytest.raises(
            OllamaModelNotFoundError, match="ollama pull qwen2.5-coder:7b"
        ):
            async for _ in chat_handler.stream_response(
                "Hello?", context, session, client
            ):
                pass

        assert session.get_chat_context_messages() == []
        assert (
            session.get_messages_for_mode(OperatingMode.CHAT)
            == []
        )
        assert all(
            msg.role != MessageRole.ASSISTANT for msg in session.messages
        )

    asyncio.run(run())


def test_chat_mode_includes_readonly_workspace_context_and_excludes_secrets(
    tmp_path: Path,
) -> None:
    """Verify Chat Mode sends project structure/source context without .env secrets."""
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "dine-norder",
                "version": "1.0.0",
                "dependencies": {"react": "^18.0.0"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "index.ts").write_text(
        "export const appName = 'Dine-Norder';\n",
        encoding="utf-8",
    )
    (tmp_path / ".env").write_text("DB_PASSWORD=super_secret_pw\n", encoding="utf-8")

    captured_system_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/api/tags":
            return httpx.Response(
                200, json={"models": [{"name": "qwen2.5-coder:7b"}]}
            )
        payload = json.loads(request.content.decode("utf-8"))
        captured_system_prompts.append(payload["messages"][0]["content"])
        body = (
            json.dumps(
                {
                    "message": {
                        "role": "assistant",
                        "content": "Dine-Norder is a React/TypeScript project.",
                    },
                    "done": True,
                }
            )
            + "\n"
        ).encode("utf-8")
        return httpx.Response(200, content=body)

    async def run() -> None:
        context = create_app_context(tmp_path)
        session = SessionManager(context.session)
        chat_handler = ChatModeHandler()
        client = OllamaClient(
            context.ollama, transport=httpx.MockTransport(handler)
        )

        chunks = [
            c
            async for c in chat_handler.stream_response(
                "explain me about this project", context, session, client
            )
        ]
        assert "Dine-Norder" in "".join(chunks)

    asyncio.run(run())

    assert len(captured_system_prompts) == 1
    sys_prompt = captured_system_prompts[0]
    assert "dine-norder" in sys_prompt
    assert "React" in sys_prompt
    assert "src/index.ts" in sys_prompt
    assert "export const appName = 'Dine-Norder';" in sys_prompt
    assert "super_secret_pw" not in sys_prompt
