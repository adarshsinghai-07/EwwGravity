"""Local Ollama HTTP client, model verification, and streaming support."""

import json
import shutil
from collections.abc import AsyncIterator
from enum import StrEnum
from typing import Any, Literal

import httpx
from pydantic import BaseModel, Field

from ewwgravity.core.context import OllamaConfig


class OllamaError(Exception):
    """Base exception for local Ollama integration failures."""


class OllamaConnectionError(OllamaError):
    """Raised when the local Ollama server cannot be reached."""


class OllamaTimeoutError(OllamaError):
    """Raised when a request to local Ollama times out."""


class OllamaModelNotFoundError(OllamaError):
    """Raised when the required model is not installed in Ollama."""


class OllamaResponseError(OllamaError):
    """Raised when Ollama returns an invalid, interrupted, or empty response."""


class OllamaStatusState(StrEnum):
    """Human-readable Ollama runtime status labels for the TUI."""

    CHECKING = "Checking Ollama..."
    CONNECTED = "Ollama connected."
    MODEL_AVAILABLE = "Model available."
    MODEL_MISSING = "Model not installed."
    UNAVAILABLE = "Ollama unavailable."
    GENERATING = "Generating response..."
    COMPLETED = "Response completed."
    CONNECTION_ERROR = "Connection error."


class OllamaMessage(BaseModel):
    """Single message payload in Ollama's native /api/chat format."""

    role: Literal["system", "user", "assistant"]
    content: str


class OllamaChatRequest(BaseModel):
    """Validated request body for Ollama's /api/chat endpoint."""

    model: str
    messages: list[OllamaMessage]
    stream: bool = True
    options: dict[str, Any] = Field(default_factory=dict)
    format: str | dict[str, Any] | None = None


class OllamaHealthResult(BaseModel):
    """Summary of local Ollama reachability and required model status."""

    is_available: bool
    model_installed: bool
    ollama_installed: bool
    status: OllamaStatusState
    detail: str
    available_models: list[str] = Field(default_factory=list)


class OllamaClient:
    """Async HTTP client communicating strictly with a local Ollama instance."""

    def __init__(
        self,
        config: OllamaConfig | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        """Initialize the client with local Ollama config and optional transport."""
        self.config = config or OllamaConfig()
        self._transport = transport

    def _build_client(self) -> httpx.AsyncClient:
        """Construct a configured AsyncClient with connection and read timeouts."""
        timeout = httpx.Timeout(
            connect=self.config.connect_timeout,
            read=self.config.read_timeout,
            write=10.0,
            pool=5.0,
        )
        return httpx.AsyncClient(
            base_url=self.config.base_url,
            timeout=timeout,
            transport=self._transport,
        )

    @staticmethod
    def _is_ollama_binary_installed() -> bool:
        """Return True if the ollama CLI binary is present on PATH."""
        return shutil.which("ollama") is not None

    def _connection_error_message(self) -> str:
        """Build an actionable message when Ollama cannot be reached."""
        if not self._is_ollama_binary_installed():
            return (
                "Ollama does not appear to be installed, and no service is "
                f"running at {self.config.base_url}. Install Ollama and start "
                "it before using Chat Mode."
            )
        return (
            "Ollama is installed, but the local service is not running at "
            f"{self.config.base_url}. Start Ollama with 'ollama serve' and try again."
        )

    def build_chat_payload(
        self,
        messages: list[OllamaMessage],
        *,
        stream: bool | None = None,
        response_format: str | dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Validate and serialize a request payload for Ollama /api/chat."""
        use_stream = self.config.stream if stream is None else stream
        request = OllamaChatRequest(
            model=self.config.model,
            messages=messages,
            stream=use_stream,
            options={"temperature": self.config.temperature},
            format=response_format,
        )
        return request.model_dump(exclude_none=True)

    async def list_models(self) -> list[str]:
        """Fetch installed model names from Ollama's /api/tags endpoint."""
        try:
            async with self._build_client() as client:
                response = await client.get("/api/tags")
                response.raise_for_status()
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                f"Timed out connecting to Ollama at {self.config.base_url}."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(self._connection_error_message()) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaResponseError(
                f"Ollama returned HTTP {exc.response.status_code} while listing models."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(
                f"Unable to communicate with Ollama at {self.config.base_url}."
            ) from exc

        try:
            payload = response.json()
        except ValueError as exc:
            raise OllamaResponseError(
                "Ollama returned invalid JSON from /api/tags."
            ) from exc

        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise OllamaResponseError(
                "Unexpected response format from Ollama /api/tags."
            )

        names: list[str] = []
        for item in raw_models:
            if isinstance(item, dict) and isinstance(item.get("name"), str):
                names.append(item["name"])
        return names

    async def check_connection(self) -> bool:
        """Verify that the local Ollama HTTP endpoint is reachable."""
        await self.list_models()
        return True

    async def is_model_available(self, model_name: str | None = None) -> bool:
        """Return True only if the exact model identifier is installed locally."""
        target = model_name or self.config.model
        installed = await self.list_models()
        return target in installed

    async def check_health(self) -> OllamaHealthResult:
        """Inspect Ollama availability and verify the configured model exists."""
        ollama_installed = self._is_ollama_binary_installed()
        try:
            models = await self.list_models()
        except OllamaTimeoutError as exc:
            return OllamaHealthResult(
                is_available=False,
                model_installed=False,
                ollama_installed=ollama_installed,
                status=OllamaStatusState.CONNECTION_ERROR,
                detail=str(exc),
            )
        except OllamaError as exc:
            return OllamaHealthResult(
                is_available=False,
                model_installed=False,
                ollama_installed=ollama_installed,
                status=OllamaStatusState.UNAVAILABLE,
                detail=str(exc),
            )

        if self.config.model not in models:
            return OllamaHealthResult(
                is_available=True,
                model_installed=False,
                ollama_installed=ollama_installed,
                status=OllamaStatusState.MODEL_MISSING,
                detail=(
                    f"Required model '{self.config.model}' is not installed in Ollama. "
                    f"Install it with: ollama pull {self.config.model}"
                ),
                available_models=models,
            )

        return OllamaHealthResult(
            is_available=True,
            model_installed=True,
            ollama_installed=ollama_installed,
            status=OllamaStatusState.MODEL_AVAILABLE,
            detail=f"Ollama connected; model '{self.config.model}' is ready.",
            available_models=models,
        )

    async def chat(
        self,
        messages: list[OllamaMessage],
        *,
        response_format: str | dict[str, Any] | None = None,
    ) -> str:
        """Send a non-streaming chat request to Ollama and return the reply."""
        payload = self.build_chat_payload(
            messages, stream=False, response_format=response_format
        )
        try:
            async with self._build_client() as client:
                response = await client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                "Timed out waiting for a response from Ollama."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(self._connection_error_message()) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(
                f"Connection error communicating with Ollama at {self.config.base_url}."
            ) from exc

        if response.status_code == 404:
            raise OllamaModelNotFoundError(
                f"Model '{self.config.model}' was not found in Ollama. "
                f"Install it with: ollama pull {self.config.model}"
            )
        if response.is_error:
            raise OllamaResponseError(
                f"Ollama returned HTTP {response.status_code} during chat."
            )

        try:
            data = response.json()
        except ValueError as exc:
            raise OllamaResponseError(
                "Ollama returned invalid JSON during chat."
            ) from exc

        if isinstance(data, dict) and isinstance(data.get("error"), str):
            raise OllamaResponseError(data["error"])

        message_obj = data.get("message") if isinstance(data, dict) else None
        content = (
            message_obj.get("content") if isinstance(message_obj, dict) else None
        )
        if not isinstance(content, str) or not content.strip():
            raise OllamaResponseError("Ollama returned an empty model response.")
        return content

    async def stream_chat(
        self,
        messages: list[OllamaMessage],
    ) -> AsyncIterator[str]:
        """Stream response text chunks from Ollama's /api/chat endpoint."""
        payload = self.build_chat_payload(messages, stream=True)
        yielded_any = False
        saw_done = False

        try:
            async with (
                self._build_client() as client,
                client.stream("POST", "/api/chat", json=payload) as response,
            ):
                    if response.status_code == 404:
                        await response.aread()
                        raise OllamaModelNotFoundError(
                            f"Model '{self.config.model}' is not installed in Ollama. "
                            f"Install it with: ollama pull {self.config.model}"
                        )
                    if response.is_error:
                        await response.aread()
                        raise OllamaResponseError(
                            f"Ollama returned HTTP {response.status_code} during generation."
                        )

                    async for line in response.aiter_lines():
                        if not line.strip():
                            continue
                        try:
                            chunk = json.loads(line)
                        except ValueError as exc:
                            raise OllamaResponseError(
                                "Received malformed JSON chunk from Ollama stream."
                            ) from exc

                        if not isinstance(chunk, dict):
                            raise OllamaResponseError(
                                "Received unexpected chunk structure from Ollama."
                            )

                        if isinstance(chunk.get("error"), str):
                            err_text = chunk["error"]
                            if "not found" in err_text.lower():
                                raise OllamaModelNotFoundError(
                                    f"Model '{self.config.model}' is not installed in "
                                    f"Ollama. Install it with: ollama pull {self.config.model}"
                                )
                            raise OllamaResponseError(err_text)

                        message_obj = chunk.get("message")
                        if isinstance(message_obj, dict):
                            token = message_obj.get("content")
                            if isinstance(token, str) and token:
                                yielded_any = True
                                yield token

                        if chunk.get("done") is True:
                            saw_done = True
                            break
        except OllamaError:
            raise
        except httpx.TimeoutException as exc:
            raise OllamaTimeoutError(
                "Timed out waiting for Ollama response stream."
            ) from exc
        except httpx.ConnectError as exc:
            raise OllamaConnectionError(self._connection_error_message()) from exc
        except (httpx.ReadError, httpx.RemoteProtocolError, httpx.StreamError) as exc:
            raise OllamaResponseError(
                "Ollama response stream was interrupted unexpectedly."
            ) from exc
        except httpx.HTTPError as exc:
            raise OllamaConnectionError(
                f"Connection error communicating with Ollama at {self.config.base_url}."
            ) from exc

        if not saw_done:
            raise OllamaResponseError(
                "Ollama response stream ended before completion."
            )
        if not yielded_any:
            raise OllamaResponseError("Ollama returned an empty response.")
