"""Provider-agnostic LLM adapters for the citation-grounded answer engine."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel, ConfigDict


class LLMMessage(BaseModel):
    """Single chat message passed to an ``LLMProvider``."""

    model_config = ConfigDict(frozen=True)

    role: Literal["system", "user", "assistant"]
    content: str


class LLMResponse(BaseModel):
    """Normalized text completion returned by an ``LLMProvider``."""

    model_config = ConfigDict(frozen=True)

    text: str
    model: str
    provider: str


class LLMProvider(Protocol):
    """Abstract chat completion provider (Ollama, vLLM, Hugging Face, commercial APIs)."""

    @property
    def provider_name(self) -> str: ...

    @property
    def model_name(self) -> str: ...

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse: ...


class OpenAICompatibleProvider:
    """Adapter for OpenAI-compatible ``/chat/completions`` endpoints (Ollama, vLLM, OpenAI, etc.)."""

    def __init__(
        self,
        *,
        base_url: str = "http://localhost:11434/v1",
        model: str = "llama3.1:8b",
        api_key: str | None = None,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    @property
    def provider_name(self) -> str:
        return "openai-compatible"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [msg.model_dump() for msg in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        owns_client = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            response = http.post(url, headers=headers, json=payload, timeout=self._timeout)
            response.raise_for_status()
            data: dict[str, Any] = response.json()
        finally:
            if owns_client:
                http.close()

        choices = data.get("choices") or []
        if not choices:
            raise ValueError("LLM response contained no choices.")
        message = choices[0].get("message") or {}
        content = str(message.get("content", "")).strip()
        return LLMResponse(text=content, model=self._model, provider=self.provider_name)


class HuggingFaceInferenceProvider:
    """Adapter for Hugging Face Inference Router chat completions endpoint."""

    DEFAULT_BASE_URL = "https://router.huggingface.co/v1"

    def __init__(
        self,
        *,
        model: str,
        api_key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 60.0,
        client: httpx.Client | None = None,
    ) -> None:
        self._base_url = base_url.rstrip("/")
        self._model = model
        self._api_key = api_key
        self._timeout = timeout
        self._client = client

    @property
    def provider_name(self) -> str:
        return "huggingface"

    @property
    def model_name(self) -> str:
        return self._model

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        url = f"{self._base_url}/chat/completions"
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self._api_key}",
        }
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [msg.model_dump() for msg in messages],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        owns_client = self._client is None
        http = self._client or httpx.Client(timeout=self._timeout)
        try:
            response = http.post(url, headers=headers, json=payload, timeout=self._timeout)
            response.raise_for_status()
            data: dict[str, Any] = response.json()
        finally:
            if owns_client:
                http.close()

        choices = data.get("choices") or []
        if not choices:
            raise ValueError("Hugging Face inference response contained no choices.")
        message = choices[0].get("message") or {}
        content = str(message.get("content", "")).strip()
        return LLMResponse(text=content, model=self._model, provider=self.provider_name)


class ExtractiveFallbackProvider:
    """Deterministic zero-API marker provider; synthesis is performed directly from excerpts."""

    @property
    def provider_name(self) -> str:
        return "extractive-fallback"

    @property
    def model_name(self) -> str:
        return "deterministic-extractive"

    def generate(
        self,
        messages: Sequence[LLMMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        del temperature, max_tokens
        content = messages[-1].content if messages else ""
        return LLMResponse(text=content, model=self.model_name, provider=self.provider_name)
