"""LLM/agent backend seam for the FoT module.

Every model call in fedlearn.fot routes through the AgentBackend protocol so the whole package
is exercisable offline via DeterministicStubBackend or online against a local OpenAI-compatible
endpoint (Ollama, vLLM, or any local HTTP server) via LocalHttpBackend.

Torch-free and independent of the gradient (DeComFL/FedAvg) path.
"""
from __future__ import annotations

import json
import math
import os
import ssl
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, runtime_checkable


@dataclass(frozen=True)
class ChatMessage:
    """A single chat turn. role is one of: 'system' | 'user' | 'assistant'."""

    role: str
    content: str


class BackendError(RuntimeError):
    """Raised when a backend cannot satisfy a request."""

    def __init__(
        self,
        message: str,
        *,
        status_code: Optional[int] = None,
        endpoint: Optional[str] = None,
        cause: Optional[BaseException] = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.endpoint = endpoint
        if cause is not None:
            self.__cause__ = cause


@runtime_checkable
class AgentBackend(Protocol):
    """The single LLM seam. LocalHttpBackend calls a local server; tests use the stub."""

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: Optional[str] = None,
    ) -> str:
        ...


Responder = Callable[[Sequence[ChatMessage]], str]


class DeterministicStubBackend:
    """Offline AgentBackend for tests/examples — never opens a socket.

    Resolution order per complete() call:
      1. ``responder`` callable, if given -> responder(messages)
      2. ``scripted`` list, if given -> next entry by call index (BackendError if exhausted)
      3. ``keyed`` substrings matched against the last user message (first match wins)
      4. ``default``

    Every call's messages are appended to ``.calls`` for prompt-shape assertions.
    """

    def __init__(
        self,
        scripted: Optional[Sequence[str]] = None,
        *,
        responder: Optional[Responder] = None,
        keyed: Optional[Dict[str, str]] = None,
        default: str = "{}",
    ) -> None:
        self._scripted: Optional[List[str]] = list(scripted) if scripted is not None else None
        self._responder = responder
        self._keyed: Dict[str, str] = dict(keyed) if keyed else {}
        self._default = default
        self._i = 0
        self.calls: List[List[ChatMessage]] = []

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: Optional[str] = None,
    ) -> str:
        self.calls.append(list(messages))
        if self._responder is not None:
            return self._responder(messages)
        if self._scripted is not None:
            if self._i >= len(self._scripted):
                raise BackendError("DeterministicStubBackend: scripted responses exhausted")
            out = self._scripted[self._i]
            self._i += 1
            return out
        last_user = next(
            (m.content for m in reversed(list(messages)) if m.role == "user"), ""
        )
        for key, val in self._keyed.items():
            if key in last_user:
                return val
        return self._default


def _resolve_chat_endpoint(base_url: str) -> str:
    """Normalize a base URL into an OpenAI-compatible /v1/chat/completions endpoint."""
    if not isinstance(base_url, str) or not base_url.strip():
        raise BackendError("LocalHttpBackend requires a non-empty base_url")
    cleaned = base_url.strip().rstrip("/")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise BackendError(
            f"Invalid backend base_url {base_url!r}: expected http:// or https:// URL"
        )
    if cleaned.endswith("/v1/chat/completions"):
        return cleaned
    if cleaned.endswith("/v1"):
        return f"{cleaned}/chat/completions"
    return f"{cleaned}/v1/chat/completions"


class LocalHttpBackend:
    """OpenAI-compatible /v1/chat/completions AgentBackend using stdlib urllib.request."""

    def __init__(
        self,
        base_url: str,
        model: str = "qwen2.5:7b",
        *,
        api_key: Optional[str] = None,
        timeout: float = 120.0,
        extra_headers: Optional[Dict[str, str]] = None,
        ssl_context: Optional[ssl.SSLContext] = None,
    ) -> None:
        self.base_url = base_url.strip().rstrip("/") if isinstance(base_url, str) else ""
        self.endpoint = _resolve_chat_endpoint(base_url)
        if not isinstance(model, str) or not model.strip():
            raise BackendError("LocalHttpBackend requires a non-empty model name")
        self.model = model.strip()
        if not math.isfinite(float(timeout)) or float(timeout) <= 0.0:
            raise BackendError(f"timeout must be finite and > 0, got {timeout!r}")
        self.timeout = float(timeout)
        self.api_key = api_key.strip() if isinstance(api_key, str) and api_key.strip() else None
        self.extra_headers = dict(extra_headers) if extra_headers else {}
        self.ssl_context = ssl_context

    def complete(
        self,
        messages: Sequence[ChatMessage],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: Optional[str] = None,
    ) -> str:
        if not messages:
            raise BackendError("messages must be non-empty", endpoint=self.endpoint)
        if max_tokens < 1:
            raise BackendError(f"max_tokens must be >= 1, got {max_tokens}", endpoint=self.endpoint)

        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
        }
        if response_format == "json":
            payload["response_format"] = {"type": "json_object"}
        elif response_format is not None:
            payload["response_format"] = {"type": str(response_format)}

        headers: Dict[str, str] = {
            "Content-Type": "application/json",
            "Accept": "application/json",
        }
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        headers.update(self.extra_headers)

        body = json.dumps(payload).encode("utf-8")
        request = urllib.request.Request(self.endpoint, data=body, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(request, timeout=self.timeout, context=self.ssl_context) as resp:
                raw_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace").strip()
            except OSError:
                err_body = ""
            detail = f": {err_body[:400]}" if err_body else ""
            raise BackendError(
                f"Backend HTTP {exc.code} from {self.endpoint}{detail}",
                status_code=exc.code,
                endpoint=self.endpoint,
                cause=exc,
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise BackendError(
                f"Backend request failed for {self.endpoint}: {exc}",
                endpoint=self.endpoint,
                cause=exc,
            ) from exc

        try:
            raw_text = raw_bytes.decode("utf-8")
            data = json.loads(raw_text)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise BackendError(
                f"Malformed JSON response from {self.endpoint}: {exc}",
                endpoint=self.endpoint,
                cause=exc,
            ) from exc

        if not isinstance(data, dict):
            raise BackendError(
                f"Unexpected JSON payload type from {self.endpoint}: expected object, got {type(data).__name__}",
                endpoint=self.endpoint,
            )
        if "error" in data and data["error"]:
            raise BackendError(
                f"Backend error payload from {self.endpoint}: {data['error']}",
                endpoint=self.endpoint,
            )

        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise BackendError(
                f"Unexpected response schema from {self.endpoint}: missing non-empty 'choices' list",
                endpoint=self.endpoint,
            )
        first = choices[0]
        if not isinstance(first, dict) or not isinstance(first.get("message"), dict):
            raise BackendError(
                f"Unexpected response schema from {self.endpoint}: missing choices[0].message object",
                endpoint=self.endpoint,
            )
        content = first["message"].get("content")
        if not isinstance(content, str) or not content.strip():
            raise BackendError(
                f"Unexpected response schema from {self.endpoint}: empty or non-string message content",
                endpoint=self.endpoint,
            )
        return content


BACKEND_DEFAULTS: Dict[str, Dict[str, Optional[str]]] = {
    "ollama": {
        "base_url": "http://localhost:11434/v1",
        "model": "qwen2.5:7b",
    },
    "vllm": {
        "base_url": "http://localhost:8000/v1",
        "model": "Qwen/Qwen2.5-7B-Instruct",
    },
    "local-http": {
        "base_url": None,
        "model": "default",
    },
}


def get_backend(name: str = "stub", **kwargs: Any) -> AgentBackend:
    """Instantiate an AgentBackend by registry name ('stub', 'ollama', 'vllm', 'local-http')."""
    normalized = name.strip().lower() if isinstance(name, str) else ""
    if normalized == "stub":
        return DeterministicStubBackend(**kwargs)

    defaults = BACKEND_DEFAULTS.get(normalized)
    if defaults is None:
        raise BackendError(f"Unknown backend '{name}'")

    explicit_url = kwargs.pop("base_url", None) or kwargs.pop("url", None)
    env_url = os.environ.get("FEDLEARN_FOT_BACKEND_URL")
    if not env_url and normalized == "ollama":
        env_url = os.environ.get("OLLAMA_HOST")
    base_url = explicit_url or env_url or defaults["base_url"]
    if not base_url:
        raise BackendError(
            f"Backend '{name}' requires 'base_url' (or FEDLEARN_FOT_BACKEND_URL) to be configured."
        )

    model = kwargs.pop("model", None) or os.environ.get("FEDLEARN_FOT_MODEL") or defaults["model"] or "default"
    api_key = kwargs.pop("api_key", None)
    if api_key is None:
        api_key = os.environ.get("FEDLEARN_FOT_API_KEY")

    return LocalHttpBackend(base_url=base_url, model=model, api_key=api_key, **kwargs)
