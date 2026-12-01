"""Multi-provider LLM client supporting Anthropic (native Messages API), OpenAI, Gemini, OpenRouter, and Ollama.

Configuration via environment variables (never logged, printed, or exposed in repr/errors):
- Global defaults:
  - ``OPENAI_MODEL`` (default ``claude-haiku-5-5`` if ``ANTHROPIC_API_KEY`` is set, else ``gpt-4o-mini``)
  - ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_BASE_URL`` (default ``https://api.anthropic.com``)
  - ``OPENAI_API_KEY`` / ``OPENAI_BASE_URL`` (default ``https://api.openai.com/v1``)
- Optional per-game overrides:
  - ``POKEMON_MODEL``, ``POKEMON_API_KEY``, ``POKEMON_BASE_URL``
  - ``WEREWOLF_MODEL``, ``WEREWOLF_API_KEY``, ``WEREWOLF_BASE_URL``, ``WEREWOLF_MAX_TOKENS``
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any, Protocol

import httpx

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_OPENAI_BASE_URL = "https://api.openai.com/v1"
DEFAULT_ANTHROPIC_BASE_URL = "https://api.anthropic.com"
DEFAULT_ANTHROPIC_VERSION = "2026-10-21"
DEFAULT_TIMEOUT_SECONDS = 30.0
TRANSIENT_STATUS_CODES = frozenset({408, 429, 500, 502, 503, 504, 529})

_JSON_BLOCK_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)

# Reasoning / thinking model prefixes that need high completion-token headroom
# and effort controls (and on OpenAI, ``max_completion_tokens`` + no temperature).
_OPENAI_REASONING_PREFIXES = ("o1", "o3", "o4", "gpt-5", "gpt-6")
_GEMINI_THINKING_PREFIXES = ("gemini-2.5", "gemini-3", "gemini-4")
_DEEPSEEK_REASONING_PREFIXES = ("deepseek-reasoner", "deepseek-r1", "deepseek-v4-pro")


class ProviderError(RuntimeError):
    """Raised when an LLM request fails or returns unusable output."""


class TransientProviderError(ProviderError):
    """Raised on temporary HTTP/network failures (429/5xx/timeout) safe to retry cleanly."""


def _remaining_timeout(timeout: float | None, started: float) -> float | None:
    if timeout is None:
        return None
    remaining = timeout - (time.monotonic() - started)
    if remaining <= 0:
        raise TransientProviderError("LLM request budget expired before provider retry")
    return remaining


class LLMProvider(Protocol):
    model: str

    def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema_name: str,
        schema: dict[str, Any],
        *,
        timeout: float | None = None,
        temperature: float = 0.2,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        """Return a JSON object matching ``schema``, or raise ``ProviderError``."""
        ...


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from raw model text, tolerating markdown code fences."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise ProviderError("model returned empty content")

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass

    fence_match = _JSON_BLOCK_RE.search(cleaned)
    if fence_match:
        try:
            parsed = json.loads(fence_match.group(1))
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass

    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            parsed = json.loads(cleaned[start : end + 1])
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass

    raise ProviderError("model reply was not a valid JSON object")


def _model_leaf(model: str) -> str:
    """Strip optional provider prefix (e.g. 'openai/gpt-6-luna' -> 'gpt-6-luna')."""
    return (model or "").strip().lower().split("/")[-1]


def _is_openai_reasoning_model(model: str) -> bool:
    leaf = _model_leaf(model)
    return any(leaf.startswith(p) for p in _OPENAI_REASONING_PREFIXES)


def _is_gemini_thinking_model(model: str) -> bool:
    leaf = _model_leaf(model)
    return any(leaf.startswith(p) for p in _GEMINI_THINKING_PREFIXES)


def _is_deepseek_reasoning_model(model: str) -> bool:
    leaf = _model_leaf(model)
    return any(leaf.startswith(p) for p in _DEEPSEEK_REASONING_PREFIXES)


def _is_claude_model(model: str) -> bool:
    leaf = _model_leaf(model)
    return leaf.startswith("claude")


def _normalize_effort(effort: str | None, *, allow_none: bool = False, allow_minimal: bool = False) -> str | None:
    if not effort:
        return None
    val = effort.strip().lower()
    if val == "none":
        return "none" if allow_none else ("minimal" if allow_minimal else "low")
    if val == "minimal":
        return "minimal" if allow_minimal else "low"
    if val in ("low", "medium", "high", "xhigh", "max"):
        return val
    return "low"


def _schema_error_hint(response: httpx.Response) -> bool:
    """Return True if an HTTP 400/422 likely came from unsupported json_schema format."""
    try:
        text = response.text.lower()
    except Exception:
        return True
    keywords = ("json_schema", "response_format", "output_config", "schema", "strict", "structured")
    return any(k in text for k in keywords) or not text


class AnthropicProvider:
    """Native Anthropic Messages API client for Claude 5.5 (Haiku/Sonnet/Opus) and Claude 4+.

    Uses:
    - ``output_config.format`` (``type="json_schema"``) for native grammar-constrained JSON
    - ``thinking={"type": "adaptive"}`` + ``output_config.effort`` (``low``/``medium``/``high``/``max``)
    - Ephemeral prompt caching on the system prompt (Haiku 5.5 caches down to 512 tokens at $0.01/M)
    - Automatic fallback if an older Claude model rejects ``output_config``/``thinking``
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        *,
        base_url: str = DEFAULT_ANTHROPIC_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_tokens: int | None = None,
        anthropic_version: str = DEFAULT_ANTHROPIC_VERSION,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        # Normalize if caller passed https://api.anthropic.com/v1
        if self._base_url.endswith("/v1"):
            self._base_url = self._base_url[:-3]
        self._has_key = bool(api_key)
        self._max_tokens = 2048 if max_tokens is None else max_tokens
        self._prefer_plain_json = False
        self._disable_adaptive_thinking = False
        self.last_call_meta: dict[str, Any] = {}
        headers: dict[str, str] = {
            "anthropic-version": anthropic_version,
            "content-type": "application/json",
        }
        if api_key:
            headers["x-api-key"] = api_key
        self._http = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"AnthropicProvider(model={self.model!r}, base_url={self._base_url!r})"

    def close(self) -> None:
        self._http.close()

    def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema_name: str,
        schema: dict[str, Any],
        *,
        timeout: float | None = None,
        temperature: float = 0.2,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        self.last_call_meta = {"provider": "anthropic", "model": self.model, "schema_name": schema_name}
        self._http_attempts: list[dict[str, Any]] = []
        if not self._has_key:
            raise ProviderError("ANTHROPIC_API_KEY is not set")

        effort = _normalize_effort(reasoning_effort, allow_none=True, allow_minimal=False)
        use_thinking = (not self._disable_adaptive_thinking) and (effort != "none")

        started = time.monotonic()
        try:
            return self._post_messages(
                messages,
                schema,
                schema_name=schema_name,
                use_structured_format=not self._prefer_plain_json,
                use_thinking=use_thinking,
                effort=None if effort == "none" else (effort or "low"),
                timeout=timeout,
                temperature=temperature,
            )
        except _SchemaRejectedError:
            # Fallback 1: retry without adaptive thinking if rejected, or without output_config.format
            if use_thinking:
                self._disable_adaptive_thinking = True
                try:
                    return self._post_messages(
                        messages,
                        schema,
                        schema_name=schema_name,
                        use_structured_format=not self._prefer_plain_json,
                        use_thinking=False,
                        effort=None,
                        timeout=_remaining_timeout(timeout, started),
                        temperature=temperature,
                    )
                except _SchemaRejectedError:
                    pass
            self._prefer_plain_json = True
            return self._post_messages(
                messages,
                schema,
                schema_name=schema_name,
                use_structured_format=False,
                use_thinking=False,
                effort=None,
                timeout=_remaining_timeout(timeout, started),
                temperature=temperature,
            )

    def _post_messages(
        self,
        messages: list[dict[str, str]],
        schema: dict[str, Any],
        *,
        schema_name: str = "",
        use_structured_format: bool,
        use_thinking: bool,
        effort: str | None,
        timeout: float | None,
        temperature: float,
    ) -> dict[str, Any]:
        system_parts: list[str] = []
        chat_msgs: list[dict[str, str]] = []
        for msg in messages:
            role = str(msg.get("role") or "user")
            content = str(msg.get("content") or "")
            if role == "system":
                system_parts.append(content)
            elif role in ("user", "assistant"):
                # Anthropic requires alternating user/assistant turns; merge consecutive same-role messages.
                if chat_msgs and chat_msgs[-1]["role"] == role:
                    chat_msgs[-1]["content"] = f"{chat_msgs[-1]['content']}\n\n{content}"
                else:
                    chat_msgs.append({"role": role, "content": content})

        if not chat_msgs:
            chat_msgs = [{"role": "user", "content": "Return the required JSON response."}]

        eff_max_tokens = (
            max(self._max_tokens, 4096)
            if use_thinking and effort in ("high", "xhigh", "max")
            else self._max_tokens
        )
        body: dict[str, Any] = {
            "model": self.model,
            "max_tokens": eff_max_tokens,
            "messages": chat_msgs,
        }
        if system_parts:
            sys_text = "\n\n".join(system_parts)
            # Enable ephemeral prompt caching (Haiku 5.5 caches prompts >= 512 tokens at $0.01/M).
            body["system"] = [{"type": "text", "text": sys_text, "cache_control": {"type": "ephemeral"}}]

        output_config: dict[str, Any] = {}
        if use_structured_format:
            output_config["format"] = {"type": "json_schema", "schema": schema}

        if use_thinking:
            body["thinking"] = {"type": "adaptive"}
            if effort and effort in ("low", "medium", "high", "xhigh", "max"):
                output_config["effort"] = effort
        else:
            body["temperature"] = temperature

        if output_config:
            body["output_config"] = output_config

        extra: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
        t0 = time.monotonic()
        meta: dict[str, Any] = {
            "provider": "anthropic",
            "model": self.model,
            "schema_name": schema_name,
            "reasoning_effort": effort if use_thinking else "none",
            "max_tokens": eff_max_tokens,
            "structured_format": use_structured_format,
        }
        attempt = {"structured_format": use_structured_format, "reasoning_effort": meta["reasoning_effort"]}
        self._http_attempts.append(attempt)
        meta["http_attempts"] = self._http_attempts
        try:
            response = self._http.post("/v1/messages", json=body, **extra)
        except httpx.TimeoutException:
            meta["elapsed_s"] = round(time.monotonic() - t0, 3)
            meta["error"] = "timeout"
            attempt.update(error=meta["error"], elapsed_s=meta["elapsed_s"])
            self.last_call_meta = meta
            raise TransientProviderError("Anthropic request timed out") from None
        except httpx.HTTPError as exc:
            meta["elapsed_s"] = round(time.monotonic() - t0, 3)
            meta["error"] = type(exc).__name__
            attempt.update(error=meta["error"], elapsed_s=meta["elapsed_s"])
            self.last_call_meta = meta
            raise TransientProviderError(f"Anthropic request failed ({type(exc).__name__})") from None

        meta["elapsed_s"] = round(time.monotonic() - t0, 3)
        meta["http_status"] = response.status_code
        attempt.update(status=response.status_code, elapsed_s=meta["elapsed_s"])
        if response.status_code in TRANSIENT_STATUS_CODES:
            self.last_call_meta = meta
            raise TransientProviderError(f"Anthropic transient HTTP {response.status_code}")
        if (use_structured_format or use_thinking) and response.status_code in (400, 422):
            self.last_call_meta = meta
            raise _SchemaRejectedError(f"HTTP {response.status_code}")
        if response.status_code != 200:
            self.last_call_meta = meta
            raise ProviderError(f"Anthropic request failed (HTTP {response.status_code})")

        try:
            payload = response.json()
            blocks = payload["content"]
        except (ValueError, KeyError, TypeError):
            self.last_call_meta = meta
            raise ProviderError("Anthropic response had no content blocks") from None

        meta["stop_reason"] = payload.get("stop_reason")
        meta["response_id"] = payload.get("id")
        meta["response_model"] = payload.get("model")
        if isinstance(payload.get("usage"), dict):
            meta["usage"] = dict(payload["usage"])
        thinking_chunks = [
            str(b.get("thinking") or b.get("text") or "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") in ("thinking", "redacted_thinking")
            and (b.get("thinking") or b.get("text"))
        ]
        if thinking_chunks:
            thinking = "\n".join(thinking_chunks)
            meta["thinking"] = thinking if schema_name.startswith("werewolf_") else thinking[:6000]

        text_chunks = [
            str(b.get("text") or "")
            for b in blocks
            if isinstance(b, dict) and b.get("type") == "text" and b.get("text")
        ]
        raw_text = "\n".join(text_chunks)
        meta["raw_text"] = raw_text if schema_name.startswith("werewolf_") else raw_text[:4000]
        self.last_call_meta = meta
        if not text_chunks:
            stop_reason = payload.get("stop_reason")
            raise ProviderError(f"Anthropic returned no text content (stop_reason={stop_reason!r})")

        return _extract_json_object(raw_text)


class OpenAICompatibleProvider:
    """Thin httpx client for OpenAI-compatible ``/chat/completions`` endpoints.

    Supports OpenAI (GPT-6 Luna/Terra/Sol, GPT-5, GPT-4.1, o3/o4), Google Gemini
    OpenAI-compat (Gemini 4 Hydrogen/Neon, Gemini 2.5/3.8 Flash), OpenRouter, DeepSeek,
    and local Ollama.
    """

    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_OPENAI_MODEL,
        *,
        base_url: str = DEFAULT_OPENAI_BASE_URL,
        timeout: float = DEFAULT_TIMEOUT_SECONDS,
        max_tokens: int | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.model = model
        self._base_url = base_url.rstrip("/")
        self._has_key = bool(api_key)
        is_local_ollama = ":11434" in self._base_url and transport is None
        is_reasoning = (
            _is_openai_reasoning_model(model)
            or _is_gemini_thinking_model(model)
            or _is_deepseek_reasoning_model(model)
        )
        if max_tokens is not None:
            self._max_tokens = max_tokens
        elif is_local_ollama:
            self._max_tokens = 140
        elif is_reasoning:
            # Plenty of headroom for internal reasoning tokens + structured JSON.
            self._max_tokens = 2048
        else:
            self._max_tokens = 768
        # Local Ollama on CPU is much faster with json_object than compiling a fresh json_schema grammar per call.
        self._prefer_json_object = is_local_ollama
        self._omit_effort = False
        self.last_call_meta: dict[str, Any] = {}
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        self._http = httpx.Client(
            base_url=self._base_url,
            headers=headers,
            timeout=timeout,
            transport=transport,
        )

    def __repr__(self) -> str:
        return f"OpenAICompatibleProvider(model={self.model!r}, base_url={self._base_url!r})"

    def close(self) -> None:
        self._http.close()

    def _is_default_openai(self) -> bool:
        return "api.openai.com" in self._base_url

    def _is_openrouter(self) -> bool:
        return "openrouter.ai" in self._base_url

    def complete_structured(
        self,
        messages: list[dict[str, str]],
        schema_name: str,
        schema: dict[str, Any],
        *,
        timeout: float | None = None,
        temperature: float = 0.2,
        reasoning_effort: str | None = None,
    ) -> dict[str, Any]:
        self.last_call_meta = {"provider": "openai_compatible", "model": self.model, "schema_name": schema_name}
        self._http_attempts: list[dict[str, Any]] = []
        if not self._has_key and self._is_default_openai():
            raise ProviderError("OPENAI_API_KEY is not set")

        if self._prefer_json_object:
            return self._post_completion(
                messages,
                schema_name,
                schema,
                use_json_schema=False,
                timeout=timeout,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )

        started = time.monotonic()
        try:
            return self._post_completion(
                messages,
                schema_name,
                schema,
                use_json_schema=True,
                timeout=timeout,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )
        except _SchemaRejectedError:
            self._prefer_json_object = True
            return self._post_completion(
                messages,
                schema_name,
                schema,
                use_json_schema=False,
                timeout=_remaining_timeout(timeout, started),
                temperature=temperature,
                reasoning_effort=reasoning_effort,
            )

    def _post_completion(
        self,
        messages: list[dict[str, str]],
        schema_name: str,
        schema: dict[str, Any],
        *,
        use_json_schema: bool,
        timeout: float | None,
        temperature: float,
        reasoning_effort: str | None,
    ) -> dict[str, Any]:
        is_oai_reasoning = _is_openai_reasoning_model(self.model)
        is_gemini_thinking = _is_gemini_thinking_model(self.model)
        leaf = _model_leaf(self.model)

        body: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
        }

        # OpenAI reasoning models (gpt-5, gpt-6, o3, o4-mini) require max_completion_tokens
        # and reject non-default temperature when reasoning is active.
        if is_oai_reasoning and not self._is_openrouter():
            allow_none = "luna" in leaf
            allow_minimal = leaf.startswith("gpt-5")
            effort = _normalize_effort(reasoning_effort, allow_none=allow_none, allow_minimal=allow_minimal)
            body["max_completion_tokens"] = (
                max(self._max_tokens, 4096) if effort in ("high", "xhigh", "max") else self._max_tokens
            )
            if effort and not self._omit_effort:
                body["reasoning_effort"] = effort
            if effort == "none":
                body["temperature"] = temperature
        else:
            body["max_tokens"] = self._max_tokens
            if not _is_deepseek_reasoning_model(self.model):
                body["temperature"] = temperature
            if (is_gemini_thinking or self._is_openrouter()) and reasoning_effort and not self._omit_effort:
                effort = _normalize_effort(reasoning_effort, allow_none=False, allow_minimal=False)
                if effort:
                    body["reasoning_effort"] = effort

        if use_json_schema:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": schema},
            }
        else:
            body["response_format"] = {"type": "json_object"}

        extra: dict[str, Any] = {"timeout": timeout} if timeout is not None else {}
        t0 = time.monotonic()
        meta: dict[str, Any] = {
            "provider": "openai_compatible",
            "model": self.model,
            "schema_name": schema_name,
            "reasoning_effort": body.get("reasoning_effort"),
            "max_tokens": body.get("max_completion_tokens", body.get("max_tokens")),
            "structured_format": use_json_schema,
        }
        attempt = {"structured_format": use_json_schema, "reasoning_effort": meta["reasoning_effort"]}
        self._http_attempts.append(attempt)
        meta["http_attempts"] = self._http_attempts
        try:
            response = self._http.post("/chat/completions", json=body, **extra)
        except httpx.TimeoutException:
            meta["elapsed_s"] = round(time.monotonic() - t0, 3)
            meta["error"] = "timeout"
            attempt.update(error=meta["error"], elapsed_s=meta["elapsed_s"])
            self.last_call_meta = meta
            raise TransientProviderError("LLM request timed out") from None
        except httpx.HTTPError as exc:
            meta["elapsed_s"] = round(time.monotonic() - t0, 3)
            meta["error"] = type(exc).__name__
            attempt.update(error=meta["error"], elapsed_s=meta["elapsed_s"])
            self.last_call_meta = meta
            raise TransientProviderError(f"LLM request failed ({type(exc).__name__})") from None

        meta["elapsed_s"] = round(time.monotonic() - t0, 3)
        meta["http_status"] = response.status_code
        attempt.update(status=response.status_code, elapsed_s=meta["elapsed_s"])
        if response.status_code in TRANSIENT_STATUS_CODES:
            self.last_call_meta = meta
            raise TransientProviderError(f"LLM transient HTTP {response.status_code}")
        if response.status_code in (400, 422):
            # If reasoning_effort was rejected by an OpenAI-compat proxy, drop it and retry once.
            if "reasoning_effort" in body and not self._omit_effort and not _schema_error_hint(response):
                self._omit_effort = True
                return self._post_completion(
                    messages,
                    schema_name,
                    schema,
                    use_json_schema=use_json_schema,
                    timeout=_remaining_timeout(timeout, t0),
                    temperature=temperature,
                    reasoning_effort=None,
                )
            self.last_call_meta = meta
            if use_json_schema:
                raise _SchemaRejectedError(f"HTTP {response.status_code}")
            raise ProviderError(f"LLM request failed (HTTP {response.status_code})")
        if response.status_code != 200:
            self.last_call_meta = meta
            raise ProviderError(f"LLM request failed (HTTP {response.status_code})")

        try:
            payload = response.json()
            choice0 = payload["choices"][0]
            message = choice0["message"]
        except (ValueError, KeyError, IndexError, TypeError):
            self.last_call_meta = meta
            raise ProviderError("LLM response had no choices[0].message") from None

        meta["stop_reason"] = choice0.get("finish_reason")
        meta["response_id"] = payload.get("id")
        meta["response_model"] = payload.get("model")
        if isinstance(payload.get("usage"), dict):
            meta["usage"] = dict(payload["usage"])
        reasoning_text = message.get("reasoning_content") or message.get("reasoning")
        if isinstance(reasoning_text, str) and reasoning_text.strip():
            thinking = reasoning_text.strip()
            meta["thinking"] = thinking if schema_name.startswith("werewolf_") else thinking[:6000]
        raw_text = str(message.get("content") or "")
        meta["raw_text"] = raw_text if schema_name.startswith("werewolf_") else raw_text[:4000]
        self.last_call_meta = meta

        if message.get("refusal"):
            if schema_name.startswith("werewolf_"):
                meta["refusal"] = message["refusal"]
            raise ProviderError("model refused to answer")

        return _extract_json_object(raw_text)


class _SchemaRejectedError(ProviderError):
    """Internal signal that the server rejected strict json_schema/thinking format."""


def call_provider_structured(
    provider: LLMProvider,
    messages: list[dict[str, str]],
    schema_name: str,
    schema: dict[str, Any],
    *,
    timeout: float | None = None,
    temperature: float = 0.2,
    reasoning_effort: str | None = None,
) -> dict[str, Any]:
    """Invoke ``provider.complete_structured`` safely even for mock providers lacking ``reasoning_effort``."""
    kwargs: dict[str, Any] = {"timeout": timeout, "temperature": temperature}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    try:
        return provider.complete_structured(messages, schema_name, schema, **kwargs)
    except TypeError:
        kwargs.pop("reasoning_effort", None)
        return provider.complete_structured(messages, schema_name, schema, **kwargs)


def build_schema(properties: dict[str, Any], *, required: list[str] | None = None) -> dict[str, Any]:
    """Build a strict JSON Schema object compatible with Anthropic & OpenAI structured outputs."""
    req = list(properties.keys()) if required is None else list(required)
    return {
        "type": "object",
        "properties": properties,
        "required": req,
        "additionalProperties": False,
    }


def provider_from_env(*, game: str | None = None) -> LLMProvider:
    """Create a provider from environment variables.

    Model resolution order:
    1. ``POKEMON_MODEL`` (if ``game == "pokemon"``) or ``WEREWOLF_MODEL`` (if ``game == "werewolf"``)
    2. ``OPENAI_MODEL`` (or ``ANTHROPIC_MODEL``)
    3. ``claude-haiku-5-5`` if ``ANTHROPIC_API_KEY`` is set, else ``gpt-4o-mini``

    Per-game endpoint/key overrides (optional):
    - ``POKEMON_API_KEY`` / ``POKEMON_BASE_URL``
    - ``WEREWOLF_API_KEY`` / ``WEREWOLF_BASE_URL``
    """
    prefix = "POKEMON_" if game == "pokemon" else ("WEREWOLF_" if game == "werewolf" else "")
    anthropic_key = (os.environ.get("ANTHROPIC_API_KEY") or "").strip()
    openai_key = (os.environ.get("OPENAI_API_KEY") or "").strip()

    explicit_base = (os.environ.get(f"{prefix}BASE_URL") if prefix else None) or ""
    explicit_base = explicit_base.strip()
    global_openai_base = (os.environ.get("OPENAI_BASE_URL") or "").strip()
    global_anthropic_base = (os.environ.get("ANTHROPIC_BASE_URL") or "").strip()

    default_model = (
        (os.environ.get("OPENAI_MODEL") or "").strip()
        or (os.environ.get("ANTHROPIC_MODEL") or "").strip()
        or (DEFAULT_MODEL if anthropic_key else DEFAULT_OPENAI_MODEL)
    )
    model = (os.environ.get(f"{prefix}MODEL") or "").strip() if prefix else ""
    model = model or default_model
    max_tokens = None
    if game == "werewolf":
        raw_budget = (os.environ.get("WEREWOLF_MAX_TOKENS") or "").strip()
        if raw_budget.isascii() and raw_budget.isdecimal() and len(raw_budget) <= 9:
            max_tokens = int(raw_budget) or None

    # Route directly to native Anthropic Messages API when using a Claude model
    # (unless the caller explicitly routed through OpenRouter or a non-Anthropic proxy).
    base_candidate = explicit_base or global_openai_base
    is_proxy = bool(
        base_candidate
        and "api.anthropic.com" not in base_candidate
        and "api.openai.com" not in base_candidate
    )
    use_anthropic = (
        ("api.anthropic.com" in base_candidate)
        or (_is_claude_model(model) and not is_proxy and "/" not in model)
    )

    if use_anthropic:
        api_key = (
            ((os.environ.get(f"{prefix}API_KEY") or "").strip() if prefix else "")
            or anthropic_key
            or openai_key
        )
        base_url = explicit_base or global_anthropic_base or DEFAULT_ANTHROPIC_BASE_URL
        return AnthropicProvider(api_key=api_key, model=model, base_url=base_url, max_tokens=max_tokens)

    api_key = (
        ((os.environ.get(f"{prefix}API_KEY") or "").strip() if prefix else "")
        or openai_key
    )
    base_url = explicit_base or global_openai_base or DEFAULT_OPENAI_BASE_URL
    # Local servers (Ollama, vLLM, LM Studio) often accept any non-empty bearer token or none.
    if not api_key and "api.openai.com" not in base_url:
        api_key = "local"

    return OpenAICompatibleProvider(api_key=api_key, model=model, base_url=base_url, max_tokens=max_tokens)


def sleep_brief(seconds: float) -> None:
    """Tiny helper for transient retry backoff (isolated for easy test monkeypatching)."""
    if seconds > 0:
        time.sleep(seconds)
