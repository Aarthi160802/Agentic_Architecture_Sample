"""
llm_client.py — Async wrapper around the LLM Gateway V3 for all cognitive layers.

Every LLM call in this system goes through this module.
No direct calls to provider SDKs (Gemini, Groq, etc.) are made.
The gateway handles provider selection, rate limiting, failover, and caching.

Key capabilities exposed:
  • chat()         — single-turn completion
  • structured()   — completion with Pydantic JSON schema enforcement
  • Both log timing, token usage, and provider info at DEBUG level

Gateway endpoint: POST http://localhost:8101/v1/chat
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Optional, Type, TypeVar

import httpx
from pydantic import BaseModel

import config
from logger_setup import log_llm_call

logger = logging.getLogger("llm")

T = TypeVar("T", bound=BaseModel)

# ─── Schema cleaning for structured output ───────────────────────────────────
# Some providers (Gemini, OpenAI) accept a subset of JSON Schema.
# We strip $defs and $schema to avoid rejection.

_STRIP_KEYS = {"$schema", "title", "description"}


def _clean_schema(schema: dict, *, depth: int = 0) -> dict:
    """
    Recursively clean a Pydantic-generated JSON Schema for LLM structured output.

    Removes:
      - Top-level $schema, title keys (depth=0 only)
      - Nested title keys in properties
      - Keeps $defs for reference resolution (some providers need them)

    Returns a new dict (original is not mutated).
    """
    if depth == 0:
        schema = {k: v for k, v in schema.items() if k not in _STRIP_KEYS}

    result = {}
    for k, v in schema.items():
        if k == "title" and depth > 0:
            continue  # strip nested titles
        if isinstance(v, dict):
            result[k] = _clean_schema(v, depth=depth + 1)
        elif isinstance(v, list):
            result[k] = [
                _clean_schema(item, depth=depth + 1) if isinstance(item, dict) else item
                for item in v
            ]
        else:
            result[k] = v
    return result


# ─── Core client ─────────────────────────────────────────────────────────────

class LLMClient:
    """
    Async HTTP client for LLM Gateway V3.

    All cognitive layers (Perception, Decision) use this to make LLM calls.
    The gateway handles provider routing, rate limits, and failover internally.
    """

    def __init__(
        self,
        gateway_url: str = config.GATEWAY_URL,
        timeout: float = config.GATEWAY_TIMEOUT,
        default_provider: str = config.DEFAULT_PROVIDER,
        temperature: float = config.TEMPERATURE,
    ):
        self.gateway_url = gateway_url.rstrip("/")
        self.timeout = timeout
        self.default_provider = default_provider
        self.temperature = temperature

    async def chat(
        self,
        *,
        messages: list[dict[str, Any]],
        provider: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: Optional[float] = None,
        system: Optional[str] = None,
        tools: Optional[list] = None,
        layer_name: str = "LLM",
    ) -> dict[str, Any]:
        """
        Send a chat request to the LLM Gateway V3.

        Args:
            messages:    Conversation messages in OpenAI format.
            provider:    Override provider (e.g. "gemini", "groq"). None = gateway default.
            model:       Specific model name. None = provider default.
            max_tokens:  Maximum output tokens.
            temperature: Sampling temperature. None = use client default.
            system:      System prompt string.
            tools:       Optional list of tool definitions.
            layer_name:  Label used in logs (e.g. "PERCEPTION", "DECISION").

        Returns:
            The full gateway response dict (provider, model, text, tool_calls, etc.)
        """
        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
            "stream": False,
        }
        if provider or self.default_provider:
            body["provider"] = provider or self.default_provider
        if model:
            body["model"] = model
        if system:
            body["system"] = system
        if tools:
            body["tools"] = tools

        return await self._post(body, layer_name=layer_name)

    async def structured(
        self,
        *,
        messages: list[dict[str, Any]],
        output_model: Type[T],
        provider: Optional[str] = None,
        model: Optional[str] = None,
        max_tokens: int = 2048,
        temperature: Optional[float] = None,
        system: Optional[str] = None,
        layer_name: str = "LLM",
        model_name_hint: str = "output",
    ) -> T:
        """
        Send a structured-output chat request and validate the response with Pydantic.

        Uses the gateway's response_format feature to request a JSON response
        matching the output_model's schema. Falls back to text parsing if the
        provider does not support structured output.

        Args:
            messages:       Conversation messages.
            output_model:   Pydantic model class to parse the response into.
            model_name_hint: Name hint for the schema (used by some providers).
            (other args same as chat())

        Returns:
            A validated instance of output_model.

        Raises:
            ValueError: If the response cannot be parsed into output_model.
        """
        schema = _clean_schema(output_model.model_json_schema())

        body: dict[str, Any] = {
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature if temperature is not None else self.temperature,
            "stream": False,
            "response_format": {
                "type": "json_schema",
                "schema": schema,
                "name": model_name_hint,
                "strict": True,
            },
        }
        if provider or self.default_provider:
            body["provider"] = provider or self.default_provider
        if model:
            body["model"] = model
        if system:
            body["system"] = system

        response = await self._post(body, layer_name=layer_name)

        # ── Parse the response ────────────────────────────────────────────────
        # Primary: use the gateway's pre-parsed `parsed` field
        parsed_data = response.get("parsed")

        if parsed_data is None:
            # Fallback: extract JSON from the text field
            text = (response.get("text") or "").strip()
            logger.debug(
                f"[{layer_name}] structured() fallback: parsing text field "
                f"(len={len(text)})"
            )
            parsed_data = _extract_json(text)

        if parsed_data is None:
            raise ValueError(
                f"[{layer_name}] structured() could not extract valid JSON "
                f"from gateway response. text='{(response.get('text') or '')[:200]}'"
            )

        try:
            instance = output_model.model_validate(parsed_data)
        except Exception as exc:
            raise ValueError(
                f"[{layer_name}] structured() Pydantic validation failed: {exc}\n"
                f"raw data: {json.dumps(parsed_data, default=str)[:500]}"
            ) from exc

        return instance

    async def _post(
        self,
        body: dict[str, Any],
        *,
        layer_name: str = "LLM",
        retries: int = 2,
    ) -> dict[str, Any]:
        """
        HTTP POST to /v1/chat with retry logic.

        Retries on 429 (rate limit) and 5xx (server error) up to `retries` times.
        """
        url = f"{self.gateway_url}/v1/chat"
        t0 = time.perf_counter()

        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout) as client:
                    resp = await client.post(url, json=body)

                elapsed_ms = int((time.perf_counter() - t0) * 1000)

                if resp.status_code == 200:
                    data = resp.json()
                    log_llm_call(
                        logger,
                        layer=layer_name,
                        provider=data.get("provider", "?"),
                        model=data.get("model", "?"),
                        duration_ms=elapsed_ms,
                        input_tokens=data.get("input_tokens", 0),
                        output_tokens=data.get("output_tokens", 0),
                    )
                    return data

                # Non-200
                error_body = ""
                try:
                    error_body = resp.text[:500]
                except Exception:
                    pass
                logger.warning(
                    f"[{layer_name}] Gateway returned HTTP {resp.status_code} "
                    f"(attempt {attempt+1}/{retries+1}): {error_body}"
                )

                if resp.status_code in (429, 503) and attempt < retries:
                    # Detect rate-limit-specific errors and wait longer
                    import asyncio
                    is_rate_limit = any(
                        tag in error_body
                        for tag in ("TPM limit", "RPM quota", "rate_limit", "429", "quota")
                    )
                    if is_rate_limit:
                        wait = 15  # wait 15s for the TPM/RPM window to partially reset
                        logger.warning(
                            f"[{layer_name}] Rate limit hit — sleeping {wait}s before retry "
                            f"(attempt {attempt+1}/{retries+1})…"
                        )
                    else:
                        wait = 2 ** attempt  # exponential back-off: 1s, 2s
                        logger.info(f"[{layer_name}] Retrying in {wait}s…")
                    await asyncio.sleep(wait)
                    continue

                resp.raise_for_status()  # will raise HTTPStatusError

            except httpx.TimeoutException as exc:
                elapsed_ms = int((time.perf_counter() - t0) * 1000)
                logger.warning(
                    f"[{layer_name}] Gateway timeout after {elapsed_ms}ms "
                    f"(attempt {attempt+1}/{retries+1})"
                )
                last_exc = exc
                if attempt < retries:
                    import asyncio
                    await asyncio.sleep(1)
                    continue

            except httpx.HTTPStatusError as exc:
                raise RuntimeError(
                    f"[{layer_name}] Gateway HTTP error {exc.response.status_code}: "
                    f"{exc.response.text[:300]}"
                ) from exc

        raise RuntimeError(
            f"[{layer_name}] All {retries + 1} gateway attempts failed. "
            f"Last error: {last_exc}"
        )

    async def capabilities(self) -> dict:
        """Fetch /v1/capabilities from the gateway to confirm it's reachable."""
        async with httpx.AsyncClient(timeout=15) as client:
            resp = await client.get(f"{self.gateway_url}/v1/capabilities")
            resp.raise_for_status()
            return resp.json()

    async def health_check(self) -> bool:
        """Return True if the gateway is reachable and responding."""
        try:
            await self.capabilities()
            return True
        except Exception as exc:
            logger.error(
                f"Gateway health check failed: {exc}",
                extra={"layer": "LLM"},
            )
            return False


# ─── JSON extraction helpers ──────────────────────────────────────────────────

def _extract_json(text: str) -> dict | None:
    """
    Attempt to extract a JSON object from a text string.

    Handles:
      - Plain JSON: {"key": "value"}
      - Fenced JSON: ```json\n{...}\n```
      - JSON embedded in prose: finds first { and last }
    """
    if not text:
        return None

    # Try raw parse first
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip markdown code fences
    stripped = text
    for fence in ("```json", "```JSON", "```"):
        if fence in stripped:
            parts = stripped.split(fence)
            for part in parts[1:]:
                candidate = part.split("```")[0].strip()
                try:
                    return json.loads(candidate)
                except json.JSONDecodeError:
                    continue

    # Last resort: find first { ... last }
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    return None


# ─── Module-level default instance ───────────────────────────────────────────

def make_llm_client(
    gateway_url: str = config.GATEWAY_URL,
    provider: str = config.DEFAULT_PROVIDER,
    temperature: float = config.TEMPERATURE,
) -> LLMClient:
    """Factory: create an LLMClient with the given settings."""
    return LLMClient(
        gateway_url=gateway_url,
        default_provider=provider,
        temperature=temperature,
    )
