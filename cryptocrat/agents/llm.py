"""Shared LLM client for all agent modules.

Centralizes what every agent used to duplicate: API key resolution, the
endpoint, model pinning, retry/backoff, and — importantly for determinism —
a single place where ``temperature`` and the JSON-mode contract live.

Provider: **OpenRouter** (``https://openrouter.ai/api/v1``, OpenAI-compatible).
Overridable with ``CRYPTOCRAT_LLM_BASE_URL`` for a self-hosted proxy.

Design goals (from the r/ai_trading review):
- **Deterministic over creative.** Default ``temperature=0`` everywhere. In
  live trading you want a predictable agent, not a creative one.
- **Structured over regex-fishing.** :func:`llm_json` requests JSON mode
  and validates the response against a Pydantic model, so callers stop
  parsing ``[RATING]: ...`` with regex.
- **Pinned model.** ``DEFAULT_MODEL`` is a constant (env-overridable via
  ``CRYPTOCRAT_MODEL``); bump it deliberately, not by accident, so agent
  outputs don't silently drift.
- **Lazy key resolution.** Importing this module (and the agents that use it)
  does not require ``OPENROUTER_API_KEY`` to be set — the key is only read when
  a call is actually made. This lets tests import agent classes without a key.
"""
from __future__ import annotations

import asyncio
import json
import re
import logging
import os
from typing import Any, List, Type, TypeVar

import httpx
from dotenv import load_dotenv
from pydantic import BaseModel, ValidationError

log = logging.getLogger(__name__)

# Load .env at import time so DEFAULT_MODEL and the base URL pick up env
# overrides regardless of whether the caller called load_config() first.
load_dotenv()

LLM_BASE_URL = os.getenv("CRYPTOCRAT_LLM_BASE_URL", "https://openrouter.ai/api/v1")
DEFAULT_MODEL = os.getenv("CRYPTOCRAT_MODEL", "z-ai/glm-5.2")
DEFAULT_TEMPERATURE = 0.0
DEFAULT_TIMEOUT = 120.0

# OpenRouter attribution headers (optional, used for their dashboard rankings).
ATTRIBUTION_HEADERS = {"X-Title": "cryptocrat"}


def get_api_key() -> str:
    """Read ``OPENROUTER_API_KEY`` from the environment, raising only when called."""
    key = os.getenv("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError(
            "OPENROUTER_API_KEY environment variable not set. "
            "Add it to .env: OPENROUTER_API_KEY=your_key_here"
        )
    return key


T = TypeVar("T", bound=BaseModel)



def _strip_markdown_json(text: str) -> str:
    """Remove ```json ... ``` fences that some models wrap around JSON output."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*\n?", "", text)
    text = re.sub(r"\n?```\s*$", "", text)
    return text.strip()


def _extract_json(text: str) -> str | None:
    """Extract the last JSON object from mixed prose/reasoning + JSON content.

    Reasoning models (e.g. glm-5.1) often emit chain-of-thought analysis
    *before* the JSON, even when JSON mode is requested. This finds the
    last balanced ``{...}`` block in the text.

    Returns the extracted JSON string, or None if no valid JSON object found.
    """
    text = text.strip()
    # Fast path: if it's already valid JSON, return as-is
    try:
        json.loads(text)
        return text
    except (json.JSONDecodeError, TypeError):
        pass

    # Strip markdown fences first
    text = _strip_markdown_json(text)

    # Try the whole stripped text
    try:
        json.loads(text)
        return text
    except (json.JSONDecodeError, TypeError):
        pass

    # Find the last balanced JSON object in the text
    # Strategy: scan from the end, find the last '}' and walk backwards
    # to find the matching '{' that opens the top-level object.
    last_brace = text.rfind("}")
    if last_brace == -1:
        return None

    # Walk backwards from last_brace, tracking brace depth
    depth = 0
    in_string = False
    escape = False
    for i in range(last_brace, -1, -1):
        ch = text[i]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"' and not escape:
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == "}":
            depth += 1
        elif ch == "{":
            depth -= 1
            if depth == 0:
                candidate = text[i : last_brace + 1]
                try:
                    json.loads(candidate)
                    return candidate
                except json.JSONDecodeError:
                    # Keep searching backwards for another {...} block
                    last_brace = text.rfind("}", 0, i)
                    if last_brace == -1:
                        return None
                    # Reset and try again from the new last_brace
                    depth = 0
                    in_string = False
                    escape = False
                    for j in range(last_brace, -1, -1):
                        ch2 = text[j]
                        if escape:
                            escape = False
                            continue
                        if ch2 == "\\":
                            escape = True
                            continue
                        if ch2 == '"' and not escape:
                            in_string = not in_string
                            continue
                        if in_string:
                            continue
                        if ch2 == "}":
                            depth += 1
                        elif ch2 == "{":
                            depth -= 1
                            if depth == 0:
                                candidate2 = text[j : last_brace + 1]
                                try:
                                    json.loads(candidate2)
                                    return candidate2
                                except json.JSONDecodeError:
                                    return None
                    return None
    return None

async def llm_chat(
    messages: List[dict[str, str]],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = 512,
    retries: int = 3,
    backoff: float = 2.0,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """Freeform LLM completion. Returns the raw assistant message text.

    Used by debate agents whose opinions are intentionally prose. For
    structured outputs use :func:`llm_json` instead.
    """
    key = api_key or get_api_key()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        **ATTRIBUTION_HEADERS,
    }
    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    last_error: Any = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(retries):
            try:
                resp = await client.post(
                    f"{LLM_BASE_URL}/chat/completions", headers=headers, json=payload
                )
                data = resp.json()
                if "choices" in data:
                    msg = data["choices"][0]["message"]
                    text = msg.get("content") or msg.get("reasoning") or ""
                    return text
                # Rate limited / API error — retry with backoff
                last_error = data.get("error", data)
            except (httpx.HTTPError, json.JSONDecodeError) as exc:
                last_error = exc
            if attempt < retries - 1:
                await asyncio.sleep(backoff * (attempt + 1))
    raise RuntimeError(f"LLM API: exhausted retries (last error: {last_error})")


async def llm_json(
    messages: List[dict[str, str]],
    output_model: Type[T],
    *,
    api_key: str | None = None,
    model: str = DEFAULT_MODEL,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = 512,
    retries: int = 3,
    backoff: float = 2.0,
    timeout: float = DEFAULT_TIMEOUT,
) -> T:
    """Structured LLM completion validated against a Pydantic model.

    Requests JSON mode (``response_format={"type": "json_object"}``) and
    injects the model's JSON schema into the prompt so the LLM knows the
    expected shape. If the response fails JSON parsing or Pydantic validation,
    a corrective note is appended and the call is retried — this is the
    structured-output replacement for the old regex parsers.
    """
    key = api_key or get_api_key()
    headers = {
        "Authorization": f"Bearer {key}",
        "Content-Type": "application/json",
        **ATTRIBUTION_HEADERS,
    }
    schema = output_model.model_json_schema()
    schema_hint = (
        "Respond with a single JSON object that conforms to this schema "
        "(use the field names exactly; omit nothing):\n"
        f"{json.dumps(schema, indent=2)}\n"
        "Output ONLY the JSON object — no prose, no markdown fences."
    )

    # Prepend the schema instruction to the system message so it stays fixed
    # across retry corrections (we mutate a per-call copy, not the caller's list).
    base = [dict(m) for m in messages]
    if base and base[0]["role"] == "system":
        base[0]["content"] = base[0]["content"] + "\n\n" + schema_hint
    else:
        base.insert(0, {"role": "system", "content": schema_hint})

    # Reasoning models (e.g. glm-5.1) emit chain-of-thought BEFORE the JSON,
    # so they need a larger token budget than non-reasoning models. 1000 tokens
    # of reasoning + JSON for 5 candidates easily exceeds 1000. Use 4096 minimum.
    max_tokens = max(max_tokens, 8192)

    payload = {
        "model": model,
        "messages": base,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
    }

    last_error: Any = None
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(retries):
            try:
                resp = await client.post(
                    f"{LLM_BASE_URL}/chat/completions", headers=headers, json=payload
                )
                data = resp.json()
                if "choices" in data:
                    msg = data["choices"][0]["message"]
                    content = msg.get("content") or ""
                    # Reasoning models (e.g. glm-5.1) may put output in "reasoning"
                    # when "content" is empty (especially with response_format)
                    if not content.strip():
                        reasoning = msg.get("reasoning") or ""
                        content = reasoning
                    content = _strip_markdown_json(content)
                    try:
                        parsed = json.loads(content)
                    except json.JSONDecodeError:
                        # Reasoning models may emit chain-of-thought before JSON
                        extracted = _extract_json(content)
                        if extracted:
                            try:
                                parsed = json.loads(extracted)
                            except json.JSONDecodeError as exc:
                                last_error = f"invalid JSON: {exc}; content={content!r}"
                        else:
                            last_error = f"no JSON found in content={content!r}"
                    else:
                        try:
                            return output_model.model_validate(parsed)
                        except ValidationError as exc:
                            last_error = f"validation failed: {exc}"
                    # JSON bad — nudge the model and retry
                    if attempt < retries - 1:
                        payload["messages"] = base + [
                            {"role": "assistant", "content": content},
                            {
                                "role": "user",
                                "content": (
                                    f"That response was not valid: {last_error}. "
                                    "Return ONLY a JSON object matching the schema."
                                ),
                            },
                        ]
                        await asyncio.sleep(backoff * (attempt + 1))
                        continue
                else:
                    last_error = data.get("error", data)
                    if attempt < retries - 1:
                        await asyncio.sleep(backoff * (attempt + 1))
                        continue
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt < retries - 1:
                    await asyncio.sleep(backoff * (attempt + 1))
                    continue
    # Fallback: try without response_format (some reasoning models don't support JSON mode)
    log.warning("llm_json: JSON mode failed (%s); retrying without response_format", last_error)
    payload.pop("response_format", None)
    # Increase max_tokens for reasoning models that need extra space
    payload["max_tokens"] = max(max_tokens, 8192)
    async with httpx.AsyncClient(timeout=timeout) as client:
        for attempt in range(2):
            try:
                resp = await client.post(
                    f"{LLM_BASE_URL}/chat/completions", headers=headers, json=payload
                )
                data = resp.json()
                if "choices" in data:
                    msg = data["choices"][0]["message"]
                    content = msg.get("content") or ""
                    if not content.strip():
                        content = msg.get("reasoning") or ""
                    content = _strip_markdown_json(content)
                    try:
                        parsed = json.loads(content)
                        return output_model.model_validate(parsed)
                    except (json.JSONDecodeError, ValidationError):
                        # Try extracting JSON from reasoning-prose output
                        extracted = _extract_json(content)
                        if extracted:
                            try:
                                parsed = json.loads(extracted)
                                return output_model.model_validate(parsed)
                            except (json.JSONDecodeError, ValidationError) as exc:
                                last_error = f"fallback invalid: {exc}"
                        else:
                            last_error = f"fallback: no JSON found in content"
                        if attempt < 1:
                            payload["messages"] = base + [
                                {"role": "assistant", "content": content},
                                {"role": "user", "content": "That was not valid JSON. Return ONLY a JSON object matching the schema."},
                            ]
                            await asyncio.sleep(backoff)
                            continue
            except httpx.HTTPError as exc:
                last_error = exc
                if attempt < 1:
                    await asyncio.sleep(backoff)
                    continue
    raise RuntimeError(f"LLM JSON API: exhausted retries (last error: {last_error})")


# ---------------------------------------------------------------------------
# Backward-compatible aliases (deprecated — use llm_chat / llm_json)
# ---------------------------------------------------------------------------
groq_chat = llm_chat
groq_json = llm_json