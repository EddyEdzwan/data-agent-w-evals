"""Provider-agnostic LLM layer.

Models are named "provider:model", e.g. "openai:gpt-4.1-mini" or "anthropic:claude-sonnet-4-5".
Every call returns token usage and latency, which the eval harness uses for cost/latency reporting.
A scripted FakeLLM is provided for tests, so the test suite never needs an API key.
"""

from __future__ import annotations

import json
import os
import re
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any, Protocol


@dataclass
class LLMResponse:
    text: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0
    latency_s: float = 0.0


class LLM(Protocol):
    model: str

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> LLMResponse: ...


class LLMError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------
# providers
# --------------------------------------------------------------------------------------


# Models that reject a non-default temperature (reasoning models). Matched by prefix.
NO_TEMPERATURE_PREFIXES = ("o1", "o3", "o4", "gpt-5")


def default_temperature(model: str) -> float | None:
    """0.0 for determinism where supported; None (provider default) for reasoning models."""
    return None if model.lower().startswith(NO_TEMPERATURE_PREFIXES) else 0.0


class OpenAILLM:
    def __init__(self, model: str, temperature: float | None = 0.0, max_tokens: int = 2_000):
        from openai import OpenAI

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = OpenAI(max_retries=3, timeout=60)

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> LLMResponse:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "max_completion_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            kwargs["temperature"] = self.temperature
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        start = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        usage = resp.usage
        return LLMResponse(
            text=resp.choices[0].message.content or "",
            model=f"openai:{self.model}",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            latency_s=time.perf_counter() - start,
        )


class AnthropicLLM:
    """Anthropic Messages API. Recent SDKs have no `temperature` argument, so a temperature, if
    set, is sent through `extra_body`; by default the API's own default is used."""

    def __init__(self, model: str, temperature: float | None = None, max_tokens: int = 2_000):
        from anthropic import Anthropic

        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.client = Anthropic(max_retries=3, timeout=60)

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> LLMResponse:
        if json_mode:
            system += "\n\nRespond with a single JSON object only, no prose and no code fences."
        kwargs: dict[str, Any] = {
            "model": self.model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": self.max_tokens,
        }
        if self.temperature is not None:
            kwargs["extra_body"] = {"temperature": self.temperature}
        start = time.perf_counter()
        resp = self.client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if getattr(b, "type", "") == "text")
        return LLMResponse(
            text=text,
            model=f"anthropic:{self.model}",
            input_tokens=resp.usage.input_tokens,
            output_tokens=resp.usage.output_tokens,
            latency_s=time.perf_counter() - start,
        )


PROVIDERS: dict[str, Callable[..., LLM]] = {"openai": OpenAILLM, "anthropic": AnthropicLLM}


def make_llm(name: str | None = None, **kwargs: Any) -> LLM:
    """Create an LLM from a "provider:model" string (default: $AGENT_MODEL)."""
    name = name or os.environ.get("AGENT_MODEL", "openai:gpt-4.1-mini")
    if ":" not in name:
        raise LLMError(f"Model must be 'provider:model', got {name!r}")
    provider, model = name.split(":", 1)
    if provider not in PROVIDERS:
        raise LLMError(f"Unknown provider {provider!r}; expected one of {sorted(PROVIDERS)}")
    if provider == "openai":
        kwargs.setdefault("temperature", default_temperature(model))
    try:
        return PROVIDERS[provider](model, **kwargs)
    except Exception as e:  # e.g. missing API key raised by the SDK at client creation
        raise LLMError(f"Could not create {name}: {e}") from e


# --------------------------------------------------------------------------------------
# JSON parsing
# --------------------------------------------------------------------------------------

_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.MULTILINE)


def parse_json(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating code fences and surrounding prose."""
    cleaned = _FENCE.sub("", text.strip()).strip()
    try:
        obj = json.loads(cleaned)
    except json.JSONDecodeError:
        start, end = cleaned.find("{"), cleaned.rfind("}")
        if start == -1 or end <= start:
            raise LLMError(f"Model did not return JSON: {text[:200]!r}") from None
        try:
            obj = json.loads(cleaned[start : end + 1])
        except json.JSONDecodeError as e:
            raise LLMError(f"Model returned invalid JSON: {e}") from e
    if not isinstance(obj, dict):
        raise LLMError("Model returned JSON that is not an object.")
    return obj


# --------------------------------------------------------------------------------------
# test double
# --------------------------------------------------------------------------------------


class FakeLLM:
    """Scripted LLM for tests. Each call pops the next response.

    A response can be a dict (returned as JSON), a string, or a callable(system, user) -> dict|str
    for responses that depend on the prompt. All calls are recorded in `.calls`.
    """

    def __init__(self, responses: Iterable[Any], model: str = "fake:scripted"):
        self.responses = list(responses)
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def complete(self, system: str, user: str, *, json_mode: bool = False) -> LLMResponse:
        self.calls.append({"system": system, "user": user, "json_mode": json_mode})
        if not self.responses:
            raise LLMError("FakeLLM ran out of scripted responses")
        r = self.responses.pop(0)
        if callable(r):
            r = r(system, user)
        text = json.dumps(r) if isinstance(r, dict) else str(r)
        return LLMResponse(text=text, model=self.model, input_tokens=100, output_tokens=20)
