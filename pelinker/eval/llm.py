"""Cached LLM calls for the gold pipeline, over a small provider seam.

Only the evaluation path talks to an LLM — the linker itself never does. Callers: gold
pre-annotation (``run/eval/annotate_llm.py``) and the LLM linking baselines
(:class:`pelinker.eval.baselines.LlmLinkerBaseline`, :mod:`pelinker.eval.llm_linker`).

Design points that matter for the measurement:

- **Responses are disk-cached** keyed on ``(provider, model, system, user, json_mode)``
  (plus ``reasoning_effort`` when one is set, and the base URL for
  ``openai-compatible``), so re-runs, parser fixes and re-scoring cost nothing and an
  annotation batch is reproducible from the cache alone.
- **Only complete answers are cached.** A response the provider cut off at the output
  limit raises :class:`LLMIncompleteError` instead. Cached, a truncated answer would
  replay forever as an unparsable document with no candidates, and raising the limit
  afterwards would not retry it. Reasoning models make this likely: their hidden
  reasoning counts against the same output limit as the answer.
- **Structured output is requested where the provider supports it** rather than parsed
  out of prose, which removes a whole class of silent annotation loss.
- **The provider is a parameter.** Gold annotated by one model and a baseline answered by
  the same model would be a circular comparison, so the two must be configured to differ —
  and the agreement slice is strongest when its second annotator is a different model
  family, not just a different checkpoint.

Providers and their credentials, all installed by the ``eval`` extra:

===================== ====================================== ===========================
provider              credential                             structured output
===================== ====================================== ===========================
``gemini``            ``GEMINI_API_KEY`` / ``GOOGLE_API_KEY`` response mime type (default)
``anthropic``         ``ANTHROPIC_API_KEY``                  prompt-level, prefix caching
``openai``            ``OPENAI_API_KEY``                     prompt-level
``openai-compatible`` ``OPENAI_COMPATIBLE_API_KEY``          prompt-level
===================== ====================================== ===========================

``openai-compatible`` is any host serving the OpenAI Chat Completions API (open-weights
models behind a hosted or local endpoint). Its base URL is the ``base_url`` argument or
``OPENAI_COMPATIBLE_BASE_URL``, and it is part of the cache key: one model name on two
hosts can be two different deployments.

Provider-enforced JSON is used only where it fits the contract. The annotation prompt
answers with a top-level **array**, which the OpenAI and Anthropic JSON-object modes
cannot express, so those are asked for JSON in the prompt and parsed leniently rather
than being handed a schema that would reshape the answer.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pathlib
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger(__name__)

PROVIDERS = ("gemini", "anthropic", "openai", "openai-compatible")

DEFAULT_PROVIDER = "gemini"

DEFAULT_MODEL = "gemini-3.1-flash-lite"
"""Any current model id may be passed instead; nothing here depends on this one."""

REASONING_PROVIDERS = ("openai",)
"""Providers whose calls take a ``reasoning_effort``."""

BASE_URL_PROVIDERS = ("openai-compatible",)
"""Providers that need a base URL, and whose cache key carries it."""

OPENAI_COMPATIBLE_BASE_URL_ENV = "OPENAI_COMPATIBLE_BASE_URL"
OPENAI_COMPATIBLE_API_KEY_ENV = "OPENAI_COMPATIBLE_API_KEY"


class LLMIncompleteError(RuntimeError):
    """The provider stopped before the answer was complete (output limit, empty reply).

    Never cached, so the same call is retried on the next run — typically with a larger
    ``max_output_tokens``.
    """


@dataclass(frozen=True)
class LLMResponse:
    """Model text plus whatever usage the provider reported."""

    text: str
    model: str
    provider: str
    usage: dict[str, Any] = field(default_factory=dict)
    base_url: str | None = None

    def to_jsonable(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "provider": self.provider,
            "model": self.model,
            "text": self.text,
            "usage": self.usage,
        }
        if self.base_url is not None:
            out["base_url"] = self.base_url
        return out


def resolve_base_url(provider: str, base_url: str | None) -> str | None:
    """The base URL ``provider`` is called at: the argument, else the environment.

    Normalized without a trailing slash, so two spellings of one endpoint share a cache.

    Raises:
        ValueError: a base URL given to a provider that takes none, or none found for
            one that needs it.
    """
    if provider not in BASE_URL_PROVIDERS:
        if base_url is not None:
            raise ValueError(
                f"base_url is supported for {BASE_URL_PROVIDERS}, not {provider!r}"
            )
        return None
    url = base_url or os.environ.get(OPENAI_COMPATIBLE_BASE_URL_ENV, "")
    url = url.strip().rstrip("/")
    if not url:
        raise ValueError(
            f"provider {provider!r} needs a base URL: pass base_url or set "
            f"{OPENAI_COMPATIBLE_BASE_URL_ENV}"
        )
    return url


def cache_key(
    *,
    provider: str,
    model: str,
    system: str,
    user: str,
    json_mode: bool,
    reasoning_effort: str | None = None,
    base_url: str | None = None,
) -> str:
    """Cache file stem for one request.

    ``base_url`` is required for, and only accepted with, a provider in
    :data:`BASE_URL_PROVIDERS`; the other providers' keys are unchanged by it.
    """
    if (provider in BASE_URL_PROVIDERS) != (base_url is not None):
        raise ValueError(
            f"base_url must be set exactly for {BASE_URL_PROVIDERS} (provider "
            f"{provider!r}, base_url {base_url!r})"
        )
    fields: list[object] = [provider, model, system, user, json_mode]
    # Appended only when set, so every key written before the parameter existed still
    # resolves to the same cached answer.
    if reasoning_effort is not None:
        fields.append(reasoning_effort)
    if base_url is not None:
        # Tagged, so it can never read as a reasoning effort.
        fields.append({"base_url": base_url})
    payload = json.dumps(fields, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]


def _complete_gemini(
    *,
    model: str,
    system: str,
    user: str,
    max_output_tokens: int,
    json_mode: bool,
    reasoning_effort: str | None = None,
) -> LLMResponse:
    from google import genai
    from google.genai import types

    # Reads GEMINI_API_KEY / GOOGLE_API_KEY from the environment.
    client = genai.Client()
    config: dict[str, Any] = {
        "system_instruction": system,
        "max_output_tokens": max_output_tokens,
        # Annotation and linking are extraction tasks, not generation: sampling noise
        # here shows up as annotator disagreement that no one can adjudicate.
        "temperature": 0.0,
    }
    if json_mode:
        config["response_mime_type"] = "application/json"

    response = client.models.generate_content(
        model=model,
        contents=user,
        config=types.GenerateContentConfig(**config),
    )
    candidates = response.candidates or []
    if candidates and candidates[0].finish_reason == types.FinishReason.MAX_TOKENS:
        raise LLMIncompleteError(
            f"gemini {model}: stopped at max_output_tokens={max_output_tokens}"
        )
    usage: dict[str, Any] = {}
    meta = getattr(response, "usage_metadata", None)
    if meta is not None:
        for attr in (
            "prompt_token_count",
            "candidates_token_count",
            "cached_content_token_count",
            "total_token_count",
        ):
            value = getattr(meta, attr, None)
            if value is not None:
                usage[attr] = int(value)
    return LLMResponse(
        text=response.text or "",
        model=model,
        provider="gemini",
        usage=usage,
    )


def _complete_anthropic(
    *,
    model: str,
    system: str,
    user: str,
    max_output_tokens: int,
    json_mode: bool,
    reasoning_effort: str | None = None,
) -> LLMResponse:
    import anthropic

    client = anthropic.Anthropic()
    response = client.messages.create(
        model=model,
        max_tokens=max_output_tokens,
        system=[
            {
                "type": "text",
                "text": system,
                # The KB table is a large prefix shared by every request in a batch.
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user}],
    )
    if response.stop_reason == "max_tokens":
        raise LLMIncompleteError(
            f"anthropic {model}: stopped at max_tokens={max_output_tokens}"
        )
    text = "".join(block.text for block in response.content if block.type == "text")
    return LLMResponse(
        text=text,
        model=model,
        provider="anthropic",
        usage={
            "input_tokens": response.usage.input_tokens,
            "output_tokens": response.usage.output_tokens,
            "cache_read_input_tokens": getattr(
                response.usage, "cache_read_input_tokens", None
            ),
        },
    )


def _complete_openai(
    *,
    model: str,
    system: str,
    user: str,
    max_output_tokens: int,
    json_mode: bool,
    reasoning_effort: str | None = None,
) -> LLMResponse:
    # Reads OPENAI_API_KEY from the environment.
    client = _openai_client()
    # No temperature: the reasoning models reject the parameter outright, and the ones
    # that accept it are already near-deterministic on an extraction prompt.
    request: dict[str, Any] = {
        "model": model,
        "instructions": system,
        "input": user,
        "max_output_tokens": max_output_tokens,
    }
    if reasoning_effort is not None:
        request["reasoning"] = {"effort": reasoning_effort}
    response = client.responses.create(**request)
    if response.status != "completed":
        details = response.incomplete_details
        reason = details.reason if details is not None else None
        raise LLMIncompleteError(
            f"openai {model}: status={response.status} reason={reason} "
            f"(max_output_tokens={max_output_tokens}; reasoning tokens count against it)"
        )
    usage: dict[str, Any] = {}
    reported = getattr(response, "usage", None)
    if reported is not None:
        for attr in ("input_tokens", "output_tokens", "total_tokens"):
            value = getattr(reported, attr, None)
            if value is not None:
                usage[attr] = int(value)
        details = getattr(reported, "input_tokens_details", None)
        cached = getattr(details, "cached_tokens", None)
        if cached is not None:
            usage["cached_tokens"] = int(cached)
        out_details = getattr(reported, "output_tokens_details", None)
        reasoning = getattr(out_details, "reasoning_tokens", None)
        if reasoning is not None:
            usage["reasoning_tokens"] = int(reasoning)
    return LLMResponse(
        text=response.output_text or "",
        model=model,
        provider="openai",
        usage=usage,
    )


_INCOMPLETE_FINISH_REASONS = ("length", "content_filter")


def _openai_client(**kwargs: Any) -> Any:
    from openai import OpenAI

    return OpenAI(**kwargs)


def _complete_openai_compatible(
    *,
    model: str,
    system: str,
    user: str,
    max_output_tokens: int,
    json_mode: bool,
    base_url: str,
    reasoning_effort: str | None = None,
) -> LLMResponse:
    # Chat Completions, not the Responses API: it is the surface every compatible host
    # serves. No response_format either; hosts differ in whether they honour it.
    api_key = os.environ.get(OPENAI_COMPATIBLE_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"openai-compatible: set {OPENAI_COMPATIBLE_API_KEY_ENV} for {base_url}"
        )
    client = _openai_client(base_url=base_url, api_key=api_key)
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        max_tokens=max_output_tokens,
        temperature=0.0,
    )
    choices = response.choices or []
    if not choices:
        raise LLMIncompleteError(f"openai-compatible {model}: no choices returned")
    choice = choices[0]
    # Hosts disagree on the name of a normal stop ("stop", "eos"); they agree on these.
    if choice.finish_reason in _INCOMPLETE_FINISH_REASONS:
        raise LLMIncompleteError(
            f"openai-compatible {model}: finish_reason={choice.finish_reason} "
            f"(max_output_tokens={max_output_tokens})"
        )
    usage: dict[str, Any] = {}
    reported = getattr(response, "usage", None)
    if reported is not None:
        for attr in ("prompt_tokens", "completion_tokens", "total_tokens"):
            value = getattr(reported, attr, None)
            if value is not None:
                usage[attr] = int(value)
    return LLMResponse(
        text=choice.message.content or "",
        model=model,
        provider="openai-compatible",
        usage=usage,
        base_url=base_url,
    )


def _completion_for(provider: str) -> Callable[..., LLMResponse]:
    """The provider's call, resolved when it is needed.

    Looked up per call rather than bound in a module-level table, so the module attribute
    stays the single definition — a table built at import time would keep calling the
    original function after the attribute is replaced.
    """
    return {
        "gemini": _complete_gemini,
        "anthropic": _complete_anthropic,
        "openai": _complete_openai,
        "openai-compatible": _complete_openai_compatible,
    }[provider]


def complete(
    *,
    system: str,
    user: str,
    cache_dir: pathlib.Path | str,
    provider: str = DEFAULT_PROVIDER,
    model: str = DEFAULT_MODEL,
    max_output_tokens: int = 8000,
    json_mode: bool = False,
    reasoning_effort: str | None = None,
    base_url: str | None = None,
) -> str:
    """Return the model's text, calling the provider only on a cache miss.

    ``base_url`` applies to ``openai-compatible`` only, and falls back to
    ``OPENAI_COMPATIBLE_BASE_URL``; the credential is read only on a cache miss.

    Raises:
        LLMIncompleteError: the provider cut the answer off or returned nothing; the
            response is not cached.
        ValueError: an unknown provider, or a parameter the provider does not take.
    """
    if provider not in PROVIDERS:
        raise ValueError(f"provider must be one of {PROVIDERS}, got {provider!r}")
    if reasoning_effort is not None and provider not in REASONING_PROVIDERS:
        raise ValueError(
            f"reasoning_effort is supported for {REASONING_PROVIDERS}, not {provider!r}"
        )
    resolved_url = resolve_base_url(provider, base_url)

    directory = pathlib.Path(cache_dir)
    key = cache_key(
        provider=provider,
        model=model,
        system=system,
        user=user,
        json_mode=json_mode,
        reasoning_effort=reasoning_effort,
        base_url=resolved_url,
    )
    cache_file = directory / f"{key}.json"
    if cache_file.exists():
        return json.loads(cache_file.read_text(encoding="utf-8"))["text"]

    request: dict[str, Any] = {
        "model": model,
        "system": system,
        "user": user,
        "max_output_tokens": max_output_tokens,
        "json_mode": json_mode,
        "reasoning_effort": reasoning_effort,
    }
    if resolved_url is not None:
        request["base_url"] = resolved_url
    response = _completion_for(provider)(**request)
    if not response.text.strip():
        raise LLMIncompleteError(f"{provider} {model}: empty response")

    directory.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(
        json.dumps(response.to_jsonable(), ensure_ascii=False), encoding="utf-8"
    )
    return response.text
