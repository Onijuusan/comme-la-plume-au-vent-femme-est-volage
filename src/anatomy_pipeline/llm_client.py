from __future__ import annotations

import base64
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import httpx

from .kim_jong_un import ModelSpec, PipelineConfig

logger = logging.getLogger(__name__)

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"


class PaidExecutionNotAuthorizedError(PermissionError):
    """Raised whenever live paid API calls are attempted without explicit user approval."""


class TransientAPIError(RuntimeError):
    """HTTP 408/429/5xx or network glitch eligible for bounded transient retry."""


class CarbonCapacityError(TransientAPIError):
    """Capacity/rate/overload error from google/gemini-4-carbon eligible for retry then fallback."""


class SchemaRetryExhaustedError(RuntimeError):
    """Raised when response fails strict JSON/schema/truncation validation after allowed retries."""


class SilentTierDowngradeError(RuntimeError):
    """Raised when an upstream router silently switches model/service_tier contrary to policy."""


@dataclass(frozen=True)
class LLMCallResult:
    text: str
    finish_reason: str | None
    model: str
    provider: str
    service_tier: str
    reasoning_effort: str
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    reported_cost_usd: float | None = None
    fallback_used: bool = False
    fallback_reason: str = ""
    attempts_used: int = 1
    response_model: str = ""
    response_provider: str = ""
    response_service_tier: str = ""


def encode_image_data_url(image_path: Path) -> str:
    ext = image_path.suffix.lower()
    mime = "image/jpeg" if ext in {".jpg", ".jpeg"} else "image/png" if ext == ".png" else "image/webp"
    b64 = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_openrouter_payload(
    model: str,
    provider: str,
    provider_pinned: bool,
    service_tier: str,
    reasoning_effort: str,
    messages: list[dict[str, Any]],
    max_tokens: int = 4096,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """Build synchronous OpenRouter chat/completions request payload.

    Explicitly forbids batch endpoints, enforces provider pinning when configured,
    and attaches service_tier & reasoning_effort without silent mutation.
    """
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
        "response_format": {"type": "json_object"},
    }
    if provider_pinned:
        payload["provider"] = {
            "order": [provider],
            "allow_fallbacks": False,
        }
    if service_tier and service_tier != "standard":
        payload["service_tier"] = service_tier
    if reasoning_effort:
        payload["reasoning"] = {"effort": reasoning_effort}
    return payload


class SynchronousLLMClient:
    """Synchronous-only LLM client with strict authorization guard, retries, and Carbon fallback.

    No batch API endpoints exist in this client by design.
    """

    def __init__(
        self,
        cfg: PipelineConfig,
        allow_paid_calls: bool = False,
        api_key: str | None = None,
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.cfg = cfg
        self.allow_paid_calls = allow_paid_calls
        self._api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self._transport = transport  # Used in unit/mock tests without any network traffic
        self._sleep = sleep_fn
        self.fallback_logs: list[dict[str, Any]] = []
        self.call_events: list[dict[str, Any]] = []
        self.chat_url = OPENROUTER_CHAT_URL

    def _assert_live_authorized(self) -> None:
        if self._transport is not None:
            return
        if not self.allow_paid_calls:
            raise PaidExecutionNotAuthorizedError(
                "Paid API execution is NOT authorized. Explicit user approval is required "
                "before running pilot or full annotation."
            )
        if not self._api_key or not self._api_key.strip():
            raise PaidExecutionNotAuthorizedError(
                "OPENROUTER_API_KEY is not set or empty in environment; refusing live API call."
            )

    def _send_once(self, payload: dict[str, Any]) -> dict[str, Any]:
        if "batch" in self.chat_url.lower():
            raise RuntimeError("Batch endpoints are strictly prohibited.")
        if self._transport is not None:
            return self._transport(payload)

        self._assert_live_authorized()
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
            "X-Title": "Anatomy Image Annotation Pipeline",
        }
        try:
            with httpx.Client(timeout=120.0) as client:
                resp = client.post(self.chat_url, headers=headers, json=payload)
        except (httpx.TimeoutException, httpx.NetworkError) as exc:
            if payload.get("model") == "google/gemini-4-carbon":
                raise CarbonCapacityError(f"Carbon network/timeout error: {exc}") from exc
            raise TransientAPIError(f"Network/timeout error: {exc}") from exc

        if resp.status_code in {429, 503, 529}:
            if payload.get("model") == "google/gemini-4-carbon":
                raise CarbonCapacityError(f"Carbon capacity HTTP {resp.status_code}: {resp.text[:300]}")
            raise TransientAPIError(f"Transient HTTP {resp.status_code}: {resp.text[:300]}")
        if resp.status_code in {408, 500, 502, 504}:
            raise TransientAPIError(f"Transient HTTP {resp.status_code}: {resp.text[:300]}")
        if resp.status_code >= 400:
            raise RuntimeError(f"Non-retryable HTTP {resp.status_code}: {resp.text[:400]}")
        try:
            data = resp.json()
        except ValueError as exc:
            raise RuntimeError(f"Malformed JSON response body from API (HTTP {resp.status_code}): {exc}") from exc
        if not isinstance(data, dict):
            raise RuntimeError(f"Expected JSON object from API, got {type(data).__name__}.")
        return data

    @staticmethod
    def _parse_raw_response(
        data: dict[str, Any],
        model: str,
        provider: str,
        service_tier: str,
        reasoning_effort: str,
        provider_pinned: bool = False,
        fallback_used: bool = False,
        fallback_reason: str = "",
        attempts_used: int = 1,
    ) -> LLMCallResult:
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("API response contained no choices.")
        choice = choices[0]
        msg = choice.get("message") or {}
        content = msg.get("content", "")
        if isinstance(content, list):
            content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
        usage = data.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        resp_model = str(data.get("model") or "")
        resp_provider = str(data.get("provider") or "")
        resp_tier = str(data.get("service_tier") or "")

        # Detect silent downgrade from Flex to Standard/Priority
        if service_tier == "flex" and resp_tier and resp_tier.lower() != "flex":
            raise SilentTierDowngradeError(
                f"Silent service_tier change detected for {model}: requested 'flex', "
                f"upstream returned '{resp_tier}'."
            )

        # Detect silent provider substitution when provider is pinned
        if provider_pinned and resp_provider and provider.lower() not in resp_provider.lower():
            raise SilentTierDowngradeError(
                f"Pinned provider mismatch for {model}: required '{provider}', "
                f"upstream returned '{resp_provider}'."
            )

        prompt_tokens = int(usage.get("prompt_tokens", 0))
        completion_tokens = int(usage.get("completion_tokens", 0))
        cached_tokens = int(prompt_details.get("cached_tokens", 0))
        if prompt_tokens < 0 or completion_tokens < 0 or cached_tokens < 0:
            raise RuntimeError(
                f"API returned negative token usage: prompt={prompt_tokens}, "
                f"completion={completion_tokens}, cached={cached_tokens}."
            )

        return LLMCallResult(
            text=str(content),
            finish_reason=choice.get("finish_reason"),
            model=model,
            provider=provider,
            service_tier=service_tier,
            reasoning_effort=reasoning_effort,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            reported_cost_usd=(
                float(usage["cost"]) if usage.get("cost") is not None else None
            ),
            fallback_used=fallback_used,
            fallback_reason=fallback_reason,
            attempts_used=attempts_used,
            response_model=resp_model,
            response_provider=resp_provider,
            response_service_tier=resp_tier,
        )

    def _backoff(self, base: float, attempt_idx: int, cap: float) -> float:
        return min(cap, base * (2 ** attempt_idx))

    def call_with_policy(
        self,
        spec: ModelSpec,
        messages: list[dict[str, Any]],
        max_tokens: int = 4096,
        temperature: float = 0.0,
        allow_fallback: bool = False,
        stage_name: str = "",
    ) -> LLMCallResult:
        """Call a pinned model synchronously enforcing retry & Carbon-only fallback policies."""
        self._assert_live_authorized()

        is_carbon = spec.model == "google/gemini-4-carbon"
        max_transient = self.cfg.retry.transient_max_attempts
        max_carbon_cap = self.cfg.retry.carbon_capacity_max_retries
        attempts = 0
        carbon_cap_retries_used = 0
        transient_attempts_used = 0

        payload = build_openrouter_payload(
            model=spec.model,
            provider=spec.provider,
            provider_pinned=spec.provider_pinned,
            service_tier=spec.service_tier,
            reasoning_effort=spec.reasoning_effort,
            messages=messages,
            max_tokens=max_tokens,
            temperature=temperature,
        )

        while True:
            attempts += 1
            transient_attempts_used += 1
            try:
                raw = self._send_once(payload)
                result = self._parse_raw_response(
                    data=raw,
                    model=spec.model,
                    provider=spec.provider,
                    service_tier=spec.service_tier,
                    reasoning_effort=spec.reasoning_effort,
                    provider_pinned=spec.provider_pinned,
                    attempts_used=attempts,
                )
                self.call_events.append(
                    {
                        "event": "success",
                        "stage": stage_name,
                        "model": spec.model,
                        "service_tier": spec.service_tier,
                        "response_model": result.response_model,
                        "response_service_tier": result.response_service_tier,
                        "attempt": attempts,
                    }
                )
                return result
            except CarbonCapacityError as exc:
                self.call_events.append(
                    {
                        "event": "carbon_capacity_error",
                        "stage": stage_name,
                        "model": spec.model,
                        "service_tier": spec.service_tier,
                        "attempt": attempts,
                        "error": str(exc),
                    }
                )
                if is_carbon and allow_fallback and spec.fallback:
                    if carbon_cap_retries_used < max_carbon_cap:
                        delay = self._backoff(
                            self.cfg.retry.carbon_capacity_base_delay_seconds,
                            carbon_cap_retries_used,
                            self.cfg.retry.carbon_capacity_max_delay_seconds,
                        )
                        carbon_cap_retries_used += 1
                        logger.warning(
                            "Carbon capacity error on stage=%s (retry %d/%d): %s",
                            stage_name,
                            carbon_cap_retries_used,
                            max_carbon_cap,
                            exc,
                        )
                        self._sleep(delay)
                        continue
                    # Exhausted Carbon capacity retries -> explicit logged fallback to Sonnet 5.6
                    fb = spec.fallback
                    reason = f"Carbon capacity error after {carbon_cap_retries_used} retries: {exc}"
                    self.fallback_logs.append(
                        {
                            "stage": stage_name,
                            "primary_model": spec.model,
                            "primary_service_tier": spec.service_tier,
                            "fallback_model": fb["model"],
                            "fallback_provider": fb["provider"],
                            "fallback_service_tier": fb.get("service_tier", "standard"),
                            "reason": reason,
                        }
                    )
                    logger.warning("FALLBACK ENGAGED stage=%s: %s -> %s (%s)", stage_name, spec.model, fb["model"], reason)
                    fb_spec = ModelSpec(**fb)
                    fb_result = self.call_with_policy(
                        spec=fb_spec,
                        messages=messages,
                        max_tokens=max_tokens,
                        temperature=temperature,
                        allow_fallback=False,
                        stage_name=f"{stage_name}:fallback",
                    )
                    return LLMCallResult(
                        text=fb_result.text,
                        finish_reason=fb_result.finish_reason,
                        model=fb_result.model,
                        provider=fb_result.provider,
                        service_tier=fb_result.service_tier,
                        reasoning_effort=fb_result.reasoning_effort,
                        prompt_tokens=fb_result.prompt_tokens,
                        completion_tokens=fb_result.completion_tokens,
                        cached_tokens=fb_result.cached_tokens,
                        reported_cost_usd=fb_result.reported_cost_usd,
                        fallback_used=True,
                        fallback_reason=reason,
                        attempts_used=attempts + fb_result.attempts_used,
                    )
                if transient_attempts_used >= max_transient:
                    raise
                delay = self._backoff(
                    self.cfg.retry.transient_base_delay_seconds,
                    transient_attempts_used - 1,
                    self.cfg.retry.transient_max_delay_seconds,
                )
                self._sleep(delay)
            except TransientAPIError as exc:
                self.call_events.append(
                    {
                        "event": "transient_error",
                        "stage": stage_name,
                        "model": spec.model,
                        "attempt": attempts,
                        "error": str(exc),
                    }
                )
                if transient_attempts_used >= max_transient:
                    raise
                delay = self._backoff(
                    self.cfg.retry.transient_base_delay_seconds,
                    transient_attempts_used - 1,
                    self.cfg.retry.transient_max_delay_seconds,
                )
                self._sleep(delay)
