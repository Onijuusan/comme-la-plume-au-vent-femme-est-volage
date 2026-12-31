from __future__ import annotations

import pytest

from anatomy_pipeline.budget import BudgetExceededError, BudgetGuard
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.llm_client import (
    CarbonCapacityError,
    PaidExecutionNotAuthorizedError,
    SynchronousLLMClient,
    TransientAPIError,
)
from anatomy_pipeline.stages import stage_a2_disabled


def test_budget_guard_warning_and_hard_cap():
    cfg = load_config()
    guard = BudgetGuard(config=cfg.budget, pricing=cfg.pricing)
    assert guard.config.target_budget == 5.0
    assert guard.config.hard_cap == 10.0

    guard.record("Chi trên/Bantay01.jpg", "A1", "anthropic/claude-opus-5.6", "standard", 1000, 1000, cost_usd=4.5)
    guard.check_projected(0.6, label="next")
    assert any("warning" in w.lower() for w in guard.warnings)

    with pytest.raises(BudgetExceededError):
        guard.check_projected(6.0, label="over_cap")


def test_paid_execution_hard_gate_and_stage_a2_disabled():
    cfg = load_config()
    client = SynchronousLLMClient(cfg, allow_paid_calls=False)
    with pytest.raises(PaidExecutionNotAuthorizedError):
        client.call_with_policy(
            cfg.models["A1_reference_review"],
            messages=[{"role": "user", "content": "hi"}],
        )
    with pytest.raises(RuntimeError, match="Stage A2"):
        stage_a2_disabled()
    assert cfg.batch_api is False
    assert cfg.a2_enabled is False


def test_carbon_capacity_retries_then_logged_sonnet_fallback():
    cfg = load_config()
    calls: list[str] = []
    sleeps: list[float] = []

    def fake_transport(payload):
        calls.append(payload["model"])
        if payload["model"] == "google/gemini-4-carbon":
            assert payload["service_tier"] == "flex"
            assert payload["reasoning"]["effort"] == "medium"
            raise CarbonCapacityError("503 overloaded")
        # Fallback call MUST be pinned to Anthropic
        assert payload["provider"] == {"order": ["Anthropic"], "allow_fallbacks": False}
        return {
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    client = SynchronousLLMClient(cfg, transport=fake_transport, sleep_fn=sleeps.append)
    res = client.call_with_policy(
        cfg.models["draw"],
        messages=[{"role": "user", "content": "test"}],
        allow_fallback=True,
        stage_name="B",
    )
    # 1 initial + 2 capacity retries on Carbon, then 1 fallback on Sonnet 5.6
    assert calls == [
        "google/gemini-4-carbon",
        "google/gemini-4-carbon",
        "google/gemini-4-carbon",
        "anthropic/claude-sonnet-5.6",
    ]
    assert len(sleeps) == 2
    assert res.fallback_used is True
    assert res.model == "anthropic/claude-sonnet-5.6"
    assert len(client.fallback_logs) == 1


def test_transient_retry_bounded_to_3_attempts():
    cfg = load_config()
    count = 0

    def always_fail(payload):
        nonlocal count
        count += 1
        raise TransientAPIError("500 internal")

    client = SynchronousLLMClient(cfg, transport=always_fail, sleep_fn=lambda _: None)
    with pytest.raises(TransientAPIError):
        client.call_with_policy(cfg.models["QA"], messages=[{"role": "user", "content": "test"}])
    assert count == 3
