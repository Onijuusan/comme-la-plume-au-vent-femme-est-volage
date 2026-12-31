from __future__ import annotations

import json
from pathlib import Path

import pytest

from anatomy_pipeline.budget import BudgetGuard
from anatomy_pipeline.calibration_service import run_model_5point_calibration
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.icbm import calibration_report_path
from anatomy_pipeline.llm_client import PaidExecutionNotAuthorizedError, SynchronousLLMClient
from anatomy_pipeline.gordon_ramsay import ValidationErrorDetail
from anatomy_pipeline.match_found import DEFAULT_PILOT_RELATIVE_PATHS


def test_whitespace_api_key_rejected_without_leaking():
    cfg = load_config()
    client = SynchronousLLMClient(cfg, allow_paid_calls=True, api_key="   \t\n  ")
    with pytest.raises(PaidExecutionNotAuthorizedError, match="not set or empty"):
        client.call_with_policy(cfg.models["A1_reference_review"], [{"role": "user", "content": "hi"}])


def test_negative_token_usage_rejected():
    cfg = load_config()

    def bad_usage(payload):
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": -5, "completion_tokens": 10},
        }

    client = SynchronousLLMClient(cfg, transport=bad_usage, sleep_fn=lambda _: None)
    with pytest.raises(RuntimeError, match="negative token usage"):
        client.call_with_policy(cfg.models["QA"], [{"role": "user", "content": "hi"}])


def test_malformed_calibration_response_records_spend_and_writes_no_report(tmp_path: Path):
    cfg = load_config()
    budget = BudgetGuard(cfg.budget, cfg.pricing, ledger_path=tmp_path / "cal_ledger.jsonl")

    def broken_cal(payload):
        return {
            "model": payload["model"],
            "service_tier": payload.get("service_tier", "standard"),
            "choices": [{"message": {"content": "{NOT_JSON"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1000, "completion_tokens": 100, "cost": 0.015},
        }

    client = SynchronousLLMClient(cfg, transport=broken_cal, sleep_fn=lambda _: None)
    with pytest.raises(ValidationErrorDetail, match="Invalid JSON"):
        run_model_5point_calibration(cfg, client, budget, "google/gemini-4-carbon", save_dir=tmp_path)

    # Spend MUST be preserved even when calibration failed, and NO valid-looking report written!
    assert budget.spent_usd == pytest.approx(0.015)
    assert BudgetGuard.read_ledger_total(tmp_path / "cal_ledger.jsonl") == pytest.approx(0.015)
    assert not calibration_report_path(tmp_path, "google/gemini-4-carbon").exists()


def test_default_pilot_images_all_exist_on_disk():
    cfg = load_config()
    expected = (
        "Chi trên/Khop02.jpg",
        "Chi dưới/Khop02.jpg",
        "Đầu mặt cổ/Khop02.jpg",
        "Chi trên/Canhtay05.jpg",
        "Đầu mặt cổ/Mat11.jpg",
    )
    assert DEFAULT_PILOT_RELATIVE_PATHS == expected
    for rel in expected:
        assert (cfg.root / rel).is_file(), f"Missing pilot image: {rel}"
