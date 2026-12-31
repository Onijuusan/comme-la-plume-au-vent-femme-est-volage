from __future__ import annotations

from typing import Any

from .budget import BudgetGuard
from .kim_jong_un import PipelineConfig


def estimate_run_cost(
    cfg: PipelineConfig,
    image_count: int,
    include_calibration: bool = True,
) -> dict[str, Any]:
    """Compute transparent pre-run USD cost estimate (low / expected / high) before paid calls.

    Assumes synchronous single-image execution (no batch API discounts).
    Rates come strictly from config/spec.yaml (OpenRouter Dec 2026 rates + 5.5% fee).
    """
    guard = BudgetGuard(config=cfg.budget, pricing=cfg.pricing)
    fee = cfg.budget.openrouter_fee_rate

    # Token profiles per image (input includes image vision tokens + prompt + atlas context;
    # output includes reasoning tokens + strict JSON response).
    scenarios = {
        "low_flex_no_repair": {
            "A1_in": 2600, "A1_out": 700,
            "B_in": 3200, "B_out": 1400, "B_tier": "flex", "B_fallback_prob": 0.0,
            "QA_in": 3200, "QA_out": 600,
            "C_in": 3600, "C_out": 900, "C_prob": 0.15,
        },
        "expected_flex": {
            "A1_in": 3500, "A1_out": 1100,
            "B_in": 4500, "B_out": 2400, "B_tier": "flex", "B_fallback_prob": 0.10,
            "QA_in": 4200, "QA_out": 900,
            "C_in": 4800, "C_out": 1400, "C_prob": 0.35,
        },
        "high_conservative": {
            "A1_in": 5000, "A1_out": 1600,
            "B_in": 6000, "B_out": 3600, "B_tier": "standard", "B_fallback_prob": 0.20,
            "QA_in": 5500, "QA_out": 1300,
            "C_in": 6500, "C_out": 2000, "C_prob": 0.65,
        },
    }

    a1_spec = cfg.models["A1_reference_review"]
    b_spec = cfg.models["draw"]
    qa_spec = cfg.models["QA"]
    c_spec = cfg.models["position_repair"]
    fb_model = (b_spec.fallback or {}).get("model", "anthropic/claude-sonnet-5.6")
    fb_tier = (b_spec.fallback or {}).get("service_tier", "standard")

    # One-time 5-point coordinate calibration (Carbon + Claude Opus 5.6 separately)
    cal_cost = 0.0
    if include_calibration:
        cal_cost = round(
            guard.estimate_call_cost(b_spec.model, b_spec.service_tier, 1500, 400)
            + guard.estimate_call_cost(c_spec.model, c_spec.service_tier, 1500, 400),
            6,
        )

    out_scenarios: dict[str, Any] = {}
    for name, p in scenarios.items():
        c_a1 = guard.estimate_call_cost(a1_spec.model, a1_spec.service_tier, p["A1_in"], p["A1_out"])
        c_b_primary = guard.estimate_call_cost(b_spec.model, p["B_tier"], p["B_in"], p["B_out"])
        c_b_fb = guard.estimate_call_cost(fb_model, fb_tier, p["B_in"], p["B_out"])
        c_b = c_b_primary + p["B_fallback_prob"] * c_b_fb
        c_qa = guard.estimate_call_cost(qa_spec.model, qa_spec.service_tier, p["QA_in"], p["QA_out"])
        c_c = p["C_prob"] * guard.estimate_call_cost(c_spec.model, c_spec.service_tier, p["C_in"], p["C_out"])

        per_image = round(c_a1 + c_b + c_qa + c_c, 6)
        subtotal = round(per_image * image_count + cal_cost, 4)
        out_scenarios[name] = {
            "per_image_breakdown_usd": {
                "A1_reference_review": round(c_a1, 5),
                "B_draw_incl_fallback_risk": round(c_b, 5),
                "B_check_QA": round(c_qa, 5),
                "C_position_repair_weighted": round(c_c, 5),
                "per_image_total": round(per_image, 5),
            },
            "calibration_one_time_usd": round(cal_cost, 4),
            "projected_total_usd": subtotal,
            "exceeds_target_5_usd": subtotal > cfg.budget.target_budget,
            "exceeds_hard_cap_10_usd": subtotal > cfg.budget.hard_cap,
        }

    return {
        "image_count": image_count,
        "execution_mode": "synchronous (no batch API)",
        "openrouter_fee_rate": fee,
        "budget_guard": {
            "target_budget_usd": cfg.budget.target_budget,
            "reserve_budget_usd": cfg.budget.reserve_budget,
            "warning_at_usd": cfg.budget.warning_at,
            "hard_cap_usd": cfg.budget.hard_cap,
        },
        "models": {
            "A1": f"{a1_spec.model} ({a1_spec.provider}, pinned={a1_spec.provider_pinned}, tier={a1_spec.service_tier})",
            "B": f"{b_spec.model} (tier={b_spec.service_tier}, reasoning={b_spec.reasoning_effort})",
            "B_fallback": f"{fb_model} (tier={fb_tier})",
            "B_check_QA": f"{qa_spec.model} (tier={qa_spec.service_tier})",
            "C_repair": f"{c_spec.model} ({c_spec.provider}, pinned={c_spec.provider_pinned}, max_rounds={c_spec.max_rounds})",
        },
        "scenarios": out_scenarios,
    }
