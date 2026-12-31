from __future__ import annotations

from pathlib import Path
from typing import Any

from .budget import BudgetGuard
from .kim_jong_un import PipelineConfig
from .icbm import (
    CalibrationRecord,
    build_calibration_prompt,
    calibration_report_path,
    create_adapter_for_model,
    evaluate_calibration,
    generate_calibration_image,
    save_calibration_report,
)
from .llm_client import SynchronousLLMClient, encode_image_data_url
from .gordon_ramsay import CalibrationResponse, parse_strict_response


def run_model_5point_calibration(
    cfg: PipelineConfig,
    client: SynchronousLLMClient,
    budget: BudgetGuard,
    model_id: str,
    width: int = 1000,
    height: int = 800,
    margin: int = 80,
    save_dir: Path | None = None,
) -> CalibrationRecord:
    """Run independent 5-point calibration for a single model and persist its JSON report.

    Strictly gated by SynchronousLLMClient's authorization guard in live mode.
    Fully testable offline with a mock transport.
    """
    adapter = create_adapter_for_model(
        model_id, adapter_version=cfg.coordinate_adapter_version, verified=False
    )

    # Resolve model spec matching model_id (draw, fallback, or position_repair)
    target_spec = None
    for spec in cfg.models.values():
        if spec.model == model_id:
            target_spec = spec
            break
        if spec.fallback and spec.fallback.get("model") == model_id:
            from .kim_jong_un import ModelSpec

            target_spec = ModelSpec(**spec.fallback)
            break
    if target_spec is None:
        raise ValueError(f"No configured ModelSpec found for calibration target '{model_id}'.")

    cal_dir = save_dir or cfg.calibration_dir
    cal_dir.mkdir(parents=True, exist_ok=True)
    cal_img, targets = generate_calibration_image(width=width, height=height, margin=margin)
    cal_img_path = cal_dir / f"calibration_target_{width}x{height}.png"
    cal_img.save(str(cal_img_path), format="PNG")

    est_cost = budget.estimate_call_cost(target_spec.model, target_spec.service_tier, 1500, 400)
    budget.check_projected(est_cost, label=f"calibration:{model_id}")

    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": build_calibration_prompt(width, height)},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(cal_img_path)}},
            ],
        }
    ]
    res = client.call_with_policy(
        spec=target_spec,
        messages=messages,
        max_tokens=1024,
        temperature=0.0,
        allow_fallback=False,
        stage_name=f"calibrate:{model_id}",
    )
    budget.record(
        relative_path=f"_calibration/{model_id}",
        stage="calibrate",
        model=res.model,
        service_tier=res.service_tier,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        cached_tokens=res.cached_tokens,
        cost_usd=res.reported_cost_usd,
    )

    parsed = parse_strict_response(res.text, CalibrationResponse, res.finish_reason)
    assert isinstance(parsed, CalibrationResponse)
    record = evaluate_calibration(
        adapter=adapter,
        model_id=model_id,
        response=parsed,
        expected_targets=targets,
        image_width=width,
        image_height=height,
        tolerance_px=cfg.calibration_tolerance_px,
    )
    save_calibration_report(record, calibration_report_path(cal_dir, model_id))
    return record
