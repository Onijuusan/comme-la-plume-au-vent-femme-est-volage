from __future__ import annotations

import pytest

from anatomy_pipeline.icbm import (
    CarbonCoordinateAdapter,
    ClaudeCoordinateAdapter,
    CoordinateAdapterError,
    build_dense_cluster_crops,
    create_adapter_for_model,
    evaluate_calibration,
    generate_calibration_image,
)
from anatomy_pipeline.gordon_ramsay import CalibrationPoint, CalibrationResponse


def _make_cal_response(targets: dict[str, tuple[int, int]], w: int, h: int, offset: float = 0.0):
    return CalibrationResponse(
        image_width=w,
        image_height=h,
        coordinate_space="original_image_pixels",
        points=[
            CalibrationPoint(position_name=k, raw_x=v[0] + offset, raw_y=v[1] - offset)
            for k, v in targets.items()
        ],
    )


def test_independent_carbon_and_claude_5_point_calibration():
    img, targets = generate_calibration_image(width=1000, height=800, margin=80)
    assert img.size == (1000, 800)

    carbon = CarbonCoordinateAdapter(verified=False)
    claude = ClaudeCoordinateAdapter(verified=False)

    # Unverified adapter MUST be rejected
    with pytest.raises(CoordinateAdapterError, match="NOT passed 5-point calibration"):
        carbon.to_original_pixels("google/gemini-4-carbon", 500, 400, 1000, 800, 1000, 800)

    # Independent calibration for Carbon (passes within 12px tolerance)
    rec_c = evaluate_calibration(
        carbon, "google/gemini-4-carbon", _make_cal_response(targets, 1000, 800, offset=3.0), targets, 1000, 800, 12.0
    )
    assert rec_c.verified is True
    assert carbon.is_verified is True

    # Claude must remain unverified until calibrated separately!
    assert claude.is_verified is False
    with pytest.raises(CoordinateAdapterError, match="NOT passed 5-point calibration"):
        claude.to_original_pixels("anthropic/claude-opus-5.6", 500, 400, 1000, 800, 1000, 800)

    # Failed calibration (>12px) MUST NOT verify adapter
    rec_fail = evaluate_calibration(
        claude, "anthropic/claude-opus-5.6", _make_cal_response(targets, 1000, 800, offset=20.0), targets, 1000, 800, 12.0
    )
    assert rec_fail.verified is False
    assert claude.is_verified is False

    # Passing Claude calibration independently
    rec_cl = evaluate_calibration(
        claude, "anthropic/claude-opus-5.6", _make_cal_response(targets, 1000, 800, offset=2.0), targets, 1000, 800, 12.0
    )
    assert rec_cl.verified is True
    assert claude.is_verified is True

    # Exact pixel roundtrip check
    assert carbon.to_original_pixels("google/gemini-4-carbon", 500, 400, 1000, 800, 1000, 800) == (500, 400)
    assert claude.to_original_pixels("anthropic/claude-opus-5.6", 80, 720, 1000, 800, 1000, 800) == (80, 720)


def test_forbid_cross_model_adapter_reuse():
    carbon = CarbonCoordinateAdapter(verified=True)
    claude = ClaudeCoordinateAdapter(verified=True)

    with pytest.raises(CoordinateAdapterError, match="MUST NOT be used for model"):
        carbon.to_original_pixels("anthropic/claude-opus-5.6", 100, 100, 1000, 800, 1000, 800)

    with pytest.raises(CoordinateAdapterError, match="MUST NOT be used for model"):
        claude.to_original_pixels("google/gemini-4-carbon", 100, 100, 1000, 800, 1000, 800)

    with pytest.raises(CoordinateAdapterError, match="QA models"):
        create_adapter_for_model("openai/gpt-6.2-sol")


def test_dense_cluster_crop_policy_and_coordinate_mapping():
    # 4 distinct dense clusters + 1 isolated point -> must return AT MOST 3 clusters, never 1-label crop
    pts = [
        (100, 100), (130, 110), (115, 140), (125, 125),  # cluster A (4)
        (800, 120), (820, 140), (810, 150),              # cluster B (3)
        (200, 650), (220, 660), (210, 680),              # cluster C (3)
        (800, 650), (820, 660), (830, 680),              # cluster D (3)
        (500, 400),                                      # isolated (1) -> ignored
    ]
    crops = build_dense_cluster_crops(pts, image_width=1000, image_height=800, max_clusters=3)
    assert len(crops) == 3
    assert all(c.cluster_point_count >= 3 for c in crops)

    # Verify crop-to-original mapping via Carbon adapter
    c0 = crops[0]
    carbon = CarbonCoordinateAdapter(verified=True)
    ox, oy = carbon.to_original_pixels(
        "google/gemini-4-carbon",
        raw_x=100.0,
        raw_y=120.0,
        reported_width=c0.crop_width,
        reported_height=c0.crop_height,
        original_width=1000,
        original_height=800,
        crop=c0,
    )
    assert (ox, oy) == (c0.offset_x + 100, c0.offset_y + 120)

    with pytest.raises(ValueError, match="more than 3"):
        build_dense_cluster_crops(pts, 1000, 800, max_clusters=4)
