from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from anatomy_pipeline.budget import BudgetGuard
from anatomy_pipeline.pokeball import AtomicCache
from anatomy_pipeline.blitzkrieg import DEFAULT_CALIBRATION_MODELS, _run_preflight
from anatomy_pipeline.kim_jong_un import ModelSpec, load_config
from anatomy_pipeline.icbm import (
    CarbonCoordinateAdapter,
    ClaudeCoordinateAdapter,
    CoordinateAdapterError,
    calibration_report_path,
    create_adapter_for_model,
    evaluate_calibration,
    save_calibration_report,
)
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import discover_source_images
from anatomy_pipeline.llm_client import CarbonCapacityError, SynchronousLLMClient
from anatomy_pipeline.renderer import render_red_dot_verification
from anatomy_pipeline.gordon_ramsay import (
    CalibrationPoint,
    CalibrationResponse,
    CanonicalLabel,
    PdfReference,
    ReferenceReviewResponse,
)
from anatomy_pipeline.stages import _make_cache_key, run_stage_b


def test_fallback_response_not_stored_under_carbon_key_and_carbon_recovery_runs_fresh(tmp_path: Path):
    cfg = load_config()
    img = next(r for r in discover_source_images(cfg) if r.relative_path == "Chi trên/Khop02.jpg")
    img_path = cfg.root / img.relative_path
    ref = ReferenceReviewResponse(
        relative_path=img.relative_path,
        anatomical_region="Shoulder",
        view_description="Anterior",
        references=[
            PdfReference(
                pdf_filename="GP - Atlas tiếng Anh.pdf",
                pdf_sha256="E" * 64,
                page_number=602,
                role="primary_anatomical_reference",
            )
        ],
    )

    carbon_down = {"flag": True}
    calls: list[str] = []

    def transport(payload):
        calls.append(payload["model"])
        if payload["model"] == "google/gemini-4-carbon" and carbon_down["flag"]:
            raise CarbonCapacityError("503 overloaded")
        body = {
            "relative_path": img.relative_path,
            "image_width": img.width,
            "image_height": img.height,
            "coordinate_space": "original_image_pixels",
            "normalized_coordinates": False,
            "labels": [
                {
                    "index": i,
                    "vietnamese_label": f"Nhãn {i}",
                    "latin_label": f"Label {i}",
                    "raw_x": 200.0 + i * 20.0,
                    "raw_y": 150.0 + i * 30.0,
                    "side_preference": "auto",
                    "confidence": 0.9,
                    "uncertain": False,
                    "uncertainty_reason": "",
                    "reference_pdf_filename": "GP - Atlas tiếng Anh.pdf",
                    "reference_page_number": 602,
                }
                for i in range(1, 16)
            ],
        }
        return {
            "model": payload["model"],
            "provider": "Anthropic" if "anthropic" in payload["model"] else "Google",
            "service_tier": payload.get("service_tier", "standard"),
            "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 100},
        }

    cache = AtomicCache(tmp_path / "cache")
    budget = BudgetGuard(cfg.budget, cfg.pricing)
    client = SynchronousLLMClient(cfg, transport=transport, sleep_fn=lambda _: None)
    adapters = {
        "google/gemini-4-carbon": CarbonCoordinateAdapter(verified=True),
        "anthropic/claude-opus-5.6": ClaudeCoordinateAdapter(verified=True),
        "anthropic/claude-sonnet-5.6": ClaudeCoordinateAdapter(verified=True),
    }

    # Call 1: Carbon fails capacity -> fallback to Sonnet
    _, _, prov1, adapter1 = run_stage_b(cfg, img, img_path, ref, "R" * 64, client, cache, budget, adapters)
    assert prov1.fallback_used is True
    assert prov1.model == "anthropic/claude-sonnet-5.6"
    assert adapter1 == "claude"

    # Carbon's cache key MUST remain EMPTY (not polluted by Sonnet fallback)
    carbon_ck = _make_cache_key(cfg, img, cfg.models["draw"], ref_sha256="R" * 64)
    assert cache.get("B", carbon_ck) is None

    # Sonnet's OWN cache key MUST contain the fallback entry with exact identity
    fb_spec = ModelSpec(**cfg.models["draw"].fallback)
    sonnet_ck = _make_cache_key(cfg, img, fb_spec, ref_sha256="R" * 64)
    sonnet_entry = cache.get("B", sonnet_ck)
    assert sonnet_entry is not None
    assert sonnet_entry["model_id"] == "anthropic/claude-sonnet-5.6"
    assert sonnet_entry["adapter_name"] == "claude"
    assert sonnet_entry["provenance"]["fallback_used"] is True

    # Call 2: Carbon recovers -> fresh Carbon request runs and populates Carbon's own key!
    carbon_down["flag"] = False
    _, _, prov2, adapter2 = run_stage_b(cfg, img, img_path, ref, "R" * 64, client, cache, budget, adapters)
    assert prov2.fallback_used is False
    assert prov2.model == "google/gemini-4-carbon"
    assert adapter2 == "carbon"
    assert cache.get("B", carbon_ck) is not None
    assert cache.get("B", carbon_ck)["model_id"] == "google/gemini-4-carbon"


def test_red_dot_dense_edge_and_small_image_preserves_coordinates():
    cfg = load_config()
    # Small image with corners, closely spaced cluster, and sequential ordering
    src = cfg.root / "Đầu mặt cổ" / "Mui04.jpg"
    before = src.read_bytes()
    with Image.open(src) as im:
        w, h = im.size

    labels = [
        CanonicalLabel(index=1, vietnamese_label="A", latin_label="A", x=0, y=0, confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1),
        CanonicalLabel(index=2, vietnamese_label="B", latin_label="B", x=w - 1, y=0, confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1),
        CanonicalLabel(index=3, vietnamese_label="C", latin_label="C", x=0, y=h - 1, confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1),
        CanonicalLabel(index=4, vietnamese_label="D", latin_label="D", x=w - 1, y=h - 1, confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1),
    ]
    # Tightly clustered points (10px apart) — must NOT alter original coordinates
    for k in range(5, 11):
        labels.append(
            CanonicalLabel(
                index=k, vietnamese_label=f"S{k}", latin_label=f"S{k}",
                x=w // 2 + (k - 7) * 10, y=h // 2 + (k - 7) * 10,
                confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1,
            )
        )
    orig_coords = [(l.index, l.x, l.y) for l in labels]

    out = cfg.test_artifacts_dir / "sample_red_dot_dense_edge_Mui04.jpg"
    render_red_dot_verification(src, labels, out, badge_bold_fonts=cfg.badge_font_bold_candidates)
    assert out.is_file()
    with Image.open(out) as rd:
        assert rd.size == (w, h)
        assert rd.format == "JPEG"

    # Coordinates and ordering MUST be completely unchanged
    assert [(l.index, l.x, l.y) for l in labels] == orig_coords
    assert src.read_bytes() == before


def test_default_calibration_models_all_three_and_missing_sonnet_blocks_preflight(tmp_path: Path, monkeypatch):
    cfg = load_config()
    expected = (
        "google/gemini-4-carbon",
        "anthropic/claude-opus-5.6",
        "anthropic/claude-sonnet-5.6",
    )
    assert DEFAULT_CALIBRATION_MODELS == expected
    for mid in DEFAULT_CALIBRATION_MODELS:
        ad = create_adapter_for_model(mid, cfg.coordinate_adapter_version, verified=False)
        ad.assert_model_allowed(mid)

    # Simulate Carbon + Opus verified, Sonnet MISSING -> preflight MUST fail closed!
    monkeypatch.setenv("OPENROUTER_API_KEY", "dummy-offline-test-key-never-sent")
    cfg.calibration_dir = tmp_path / "cal"
    cfg.checkpoint_dir = tmp_path / "cp"
    targets = {"top_left": (80, 80), "top_right": (920, 80), "bottom_left": (80, 720), "bottom_right": (920, 720), "center": (500, 400)}
    cal_resp = CalibrationResponse(
        image_width=1000, image_height=800, coordinate_space="original_image_pixels",
        points=[CalibrationPoint(position_name=k, raw_x=v[0], raw_y=v[1]) for k, v in targets.items()],
    )
    for mid in ("google/gemini-4-carbon", "anthropic/claude-opus-5.6"):
        ad = create_adapter_for_model(mid, cfg.coordinate_adapter_version, verified=False)
        rec = evaluate_calibration(ad, mid, cal_resp, targets, 1000, 800, cfg.calibration_tolerance_px)
        save_calibration_report(rec, calibration_report_path(cfg.calibration_dir, mid))

    preflight = _run_preflight(cfg, mode="pilot")
    assert preflight["ready_for_live"] is False
    assert any("claude-sonnet-5.6" in b for b in preflight["blockers_for_live_execution"])
