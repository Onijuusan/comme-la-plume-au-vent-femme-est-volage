from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from anatomy_pipeline.atlas_index import AtlasIndex
from anatomy_pipeline.budget import BudgetGuard
from anatomy_pipeline.pokeball import AtomicCache
from anatomy_pipeline.see_you_again import CheckpointStore
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.icbm import (
    CarbonCoordinateAdapter,
    ClaudeCoordinateAdapter,
    CoordinateAdapterError,
    CropTransform,
    ResizeTransform,
)
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import discover_source_images
from anatomy_pipeline.llm_client import SynchronousLLMClient, build_openrouter_payload
from anatomy_pipeline import load_paimon

PipelineRunner = load_paimon().PipelineRunner


def test_resize_transform_applied_authoritatively_for_both_adapters():
    carbon = CarbonCoordinateAdapter(verified=True)
    claude = ClaudeCoordinateAdapter(verified=True)
    rt = ResizeTransform(sent_width=500, sent_height=400, original_width=1000, original_height=800)

    # Regression: previously returned (250, 200) silently when crop=None!
    assert carbon.to_original_pixels("google/gemini-4-carbon", 250, 200, 500, 400, 1000, 800, resize=rt) == (500, 400)
    assert claude.to_original_pixels("anthropic/claude-opus-5.6", 250, 200, 500, 400, 1000, 800, resize=rt) == (500, 400)

    # Combined resize + crop mapping
    ct = CropTransform(
        crop_id="c1", offset_x=100, offset_y=120, crop_width=400, crop_height=400,
        original_width=1000, original_height=800, cluster_point_count=3,
    )
    rt_crop = ResizeTransform(sent_width=200, sent_height=200, original_width=400, original_height=400)
    assert carbon.to_original_pixels("google/gemini-4-carbon", 100, 100, 200, 200, 1000, 800, resize=rt_crop, crop=ct) == (300, 320)

    # Mismatched resize target MUST be rejected
    bad_rt = ResizeTransform(sent_width=200, sent_height=200, original_width=999, original_height=999)
    with pytest.raises(CoordinateAdapterError, match="does not match expected space"):
        carbon.to_original_pixels("google/gemini-4-carbon", 100, 100, 200, 200, 1000, 800, resize=bad_rt)


def test_adapters_reject_non_finite_coordinates_directly():
    carbon = CarbonCoordinateAdapter(verified=True)
    for bad_val in (math.nan, math.inf, -math.inf):
        with pytest.raises(CoordinateAdapterError, match="Non-finite"):
            carbon.to_original_pixels("google/gemini-4-carbon", bad_val, 100.0, 1000, 800, 1000, 800)
        with pytest.raises(CoordinateAdapterError, match="Non-finite"):
            carbon.to_original_pixels("google/gemini-4-carbon", 100.0, bad_val, 1000, 800, 1000, 800)


def test_openrouter_payload_contract_and_pinning():
    cfg = load_config()
    a1 = cfg.models["A1_reference_review"]
    p_a1 = build_openrouter_payload(
        a1.model, a1.provider, a1.provider_pinned, a1.service_tier, a1.reasoning_effort,
        [{"role": "user", "content": "test"}],
    )
    assert p_a1["provider"] == {"order": ["Anthropic"], "allow_fallbacks": False}
    assert p_a1["stream"] is False
    assert p_a1["reasoning"] == {"effort": "medium"}
    assert "batch" not in json.dumps(p_a1).lower()

    draw = cfg.models["draw"]
    p_b = build_openrouter_payload(
        draw.model, draw.provider, draw.provider_pinned, draw.service_tier, draw.reasoning_effort,
        [{"role": "user", "content": "test"}],
    )
    assert p_b["model"] == "google/gemini-4-carbon"
    assert p_b["service_tier"] == "flex"
    assert p_b["reasoning"] == {"effort": "medium"}


def test_runner_skips_stage_c_when_no_issue_recommends_repair(tmp_path: Path):
    cfg = load_config()
    img = next(r for r in discover_source_images(cfg) if r.relative_path == "Chi trên/Khop02.jpg")
    atlas = AtlasIndex(cfg.atlas_index_dir)
    cache = AtomicCache(tmp_path / "cache")
    cp = CheckpointStore(tmp_path / "cp" / "state.json")
    budget = BudgetGuard(cfg.budget, cfg.pricing)
    adapters = {
        "google/gemini-4-carbon": CarbonCoordinateAdapter(verified=True),
        "anthropic/claude-opus-5.6": ClaudeCoordinateAdapter(verified=True),
    }

    def transport(payload):
        text = payload["messages"][0]["content"][0]["text"]
        if "reference reviewer" in text:
            body = {
                "relative_path": img.relative_path,
                "anatomical_region": "Shoulder",
                "view_description": "Anterior",
                "references": [
                    {"pdf_filename": "GP - Atlas tiếng Anh.pdf", "pdf_sha256": "E" * 64, "page_number": 602, "role": "primary_anatomical_reference"}
                ],
            }
        elif "Generate bilingual" in text:
            body = {
                "relative_path": img.relative_path,
                "image_width": img.width,
                "image_height": img.height,
                "coordinate_space": "original_image_pixels",
                "normalized_coordinates": False,
                "labels": [
                    {
                        "index": i, "vietnamese_label": f"Cơ {i}", "latin_label": f"M. {i}",
                        "raw_x": 200.0 + i * 25.0, "raw_y": 100.0 + i * 45.0,
                        "side_preference": "left" if i <= 8 else "right", "confidence": 0.9,
                        "uncertain": False, "uncertainty_reason": "",
                        "reference_pdf_filename": "GP - Atlas tiếng Anh.pdf", "reference_page_number": 602,
                    }
                    for i in range(1, 16)
                ],
            }
        elif "independent anatomy QA reviewer" in text:
            body = {
                "relative_path": img.relative_path,
                "overall_status": "needs_repair",
                "anatomical_plausibility_ok": True,
                "label_consistency_ok": True,
                "coordinate_validity_ok": True,
                "issues": [
                    {
                        "label_index": 1, "issue_type": "label_ambiguity", "severity": "low",
                        "description": "Note only, do not move dot.", "recommend_repair": False,
                    }
                ],
                "summary": "No coordinate repair requested.",
            }
        else:
            raise AssertionError("Stage C MUST NOT be invoked when recommend_repair=False!")
        return {
            "model": payload["model"],
            "service_tier": payload.get("service_tier", "standard"),
            "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 100},
        }

    client = SynchronousLLMClient(cfg, transport=transport, sleep_fn=lambda _: None)
    runner = PipelineRunner(
        cfg, atlas, client, cache, cp, budget, adapters=adapters,
        output_dir=tmp_path / "out", temp_dir=tmp_path / "tmp_red",
    )
    rlog = runner.run_single_image(img, search_terms="shoulder joint", vi_search_terms="khớp vai")
    assert rlog.stage_statuses["C"] == "skipped"
    assert rlog.repair_rounds_used == 0


def test_vietnamese_diacritic_precision_behavior():
    cfg = load_config()
    idx = AtlasIndex(cfg.atlas_index_dir)
    accented = idx.search("cơ vai", limit=3, classification_filter="atlas_netter_vi_5th_2007")
    unaccented = idx.search("co vai", limit=3, classification_filter="atlas_netter_vi_5th_2007")
    assert any(h["page_number"] == 429 for h in accented)
    assert unaccented == []  # Deliberate precision: 'cơ' != 'cổ' != 'có'
