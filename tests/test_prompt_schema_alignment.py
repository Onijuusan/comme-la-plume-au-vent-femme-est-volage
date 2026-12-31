from __future__ import annotations

import json
from pathlib import Path

import pytest

from anatomy_pipeline.atlas_index import AtlasIndex
from anatomy_pipeline.budget import BudgetGuard
from anatomy_pipeline.pokeball import AtomicCache
from anatomy_pipeline.see_you_again import CheckpointStore
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.icbm import CarbonCoordinateAdapter, ClaudeCoordinateAdapter
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import discover_source_images
from anatomy_pipeline.llm_client import SynchronousLLMClient
from anatomy_pipeline import load_paimon

PipelineRunner = load_paimon().PipelineRunner
from anatomy_pipeline.gordon_ramsay import (
    RepairResponse,
    StageBResponse,
    ValidationErrorDetail,
    parse_strict_response,
)


def test_nullable_reason_fields_accepted_when_certain_rejected_when_uncertain():
    payload = {
        "relative_path": "Chi trên/Khop02.jpg",
        "image_width": 1000,
        "image_height": 800,
        "coordinate_space": "original_image_pixels",
        "normalized_coordinates": False,
        "fewer_than_target_reason": None,
        "labels": [
            {
                "index": i,
                "vietnamese_label": f"Cơ {i}",
                "latin_label": f"M. {i}",
                "raw_x": 100.0 + i * 20.0,
                "raw_y": 100.0 + i * 20.0,
                "side_preference": "auto",
                "confidence": 0.9,
                "uncertain": False,
                "uncertainty_reason": None,
                "reference_pdf_filename": "GP - Atlas tiếng Anh.pdf",
                "reference_page_number": 602,
            }
            for i in range(1, 16)
        ],
    }
    resp = parse_strict_response(json.dumps(payload), StageBResponse, finish_reason="stop")
    assert isinstance(resp, StageBResponse)
    assert resp.fewer_than_target_reason is None
    assert resp.labels[0].uncertainty_reason is None

    # When uncertain=True, null MUST still be rejected
    payload["labels"][0]["uncertain"] = True
    payload["labels"][0]["uncertainty_reason"] = None
    with pytest.raises(ValidationErrorDetail, match="uncertainty_reason"):
        parse_strict_response(json.dumps(payload), StageBResponse, finish_reason="stop")

    # RepairResponse also accepts null uncertainty_reason
    rep_payload = {
        "relative_path": "Chi trên/Khop02.jpg",
        "image_width": 1000,
        "image_height": 800,
        "coordinate_space": "original_image_pixels",
        "normalized_coordinates": False,
        "updates": [
            {
                "label_index": 1,
                "raw_x": 200.0,
                "raw_y": 200.0,
                "reason": "Adjusted onto tendon.",
                "uncertain": False,
                "uncertainty_reason": None,
            }
        ],
        "unresolved_indices": [],
    }
    rep = parse_strict_response(json.dumps(rep_payload), RepairResponse, finish_reason="stop")
    assert isinstance(rep, RepairResponse)
    assert rep.updates[0].uncertainty_reason is None


def test_all_four_stage_prompts_embed_exact_json_schemas(tmp_path: Path):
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

    captured: dict[str, str] = {}

    def transport(payload):
        text = payload["messages"][0]["content"][0]["text"]
        if "reference reviewer" in text:
            captured["A1"] = text
            body = {
                "relative_path": img.relative_path,
                "anatomical_region": "Shoulder",
                "view_description": "Anterior",
                "references": [
                    {
                        "pdf_filename": "GP - Atlas tiếng Anh.pdf",
                        "pdf_sha256": "E" * 64,
                        "page_number": 602,
                        "role": "primary_anatomical_reference",
                        "matched_terms": ["shoulder"],
                    }
                ],
            }
        elif "Generate bilingual anatomical labels" in text:
            captured["B"] = text
            body = {
                "relative_path": img.relative_path,
                "image_width": img.width,
                "image_height": img.height,
                "coordinate_space": "original_image_pixels",
                "normalized_coordinates": False,
                "fewer_than_target_reason": None,
                "labels": [
                    {
                        "index": i,
                        "vietnamese_label": f"Cơ {i}",
                        "latin_label": f"M. {i}",
                        "raw_x": 200.0 + i * 25.0,
                        "raw_y": 100.0 + i * 45.0,
                        "side_preference": "left" if i <= 8 else "right",
                        "confidence": 0.9,
                        "uncertain": False,
                        "uncertainty_reason": None,
                        "reference_pdf_filename": "GP - Atlas tiếng Anh.pdf",
                        "reference_page_number": 602,
                    }
                    for i in range(1, 16)
                ],
            }
        elif "independent anatomy QA reviewer" in text:
            captured["B_check"] = text
            body = {
                "relative_path": img.relative_path,
                "overall_status": "needs_repair",
                "anatomical_plausibility_ok": True,
                "label_consistency_ok": True,
                "coordinate_validity_ok": False,
                "issues": [
                    {
                        "label_index": 2,
                        "issue_type": "coordinate_drift",
                        "severity": "medium",
                        "description": "Slightly off center.",
                        "recommend_repair": True,
                        "recommend_human_review": False,
                    }
                ],
                "summary": "Repair dot 2.",
            }
        else:
            captured["C"] = text
            body = {
                "relative_path": img.relative_path,
                "image_width": img.width,
                "image_height": img.height,
                "coordinate_space": "original_image_pixels",
                "normalized_coordinates": False,
                "updates": [
                    {
                        "label_index": 2,
                        "raw_x": 260.0,
                        "raw_y": 195.0,
                        "reason": "Recentered.",
                        "uncertain": False,
                        "uncertainty_reason": None,
                    }
                ],
                "unresolved_indices": [],
            }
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
    rlog = runner.run_single_image(img, search_terms="glenohumeral shoulder joint", vi_search_terms="khớp vai")
    # Post-Stage-C QA (C_check) ran, and synthetic coords on white background trigger needs_human_review
    assert rlog.stage_statuses["C"] == "ok"
    assert rlog.stage_statuses["C_check"] == "needs_repair"
    assert rlog.status in {"completed", "completed_with_warnings", "needs_human_review"}
    assert set(captured.keys()) == {"A1", "B", "B_check", "C"}
    assert '"primary_anatomical_reference"' in captured["A1"]
    assert '"vietnamese_label"' in captured["B"] and '"raw_x"' in captured["B"]
    assert '"recommend_repair"' in captured["B_check"] and '"overall_status"' in captured["B_check"]
    assert '"updates"' in captured["C"] and '"unresolved_indices"' in captured["C"]
