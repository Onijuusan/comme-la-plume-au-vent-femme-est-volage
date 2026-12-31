from __future__ import annotations

import json
from pathlib import Path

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
from anatomy_pipeline.visual_retrieval import VisualRetriever


def test_mocked_e2e_pipeline_with_repeated_basename_khop02(tmp_path: Path):
    cfg = load_config()
    all_imgs = discover_source_images(cfg)
    # Pick the two different Khop02.jpg files from Chi trên and Chi dưới!
    khop02_upper = next(r for r in all_imgs if r.relative_path == "Chi trên/Khop02.jpg")
    khop02_lower = next(r for r in all_imgs if r.relative_path == "Chi dưới/Khop02.jpg")
    assert khop02_upper.sha256 != khop02_lower.sha256

    src_bytes_upper = (cfg.root / khop02_upper.relative_path).read_bytes()
    src_bytes_lower = (cfg.root / khop02_lower.relative_path).read_bytes()

    # Use temp dirs (never pollute output/ or source folders during tests)
    atlas = AtlasIndex(tmp_path / "atlas_idx")
    cache = AtomicCache(tmp_path / "cache")
    cp = CheckpointStore(tmp_path / "checkpoints" / "state.json")
    budget = BudgetGuard(config=cfg.budget, pricing=cfg.pricing)
    adapters = {
        "google/gemini-4-carbon": CarbonCoordinateAdapter(verified=True),
        "anthropic/claude-opus-5.6": ClaudeCoordinateAdapter(verified=True),
        "anthropic/claude-sonnet-5.6": ClaudeCoordinateAdapter(verified=True),
    }

    call_log: list[str] = []

    def mock_transport(payload):
        model = payload["model"]
        text = payload["messages"][0]["content"][0]["text"]
        call_log.append(model)
        is_upper = "Chi trên/Khop02.jpg" in text
        rec = khop02_upper if is_upper else khop02_lower

        if "reference reviewer" in text:
            body = {
                "relative_path": rec.relative_path,
                "anatomical_region": "Shoulder joint" if is_upper else "Hip/Knee joint",
                "view_description": "Anterior view",
                "references": [
                    {
                        "pdf_filename": "GP - Atlas tiếng Anh.pdf",
                        "pdf_sha256": "D" * 64,
                        "page_number": 410 if is_upper else 470,
                        "role": "primary_anatomical_reference",
                        "matched_terms": ["joint"],
                    }
                ],
                "suggested_structures_en": ["Joint capsule"],
                "suggested_structures_vi": ["Bao khớp"],
            }
        elif "Generate bilingual anatomical labels" in text:
            body = {
                "relative_path": rec.relative_path,
                "image_width": rec.width,
                "image_height": rec.height,
                "coordinate_space": "original_image_pixels",
                "normalized_coordinates": False,
                "labels": [
                    {
                        "index": i,
                        "vietnamese_label": f"Cấu trúc {i}",
                        "latin_label": f"Structura {i}",
                        "raw_x": 200.0 + i * 25.0,
                        "raw_y": 100.0 + i * 45.0,
                        "side_preference": "left" if i <= 8 else "right",
                        "confidence": 0.9,
                        "uncertain": False,
                        "uncertainty_reason": "",
                        "reference_pdf_filename": "GP - Atlas tiếng Anh.pdf",
                        "reference_page_number": 410 if is_upper else 470,
                    }
                    for i in range(1, 16)
                ],
            }
        elif "independent anatomy QA reviewer" in text:
            body = {
                "relative_path": rec.relative_path,
                "overall_status": "needs_repair" if is_upper else "pass",
                "anatomical_plausibility_ok": True,
                "label_consistency_ok": True,
                "coordinate_validity_ok": not is_upper,
                "issues": (
                    [
                        {
                            "label_index": 2,
                            "issue_type": "coordinate_drift",
                            "severity": "medium",
                            "description": "Slightly off target.",
                            "recommend_repair": True,
                        }
                    ]
                    if is_upper
                    else []
                ),
                "summary": "Repair label 2." if is_upper else "All good.",
            }
        else:
            body = {
                "relative_path": rec.relative_path,
                "image_width": rec.width,
                "image_height": rec.height,
                "coordinate_space": "original_image_pixels",
                "normalized_coordinates": False,
                "updates": [
                    {"label_index": 2, "raw_x": 260.0, "raw_y": 195.0, "reason": "Centered on tendon."}
                ],
                "unresolved_indices": [],
            }

        return {
            "choices": [{"message": {"content": json.dumps(body, ensure_ascii=False)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 400},
        }

    client = SynchronousLLMClient(cfg, transport=mock_transport, sleep_fn=lambda _: None)
    runner = PipelineRunner(
        cfg=cfg,
        atlas_index=atlas,
        client=client,
        cache=cache,
        checkpoint=cp,
        budget=budget,
        adapters=adapters,
        output_dir=tmp_path / "out",
        temp_dir=tmp_path / "tmp_red",
        require_verified_adapter=True,
    )

    # First run: processes both Khop02.jpg without overwriting each other
    summary = runner.run_batch_sequential(
        [khop02_upper, khop02_lower],
        search_terms_map={},
        mode="pilot",
        user_approved=True,
    )
    assert summary["processed"] == 2
    assert summary["failed"] == 0
    assert (tmp_path / "out" / "Chi trên" / "Khop02.jpg").is_file()
    assert (tmp_path / "out" / "Chi dưới" / "Khop02.jpg").is_file()

    ann_upper = json.loads((tmp_path / "out" / "Chi trên" / "Khop02.annotation.json").read_text(encoding="utf-8"))
    ann_lower = json.loads((tmp_path / "out" / "Chi dưới" / "Khop02.annotation.json").read_text(encoding="utf-8"))
    assert ann_upper["source_sha256"] != ann_lower["source_sha256"]
    assert ann_upper["labels"][1]["repaired_in_stage_c"] is True
    assert ann_upper["labels"][1]["x"] == 260
    assert ann_lower["labels"][1]["repaired_in_stage_c"] is False

    # Second run: checkpoint resumes & skips both completed images (0 new calls!)
    prev_calls = len(call_log)
    summary2 = runner.run_batch_sequential(
        [khop02_upper, khop02_lower],
        search_terms_map={},
        mode="pilot",
        user_approved=True,
    )
    assert summary2["skipped_resumed"] == 2
    assert summary2["processed"] == 0
    assert len(call_log) == prev_calls

    # Full run blocked without pilot acceptance!
    try:
        runner.run_batch_sequential([khop02_upper], {}, mode="full", user_approved=True)
        assert False, "Expected PermissionError before pilot acceptance"
    except PermissionError:
        pass

    # Verify visual retrieval SIFT+RANSAC works locally on Unicode path and NEVER claims proof
    retriever = VisualRetriever()
    match_res = retriever.match_images(
        cfg.root / khop02_upper.relative_path,
        cfg.root / khop02_upper.relative_path,
    )
    assert match_res["ransac_inliers"] > 20
    assert match_res["is_anatomical_proof"] is False

    # Verify source images completely untouched
    assert (cfg.root / khop02_upper.relative_path).read_bytes() == src_bytes_upper
    assert (cfg.root / khop02_lower.relative_path).read_bytes() == src_bytes_lower
