from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import yaml
from PIL import Image

from anatomy_pipeline.atlas_index import AtlasIndex
from anatomy_pipeline.budget import BudgetExceededError, BudgetGuard
from anatomy_pipeline.pokeball import AtomicCache
from anatomy_pipeline.calibration_service import run_model_5point_calibration
from anatomy_pipeline.see_you_again import CheckpointStore
from anatomy_pipeline.blitzkrieg import main as cli_main
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.icbm import (
    CarbonCoordinateAdapter,
    ClaudeCoordinateAdapter,
    CropTransform,
    load_verified_adapters,
)
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import compute_sha256, discover_source_images
from anatomy_pipeline.llm_client import SilentTierDowngradeError, SynchronousLLMClient
from anatomy_pipeline.sorting_hat import classify_pdf
from anatomy_pipeline.renderer import render_annotated_image
from anatomy_pipeline import load_paimon

PipelineRunner = load_paimon().PipelineRunner
from anatomy_pipeline.gordon_ramsay import CanonicalLabel, QAIssue, QAResponse, StageBResponse
from anatomy_pipeline.match_found import build_search_plan, select_pilot_images
from anatomy_pipeline.stages import run_stage_b, run_stage_c


def test_corrupt_pdf_with_sha256_override_no_nameerror(tmp_path: Path):
    bad_pdf = tmp_path / "corrupt.pdf"
    bad_pdf.write_bytes(b"NOT A VALID PDF FILE")
    sha = compute_sha256(bad_pdf)
    overrides = {
        sha: {
            "classification": "atlas_netter_vi_5th_2007",
            "role": "Vietnamese_terminology_cross_reference",
            "priority": 2,
            "language_detected": "Vietnamese",
        }
    }
    res = classify_pdf(tmp_path, bad_pdf, confirmed_overrides=overrides)
    assert res.classification == "unidentified"
    assert res.error is not None
    assert any("NOT applied because PDF failed to open" in e for e in res.evidence)


def test_budget_guard_resume_persistence_and_ledger(tmp_path: Path):
    cfg = load_config()
    ledger = tmp_path / "spend_ledger.jsonl"
    guard = BudgetGuard.from_checkpoint_total(cfg.budget, cfg.pricing, prior_spent_usd=4.80, ledger_path=ledger)
    assert guard.spent_usd == pytest.approx(4.80)
    guard.record("Chi trên/Khop02.jpg", "A1", "anthropic/claude-opus-5.6", "standard", 1000, 500, cost_usd=0.35)
    assert guard.spent_usd == pytest.approx(5.15)
    assert any("warning" in w.lower() for w in guard.warnings)
    assert ledger.is_file()
    lines = ledger.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["cumulative_spent_usd"] == pytest.approx(5.15)

    # Prior spend must prevent exceeding $10 hard cap after restart
    with pytest.raises(BudgetExceededError):
        guard.check_projected(5.00, label="after_restart")

    with pytest.raises(ValueError, match="Invalid reported cost_usd"):
        guard.record("a/b.jpg", "A1", "anthropic/claude-opus-5.6", "standard", 0, 0, cost_usd=-1.0)
    with pytest.raises(ValueError, match="Invalid projected"):
        guard.check_projected(math.nan)


def test_config_rejects_hard_cap_above_10(tmp_path: Path):
    spec_src = Path(__file__).resolve().parents[1] / "config" / "spec.yaml"
    data = yaml.safe_load(spec_src.read_text(encoding="utf-8"))
    data["budget_guard"]["hard_cap"] = 12.0
    bad_spec = tmp_path / "bad_spec.yaml"
    bad_spec.write_text(yaml.safe_dump(data, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match="hard_cap"):
        load_config(bad_spec)


def test_silent_flex_downgrade_detected_and_logged():
    cfg = load_config()

    def downgrading_transport(payload):
        return {
            "model": payload["model"],
            "provider": "Google",
            "service_tier": "standard",  # Silently downgraded from 'flex'!
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    client = SynchronousLLMClient(cfg, transport=downgrading_transport, sleep_fn=lambda _: None)
    with pytest.raises(SilentTierDowngradeError, match="Silent service_tier change"):
        client.call_with_policy(cfg.models["draw"], messages=[{"role": "user", "content": "x"}])


def test_calibration_service_persists_per_model_independently(tmp_path: Path):
    cfg = load_config()
    budget = BudgetGuard(cfg.budget, cfg.pricing)

    def cal_transport(payload):
        body = {
            "image_width": 1000,
            "image_height": 800,
            "coordinate_space": "original_image_pixels",
            "points": [
                {"position_name": "top_left", "raw_x": 82, "raw_y": 81},
                {"position_name": "top_right", "raw_x": 918, "raw_y": 82},
                {"position_name": "bottom_left", "raw_x": 81, "raw_y": 719},
                {"position_name": "bottom_right", "raw_x": 919, "raw_y": 718},
                {"position_name": "center", "raw_x": 502, "raw_y": 399},
            ],
        }
        return {
            "model": payload["model"],
            "service_tier": payload.get("service_tier", "standard"),
            "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 1200, "completion_tokens": 200},
        }

    client = SynchronousLLMClient(cfg, transport=cal_transport, sleep_fn=lambda _: None)
    rec_carbon = run_model_5point_calibration(cfg, client, budget, "google/gemini-4-carbon", save_dir=tmp_path)
    rec_opus = run_model_5point_calibration(cfg, client, budget, "anthropic/claude-opus-5.6", save_dir=tmp_path)
    assert rec_carbon.verified is True
    assert rec_opus.verified is True

    # Load back per-model: Carbon & Opus verified, Sonnet fallback STILL unverified!
    adapters = load_verified_adapters(
        tmp_path,
        ["google/gemini-4-carbon", "anthropic/claude-opus-5.6", "anthropic/claude-sonnet-5.6"],
        cfg.coordinate_adapter_version,
        cfg.calibration_tolerance_px,
    )
    assert adapters["google/gemini-4-carbon"].is_verified is True
    assert adapters["anthropic/claude-opus-5.6"].is_verified is True
    assert adapters["anthropic/claude-sonnet-5.6"].is_verified is False


def test_stage_b_crop_transform_and_stage_c_protects_unflagged_labels(tmp_path: Path):
    cfg = load_config()
    img = discover_source_images(cfg)[0]
    img_path = cfg.root / img.relative_path
    crop = CropTransform(
        crop_id="cluster_1",
        offset_x=100,
        offset_y=120,
        crop_width=400,
        crop_height=500,
        original_width=img.width,
        original_height=img.height,
        cluster_point_count=3,
    )
    from anatomy_pipeline.gordon_ramsay import PdfReference, ReferenceReviewResponse

    ref_review = ReferenceReviewResponse(
        relative_path=img.relative_path,
        anatomical_region="Arm",
        view_description="Anterior",
        references=[
            PdfReference(
                pdf_filename="GP - Atlas tiếng Anh.pdf",
                pdf_sha256="E" * 64,
                page_number=410,
                role="primary_anatomical_reference",
            )
        ],
    )

    def crop_transport(payload):
        body = {
            "relative_path": img.relative_path,
            "image_width": crop.crop_width,
            "image_height": crop.crop_height,
            "coordinate_space": "original_image_pixels",
            "normalized_coordinates": False,
            "labels": [
                {
                    "index": i,
                    "vietnamese_label": f"Cấu trúc {i}",
                    "latin_label": f"Structura {i}",
                    "raw_x": 50.0 + i * 10.0,
                    "raw_y": 60.0 + i * 15.0,
                    "side_preference": "auto",
                    "confidence": 0.9,
                    "uncertain": False,
                    "uncertainty_reason": "",
                    "reference_pdf_filename": "GP - Atlas tiếng Anh.pdf",
                    "reference_page_number": 410,
                    "crop_id": "cluster_1",
                }
                for i in range(1, 16)
            ],
        }
        return {
            "model": payload["model"],
            "service_tier": payload.get("service_tier", "standard"),
            "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 400},
        }

    cache = AtomicCache(tmp_path / "cache")
    budget = BudgetGuard(cfg.budget, cfg.pricing)
    adapters = {
        "google/gemini-4-carbon": CarbonCoordinateAdapter(verified=True),
        "anthropic/claude-opus-5.6": ClaudeCoordinateAdapter(verified=True),
    }
    client = SynchronousLLMClient(cfg, transport=crop_transport, sleep_fn=lambda _: None)
    labels, val, prov, adapter_used = run_stage_b(
        cfg, img, img_path, ref_review, "R" * 64, client, cache, budget, adapters, crop=crop
    )
    assert adapter_used == "carbon"
    assert labels[0].x == crop.offset_x + 60
    assert labels[0].y == crop.offset_y + 75

    # Stage C attempts to modify BOTH label 1 (unflagged) and label 2 (flagged)
    qa = QAResponse(
        relative_path=img.relative_path,
        overall_status="needs_repair",
        anatomical_plausibility_ok=True,
        label_consistency_ok=True,
        coordinate_validity_ok=False,
        issues=[
            QAIssue(
                label_index=2,
                issue_type="coordinate_drift",
                severity="high",
                description="Label 2 drifted",
                recommend_repair=True,
            )
        ],
        summary="Fix label 2 only.",
    )
    orig_l1_xy = (labels[0].x, labels[0].y)

    def repair_transport(payload):
        body = {
            "relative_path": img.relative_path,
            "image_width": img.width,
            "image_height": img.height,
            "coordinate_space": "original_image_pixels",
            "normalized_coordinates": False,
            "updates": [
                {"label_index": 1, "raw_x": 10.0, "raw_y": 10.0, "reason": "Unauthorized edit"},
                {"label_index": 2, "raw_x": 222.0, "raw_y": 333.0, "reason": "Authorized fix"},
            ],
            "unresolved_indices": [],
        }
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 200},
        }

    red_dot = tmp_path / "rd.jpg"
    red_dot.write_bytes(img_path.read_bytes())
    c_client = SynchronousLLMClient(cfg, transport=repair_transport, sleep_fn=lambda _: None)
    repaired, _, _ = run_stage_c(
        cfg, img, img_path, labels, qa, "R" * 64, red_dot, c_client, cache, budget, adapters["anthropic/claude-opus-5.6"]
    )
    assert (repaired[0].x, repaired[0].y) == orig_l1_xy  # Unflagged label untouched!
    assert repaired[0].repaired_in_stage_c is False
    assert (repaired[1].x, repaired[1].y) == (222, 333)  # Flagged label repaired!
    assert repaired[1].repaired_in_stage_c is True


def test_all_73_search_plan_hits_netter_en_and_flags_head_neck_gap():
    cfg = load_config()
    images = discover_source_images(cfg)
    assert len(images) == 73
    plan = build_search_plan(images)
    assert len(plan) == 73

    # Repeated basenames must have distinct relative-path-scoped queries
    assert plan["Chi trên/Khop02.jpg"]["en"] != plan["Chi dưới/Khop02.jpg"]["en"]
    assert plan["Chi trên/Khop02.jpg"]["en"] != plan["Đầu mặt cổ/Khop02.jpg"]["en"]
    assert plan["Chi trên/Khop12.jpg"]["en"] != plan["Chi dưới/Khop12.jpg"]["en"]

    with pytest.raises(ValueError, match="bare basename"):
        select_pilot_images(images, ["Khop02.jpg"])

    idx = AtlasIndex(cfg.atlas_index_dir)
    hn_warnings = 0
    for img in images:
        q = plan[img.relative_path]
        res = idx.search_bilingual(q["en"], q["vi"], region_folder=img.folder, limit_en=2, limit_vi=2)
        assert len(res["en_hits"]) >= 1, f"No Netter EN 8th hit for {img.relative_path} (query={q['en']!r})"
        if res["vi_toc_gap_warning"]:
            hn_warnings += 1
    assert hn_warnings == 36


def test_extreme_vertical_renderer_cangchan15_18_labels():
    cfg = load_config()
    src = cfg.root / "Chi dưới" / "Cangchan15.jpg"
    before = src.read_bytes()
    with Image.open(src) as im:
        w, h = im.size
    labels = [
        CanonicalLabel(
            index=i,
            vietnamese_label=f"Cơ cẳng chân & dây chằng mẫu {i}",
            latin_label=f"M. cruris et lig. exemplum {i}",
            x=int(w * (0.30 if i % 2 == 1 else 0.70)),
            y=int(h * (0.05 + (i - 1) * (0.90 / 17.0))),
            side_preference="left" if i % 2 == 1 else "right",
            confidence=0.9,
            uncertain=(i == 18),
            uncertainty_reason="Mock uncertainty" if i == 18 else "",
            reference_pdf_filename="GP - Atlas tiếng Anh.pdf",
            reference_page_number=500,
        )
        for i in range(1, 19)
    ]
    out = cfg.test_artifacts_dir / "sample_annotated_extreme_Cangchan15.jpg"
    checks = render_annotated_image(
        src,
        labels,
        out,
        cfg.vietnamese_font_bold_candidates,
        cfg.latin_font_italic_candidates,
        cfg.badge_font_bold_candidates,
    )
    assert out.is_file()
    assert checks["watermark_preserved"] is True
    assert checks["text_collisions_with_image"] == 0
    assert checks["label_overlaps"] == 0
    assert checks["boundary_collisions"] == 0
    assert checks["sequential_numbering_ok"] is True
    assert checks["output_jpeg_verified"] is True
    assert src.read_bytes() == before


def test_interruption_resume_failure_isolation_and_khop12_safety(tmp_path: Path):
    cfg = load_config()
    imgs = discover_source_images(cfg)
    k12_up = next(r for r in imgs if r.relative_path == "Chi trên/Khop12.jpg")
    k12_lo = next(r for r in imgs if r.relative_path == "Chi dưới/Khop12.jpg")
    assert k12_up.sha256 != k12_lo.sha256

    atlas = AtlasIndex(cfg.atlas_index_dir)
    cache = AtomicCache(tmp_path / "cache")
    cp = CheckpointStore(tmp_path / "cp" / "state.json")
    budget = BudgetGuard(cfg.budget, cfg.pricing, ledger_path=tmp_path / "cp" / "ledger.jsonl")
    adapters = {
        "google/gemini-4-carbon": CarbonCoordinateAdapter(verified=True),
        "anthropic/claude-opus-5.6": ClaudeCoordinateAdapter(verified=True),
        "anthropic/claude-sonnet-5.6": ClaudeCoordinateAdapter(verified=True),
    }

    fail_lower_once = {"flag": True}

    def flaky_transport(payload):
        text = payload["messages"][0]["content"][0]["text"]
        is_lo = "Chi dưới/Khop12.jpg" in text
        rec = k12_lo if is_lo else k12_up
        if is_lo and fail_lower_once["flag"] and "Generate bilingual" in text:
            fail_lower_once["flag"] = False
            raise RuntimeError("Simulated mid-batch crash")
        if "reference reviewer" in text:
            body = {
                "relative_path": rec.relative_path,
                "anatomical_region": "Joint",
                "view_description": "Anterior",
                "references": [
                    {
                        "pdf_filename": "GP - Atlas tiếng Anh.pdf",
                        "pdf_sha256": "E" * 64,
                        "page_number": 420,
                        "role": "primary_anatomical_reference",
                    }
                ],
            }
        elif "Generate bilingual" in text:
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
                        "raw_x": 150.0 + i * 20.0,
                        "raw_y": 100.0 + i * 45.0,
                        "side_preference": "left" if i <= 8 else "right",
                        "confidence": 0.9,
                        "uncertain": False,
                        "uncertainty_reason": "",
                        "reference_pdf_filename": "GP - Atlas tiếng Anh.pdf",
                        "reference_page_number": 420,
                    }
                    for i in range(1, 16)
                ],
            }
        else:
            body = {
                "relative_path": rec.relative_path,
                "overall_status": "needs_human_review" if not is_lo else "pass",
                "anatomical_plausibility_ok": True,
                "label_consistency_ok": True,
                "coordinate_validity_ok": True,
                "issues": [],
                "summary": "Review recommended." if not is_lo else "OK.",
            }
        return {
            "model": payload["model"],
            "service_tier": payload.get("service_tier", "standard"),
            "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 900, "completion_tokens": 300},
        }

    client = SynchronousLLMClient(cfg, transport=flaky_transport, sleep_fn=lambda _: None)
    runner = PipelineRunner(
        cfg, atlas, client, cache, cp, budget, adapters=adapters,
        output_dir=tmp_path / "out", temp_dir=tmp_path / "tmp_red",
        event_log_path=tmp_path / "cp" / "events.jsonl",
    )
    res1 = runner.run_batch_sequential(
        [k12_up, k12_lo], {}, mode="pilot", user_approved=True, summary_path=tmp_path / "pilot_1.json"
    )
    assert res1["processed"] == 2
    assert res1["failed"] == 1
    assert res1["needs_human_review"] == 1
    # Exact status preserved in checkpoint (not overwritten as completed_with_warnings!)
    assert cp.state["images"][k12_up.identity_key]["status"] == "needs_human_review"
    # Temp red-dot directory should have zero leftover files
    assert list((tmp_path / "tmp_red").rglob("*.jpg")) == []

    # Resume: skips k12_up (needs_human_review terminal) and succeeds on k12_lo!
    res2 = runner.run_batch_sequential(
        [k12_up, k12_lo], {}, mode="pilot", user_approved=True, summary_path=tmp_path / "pilot_2.json"
    )
    assert res2["skipped_resumed"] == 1
    assert res2["processed"] == 1
    assert res2["failed"] == 0
    assert (tmp_path / "out" / "Chi trên" / "Khop12.jpg").is_file()
    assert (tmp_path / "out" / "Chi dưới" / "Khop12.jpg").is_file()


def test_cli_offline_commands_and_hard_gates():
    assert cli_main(["status"]) == 0
    assert cli_main(["check-retrieval"]) == 0
    assert cli_main(["calibrate", "--dry-run"]) == 0
    assert cli_main(["run-pilot", "--dry-run"]) == 0
    assert cli_main(["run-full", "--dry-run"]) == 0

    # All paid commands MUST fail closed (exit 2) without explicit approval flags
    assert cli_main(["calibrate"]) == 2
    assert cli_main(["run-pilot"]) == 2
    assert cli_main(["accept-pilot"]) == 2
    assert cli_main(["run-full"]) == 2
