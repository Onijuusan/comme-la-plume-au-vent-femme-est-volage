from __future__ import annotations

import json
from pathlib import Path

import pytest

from anatomy_pipeline.atlas_index import AtlasIndex
from anatomy_pipeline.budget import BudgetExceededError, BudgetGuard
from anatomy_pipeline.pokeball import AtomicCache
from anatomy_pipeline.see_you_again import CheckpointStore
from anatomy_pipeline.blitzkrieg import main as cli_main
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.icbm import (
    CarbonCoordinateAdapter,
    ClaudeCoordinateAdapter,
    CoordinateAdapterError,
)
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import discover_source_images
from anatomy_pipeline.llm_client import CarbonCapacityError, SilentTierDowngradeError, SynchronousLLMClient
from anatomy_pipeline.renderer import render_annotated_image
from anatomy_pipeline import load_paimon

PipelineRunner = load_paimon().PipelineRunner
from anatomy_pipeline.gordon_ramsay import CanonicalLabel, PdfReference, ReferenceReviewResponse
from anatomy_pipeline.stages import run_stage_b


def test_budget_exact_boundary_and_ledger_reconciliation(tmp_path: Path):
    cfg = load_config()
    ledger = tmp_path / "spend_ledger.jsonl"
    guard = BudgetGuard.from_checkpoint_total(cfg.budget, cfg.pricing, prior_spent_usd=0.0, ledger_path=ledger)

    guard.record("Chi trên/Khop02.jpg", "A1", "anthropic/claude-opus-5.6", "standard", 0, 0, cost_usd=9.99)
    guard.check_projected(0.01, label="exact_cap")  # exactly $10.00 allowed
    with pytest.raises(BudgetExceededError):
        guard.check_projected(0.0101, label="over_cap")  # $10.0001 rejected

    # Even if checkpoint total was corrupted/reset to 0.0, ledger reconciliation restores $9.99!
    resumed = BudgetGuard.from_checkpoint_total(cfg.budget, cfg.pricing, prior_spent_usd=0.0, ledger_path=ledger)
    assert resumed.spent_usd == pytest.approx(9.99)
    assert any("reconciliation" in w.lower() for w in resumed.warnings)
    with pytest.raises(BudgetExceededError):
        resumed.check_projected(0.02, label="post_crash_over_cap")


def test_runner_records_spend_even_when_stage_b_fails_schema(tmp_path: Path):
    cfg = load_config()
    img = next(r for r in discover_source_images(cfg) if r.relative_path == "Chi trên/Khop02.jpg")
    atlas = AtlasIndex(cfg.atlas_index_dir)
    cache = AtomicCache(tmp_path / "cache")
    cp = CheckpointStore(tmp_path / "cp" / "state.json")
    ledger = tmp_path / "cp" / "ledger.jsonl"
    budget = BudgetGuard(cfg.budget, cfg.pricing, ledger_path=ledger)
    adapters = {
        "google/gemini-4-carbon": CarbonCoordinateAdapter(verified=True),
        "anthropic/claude-opus-5.6": ClaudeCoordinateAdapter(verified=True),
        "anthropic/claude-sonnet-5.6": ClaudeCoordinateAdapter(verified=True),
    }

    def bad_b_transport(payload):
        text = payload["messages"][0]["content"][0]["text"]
        if "reference reviewer" in text:
            body = {
                "relative_path": img.relative_path,
                "anatomical_region": "Shoulder",
                "view_description": "Anterior",
                "references": [
                    {
                        "pdf_filename": "GP - Atlas tiếng Anh.pdf",
                        "pdf_sha256": "E" * 64,
                        "page_number": 410,
                        "role": "primary_anatomical_reference",
                    }
                ],
            }
            return {
                "model": payload["model"],
                "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.05},
            }
        # Always return invalid JSON for Stage B (triggers schema retry, both charged!)
        return {
            "model": payload["model"],
            "service_tier": "flex",
            "choices": [{"message": {"content": "{BROKEN_JSON"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50, "cost": 0.12},
        }

    client = SynchronousLLMClient(cfg, transport=bad_b_transport, sleep_fn=lambda _: None)
    runner = PipelineRunner(
        cfg, atlas, client, cache, cp, budget, adapters=adapters,
        output_dir=tmp_path / "out", temp_dir=tmp_path / "tmp_red",
    )
    rlog = runner.run_single_image(img, search_terms="glenohumeral shoulder joint")
    assert rlog.status == "failed"
    assert rlog.stage_statuses["A2"] == "disabled_removed"
    assert rlog.stage_statuses["B"] == "failed"
    # Critical regression assertion: checkpoint MUST include the $0.05 + $0.12 + $0.12 = $0.29!
    assert budget.spent_usd == pytest.approx(0.29)
    assert cp.state["total_cost_usd"] == pytest.approx(0.29)
    assert BudgetGuard.read_ledger_total(ledger) == pytest.approx(0.29)


def test_stage_b_fallback_cache_hit_enforces_sonnet_adapter_verification(tmp_path: Path):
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
                page_number=410,
                role="primary_anatomical_reference",
            )
        ],
    )

    def fallback_transport(payload):
        if payload["model"] == "google/gemini-4-carbon":
            raise CarbonCapacityError("503 capacity")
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
                    "reference_page_number": 410,
                }
                for i in range(1, 16)
            ],
        }
        return {
            "model": payload["model"],
            "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 200, "completion_tokens": 100},
        }

    cache = AtomicCache(tmp_path / "cache")
    budget = BudgetGuard(cfg.budget, cfg.pricing)
    client = SynchronousLLMClient(cfg, transport=fallback_transport, sleep_fn=lambda _: None)

    verified_adapters = {
        "google/gemini-4-carbon": CarbonCoordinateAdapter(verified=True),
        "anthropic/claude-opus-5.6": ClaudeCoordinateAdapter(verified=True),
        "anthropic/claude-sonnet-5.6": ClaudeCoordinateAdapter(verified=True),
    }
    labels, _, prov, used_adapter = run_stage_b(
        cfg, img, img_path, ref, "S" * 64, client, cache, budget, verified_adapters
    )
    assert prov.fallback_used is True
    assert prov.model == "anthropic/claude-sonnet-5.6"
    assert used_adapter == "claude"
    assert len(labels) == 15

    # On cache hit, if Sonnet's adapter is UNVERIFIED, Stage B MUST reject it!
    unverified_sonnet = {
        "google/gemini-4-carbon": CarbonCoordinateAdapter(verified=True),
        "anthropic/claude-opus-5.6": ClaudeCoordinateAdapter(verified=True),
        "anthropic/claude-sonnet-5.6": ClaudeCoordinateAdapter(verified=False),
    }
    with pytest.raises(CoordinateAdapterError, match="NOT passed 5-point calibration"):
        run_stage_b(cfg, img, img_path, ref, "S" * 64, client, cache, budget, unverified_sonnet)


def test_accept_pilot_refuses_zero_completed_images(tmp_path: Path):
    spec_text = (Path(__file__).resolve().parents[1] / "config" / "spec.yaml").read_text(encoding="utf-8")
    temp_spec = tmp_path / "spec_zero_cp.yaml"
    temp_spec.write_text(
        spec_text.replace('checkpoint_dir: "checkpoints"', f'checkpoint_dir: "{(tmp_path / "cp").as_posix()}"'),
        encoding="utf-8",
    )
    assert cli_main(["--spec", str(temp_spec), "accept-pilot", "--i-accept-pilot-results"]) == 2


def test_pdf_retrieval_distinguishes_page_text_from_toc_only():
    cfg = load_config()
    idx = AtlasIndex(cfg.atlas_index_dir)
    res_shoulder = idx.search_bilingual("glenohumeral shoulder joint", "khớp vai", region_folder="Chi trên")
    assert res_shoulder["en_hits"] and res_shoulder["en_hits"][0]["match_source"] == "page_text"
    assert res_shoulder["vi_hits"] and res_shoulder["vi_hits"][0]["match_source"] == "toc_bookmark"
    assert res_shoulder["vi_toc_gap_warning"] is False

    res_hn = idx.search_bilingual("thyroid gland trachea", "tuyến giáp", region_folder="Đầu mặt cổ")
    assert res_hn["en_hits"] and res_hn["en_hits"][0]["match_source"] == "page_text"
    assert res_hn["vi_toc_gap_warning"] is True


def test_renderer_detects_non_sequential_numbering(tmp_path: Path):
    cfg = load_config()
    src = cfg.root / "Chi trên" / "Khop02.jpg"
    labels = [
        CanonicalLabel(
            index=1, vietnamese_label="A", latin_label="A", x=250, y=300,
            confidence=0.9, reference_pdf_filename="GP - Atlas tiếng Anh.pdf", reference_page_number=1,
        ),
        CanonicalLabel(
            index=3, vietnamese_label="B", latin_label="B", x=750, y=500,
            confidence=0.9, reference_pdf_filename="GP - Atlas tiếng Anh.pdf", reference_page_number=1,
        ),
    ]
    checks = render_annotated_image(
        src, labels, tmp_path / "gap.jpg",
        cfg.vietnamese_font_bold_candidates, cfg.latin_font_italic_candidates, cfg.badge_font_bold_candidates,
    )
    assert checks["sequential_numbering_ok"] is False
    assert checks["output_jpeg_verified"] is True
    assert checks["watermark_preserved"] is True


def test_silent_downgrade_bubbles_out_without_fallback():
    cfg = load_config()
    calls = 0

    def downgraded(payload):
        nonlocal calls
        calls += 1
        return {
            "model": payload["model"],
            "service_tier": "standard",
            "choices": [{"message": {"content": "{}"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 10, "completion_tokens": 10},
        }

    client = SynchronousLLMClient(cfg, transport=downgraded, sleep_fn=lambda _: None)
    with pytest.raises(SilentTierDowngradeError):
        client.call_with_policy(cfg.models["draw"], [{"role": "user", "content": "x"}], allow_fallback=True)
    assert calls == 1  # Immediately halted, never hidden by retry/fallback
