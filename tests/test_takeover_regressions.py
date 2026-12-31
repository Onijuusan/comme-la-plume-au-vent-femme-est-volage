from __future__ import annotations

import concurrent.futures
import json
from pathlib import Path

import pytest

from anatomy_pipeline.atlas_index import AtlasIndex
from anatomy_pipeline.budget import BudgetGuard
from anatomy_pipeline.pokeball import AtomicCache, CacheKey
from anatomy_pipeline.see_you_again import CheckpointCorruptedError, CheckpointStore
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.icbm import CarbonCoordinateAdapter, ClaudeCoordinateAdapter
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import discover_source_images
from anatomy_pipeline.llm_client import SilentTierDowngradeError, SynchronousLLMClient
from anatomy_pipeline import load_paimon

PipelineRunner = load_paimon().PipelineRunner


def test_budget_concurrent_threads_and_negative_tokens(tmp_path: Path):
    cfg = load_config()
    ledger = tmp_path / "concurrent_ledger.jsonl"
    guard = BudgetGuard(cfg.budget, cfg.pricing, ledger_path=ledger)

    def worker(i: int) -> float:
        return guard.record(f"Chi trên/img_{i}.jpg", "A1", "anthropic/claude-opus-5.6", "standard", 0, 0, cost_usd=0.01)

    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(worker, range(50)))

    assert guard.spent_usd == pytest.approx(0.50)
    assert len(guard.entries) == 50
    assert BudgetGuard.read_ledger_total(ledger) == pytest.approx(0.50)
    lines = ledger.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 50
    # Every line must be valid independent JSON (no interleaving)
    for ln in lines:
        assert json.loads(ln)["cost_usd"] == pytest.approx(0.01)

    with pytest.raises(ValueError, match="non-negative"):
        guard.estimate_call_cost("anthropic/claude-opus-5.6", "standard", -10, 100)
    with pytest.raises(ValueError, match="non-negative"):
        guard.estimate_call_cost("anthropic/claude-opus-5.6", "standard", 100, -5)


def test_corrupted_checkpoint_raises_and_preserves_file(tmp_path: Path):
    cp_path = tmp_path / "pipeline_state.json"
    bad_content = '{"version": "1.0.0", "images": {TRUNCATED'
    cp_path.write_text(bad_content, encoding="utf-8")

    with pytest.raises(CheckpointCorruptedError, match="corrupted or unreadable"):
        CheckpointStore(cp_path)
    assert cp_path.read_text(encoding="utf-8") == bad_content

    cp_path2 = tmp_path / "invalid_struct.json"
    cp_path2.write_text('{"version": "1.0.0", "images": "not_a_dict"}', encoding="utf-8")
    with pytest.raises(CheckpointCorruptedError, match="invalid structure"):
        CheckpointStore(cp_path2)


def test_corrupted_cache_entry_treated_as_safe_miss(tmp_path: Path):
    cache = AtomicCache(tmp_path / "cache")
    key = CacheKey(
        image_sha256="A" * 64,
        relative_path="Chi trên/Khop02.jpg",
        model="google/gemini-4-carbon",
        provider="Google",
        prompt_version="1.0.0",
        schema_version="1.0.0",
        glossary_ver="netter-en8-vi5-1.0.0",
        service_tier="flex",
        reasoning_effort="medium",
        resize_transform="identity",
        crop_transform="none",
        ref_sha256="B" * 64,
        coordinate_adapter_version="1.0.0",
    )
    entry_path = cache.set("B", key, {"ok": True})
    entry_path.write_text("{corrupt", encoding="utf-8")
    assert cache.get("B", key) is None


def test_pinned_provider_mismatch_raises_without_fallback():
    cfg = load_config()

    def wrong_provider(payload):
        return {
            "model": payload["model"],
            "provider": "Google Vertex",  # Mismatch for pinned Anthropic!
            "choices": [{"message": {"content": '{"ok": true}'}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    client = SynchronousLLMClient(cfg, transport=wrong_provider, sleep_fn=lambda _: None)
    with pytest.raises(SilentTierDowngradeError, match="Pinned provider mismatch"):
        client.call_with_policy(
            cfg.models["A1_reference_review"],
            [{"role": "user", "content": "hi"}],
            allow_fallback=False,
        )


def test_interrupted_after_a1_resumes_via_cache_without_double_charge(tmp_path: Path):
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

    a1_calls = 0
    crash_b = {"flag": True}

    def transport(payload):
        nonlocal a1_calls
        text = payload["messages"][0]["content"][0]["text"]
        if "reference reviewer" in text:
            a1_calls += 1
            body = {
                "relative_path": img.relative_path,
                "anatomical_region": "Shoulder joint",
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
            cost = 0.04
        elif "Generate bilingual" in text:
            if crash_b["flag"]:
                crash_b["flag"] = False
                raise RuntimeError("Simulated mid-image failure at Stage B")
            body = {
                "relative_path": img.relative_path,
                "image_width": img.width,
                "image_height": img.height,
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
                        "reference_page_number": 410,
                    }
                    for i in range(1, 16)
                ],
            }
            cost = 0.03
        else:
            body = {
                "relative_path": img.relative_path,
                "overall_status": "pass",
                "anatomical_plausibility_ok": True,
                "label_consistency_ok": True,
                "coordinate_validity_ok": True,
                "issues": [],
                "summary": "Pass.",
            }
            cost = 0.02
        return {
            "model": payload["model"],
            "service_tier": payload.get("service_tier", "standard"),
            "choices": [{"message": {"content": json.dumps(body)}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 500, "completion_tokens": 200, "cost": cost},
        }

    client = SynchronousLLMClient(cfg, transport=transport, sleep_fn=lambda _: None)
    runner = PipelineRunner(
        cfg, atlas, client, cache, cp, budget, adapters=adapters,
        output_dir=tmp_path / "out", temp_dir=tmp_path / "tmp_red",
    )

    r1 = runner.run_single_image(img, search_terms="glenohumeral shoulder joint", vi_search_terms="khớp vai")
    assert r1.status == "failed"
    assert r1.stage_statuses["A1"] == "ok"
    assert r1.stage_statuses["B"] == "failed"
    assert a1_calls == 1
    assert cp.state["total_cost_usd"] == pytest.approx(0.04)

    # Resume: A1 MUST hit cache (0 new calls, $0.00 cost), B & B_check run once
    r2 = runner.run_single_image(img, search_terms="glenohumeral shoulder joint", vi_search_terms="khớp vai")
    # Synthetic test coordinates land on white margin, so local background guard flags needs_human_review
    assert r2.status in {"completed", "needs_human_review"}
    assert any("Local background guard" in w for w in r2.warnings)
    assert a1_calls == 1  # No duplicate A1 call!
    assert cp.state["total_cost_usd"] == pytest.approx(0.09)
    ann = json.loads((tmp_path / "out" / "Chi trên" / "Khop02.annotation.json").read_text(encoding="utf-8"))
    assert ann["stage_provenance"]["A1"]["cache_hit"] is True
    assert ann["stage_provenance"]["A1"]["cost_usd"] == 0.0
