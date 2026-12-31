from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from anatomy_pipeline.pokeball import REQUIRED_CACHE_KEY_FIELDS, AtomicCache, CacheKey
from anatomy_pipeline.see_you_again import CheckpointStore


def _base_key() -> CacheKey:
    return CacheKey(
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


def test_cache_requires_all_13_fields_and_forbids_basename(tmp_path: Path):
    cache = AtomicCache(tmp_path / "cache")
    k1 = _base_key()
    assert len(REQUIRED_CACHE_KEY_FIELDS) == 13

    cache.set("B", k1, {"ok": True})
    assert cache.get("B", k1) == {"ok": True}

    # Same basename, different relative_path & sha -> cache MISS
    k_other = replace(k1, relative_path="Chi dưới/Khop02.jpg", image_sha256="C" * 64)
    assert cache.get("B", k_other) is None

    # Every single one of the 13 fields invalidates the cache when changed
    for field_name in REQUIRED_CACHE_KEY_FIELDS:
        val = getattr(k1, field_name)
        mutated = replace(k1, **{field_name: f"{val}_v2"})
        assert cache.get("B", mutated) is None, f"Changing {field_name} did not invalidate cache!"

    # Bare basename MUST be rejected
    bad_key = replace(k1, relative_path="Khop02.jpg")
    with pytest.raises(ValueError, match="basename"):
        bad_key.digest()


def test_checkpoint_atomic_resume_and_collision_safety(tmp_path: Path):
    cp_path = tmp_path / "checkpoints" / "state.json"
    cp = CheckpointStore(cp_path)
    cp.mark_stage("Chi trên/Khop02.jpg", "1111" * 16, "A1", "ok", cost_usd=0.05)
    cp.mark_completed("Chi trên/Khop02.jpg", "1111" * 16, status="completed", output_image="out1.jpg")
    cp.mark_failed("Chi dưới/Khop02.jpg", "2222" * 16, "B", "timeout")

    # Reload from disk to verify atomic persistence
    cp2 = CheckpointStore(cp_path)
    assert cp2.is_completed("Chi trên/Khop02.jpg", "1111" * 16) is True
    assert cp2.is_completed("Chi dưới/Khop02.jpg", "2222" * 16) is False
    assert cp2.get_stage_status("Chi trên/Khop02.jpg", "1111" * 16, "A1") == "ok"
    assert cp2.get_stage_status("Chi dưới/Khop02.jpg", "2222" * 16, "B") == "failed"
    assert cp2.state["total_cost_usd"] == pytest.approx(0.05)
    assert cp2.state["pilot_accepted"] is False
    cp2.record_pilot_acceptance(True)
    assert CheckpointStore(cp_path).state["pilot_accepted"] is True
