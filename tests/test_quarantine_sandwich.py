from __future__ import annotations

import json
from pathlib import Path

from anatomy_pipeline import load_paimon
from anatomy_pipeline.atlas_index import AtlasIndex
from anatomy_pipeline.budget import BudgetGuard
from anatomy_pipeline.gordon_ramsay import ValidationErrorDetail
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.llm_client import SynchronousLLMClient
from anatomy_pipeline.pokeball import AtomicCache
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import SourceImageRecord, compute_sha256
from anatomy_pipeline.see_you_again import CheckpointStore

paimon = load_paimon()
PipelineRunner = paimon.PipelineRunner


def test_failed_validation_quarantines_copy_and_error_json_without_moving_source(
    tmp_path: Path, monkeypatch
) -> None:
    src_dir = tmp_path / "Chi trên"
    src_dir.mkdir(parents=True)
    src_img = src_dir / "BadSample01.jpg"
    src_img.write_bytes(b"fake-image-bytes")

    quarantine_dir = tmp_path / "an_idiot_sandwich"
    cfg = load_config().model_copy(
        update={
            "root": tmp_path,
            "output_dir": tmp_path / "output",
            "cache_dir": tmp_path / "cache",
            "checkpoint_dir": tmp_path / "checkpoints",
            "atlas_index_dir": tmp_path / "atlas_index",
            "an_idiot_sandwich_dir": quarantine_dir,
        }
    )

    img_record = SourceImageRecord(
        relative_path="Chi trên/BadSample01.jpg",
        folder="Chi trên",
        basename="BadSample01.jpg",
        sha256=compute_sha256(src_img),
        file_size=src_img.stat().st_size,
        width=100,
        height=100,
        format="JPEG",
        mode="RGB",
    )

    def fail_stage_a1(*args, **kwargs):
        raise ValidationErrorDetail("Invalid JSON schema from gordon_ramsay")

    monkeypatch.setattr(paimon, "run_stage_a1", fail_stage_a1)

    runner = PipelineRunner(
        cfg=cfg,
        atlas_index=AtlasIndex(tmp_path / "atlas_index" / "atlas.sqlite"),
        client=SynchronousLLMClient(cfg, allow_paid_calls=False),
        cache=AtomicCache(tmp_path / "cache"),
        checkpoint=CheckpointStore(tmp_path / "checkpoints" / "state.json"),
        budget=BudgetGuard(config=cfg.budget, pricing=cfg.pricing),
    )

    rlog = runner.run_single_image(img_record, search_terms="deltoid")

    assert rlog.status == "failed"
    assert any("ValidationErrorDetail" in e for e in rlog.errors)

    # Original source file must remain untouched
    assert src_img.is_file()
    assert src_img.read_bytes() == b"fake-image-bytes"

    # Quarantine copy and .error.json must be auto-created inside an_idiot_sandwich/
    copied_img = quarantine_dir / "Chi trên" / "BadSample01.jpg"
    error_json = quarantine_dir / "Chi trên" / "BadSample01.jpg.error.json"
    assert copied_img.is_file()
    assert copied_img.read_bytes() == b"fake-image-bytes"
    assert error_json.is_file()

    payload = json.loads(error_json.read_text(encoding="utf-8"))
    assert payload["error_type"] == "ValidationErrorDetail"
    assert "Invalid JSON schema from gordon_ramsay" in payload["error_message"]
    assert payload["source_relative_path"] == "Chi trên/BadSample01.jpg"
    assert payload["stage"] == "A1"
    assert payload["timestamp"]
    assert payload["copied_file"] == str(copied_img)
