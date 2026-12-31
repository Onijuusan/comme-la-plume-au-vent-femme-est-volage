from __future__ import annotations

import os

from pathlib import Path

from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import verify_against_inventory


def test_real_73_images_and_repeated_basenames():
    cfg = load_config()
    env_audit = os.environ.get("AUDIT_RESULTS_JSON")
    audit_path = Path(env_audit) if env_audit else None
    report = verify_against_inventory(cfg, audit_json_path=audit_path if audit_path and audit_path.is_file() else None)

    assert report["total_images"] == 73
    assert report["total_matches"] is True
    assert report["breakdown"] == {"Chi trên": 17, "Chi dưới": 20, "Đầu mặt cổ": 36}
    assert report["breakdown_matches"] is True
    assert report["exact_sha256_duplicates"] == {}
    assert "Khop02.jpg" in report["repeated_basenames"]
    assert "Khop12.jpg" in report["repeated_basenames"]
    assert len(report["repeated_basenames"]["Khop02.jpg"]) == 3
    assert len(report["repeated_basenames"]["Khop12.jpg"]) == 2
    if audit_path and audit_path.is_file():
        assert report["audit_checked"] == 73
        assert report["audit_mismatches"] == []

    # Ensure identity_key (relative_path + sha256) is 100% unique
    keys = {f"{r['relative_path']}::{r['sha256']}" for r in report["records"]}
    assert len(keys) == 73
