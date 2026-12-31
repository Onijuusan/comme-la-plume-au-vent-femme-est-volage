from __future__ import annotations

import json

import pytest

from anatomy_pipeline.gordon_ramsay import (
    QAResponse,
    StageBResponse,
    ValidationErrorDetail,
    parse_strict_response,
    validate_stage_b_post_response,
)


def _sample_label(idx: int, x: float = 250.0, y: float = 300.0, uncertain: bool = False):
    return {
        "index": idx,
        "vietnamese_label": f"Cơ nhị đầu cánh tay {idx}",
        "latin_label": f"M. biceps brachii {idx}",
        "raw_x": x,
        "raw_y": y,
        "side_preference": "auto",
        "confidence": 0.65 if uncertain else 0.92,
        "uncertain": uncertain,
        "uncertainty_reason": "Boundary partially obscured" if uncertain else "",
        "reference_pdf_filename": "GP - Atlas tiếng Anh.pdf",
        "reference_page_number": 412,
    }


def test_valid_stage_b_and_post_validation():
    payload = {
        "relative_path": "Chi trên/Khop02.jpg",
        "image_width": 1080,
        "image_height": 1082,
        "coordinate_space": "original_image_pixels",
        "normalized_coordinates": False,
        "labels": [_sample_label(i, x=100 + i * 30, y=120 + i * 25) for i in range(1, 16)],
    }
    resp = parse_strict_response(json.dumps(payload), StageBResponse, finish_reason="stop")
    assert isinstance(resp, StageBResponse)
    val = validate_stage_b_post_response(resp, 1080, 1082, target_min=15, target_max=18)
    assert val["within_target_range"] is True
    assert val["count"] == 15


def test_reject_truncated_and_invalid_json():
    payload = json.dumps({"relative_path": "a/b.jpg"})
    with pytest.raises(ValidationErrorDetail, match="Truncated"):
        parse_strict_response(payload, StageBResponse, finish_reason="length")
    with pytest.raises(ValidationErrorDetail, match="Missing model finish_reason"):
        parse_strict_response(payload, StageBResponse, finish_reason=None)
    with pytest.raises(ValidationErrorDetail, match="Invalid JSON"):
        parse_strict_response("{not valid json", StageBResponse, finish_reason="stop")


def test_reject_normalized_coordinates_and_oob():
    norm_payload = {
        "relative_path": "Chi trên/Khop02.jpg",
        "image_width": 1080,
        "image_height": 1082,
        "coordinate_space": "original_image_pixels",
        "normalized_coordinates": False,
        "labels": [_sample_label(i, x=0.25, y=0.55) for i in range(1, 16)],
    }
    resp = parse_strict_response(json.dumps(norm_payload), StageBResponse, finish_reason="stop")
    with pytest.raises(ValidationErrorDetail, match="normalized coordinates are prohibited"):
        validate_stage_b_post_response(resp, 1080, 1082)

    oob_payload = {
        "relative_path": "Chi trên/Khop02.jpg",
        "image_width": 1080,
        "image_height": 1082,
        "coordinate_space": "original_image_pixels",
        "normalized_coordinates": False,
        "labels": [_sample_label(i, x=1500.0 if i == 1 else 200.0, y=300.0) for i in range(1, 16)],
    }
    resp_oob = parse_strict_response(json.dumps(oob_payload), StageBResponse, finish_reason="stop")
    with pytest.raises(ValidationErrorDetail, match="out of bounds"):
        validate_stage_b_post_response(resp_oob, 1080, 1082)


def test_allow_fewer_labels_when_uncertain_no_force_fill():
    payload = {
        "relative_path": "Chi trên/Khop02.jpg",
        "image_width": 1080,
        "image_height": 1082,
        "coordinate_space": "original_image_pixels",
        "normalized_coordinates": False,
        "labels": [_sample_label(i, x=200 + i * 20, y=200 + i * 20, uncertain=(i == 1)) for i in range(1, 11)],
        "fewer_than_target_reason": "Only 10 structures clearly visible in this view.",
    }
    resp = parse_strict_response(json.dumps(payload), StageBResponse, finish_reason="stop")
    val = validate_stage_b_post_response(resp, 1080, 1082, target_min=15, target_max=18)
    assert val["count"] == 10
    assert val["within_target_range"] is False
    assert val["warnings"]


def test_uncertain_label_requires_reason():
    bad = _sample_label(1, uncertain=True)
    bad["uncertainty_reason"] = ""
    payload = {
        "relative_path": "Chi trên/Khop02.jpg",
        "image_width": 1080,
        "image_height": 1082,
        "coordinate_space": "original_image_pixels",
        "normalized_coordinates": False,
        "labels": [bad],
    }
    with pytest.raises(ValidationErrorDetail, match="uncertainty_reason"):
        parse_strict_response(json.dumps(payload), StageBResponse, finish_reason="stop")


def test_qa_schema_forbids_coordinate_fields():
    payload = {
        "relative_path": "Chi trên/Khop02.jpg",
        "overall_status": "needs_repair",
        "anatomical_plausibility_ok": True,
        "label_consistency_ok": True,
        "coordinate_validity_ok": False,
        "issues": [
            {
                "label_index": 3,
                "issue_type": "coordinate_drift",
                "severity": "high",
                "description": "Dot sits slightly lateral to tendon.",
                "recommend_repair": True,
                "raw_x": 450,  # FORBIDDEN extra field!
            }
        ],
        "summary": "Needs coordinate repair on label 3.",
    }
    with pytest.raises(ValidationErrorDetail, match="Schema validation failed"):
        parse_strict_response(json.dumps(payload), QAResponse, finish_reason="stop")
