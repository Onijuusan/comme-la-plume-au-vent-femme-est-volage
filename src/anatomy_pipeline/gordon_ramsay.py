from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ALLOWED_FINISH_REASONS = {"stop", "end_turn"}
TRUNCATED_FINISH_REASONS = {"length", "max_tokens", "truncated"}


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class PdfReference(StrictModel):
    pdf_filename: str = Field(min_length=1)
    pdf_sha256: str = Field(min_length=16, max_length=64)
    page_number: int = Field(ge=1)
    role: Literal["primary_anatomical_reference", "vietnamese_terminology_cross_reference", "secondary_reference"]
    matched_terms: list[str] = Field(default_factory=list)


class ReferenceReviewResponse(StrictModel):
    """Stage A1 output: anatomical reference review citing exact PDF filename & page."""

    relative_path: str = Field(min_length=1)
    anatomical_region: str = Field(min_length=1)
    view_description: str = Field(min_length=1)
    references: list[PdfReference] = Field(min_length=1)
    suggested_structures_en: list[str] = Field(default_factory=list)
    suggested_structures_vi: list[str] = Field(default_factory=list)
    conflicting_labels_flagged: list[str] = Field(default_factory=list)
    uncertain: bool = False
    uncertainty_notes: str = ""


class RawLabelItem(StrictModel):
    """Raw label returned by Stage B coordinate-generating model."""

    index: int = Field(ge=1)
    vietnamese_label: str = Field(min_length=1)
    latin_label: str = Field(min_length=1)
    raw_x: float = Field(allow_inf_nan=False)
    raw_y: float = Field(allow_inf_nan=False)
    side_preference: Literal["left", "right", "auto"] = "auto"
    confidence: float = Field(ge=0.0, le=1.0, allow_inf_nan=False)
    uncertain: bool = False
    uncertainty_reason: str | None = None
    reference_pdf_filename: str = Field(min_length=1)
    reference_page_number: int = Field(ge=1)
    crop_id: str | None = None

    @model_validator(mode="after")
    def require_reason_if_uncertain(self) -> "RawLabelItem":
        if self.uncertain and not (self.uncertainty_reason or "").strip():
            raise ValueError("Uncertain labels must include a non-empty uncertainty_reason.")
        return self


class StageBResponse(StrictModel):
    """Strict Stage B output schema. Coordinates must be in raw original pixels (not normalized)."""

    relative_path: str = Field(min_length=1)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    coordinate_space: Literal["original_image_pixels"] = "original_image_pixels"
    normalized_coordinates: Literal[False] = False
    labels: list[RawLabelItem] = Field(min_length=1)
    fewer_than_target_reason: str | None = None

    @model_validator(mode="after")
    def check_unique_indices(self) -> "StageBResponse":
        indices = [lbl.index for lbl in self.labels]
        if len(indices) != len(set(indices)):
            raise ValueError("Duplicate label indices detected.")
        return self


class QAIssue(StrictModel):
    """Stage B_check QA finding. QA MUST NOT generate or modify coordinates."""

    label_index: int = Field(ge=1)
    issue_type: Literal[
        "anatomical_target_mismatch",
        "coordinate_drift",
        "bilingual_inconsistency",
        "label_ambiguity",
        "uncertain_flag_missing",
        "other",
    ]
    severity: Literal["low", "medium", "high"]
    description: str = Field(min_length=1)
    recommend_repair: bool = False
    recommend_human_review: bool = False


class QAResponse(StrictModel):
    """Independent QA response (openai/gpt-6.2-sol). Forbids coordinate fields."""

    relative_path: str = Field(min_length=1)
    overall_status: Literal["pass", "needs_repair", "needs_human_review"]
    anatomical_plausibility_ok: bool
    label_consistency_ok: bool
    coordinate_validity_ok: bool
    issues: list[QAIssue] = Field(default_factory=list)
    summary: str = Field(min_length=1)


class RepairedPosition(StrictModel):
    label_index: int = Field(ge=1)
    raw_x: float = Field(allow_inf_nan=False)
    raw_y: float = Field(allow_inf_nan=False)
    reason: str = Field(min_length=1)
    uncertain: bool = False
    uncertainty_reason: str | None = None


class RepairResponse(StrictModel):
    """Stage C position repair response (anthropic/claude-opus-5.6, max 1 round)."""

    relative_path: str = Field(min_length=1)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    coordinate_space: Literal["original_image_pixels"] = "original_image_pixels"
    normalized_coordinates: Literal[False] = False
    updates: list[RepairedPosition] = Field(default_factory=list)
    unresolved_indices: list[int] = Field(default_factory=list)


class CalibrationPoint(StrictModel):
    position_name: Literal["top_left", "top_right", "bottom_left", "bottom_right", "center"]
    raw_x: float = Field(allow_inf_nan=False)
    raw_y: float = Field(allow_inf_nan=False)


class CalibrationResponse(StrictModel):
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    coordinate_space: Literal["original_image_pixels"] = "original_image_pixels"
    points: list[CalibrationPoint] = Field(min_length=5, max_length=5)


class CanonicalLabel(StrictModel):
    """Post-adapter canonical label guaranteed inside original image pixel bounds."""

    index: int = Field(ge=1)
    vietnamese_label: str = Field(min_length=1)
    latin_label: str = Field(min_length=1)
    x: int = Field(ge=0)
    y: int = Field(ge=0)
    side_preference: Literal["left", "right", "auto"] = "auto"
    confidence: float = Field(ge=0.0, le=1.0)
    uncertain: bool = False
    uncertainty_reason: str = ""
    reference_pdf_filename: str = Field(min_length=1)
    reference_page_number: int = Field(ge=1)
    repaired_in_stage_c: bool = False


class ProvenanceRecord(StrictModel):
    model: str
    provider: str
    service_tier: str
    reasoning_effort: str
    finish_reason: str
    fallback_used: bool = False
    fallback_reason: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    cost_usd: float = 0.0
    cache_hit: bool = False


class AnnotationOutput(StrictModel):
    source_relative_path: str
    source_sha256: str
    image_width: int
    image_height: int
    watermark_expected: str
    watermark_preserved: bool
    labels: list[CanonicalLabel]
    label_count_validation: dict[str, Any]
    references: list[PdfReference]
    uncertainty_flags: list[dict[str, Any]]
    stage_provenance: dict[str, ProvenanceRecord]
    coordinate_adapter_used: str
    coordinate_adapter_version: str
    prompt_version: str
    schema_version: str
    glossary_ver: str
    layout_checks: dict[str, Any]
    total_cost_usd: float


class ReviewLog(StrictModel):
    source_relative_path: str
    source_sha256: str
    status: Literal["completed", "completed_with_warnings", "needs_human_review", "failed"]
    stage_statuses: dict[str, str]
    qa_summary: dict[str, Any] | None = None
    repair_rounds_used: int = 0
    layout_retries_used: int = 0
    warnings: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
    total_cost_usd: float = 0.0
    output_image_path: str | None = None
    output_json_path: str | None = None


class ValidationErrorDetail(ValueError):
    """Raised when response JSON, finish_reason, schema, or bounds validation fails."""


def validate_finish_reason(finish_reason: str | None) -> str:
    if not finish_reason:
        raise ValidationErrorDetail("Missing model finish_reason.")
    norm = finish_reason.strip().lower()
    if norm in TRUNCATED_FINISH_REASONS:
        raise ValidationErrorDetail(f"Truncated model response rejected (finish_reason={finish_reason!r}).")
    if norm not in ALLOWED_FINISH_REASONS:
        raise ValidationErrorDetail(f"Unexpected model finish_reason={finish_reason!r}; rejected.")
    return norm


def extract_json_object(raw_text: str) -> str:
    """Strictly extract JSON object without guessing/repairing malformed JSON."""
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3 and lines[0].startswith("```") and lines[-1].strip() == "```":
            text = "\n".join(lines[1:-1]).strip()
    return text


def parse_strict_response(
    raw_text: str,
    model_cls: type[StrictModel],
    finish_reason: str | None,
) -> StrictModel:
    validate_finish_reason(finish_reason)
    cleaned = extract_json_object(raw_text)
    if not cleaned:
        raise ValidationErrorDetail("Empty model response text.")
    try:
        payload = json.loads(
            cleaned,
            parse_constant=lambda c: (_ for _ in ()).throw(
                ValueError(f"Non-standard JSON numeric constant rejected: {c}")
            ),
        )
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValidationErrorDetail(f"Invalid JSON response: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValidationErrorDetail("Expected JSON object at top level.")
    try:
        return model_cls.model_validate(payload)
    except Exception as exc:
        raise ValidationErrorDetail(f"Schema validation failed for {model_cls.__name__}: {exc}") from exc


def validate_stage_b_post_response(
    resp: StageBResponse,
    expected_width: int,
    expected_height: int,
    target_min: int = 15,
    target_max: int = 18,
    min_bounds_margin: float = 0.0,
) -> dict[str, Any]:
    """Post-response validation for dimensions, label count, language, and coordinate bounds.

    Note: target_min is post-response validation; force_fill=False, so fewer labels are
    accepted if a reason is provided or uncertain labels are flagged.
    """
    if resp.image_width != expected_width or resp.image_height != expected_height:
        raise ValidationErrorDetail(
            f"Dimension mismatch: model reported {resp.image_width}x{resp.image_height}, "
            f"actual original is {expected_width}x{expected_height}."
        )

    warnings: list[str] = []
    count = len(resp.labels)
    if count < target_min:
        if (resp.fewer_than_target_reason or "").strip() or any(lbl.uncertain for lbl in resp.labels):
            warnings.append(
                f"Label count {count} below target_min {target_min}, accepted (no force-fill): "
                f"{resp.fewer_than_target_reason or 'uncertain labels flagged'}."
            )
        else:
            raise ValidationErrorDetail(
                f"Label count {count} below target_min {target_min} without fewer_than_target_reason "
                "or uncertainty flag."
            )
    if count > target_max:
        warnings.append(f"Label count {count} exceeds target_max {target_max}; review recommended.")

    for lbl in resp.labels:
        # Detect suspiciously normalized coordinates (all <= 1.0 when image is large)
        if not (min_bounds_margin <= lbl.raw_x < expected_width - min_bounds_margin):
            raise ValidationErrorDetail(
                f"Label {lbl.index} raw_x={lbl.raw_x} out of bounds [0, {expected_width})."
            )
        if not (min_bounds_margin <= lbl.raw_y < expected_height - min_bounds_margin):
            raise ValidationErrorDetail(
                f"Label {lbl.index} raw_y={lbl.raw_y} out of bounds [0, {expected_height})."
            )
        if not lbl.vietnamese_label.strip() or not lbl.latin_label.strip():
            raise ValidationErrorDetail(f"Label {lbl.index} missing Vietnamese or Latin field.")

    if expected_width >= 100 and expected_height >= 100:
        if all(0.0 <= lbl.raw_x <= 1.0 and 0.0 <= lbl.raw_y <= 1.0 for lbl in resp.labels):
            raise ValidationErrorDetail(
                "All coordinates fall within [0, 1]; normalized coordinates are prohibited."
            )

    return {
        "count": count,
        "target_min": target_min,
        "target_max": target_max,
        "within_target_range": target_min <= count <= target_max,
        "uncertain_count": sum(1 for lbl in resp.labels if lbl.uncertain),
        "warnings": warnings,
    }
