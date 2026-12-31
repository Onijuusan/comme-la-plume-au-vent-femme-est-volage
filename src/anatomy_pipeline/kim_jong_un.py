from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class ModelSpec(BaseModel):
    model: str
    provider: str
    provider_pinned: bool = False
    service_tier: str = "standard"
    reasoning_effort: str = "medium"
    purpose: str = ""
    coordinate_generation: bool = True
    may_modify_coordinates: bool = True
    max_rounds: int | None = None
    fallback: dict[str, Any] | None = None


class BudgetConfig(BaseModel):
    currency: str = "USD"
    target_budget: float = 5.0
    reserve_budget: float = 5.0
    hard_cap: float = 10.0
    warning_at: float = 5.0
    openrouter_fee_rate: float = 0.055
    stop_if_projected_cost_exceeds_hard_cap: bool = True


class RetryConfig(BaseModel):
    transient_max_attempts: int = 3
    transient_base_delay_seconds: float = 2.0
    transient_max_delay_seconds: float = 20.0
    schema_max_retries: int = 1
    carbon_capacity_max_retries: int = 2
    carbon_capacity_base_delay_seconds: float = 3.0
    carbon_capacity_max_delay_seconds: float = 20.0
    carbon_fallback_model: str = "anthropic/claude-sonnet-5.6"
    position_repair_max_rounds: int = 1


class PipelineConfig(BaseModel):
    root: Path
    source_folders: list[str]
    expected_total: int = 73
    expected_breakdown: dict[str, int]
    expected_watermark: str = "KYD / ĐHĐN"
    source_extensions: list[str] = Field(default_factory=lambda: [".jpg", ".jpeg"])
    known_repeated_basenames: list[str] = Field(default_factory=lambda: ["Khop02.jpg", "Khop12.jpg"])
    visual_reference_file: str = "Daivai03.webp"
    visual_reference_required: bool = False
    visual_reference_missing_allow_skip: bool = True
    confirmed_pdf_overrides: dict[str, dict[str, Any]] = Field(default_factory=dict)

    output_dir: Path
    atlas_index_dir: Path
    cache_dir: Path
    checkpoint_dir: Path
    test_artifacts_dir: Path
    calibration_dir: Path
    an_idiot_sandwich_dir: Path | None = None

    prompt_version: str
    schema_version: str
    glossary_ver: str
    coordinate_adapter_version: str

    models: dict[str, ModelSpec]
    pricing: dict[str, dict[str, dict[str, float]]]

    label_min: int = 15
    label_max: int = 18
    calibration_positions: list[str]
    calibration_tolerance_px: float = 12.0
    max_dense_clusters: int = 3

    retry: RetryConfig
    budget: BudgetConfig
    a2_enabled: bool = False
    batch_api: bool = False
    jpeg_quality: int = 95
    vietnamese_font_bold_candidates: list[str]
    latin_font_italic_candidates: list[str]
    badge_font_bold_candidates: list[str]

    def resolve_source_dir(self, folder: str) -> Path:
        return self.root / folder


def default_spec_path() -> Path:
    return Path(__file__).resolve().parents[2] / "config" / "spec.yaml"


def load_config(spec_path: Path | str | None = None) -> PipelineConfig:
    path = Path(spec_path) if spec_path else default_spec_path()
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    root_override = os.environ.get("ANATOMY_PROJECT_ROOT")
    root = Path(root_override) if root_override else Path(raw["project"]["root"])
    paths = raw["paths"]
    versions = raw["versions"]
    rp = raw["retry_policy"]

    models: dict[str, ModelSpec] = {}
    for k, v in raw["models"].items():
        models[k] = ModelSpec(**v)

    retry = RetryConfig(
        transient_max_attempts=int(rp["transient_errors"]["max_attempts"]),
        transient_base_delay_seconds=float(rp["transient_errors"]["base_delay_seconds"]),
        transient_max_delay_seconds=float(rp["transient_errors"]["max_delay_seconds"]),
        schema_max_retries=int(rp["schema_errors"]["max_retries"]),
        carbon_capacity_max_retries=int(rp["carbon_capacity_errors"]["max_retries"]),
        carbon_capacity_base_delay_seconds=float(rp["carbon_capacity_errors"]["base_delay_seconds"]),
        carbon_capacity_max_delay_seconds=float(rp["carbon_capacity_errors"]["max_delay_seconds"]),
        carbon_fallback_model=str(rp["carbon_capacity_errors"]["fallback_model"]),
        position_repair_max_rounds=int(rp["position_repair"]["max_rounds"]),
    )

    if raw["pipeline"].get("batch_api", False):
        raise ValueError("Batch API is explicitly prohibited by specification.")
    if raw["pipeline"]["stages"].get("A2_enabled", False):
        raise ValueError("Stage A2 (external image search) is removed and must remain disabled.")

    qa_spec = models.get("QA")
    if qa_spec is None:
        raise ValueError("Missing required model spec 'QA'.")
    if qa_spec.coordinate_generation or qa_spec.may_modify_coordinates:
        raise ValueError("QA model must NOT generate or modify coordinates.")

    repair_spec = models.get("position_repair")
    if repair_spec is None:
        raise ValueError("Missing required model spec 'position_repair'.")
    if (repair_spec.max_rounds or 1) > 1 or retry.position_repair_max_rounds > 1:
        raise ValueError("Stage C position_repair max_rounds must be <= 1.")

    draw_spec = models.get("draw")
    if draw_spec is None:
        raise ValueError("Missing required model spec 'draw'.")

    budget_cfg = BudgetConfig(**raw["budget_guard"])
    if budget_cfg.hard_cap <= 0 or budget_cfg.hard_cap > 10.0:
        raise ValueError(
            f"budget_guard.hard_cap must be in (0, 10.0] USD (got {budget_cfg.hard_cap})."
        )
    if budget_cfg.target_budget > budget_cfg.hard_cap or budget_cfg.warning_at > budget_cfg.hard_cap:
        raise ValueError("target_budget and warning_at must not exceed hard_cap.")
    if budget_cfg.openrouter_fee_rate < 0:
        raise ValueError("openrouter_fee_rate must be non-negative.")

    label_min = int(raw["labels"]["target_min"])
    label_max = int(raw["labels"]["target_max"])
    if label_min < 1 or label_max < label_min:
        raise ValueError(f"Invalid label range [{label_min}, {label_max}].")

    if int(raw["coordinates"]["crop_policy"]["max_dense_clusters"]) > 3:
        raise ValueError("crop_policy.max_dense_clusters must be <= 3.")

    cal_dir_rel = paths.get("calibration_dir", "checkpoints/calibrations")
    quarantine_dir_rel = paths.get("an_idiot_sandwich_dir", "an_idiot_sandwich")

    return PipelineConfig(
        root=root,
        source_folders=list(raw["project"]["source_folders"]),
        expected_total=int(raw["project"]["expected_images"]["total"]),
        expected_breakdown=dict(raw["project"]["expected_images"]["breakdown"]),
        expected_watermark=str(raw["project"]["watermark"]["expected"]),
        source_extensions=[e.lower() for e in raw["inputs"]["source_images"]["extensions"]],
        known_repeated_basenames=list(raw["source_image_policy"]["known_repeated_basenames"]),
        visual_reference_file=str(raw["inputs"]["visual_reference"]["file"]),
        visual_reference_required=bool(raw["inputs"]["visual_reference"].get("required", False)),
        visual_reference_missing_allow_skip=bool(
            raw["inputs"]["visual_reference"].get("missing_allow_skip", True)
        ),
        confirmed_pdf_overrides={
            k.upper(): dict(v)
            for k, v in (raw["inputs"].get("confirmed_pdf_overrides") or {}).items()
        },
        output_dir=root / paths["output_dir"],
        atlas_index_dir=root / paths["atlas_index_dir"],
        cache_dir=root / paths["cache_dir"],
        checkpoint_dir=root / paths["checkpoint_dir"],
        test_artifacts_dir=root / paths["test_artifacts_dir"],
        calibration_dir=root / cal_dir_rel,
        an_idiot_sandwich_dir=root / quarantine_dir_rel,
        prompt_version=str(versions["prompt_version"]),
        schema_version=str(versions["schema_version"]),
        glossary_ver=str(versions["glossary_ver"]),
        coordinate_adapter_version=str(versions["coordinate_adapter_version"]),
        models=models,
        pricing=dict(raw["pricing_usd_per_1m_tokens"]),
        label_min=label_min,
        label_max=label_max,
        calibration_positions=list(raw["coordinates"]["calibration_test_positions"]),
        calibration_tolerance_px=float(raw["coordinates"]["calibration_tolerance_px"]),
        max_dense_clusters=int(raw["coordinates"]["crop_policy"]["max_dense_clusters"]),
        retry=retry,
        budget=budget_cfg,
        a2_enabled=False,
        batch_api=False,
        jpeg_quality=int(raw["output"]["jpeg_quality"]),
        vietnamese_font_bold_candidates=list(raw["output"]["vietnamese_font_bold_candidates"]),
        latin_font_italic_candidates=list(raw["output"]["latin_font_italic_candidates"]),
        badge_font_bold_candidates=list(raw["output"]["badge_font_bold_candidates"]),
    )
