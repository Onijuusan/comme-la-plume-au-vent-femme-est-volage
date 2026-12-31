from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .atlas_index import AtlasIndex
from .budget import BudgetGuard
from .pokeball import AtomicCache, CacheKey
from .kim_jong_un import ModelSpec, PipelineConfig
from .icbm import (
    BaseCoordinateAdapter,
    CropTransform,
    ResizeTransform,
    create_adapter_for_model,
)
from .quill_of_acceptance_and_book_of_admittance import SourceImageRecord
from .llm_client import (
    LLMCallResult,
    SchemaRetryExhaustedError,
    SynchronousLLMClient,
    encode_image_data_url,
)
from .renderer import render_annotated_image, render_red_dot_verification
from .gordon_ramsay import (
    AnnotationOutput,
    CanonicalLabel,
    PdfReference,
    ProvenanceRecord,
    QAResponse,
    ReferenceReviewResponse,
    RepairResponse,
    StageBResponse,
    StrictModel,
    ValidationErrorDetail,
    parse_strict_response,
    validate_stage_b_post_response,
)
from .visual_retrieval import VisualRetriever


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest().upper()


def _schema_json(model_cls: type[StrictModel]) -> str:
    """Return exact Pydantic JSON schema string to embed directly in LLM prompts."""
    return json.dumps(model_cls.model_json_schema(), ensure_ascii=False)


def _make_cache_key(
    cfg: PipelineConfig,
    img: SourceImageRecord,
    spec: ModelSpec,
    ref_sha256: str,
    resize: ResizeTransform | None = None,
    crop: CropTransform | None = None,
) -> CacheKey:
    return CacheKey(
        image_sha256=img.sha256,
        relative_path=img.relative_path,
        model=spec.model,
        provider=spec.provider,
        prompt_version=cfg.prompt_version,
        schema_version=cfg.schema_version,
        glossary_ver=cfg.glossary_ver,
        service_tier=spec.service_tier,
        reasoning_effort=spec.reasoning_effort,
        resize_transform=resize.to_cache_token() if resize else "identity",
        crop_transform=crop.to_cache_token() if crop else "none",
        ref_sha256=ref_sha256 or "none",
        coordinate_adapter_version=cfg.coordinate_adapter_version,
    )


def _stage_token_estimate(stage_name: str) -> tuple[int, int]:
    profiles = {
        "A1": (3500, 1100),
        "B": (4500, 2400),
        "B_check": (4200, 900),
        "C": (4800, 1400),
        "C_check": (4200, 900),
    }
    return profiles.get(stage_name, (4000, 1500))


def _call_with_schema_retry(
    cfg: PipelineConfig,
    client: SynchronousLLMClient,
    budget: BudgetGuard,
    img: SourceImageRecord,
    stage_name: str,
    spec: ModelSpec,
    messages: list[dict[str, Any]],
    model_cls: type[StrictModel],
    allow_fallback: bool = False,
    max_tokens: int = 4096,
) -> tuple[StrictModel, LLMCallResult, float]:
    """Call LLM and validate strict JSON/schema/finish_reason with max `schema_max_retries` retries."""
    max_schema_retries = cfg.retry.schema_max_retries
    total_cost = 0.0
    last_err: Exception | None = None
    est_in, est_out = _stage_token_estimate(stage_name)

    for attempt in range(max_schema_retries + 1):
        est_cost = budget.estimate_call_cost(spec.model, spec.service_tier, est_in, est_out)
        budget.check_projected(est_cost, label=f"{img.relative_path}:{stage_name}")

        cur_messages = list(messages)
        if attempt > 0 and last_err is not None:
            cur_messages.append(
                {
                    "role": "user",
                    "content": (
                        f"Your previous response failed strict validation ({last_err}). "
                        "Return ONLY a valid complete JSON object matching the exact schema."
                    ),
                }
            )

        res = client.call_with_policy(
            spec=spec,
            messages=cur_messages,
            max_tokens=max_tokens,
            temperature=0.0,
            allow_fallback=allow_fallback,
            stage_name=stage_name,
        )
        cost = budget.record(
            relative_path=img.relative_path,
            stage=stage_name,
            model=res.model,
            service_tier=res.service_tier,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cached_tokens=res.cached_tokens,
            cost_usd=res.reported_cost_usd,
        )
        total_cost = round(total_cost + cost, 6)

        try:
            parsed = parse_strict_response(res.text, model_cls, res.finish_reason)
            return parsed, res, total_cost
        except ValidationErrorDetail as exc:
            last_err = exc
            if attempt >= max_schema_retries:
                raise SchemaRetryExhaustedError(
                    f"Stage {stage_name} failed strict schema validation after "
                    f"{attempt + 1} attempts: {exc}"
                ) from exc

    raise SchemaRetryExhaustedError(f"Stage {stage_name} exhausted schema retries.")


def stage_a2_disabled() -> None:
    """Explicit guard enforcing removal of Stage A2 (external image search / SerpApi / Google Lens)."""
    raise RuntimeError(
        "Stage A2 (external image search) has been removed from this pipeline and is permanently disabled."
    )


def run_stage_a1(
    cfg: PipelineConfig,
    img: SourceImageRecord,
    img_path: Path,
    atlas_index: AtlasIndex,
    client: SynchronousLLMClient,
    cache: AtomicCache,
    budget: BudgetGuard,
    search_terms: str,
    vi_search_terms: str = "",
    visual_retriever: VisualRetriever | None = None,
    candidate_rendered_pages: list[dict[str, Any]] | None = None,
) -> tuple[ReferenceReviewResponse, ProvenanceRecord, str]:
    """Stage A1: Bilingual atlas retrieval + optional SIFT candidate retrieval + Opus 5.6 review."""
    bilingual = atlas_index.search_bilingual(
        en_query=search_terms,
        vi_query=vi_search_terms,
        region_folder=img.folder,
        limit_en=4,
        limit_vi=3,
    )
    hits = bilingual["en_hits"] + bilingual["vi_hits"]
    visual_candidates: list[dict[str, Any]] = []
    if visual_retriever and candidate_rendered_pages:
        ranked = visual_retriever.rank_candidates(img_path, candidate_rendered_pages, top_k=3)
        visual_candidates = [
            {
                "pdf_filename": c.pdf_filename,
                "page_number": c.page_number,
                "ransac_inliers": c.ransac_inliers,
                "good_matches": c.good_matches,
                "inlier_ratio": c.inlier_ratio,
                "is_anatomical_proof": False,
            }
            for c in ranked
        ]

    ref_context = {
        "text_hits": hits,
        "en_hits": bilingual["en_hits"],
        "vi_hits": bilingual["vi_hits"],
        "vi_toc_gap_warning": bilingual["vi_toc_gap_warning"],
        "retrieval_warnings": bilingual["warnings"],
        "visual_candidates": visual_candidates,
    }
    ref_sha = _sha256_text(json.dumps(ref_context, sort_keys=True, ensure_ascii=False))
    spec = cfg.models["A1_reference_review"]
    ck = _make_cache_key(cfg, img, spec, ref_sha256=ref_sha)
    cached = cache.get("A1", ck)
    if cached is not None:
        resp = ReferenceReviewResponse.model_validate(cached["response"])
        prov = ProvenanceRecord(**{**cached["provenance"], "cache_hit": True, "cost_usd": 0.0})
        return resp, prov, ref_sha

    prompt = (
        "You are an anatomy atlas reference reviewer. Prefer Netter English 8th Edition as primary "
        "anatomical reference and Netter Vietnamese 5th Edition (2007) for Vietnamese terminology. "
        "Never treat visual similarity as anatomical proof. Do not mix conflicting labels without flagging. "
        f"Image relative_path: {img.relative_path} ({img.width}x{img.height} px).\n"
        f"Local Atlas Index hits (JSON): {json.dumps(ref_context, ensure_ascii=False)}\n"
        "Every item in `references` MUST include exact keys: `pdf_filename`, `pdf_sha256`, `page_number`, "
        "`role` (one of 'primary_anatomical_reference', 'vietnamese_terminology_cross_reference', "
        "'secondary_reference'), and `matched_terms`.\n"
        "Do NOT add extra keys. Return ONLY a valid JSON object strictly matching this JSON Schema:\n"
        f"{_schema_json(ReferenceReviewResponse)}"
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}},
            ],
        }
    ]
    parsed, res, cost = _call_with_schema_retry(
        cfg, client, budget, img, "A1", spec, messages, ReferenceReviewResponse
    )
    assert isinstance(parsed, ReferenceReviewResponse)
    prov = ProvenanceRecord(
        model=res.model,
        provider=res.provider,
        service_tier=res.service_tier,
        reasoning_effort=res.reasoning_effort,
        finish_reason=res.finish_reason or "unknown",
        fallback_used=res.fallback_used,
        fallback_reason=res.fallback_reason,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        cached_tokens=res.cached_tokens,
        cost_usd=cost,
        cache_hit=False,
    )
    cache.set("A1", ck, {"response": parsed.model_dump(), "provenance": prov.model_dump()})
    return parsed, prov, ref_sha


def run_stage_b(
    cfg: PipelineConfig,
    img: SourceImageRecord,
    img_path: Path,
    ref_review: ReferenceReviewResponse,
    ref_sha: str,
    client: SynchronousLLMClient,
    cache: AtomicCache,
    budget: BudgetGuard,
    adapters: dict[str, BaseCoordinateAdapter],
    require_verified_adapter: bool = True,
    crop: CropTransform | None = None,
) -> tuple[list[CanonicalLabel], dict[str, Any], ProvenanceRecord, str]:
    """Stage B: Label & raw original-pixel coordinate generation via Carbon (with logged Sonnet fallback)."""
    spec = cfg.models["draw"]
    ck = _make_cache_key(cfg, img, spec, ref_sha256=ref_sha, crop=crop)
    expected_w = crop.crop_width if crop else img.width
    expected_h = crop.crop_height if crop else img.height
    cached = cache.get("B", ck)
    if cached is not None:
        raw_resp = StageBResponse.model_validate(cached["response"])
        prov = ProvenanceRecord(**{**cached["provenance"], "cache_hit": True, "cost_usd": 0.0})
        adapter = adapters.get(prov.model) or adapters.get(cached.get("adapter_name", ""))
        if adapter is None:
            adapter = create_adapter_for_model(
                prov.model, adapter_version=cfg.coordinate_adapter_version, verified=False
            )
        adapter.assert_model_allowed(prov.model)
        labels = _apply_adapter_stage_b(
            raw_resp, prov.model, adapter, img, require_verified=require_verified_adapter, crop=crop
        )
        validation = validate_stage_b_post_response(
            raw_resp, expected_w, expected_h, cfg.label_min, cfg.label_max
        )
        return labels, validation, prov, adapter.adapter_name

    prompt = (
        "Generate bilingual anatomical labels (Vietnamese + Latin) and exact raw pixel coordinates "
        "on the provided image (NOT normalized [0,1]).\n"
        f"relative_path: {img.relative_path}\n"
        f"image_width: {expected_w}, image_height: {expected_h}\n"
        f"Target label count: {cfg.label_min}-{cfg.label_max}. Do NOT force-fill uncertain structures; "
        "if fewer than 15 are certain, include fewer and set `fewer_than_target_reason`. "
        "Flag every uncertain label with `uncertain`: true and a non-empty `uncertainty_reason` "
        "(use null or \"\" when certain).\n"
        "Use EXACT field names for every item in `labels`: `index`, `vietnamese_label`, `latin_label`, "
        "`raw_x`, `raw_y`, `side_preference`, `confidence`, `uncertain`, `uncertainty_reason`, "
        "`reference_pdf_filename`, `reference_page_number`, `crop_id`.\n"
        "CRITICAL COORDINATE CHECK: Every `(raw_x, raw_y)` MUST land directly on visible anatomical "
        "tissue/bone/vessel/ligament — NEVER on blank white background margins. Keep Vietnamese and "
        "Latin qualifiers consistent (e.g., if Vietnamese includes '(mặt cắt)', reflect that in Latin "
        "or omit it from both).\n"
        "FORBIDDEN aliases (do NOT use): `label_vi`, `label_latin`, `x`, `y`.\n"
        f"Approved atlas references (Stage A1): {json.dumps(ref_review.model_dump(), ensure_ascii=False)}\n"
        "Do NOT add extra keys. Return ONLY a valid JSON object strictly matching this JSON Schema:\n"
        f"{_schema_json(StageBResponse)}"
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}},
            ],
        }
    ]
    parsed, res, cost = _call_with_schema_retry(
        cfg, client, budget, img, "B", spec, messages, StageBResponse, allow_fallback=True, max_tokens=12288
    )
    assert isinstance(parsed, StageBResponse)

    validation = validate_stage_b_post_response(
        parsed, expected_w, expected_h, cfg.label_min, cfg.label_max
    )

    # STRICT model-specific adapter selection (never use Carbon's adapter for Claude or vice versa!)
    adapter = adapters.get(res.model) or create_adapter_for_model(
        res.model, adapter_version=cfg.coordinate_adapter_version, verified=False
    )
    adapter.assert_model_allowed(res.model)
    labels = _apply_adapter_stage_b(
        parsed, res.model, adapter, img, require_verified=require_verified_adapter, crop=crop
    )
    prov = ProvenanceRecord(
        model=res.model,
        provider=res.provider,
        service_tier=res.service_tier,
        reasoning_effort=res.reasoning_effort,
        finish_reason=res.finish_reason or "unknown",
        fallback_used=res.fallback_used,
        fallback_reason=res.fallback_reason,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        cached_tokens=res.cached_tokens,
        cost_usd=cost,
        cache_hit=False,
    )
    # Store under the ACTUAL responding model's cache key so a Sonnet fallback response
    # NEVER pollutes Carbon's cache slot; when Carbon recovers, a fresh Carbon request runs.
    if res.model != spec.model or res.provider != spec.provider or res.service_tier != spec.service_tier:
        actual_spec = ModelSpec(
            model=res.model,
            provider=res.provider,
            provider_pinned=spec.provider_pinned,
            service_tier=res.service_tier,
            reasoning_effort=res.reasoning_effort,
        )
        store_ck = _make_cache_key(cfg, img, actual_spec, ref_sha256=ref_sha, crop=crop)
    else:
        store_ck = ck

    cache.set(
        "B",
        store_ck,
        {
            "response": parsed.model_dump(),
            "provenance": prov.model_dump(),
            "adapter_name": adapter.adapter_name,
            "model_id": res.model,
        },
    )
    return labels, validation, prov, adapter.adapter_name


def _apply_adapter_stage_b(
    resp: StageBResponse,
    model_id: str,
    adapter: BaseCoordinateAdapter,
    img: SourceImageRecord,
    require_verified: bool,
    crop: CropTransform | None = None,
) -> list[CanonicalLabel]:
    out: list[CanonicalLabel] = []
    for lbl in resp.labels:
        px, py = adapter.to_original_pixels(
            model_id=model_id,
            raw_x=lbl.raw_x,
            raw_y=lbl.raw_y,
            reported_width=resp.image_width,
            reported_height=resp.image_height,
            original_width=img.width,
            original_height=img.height,
            crop=crop,
            require_verified=require_verified,
        )
        out.append(
            CanonicalLabel(
                index=lbl.index,
                vietnamese_label=lbl.vietnamese_label,
                latin_label=lbl.latin_label,
                x=px,
                y=py,
                side_preference=lbl.side_preference,
                confidence=lbl.confidence,
                uncertain=lbl.uncertain,
                uncertainty_reason=lbl.uncertainty_reason or "",
                reference_pdf_filename=lbl.reference_pdf_filename,
                reference_page_number=lbl.reference_page_number,
                repaired_in_stage_c=False,
            )
        )
    return out


def run_stage_b_check(
    cfg: PipelineConfig,
    img: SourceImageRecord,
    img_path: Path,
    labels: list[CanonicalLabel],
    ref_sha: str,
    temp_red_dot_path: Path,
    client: SynchronousLLMClient,
    cache: AtomicCache,
    budget: BudgetGuard,
    stage_name: str = "B_check",
) -> tuple[QAResponse, ProvenanceRecord, Path]:
    """Stage B_check / C_check: Independent QA via openai/gpt-6.2-sol using red-dot marker image (NO label text).

    QA MUST NOT generate or modify coordinates.
    """
    spec = cfg.models["QA"]
    if spec.coordinate_generation or spec.may_modify_coordinates:
        raise RuntimeError("Policy violation: QA model must NOT generate or modify coordinates.")

    render_red_dot_verification(
        img_path, labels, temp_red_dot_path, badge_bold_fonts=cfg.badge_font_bold_candidates
    )
    label_hash = _sha256_text(json.dumps([l.model_dump() for l in labels], sort_keys=True, ensure_ascii=False))
    ck = _make_cache_key(cfg, img, spec, ref_sha256=f"{ref_sha}:{stage_name}:{label_hash}")
    cached = cache.get(stage_name, ck)
    if cached is not None:
        resp = QAResponse.model_validate(cached["response"])
        prov = ProvenanceRecord(**{**cached["provenance"], "cache_hit": True, "cost_usd": 0.0})
        return resp, prov, temp_red_dot_path

    prompt = (
        "You are an independent anatomy QA reviewer. Inspect the red-dot verification image "
        "(numbered red dots 1..N only, no anatomical label text) alongside the label table below. "
        "Match each numbered dot to its corresponding label index and check anatomical plausibility, "
        "bilingual (Vietnamese/Latin) consistency, and coordinate validity. "
        "STRICTLY DO NOT output or suggest numeric x/y coordinates or any extra keys.\n"
        f"relative_path: {img.relative_path}\n"
        f"Labels: {json.dumps([l.model_dump() for l in labels], ensure_ascii=False)}\n"
        "Use EXACT keys for `issues` items: `label_index`, `issue_type`, `severity`, `description`, "
        "`recommend_repair`, `recommend_human_review`.\n"
        "Return ONLY a valid JSON object strictly matching this JSON Schema:\n"
        f"{_schema_json(QAResponse)}"
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": encode_image_data_url(temp_red_dot_path)}},
            ],
        }
    ]
    parsed, res, cost = _call_with_schema_retry(
        cfg, client, budget, img, stage_name, spec, messages, QAResponse
    )
    assert isinstance(parsed, QAResponse)
    prov = ProvenanceRecord(
        model=res.model,
        provider=res.provider,
        service_tier=res.service_tier,
        reasoning_effort=res.reasoning_effort,
        finish_reason=res.finish_reason or "unknown",
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        cached_tokens=res.cached_tokens,
        cost_usd=cost,
        cache_hit=False,
    )
    cache.set(stage_name, ck, {"response": parsed.model_dump(), "provenance": prov.model_dump()})
    return parsed, prov, temp_red_dot_path


def run_stage_c(
    cfg: PipelineConfig,
    img: SourceImageRecord,
    img_path: Path,
    labels: list[CanonicalLabel],
    qa_resp: QAResponse,
    ref_sha: str,
    temp_red_dot_path: Path,
    client: SynchronousLLMClient,
    cache: AtomicCache,
    budget: BudgetGuard,
    claude_adapter: BaseCoordinateAdapter,
    require_verified_adapter: bool = True,
) -> tuple[list[CanonicalLabel], RepairResponse, ProvenanceRecord]:
    """Stage C: Single-round position repair via anthropic/claude-opus-5.6 (max_rounds=1)."""
    spec = cfg.models["position_repair"]
    if (spec.max_rounds or 1) > 1 or cfg.retry.position_repair_max_rounds > 1:
        raise RuntimeError("Policy violation: Stage C position repair max_rounds must be <= 1.")

    target_indices = sorted({i.label_index for i in qa_resp.issues if i.recommend_repair})
    qa_hash = _sha256_text(json.dumps(qa_resp.model_dump(), sort_keys=True, ensure_ascii=False))
    ck = _make_cache_key(cfg, img, spec, ref_sha256=f"{ref_sha}:{qa_hash}")
    cached = cache.get("C", ck)
    if cached is not None:
        repair_resp = RepairResponse.model_validate(cached["response"])
        prov = ProvenanceRecord(**{**cached["provenance"], "cache_hit": True, "cost_usd": 0.0})
    else:
        prompt = (
            "Repair ONLY the flagged label positions using raw original image pixel coordinates. "
            "Do NOT touch unflagged labels. If uncertain, add `label_index` to `unresolved_indices` "
            "and mark `uncertain`: true with a non-empty `uncertainty_reason` (or null when certain).\n"
            f"relative_path: {img.relative_path}, image_width: {img.width}, image_height: {img.height}\n"
            f"Flagged indices: {target_indices}\n"
            f"QA issues: {json.dumps([i.model_dump() for i in qa_resp.issues], ensure_ascii=False)}\n"
            f"Current labels: {json.dumps([l.model_dump() for l in labels], ensure_ascii=False)}\n"
            "Use EXACT keys for `updates` items: `label_index`, `raw_x`, `raw_y`, `reason`, "
            "`uncertain`, `uncertainty_reason`.\n"
            "Do NOT add extra keys. Return ONLY a valid JSON object strictly matching this JSON Schema:\n"
            f"{_schema_json(RepairResponse)}"
        )
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": encode_image_data_url(img_path)}},
                    {"type": "image_url", "image_url": {"url": encode_image_data_url(temp_red_dot_path)}},
                ],
            }
        ]
        parsed, res, cost = _call_with_schema_retry(
            cfg, client, budget, img, "C", spec, messages, RepairResponse
        )
        assert isinstance(parsed, RepairResponse)
        repair_resp = parsed
        prov = ProvenanceRecord(
            model=res.model,
            provider=res.provider,
            service_tier=res.service_tier,
            reasoning_effort=res.reasoning_effort,
            finish_reason=res.finish_reason or "unknown",
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            cached_tokens=res.cached_tokens,
            cost_usd=cost,
            cache_hit=False,
        )
        cache.set("C", ck, {"response": repair_resp.model_dump(), "provenance": prov.model_dump()})

    # Apply repairs using Claude's independent verified adapter — STRICTLY ONLY QA-flagged indices
    flagged_set = set(target_indices)
    unresolved_set = set(repair_resp.unresolved_indices)
    by_idx = {l.index: l.model_copy() for l in labels}
    for upd in repair_resp.updates:
        if upd.label_index not in by_idx or upd.label_index not in flagged_set:
            continue
        px, py = claude_adapter.to_original_pixels(
            model_id=spec.model,
            raw_x=upd.raw_x,
            raw_y=upd.raw_y,
            reported_width=repair_resp.image_width,
            reported_height=repair_resp.image_height,
            original_width=img.width,
            original_height=img.height,
            require_verified=require_verified_adapter,
        )
        item = by_idx[upd.label_index]
        item.x = px
        item.y = py
        is_unresolved = bool(upd.uncertain) or (upd.label_index in unresolved_set)
        item.repaired_in_stage_c = not is_unresolved
        if is_unresolved:
            item.uncertain = True
            item.uncertainty_reason = upd.uncertainty_reason or upd.reason
    for u_idx in unresolved_set:
        if u_idx in by_idx:
            by_idx[u_idx].repaired_in_stage_c = False
            by_idx[u_idx].uncertain = True
            if not by_idx[u_idx].uncertainty_reason:
                by_idx[u_idx].uncertainty_reason = "Unresolved after Stage C position repair."

    return [by_idx[k] for k in sorted(by_idx)], repair_resp, prov


def run_stage_d(
    cfg: PipelineConfig,
    img_path: Path,
    labels: list[CanonicalLabel],
    output_image_path: Path,
) -> dict[str, Any]:
    """Stage D: Local Pillow rendering (zero model-drawn text, zero red dots in final)."""
    return render_annotated_image(
        original_image_path=img_path,
        labels=labels,
        out_path=output_image_path,
        vi_bold_fonts=cfg.vietnamese_font_bold_candidates,
        la_italic_fonts=cfg.latin_font_italic_candidates,
        badge_bold_fonts=cfg.badge_font_bold_candidates,
        jpeg_quality=cfg.jpeg_quality,
        max_layout_retries=1,
    )
