from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .atlas_index import AtlasIndex
from .budget import BudgetGuard
from .pokeball import AtomicCache, atomic_write_json
from .calibration_service import run_model_5point_calibration
from .see_you_again import CheckpointStore
from .kim_jong_un import PipelineConfig, load_config
from .icbm import calibration_report_path, load_calibration_report, load_verified_adapters
from .baba_vanga import estimate_run_cost
from .quill_of_acceptance_and_book_of_admittance import discover_source_images, verify_against_inventory
from .llm_client import SynchronousLLMClient
from .renderer import render_annotated_image, render_red_dot_verification
from . import load_paimon

PipelineRunner = load_paimon().PipelineRunner
from .gordon_ramsay import CanonicalLabel
from .match_found import (
    DEFAULT_PILOT_RELATIVE_PATHS,
    build_search_plan,
    select_pilot_images,
    summarize_search_plan,
)

DEFAULT_CALIBRATION_MODELS = (
    "google/gemini-4-carbon",
    "anthropic/claude-opus-5.6",
    "anthropic/claude-sonnet-5.6",
)


def _checkpoint_file(cfg: PipelineConfig) -> Path:
    return cfg.checkpoint_dir / "pipeline_state.json"


def _spend_ledger_file(cfg: PipelineConfig) -> Path:
    return cfg.checkpoint_dir / "spend_ledger.jsonl"


def _event_log_file(cfg: PipelineConfig) -> Path:
    return cfg.checkpoint_dir / "pipeline_events.jsonl"


def _calibration_status(cfg: PipelineConfig, models: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model_id in models:
        p = calibration_report_path(cfg.calibration_dir, model_id)
        if not p.is_file():
            out[model_id] = {"status": "missing", "verified": False, "path": str(p)}
            continue
        rec = load_calibration_report(p)
        valid = (
            rec.verified
            and rec.model_id == model_id
            and rec.adapter_version == cfg.coordinate_adapter_version
            and rec.max_error_px <= cfg.calibration_tolerance_px
        )
        out[model_id] = {
            "status": "verified" if valid else "failed_or_stale",
            "verified": valid,
            "max_error_px": rec.max_error_px,
            "tolerance_px": rec.tolerance_px,
            "adapter_name": rec.adapter_name,
            "adapter_version": rec.adapter_version,
            "path": str(p),
        }
    return out


def _build_runner(
    cfg: PipelineConfig,
    allow_paid_calls: bool,
    model_ids: list[str],
) -> tuple[PipelineRunner, CheckpointStore, BudgetGuard, dict[str, Any]]:
    cp = CheckpointStore(_checkpoint_file(cfg))
    prior_spent = float(cp.state.get("total_cost_usd", 0.0))
    budget = BudgetGuard.from_checkpoint_total(
        config=cfg.budget,
        pricing=cfg.pricing,
        prior_spent_usd=prior_spent,
        ledger_path=_spend_ledger_file(cfg),
    )
    adapters = load_verified_adapters(
        calibration_dir=cfg.calibration_dir,
        model_ids=model_ids,
        adapter_version=cfg.coordinate_adapter_version,
        tolerance_px=cfg.calibration_tolerance_px,
    )
    atlas = AtlasIndex(cfg.atlas_index_dir)
    cache = AtomicCache(cfg.cache_dir, enabled=True)
    client = SynchronousLLMClient(cfg, allow_paid_calls=allow_paid_calls)
    runner = PipelineRunner(
        cfg=cfg,
        atlas_index=atlas,
        client=client,
        cache=cache,
        checkpoint=cp,
        budget=budget,
        adapters=adapters,
        output_dir=cfg.output_dir,
        temp_dir=cfg.output_dir / "_tmp_red_dots",
        require_verified_adapter=True,
        event_log_path=_event_log_file(cfg),
    )
    return runner, cp, budget, adapters


def _run_preflight(
    cfg: PipelineConfig,
    mode: str,
    target_rel_paths: list[str] | None = None,
) -> dict[str, Any]:
    images = discover_source_images(cfg)
    selected = select_pilot_images(images, target_rel_paths) if mode == "pilot" else images
    plan = build_search_plan(selected)
    atlas = AtlasIndex(cfg.atlas_index_dir)
    cp = CheckpointStore(_checkpoint_file(cfg))
    cal_models = list(DEFAULT_CALIBRATION_MODELS) + ["anthropic/claude-sonnet-5.6"]
    cal_status = _calibration_status(cfg, cal_models)
    cost_est = estimate_run_cost(cfg, image_count=len(selected), include_calibration=False)
    prior_spent = float(cp.state.get("total_cost_usd", 0.0))
    api_key_present = bool(os.environ.get("OPENROUTER_API_KEY"))

    blockers: list[str] = []
    if not api_key_present:
        blockers.append("OPENROUTER_API_KEY is not set in environment.")
    for req_model in DEFAULT_CALIBRATION_MODELS:
        if not cal_status[req_model]["verified"]:
            blockers.append(f"5-point calibration not verified for {req_model}.")
    if mode == "full" and not cp.state.get("pilot_accepted", False):
        blockers.append("5-image pilot has not been accepted yet.")
    if len(images) != cfg.expected_total:
        blockers.append(f"Expected {cfg.expected_total} source images, found {len(images)}.")
    if not atlas.db_path.is_file():
        blockers.append("Atlas SQLite index not built yet (run index-pdfs).")

    return {
        "mode": mode,
        "dry_run": True,
        "selected_count": len(selected),
        "selected_images": [i.relative_path for i in selected],
        "search_plan_summary": summarize_search_plan(plan),
        "atlas_index": atlas.get_stats_summary(),
        "api_key_present": api_key_present,
        "calibrations": cal_status,
        "checkpoint": {
            "path": str(cp.checkpoint_path),
            "prior_spent_usd": prior_spent,
            "pilot_accepted": bool(cp.state.get("pilot_accepted", False)),
            "counts": cp.get_summary_counts(),
        },
        "cost_estimate_usd": cost_est,
        "blockers_for_live_execution": blockers,
        "ready_for_live": len(blockers) == 0,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Anatomy Image Annotation Pipeline CLI")
    parser.add_argument("--spec", type=str, default=None, help="Path to spec.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_verify = sub.add_parser("verify-inputs", help="Read-only verification of 73 source images & SHA-256")
    p_verify.add_argument("--audit-json", type=str, default=None, help="Optional Step 2 audit_results.json")
    p_verify.add_argument("--out", type=str, default=None, help="Save report JSON outside source folders")

    p_idx = sub.add_parser("index-pdfs", help="Recursively classify PDFs and build local SQLite FTS5 index")
    p_idx.add_argument("--rebuild", action="store_true", help="Force full rebuild of index")

    p_search = sub.add_parser("search-atlas", help="Search local SQLite FTS5 atlas index")
    p_search.add_argument("query", type=str)
    p_search.add_argument("--limit", type=int, default=8)
    p_search.add_argument("--mode", choices=["and", "or"], default="and")

    p_ret = sub.add_parser("check-retrieval", help="Offline retrieval check across all 73 images")
    p_ret.add_argument("--out", type=str, default=None, help="Optional JSON report path outside source folders")

    sub.add_parser("estimate-cost", help="Estimate USD API cost for pilot (5) and full (73) runs")

    sub.add_parser("status", help="Show offline readiness status (zero API calls)")

    p_render = sub.add_parser("render-sample", help="Offline Pillow render test into test_artifacts/")
    p_render.add_argument("--image", type=str, required=True, help="Relative path (e.g. Chi dưới/Cangchan15.jpg)")
    p_render.add_argument("--labels", type=int, default=16, help="Number of mock labels to render (default 16)")

    p_cal = sub.add_parser("calibrate", help="GATED: Run independent 5-point coordinate calibration")
    p_cal.add_argument("--models", nargs="*", default=list(DEFAULT_CALIBRATION_MODELS))
    p_cal.add_argument("--dry-run", action="store_true")
    p_cal.add_argument("--i-approve-paid-calibration", action="store_true")

    p_pilot = sub.add_parser("run-pilot", help="GATED: Run 5-image synchronous pilot")
    p_pilot.add_argument("--images", nargs="*", default=None, help="Up to 5 POSIX relative paths")
    p_pilot.add_argument("--dry-run", action="store_true")
    p_pilot.add_argument("--i-approve-paid-pilot", action="store_true")

    p_acc = sub.add_parser("accept-pilot", help="Record explicit user acceptance of pilot results")
    p_acc.add_argument("--i-accept-pilot-results", action="store_true")

    p_full = sub.add_parser("run-full", help="GATED: Run 73-image synchronous full run")
    p_full.add_argument("--dry-run", action="store_true")
    p_full.add_argument("--i-approve-paid-full-run", action="store_true")

    args = parser.parse_args(argv)
    cfg = load_config(args.spec)

    if args.cmd == "verify-inputs":
        audit_path = Path(args.audit_json) if args.audit_json else None
        report = verify_against_inventory(cfg, audit_json_path=audit_path)
        if args.out:
            atomic_write_json(Path(args.out), report)
        summary = {k: v for k, v in report.items() if k != "records"}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if (report["total_matches"] and report["breakdown_matches"] and not report["audit_mismatches"]) else 1

    if args.cmd == "index-pdfs":
        idx = AtlasIndex(cfg.atlas_index_dir)
        summary = idx.build(
            cfg.root,
            rebuild=args.rebuild,
            confirmed_overrides=cfg.confirmed_pdf_overrides,
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "search-atlas":
        idx = AtlasIndex(cfg.atlas_index_dir)
        print(json.dumps(idx.search(args.query, limit=args.limit, match_mode=args.mode), ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "check-retrieval":
        images = discover_source_images(cfg)
        plan = build_search_plan(images)
        idx = AtlasIndex(cfg.atlas_index_dir)
        rows = []
        en_missing = []
        vi_missing_non_hn = []
        hn_gap_count = 0
        for img in images:
            q = plan[img.relative_path]
            res = idx.search_bilingual(q["en"], q["vi"], region_folder=img.folder, limit_en=3, limit_vi=2)
            if not res["en_hits"]:
                en_missing.append(img.relative_path)
            if res["vi_toc_gap_warning"]:
                hn_gap_count += 1
            elif not res["vi_hits"]:
                vi_missing_non_hn.append(img.relative_path)
            rows.append(
                {
                    "relative_path": img.relative_path,
                    "en_query": q["en"],
                    "vi_query": q["vi"],
                    "en_hit_count": len(res["en_hits"]),
                    "top_en_page": res["en_hits"][0]["page_number"] if res["en_hits"] else None,
                    "vi_hit_count": len(res["vi_hits"]),
                    "top_vi_page": res["vi_hits"][0]["page_number"] if res["vi_hits"] else None,
                    "vi_toc_gap_warning": res["vi_toc_gap_warning"],
                }
            )
        report = {
            "total_images": len(images),
            "plan_summary": summarize_search_plan(plan),
            "en_missing_count": len(en_missing),
            "en_missing": en_missing,
            "vi_missing_outside_head_neck_count": len(vi_missing_non_hn),
            "vi_missing_outside_head_neck": vi_missing_non_hn,
            "head_neck_vi_toc_gap_count": hn_gap_count,
            "results": rows,
        }
        if args.out:
            atomic_write_json(Path(args.out), report)
        summary = {k: v for k, v in report.items() if k != "results"}
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if not en_missing else 1

    if args.cmd == "estimate-cost":
        result = {
            "pilot_5_images": estimate_run_cost(cfg, image_count=5, include_calibration=True),
            "full_73_images": estimate_run_cost(cfg, image_count=73, include_calibration=True),
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "status":
        atlas = AtlasIndex(cfg.atlas_index_dir)
        cp = CheckpointStore(_checkpoint_file(cfg))
        inv = verify_against_inventory(cfg)
        cal_models = list(DEFAULT_CALIBRATION_MODELS) + ["anthropic/claude-sonnet-5.6"]
        status_payload = {
            "root": str(cfg.root),
            "source_images": {
                "total": inv["total_images"],
                "expected": inv["expected_total"],
                "breakdown": inv["breakdown"],
                "repeated_basenames": inv["repeated_basenames"],
                "visual_reference_status": inv["visual_reference_status"],
            },
            "atlas_index": atlas.get_stats_summary(),
            "api_key_present": bool(os.environ.get("OPENROUTER_API_KEY")),
            "calibrations": _calibration_status(cfg, cal_models),
            "checkpoint": {
                "path": str(cp.checkpoint_path),
                "exists": cp.checkpoint_path.is_file(),
                "total_spent_usd": float(cp.state.get("total_cost_usd", 0.0)),
                "pilot_accepted": bool(cp.state.get("pilot_accepted", False)),
                "counts": cp.get_summary_counts(),
            },
            "budget_guard": cfg.budget.model_dump(),
            "default_pilot_images": list(DEFAULT_PILOT_RELATIVE_PATHS),
            "batch_api_enabled": cfg.batch_api,
            "stage_a2_enabled": cfg.a2_enabled,
        }
        print(json.dumps(status_payload, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "render-sample":
        norm_rel = args.image.replace("\\", "/").strip()
        if "/" not in norm_rel:
            print("ERROR: --image must be a relative path (e.g. 'Chi dưới/Cangchan15.jpg').", file=sys.stderr)
            return 1
        images = discover_source_images(cfg)
        match = next((r for r in images if r.relative_path == norm_rel), None)
        if match is None:
            print(f"ERROR: Image not found: {norm_rel}", file=sys.stderr)
            return 1
        n_labels = max(1, min(18, int(args.labels)))
        labels = [
            CanonicalLabel(
                index=i,
                vietnamese_label=f"Cơ giải phẫu mẫu dài {i}",
                latin_label=f"M. anatomicus exemplum {i}",
                x=int(match.width * (0.30 if i % 2 == 1 else 0.70)),
                y=int(match.height * (0.06 + (i - 1) * (0.88 / max(1, n_labels - 1)))),
                side_preference="left" if i % 2 == 1 else "right",
                confidence=0.92 if i != n_labels else 0.60,
                uncertain=(i == n_labels),
                uncertainty_reason="Synthetic sample uncertainty flag" if i == n_labels else "",
                reference_pdf_filename="GP - Atlas tiếng Anh.pdf",
                reference_page_number=1,
            )
            for i in range(1, n_labels + 1)
        ]
        safe_tag = norm_rel.replace("/", "__").replace(" ", "_")
        red_out = cfg.test_artifacts_dir / f"sample_red_dot__{safe_tag}"
        ann_out = cfg.test_artifacts_dir / f"sample_annotated__{safe_tag}"
        src_path = cfg.root / match.relative_path
        render_red_dot_verification(src_path, labels, red_out)
        checks = render_annotated_image(
            original_image_path=src_path,
            labels=labels,
            out_path=ann_out,
            vi_bold_fonts=cfg.vietnamese_font_bold_candidates,
            la_italic_fonts=cfg.latin_font_italic_candidates,
            badge_bold_fonts=cfg.badge_font_bold_candidates,
            jpeg_quality=cfg.jpeg_quality,
            max_layout_retries=1,
        )
        print(json.dumps({"red_dot": str(red_out), "annotated": str(ann_out), "checks": checks}, ensure_ascii=False, indent=2))
        return 0 if (checks.get("watermark_preserved") and checks.get("output_jpeg_verified")) else 1

    if args.cmd == "calibrate":
        target_models = list(args.models)
        if args.dry_run:
            cal_cost = estimate_run_cost(cfg, image_count=0, include_calibration=True)["scenarios"]["expected_flex"]["calibration_one_time_usd"]
            print(
                json.dumps(
                    {
                        "dry_run": True,
                        "models": target_models,
                        "api_key_present": bool(os.environ.get("OPENROUTER_API_KEY")),
                        "estimated_calibration_usd_2_models": cal_cost,
                        "current_calibrations": _calibration_status(cfg, target_models),
                    },
                    ensure_ascii=False,
                    indent=2,
                )
            )
            return 0
        if not args.i_approve_paid_calibration:
            print(
                "BLOCKED: Paid 5-point calibration is NOT authorized. Obtain explicit user approval "
                "before passing --i-approve-paid-calibration.",
                file=sys.stderr,
            )
            return 2
        if not os.environ.get("OPENROUTER_API_KEY"):
            print("BLOCKED: OPENROUTER_API_KEY is not set in environment.", file=sys.stderr)
            return 2
        cp = CheckpointStore(_checkpoint_file(cfg))
        budget = BudgetGuard.from_checkpoint_total(
            cfg.budget, cfg.pricing, float(cp.state.get("total_cost_usd", 0.0)), ledger_path=_spend_ledger_file(cfg)
        )
        client = SynchronousLLMClient(cfg, allow_paid_calls=True)
        reports = []
        all_ok = True
        for mid in target_models:
            try:
                rec = run_model_5point_calibration(cfg, client, budget, model_id=mid)
            finally:
                if budget.spent_usd > float(cp.state.get("total_cost_usd", 0.0)):
                    cp.state["total_cost_usd"] = round(budget.spent_usd, 6)
                    cp.save()
            reports.append({"model_id": rec.model_id, "verified": rec.verified, "max_error_px": rec.max_error_px, "note": rec.note})
            if not rec.verified:
                all_ok = False
        print(json.dumps({"reports": reports, "budget": budget.summary()}, ensure_ascii=False, indent=2))
        return 0 if all_ok else 1

    if args.cmd == "run-pilot":
        if args.dry_run:
            preflight = _run_preflight(cfg, mode="pilot", target_rel_paths=args.images)
            print(json.dumps(preflight, ensure_ascii=False, indent=2))
            return 0
        if not args.i_approve_paid_pilot:
            print(
                "BLOCKED: Pilot execution is NOT authorized. Show the cost estimate and obtain "
                "explicit user approval before passing --i-approve-paid-pilot.",
                file=sys.stderr,
            )
            return 2
        preflight = _run_preflight(cfg, mode="pilot", target_rel_paths=args.images)
        if not preflight["ready_for_live"]:
            print(json.dumps({"blocked": True, "blockers": preflight["blockers_for_live_execution"]}, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        images = select_pilot_images(discover_source_images(cfg), args.images)
        plan = build_search_plan(images)
        model_ids = list(DEFAULT_CALIBRATION_MODELS) + ["anthropic/claude-sonnet-5.6"]
        runner, cp, budget, _ = _build_runner(cfg, allow_paid_calls=True, model_ids=model_ids)
        summary = runner.run_batch_sequential(
            images,
            plan,
            mode="pilot",
            user_approved=True,
            summary_path=cfg.output_dir / "pilot_summary.json",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["failed"] == 0 else 1

    if args.cmd == "accept-pilot":
        if not args.i_accept_pilot_results:
            print("BLOCKED: Explicit --i-accept-pilot-results flag required to accept pilot.", file=sys.stderr)
            return 2
        cp = CheckpointStore(_checkpoint_file(cfg))
        counts = cp.get_summary_counts()
        terminal_ok = (
            counts.get("completed", 0)
            + counts.get("completed_with_warnings", 0)
            + counts.get("needs_human_review", 0)
        )
        if terminal_ok < 1:
            print(
                "BLOCKED: Cannot accept pilot because no pilot images have completed yet.",
                file=sys.stderr,
            )
            return 2
        cp.record_pilot_acceptance(True)
        print(json.dumps({"pilot_accepted": True, "checkpoint": str(cp.checkpoint_path)}, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "run-full":
        if args.dry_run:
            preflight = _run_preflight(cfg, mode="full")
            print(json.dumps(preflight, ensure_ascii=False, indent=2))
            return 0
        if not args.i_approve_paid_full_run:
            print(
                "BLOCKED: Full 73-image run is NOT authorized. Requires accepted 5-image pilot "
                "and separate explicit user approval.",
                file=sys.stderr,
            )
            return 2
        preflight = _run_preflight(cfg, mode="full")
        if not preflight["ready_for_live"]:
            print(json.dumps({"blocked": True, "blockers": preflight["blockers_for_live_execution"]}, ensure_ascii=False, indent=2), file=sys.stderr)
            return 2
        images = discover_source_images(cfg)
        plan = build_search_plan(images)
        model_ids = list(DEFAULT_CALIBRATION_MODELS) + ["anthropic/claude-sonnet-5.6"]
        runner, cp, budget, _ = _build_runner(cfg, allow_paid_calls=True, model_ids=model_ids)
        failed_priority = [
            "Chi trên/Cangtay16.jpg",
            "Chi trên/Khop04.jpg",
            "Chi dưới/Hong02.jpg",
            "Chi dưới/Banchan17.jpg",
            "Chi dưới/Dui25.jpg",
        ]
        failed_set = set(failed_priority)
        by_rel = {img.relative_path: img for img in images}
        unrun_hn = sorted(
            (img for img in images if img.folder == "Đầu mặt cổ" and not cp.is_completed(img.relative_path, img.sha256) and img.relative_path not in failed_set),
            key=lambda x: x.relative_path,
        )
        unrun_ll = sorted(
            (img for img in images if img.folder == "Chi dưới" and not cp.is_completed(img.relative_path, img.sha256) and img.relative_path not in failed_set),
            key=lambda x: x.relative_path,
        )
        p2_failed = [by_rel[r] for r in failed_priority if r in by_rel and not cp.is_completed(r, by_rel[r].sha256)]
        ordered_pending = unrun_hn[:18] + unrun_ll + p2_failed + unrun_hn[18:]
        ordered_set = {img.relative_path for img in ordered_pending}
        images = ordered_pending + [img for img in images if img.relative_path not in ordered_set]
        summary = runner.run_batch_sequential(
            images,
            plan,
            mode="full",
            user_approved=True,
            summary_path=cfg.output_dir / "full_summary.json",
        )
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0 if summary["failed"] == 0 else 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
