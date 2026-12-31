from __future__ import annotations

import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .atlas_index import AtlasIndex
from .budget import BudgetExceededError, BudgetGuard
from .pokeball import AtomicCache, atomic_write_json
from .see_you_again import CheckpointStore
from .kim_jong_un import PipelineConfig
from .icbm import BaseCoordinateAdapter, create_adapter_for_model
from .quill_of_acceptance_and_book_of_admittance import SourceImageRecord
from .llm_client import PaidExecutionNotAuthorizedError, SynchronousLLMClient
from .renderer import find_background_labels
from .gordon_ramsay import AnnotationOutput, ProvenanceRecord, ReviewLog
from .match_found import get_search_queries
from .stages import run_stage_a1, run_stage_b, run_stage_b_check, run_stage_c, run_stage_d
from .visual_retrieval import VisualRetriever

logger = logging.getLogger(__name__)


def _output_paths_for_image(output_dir: Path, img: SourceImageRecord) -> tuple[Path, Path, Path]:
    """Keep folder hierarchy inside output/ so Khop02.jpg & Khop12.jpg NEVER collide!"""
    rel_no_ext = Path(img.relative_path).with_suffix("")
    img_out = output_dir / rel_no_ext.with_suffix(".jpg")
    json_out = output_dir / rel_no_ext.with_suffix(".annotation.json")
    log_out = output_dir / rel_no_ext.with_suffix(".review_log.json")
    return img_out, json_out, log_out


class PipelineRunner:
    """Synchronous single-image orchestrator with failure isolation, checkpointing, and gates."""

    def __init__(
        self,
        cfg: PipelineConfig,
        atlas_index: AtlasIndex,
        client: SynchronousLLMClient,
        cache: AtomicCache,
        checkpoint: CheckpointStore,
        budget: BudgetGuard,
        adapters: dict[str, BaseCoordinateAdapter] | None = None,
        output_dir: Path | None = None,
        temp_dir: Path | None = None,
        require_verified_adapter: bool = True,
        visual_retriever: VisualRetriever | None = None,
        event_log_path: Path | None = None,
    ) -> None:
        self.cfg = cfg
        self.atlas_index = atlas_index
        self.client = client
        self.cache = cache
        self.checkpoint = checkpoint
        self.budget = budget
        self.output_dir = output_dir or cfg.output_dir
        self.temp_dir = temp_dir or (self.output_dir / "_tmp_red_dots")
        self.require_verified_adapter = require_verified_adapter
        self.visual_retriever = visual_retriever
        self.event_log_path = event_log_path
        self.adapters = adapters or {
            "google/gemini-4-carbon": create_adapter_for_model(
                "google/gemini-4-carbon", cfg.coordinate_adapter_version, verified=False
            ),
            "anthropic/claude-opus-5.6": create_adapter_for_model(
                "anthropic/claude-opus-5.6", cfg.coordinate_adapter_version, verified=False
            ),
            "anthropic/claude-sonnet-5.6": create_adapter_for_model(
                "anthropic/claude-sonnet-5.6", cfg.coordinate_adapter_version, verified=False
            ),
        }

    def _log_event(self, payload: dict[str, Any]) -> None:
        if self.event_log_path is None:
            return
        self.event_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": datetime.now(timezone.utc).isoformat(), **payload}
        with self.event_log_path.open("a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def _quarantine_failed_image(
        self,
        img: SourceImageRecord,
        img_path: Path,
        stage: str,
        exc: Exception,
    ) -> Path | None:
        """Copy (never move/delete) a failed source image into an_idiot_sandwich/ with .error.json."""
        quarantine_root = self.cfg.an_idiot_sandwich_dir or (self.cfg.root / "an_idiot_sandwich")
        rel_path = Path(img.relative_path)
        dest_file = quarantine_root / rel_path
        dest_error = dest_file.with_name(f"{dest_file.name}.error.json")
        copied_file: str | None = None
        try:
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            if img_path.is_file():
                shutil.copy2(img_path, dest_file)
                copied_file = str(dest_file)
            error_payload = {
                "source_relative_path": img.relative_path,
                "source_sha256": img.sha256,
                "stage": stage,
                "error_type": type(exc).__name__,
                "error_message": str(exc),
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "copied_file": copied_file,
            }
            atomic_write_json(dest_error, error_payload)
            return dest_error
        except OSError:
            logger.exception(
                "Failed to quarantine image %s into %s", img.relative_path, quarantine_root
            )
            return None

    def run_single_image(
        self,
        img: SourceImageRecord,
        search_terms: str,
        vi_search_terms: str = "",
        candidate_rendered_pages: list[dict[str, Any]] | None = None,
    ) -> ReviewLog:
        img_path = self.cfg.root / img.relative_path
        out_img, out_json, out_log = _output_paths_for_image(self.output_dir, img)
        temp_red_dot = self.temp_dir / Path(img.relative_path).with_suffix(".red_dot.jpg")

        # Never allow output to overwrite source
        if out_img.resolve() == img_path.resolve():
            raise RuntimeError(f"Output path would overwrite source image: {img_path}")

        stage_statuses: dict[str, str] = {"A2": "disabled_removed"}
        provenance: dict[str, ProvenanceRecord] = {}
        warnings: list[str] = []
        errors: list[str] = []
        repair_rounds = 0
        layout_retries = 0
        total_img_cost = 0.0
        current_stage = "init"

        try:
            current_stage = "A1"
            ref_review, prov_a1, ref_sha = run_stage_a1(
                self.cfg,
                img,
                img_path,
                self.atlas_index,
                self.client,
                self.cache,
                self.budget,
                search_terms=search_terms,
                vi_search_terms=vi_search_terms,
                visual_retriever=self.visual_retriever,
                candidate_rendered_pages=candidate_rendered_pages,
            )
            provenance["A1"] = prov_a1
            total_img_cost = round(total_img_cost + prov_a1.cost_usd, 6)
            stage_statuses["A1"] = "ok"
            self.checkpoint.mark_stage(img.relative_path, img.sha256, "A1", "ok", prov_a1.cost_usd)
            if ref_review.uncertain:
                warnings.append(f"Stage A1 uncertain: {ref_review.uncertainty_notes}")

            current_stage = "B"
            labels, b_val, prov_b, adapter_used = run_stage_b(
                self.cfg,
                img,
                img_path,
                ref_review,
                ref_sha,
                self.client,
                self.cache,
                self.budget,
                self.adapters,
                require_verified_adapter=self.require_verified_adapter,
            )
            provenance["B"] = prov_b
            total_img_cost = round(total_img_cost + prov_b.cost_usd, 6)
            warnings.extend(b_val.get("warnings", []))
            if prov_b.fallback_used:
                warnings.append(f"Stage B used fallback model {prov_b.model}: {prov_b.fallback_reason}")
                self._log_event(
                    {
                        "event": "stage_b_fallback",
                        "relative_path": img.relative_path,
                        "model": prov_b.model,
                        "reason": prov_b.fallback_reason,
                    }
                )
            stage_statuses["B"] = "ok"
            self.checkpoint.mark_stage(img.relative_path, img.sha256, "B", "ok", prov_b.cost_usd)

            bg_labels_b = find_background_labels(img_path, labels)
            if bg_labels_b:
                warnings.append(
                    f"Local background guard (Stage B): labels {bg_labels_b} lie on near-white background."
                )

            current_stage = "B_check"
            qa_resp, prov_qa, _ = run_stage_b_check(
                self.cfg, img, img_path, labels, ref_sha, temp_red_dot, self.client, self.cache, self.budget
            )
            provenance["B_check"] = prov_qa
            total_img_cost = round(total_img_cost + prov_qa.cost_usd, 6)
            stage_statuses["B_check"] = qa_resp.overall_status
            self.checkpoint.mark_stage(img.relative_path, img.sha256, "B_check", qa_resp.overall_status, prov_qa.cost_usd)

            effective_qa = qa_resp
            if qa_resp.overall_status == "needs_repair" and any(i.recommend_repair for i in qa_resp.issues):
                current_stage = "C"
                claude_adapter = self.adapters["anthropic/claude-opus-5.6"]
                labels, repair_resp, prov_c = run_stage_c(
                    self.cfg,
                    img,
                    img_path,
                    labels,
                    qa_resp,
                    ref_sha,
                    temp_red_dot,
                    self.client,
                    self.cache,
                    self.budget,
                    claude_adapter=claude_adapter,
                    require_verified_adapter=self.require_verified_adapter,
                )
                provenance["C"] = prov_c
                total_img_cost = round(total_img_cost + prov_c.cost_usd, 6)
                repair_rounds = 1
                stage_statuses["C"] = "ok"
                self.checkpoint.mark_stage(img.relative_path, img.sha256, "C", "ok", prov_c.cost_usd)
                if repair_resp.unresolved_indices:
                    warnings.append(f"Stage C unresolved label indices: {repair_resp.unresolved_indices}")

                if any(l.repaired_in_stage_c for l in labels):
                    current_stage = "C_check"
                    temp_red_dot_c = self.temp_dir / Path(img.relative_path).with_suffix(".red_dot_c.jpg")
                    try:
                        c_qa_resp, prov_c_qa, _ = run_stage_b_check(
                            self.cfg,
                            img,
                            img_path,
                            labels,
                            ref_sha,
                            temp_red_dot_c,
                            self.client,
                            self.cache,
                            self.budget,
                            stage_name="C_check",
                        )
                    finally:
                        if temp_red_dot_c.is_file():
                            try:
                                temp_red_dot_c.unlink()
                            except OSError:
                                pass
                    provenance["C_check"] = prov_c_qa
                    total_img_cost = round(total_img_cost + prov_c_qa.cost_usd, 6)
                    stage_statuses["C_check"] = c_qa_resp.overall_status
                    self.checkpoint.mark_stage(
                        img.relative_path, img.sha256, "C_check", c_qa_resp.overall_status, prov_c_qa.cost_usd
                    )
                    effective_qa = c_qa_resp
                else:
                    stage_statuses["C_check"] = "skipped"
            else:
                stage_statuses["C"] = "skipped"

            bg_labels_final = find_background_labels(img_path, labels)
            if bg_labels_final:
                warnings.append(
                    f"Local background guard (final): labels {bg_labels_final} still lie on near-white background."
                )

            current_stage = "D"
            layout_checks = run_stage_d(self.cfg, img_path, labels, out_img)
            layout_retries = int(layout_checks.get("layout_retries_used", 0))
            stage_statuses["D"] = "ok"
            self.checkpoint.mark_stage(img.relative_path, img.sha256, "D", "ok")

            qa_review_indices = {i.label_index for i in effective_qa.issues if i.recommend_human_review}
            uncertainty_flags = [
                {
                    "index": l.index,
                    "vietnamese_label": l.vietnamese_label,
                    "latin_label": l.latin_label,
                    "reason": l.uncertainty_reason or "Flagged for human review by QA.",
                }
                for l in labels
                if l.uncertain or l.index in qa_review_indices
            ]
            if (
                effective_qa.overall_status == "needs_human_review"
                or bool(qa_review_indices)
                or bool(bg_labels_final)
            ):
                final_status = "needs_human_review"
                warnings.append(f"QA requested human review: {effective_qa.summary}")
            elif warnings or uncertainty_flags or not layout_checks.get("watermark_preserved", False):
                final_status = "completed_with_warnings"
            else:
                final_status = "completed"

            ann = AnnotationOutput(
                source_relative_path=img.relative_path,
                source_sha256=img.sha256,
                image_width=img.width,
                image_height=img.height,
                watermark_expected=self.cfg.expected_watermark,
                watermark_preserved=bool(layout_checks.get("watermark_preserved", False)),
                labels=labels,
                label_count_validation=b_val,
                references=ref_review.references,
                uncertainty_flags=uncertainty_flags,
                stage_provenance=provenance,
                coordinate_adapter_used=adapter_used,
                coordinate_adapter_version=self.cfg.coordinate_adapter_version,
                prompt_version=self.cfg.prompt_version,
                schema_version=self.cfg.schema_version,
                glossary_ver=self.cfg.glossary_ver,
                layout_checks=layout_checks,
                total_cost_usd=total_img_cost,
            )
            atomic_write_json(out_json, ann.model_dump())

            rlog = ReviewLog(
                source_relative_path=img.relative_path,
                source_sha256=img.sha256,
                status=final_status,  # type: ignore[arg-type]
                stage_statuses=stage_statuses,
                qa_summary=effective_qa.model_dump(),
                repair_rounds_used=repair_rounds,
                layout_retries_used=layout_retries,
                warnings=warnings,
                errors=errors,
                total_cost_usd=total_img_cost,
                output_image_path=str(out_img),
                output_json_path=str(out_json),
            )
            atomic_write_json(out_log, rlog.model_dump())
            # Preserve exact terminal status (including needs_human_review) in checkpoint
            self.checkpoint.mark_completed(
                img.relative_path,
                img.sha256,
                status=final_status,
                output_image=str(out_img),
                output_json=str(out_json),
            )
            self._log_event(
                {
                    "event": "image_finished",
                    "relative_path": img.relative_path,
                    "status": final_status,
                    "cost_usd": total_img_cost,
                }
            )
            return rlog
        except (BudgetExceededError, PaidExecutionNotAuthorizedError) as exc:
            self.checkpoint.mark_failed(img.relative_path, img.sha256, current_stage, "halted_by_policy_guard")
            self._log_event(
                {
                    "event": "halted_by_policy_guard",
                    "relative_path": img.relative_path,
                    "stage": current_stage,
                    "error": str(exc),
                }
            )
            raise
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            errors.append(err_msg)
            stage_statuses[current_stage] = "failed"
            self.checkpoint.mark_failed(img.relative_path, img.sha256, current_stage, err_msg)
            self._quarantine_failed_image(img, img_path, current_stage, exc)
            rlog = ReviewLog(
                source_relative_path=img.relative_path,
                source_sha256=img.sha256,
                status="failed",
                stage_statuses=stage_statuses,
                repair_rounds_used=repair_rounds,
                layout_retries_used=layout_retries,
                warnings=warnings,
                errors=errors,
                total_cost_usd=total_img_cost,
            )
            atomic_write_json(out_log, rlog.model_dump())
            self._log_event(
                {
                    "event": "image_failed",
                    "relative_path": img.relative_path,
                    "stage": current_stage,
                    "error": err_msg,
                }
            )
            logger.exception("Isolated failure for image %s at stage %s", img.relative_path, current_stage)
            return rlog
        finally:
            # Always reconcile checkpoint total_cost_usd with BudgetGuard even if a stage
            # raised SchemaRetryExhaustedError / BudgetExceededError mid-call.
            cp_total = float(self.checkpoint.state.get("total_cost_usd", 0.0))
            if self.budget.spent_usd > cp_total:
                self.checkpoint.state["total_cost_usd"] = round(self.budget.spent_usd, 6)
                self.checkpoint.save()
            if temp_red_dot.is_file():
                try:
                    temp_red_dot.unlink()
                except OSError:
                    pass

    def run_batch_sequential(
        self,
        images: list[SourceImageRecord],
        search_terms_map: dict[str, Any],
        mode: str = "pilot",
        user_approved: bool = False,
        summary_path: Path | None = None,
    ) -> dict[str, Any]:
        """Execute images strictly one-by-one synchronously with explicit approval gates."""
        if not user_approved:
            raise PaidExecutionNotAuthorizedError(
                f"Execution mode '{mode}' requires explicit user approval."
            )
        if mode == "full" and not self.checkpoint.state.get("pilot_accepted", False):
            raise PermissionError(
                "Full 73-image run blocked: 5-image pilot has not been marked accepted."
            )
        if mode == "pilot" and len(images) > 5:
            raise ValueError(f"Pilot run capped at 5 images; received {len(images)}.")

        logs: list[dict[str, Any]] = []
        skipped_resumed = 0
        for img in images:
            if self.checkpoint.is_completed(img.relative_path, img.sha256):
                skipped_resumed += 1
                continue
            mapped = search_terms_map.get(img.relative_path)
            if isinstance(mapped, dict):
                en_q = str(mapped.get("en", ""))
                vi_q = str(mapped.get("vi", ""))
            elif isinstance(mapped, str):
                en_q, vi_q = mapped, ""
            else:
                q = get_search_queries(img)
                en_q, vi_q = q["en"], q["vi"]
            rlog = self.run_single_image(img, search_terms=en_q, vi_search_terms=vi_q)
            logs.append(rlog.model_dump())

        summary = {
            "mode": mode,
            "requested_count": len(images),
            "skipped_resumed": skipped_resumed,
            "processed": len(logs),
            "failed": sum(1 for l in logs if l["status"] == "failed"),
            "needs_human_review": sum(1 for l in logs if l["status"] == "needs_human_review"),
            "fallback_logs": list(self.client.fallback_logs),
            "budget": self.budget.summary(),
            "checkpoint_counts": self.checkpoint.get_summary_counts(),
            "results": logs,
        }
        if summary_path is not None:
            atomic_write_json(summary_path, summary)
        return summary
