from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .pokeball import atomic_write_json


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class CheckpointCorruptedError(RuntimeError):
    """Raised when an existing checkpoint file is unreadable or structurally invalid.

    Refuses to silently overwrite or reset spend/completion history.
    """


class CheckpointStore:
    """Atomic checkpoint & resume store keyed by relative_path + SHA-256."""

    def __init__(self, checkpoint_path: Path) -> None:
        self.checkpoint_path = checkpoint_path
        self.state: dict[str, Any] = self._load_or_init()

    def _load_or_init(self) -> dict[str, Any]:
        if self.checkpoint_path.is_file():
            try:
                data = json.loads(self.checkpoint_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise CheckpointCorruptedError(
                    f"Checkpoint file is corrupted or unreadable: {self.checkpoint_path} ({exc}). "
                    "Inspect or back up this file manually before resuming."
                ) from exc
            if not isinstance(data, dict) or not isinstance(data.get("images"), dict):
                raise CheckpointCorruptedError(
                    f"Checkpoint file has invalid structure (missing dict 'images'): {self.checkpoint_path}."
                )
            return data
        return {
            "version": "1.0.0",
            "created_at": _utc_now(),
            "updated_at": _utc_now(),
            "pilot_accepted": False,
            "pilot_accepted_at": None,
            "total_cost_usd": 0.0,
            "completed_images": [],
            "failed_images": {},
            "images": {},
        }

    def save(self) -> None:
        self.state["updated_at"] = _utc_now()
        atomic_write_json(self.checkpoint_path, self.state)

    @staticmethod
    def make_id(relative_path: str, sha256: str) -> str:
        return f"{relative_path}::{sha256.upper()}"

    def is_completed(self, relative_path: str, sha256: str) -> bool:
        img_id = self.make_id(relative_path, sha256)
        rec = self.state["images"].get(img_id)
        return bool(
            rec
            and rec.get("status")
            in {"completed", "completed_with_warnings", "needs_human_review"}
        )

    def get_summary_counts(self) -> dict[str, int]:
        counts = {
            "completed": 0,
            "completed_with_warnings": 0,
            "needs_human_review": 0,
            "failed": 0,
            "in_progress": 0,
        }
        for rec in self.state["images"].values():
            st = str(rec.get("status", "in_progress"))
            counts[st] = counts.get(st, 0) + 1
        return counts

    def get_stage_status(self, relative_path: str, sha256: str, stage: str) -> str | None:
        img_id = self.make_id(relative_path, sha256)
        rec = self.state["images"].get(img_id)
        if not rec:
            return None
        return rec.get("stages", {}).get(stage)

    def mark_stage(
        self,
        relative_path: str,
        sha256: str,
        stage: str,
        status: str,
        cost_usd: float = 0.0,
        note: str = "",
    ) -> None:
        img_id = self.make_id(relative_path, sha256)
        rec = self.state["images"].setdefault(
            img_id,
            {
                "relative_path": relative_path,
                "sha256": sha256.upper(),
                "status": "in_progress",
                "stages": {},
                "stage_notes": {},
                "cost_usd": 0.0,
                "updated_at": _utc_now(),
            },
        )
        rec["stages"][stage] = status
        if note:
            rec["stage_notes"][stage] = note
        if cost_usd > 0:
            rec["cost_usd"] = round(rec.get("cost_usd", 0.0) + cost_usd, 6)
            self.state["total_cost_usd"] = round(self.state.get("total_cost_usd", 0.0) + cost_usd, 6)
        rec["updated_at"] = _utc_now()
        self.save()

    def mark_completed(
        self,
        relative_path: str,
        sha256: str,
        status: str = "completed",
        output_image: str | None = None,
        output_json: str | None = None,
    ) -> None:
        img_id = self.make_id(relative_path, sha256)
        rec = self.state["images"].setdefault(
            img_id,
            {
                "relative_path": relative_path,
                "sha256": sha256.upper(),
                "stages": {},
                "stage_notes": {},
                "cost_usd": 0.0,
            },
        )
        rec["status"] = status
        rec["output_image"] = output_image
        rec["output_json"] = output_json
        rec["updated_at"] = _utc_now()
        if img_id not in self.state["completed_images"]:
            self.state["completed_images"].append(img_id)
        self.state["failed_images"].pop(img_id, None)
        self.save()

    def mark_failed(self, relative_path: str, sha256: str, stage: str, error: str) -> None:
        img_id = self.make_id(relative_path, sha256)
        rec = self.state["images"].setdefault(
            img_id,
            {
                "relative_path": relative_path,
                "sha256": sha256.upper(),
                "stages": {},
                "stage_notes": {},
                "cost_usd": 0.0,
            },
        )
        rec["status"] = "failed"
        rec["stages"][stage] = "failed"
        rec["stage_notes"][stage] = error
        rec["updated_at"] = _utc_now()
        self.state["failed_images"][img_id] = {
            "relative_path": relative_path,
            "sha256": sha256.upper(),
            "stage": stage,
            "error": error,
            "updated_at": _utc_now(),
        }
        self.save()

    def record_pilot_acceptance(self, accepted: bool) -> None:
        self.state["pilot_accepted"] = accepted
        self.state["pilot_accepted_at"] = _utc_now() if accepted else None
        self.save()
