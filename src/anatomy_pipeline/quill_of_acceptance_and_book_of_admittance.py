from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from PIL import Image

from .kim_jong_un import PipelineConfig


@dataclass(frozen=True)
class SourceImageRecord:
    """Unique identity for a source image using relative_path (POSIX) + SHA-256."""

    relative_path: str
    folder: str
    basename: str
    sha256: str
    file_size: int
    width: int
    height: int
    format: str
    mode: str

    @property
    def identity_key(self) -> str:
        return f"{self.relative_path}::{self.sha256}"


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest().upper()


def to_posix_rel(root: Path, full_path: Path) -> str:
    return full_path.resolve().relative_to(root.resolve()).as_posix()


def discover_source_images(cfg: PipelineConfig) -> list[SourceImageRecord]:
    """Strictly read-only non-recursive discovery across the three configured source folders."""
    records: list[SourceImageRecord] = []
    allowed_exts = {e.lower() for e in cfg.source_extensions}
    for folder in cfg.source_folders:
        folder_path = cfg.resolve_source_dir(folder)
        if not folder_path.is_dir():
            raise FileNotFoundError(f"Expected source folder missing: {folder_path}")
        for entry in sorted(folder_path.iterdir(), key=lambda p: p.name.lower()):
            if not entry.is_file():
                continue
            if entry.suffix.lower() not in allowed_exts:
                continue
            rel = to_posix_rel(cfg.root, entry)
            sha = compute_sha256(entry)
            size = entry.stat().st_size
            with Image.open(entry) as img:
                width, height = img.size
                fmt = img.format or ""
                mode = img.mode
            records.append(
                SourceImageRecord(
                    relative_path=rel,
                    folder=folder,
                    basename=entry.name,
                    sha256=sha,
                    file_size=size,
                    width=width,
                    height=height,
                    format=fmt,
                    mode=mode,
                )
            )
    return records


def verify_against_inventory(
    cfg: PipelineConfig,
    audit_json_path: Path | None = None,
) -> dict[str, Any]:
    """Verify source images match expected counts, repeated basenames, and optional Step 2 audit."""
    records = discover_source_images(cfg)
    breakdown: dict[str, int] = {f: 0 for f in cfg.source_folders}
    by_basename: dict[str, list[SourceImageRecord]] = {}
    by_sha: dict[str, list[SourceImageRecord]] = {}
    by_rel: dict[str, SourceImageRecord] = {}

    for rec in records:
        breakdown[rec.folder] = breakdown.get(rec.folder, 0) + 1
        by_basename.setdefault(rec.basename, []).append(rec)
        by_sha.setdefault(rec.sha256, []).append(rec)
        if rec.relative_path in by_rel:
            raise RuntimeError(f"Duplicate relative path detected: {rec.relative_path}")
        by_rel[rec.relative_path] = rec

    repeated_basenames = {
        name: [r.relative_path for r in items]
        for name, items in sorted(by_basename.items())
        if len(items) > 1
    }
    exact_sha_duplicates = {
        sha: [r.relative_path for r in items]
        for sha, items in sorted(by_sha.items())
        if len(items) > 1
    }

    audit_mismatches: list[str] = []
    audit_checked = 0
    if audit_json_path and audit_json_path.is_file():
        audit_rows = json.loads(audit_json_path.read_text(encoding="utf-8-sig"))
        audit_by_rel = {row["RelativePath"]: row for row in audit_rows}
        for rel, rec in by_rel.items():
            if rel not in audit_by_rel:
                audit_mismatches.append(f"Missing in Step 2 audit: {rel}")
                continue
            row = audit_by_rel[rel]
            audit_checked += 1
            if row["SHA256"].upper() != rec.sha256.upper():
                audit_mismatches.append(f"SHA256 mismatch for {rel}: {rec.sha256} != {row['SHA256']}")
            if int(row["Width"]) != rec.width or int(row["Height"]) != rec.height:
                audit_mismatches.append(
                    f"Dimension mismatch for {rel}: {rec.width}x{rec.height} != {row['Width']}x{row['Height']}"
                )
        for rel in audit_by_rel:
            if rel not in by_rel:
                audit_mismatches.append(f"Present in Step 2 audit but missing on disk: {rel}")

    visual_ref_path = cfg.root / cfg.visual_reference_file
    return {
        "root": str(cfg.root),
        "total_images": len(records),
        "expected_total": cfg.expected_total,
        "total_matches": len(records) == cfg.expected_total,
        "breakdown": breakdown,
        "expected_breakdown": cfg.expected_breakdown,
        "breakdown_matches": breakdown == cfg.expected_breakdown,
        "repeated_basenames": repeated_basenames,
        "known_repeated_basenames_present": sorted(
            [b for b in cfg.known_repeated_basenames if b in repeated_basenames]
        ),
        "exact_sha256_duplicates": exact_sha_duplicates,
        "audit_checked": audit_checked,
        "audit_mismatches": audit_mismatches,
        "visual_reference_file": cfg.visual_reference_file,
        "visual_reference_exists": visual_ref_path.is_file(),
        "visual_reference_required": cfg.visual_reference_required,
        "visual_reference_status": (
            "present"
            if visual_ref_path.is_file()
            else ("missing_allowed_to_skip" if cfg.visual_reference_missing_allow_skip else "missing_required")
        ),
        "records": [asdict(r) for r in records],
    }
