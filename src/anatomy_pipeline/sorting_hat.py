from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pymupdf as fitz  # PyMuPDF

from .quill_of_acceptance_and_book_of_admittance import compute_sha256, to_posix_rel


@dataclass
class PdfClassification:
    relative_path: str
    filename: str
    sha256: str
    file_size_bytes: int
    page_count: int
    metadata: dict[str, Any]
    classification: str  # atlas_netter_en_8th | atlas_netter_vi_5th_2007 | atlas_secondary | lecture_slides | unidentified
    role: str
    priority: int | None
    language_detected: str
    is_scanned_low_text: bool
    avg_chars_per_sampled_page: float
    sampled_pages: list[int]
    evidence: list[str] = field(default_factory=list)
    needs_manual_confirmation: bool = False
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


NETTER_EN_8_PATTERNS = [
    re.compile(r"\bnetter\b", re.IGNORECASE),
    re.compile(r"atlas\s+of\s+human\s+anatomy", re.IGNORECASE),
    re.compile(r"(eighth|8th)\s+edition", re.IGNORECASE),
    re.compile(r"\belsevier\b", re.IGNORECASE),
]

NETTER_VI_5_PATTERNS = [
    re.compile(r"\bnetter\b", re.IGNORECASE),
    re.compile(r"giải\s*phẫu\s*người", re.IGNORECASE),
    re.compile(r"(lần\s*xuất\s*bản\s*thứ\s*5|5th\s*edition|tái\s*bản\s*lần\s*thứ\s*5)", re.IGNORECASE),
    re.compile(r"\b2007\b"),
    re.compile(r"(nhà\s*xuất\s*bản\s*y\s*học|nxb\s*y\s*học|nguyễn\s*quang\s*quyền)", re.IGNORECASE),
]

LECTURE_PATTERNS = [
    re.compile(r"\b(bài\s*giảng|lecture|slide|chương|mục\s*tiêu\s*học\s*tập|đại\s*học\s*y|bộ\s*môn\s*giải\s*phẫu)\b", re.IGNORECASE),
    re.compile(r"\b(learning\s*objectives|course|semester|department\s+of\s+anatomy)\b", re.IGNORECASE),
]

VI_DIACRITIC_RE = re.compile(r"[ăâđêôơưĂÂĐÊÔƠƯáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ]")


def _sample_page_indices(page_count: int) -> list[int]:
    """Select deterministic representative 0-based pages covering front matter, TOC, and body."""
    if page_count <= 0:
        return []
    front = list(range(min(15, page_count)))
    mid = [
        int(page_count * 0.15),
        int(page_count * 0.30),
        int(page_count * 0.50),
        int(page_count * 0.70),
        int(page_count * 0.85),
    ]
    tail = list(range(max(0, page_count - 5), page_count))
    return sorted({i for i in front + mid + tail if 0 <= i < page_count})


def _detect_language(text: str) -> str:
    if not text.strip():
        return "unknown"
    vi_chars = len(VI_DIACRITIC_RE.findall(text))
    en_hits = len(re.findall(r"\b(the|and|of|muscle|artery|nerve|joint|bone|anterior|posterior|plate)\b", text, re.I))
    vi_hits = len(re.findall(r"\b(cơ|động\s*mạch|tĩnh\s*mạch|thần\s*kinh|khớp|xương|hình|trang|giải\s*phẫu)\b", text, re.I))
    if vi_chars > 30 or vi_hits > en_hits:
        if en_hits > 20 and vi_hits > 10:
            return "bilingual_vi_en"
        return "Vietnamese"
    if en_hits >= 5:
        return "English"
    return "unknown"


def classify_pdf(
    root: Path,
    pdf_path: Path,
    confirmed_overrides: dict[str, dict[str, Any]] | None = None,
) -> PdfClassification:
    """Classify a PDF strictly by its embedded metadata and page content — never filename alone.

    An explicit user-confirmed override may only be applied by matching SHA-256.
    """
    rel = to_posix_rel(root, pdf_path)
    sha = compute_sha256(pdf_path)
    size = pdf_path.stat().st_size

    try:
        doc = fitz.open(str(pdf_path))
    except Exception as exc:
        evidence = [f"Failed to open PDF: {exc}"]
        override = (confirmed_overrides or {}).get(sha.upper())
        if override:
            evidence.append(
                f"SHA-256 override '{override.get('classification')}' NOT applied because PDF failed to open."
            )
        return PdfClassification(
            relative_path=rel,
            filename=pdf_path.name,
            sha256=sha,
            file_size_bytes=size,
            page_count=0,
            metadata={},
            classification="unidentified",
            role="error_opening_pdf",
            priority=None,
            language_detected="unknown",
            is_scanned_low_text=True,
            avg_chars_per_sampled_page=0.0,
            sampled_pages=[],
            evidence=evidence,
            needs_manual_confirmation=True,
            error=str(exc),
        )

    try:
        page_count = doc.page_count
        meta = dict(doc.metadata or {})
        sample_idxs = _sample_page_indices(page_count)
        texts: list[str] = []
        total_chars = 0
        aspect_ratios: list[float] = []
        for idx in sample_idxs:
            page = doc[idx]
            txt = page.get_text("text") or ""
            texts.append(txt)
            total_chars += len(txt.strip())
            rect = page.rect
            if rect.height > 0:
                aspect_ratios.append(rect.width / rect.height)

        avg_chars = total_chars / max(1, len(sample_idxs))
        is_scanned = avg_chars < 40.0
        combined = "\n".join(
            [
                str(meta.get("title", "")),
                str(meta.get("author", "")),
                str(meta.get("subject", "")),
                str(meta.get("keywords", "")),
                "\n".join(texts),
            ]
        )
        lang = _detect_language(combined)

        # Also check TOC entries (content structure, not filename)
        toc_text = " ".join(entry[1] for entry in doc.get_toc()[:60])
        combined_with_toc = combined + "\n" + toc_text
        if lang == "unknown" and toc_text.strip():
            lang = _detect_language(toc_text)

        evidence: list[str] = []
        en8_hits = [p.pattern for p in NETTER_EN_8_PATTERNS if p.search(combined_with_toc)]
        vi5_hits = [p.pattern for p in NETTER_VI_5_PATTERNS if p.search(combined_with_toc)]
        lec_hits = [p.pattern for p in LECTURE_PATTERNS if p.search(combined_with_toc)]
        meta_title = str(meta.get("title") or "").strip()
        meta_author = str(meta.get("author") or "").strip()
        if meta_title:
            evidence.append(f"metadata.title={meta_title!r}")
        if meta_author:
            evidence.append(f"metadata.author={meta_author!r}")
        if doc.get_toc():
            evidence.append(f"toc_entries={len(doc.get_toc())}")
        evidence.append(f"page_count={page_count}")
        evidence.append(f"avg_chars_per_sampled_page={avg_chars:.1f}")
        evidence.append(f"language_detected={lang}")

        avg_ratio = sum(aspect_ratios) / max(1, len(aspect_ratios))
        is_landscape_slides = avg_ratio >= 1.25 and page_count <= 200

        classification = "unidentified"
        role = "unidentified_pdf"
        priority: int | None = None
        needs_confirm = False

        # Strong content-based check for Netter English 8th Edition
        has_netter = bool(re.search(r"\bnetter\b", combined_with_toc, re.I))
        has_en_atlas = bool(re.search(r"atlas\s+of\s+human\s+anatomy", combined_with_toc, re.I))
        has_8th = bool(re.search(r"(eighth|8th)\s+edition|978-?0-?323-?68042|9780323680424", combined_with_toc, re.I))
        has_vi_atlas = bool(re.search(r"(giải\s*phẫu\s*người|atlas\s+giải\s*phẫu)", combined_with_toc, re.I))
        has_5th_or_2007 = bool(
            re.search(r"(lần\s*xuất\s*bản\s*thứ\s*5|5th\s*edition|tái\s*bản\s*lần\s*thứ\s*5|\b2007\b|nguyễn\s*quang\s*quyền)", combined_with_toc, re.I)
        )

        if has_netter and has_en_atlas and has_8th and lang == "English":
            classification = "atlas_netter_en_8th"
            role = "primary_anatomical_reference"
            priority = 1
            evidence.append(f"matched_en8_patterns={len(en8_hits)}")
        elif has_netter and has_vi_atlas and has_5th_or_2007:
            classification = "atlas_netter_vi_5th_2007"
            role = "Vietnamese_terminology_cross_reference"
            priority = 2
            evidence.append(f"matched_vi5_patterns={len(vi5_hits)}")
        elif (is_landscape_slides and lec_hits) or (len(lec_hits) >= 2 and not has_netter):
            classification = "lecture_slides"
            role = "lecture_reference"
            priority = 3
            evidence.append(f"matched_lecture_patterns={len(lec_hits)}; avg_page_ratio={avg_ratio:.2f}")
        elif has_netter and lang == "English":
            classification = "atlas_netter_en_unconfirmed_edition"
            role = "primary_anatomical_reference_candidate"
            priority = 1
            needs_confirm = True
            evidence.append("Netter English detected in content, but 8th edition string not confirmed in sampled pages.")
        elif has_netter and ("Vietnamese" in lang or has_vi_atlas):
            classification = "atlas_netter_vi_unconfirmed_edition"
            role = "Vietnamese_terminology_cross_reference_candidate"
            priority = 2
            needs_confirm = True
            evidence.append("Netter Vietnamese detected in content, but 5th edition / 2007 not confirmed in sampled pages.")
        elif re.search(r"(atlas|anatomy|giải\s*phẫu)", combined_with_toc, re.I) and page_count >= 150:
            classification = "atlas_secondary"
            role = "secondary_anatomical_reference"
            priority = 3
            needs_confirm = True
            evidence.append("Large anatomy-related PDF; not confirmed as Netter EN 8th or VI 5th (2007).")
        else:
            classification = "unidentified"
            role = "unidentified_pdf"
            priority = None
            needs_confirm = True
            if is_scanned:
                evidence.append(
                    "Low extractable text (<40 chars/sampled page) — likely scanned/image-only PDF. "
                    "Identity cannot be established from text/metadata alone without visual review/OCR."
                )

        override = (confirmed_overrides or {}).get(sha.upper())
        if override:
            classification = str(override["classification"])
            role = str(override["role"])
            priority = int(override["priority"]) if override.get("priority") is not None else None
            if override.get("language_detected"):
                lang = str(override["language_detected"])
            needs_confirm = False
            evidence.append(f"user_confirmed_sha256_override={classification} (priority={priority})")
            if override.get("note"):
                evidence.append(str(override["note"]))

        return PdfClassification(
            relative_path=rel,
            filename=pdf_path.name,
            sha256=sha,
            file_size_bytes=size,
            page_count=page_count,
            metadata={k: v for k, v in meta.items() if v},
            classification=classification,
            role=role,
            priority=priority,
            language_detected=lang,
            is_scanned_low_text=is_scanned,
            avg_chars_per_sampled_page=round(avg_chars, 2),
            sampled_pages=[i + 1 for i in sample_idxs],
            evidence=evidence,
            needs_manual_confirmation=needs_confirm,
        )
    finally:
        doc.close()


def scan_and_classify_pdfs(
    root: Path,
    exclude_dirs: set[str] | None = None,
    confirmed_overrides: dict[str, dict[str, Any]] | None = None,
) -> list[PdfClassification]:
    """Recursively scan root for PDFs and classify each by metadata and content."""
    skip = {d.lower() for d in (exclude_dirs or {".venv", "venv", "__pycache__", "node_modules", ".git", "test_artifacts"})}
    pdf_files: list[Path] = []
    for p in sorted(root.rglob("*")):
        if not p.is_file():
            continue
        if p.suffix.lower() != ".pdf":
            continue
        rel_parts = {part.lower() for part in p.relative_to(root).parts[:-1]}
        if rel_parts & skip:
            continue
        pdf_files.append(p)
    return [classify_pdf(root, p, confirmed_overrides=confirmed_overrides) for p in pdf_files]
