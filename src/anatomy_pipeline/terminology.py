from __future__ import annotations

import re
from typing import Any

# Evidence-backed PDF physical page ranges verified directly from atlas_index.sqlite3 toc_fts.
EN_REGION_PAGE_RANGES: dict[str, tuple[int, int]] = {
    "Đầu mặt cổ": (72, 262),   # 2 - HEAD AND NECK (before 3- BACK at p.263)
    "Chi trên": (595, 679),    # 7 - UPPER LIMB (before 8 - LOWER LIMB at p.680)
    "Chi dưới": (680, 765),    # 8 - LOWER LIMB (before References at p.766)
}

# Verified embedded TOC ranges in GP - Atlas tiếng Việt.pdf (scanned PDF; body text empty).
# NOTE: 'Đầu mặt cổ' (plates 1-151, PDF pages 2-152) has NO embedded TOC bookmarks.
VI_REGION_PAGE_RANGES: dict[str, tuple[int, int]] = {
    "Chi trên": (423, 489),    # Chi trên (before Chi dưới at p.490)
    "Chi dưới": (490, 552),    # Chi dưới (before Hình then chốt at p.553)
}

# Anatomical synonym / abbreviation groups reflecting real Netter EN 8th page_text statistics:
# e.g. "m." occurs on 318 pages vs "muscle" on 117; "a." on 363 vs "artery" on 131;
# "n." on 283 vs "nerve" on 172; "ligament" on 252 vs "lig." on 0.
EN_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("muscle", "muscles", "m", "mm"),
    ("artery", "arteries", "a", "aa"),
    ("vein", "veins", "v", "vv"),
    ("nerve", "nerves", "n", "nn"),
    ("ligament", "ligaments", "lig", "ligg"),
    ("joint", "joints", "articulation", "articulations"),
    ("shoulder", "glenohumeral"),
    ("tmj", "temporomandibular"),
    ("scm", "sternocleidomastoid"),
    ("forearm", "antebrachium", "antebrachial"),
    ("arm", "brachium", "brachial"),
    ("thigh", "femoral", "femur"),
    ("gluteal", "hip", "gluteus"),
    ("foot", "plantar", "tarsal", "pedal"),
    ("hand", "palmar", "carpal"),
    ("neck", "cervical"),
    ("orbit", "orbital", "ocular", "eye"),
    ("larynx", "laryngeal"),
    ("pharynx", "pharyngeal"),
    ("thyroid", "thyroidea"),
)

# Vietnamese bookmark abbreviations observed in GP - Atlas tiếng Việt.pdf toc_fts
VI_SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("đm", "động mạch"),
    ("tm", "tĩnh mạch"),
    ("tk", "thần kinh"),
    ("bả vai", "bã vai"),  # Observed typo in real Netter VI TOC entry 426 (p.431)
)

_EN_LOOKUP: dict[str, tuple[str, ...]] = {
    term: group for group in EN_SYNONYM_GROUPS for term in group
}

_PLATE_PREFIX_RE = re.compile(r"^\s*(\d+)\s*[\.\-:]?\s*")


def normalize_token(raw: str) -> str:
    """Keep Unicode letters/digits/underscore/hyphen; strip trailing punctuation like dots."""
    return "".join(ch for ch in raw.strip().lower() if ch.isalnum() or ch in {"_", "-"}).strip("-_")


def expand_en_token(raw_token: str) -> list[str]:
    """Expand an English/Latin anatomical token with Netter-style abbreviation synonyms."""
    tok = normalize_token(raw_token)
    if not tok:
        return []
    group = _EN_LOOKUP.get(tok)
    if group:
        return list(dict.fromkeys(group))
    return [tok]


def build_fts_query_with_synonyms(
    query: str,
    match_mode: str = "and",
    expand_en_synonyms: bool = False,
) -> str:
    """Build a safe SQLite FTS5 query string with optional English/Latin synonym expansion."""
    joiner = " OR " if match_mode.lower() == "or" else " AND "
    parts: list[str] = []
    for raw in query.strip().split():
        if expand_en_synonyms:
            variants = expand_en_token(raw)
            if not variants:
                continue
            if len(variants) == 1:
                parts.append(f'"{variants[0]}"')
            else:
                parts.append("(" + " OR ".join(f'"{v}"' for v in variants) + ")")
        else:
            tok = normalize_token(raw)
            if tok:
                parts.append(f'"{tok}"')
    return joiner.join(parts)


def parse_vi_toc_plate_info(title: str, pdf_page_number: int) -> dict[str, Any]:
    """Extract printed plate number and per-hit offset from a real Vietnamese TOC title.

    Never assumes a fixed offset between printed plate number and physical PDF page.
    """
    m = _PLATE_PREFIX_RE.match(title or "")
    if not m:
        return {
            "printed_plate_number": None,
            "pdf_minus_printed_offset": None,
        }
    plate_num = int(m.group(1))
    return {
        "printed_plate_number": plate_num,
        "pdf_minus_printed_offset": int(pdf_page_number) - plate_num,
    }


def expand_vi_abbreviations(query: str) -> list[str]:
    """Return original Vietnamese query plus optional abbreviation-expanded variants."""
    q = " ".join(query.strip().split())
    if not q:
        return []
    variants = [q]
    q_low = q.lower()
    for a, b in VI_SYNONYM_GROUPS:
        if re.search(rf"(?<!\w){re.escape(a)}(?!\w)", q_low):
            cand = re.sub(rf"(?<!\w){re.escape(a)}(?!\w)", b, q_low)
            if cand not in variants:
                variants.append(cand)
        if re.search(rf"(?<!\w){re.escape(b)}(?!\w)", q_low):
            cand = re.sub(rf"(?<!\w){re.escape(b)}(?!\w)", a, q_low)
            if cand not in variants:
                variants.append(cand)
    return variants
