from __future__ import annotations

import re
from typing import Any

from .quill_of_acceptance_and_book_of_admittance import SourceImageRecord

# Deterministic default 5-image pilot spanning all 3 folders, repeated basename Khop02.jpg,
# a candidate duplicate pair member (Canhtay05.jpg), and the lowest-sharpness/contrast warning image (Mat11.jpg).
DEFAULT_PILOT_RELATIVE_PATHS: tuple[str, ...] = (
    "Chi trên/Khop02.jpg",
    "Chi dưới/Khop02.jpg",
    "Đầu mặt cổ/Khop02.jpg",
    "Chi trên/Canhtay05.jpg",
    "Đầu mặt cổ/Mat11.jpg",
)

# Anatomical retrieval queries keyed by (folder, filename_prefix).
# NOTE: These are candidate-retrieval queries ONLY for local SQLite FTS5 search;
# Stage A1 must still visually confirm the anatomical region and plate identity.
PREFIX_QUERY_MAP: dict[tuple[str, str], tuple[str, str]] = {
    # Chi trên (17)
    ("Chi trên", "bantay"): ("hand intrinsic muscles palmar", "bàn tay"),
    ("Chi trên", "cangtay"): ("forearm flexor extensor muscles", "cẳng tay"),
    ("Chi trên", "canhtay"): ("arm biceps brachii humerus", "cánh tay"),
    ("Chi trên", "daivai"): ("shoulder deltoid scapular muscles", "vai"),
    ("Chi trên", "khop"): ("shoulder elbow wrist joint ligaments", "khớp vai khuỷu"),
    # Chi dưới (20)
    ("Chi dưới", "banchan"): ("foot plantar muscles tarsal bones", "bàn chân"),
    ("Chi dưới", "cangchan"): ("leg muscles tibia fibula", "cẳng chân"),
    ("Chi dưới", "dui"): ("thigh quadriceps femur muscles", "đùi"),
    ("Chi dưới", "hong"): ("gluteal hip pelvis muscles", "hông"),
    ("Chi dưới", "khop"): ("hip knee ankle joint ligaments", "khớp gối"),
    # Đầu mặt cổ (36) — VI bookmarks omit plates 1-151; EN primary page_text anchors retrieval.
    ("Đầu mặt cổ", "coco"): ("neck sternocleidomastoid triangles muscles", "cổ"),
    ("Đầu mặt cổ", "comat"): ("facial expression muscles orbicularis", "cơ mặt"),
    ("Đầu mặt cổ", "hau"): ("pharynx constrictor muscles", "hầu"),
    ("Đầu mặt cổ", "khop"): ("temporomandibular joint mandible", "khớp thái dương hàm"),
    ("Đầu mặt cổ", "machmau"): ("carotid artery jugular vein neck", "động mạch cảnh"),
    ("Đầu mặt cổ", "mat"): ("orbit eye extraocular muscles", "mắt"),
    ("Đầu mặt cổ", "mieng"): ("oral cavity tongue palate", "miệng"),
    ("Đầu mặt cổ", "mui"): ("nasal cavity septum conchae", "mũi"),
    ("Đầu mặt cổ", "tai"): ("ear tympanic membrane cochlea", "tai"),
    ("Đầu mặt cổ", "thanhquan"): ("larynx thyroid cartilage vocal", "thanh quản"),
    ("Đầu mặt cổ", "tksonao"): ("cranial nerves trigeminal facial", "thần kinh sọ"),
    ("Đầu mặt cổ", "tuyengiap"): ("thyroid gland parathyroid trachea", "tuyến giáp"),
}

# Explicit relative-path overrides for known distinct repeated basenames
RELATIVE_PATH_OVERRIDES: dict[str, tuple[str, str]] = {
    "Chi trên/Khop02.jpg": ("glenohumeral shoulder joint capsule ligament", "khớp vai"),
    "Chi dưới/Khop02.jpg": ("hip joint acetabulum ligament femur", "khớp háng"),
    "Đầu mặt cổ/Khop02.jpg": ("temporomandibular joint lateral ligament", "khớp thái dương hàm"),
    "Chi trên/Khop12.jpg": ("wrist carpal elbow joint ligaments", "khớp cổ tay khuỷu"),
    "Chi dưới/Khop12.jpg": ("knee joint cruciate ligament meniscus", "khớp gối"),
}

FOLDER_FALLBACK_QUERY: dict[str, tuple[str, str]] = {
    "Chi trên": ("upper limb arm shoulder", "chi trên"),
    "Chi dưới": ("lower limb thigh leg", "chi dưới"),
    "Đầu mặt cổ": ("head neck anatomy", "đầu mặt cổ"),
}


def get_search_queries(img: SourceImageRecord) -> dict[str, str]:
    """Return EN & VI atlas retrieval queries keyed by relative_path (never basename alone)."""
    if img.relative_path in RELATIVE_PATH_OVERRIDES:
        en_q, vi_q = RELATIVE_PATH_OVERRIDES[img.relative_path]
        return {"en": en_q, "vi": vi_q, "source": "relative_path_override"}

    stem_prefix = re.sub(r"\d+$", "", img.basename.rsplit(".", 1)[0]).lower()
    key = (img.folder, stem_prefix)
    if key in PREFIX_QUERY_MAP:
        en_q, vi_q = PREFIX_QUERY_MAP[key]
        return {"en": en_q, "vi": vi_q, "source": f"prefix:{img.folder}/{stem_prefix}"}

    en_q, vi_q = FOLDER_FALLBACK_QUERY.get(img.folder, ("anatomy", ""))
    return {"en": en_q, "vi": vi_q, "source": f"folder_fallback:{img.folder}"}


def build_search_plan(images: list[SourceImageRecord]) -> dict[str, dict[str, str]]:
    """Build deterministic retrieval plan indexed strictly by POSIX relative_path."""
    return {img.relative_path: get_search_queries(img) for img in images}


def select_pilot_images(
    images: list[SourceImageRecord],
    requested_rel_paths: list[str] | None = None,
) -> list[SourceImageRecord]:
    """Select up to 5 images strictly by relative_path (rejects bare basenames)."""
    by_rel = {img.relative_path: img for img in images}
    targets = list(requested_rel_paths) if requested_rel_paths else list(DEFAULT_PILOT_RELATIVE_PATHS)
    if len(targets) > 5:
        raise ValueError(f"Pilot run capped at 5 images; requested {len(targets)}.")
    selected: list[SourceImageRecord] = []
    seen: set[str] = set()
    for rel in targets:
        norm = rel.replace("\\", "/").strip()
        if "/" not in norm:
            raise ValueError(
                f"Pilot image selector '{rel}' must be a relative path (e.g. 'Chi trên/Khop02.jpg'), "
                "never a bare basename."
            )
        if norm in seen:
            continue
        if norm not in by_rel:
            raise FileNotFoundError(f"Pilot image not found in discovered sources: {norm}")
        seen.add(norm)
        selected.append(by_rel[norm])
    return selected


def summarize_search_plan(plan: dict[str, dict[str, str]]) -> dict[str, Any]:
    by_source: dict[str, int] = {}
    for entry in plan.values():
        src = entry["source"].split(":", 1)[0]
        by_source[src] = by_source.get(src, 0) + 1
    return {"total_mapped": len(plan), "mapping_sources": by_source}
