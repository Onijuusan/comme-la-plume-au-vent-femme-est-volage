from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from anatomy_pipeline.atlas_index import AtlasIndex
from anatomy_pipeline.blitzkrieg import main as cli_main
from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.icbm import (
    CarbonCoordinateAdapter,
    CoordinateAdapterError,
    CropTransform,
    ResizeTransform,
)
from anatomy_pipeline.quill_of_acceptance_and_book_of_admittance import discover_source_images
from anatomy_pipeline.renderer import render_annotated_image
from anatomy_pipeline.gordon_ramsay import CanonicalLabel, StageBResponse, ValidationErrorDetail, parse_strict_response
from anatomy_pipeline.match_found import build_search_plan, select_pilot_images
from anatomy_pipeline.terminology import (
    EN_REGION_PAGE_RANGES,
    expand_en_token,
    expand_vi_abbreviations,
    parse_vi_toc_plate_info,
)


def test_terminology_abbreviations_and_dynamic_vi_offsets():
    assert "m" in expand_en_token("muscle")
    assert "a" in expand_en_token("artery")
    assert "n" in expand_en_token("nerve")
    assert "glenohumeral" in expand_en_token("shoulder")
    assert "động mạch cảnh chung" in expand_vi_abbreviations("ĐM cảnh chung")
    assert "thần kinh ngồi" in expand_vi_abbreviations("TK ngồi")
    assert "cơ bã vai" in expand_vi_abbreviations("cơ bả vai")

    # Dynamic per-hit offset (NEVER hardcoded)
    assert parse_vi_toc_plate_info("152.Lưng", 153) == {
        "printed_plate_number": 152,
        "pdf_minus_printed_offset": 1,
    }
    assert parse_vi_toc_plate_info("424.Các cơ của vai", 429) == {
        "printed_plate_number": 424,
        "pdf_minus_printed_offset": 5,
    }
    assert parse_vi_toc_plate_info("Lưng", 153) == {
        "printed_plate_number": None,
        "pdf_minus_printed_offset": None,
    }


def test_region_scoped_retrieval_synonyms_dedup_and_provenance():
    cfg = load_config()
    idx = AtlasIndex(cfg.atlas_index_dir)

    # Synonym expansion finds Netter EN 8th Upper Limb pages using "muscle" -> "m."
    res_syn = idx.search_bilingual("deltoid muscle", "cơ vai", region_folder="Chi trên", limit_en=4, limit_vi=3)
    assert res_syn["en_hits"]
    lo, hi = EN_REGION_PAGE_RANGES["Chi trên"]
    assert all(lo <= h["page_number"] <= hi for h in res_syn["en_hits"])
    assert all(h["match_source"] == "page_text" for h in res_syn["en_hits"])
    assert all(h["is_anatomical_proof"] is False for h in res_syn["en_hits"])

    # Deduplication on Vietnamese TOC bookmarks (pages 153, 423, 490 have 2 bookmarks each)
    vi_hits = idx.search("vai", limit=10, classification_filter="atlas_netter_vi_5th_2007")
    vi_pages = [h["page_number"] for h in vi_hits]
    assert len(vi_pages) == len(set(vi_pages)), "Duplicate PDF page returned in TOC search!"
    assert all(h["is_anatomical_proof"] is False for h in vi_hits)
    assert all(h["match_source"] == "toc_bookmark" for h in vi_hits)
    # Check offset metadata populated on numbered plates
    numbered = [h for h in vi_hits if h["printed_plate_number"] is not None]
    assert numbered
    for h in numbered:
        assert h["pdf_minus_printed_offset"] == h["page_number"] - h["printed_plate_number"]


def test_all_73_images_resolve_inside_real_netter_en_region():
    cfg = load_config()
    idx = AtlasIndex(cfg.atlas_index_dir)
    images = discover_source_images(cfg)
    plan = build_search_plan(images)
    assert len(images) == 73

    fallbacks = []
    for img in images:
        q = plan[img.relative_path]
        res = idx.search_bilingual(q["en"], q["vi"], region_folder=img.folder, limit_en=2, limit_vi=2)
        assert res["en_hits"], f"No EN hit for {img.relative_path}"
        if res["region_fallback_used"]:
            fallbacks.append(img.relative_path)
    assert fallbacks == [], f"Unexpected region fallbacks: {fallbacks}"


def test_schema_rejects_nan_infinity_content_filter_and_array():
    for bad_const in ("NaN", "Infinity", "-Infinity"):
        raw = json.dumps({"relative_path": "Chi trên/Khop02.jpg"})
        injected = raw[:-1] + f', "image_width": 100, "image_height": 100, "labels": [{{"index": 1, "vietnamese_label": "A", "latin_label": "B", "raw_x": {bad_const}, "raw_y": 10.0, "confidence": 0.9, "reference_pdf_filename": "x.pdf", "reference_page_number": 1}}]}}'
        with pytest.raises(ValidationErrorDetail, match="Non-standard JSON numeric constant"):
            parse_strict_response(injected, StageBResponse, finish_reason="stop")

    with pytest.raises(ValidationErrorDetail, match="Unexpected model finish_reason"):
        parse_strict_response("{}", StageBResponse, finish_reason="content_filter")

    with pytest.raises(ValidationErrorDetail, match="Expected JSON object"):
        parse_strict_response("[1, 2, 3]", StageBResponse, finish_reason="stop")


def test_coordinate_edge_pixels_and_resize_rejects_mismatch():
    adapter = CarbonCoordinateAdapter(verified=True)
    # Exact valid corners on 1000x800
    assert adapter.to_original_pixels("google/gemini-4-carbon", 0, 0, 1000, 800, 1000, 800) == (0, 0)
    assert adapter.to_original_pixels("google/gemini-4-carbon", 999, 799, 1000, 800, 1000, 800) == (999, 799)

    # Exact OOB boundary rejected
    with pytest.raises(CoordinateAdapterError, match="outside sent bounds"):
        adapter.to_original_pixels("google/gemini-4-carbon", 1000, 400, 1000, 800, 1000, 800)
    with pytest.raises(CoordinateAdapterError, match="outside sent bounds"):
        adapter.to_original_pixels("google/gemini-4-carbon", -1, 400, 1000, 800, 1000, 800)

    # ResizeTransform scales proportionally when sent_size matches reported_size
    rt = ResizeTransform(sent_width=500, sent_height=400, original_width=1000, original_height=800)
    assert rt.to_original(250, 200) == (500.0, 400.0)
    assert rt.to_cache_token() == "500x400->1000x800"

    # CropTransform maps corner back strictly inside original bounds
    ct = CropTransform(
        crop_id="c1", offset_x=200, offset_y=150, crop_width=300, crop_height=300,
        original_width=1000, original_height=800, cluster_point_count=3,
    )
    assert adapter.to_original_pixels("google/gemini-4-carbon", 0, 0, 300, 300, 1000, 800, crop=ct) == (200, 150)
    assert adapter.to_original_pixels("google/gemini-4-carbon", 299, 299, 300, 300, 1000, 800, crop=ct) == (499, 449)


def test_renderer_landscape_small_corners_dense_cluster_and_long_labels(tmp_path: Path):
    cfg = load_config()
    # 1. Landscape image (Tai11.jpg 1828x1217) with 4 corner points + dense cluster + very long labels
    src_land = cfg.root / "Đầu mặt cổ" / "Tai11.jpg"
    before_land = src_land.read_bytes()
    with Image.open(src_land) as im:
        lw, lh = im.size
    corner_and_cluster = [
        CanonicalLabel(index=1, vietnamese_label="Góc trên trái cực dài để kiểm tra tự động xuống dòng hợp lý", latin_label="Angulus superior sinister longissimus", x=0, y=0, side_preference="left", confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1),
        CanonicalLabel(index=2, vietnamese_label="Góc trên phải cực dài để kiểm tra tự động xuống dòng hợp lý", latin_label="Angulus superior dexter longissimus", x=lw - 1, y=0, side_preference="right", confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1),
        CanonicalLabel(index=3, vietnamese_label="Góc dưới trái", latin_label="Angulus inferior sinister", x=0, y=lh - 1, side_preference="left", confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1),
        CanonicalLabel(index=4, vietnamese_label="Góc dưới phải", latin_label="Angulus inferior dexter", x=lw - 1, y=lh - 1, side_preference="right", confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1),
    ]
    # Add 8 tightly clustered labels around the middle on the left side
    for k in range(5, 13):
        corner_and_cluster.append(
            CanonicalLabel(
                index=k,
                vietnamese_label=f"Cấu trúc vùng tai giữa cụm dày đặc {k}",
                latin_label=f"Structura auris mediae densa {k}",
                x=int(lw * 0.42),
                y=int(lh * 0.48) + (k - 8) * 6,
                side_preference="left",
                confidence=0.85,
                reference_pdf_filename="EN.pdf",
                reference_page_number=1,
            )
        )
    chk_land = render_annotated_image(
        src_land, corner_and_cluster, tmp_path / "land.jpg",
        cfg.vietnamese_font_bold_candidates, cfg.latin_font_italic_candidates, cfg.badge_font_bold_candidates,
    )
    assert chk_land["watermark_preserved"] is True
    assert chk_land["text_collisions_with_image"] == 0
    assert chk_land["label_overlaps"] == 0
    assert chk_land["boundary_collisions"] == 0
    assert chk_land["sequential_numbering_ok"] is True
    assert chk_land["output_jpeg_verified"] is True
    assert src_land.read_bytes() == before_land

    # 2. Small image (Mui04.jpg 802x983)
    src_small = cfg.root / "Đầu mặt cổ" / "Mui04.jpg"
    before_small = src_small.read_bytes()
    with Image.open(src_small) as im:
        sw, sh = im.size
    small_labels = [
        CanonicalLabel(
            index=i, vietnamese_label=f"Sụn mũi {i}", latin_label=f"Cartilago nasi {i}",
            x=int(sw * (0.35 if i % 2 == 1 else 0.65)),
            y=int(sh * (0.1 + (i - 1) * 0.05)),
            side_preference="left" if i % 2 == 1 else "right",
            confidence=0.9, reference_pdf_filename="EN.pdf", reference_page_number=1,
        )
        for i in range(1, 16)
    ]
    chk_small = render_annotated_image(
        src_small, small_labels, tmp_path / "small.jpg",
        cfg.vietnamese_font_bold_candidates, cfg.latin_font_italic_candidates, cfg.badge_font_bold_candidates,
    )
    assert chk_small["watermark_preserved"] is True
    assert chk_small["label_overlaps"] == 0
    assert chk_small["output_jpeg_verified"] is True
    assert src_small.read_bytes() == before_small


def test_cli_authorization_bypass_attempts_rejected():
    cfg = load_config()
    images = discover_source_images(cfg)

    # >5 images rejected in pilot selector
    six_imgs = [r.relative_path for r in images[:6]]
    with pytest.raises(ValueError, match="capped at 5"):
        select_pilot_images(images, six_imgs)

    # Passing approval flag WITHOUT API key / calibrations / accepted pilot MUST still fail closed (exit 2)
    assert cli_main(["run-pilot", "--i-approve-paid-pilot"]) == 2
    assert cli_main(["run-full", "--i-approve-paid-full-run"]) == 2
    assert cli_main(["calibrate", "--i-approve-paid-calibration"]) == 2
