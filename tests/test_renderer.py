from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from anatomy_pipeline.kim_jong_un import load_config
from anatomy_pipeline.renderer import render_annotated_image, render_red_dot_verification
from anatomy_pipeline.gordon_ramsay import CanonicalLabel


def test_render_red_dot_and_final_annotated_vietnamese_latin(tmp_path: Path):
    cfg = load_config()
    src = cfg.root / "Chi trên" / "Khop02.jpg"
    with Image.open(src) as im:
        w, h = im.size
    before_bytes = src.read_bytes()

    labels = [
        CanonicalLabel(
            index=i,
            vietnamese_label=f"Cơ delta & dây chằng quạ-đòn {i}",
            latin_label=f"M. deltoideus et lig. coracoclaviculare {i}",
            x=int(w * (0.30 if i % 2 == 1 else 0.70)),
            y=int(h * (0.10 + (i - 1) * 0.05)),
            side_preference="left" if i % 2 == 1 else "right",
            confidence=0.95 if i != 15 else 0.60,
            uncertain=(i == 15),
            uncertainty_reason="Example uncertain label" if i == 15 else "",
            reference_pdf_filename="GP - Atlas tiếng Anh.pdf",
            reference_page_number=410,
        )
        for i in range(1, 16)
    ]

    artifacts = cfg.test_artifacts_dir
    artifacts.mkdir(parents=True, exist_ok=True)
    red_dot_out = artifacts / "sample_red_dot_Khop02.jpg"
    final_out = artifacts / "sample_annotated_Khop02.jpg"

    render_red_dot_verification(src, labels, red_dot_out)
    assert red_dot_out.is_file()
    with Image.open(red_dot_out) as rd:
        assert rd.size == (w, h)

    checks = render_annotated_image(
        original_image_path=src,
        labels=labels,
        out_path=final_out,
        vi_bold_fonts=cfg.vietnamese_font_bold_candidates,
        la_italic_fonts=cfg.latin_font_italic_candidates,
        badge_bold_fonts=cfg.badge_font_bold_candidates,
        jpeg_quality=95,
        max_layout_retries=1,
    )
    assert final_out.is_file()
    assert checks["original_pixels_unmodified_before_arrows"] is True
    assert checks["watermark_preserved"] is True
    assert checks["text_collisions_with_image"] == 0
    assert checks["label_overlaps"] == 0
    assert checks["boundary_collisions"] == 0
    assert checks["canvas_width"] > w  # external margins expanded
    assert checks["temporary_markers_removed"] is True

    # Source file byte-for-byte untouched
    assert src.read_bytes() == before_bytes
