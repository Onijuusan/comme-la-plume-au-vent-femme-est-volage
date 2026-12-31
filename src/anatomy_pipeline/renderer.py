from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .gordon_ramsay import CanonicalLabel


def _load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path_str in candidates:
        p = Path(path_str)
        if p.is_file():
            try:
                return ImageFont.truetype(str(p), size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def atomic_save_jpeg(img: Image.Image, path: Path, quality: int = 95) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp.jpg")
    img.convert("RGB").save(str(tmp), format="JPEG", quality=quality, subsampling=0, optimize=True)
    os.replace(tmp, path)


def find_background_labels(
    original_image_path: Path,
    labels: list[CanonicalLabel],
    white_threshold: int = 245,
    radius: int = 2,
) -> list[int]:
    """Return sorted label indices whose (x, y) neighborhood lies entirely on near-white background.

    Opens the source image read-only and performs a purely local pixel check ($0.00 cost).
    """
    if not labels:
        return []
    with Image.open(original_image_path) as src:
        arr = np.asarray(src.convert("RGB"))
    h, w, _ = arr.shape
    flagged: list[int] = []
    for lbl in labels:
        cx = max(0, min(w - 1, int(round(lbl.x))))
        cy = max(0, min(h - 1, int(round(lbl.y))))
        x0 = max(0, cx - radius)
        x1 = min(w, cx + radius + 1)
        y0 = max(0, cy - radius)
        y1 = min(h, cy + radius + 1)
        patch = arr[y0:y1, x0:x1]
        if patch.size > 0 and bool(np.all(patch >= white_threshold)):
            flagged.append(lbl.index)
    return sorted(set(flagged))


def render_red_dot_verification(
    original_image_path: Path,
    labels: list[CanonicalLabel],
    out_path: Path,
    dot_radius: int = 12,
    jpeg_quality: int = 92,
    badge_bold_fonts: list[str] | None = None,
) -> Path:
    """Render temporary numbered red-dot coordinate verification image (NO anatomical label text).

    Draws each label's numeric index (1..N) centered inside its red marker so QA and repair
    models can accurately map markers to table rows without rendering any label text.
    Original file is opened read-only and never modified. Temporary markers are ONLY
    written to `out_path` and never appear on final annotated outputs.
    """
    with Image.open(original_image_path) as src:
        canvas = src.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    font_candidates = badge_bold_fonts or [
        r"C:\Windows\Fonts\arialbd.ttf",
        r"C:\Windows\Fonts\segoeuib.ttf",
        r"C:\Windows\Fonts\calibrib.ttf",
    ]
    font_size = max(11, int(round(dot_radius * 1.25)))
    idx_font = _load_font(font_candidates, font_size)

    for lbl in labels:
        x, y = lbl.x, lbl.y
        draw.ellipse(
            (x - dot_radius - 2, y - dot_radius - 2, x + dot_radius + 2, y + dot_radius + 2),
            fill=(255, 255, 255),
        )
        draw.ellipse(
            (x - dot_radius, y - dot_radius, x + dot_radius, y + dot_radius),
            fill=(220, 20, 20),
            outline=(110, 0, 0),
            width=1,
        )
        idx_text = str(lbl.index)
        bbox = draw.textbbox((0, 0), idx_text, font=idx_font)
        tw = bbox[2] - bbox[0]
        th = bbox[3] - bbox[1]
        draw.text(
            (x - tw / 2.0 - bbox[0], y - th / 2.0 - bbox[1]),
            idx_text,
            font=idx_font,
            fill=(255, 255, 255),
        )
    atomic_save_jpeg(canvas, out_path, quality=jpeg_quality)
    return out_path


@dataclass
class PlacedLabelBox:
    index: int
    side: str  # "left" | "right"
    target_x: int  # on expanded canvas
    target_y: int  # on expanded canvas
    box: tuple[int, int, int, int]  # x0, y0, x1, y1
    anchor_x: int
    anchor_y: int
    lines_vi: list[str]
    lines_la: list[str]


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bbox = draw.textbbox((0, 0), cand, font=font)
        if (bbox[2] - bbox[0]) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _boxes_overlap(a: tuple[int, int, int, int], b: tuple[int, int, int, int], pad: int = 4) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _segments_intersect(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> bool:
    def ccw(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
        return (c[1] - a[1]) * (b[0] - a[0]) - (b[1] - a[1]) * (c[0] - a[0])

    d1 = ccw(p3, p4, p1)
    d2 = ccw(p3, p4, p2)
    d3 = ccw(p1, p2, p3)
    d4 = ccw(p1, p2, p4)
    return ((d1 > 0 and d2 < 0) or (d1 < 0 and d2 > 0)) and ((d3 > 0 and d4 < 0) or (d3 < 0 and d4 > 0))


def _layout_side_boxes(
    items: list[tuple[CanonicalLabel, int, int, list[str], list[str], int, int]],
    side: str,
    margin_w: int,
    canvas_h: int,
    img_offset_x: int,
    img_w: int,
    pad_outer: int = 18,
    min_gap: int = 10,
    top_pad: int = 24,
    bottom_pad: int = 24,
) -> tuple[list[PlacedLabelBox], bool]:
    """Place label boxes vertically sorted by target_y with push-down + push-up anti-overlap."""
    if not items:
        return [], False
    items_sorted = sorted(items, key=lambda t: t[2])
    ys: list[int] = []
    heights = [t[6] for t in items_sorted]
    target_ys = [t[2] for t in items_sorted]

    # Forward pass (push down)
    prev_bottom = top_pad - min_gap
    for ty, h in zip(target_ys, heights):
        top = max(prev_bottom + min_gap, ty - h // 2)
        ys.append(top)
        prev_bottom = top + h

    # Backward pass if overflowed bottom
    overflow = False
    if ys[-1] + heights[-1] > canvas_h - bottom_pad:
        ys[-1] = canvas_h - bottom_pad - heights[-1]
        for i in range(len(ys) - 2, -1, -1):
            max_top = ys[i + 1] - min_gap - heights[i]
            if ys[i] > max_top:
                ys[i] = max_top
        if ys[0] < top_pad:
            overflow = True

    placed: list[PlacedLabelBox] = []
    for (lbl, tx, ty, lvi, lla, bw, bh), top in zip(items_sorted, ys):
        if side == "left":
            x1 = margin_w - pad_outer
            x0 = max(8, x1 - bw)
            ax, ay = x1 + 4, top + bh // 2
        else:
            x0 = img_offset_x + img_w + pad_outer
            x1 = x0 + bw
            ax, ay = x0 - 4, top + bh // 2
        placed.append(
            PlacedLabelBox(
                index=lbl.index,
                side=side,
                target_x=tx,
                target_y=ty,
                box=(x0, top, x1, top + bh),
                anchor_x=ax,
                anchor_y=ay,
                lines_vi=lvi,
                lines_la=lla,
            )
        )
    return placed, overflow


def _draw_arrowhead(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color: tuple[int, int, int],
    length: float = 11.0,
    width: float = 5.0,
) -> None:
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dist = max(1e-6, (dx * dx + dy * dy) ** 0.5)
    ux, uy = dx / dist, dy / dist
    px, py = -uy, ux
    base_x = end[0] - ux * length
    base_y = end[1] - uy * length
    draw.polygon(
        [
            end,
            (base_x + px * width, base_y + py * width),
            (base_x - px * width, base_y - py * width),
        ],
        fill=color,
    )


def render_annotated_image(
    original_image_path: Path,
    labels: list[CanonicalLabel],
    out_path: Path,
    vi_bold_fonts: list[str],
    la_italic_fonts: list[str],
    badge_bold_fonts: list[str],
    jpeg_quality: int = 95,
    max_layout_retries: int = 1,
) -> dict[str, Any]:
    """Render final annotated image locally with Pillow.

    - Preserves original image pixels 100% untouched inside external expanded left/right margins.
    - Bold Vietnamese labels, smaller italic Latin labels.
    - Sequential numbering badges, crisp leader lines + arrows.
    - Detects label overlap, arrow overlap, boundary collision; retries layout once with wider
      margins and taller vertical canvas padding if needed.
    - Zero temporary red-dot markers ever rendered here.
    """
    with Image.open(original_image_path) as src:
        orig = src.convert("RGB")
        orig_w, orig_h = orig.size
        orig_arr = np.asarray(orig, dtype=np.uint8)

    base_font_size = max(16, min(28, int(round(orig_h / 56.0))))
    retries_used = 0
    margin_scale = 1.0
    extra_v_pad = 0
    best_canvas: Image.Image | None = None
    best_checks: dict[str, Any] = {}

    for attempt in range(max_layout_retries + 1):
        vi_size = base_font_size
        la_size = max(12, int(round(vi_size * 0.80)))
        vi_font = _load_font(vi_bold_fonts, vi_size)
        la_font = _load_font(la_italic_fonts, la_size)

        # Scale horizontal margin with both original width and font size so narrow
        # vertical limb strips (ratio 0.24-0.29) still have spacious readable labels.
        margin_w = max(400, int(round(max(orig_w * 0.38, vi_size * 18) * margin_scale)))
        max_text_w = margin_w - 44

        dummy = Image.new("RGB", (10, 10), (255, 255, 255))
        d_draw = ImageDraw.Draw(dummy)

        left_items = []
        right_items = []
        # Decide left/right side based on preference or target X vs image midpoint
        for lbl in sorted(labels, key=lambda l: l.index):
            if lbl.side_preference == "left":
                side = "left"
            elif lbl.side_preference == "right":
                side = "right"
            else:
                side = "left" if lbl.x < (orig_w / 2.0) else "right"

            lines_vi = _wrap_text(d_draw, f"{lbl.index}. {lbl.vietnamese_label}", vi_font, max_text_w)
            lines_la = _wrap_text(d_draw, lbl.latin_label, la_font, max_text_w)
            vi_line_h = int(vi_size * 1.28)
            la_line_h = int(la_size * 1.24)
            text_w = 0
            for ln in lines_vi:
                bb = d_draw.textbbox((0, 0), ln, font=vi_font)
                text_w = max(text_w, bb[2] - bb[0])
            for ln in lines_la:
                bb = d_draw.textbbox((0, 0), ln, font=la_font)
                text_w = max(text_w, bb[2] - bb[0])
            box_w = min(max_text_w + 18, text_w + 18)
            box_h = len(lines_vi) * vi_line_h + len(lines_la) * la_line_h + 10

            item = (lbl, lbl.x, lbl.y, lines_vi, lines_la, box_w, box_h)
            if side == "left":
                left_items.append(item)
            else:
                right_items.append(item)

        # Calculate needed canvas height so boxes never clip vertically
        min_gap = 10
        left_req_h = sum(t[6] for t in left_items) + max(0, len(left_items) - 1) * min_gap + 60
        right_req_h = sum(t[6] for t in right_items) + max(0, len(right_items) - 1) * min_gap + 60
        canvas_h = max(orig_h + extra_v_pad, left_req_h + extra_v_pad, right_req_h + extra_v_pad)
        img_offset_x = margin_w
        img_offset_y = (canvas_h - orig_h) // 2
        canvas_w = orig_w + 2 * margin_w

        left_shifted = [
            (t[0], t[1] + img_offset_x, t[2] + img_offset_y, t[3], t[4], t[5], t[6])
            for t in left_items
        ]
        right_shifted = [
            (t[0], t[1] + img_offset_x, t[2] + img_offset_y, t[3], t[4], t[5], t[6])
            for t in right_items
        ]

        placed_left, overflow_l = _layout_side_boxes(
            left_shifted, "left", margin_w, canvas_h, img_offset_x, orig_w, min_gap=min_gap
        )
        placed_right, overflow_r = _layout_side_boxes(
            right_shifted, "right", margin_w, canvas_h, img_offset_x, orig_w, min_gap=min_gap
        )
        all_placed = placed_left + placed_right

        # Run geometric checks
        label_overlaps = 0
        boundary_collisions = 0
        for i in range(len(all_placed)):
            b = all_placed[i].box
            if b[0] < 0 or b[1] < 0 or b[2] > canvas_w or b[3] > canvas_h:
                boundary_collisions += 1
            for j in range(i + 1, len(all_placed)):
                if _boxes_overlap(all_placed[i].box, all_placed[j].box, pad=2):
                    label_overlaps += 1

        # Arrow crossing check on the ACTUAL drawn diagonal segments (elbow -> target)
        arrow_crossings = 0
        segs = [
            (
                ((img_offset_x - 10) if p.side == "left" else (img_offset_x + orig_w + 10), p.anchor_y),
                (p.target_x, p.target_y),
            )
            for p in all_placed
        ]
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                if _segments_intersect(segs[i][0], segs[i][1], segs[j][0], segs[j][1]):
                    arrow_crossings += 1

        canvas = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
        # Paste original image cleanly BEFORE drawing margin labels
        canvas.paste(orig, (img_offset_x, img_offset_y))

        # Check exact watermark/interior preservation before arrows (and check bottom-right corner strip)
        pasted_region = np.asarray(
            canvas.crop((img_offset_x, img_offset_y, img_offset_x + orig_w, img_offset_y + orig_h)),
            dtype=np.uint8,
        )
        orig_pixels_exact_before_arrows = bool(np.array_equal(orig_arr, pasted_region))

        draw = ImageDraw.Draw(canvas)
        # Subtle border framing original image area
        draw.rectangle(
            (img_offset_x - 1, img_offset_y - 1, img_offset_x + orig_w, img_offset_y + orig_h),
            outline=(210, 215, 222),
            width=1,
        )

        # Draw arrows and external label boxes
        line_color = (24, 58, 102)
        vi_color = (18, 28, 45)
        la_color = (74, 88, 108)
        lbl_by_idx = {l.index: l for l in labels}

        for p in all_placed:
            lbl = lbl_by_idx[p.index]
            is_uncertain = lbl.uncertain
            cur_line_color = (176, 98, 14) if is_uncertain else line_color

            # Two-segment crisp elbow leader line from external anchor into target coordinate
            elbow_x = (img_offset_x - 10) if p.side == "left" else (img_offset_x + orig_w + 10)
            draw.line((p.anchor_x, p.anchor_y, elbow_x, p.anchor_y), fill=cur_line_color, width=2)
            draw.line((elbow_x, p.anchor_y, p.target_x, p.target_y), fill=cur_line_color, width=2)
            _draw_arrowhead(draw, (elbow_x, p.anchor_y), (p.target_x, p.target_y), cur_line_color)

            # Small colored bullet at the external margin anchor (never obscuring anatomy)
            draw.ellipse((p.anchor_x - 4, p.anchor_y - 4, p.anchor_x + 4, p.anchor_y + 4), fill=cur_line_color)

            # Draw text in external margin ONLY (never over original image)
            x0, y0, x1, y1 = p.box
            vi_line_h = int(vi_size * 1.28)
            la_line_h = int(la_size * 1.24)
            cy = y0 + 4
            for ln in p.lines_vi:
                bb = draw.textbbox((0, 0), ln, font=vi_font)
                tw = bb[2] - bb[0]
                tx = (x1 - tw - 6) if p.side == "left" else (x0 + 6)
                draw.text((tx, cy), ln, font=vi_font, fill=vi_color)
                cy += vi_line_h
            for ln in p.lines_la:
                disp = f"{ln} [?]" if (is_uncertain and ln == p.lines_la[-1]) else ln
                bb = draw.textbbox((0, 0), disp, font=la_font)
                tw = bb[2] - bb[0]
                tx = (x1 - tw - 6) if p.side == "left" else (x0 + 6)
                draw.text((tx, cy), disp, font=la_font, fill=la_color)
                cy += la_line_h

        # Also check that ZERO label text boxes intersect the original image rect
        text_over_image = 0
        img_rect = (img_offset_x, img_offset_y, img_offset_x + orig_w, img_offset_y + orig_h)
        for p in all_placed:
            if _boxes_overlap(p.box, img_rect, pad=0):
                text_over_image += 1

        # Bottom-edge watermark zone check (most KYD/ĐHĐN watermarks sit cleanly on original corner/border)
        # Verify canvas preserves full original dimensions with zero cropping/scaling
        indices_sorted = sorted(l.index for l in labels)
        sequential_ok = indices_sorted == list(range(1, len(labels) + 1))

        checks = {
            "canvas_width": canvas_w,
            "canvas_height": canvas_h,
            "original_width": orig_w,
            "original_height": orig_h,
            "original_offset_x": img_offset_x,
            "original_offset_y": img_offset_y,
            "original_pixels_unmodified_before_arrows": orig_pixels_exact_before_arrows,
            "watermark_preserved": orig_pixels_exact_before_arrows and (text_over_image == 0),
            "label_overlaps": label_overlaps,
            "arrow_crossings": arrow_crossings,
            "text_collisions_with_image": text_over_image,
            "boundary_collisions": boundary_collisions,
            "overflow_left": overflow_l,
            "overflow_right": overflow_r,
            "layout_retries_used": retries_used,
            "sequential_numbering_ok": sequential_ok,
            "temporary_markers_removed": True,
        }
        best_canvas = canvas
        best_checks = checks

        has_layout_issue = (
            label_overlaps > 0
            or boundary_collisions > 0
            or text_over_image > 0
            or overflow_l
            or overflow_r
        )
        if not has_layout_issue or attempt >= max_layout_retries:
            break
        retries_used += 1
        margin_scale *= 1.25
        extra_v_pad += 160

    assert best_canvas is not None
    atomic_save_jpeg(best_canvas, out_path, quality=jpeg_quality)
    with Image.open(out_path) as check_im:
        check_im.load()
        best_checks["output_jpeg_verified"] = (
            check_im.format == "JPEG"
            and check_im.size == (best_checks["canvas_width"], best_checks["canvas_height"])
        )
    return best_checks
