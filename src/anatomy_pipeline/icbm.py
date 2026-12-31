from __future__ import annotations

import hashlib
import json
import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from .gordon_ramsay import CalibrationResponse

EXPECTED_CALIBRATION_POSITIONS = {
    "top_left",
    "top_right",
    "bottom_left",
    "bottom_right",
    "center",
}


class CoordinateAdapterError(ValueError):
    """Raised when an adapter is unverified, misused for another model, or out of bounds."""


@dataclass(frozen=True)
class CropTransform:
    """Exact affine mapping between a context crop and the original image pixel space."""

    crop_id: str
    offset_x: int
    offset_y: int
    crop_width: int
    crop_height: int
    original_width: int
    original_height: int
    cluster_point_count: int = 0

    def to_original(self, cx: float, cy: float) -> tuple[float, float]:
        return (cx + self.offset_x, cy + self.offset_y)

    def to_cache_token(self) -> str:
        return (
            f"{self.crop_id}:{self.offset_x},{self.offset_y},"
            f"{self.crop_width}x{self.crop_height}@{self.original_width}x{self.original_height}"
        )


@dataclass(frozen=True)
class ResizeTransform:
    """Exact scale mapping when an image is resized before sending to a model."""

    sent_width: int
    sent_height: int
    original_width: int
    original_height: int

    @property
    def scale_x(self) -> float:
        return self.original_width / self.sent_width

    @property
    def scale_y(self) -> float:
        return self.original_height / self.sent_height

    def to_original(self, sx: float, sy: float) -> tuple[float, float]:
        return (sx * self.scale_x, sy * self.scale_y)

    def to_cache_token(self) -> str:
        return f"{self.sent_width}x{self.sent_height}->{self.original_width}x{self.original_height}"


@dataclass(frozen=True)
class CalibrationRecord:
    adapter_name: str
    model_id: str
    adapter_version: str
    verified: bool
    max_error_px: float
    tolerance_px: float
    point_errors_px: dict[str, float]
    scale_mode: str = "identity_pixels"
    image_size: tuple[int, int] = (0, 0)
    note: str = ""


class BaseCoordinateAdapter(ABC):
    """Strict model-specific coordinate adapter.

    Prohibited: reusing one model's adapter for another model or accepting an
    unverified coordinate transform.
    """

    adapter_name: str
    allowed_models: frozenset[str]
    adapter_version: str

    def __init__(self, adapter_version: str = "1.0.0", verified: bool = False) -> None:
        self.adapter_version = adapter_version
        self._verified = verified
        self._calibration_record: CalibrationRecord | None = None

    @property
    def is_verified(self) -> bool:
        return self._verified

    @property
    def calibration_record(self) -> CalibrationRecord | None:
        return self._calibration_record

    def assert_model_allowed(self, model_id: str) -> None:
        if model_id not in self.allowed_models:
            raise CoordinateAdapterError(
                f"Adapter '{self.adapter_name}' is strictly bound to {sorted(self.allowed_models)} "
                f"and MUST NOT be used for model '{model_id}'."
            )

    def mark_verified(self, record: CalibrationRecord) -> None:
        if record.adapter_name != self.adapter_name:
            raise CoordinateAdapterError(
                f"Calibration record adapter '{record.adapter_name}' does not match '{self.adapter_name}'."
            )
        if not record.verified:
            raise CoordinateAdapterError(
                f"Cannot verify adapter '{self.adapter_name}' with failed calibration record "
                f"(max_error={record.max_error_px:.2f}px > tolerance={record.tolerance_px:.2f}px)."
            )
        self._calibration_record = record
        self._verified = True

    @abstractmethod
    def decode_raw_to_image_space(
        self,
        raw_x: float,
        raw_y: float,
        reported_width: int,
        reported_height: int,
        sent_width: int,
        sent_height: int,
        crop: CropTransform | None = None,
    ) -> tuple[float, float]:
        """Convert model-returned raw coordinates into float original image pixel space."""

    def to_original_pixels(
        self,
        model_id: str,
        raw_x: float,
        raw_y: float,
        reported_width: int,
        reported_height: int,
        original_width: int,
        original_height: int,
        resize: ResizeTransform | None = None,
        crop: CropTransform | None = None,
        require_verified: bool = True,
    ) -> tuple[int, int]:
        self.assert_model_allowed(model_id)
        if require_verified and not self._verified:
            raise CoordinateAdapterError(
                f"Coordinate transform rejected: adapter '{self.adapter_name}' for '{model_id}' "
                "has NOT passed 5-point calibration verification."
            )
        if resize is not None:
            expected_orig_w = crop.crop_width if crop is not None else original_width
            expected_orig_h = crop.crop_height if crop is not None else original_height
            if resize.original_width != expected_orig_w or resize.original_height != expected_orig_h:
                raise CoordinateAdapterError(
                    f"ResizeTransform target ({resize.original_width}x{resize.original_height}) "
                    f"does not match expected space ({expected_orig_w}x{expected_orig_h})."
                )
        if not (math.isfinite(raw_x) and math.isfinite(raw_y)):
            raise CoordinateAdapterError(f"Non-finite raw coordinate ({raw_x}, {raw_y}) rejected.")

        sent_w = resize.sent_width if resize else (crop.crop_width if crop else original_width)
        sent_h = resize.sent_height if resize else (crop.crop_height if crop else original_height)

        fx, fy = self.decode_raw_to_image_space(
            raw_x=raw_x,
            raw_y=raw_y,
            reported_width=reported_width,
            reported_height=reported_height,
            sent_width=sent_w,
            sent_height=sent_h,
            crop=crop,
        )

        # Single authoritative resize unscaling step (fixes silent half-scale bug when crop=None)
        if resize is not None:
            fx, fy = resize.to_original(fx, fy)

        # Map through crop offset into full original image pixel space
        if crop is not None:
            if not (0.0 <= fx < crop.crop_width and 0.0 <= fy < crop.crop_height):
                raise CoordinateAdapterError(
                    f"Decoded crop coordinate ({fx:.2f}, {fy:.2f}) outside crop bounds "
                    f"({crop.crop_width}x{crop.crop_height})."
                )
            fx, fy = crop.to_original(fx, fy)

        ix = int(round(fx))
        iy = int(round(fy))
        if not (0 <= ix < original_width and 0 <= iy < original_height):
            raise CoordinateAdapterError(
                f"Mapped pixel coordinate ({ix}, {iy}) outside original image bounds "
                f"({original_width}x{original_height})."
            )
        return (ix, iy)


class CarbonCoordinateAdapter(BaseCoordinateAdapter):
    """Independent coordinate adapter for google/gemini-4-carbon (and strictly Carbon)."""

    adapter_name = "carbon"
    allowed_models = frozenset({"google/gemini-4-carbon"})

    def decode_raw_to_image_space(
        self,
        raw_x: float,
        raw_y: float,
        reported_width: int,
        reported_height: int,
        sent_width: int,
        sent_height: int,
        crop: CropTransform | None = None,
    ) -> tuple[float, float]:
        if reported_width != sent_width or reported_height != sent_height:
            raise CoordinateAdapterError(
                f"[carbon] Reported dimensions ({reported_width}x{reported_height}) "
                f"must equal sent image dimensions ({sent_width}x{sent_height})."
            )
        if not (0.0 <= raw_x < sent_width and 0.0 <= raw_y < sent_height):
            raise CoordinateAdapterError(
                f"[carbon] Raw coordinate ({raw_x}, {raw_y}) outside sent bounds ({sent_width}x{sent_height})."
            )
        return (float(raw_x), float(raw_y))


class ClaudeCoordinateAdapter(BaseCoordinateAdapter):
    """Independent coordinate adapter for Anthropic Claude models (Opus 5.6 / Sonnet 5.6 fallback)."""

    adapter_name = "claude"
    allowed_models = frozenset({"anthropic/claude-opus-5.6", "anthropic/claude-sonnet-5.6"})

    def decode_raw_to_image_space(
        self,
        raw_x: float,
        raw_y: float,
        reported_width: int,
        reported_height: int,
        sent_width: int,
        sent_height: int,
        crop: CropTransform | None = None,
    ) -> tuple[float, float]:
        if reported_width != sent_width or reported_height != sent_height:
            raise CoordinateAdapterError(
                f"[claude] Reported dimensions ({reported_width}x{reported_height}) "
                f"must equal sent image dimensions ({sent_width}x{sent_height})."
            )
        if not (0.0 <= raw_x < sent_width and 0.0 <= raw_y < sent_height):
            raise CoordinateAdapterError(
                f"[claude] Raw coordinate ({raw_x}, {raw_y}) outside sent bounds ({sent_width}x{sent_height})."
            )
        return (float(raw_x), float(raw_y))


def create_adapter_for_model(
    model_id: str,
    adapter_version: str = "1.0.0",
    verified: bool = False,
) -> BaseCoordinateAdapter:
    """Factory that returns the dedicated adapter strictly bound to model_id."""
    if model_id in CarbonCoordinateAdapter.allowed_models:
        return CarbonCoordinateAdapter(adapter_version=adapter_version, verified=verified)
    if model_id in ClaudeCoordinateAdapter.allowed_models:
        return ClaudeCoordinateAdapter(adapter_version=adapter_version, verified=verified)
    raise CoordinateAdapterError(
        f"No coordinate adapter exists for model '{model_id}'. "
        "QA models (e.g. openai/gpt-6.2-sol) are prohibited from generating coordinates."
    )


def generate_calibration_image(
    width: int = 1000,
    height: int = 800,
    margin: int = 80,
) -> tuple[Image.Image, dict[str, tuple[int, int]]]:
    """Generate a synthetic 5-marker calibration image (top_left, top_right, bottom_left, bottom_right, center)."""
    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    targets = {
        "top_left": (margin, margin),
        "top_right": (width - margin, margin),
        "bottom_left": (margin, height - margin),
        "bottom_right": (width - margin, height - margin),
        "center": (width // 2, height // 2),
    }
    colors = {
        "top_left": (220, 30, 30),
        "top_right": (30, 160, 30),
        "bottom_left": (30, 60, 220),
        "bottom_right": (220, 140, 20),
        "center": (160, 30, 200),
    }
    r = 16
    for name, (cx, cy) in targets.items():
        draw.ellipse((cx - r, cy - r, cx + r, cy + r), fill=colors[name], outline=(0, 0, 0), width=2)
        draw.line((cx - r - 8, cy, cx + r + 8, cy), fill=(0, 0, 0), width=1)
        draw.line((cx, cy - r - 8, cx, cy + r + 8), fill=(0, 0, 0), width=1)
    return img, targets


def evaluate_calibration(
    adapter: BaseCoordinateAdapter,
    model_id: str,
    response: CalibrationResponse,
    expected_targets: dict[str, tuple[int, int]],
    image_width: int,
    image_height: int,
    tolerance_px: float = 12.0,
) -> CalibrationRecord:
    """Evaluate a model's 5-point calibration response independently against ground truth."""
    adapter.assert_model_allowed(model_id)
    seen = {p.position_name for p in response.points}
    if seen != EXPECTED_CALIBRATION_POSITIONS:
        raise CoordinateAdapterError(
            f"Calibration response must contain exactly {sorted(EXPECTED_CALIBRATION_POSITIONS)}, got {sorted(seen)}."
        )
    if response.image_width != image_width or response.image_height != image_height:
        raise CoordinateAdapterError(
            f"Calibration image dimensions mismatch: model={response.image_width}x{response.image_height}, "
            f"actual={image_width}x{image_height}."
        )

    errors: dict[str, float] = {}
    for pt in response.points:
        fx, fy = adapter.decode_raw_to_image_space(
            raw_x=pt.raw_x,
            raw_y=pt.raw_y,
            reported_width=response.image_width,
            reported_height=response.image_height,
            sent_width=image_width,
            sent_height=image_height,
        )
        ex, ey = expected_targets[pt.position_name]
        errors[pt.position_name] = round(math.hypot(fx - ex, fy - ey), 3)

    max_err = max(errors.values())
    passed = max_err <= tolerance_px
    rec = CalibrationRecord(
        adapter_name=adapter.adapter_name,
        model_id=model_id,
        adapter_version=adapter.adapter_version,
        verified=passed,
        max_error_px=max_err,
        tolerance_px=tolerance_px,
        point_errors_px=errors,
        image_size=(image_width, image_height),
        note="PASS" if passed else f"FAIL: max error {max_err:.2f}px exceeds {tolerance_px:.2f}px",
    )
    if passed:
        adapter.mark_verified(rec)
    return rec


def build_dense_cluster_crops(
    points: list[tuple[float, float]],
    image_width: int,
    image_height: int,
    max_clusters: int = 3,
    cluster_radius_px: float = 160.0,
    context_padding_px: int = 120,
    min_cluster_size: int = 3,
) -> list[CropTransform]:
    """Identify up to `max_clusters` dense label clusters and build context crops.

    Rules enforced:
    - Never returns more than `max_clusters` (default 3).
    - Never creates individual 1-label crops (`min_cluster_size >= 3`).
    - Never creates stitched grids; each CropTransform maps straight back to original image pixels.
    """
    if max_clusters > 3:
        raise ValueError("Policy forbids more than 3 dense cluster crops per image.")
    if len(points) < min_cluster_size:
        return []

    # Simple connected-component clustering by Euclidean radius
    n = len(points)
    visited = [False] * n
    clusters: list[list[tuple[float, float]]] = []
    for i in range(n):
        if visited[i]:
            continue
        comp: list[tuple[float, float]] = []
        stack = [i]
        visited[i] = True
        while stack:
            cur = stack.pop()
            comp.append(points[cur])
            cx, cy = points[cur]
            for j in range(n):
                if not visited[j]:
                    jx, jy = points[j]
                    if math.hypot(cx - jx, cy - jy) <= cluster_radius_px:
                        visited[j] = True
                        stack.append(j)
        if len(comp) >= min_cluster_size:
            clusters.append(comp)

    clusters.sort(key=len, reverse=True)
    selected = clusters[:max_clusters]

    crops: list[CropTransform] = []
    for idx, comp in enumerate(selected, start=1):
        xs = [p[0] for p in comp]
        ys = [p[1] for p in comp]
        x0 = max(0, int(math.floor(min(xs) - context_padding_px)))
        y0 = max(0, int(math.floor(min(ys) - context_padding_px)))
        x1 = min(image_width, int(math.ceil(max(xs) + context_padding_px)))
        y1 = min(image_height, int(math.ceil(max(ys) + context_padding_px)))
        crops.append(
            CropTransform(
                crop_id=f"cluster_{idx}",
                offset_x=x0,
                offset_y=y0,
                crop_width=x1 - x0,
                crop_height=y1 - y0,
                original_width=image_width,
                original_height=image_height,
                cluster_point_count=len(comp),
            )
        )
    return crops


def calibration_report_path(calibration_dir: Path, model_id: str) -> Path:
    safe_name = model_id.replace("/", "__").replace(":", "_")
    return calibration_dir / f"{safe_name}.calibration.json"


def save_calibration_report(record: CalibrationRecord, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    data = {
        "adapter_name": record.adapter_name,
        "model_id": record.model_id,
        "adapter_version": record.adapter_version,
        "verified": record.verified,
        "max_error_px": record.max_error_px,
        "tolerance_px": record.tolerance_px,
        "point_errors_px": record.point_errors_px,
        "scale_mode": record.scale_mode,
        "image_size": list(record.image_size),
        "note": record.note,
    }
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def load_calibration_report(path: Path) -> CalibrationRecord:
    """Load persisted calibration JSON and return a CalibrationRecord."""
    data = json.loads(path.read_text(encoding="utf-8"))
    img_sz = data.get("image_size") or [0, 0]
    return CalibrationRecord(
        adapter_name=str(data["adapter_name"]),
        model_id=str(data["model_id"]),
        adapter_version=str(data["adapter_version"]),
        verified=bool(data["verified"]),
        max_error_px=float(data["max_error_px"]),
        tolerance_px=float(data["tolerance_px"]),
        point_errors_px={k: float(v) for k, v in (data.get("point_errors_px") or {}).items()},
        scale_mode=str(data.get("scale_mode", "identity_pixels")),
        image_size=(int(img_sz[0]), int(img_sz[1])),
        note=str(data.get("note", "")),
    )


def load_verified_adapters(
    calibration_dir: Path,
    model_ids: list[str],
    adapter_version: str,
    tolerance_px: float,
) -> dict[str, BaseCoordinateAdapter]:
    """Create separate per-model adapters and verify each strictly against its own report."""
    adapters: dict[str, BaseCoordinateAdapter] = {}
    for model_id in model_ids:
        adapter = create_adapter_for_model(model_id, adapter_version=adapter_version, verified=False)
        report_path = calibration_report_path(calibration_dir, model_id)
        if report_path.is_file():
            rec = load_calibration_report(report_path)
            if (
                rec.model_id == model_id
                and rec.adapter_name == adapter.adapter_name
                and rec.adapter_version == adapter_version
                and rec.verified
                and rec.max_error_px <= tolerance_px
            ):
                adapter.mark_verified(rec)
        adapters[model_id] = adapter
    return adapters


def build_calibration_prompt(width: int, height: int) -> str:
    return (
        "Locate the center of each of the 5 colored crosshair circles in the calibration image: "
        "top_left (red), top_right (green), bottom_left (blue), bottom_right (orange), center (purple). "
        f"Return raw pixel coordinates in ORIGINAL image space (image_width={width}, image_height={height}, "
        "NOT normalized [0,1]). Return ONLY valid JSON matching:\n"
        '{"image_width": W, "image_height": H, "coordinate_space": "original_image_pixels", '
        '"points": [{"position_name": "top_left", "raw_x": x, "raw_y": y}, ...]}'
    )


def crop_image_with_context(image_path: Path, crop: CropTransform, out_path: Path) -> Path:
    """Save a context crop read-only from original image for dense-cluster refinement."""
    with Image.open(image_path) as src:
        box = (
            crop.offset_x,
            crop.offset_y,
            crop.offset_x + crop.crop_width,
            crop.offset_y + crop.crop_height,
        )
        sub = src.convert("RGB").crop(box)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.name}.tmp.png")
    sub.save(str(tmp), format="PNG")
    tmp.replace(out_path)
    return out_path
