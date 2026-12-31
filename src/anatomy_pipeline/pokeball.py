from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

REQUIRED_CACHE_KEY_FIELDS = (
    "image_sha256",
    "relative_path",
    "model",
    "provider",
    "prompt_version",
    "schema_version",
    "glossary_ver",
    "service_tier",
    "reasoning_effort",
    "resize_transform",
    "crop_transform",
    "ref_sha256",
    "coordinate_adapter_version",
)


@dataclass(frozen=True)
class CacheKey:
    """All 13 mandatory cache key fields. Never uses basename alone."""

    image_sha256: str
    relative_path: str
    model: str
    provider: str
    prompt_version: str
    schema_version: str
    glossary_ver: str
    service_tier: str
    reasoning_effort: str
    resize_transform: str
    crop_transform: str
    ref_sha256: str
    coordinate_adapter_version: str

    def validate(self) -> None:
        data = asdict(self)
        for field in REQUIRED_CACHE_KEY_FIELDS:
            val = data.get(field)
            if val is None or (isinstance(val, str) and not val.strip()):
                raise ValueError(f"Cache key field '{field}' must be non-empty.")
        if "/" not in self.relative_path and "\\" not in self.relative_path:
            raise ValueError(
                f"relative_path '{self.relative_path}' looks like a bare basename; "
                "must include source folder to prevent collisions."
            )

    def digest(self) -> str:
        self.validate()
        canonical = json.dumps(asdict(self), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, path)


class AtomicCache:
    """Content-addressed atomic disk cache keyed by all 13 required fields."""

    def __init__(self, cache_dir: Path, enabled: bool = True) -> None:
        self.cache_dir = cache_dir
        self.enabled = enabled

    def _entry_path(self, stage: str, key: CacheKey) -> Path:
        digest = key.digest()
        safe_stage = stage.replace("/", "_").replace("\\", "_")
        return self.cache_dir / safe_stage / digest[:2] / f"{digest}.json"

    def get(self, stage: str, key: CacheKey) -> dict[str, Any] | None:
        if not self.enabled:
            return None
        path = self._entry_path(stage, key)
        if not path.is_file():
            return None
        try:
            entry = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if entry.get("key") != asdict(key):
            return None
        return entry.get("value")

    def set(self, stage: str, key: CacheKey, value: dict[str, Any]) -> Path:
        if not self.enabled:
            raise RuntimeError("Attempted to write cache while disabled.")
        path = self._entry_path(stage, key)
        entry = {
            "stage": stage,
            "key_digest": key.digest(),
            "key": asdict(key),
            "value": value,
        }
        atomic_write_json(path, entry)
        return path
