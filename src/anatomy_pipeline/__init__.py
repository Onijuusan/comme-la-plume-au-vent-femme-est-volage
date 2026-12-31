"""Anatomy Image Annotation Pipeline (local-first, read-only sources, gated paid execution)."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType

__version__ = "1.0.0"

_PAIMON_MODULE_KEY = "anatomy_pipeline._paimon_runtime"
_PAIMON_FILE = Path(__file__).resolve().parent / "p.a.i.m.o.n.py"


def load_paimon() -> ModuleType:
    """Load `p.a.i.m.o.n.py` via importlib.util.spec_from_file_location."""
    cached = sys.modules.get(_PAIMON_MODULE_KEY)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(_PAIMON_MODULE_KEY, _PAIMON_FILE)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create module spec for {_PAIMON_FILE}")
    module = importlib.util.module_from_spec(spec)
    module.__package__ = __name__
    sys.modules[_PAIMON_MODULE_KEY] = module
    try:
        spec.loader.exec_module(module)
    except Exception:
        sys.modules.pop(_PAIMON_MODULE_KEY, None)
        raise
    return module
