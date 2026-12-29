"""Sandboxed artifact paths for notebook runs.

All CSV and model read/write operations in notebooks 01-04 go through these two helpers:

    rpath(rel)  -> READ : returns the sandboxed file if it exists, otherwise the canonical file
    wpath(rel)  -> WRITE: writes exclusively to the sandbox (never overwrites canonical files)

``rel`` is the path relative to the data root, e.g., ``"processed/customer_features_scaled.csv"``.
Raw inputs in ``data/raw/`` are read directly and are not sandboxed.

Escape hatch: set ``SEG_CANONICAL_WRITE=1`` to allow ``wpath()`` to write to the canonical tree.
"""

from __future__ import annotations

import os
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
_CANONICAL = _ROOT / "data"
_SANDBOX = _ROOT / "data" / "_sandbox"

def _write_canonical() -> bool:
    return os.environ.get("SEG_CANONICAL_WRITE") == "1"

def wpath(rel: str) -> str:
    """Absolute path to WRITE ``rel``. Sandbox by default; creates parent dirs."""
    base = _CANONICAL if _write_canonical() else _SANDBOX
    p = base / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    return str(p)


def rpath(rel: str) -> str:
    """Absolute path to READ ``rel``: sandbox copy if present, else canonical."""
    sandbox = _SANDBOX / rel
    return str(sandbox if sandbox.exists() else _CANONICAL / rel)

