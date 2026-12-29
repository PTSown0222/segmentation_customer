"""Smoke tests for the sandboxed notebook I/O helpers."""

from pathlib import Path

import notebook_io

def test_wpath_targets_sandbox_and_creates_parent(tmp_path, monkeypatch):
    sandbox = tmp_path / "sandbox"
    canonical = tmp_path / "canonical"
    monkeypatch.setattr(notebook_io, "_SANDBOX", sandbox)
    monkeypatch.setattr(notebook_io, "_CANONICAL", canonical)
    monkeypatch.delenv("SEG_CANONICAL_WRITE", raising=False)

    p = Path(notebook_io.wpath("processed/out.csv"))

    assert p == sandbox / "processed" / "out.csv"
    assert p.parent.is_dir()  # parent created eagerly