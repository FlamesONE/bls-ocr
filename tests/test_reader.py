"""Pure unit tests for bls-ocr — no network, no GPU, no model server."""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import pytest

import bls_ocr
from bls_ocr import reader as R

GRID = Path(__file__).resolve().parent.parent / "examples" / "sample_grid"


@dataclass
class Cell:
    element_id: str
    image_b64: str


def _b64(p: Path) -> str:
    return base64.b64encode(p.read_bytes()).decode()


def _sample():
    meta = json.loads((GRID / "grid.json").read_text())
    paths = sorted(GRID.glob("cell*.png"), key=lambda p: int(p.stem[4:]))
    return meta, paths


def _clear():
    R._build_bank.cache_clear()
    R.available.cache_clear()


def test_bundled_bank_available():
    _clear()
    assert bls_ocr.available() is True


def test_reads_sample_grid_accurately():
    _clear()
    meta, paths = _sample()
    labels = meta["labels"]
    ok = sum(bls_ocr.read_cell(_b64(p), threshold=0.0).digits == lab for p, lab in zip(paths, labels))
    assert ok >= 8  # bundled bank reads the sample grid near-perfectly


def test_select_cells_no_false_positives():
    _clear()
    meta, paths = _sample()
    challenge = meta["challenge"]
    cells = [Cell(str(i), _b64(p)) for i, p in enumerate(paths)]
    out = bls_ocr.select_cells(cells, challenge)
    # every confidently-selected cell must truly equal the challenge (0 FP)
    for eid in out.selected:
        assert meta["labels"][int(eid)] == challenge
    # buckets are a partition of all cells
    assert len(out.selected) + len(out.deferred) + len(out.confident_other) == len(cells)


def test_confident_reads_match_truth():
    _clear()
    meta, paths = _sample()
    for i, (p, lab) in enumerate(zip(paths, meta["labels"])):
        r = bls_ocr.read_cell(_b64(p))  # default threshold
        if not r.deferred:
            assert r.digits == lab  # a confident read is correct


def test_missing_bank_degrades_gracefully(tmp_path, monkeypatch):
    monkeypatch.setenv("BLS_OCR_BANK", str(tmp_path / "nope"))
    _clear()
    assert bls_ocr.available() is False
    meta, paths = _sample()
    r = bls_ocr.read_cell(_b64(paths[0]))
    assert r.deferred is True and r.digits is None  # never raises, just defers


def test_blank_cell_defers():
    _clear()
    from PIL import Image
    import io

    buf = io.BytesIO()
    Image.new("RGB", (150, 80), (235, 235, 235)).save(buf, "PNG")
    r = bls_ocr.read_cell(base64.b64encode(buf.getvalue()).decode())
    assert r.deferred is True  # no glyphs -> deferred, not a crash


def test_garbage_input_never_raises():
    _clear()
    assert bls_ocr.read_cell("not-base64!!").deferred is True
    assert bls_ocr.match_cell("", "761")[0] is False
