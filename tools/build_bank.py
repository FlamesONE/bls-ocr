"""Build / grow the bls-ocr digit-glyph bank from labeled captcha cells.

Point this at a directory of labeled cells, one sub-folder per 3-digit label::

    <collect>/<3-digit-label>/<anything>.png      # e.g. 761/sample_01.png

It segments each labeled 3-digit cell into 3 tight glyphs (reusing bls_ocr's
exact clean/segment pipeline), maps each glyph to its digit by position, and
writes the per-digit glyph bank::

    <bank>/glyphs/<digit>/<src>_<pos>.png

which bls_ocr loads (env BLS_OCR_BANK, else the bundled default). Idempotent:
re-running adds new glyphs and skips ones already written.

Usage:
    python tools/build_bank.py --collect DIR [--bank DIR] [--limit N]

Defaults: --collect $BLS_OCR_COLLECT, --bank $BLS_OCR_BANK (else the bundled bank).
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

# Reuse bls_ocr's clean/segment pipeline so the bank matches inference exactly.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bls_ocr import reader as primitive_ocr  # noqa: E402

_IMG_EXTS = {".png", ".bmp", ".gif", ".jpg", ".jpeg"}


def _resolve_collect(arg: str | None) -> Path:
    if arg:
        return Path(arg).expanduser()
    env = os.environ.get("BLS_OCR_COLLECT", "").strip()
    if env and env.lower() not in {"0", "1", "true", "yes", "false", "no"}:
        return Path(env).expanduser()
    return primitive_ocr._bank_dir() / "collected_cells"


def _resolve_bank(arg: str | None) -> Path:
    if arg:
        return Path(arg).expanduser()
    return primitive_ocr._bank_dir()


def _save_glyph(bank: Path, digit: str, stem: str, pos: int, glyph) -> bool:
    sub = bank / "glyphs" / digit
    sub.mkdir(parents=True, exist_ok=True)
    dest = sub / f"{stem}_{pos}.png"
    if dest.exists():
        return False
    Image.fromarray(glyph.astype(np.uint8) * 255).save(dest, "PNG")
    return True


def build(collect: Path, bank: Path, limit: int | None) -> dict[str, int]:
    per_digit: dict[str, int] = {}
    seg_fail = 0
    cells = 0
    if not collect.is_dir():
        print(f"collect dir not found: {collect}")
        return per_digit
    for label_dir in sorted(collect.iterdir()):
        label = label_dir.name
        if not (label_dir.is_dir() and label.isdigit() and len(label) == 3):
            continue
        for f in sorted(label_dir.iterdir()):
            if f.suffix.lower() not in _IMG_EXTS:
                continue
            if limit is not None and cells >= limit:
                break
            try:
                rgb = np.asarray(Image.open(f).convert("RGB"))
            except Exception as ex:  # noqa: BLE001 — skip unreadable, keep going
                print(f"  skip unreadable {f}: {str(ex)[:80]}")
                continue
            cells += 1
            glyphs = primitive_ocr._clean_cell(rgb)
            if len(glyphs) != 3 or any(g is None for g in glyphs):
                seg_fail += 1
                continue
            for pos, (digit, glyph) in enumerate(zip(label, glyphs, strict=True)):
                if _save_glyph(bank, digit, f.stem, pos, glyph):
                    per_digit[digit] = per_digit.get(digit, 0) + 1
    print(f"\nprocessed {cells} cells, {seg_fail} segmentation failures")
    print(f"glyphs written per digit: {dict(sorted(per_digit.items()))}")
    print(f"bank: {bank / 'glyphs'}")
    return per_digit


def main() -> int:
    ap = argparse.ArgumentParser(description="Build primitive digit-glyph bank.")
    ap.add_argument("--collect", default=None, help="labeled-cell dir")
    ap.add_argument("--bank", default=None, help="output bank dir")
    ap.add_argument("--limit", type=int, default=None, help="max cells to process")
    args = ap.parse_args()
    collect = _resolve_collect(args.collect)
    bank = _resolve_bank(args.bank)
    print(f"collect: {collect}\nbank:    {bank}")
    build(collect, bank, args.limit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
