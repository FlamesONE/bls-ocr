"""bls-ocr demo: read the bundled sample grid and render an annotated image.

    python examples/demo.py

Loads examples/sample_grid (9 cells of a real captcha, challenge 761), solves it
with the bundled bank, prints the per-cell verdict, and writes assets/example.png.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

import bls_ocr

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
GRID = HERE / "sample_grid"


@dataclass
class Cell:
    element_id: str
    image_b64: str


def _b64(path: Path) -> str:
    return base64.b64encode(path.read_bytes()).decode()


def _font(size: int, bold: bool = True):
    cands = []
    if bold:
        cands.append("/System/Library/Fonts/Supplemental/Arial Bold.ttf")
    cands += [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for p in cands:
        try:
            return ImageFont.truetype(p, size)
        except Exception:
            continue
    return ImageFont.load_default()


def main() -> None:
    meta = json.loads((GRID / "grid.json").read_text())
    challenge = meta["challenge"]
    paths = sorted(GRID.glob("cell*.png"), key=lambda p: int(p.stem[4:]))
    cells = [Cell(element_id=str(i), image_b64=_b64(p)) for i, p in enumerate(paths)]

    print(f"bls-ocr {bls_ocr.__version__}  available={bls_ocr.available()}  challenge={challenge}\n")
    out = bls_ocr.select_cells(cells, challenge)
    for i, _p in enumerate(paths):
        r = out.reads[str(i)]
        tag = "SELECT" if str(i) in out.selected else ("defer" if str(i) in out.deferred else "skip")
        print(f"  cell {i}: read={r.digits}  conf={r.confidence:.2f}  -> {tag}")
    print(f"\nselected (== {challenge}): {sorted(int(i) for i in out.selected)}")
    print(f"deferred (low confidence): {sorted(int(i) for i in out.deferred)}")

    # render annotated montage
    imgs = [Image.open(p).convert("RGB") for p in paths]
    sc = 1.6
    cw, ch = int(imgs[0].width * sc), int(imgs[0].height * sc)
    imgs = [im.resize((cw, ch), Image.LANCZOS) for im in imgs]
    gap, margin, hdr, ann, legend = 30, 28, 60, 30, 56
    W = 3 * cw + 2 * gap + 2 * margin
    H = hdr + 3 * (ch + ann) + legend + margin
    cv = Image.new("RGB", (W, H), (252, 252, 252))
    d = ImageDraw.Draw(cv)
    GREEN, YEL, GRAY, INK = (28, 160, 60), (210, 150, 0), (130, 130, 130), (25, 25, 25)
    d.text((margin, 18), f"bls-ocr   challenge = {challenge}", fill=INK, font=_font(30))
    for i, im in enumerate(imgs):
        r, c = divmod(i, 3)
        x = margin + c * (cw + gap)
        y = hdr + r * (ch + ann)
        res = out.reads[str(i)]
        if str(i) in out.selected:
            col, tag = GREEN, "MATCH"
        elif str(i) in out.deferred:
            col, tag = YEL, "low-conf"
        else:
            col, tag = GRAY, "no-match"
        cv.paste(im, (x, y))
        d.rectangle([x - 3, y - 3, x + cw + 2, y + ch + 2], outline=col, width=4)
        d.text((x + 2, y + ch + 5), f"{res.digits}   {tag}  ({res.confidence:.2f})", fill=col, font=_font(20))
    ly = H - legend + 6

    def swatch(x, col, txt):
        d.rectangle([x, ly + 2, x + 22, ly + 24], fill=col)
        d.text((x + 30, ly + 2), txt, fill=INK, font=_font(17, False))

    swatch(margin, GREEN, "selected (== challenge)")
    swatch(margin + 250, YEL, "low confidence (defer)")
    swatch(margin + 500, GRAY, "confident non-match")
    (ROOT / "assets").mkdir(exist_ok=True)
    cv.save(ROOT / "assets" / "example.png")
    print(f"\nwrote {ROOT / 'assets' / 'example.png'}")


if __name__ == "__main__":
    main()
