# bls-ocr

A tiny, **no-ML** reader for the BLS visa-portal **image-grid digit captcha**
(Portugal / Spain / Cyprus). Pure `numpy` + `Pillow`, **CPU-only** — no GPU, no
network, no model server. Ships with a trained bank, so it works out of the box.

![example](assets/example.png)

The captcha shows a 3×3 grid; each cell is a small image of a **3-digit number**
under anti-OCR noise (saturated colour over a pastel dotted background,
strike-through lines, italic shear, scale/rotation jitter). The challenge says
*"select all boxes with number XXX"* — you must pick the cells whose number
equals the challenge.

Generic OCR (Tesseract) and paid grid-solvers fail on this noise. A 7B vision
model (e.g. `qwen2.5-vl`) reads it well but needs a GPU and ~seconds per cell.
**bls-ocr** observes that the font is *fixed* — so once the per-cell noise is
removed, the ten glyphs are linearly separable and a classical pipeline matches
the vision model's accuracy at **~11 ms/cell on a CPU**.

## How it works

```
clean      Otsu on distance-from-background  ·  strike-line removal  ·  despeckle
  ↓
segment    column-projection into exactly 3 tight glyphs
  ↓
normalize  each glyph → 20×28 binary grid
  ↓
classify   k-NN (k=3 majority) over an augmentation-expanded template bank
  ↓
confidence vote-agreement + closeness + class-margin  (per-cell = min of 3 digits)
```

The bundled bank was **bootstrapped by distillation**: a vision-LLM teacher read
real captured cells once, and those reads were segmented into per-digit glyph
exemplars. The teacher is **not** a runtime dependency — inference is pure k-NN.

Each cell read returns a **confidence**. Above the threshold the read is safe to
act on; below it the cell is reported `deferred=True` so *you* decide what to do
with just the uncertain cells (a stronger solver, a human, or a retry).

## Install

```bash
pip install git+https://github.com/FlamesONE/bls-ocr
```

Requires Python ≥ 3.10, `numpy`, `Pillow` (pulled in automatically).

## Usage

```python
import bls_ocr

# one cell (base64 of the cell image) against the challenge number
matched, confidence, read = bls_ocr.match_cell(cell_b64, challenge="761")
if read.deferred:
    ...           # low confidence — hand this one cell to your fallback
elif matched:
    ...           # this cell's number == challenge → select it

# or score a whole grid at once (cells = objects with .element_id and .image_b64)
out = bls_ocr.select_cells(cells, challenge="761")
print(out.selected)         # ids confidently == challenge  → click these
print(out.deferred)         # ids the reader is unsure about → your fallback
print(out.confident_other)  # ids confidently != challenge  → skip
```

Raw read (no challenge):

```python
r = bls_ocr.read_cell(cell_b64)      # r.digits = "761", r.confidence = 0.94
```

Run the bundled demo:

```bash
python examples/demo.py     # solves the sample grid, writes assets/example.png
```

## Accuracy

Measured on **73 held-out cells** (never used to build the bank):

| threshold | auto-solved on-device | accuracy on auto-solved | wrong-but-confident |
|----------:|----------------------:|------------------------:|--------------------:|
| 0.70      | 86%                   | **100%**                | **0**               |
| **0.75** (default) | ~80%         | **100%**                | **0**               |
| 0.85      | 66%                   | **100%**                | **0**               |

- Raw read accuracy (no threshold): **94.1% per digit**, **90.4% per cell**.
- A confident error first appears only **below 0.70**; the default 0.75 keeps a margin.
- **0 false positives** — a low-quality read scores low and defers rather than
  selecting the wrong cell (the only dangerous failure mode).
- Label audit: **0** confident disagreements with the teacher labels (no poisoning).
- On a separate hand-verified grid: **9/9 digits correct, 0 false positives**.

Accuracy improves as the bank grows — see *Growing the bank*.

## Resources

| metric | value |
|---|---|
| per-cell read (warm) | **~11 ms** |
| full 9-cell grid | **~98 ms** |
| cold bank load (one-time) | ~2.7 s |
| memory (bank in RAM) | ~36 MB |
| bundled bank on disk | 1,479 glyphs, **271 KB** |
| dependencies | `numpy`, `Pillow` |
| GPU / network / model server | **none** |

## Growing the bank

The reader gets more confident (fewer deferrals) with more glyph exemplars. Drop
your own labeled cells into a folder, one sub-folder per 3-digit label, then:

```bash
# <collect>/761/anything.png , <collect>/238/anything.png , ...
python tools/build_bank.py --collect ./my_cells --bank ./my_bank
BLS_OCR_BANK=./my_bank python examples/demo.py
```

## Configuration (env)

| var | default | meaning |
|---|---|---|
| `BLS_OCR_BANK` | bundled | template-bank directory (`<bank>/glyphs/<digit>/*.png`) |
| `BLS_OCR_THRESHOLD` | 0.75 | auto-accept confidence (floored at 0.70) |
| `BLS_OCR_AUG_PER_GLYPH` | 60 | max synthetic copies per source glyph |
| `BLS_OCR_TARGET_PER_DIGIT` | 1500 | target template count per class (bounds RAM) |

## License

MIT © FlamesONE
