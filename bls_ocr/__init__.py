"""bls-ocr — a tiny, no-ML reader for the BLS image-grid digit captcha.

Pure numpy + Pillow. CPU-only, no GPU, no network, no model server. Ships with a
bundled template bank so it works out of the box::

    import bls_ocr

    matched, confidence, read = bls_ocr.match_cell(cell_image_b64, challenge="761")
    if read.deferred:
        ...  # low confidence — route this one cell to your own fallback
    elif matched:
        ...  # this cell's number == challenge: select it

See :func:`bls_ocr.select_cells` to score a whole 9-cell grid at once.
"""

from bls_ocr.reader import PrimitiveResult as CellRead
from bls_ocr.reader import PrimitiveSelectOutcome as GridResult
from bls_ocr.reader import (
    append_labeled_cell,
    available,
    match_cell,
    read_cell,
    select_cells,
)

__version__ = "0.1.0"

__all__ = [
    "CellRead",
    "GridResult",
    "append_labeled_cell",
    "available",
    "match_cell",
    "read_cell",
    "select_cells",
]
