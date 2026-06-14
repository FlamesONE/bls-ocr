"""bls-ocr: a tiny, no-ML reader for the BLS image-grid digit captcha.

The BLS visa-portal captcha (Portugal/Spain/Cyprus) renders a 3x3 grid where
each cell is a small image of a 3-digit number under anti-OCR noise: a saturated
colour over a pastel dotted background, horizontal strike-through lines, italic
shear, and scale/rotation jitter. The challenge text says "select all boxes with
number XXX"; the task is to pick the cells whose number equals the challenge.

The font is fixed, so once the per-cell noise is removed the ten glyphs are
linearly separable and a classical pipeline beats both generic OCR (Tesseract)
and a 7B vision model on cost/latency, on CPU, with no GPU:

    clean   (Otsu on distance-from-background, strike-line removal, despeckle)
      -> segment   (column-projection into exactly 3 tight glyphs)
      -> normalize (each glyph to a 20x28 binary grid)
      -> classify  (k-NN, k=3 majority, over an augmentation-expanded bank)
      -> confidence (vote agreement + closeness + class margin; per-cell = min)

The bundled template bank was bootstrapped by distilling a vision-LLM teacher's
reads of real captured cells into per-digit glyph exemplars -- but the teacher is
NOT a runtime dependency: inference is pure numpy + Pillow k-NN.

A cell is auto-accepted only when its confidence clears a threshold; below that
it is reported as *deferred* (``deferred=True``) so the caller can route just the
uncertain cells to whatever fallback it likes (a stronger solver, a human, or a
retry). On held-out cells, above-threshold reads are ~100% accurate with zero
false positives, so confident reads are safe to act on.

Everything is lazy and degrades gracefully: when numpy/Pillow are missing or the
bank is absent/empty, :func:`available` returns ``False`` and the read functions
return a deferring result rather than raising.

Bank layout (the bundled default, or override via env ``BLS_OCR_BANK``)::

    <bank>/glyphs/<digit>/<anything>.png   # one binary glyph image per file

Grow the bank from your own labeled cells with ``tools/build_bank.py``.
"""

from __future__ import annotations

import base64
import io
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

import logging

_logger = logging.getLogger("bls_ocr")


class _Log:
    """Tiny structlog-style shim over stdlib logging so the library has no
    third-party logging dependency (numpy + Pillow are the only hard deps)."""

    def _emit(self, level: int, event: str, **kw: object) -> None:
        if _logger.isEnabledFor(level):
            extra = " ".join(f"{k}={v}" for k, v in kw.items())
            _logger.log(level, "%s %s", event, extra) if extra else _logger.log(level, event)

    def debug(self, event: str, **kw: object) -> None:
        self._emit(logging.DEBUG, event, **kw)

    def info(self, event: str, **kw: object) -> None:
        self._emit(logging.INFO, event, **kw)

    def warning(self, event: str, **kw: object) -> None:
        self._emit(logging.WARNING, event, **kw)


log = _Log()

# Normalized digit grid for template matching (matches the offline winner).
_DW, _DH = 20, 28
_KNN_K = 3


def _env_float(name: str, default: float) -> float:
    """Parse a float env var, falling back to ``default`` on empty/invalid."""
    try:
        return float(os.environ.get(name, "").strip() or default)
    except ValueError:
        log.warning("primitive_ocr_invalid_env", name=name, value=os.environ.get(name))
        return default


# Augmentation copies per clean source glyph when growing the bank in-memory.
_AUG_PER_GLYPH = max(0, int(_env_float("BLS_OCR_AUG_PER_GLYPH", 60)))
# Auto-accept threshold. Measured on 73 held-out harvested cells: a confident
# read clears 100% accuracy with ZERO wrong-but-confident reads down to ~0.70
# (a single confident error first appears below 0.70). 0.75 sits just above that
# boundary with margin: ~80% of cells auto-solve on-box, the rest defer to the fallback.
# The floor stops a misconfigured low value from disabling gating and acting on a
# garbage read as a confident match (the dangerous failure).
_MIN_SAFE_THRESHOLD = 0.7
_DEFAULT_THRESHOLD = max(_MIN_SAFE_THRESHOLD, _env_float("BLS_OCR_THRESHOLD", 0.75))
# Keep the in-memory augmented bank bounded as the on-disk bank grows: cap source
# glyphs loaded per digit, and target a roughly constant template count per class
# (more real glyphs -> fewer synthetic copies), so k-NN cost/memory stay flat.
_MAX_GLYPHS_PER_DIGIT = max(1, int(_env_float("BLS_OCR_MAX_GLYPHS_PER_DIGIT", 200)))
_TARGET_TEMPLATES_PER_DIGIT = max(1, int(_env_float("BLS_OCR_TARGET_PER_DIGIT", 1500)))
# Cap accumulated labeled cells per 3-digit label so the on-disk collect dir
# (data flywheel) cannot grow unbounded; once a label is well-covered we stop.
_COLLECT_CAP_PER_LABEL = max(1, int(_env_float("BLS_OCR_COLLECT_CAP", 300)))


def _bank_dir() -> Path:
    """Resolve the template-bank directory.

    ``BLS_OCR_BANK`` env override, else the bank bundled inside the package
    (``bls_ocr/bank``) so the reader works out of the box after ``pip install``.
    """
    env = os.environ.get("BLS_OCR_BANK")
    if env:
        return Path(env).expanduser()
    return Path(__file__).resolve().parent / "bank"


@dataclass(slots=True)
class PrimitiveResult:
    """Outcome of a primitive read of one cell.

    ``digits`` is the 3-char read (or ``None`` on segmentation/availability
    failure). ``confidence`` is the per-cell confidence in [0, 1] (the weakest
    of its 3 digit confidences). ``deferred`` is True when the caller should NOT
    trust this read and should route the cell to the fallback instead —
    either because the primitive is unavailable, segmentation failed, or the
    confidence is below ``threshold``.
    """

    digits: str | None
    confidence: float
    deferred: bool
    status: str = "ok"


@lru_cache(maxsize=1)
def _deps_available() -> bool:
    """True when numpy and Pillow import cleanly. Cached (cannot change)."""
    try:
        import numpy  # noqa: F401
        from PIL import Image  # noqa: F401
    except ImportError:
        return False
    return True


# ---------------------------------------------------------------------------
# data flywheel: accumulate labeled cells for offline bank growth
# ---------------------------------------------------------------------------


def _collect_dir() -> Path | None:
    """Resolve the accumulating labeled-cell dir, or None when collection is off.

    Gated by ``BLS_OCR_COLLECT``: set it to a directory path to enable, or
    to ``1``/``true`` to use a default under the bank dir. Unset -> disabled.
    """
    raw = os.environ.get("BLS_OCR_COLLECT", "").strip()
    if not raw or raw.lower() in {"0", "false", "no"}:
        return None
    if raw.lower() in {"1", "true", "yes"}:
        return _bank_dir() / "collected_cells"
    return Path(raw).expanduser()


def append_labeled_cell(image_b64: str, label: str, *, source: str = "unknown") -> bool:
    """Best-effort append of one labeled cell image into the collect dir.

    Writes ``<collect>/<label>/<source>_<hash>.png`` so a later
    ``tools/build_primitive_bank.py`` run can segment them into per-digit
    glyphs. ``label`` should be the 3-digit ground truth (from a stronger fallback solver /
    a confirmed solve). Never raises; returns True only when a file was written.
    Disabled (returns False) unless ``BLS_OCR_COLLECT`` is set.
    """
    digits = "".join(ch for ch in (label or "") if ch.isdigit())
    if len(digits) != 3:
        return False
    collect = _collect_dir()
    if collect is None or not _deps_available():
        return False
    try:
        import hashlib

        sub = collect / digits
        sub.mkdir(parents=True, exist_ok=True)
        if sum(1 for _ in sub.glob("*.png")) >= _COLLECT_CAP_PER_LABEL:
            return False  # this label is already well-covered — stop accumulating
        raw = base64.b64decode(image_b64)
        digest = hashlib.sha1(raw).hexdigest()[:16]  # noqa: S324 — dedup id, not security
        dest = sub / f"{source}_{digest}.png"
        if dest.exists():
            return False
        from PIL import Image

        Image.open(io.BytesIO(raw)).convert("RGB").save(dest, "PNG")
        return True
    except Exception as exc:
        log.debug("primitive_ocr_collect_error", err=str(exc))
        return False


# ---------------------------------------------------------------------------
# clean / segment pipeline (ported from the offline winner + clean_lib)
# ---------------------------------------------------------------------------


def _otsu_threshold(vals):
    import numpy as np

    hist, _ = np.histogram(vals, bins=256, range=(0, 255))
    hist = hist.astype(np.float64)
    total = hist.sum()
    if total == 0:
        return 128.0
    sum_all = np.dot(np.arange(256), hist)
    w_b = 0.0
    sum_b = 0.0
    max_var = -1.0
    thr = 128.0
    for t in range(256):
        w_b += hist[t]
        if w_b == 0:
            continue
        w_f = total - w_b
        if w_f == 0:
            break
        sum_b += t * hist[t]
        m_b = sum_b / w_b
        m_f = (sum_all - sum_b) / w_f
        var = w_b * w_f * (m_b - m_f) ** 2
        if var > max_var:
            max_var = var
            thr = t
    return thr


def _estimate_bg(rgb, frame=6):
    import numpy as np

    h, w = rgb.shape[:2]
    f = min(frame, h // 3, w // 3)
    f = max(f, 1)
    border = np.concatenate(
        [
            rgb[:f].reshape(-1, 3),
            rgb[-f:].reshape(-1, 3),
            rgb[:, :f].reshape(-1, 3),
            rgb[:, -f:].reshape(-1, 3),
        ]
    )
    return np.median(border, axis=0)


def _connected_components(mask):
    import numpy as np

    h, w = mask.shape
    labels = np.zeros((h, w), dtype=np.int32)
    cur = 0
    sizes: dict[int, int] = {}
    stack: list[tuple[int, int]] = []
    for sy in range(h):
        for sx in range(w):
            if mask[sy, sx] and labels[sy, sx] == 0:
                cur += 1
                cnt = 0
                stack.append((sy, sx))
                labels[sy, sx] = cur
                while stack:
                    y, x = stack.pop()
                    cnt += 1
                    for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        ny, nx = y + dy, x + dx
                        if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = cur
                            stack.append((ny, nx))
                sizes[cur] = cnt
    return labels, sizes


def _remove_strike(mask, frac=0.55):
    out = mask.copy()
    h, w = mask.shape
    thr = frac * w
    for y in range(h):
        row = mask[y]
        best = 0
        run = 0
        for v in row:
            if v:
                run += 1
                if run > best:
                    best = run
            else:
                run = 0
        if best > thr:
            out[y] = False
    return out


def _despeckle(mask, min_size=25):
    import numpy as np

    labels, sizes = _connected_components(mask)
    keep = np.zeros(mask.shape, dtype=bool)
    for lab, sz in sizes.items():
        if sz >= min_size:
            keep |= labels == lab
    return keep


def _segment_thirds(mask):
    import numpy as np

    cols = mask.any(axis=0)
    xs = np.where(cols)[0]
    if xs.size == 0:
        w = mask.shape[1]
        step = w / 3.0
        return [(int(i * step), int((i + 1) * step)) for i in range(3)]
    x0, x1 = int(xs[0]), int(xs[-1])
    proj = mask[:, x0 : x1 + 1].sum(axis=0).astype(np.float64)
    width = x1 - x0 + 1
    gaps: list[tuple[int, int]] = []
    inrun = False
    gs = 0
    for i, v in enumerate(proj):
        if v == 0:
            if not inrun:
                inrun = True
                gs = i
        elif inrun:
            inrun = False
            gaps.append((gs, i - 1))
    if inrun:
        gaps.append((gs, len(proj) - 1))
    interior = [g for g in gaps if g[0] > 0 and g[1] < width - 1]
    boxes = None
    if len(interior) >= 2:
        interior.sort(key=lambda g: g[1] - g[0], reverse=True)
        cuts = sorted((g[0] + g[1]) // 2 for g in interior[:2])
        c0, c1 = cuts
        boxes = [(x0, x0 + c0), (x0 + c0 + 1, x0 + c1), (x0 + c1 + 1, x1)]
    if boxes is None:
        step = width / 3.0
        boxes = [(x0 + int(i * step), x0 + int((i + 1) * step) - 1) for i in range(3)]
        boxes[-1] = (boxes[-1][0], x1)
    return boxes


def _tight_glyph(mask, box):
    import numpy as np

    x0, x1 = box
    sub = mask[:, x0 : x1 + 1]
    rows = sub.any(axis=1)
    colz = sub.any(axis=0)
    if not rows.any() or not colz.any():
        return None
    ry = np.where(rows)[0]
    rx = np.where(colz)[0]
    return sub[ry[0] : ry[-1] + 1, rx[0] : rx[-1] + 1].copy()


def _clean_cell(rgb):
    """Full clean+segment pipeline on an RGB np array -> list of 3 glyph masks."""
    import numpy as np

    bg = _estimate_bg(rgb)
    dist = np.sqrt(((rgb.astype(np.float64) - bg) ** 2).sum(axis=2))
    dn = dist / (dist.max() + 1e-9) * 255.0
    thr = _otsu_threshold(dn.ravel())
    mask = dn > thr
    mask = _remove_strike(mask, 0.55)
    mask = _despeckle(mask, 25)
    boxes = _segment_thirds(mask)
    return [_tight_glyph(mask, b) for b in boxes]


def _norm_vec(glyph):
    """Tight binary glyph -> normalized _DW x _DH float vector in {0,1}."""
    if glyph is None or glyph.size == 0:
        return None
    import numpy as np
    from PIL import Image

    im = Image.fromarray((glyph * 255).astype(np.uint8)).resize((_DW, _DH), Image.BILINEAR)
    return (np.asarray(im) > 110).astype(np.float32).ravel()


# ---------------------------------------------------------------------------
# in-memory augmentation (grows a tiny clean glyph bank for robustness)
# ---------------------------------------------------------------------------


def _dilate(mask):
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    return out


def _erode(mask):
    out = mask.copy()
    out[1:] &= mask[:-1]
    out[:-1] &= mask[1:]
    out[:, 1:] &= mask[:, :-1]
    out[:, :-1] &= mask[:, 1:]
    return out


def _affine_glyph(glyph, rng, scale_max=0.16, shear_max_deg=11.0, rot_max_deg=11.0):
    import numpy as np
    from PIL import Image

    g = Image.fromarray((glyph * 255).astype(np.uint8))
    gw, gh = g.size
    sc = 1.0 + rng.uniform(-scale_max, scale_max)
    nw, nh = max(3, int(gw * sc)), max(3, int(gh * sc))
    g = g.resize((nw, nh), Image.BILINEAR)
    rot = rng.uniform(-rot_max_deg, rot_max_deg)
    g = g.rotate(rot, expand=True, resample=Image.BILINEAR, fillcolor=0)
    shear = np.tan(np.radians(rng.uniform(-shear_max_deg, shear_max_deg)))
    w2, h2 = g.size
    g = g.transform(
        (w2 + int(abs(shear) * h2) + 1, h2),
        Image.AFFINE,
        (1, shear, -shear * h2 if shear < 0 else 0, 0, 1, 0),
        resample=Image.BILINEAR,
        fillcolor=0,
    )
    return np.asarray(g) > 90


def _crop_tight(mask):
    import numpy as np

    rows = mask.any(axis=1)
    colz = mask.any(axis=0)
    if not rows.any() or not colz.any():
        return None
    ry = np.where(rows)[0]
    rx = np.where(colz)[0]
    return mask[ry[0] : ry[-1] + 1, rx[0] : rx[-1] + 1]


def _load_source_glyphs(bank_dir: Path) -> dict[str, list]:
    """Load per-digit clean glyph masks from ``<bank>/glyphs/<digit>/*.png``."""
    import numpy as np
    from PIL import Image

    glyph_root = bank_dir / "glyphs"
    out: dict[str, list] = {}
    if not glyph_root.is_dir():
        return out
    for sub in sorted(glyph_root.iterdir()):
        if not sub.is_dir() or not sub.name.isdigit():
            continue
        imgs = []
        for f in sorted(sub.iterdir()):
            if f.suffix.lower() not in {".png", ".bmp", ".gif"}:
                continue
            try:
                a = np.asarray(Image.open(f).convert("L")) > 127
            except Exception as exc:
                log.debug("primitive_ocr_glyph_load_error", file=str(f), err=str(exc))
                continue
            imgs.append(a)
            if len(imgs) >= _MAX_GLYPHS_PER_DIGIT:
                break
        if imgs:
            out[sub.name] = imgs
    return out


@dataclass(slots=True)
class _Bank:
    """An in-memory, augmentation-expanded template bank for k-NN."""

    mat: object  # np.ndarray (n_templates, _DW*_DH)
    label_idx: object  # np.ndarray (n_templates,) int
    classes: list[str]
    size: int = 0


@lru_cache(maxsize=4)
def _build_bank(bank_path: str, aug_per_glyph: int, seed: int = 20260614) -> _Bank | None:
    """Build (and cache) the augmentation-expanded template bank from disk.

    Returns ``None`` when deps are missing or the bank has no source glyphs, so
    callers degrade to deferring every cell to the fallback. Keyed on the resolved path
    so a rebuilt on-disk bank picks up after a process restart.
    """
    if not _deps_available():
        return None
    import numpy as np

    src = _load_source_glyphs(Path(bank_path))
    if not src:
        return None
    rng = np.random.default_rng(seed)
    labels: list[str] = []
    vecs: list = []
    for digit, glyphs in src.items():
        # Scale augmentation inversely to how many real glyphs this digit has, so
        # each class lands near _TARGET_TEMPLATES_PER_DIGIT regardless of bank size
        # (few real glyphs -> heavy aug; a full bank -> little/none).
        per_glyph = min(aug_per_glyph, max(0, -(-_TARGET_TEMPLATES_PER_DIGIT // len(glyphs)) - 1))
        for g in glyphs:
            v = _norm_vec(g)
            if v is not None:
                labels.append(digit)
                vecs.append(v)
            for _ in range(per_glyph):
                tg = _affine_glyph(g, rng)
                roll = rng.uniform()
                if roll < 0.30:
                    tg = _dilate(tg)
                elif roll < 0.55:
                    tg = _erode(tg)
                tg = _crop_tight(tg)
                v = _norm_vec(tg)
                if v is not None:
                    labels.append(digit)
                    vecs.append(v)
    if not vecs:
        return None
    classes = sorted(set(labels))
    cls_to_idx = {c: i for i, c in enumerate(classes)}
    mat = np.asarray(vecs, dtype=np.float32)
    label_idx = np.asarray([cls_to_idx[c] for c in labels], dtype=np.int32)
    log.info("primitive_ocr_bank_built", templates=int(mat.shape[0]), classes=classes)
    return _Bank(mat=mat, label_idx=label_idx, classes=classes, size=int(mat.shape[0]))


@lru_cache(maxsize=1)
def available() -> bool:
    """True when numpy+Pillow are usable AND a non-empty template bank loads.

    Cached for the process. A missing/empty bank or missing wheels returns
    False so the caller skips the primitive tier and goes straight to the fallback.
    Note: the cache means a bank created mid-process is not picked up until
    restart — acceptable, the bank is grown offline / between runs.
    """
    if not _deps_available():
        return False
    bank = _build_bank(str(_bank_dir()), _AUG_PER_GLYPH)
    return bank is not None and bank.size > 0


# ---------------------------------------------------------------------------
# k-NN classify + confidence (ported from the offline winner)
# ---------------------------------------------------------------------------


def _knn_classify(vec, bank: _Bank, k: int = _KNN_K) -> tuple[str, float]:
    """Classify one normalized glyph vector. Returns (digit, confidence 0-1).

    Distance = mean-absolute (Hamming-style) diff over normalized binary
    vectors. Confidence blends k-NN vote agreement, closeness of the best
    neighbour, and a class-separation margin.
    """
    import numpy as np

    d = np.abs(bank.mat - vec).mean(axis=1)
    kk = min(k, d.shape[0])
    nn = np.argpartition(d, kk - 1)[:kk]
    nn = nn[np.argsort(d[nn])]
    nn_lab = bank.label_idx[nn]
    votes = np.bincount(nn_lab, minlength=len(bank.classes))
    top = int(np.argmax(votes))
    top_votes = int(votes[top])
    pred = bank.classes[top]
    agreement = top_votes / float(kk)
    nn_dist = float(d[nn[0]])

    pred_mask = bank.label_idx == top
    best_pred = float(d[pred_mask].min())
    other = d[~pred_mask]
    best_other = float(other.min()) if other.size else 1.0
    margin = best_other - best_pred

    closeness = max(0.0, 1.0 - nn_dist / 0.30)
    margin_score = min(1.0, max(0.0, margin / 0.06))
    conf = 0.45 * agreement + 0.30 * closeness + 0.25 * margin_score
    return pred, float(conf)


def _read_cell_rgb(rgb, bank: _Bank) -> PrimitiveResult:
    glyphs = _clean_cell(rgb)
    if len(glyphs) != 3 or any(g is None for g in glyphs):
        return PrimitiveResult(digits=None, confidence=0.0, deferred=True, status="segfail")
    digits: list[str] = []
    confs: list[float] = []
    for g in glyphs:
        v = _norm_vec(g)
        if v is None:
            return PrimitiveResult(digits=None, confidence=0.0, deferred=True, status="segfail")
        pred, conf = _knn_classify(v, bank)
        digits.append(pred)
        confs.append(conf)
    return PrimitiveResult(
        digits="".join(digits),
        confidence=float(min(confs)),
        deferred=False,
        status="ok",
    )


def _decode_rgb(image_b64: str):
    import numpy as np
    from PIL import Image

    raw = base64.b64decode(image_b64)
    img = Image.open(io.BytesIO(raw)).convert("RGB")
    img.load()
    return np.asarray(img)


def read_cell(image_b64: str, *, threshold: float | None = None) -> PrimitiveResult:
    """Read the 3-digit number in one base64 cell image (no challenge needed).

    Never raises: on any failure (deps/bank missing, decode error, segmentation
    failure, low confidence) returns a :class:`PrimitiveResult` with
    ``deferred=True`` so the caller routes the cell to the fallback.
    """
    thr = _DEFAULT_THRESHOLD if threshold is None else threshold
    if not _deps_available():
        return PrimitiveResult(digits=None, confidence=0.0, deferred=True, status="no_deps")
    bank = _build_bank(str(_bank_dir()), _AUG_PER_GLYPH)
    if bank is None or bank.size == 0:
        return PrimitiveResult(digits=None, confidence=0.0, deferred=True, status="no_bank")
    try:
        rgb = _decode_rgb(image_b64)
    except Exception as exc:
        log.debug("primitive_ocr_decode_error", err=str(exc))
        return PrimitiveResult(digits=None, confidence=0.0, deferred=True, status="decode_error")
    try:
        result = _read_cell_rgb(rgb, bank)
    except Exception as exc:
        log.debug("primitive_ocr_read_error", err=str(exc))
        return PrimitiveResult(digits=None, confidence=0.0, deferred=True, status="read_error")
    if result.digits is not None and result.confidence < thr:
        result.deferred = True
        result.status = "low_conf"
    return result


def match_cell(
    image_b64: str, challenge: str, *, threshold: float | None = None
) -> tuple[bool, float, PrimitiveResult]:
    """Read a cell and decide whether it confidently matches the challenge.

    Returns ``(matched, confidence, result)``:
      * ``matched`` is True only when the read is confident (not deferred) AND
        the digits equal ``challenge`` — safe to select.
      * a confident read that does NOT equal the challenge yields
        ``matched=False`` with ``result.deferred=False`` — safe to *exclude*
        without a the fallback call.
      * an unavailable / segmentation / low-confidence read yields
        ``matched=False`` with ``result.deferred=True`` — route to the fallback.
    """
    res = read_cell(image_b64, threshold=threshold)
    matched = (not res.deferred) and res.digits is not None and res.digits == challenge
    return matched, res.confidence, res


@dataclass(slots=True)
class PrimitiveSelectOutcome:
    """Aggregate result of a primitive pass over a grid of cells.

    ``selected`` are element ids the primitive confidently read AS the challenge.
    ``deferred`` are element ids the primitive was not confident about (route
    these to the fallback). ``confident_other`` are ids confidently read as
    NOT the challenge (safely excluded without the fallback). ``reads`` maps element id
    to the primitive result for observability / active learning.
    """

    selected: list[str] = field(default_factory=list)
    deferred: list[str] = field(default_factory=list)
    confident_other: list[str] = field(default_factory=list)
    reads: dict[str, PrimitiveResult] = field(default_factory=dict)


def select_cells(
    cells, challenge: str, *, threshold: float | None = None
) -> PrimitiveSelectOutcome:
    """Run the primitive read over a grid of cells (objects with ``element_id``
    and ``image_b64``), bucketing each into selected / deferred / confident-other.

    Synchronous & CPU-bound — wrap call sites in ``asyncio.to_thread``. When the
    primitive is unavailable / bank-empty, EVERY cell is deferred so the caller's
    behaviour is exactly as today (straight to the fallback). Never raises.
    """
    out = PrimitiveSelectOutcome()
    for cell in cells:
        eid = getattr(cell, "element_id", None)
        b64 = getattr(cell, "image_b64", None)
        if eid is None or b64 is None:
            continue
        matched, _conf, res = match_cell(b64, challenge, threshold=threshold)
        out.reads[eid] = res
        if res.deferred:
            out.deferred.append(eid)
        elif matched:
            out.selected.append(eid)
        else:
            out.confident_other.append(eid)
    return out
