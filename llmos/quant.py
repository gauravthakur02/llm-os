"""Weight quantization.

LLM decoding is memory-bandwidth bound: every generated token reads every
weight once. Storing weights in fewer bits therefore makes decoding
proportionally faster *and* lets bigger models fit in RAM/VRAM.

Formats (block-wise symmetric, block size GROUP along the input dimension):

  f32  4.0   bytes/weight  reference
  f16  2.0   bytes/weight  lossless for most checkpoints
  q8   1.125 bytes/weight  int8 + one f32 scale per 32 weights, ~lossless
  q4   0.625 bytes/weight  4-bit + one f32 scale per 32 weights, small loss

q4 packing: within each 32-weight block, byte j holds element j in its low
nibble and element j+16 in its high nibble (values stored as v+8, v in [-8, 7]).
That layout keeps both halves contiguous so the C kernels vectorize.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

GROUP = 32
KINDS = ("f32", "f16", "q8", "q4")
Q4_SCALE_DIVISORS = np.linspace(6.0, 8.5, 11)


def table_kind(kind: str) -> str:
    """Format for the embedding table and LM head. They are the most
    quantization-sensitive matrices, so q4 models keep them at q8."""
    return "q8" if kind == "q4" else kind


BYTES_PER_WEIGHT = {"f32": 4.0, "f16": 2.0, "q8": 1.0 + 4 / GROUP, "q4": 0.5 + 4 / GROUP}


@dataclass
class QTensor:
    """A 2-D weight matrix (out_features, in_features) in some storage format."""

    kind: str
    shape: tuple[int, int]
    data: np.ndarray            # f32/f16 values, int8 (q8) or packed uint8 (q4)
    scales: np.ndarray | None = None  # (out, in // GROUP) float32 for q8/q4

    @property
    def nbytes(self) -> int:
        return self.data.nbytes + (self.scales.nbytes if self.scales is not None else 0)


def can_quantize(shape: tuple[int, ...]) -> bool:
    return len(shape) == 2 and shape[1] % GROUP == 0


def quantize(w: np.ndarray, kind: str) -> QTensor:
    """Quantize a 2-D float matrix. Falls back to f16 if the shape can't be blocked."""
    if kind not in KINDS:
        raise ValueError(f"unknown quantization {kind!r}; choose from {KINDS}")
    if w.ndim != 2:
        raise ValueError("quantize expects a 2-D matrix")
    shape = (int(w.shape[0]), int(w.shape[1]))
    if kind in ("q8", "q4") and not can_quantize(shape):
        kind = "f16"
    if kind == "f32":
        return QTensor("f32", shape, np.ascontiguousarray(w, dtype=np.float32))
    if kind == "f16":
        return QTensor("f16", shape, np.ascontiguousarray(w, dtype=np.float16))

    out, n_in = shape
    nb = n_in // GROUP
    scales = np.empty((out, nb), dtype=np.float32)
    if kind == "q8":
        data = np.empty((out, n_in), dtype=np.int8)
    else:
        data = np.empty((out, n_in // 2), dtype=np.uint8)
    step = max(1, (1 << 22) // n_in)  # ~4M weights per chunk bounds peak memory
    lib = None
    if kind == "q4":
        from . import kernels  # the native version of the same search is ~50x faster
        lib = kernels.get()
        divs = np.ascontiguousarray(Q4_SCALE_DIVISORS, dtype=np.float64)
    for r in range(0, out, step):
        chunk = np.ascontiguousarray(w[r:r + step], dtype=np.float32)
        if lib is not None:
            d = data[r:r + step]
            s = scales[r:r + step]
            lib.llmos_quantize_q4(chunk.ctypes.data, chunk.shape[0], n_in, divs.ctypes.data,
                                  len(divs), d.ctypes.data, s.ctypes.data)
            continue
        d, s = _quantize_rows(chunk, kind)
        data[r:r + step], scales[r:r + step] = d, s
    return QTensor(kind, shape, data, scales)


def _quantize_rows(w: np.ndarray, kind: str) -> tuple[np.ndarray, np.ndarray]:
    out, n_in = w.shape
    nb = n_in // GROUP
    blocks = w.reshape(out, nb, GROUP)
    amax = np.abs(blocks).max(axis=-1)
    if kind == "q8":
        scales = (amax / 127.0).astype(np.float32)
        safe = np.where(scales > 0, scales, 1.0)
        q = np.rint(blocks / safe[..., None])
        return np.clip(q, -127, 127).astype(np.int8).reshape(out, n_in), scales
    # q4: with only 16 levels the naive scale (amax/7) wastes precision on the
    # single largest weight. Try a range of scales per block and keep the one
    # with the lowest squared error (free at runtime, ~2x lower KL on real models).
    best_err = best_s = None
    for div in Q4_SCALE_DIVISORS:
        s = np.maximum(amax / div, 1e-30)
        q = np.clip(np.rint(blocks / s[..., None]), -8, 7)
        err = np.square(q * s[..., None] - blocks).sum(axis=-1)
        if best_err is None:
            best_err, best_s = err, s
        else:
            better = err < best_err
            best_err = np.where(better, err, best_err)
            best_s = np.where(better, s, best_s)
    scales = np.where(amax > 0, best_s, 0.0).astype(np.float32)
    safe = np.where(scales > 0, scales, 1.0)
    q = (np.clip(np.rint(blocks / safe[..., None]), -8, 7) + 8).astype(np.uint8)
    half = GROUP // 2
    packed = q[..., :half] | (q[..., half:] << 4)
    return packed.reshape(out, n_in // 2), scales


def dequantize(qt: QTensor, rows: slice | np.ndarray | None = None) -> np.ndarray:
    """Return float32 weights (optionally only some output rows)."""
    sel = slice(None) if rows is None else rows
    data = qt.data[sel]
    if qt.kind in ("f32", "f16"):
        return np.asarray(data, dtype=np.float32)
    n = data.shape[0]
    n_in = qt.shape[1]
    nb = n_in // GROUP
    scales = np.asarray(qt.scales[sel], dtype=np.float32)
    if qt.kind == "q8":
        vals = data.reshape(n, nb, GROUP).astype(np.float32)
    else:
        p = data.reshape(n, nb, GROUP // 2)
        lo = (p & 0x0F).astype(np.int8) - 8
        hi = (p >> 4).astype(np.int8) - 8
        vals = np.concatenate([lo, hi], axis=-1).astype(np.float32)
    return (vals * scales[..., None]).reshape(n, n_in)


def as_qtensor(w, kind: str) -> QTensor:
    """Bring a weight (raw array or already-quantized QTensor) into a QTensor.

    Pre-quantized weights are kept as they are; converting between quantized
    formats would only lose precision.
    """
    if isinstance(w, QTensor):
        return w
    w = np.asarray(w)
    if kind == "f16" and w.dtype == np.float16:
        return QTensor("f16", (w.shape[0], w.shape[1]), w)  # zero-copy from mmap
    if kind == "f32" and w.dtype == np.float32:
        return QTensor("f32", (w.shape[0], w.shape[1]), w)
    return quantize(np.asarray(w, dtype=np.float32), kind)
