"""CPU backend: NumPy for the glue, native SIMD/OpenMP kernels for the heavy math.

Decode (1 token at a time) is a matrix-vector product per weight matrix and is
memory-bandwidth bound; the native kernels read the weights directly. For
q8/q4/f16 the kernels also win for prefill (many tokens at once), since
expanding weights for BLAS costs more than it saves. Only f32 prefill goes to
BLAS, which is better at plain float GEMM.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import kernels
from ..quant import GROUP, QTensor, dequantize

KERNEL_MAX_T = 8          # f32: native kernel up to this many tokens, then BLAS
DEQUANT_CHUNK = 1 << 22   # weights per dequantized slab on the BLAS path


@dataclass
class Linear:
    qt: QTensor
    bias: np.ndarray | None


class KVCache:
    def __init__(self, max_seq: int, n_kv: int, head_dim: int, dtype=np.float16):
        self.k = np.zeros((n_kv, max_seq, head_dim), dtype=dtype)
        self.v = np.zeros((n_kv, max_seq, head_dim), dtype=dtype)


class NumpyBackend:
    name = "cpu"

    def __init__(self, threads: int | None = None):
        self.threads = threads or 1
        if threads:
            kernels.set_threads(threads)
        self.cos = self.sin = None

    # --- setup --------------------------------------------------------------
    def init_rope(self, cos: np.ndarray, sin: np.ndarray) -> None:
        self.cos, self.sin = cos.astype(np.float32), sin.astype(np.float32)

    def linear_weight(self, qt: QTensor, bias=None) -> Linear:
        if qt.kind == "f32":
            qt = QTensor("f32", qt.shape, np.ascontiguousarray(qt.data, dtype=np.float32))
        return Linear(qt, None if bias is None else np.asarray(bias, dtype=np.float32))

    def router_weight(self, w: np.ndarray) -> Linear:
        return Linear(QTensor("f32", (w.shape[0], w.shape[1]), np.ascontiguousarray(w)), None)

    def moe(self, h: np.ndarray, router: Linear, experts: list, top_k: int, norm: bool):
        """Route each token to its top-k experts; only those experts' weights are read.

        Every step is row-independent and experts are summed in index order, so a
        batch gives bit-identical results to its tokens run one at a time."""
        logits = self.linear(h, router)
        logits -= logits.max(axis=-1, keepdims=True)
        p = np.exp(logits)
        p /= p.sum(axis=-1, keepdims=True)
        idx = np.argsort(-p, axis=-1, kind="stable")[:, :top_k]
        w = np.take_along_axis(p, idx, axis=-1)
        if norm:
            w /= w.sum(axis=-1, keepdims=True)
        out = np.zeros_like(h)
        used = np.unique(idx)
        sel = [np.nonzero(idx == e) for e in used]          # (rows, slot) per expert
        ys = self._experts_grouped([experts[e] for e in used], [h[r] for r, _ in sel])
        if ys is None:  # no native kernel for this format: one expert at a time
            ys = []
            for e, (rows, _) in zip(used, sel):
                g, u, d = experts[e]
                x = h[rows]
                ys.append(self.linear(self.silu_mul(self.linear(x, g), self.linear(x, u)), d))
        for (rows, slot), y in zip(sel, ys):                 # expert-index order
            out[rows] += w[rows, slot][:, None] * y
        return out, idx

    def _experts_grouped(self, chosen: list, xs: list):
        """All chosen experts in two native calls: gate+up together, then down."""
        kinds = {m.qt.kind for ex in chosen for m in ex}
        if len(kinds) != 1 or any(m.bias is not None for ex in chosen for m in ex):
            return None
        kind = kinds.pop()
        if kind not in ("q8", "q4"):
            return None
        kernels.set_blas_threads(1)
        gu = kernels.grouped_matmul(kind, [ex[i].qt.data for i in (0, 1) for ex in chosen],
                                    [ex[i].qt.scales for i in (0, 1) for ex in chosen],
                                    xs + xs)
        if gu is None:
            return None
        n = len(chosen)
        mids = [self.silu_mul(gu[j], gu[n + j]) for j in range(n)]
        return kernels.grouped_matmul(kind, [ex[2].qt.data for ex in chosen],
                                      [ex[2].qt.scales for ex in chosen], mids)

    def vector(self, a) -> np.ndarray:
        return np.asarray(a, dtype=np.float32)

    def alloc_kv(self, max_seq: int, n_kv: int, head_dim: int) -> KVCache:
        return KVCache(max_seq, n_kv, head_dim)

    def from_numpy(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float32)

    def to_numpy(self, x) -> np.ndarray:
        return x

    # --- ops ----------------------------------------------------------------
    def rmsnorm(self, x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
        ms = np.mean(x * x, axis=-1, keepdims=True)
        return x * (1.0 / np.sqrt(ms + eps)) * w

    def linear(self, x: np.ndarray, lin: Linear) -> np.ndarray:
        qt = lin.qt
        y = None
        if x.shape[0] <= KERNEL_MAX_T or qt.kind != "f32":
            kernels.set_blas_threads(1)  # keep BLAS's spinning threads off our cores
            y = kernels.matmul(x, qt.kind, qt.data, qt.scales, GROUP)
        else:
            kernels.set_blas_threads(self.threads)
        if y is None and qt.kind == "f32":
            y = x @ qt.data.T
        elif y is None:
            n_out = qt.shape[0]
            y = np.empty((x.shape[0], n_out), dtype=np.float32)
            step = max(1, DEQUANT_CHUNK // qt.shape[1])
            for r in range(0, n_out, step):
                y[:, r:r + step] = x @ dequantize(qt, slice(r, r + step)).T
        if lin.bias is not None:
            y += lin.bias
        return y

    def rope(self, x: np.ndarray, n_heads: int, pos: int) -> np.ndarray:
        T = x.shape[0]
        hd = x.shape[1] // n_heads
        x = x.reshape(T, n_heads, hd)
        cos = self.cos[pos:pos + T, None, :]
        sin = self.sin[pos:pos + T, None, :]
        x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    def attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray, cache: KVCache,
                  pos: int) -> np.ndarray:
        """q: (T, n_heads, hd); k, v: (T, n_kv, hd). Causal, grouped-query."""
        T, n_heads, hd = q.shape
        n_kv = k.shape[1]
        L = pos + T
        cache.k[:, pos:L] = k.transpose(1, 0, 2)
        cache.v[:, pos:L] = v.reshape(T, n_kv, hd).transpose(1, 0, 2)
        K = cache.k[:, :L].astype(np.float32)          # (n_kv, L, hd)
        V = cache.v[:, :L].astype(np.float32)
        if 1 < T <= KERNEL_MAX_T:
            # Small batches (speculative verification) attend one query at a time,
            # exactly as decode does, so results are bit-identical to decoding the
            # same tokens one by one (BLAS uses different code for 1 vs many rows).
            return np.concatenate([self._attend(q[t:t + 1], K[:, :pos + t + 1],
                                                V[:, :pos + t + 1], pos + t) for t in range(T)])
        return self._attend(q, K, V, pos)

    def _attend(self, q: np.ndarray, K: np.ndarray, V: np.ndarray, pos: int) -> np.ndarray:
        T, n_heads, hd = q.shape
        n_kv = K.shape[0]
        L = pos + T
        rep = n_heads // n_kv
        qh = q.reshape(T, n_kv, rep, hd).transpose(1, 2, 0, 3)  # (n_kv, rep, T, hd)
        s = np.matmul(qh, K[:, None].transpose(0, 1, 3, 2)) * np.float32(1.0 / math.sqrt(hd))
        if T > 1:
            mask = np.arange(L)[None, :] > (pos + np.arange(T))[:, None]
            s = np.where(mask, -np.inf, s)
        s -= s.max(axis=-1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=-1, keepdims=True)
        o = np.matmul(p, V[:, None])                    # (n_kv, rep, T, hd)
        return o.transpose(2, 0, 1, 3).reshape(T, n_heads * hd)

    def silu_mul(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return a / (1.0 + np.exp(-a)) * b

    def add(self, a, b):
        return a + b

    def synchronize(self) -> None:
        pass
