"""GPU backend (CUDA, ROCm, Apple Metal) via PyTorch.

Quantized weights stay quantized in VRAM (so more layers fit) and are expanded
to f16 one matrix at a time right before the matmul. GPUs have compute to
spare, so the expansion is cheap compared to the VRAM it saves. When the whole
model fits in f16 the planner picks f16 and this step disappears.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from ..quant import GROUP, QTensor


def available() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except Exception:
        return False


@dataclass
class Linear:
    kind: str
    shape: tuple[int, int]
    w: object               # dense weight or quantized payload
    scales: object = None
    bias: object = None


class KVCache:
    def __init__(self, torch, device, dtype, max_seq: int, n_kv: int, head_dim: int):
        self.k = torch.zeros((n_kv, max_seq, head_dim), dtype=dtype, device=device)
        self.v = torch.zeros((n_kv, max_seq, head_dim), dtype=dtype, device=device)


class TorchBackend:
    def __init__(self, device: str = "cuda:0", dtype: str | None = None):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        if dtype is None:
            dtype = "float32" if self.device.type == "cpu" else "float16"
        self.dtype = getattr(torch, dtype)
        self.name = str(self.device)
        self.cos = self.sin = None

    def _t(self, a: np.ndarray, dtype=None):
        with warnings.catch_warnings():  # read-only mmap views
            warnings.simplefilter("ignore")
            t = self.torch.from_numpy(np.ascontiguousarray(a))
        return t.to(self.device, dtype=dtype) if dtype is not None else t.to(self.device)

    # --- setup --------------------------------------------------------------
    def init_rope(self, cos: np.ndarray, sin: np.ndarray) -> None:
        self.cos = self._t(cos.astype(np.float32))
        self.sin = self._t(sin.astype(np.float32))

    def linear_weight(self, qt: QTensor, bias=None) -> Linear:
        b = None if bias is None else self._t(np.asarray(bias, np.float32), self.dtype)
        if qt.kind in ("f32", "f16"):
            return Linear("dense", qt.shape, self._t(qt.data, self.dtype), None, b)
        return Linear(qt.kind, qt.shape, self._t(qt.data),
                      self._t(qt.scales, self.dtype), b)

    def router_weight(self, w: np.ndarray):
        return self._t(w, self.torch.float32)

    def moe(self, h, router, experts: list, top_k: int, norm: bool):
        torch = self.torch
        p = torch.softmax(h.float() @ router.T, dim=-1)
        w, idx = torch.topk(p, top_k, dim=-1)
        if norm:
            w = w / w.sum(dim=-1, keepdim=True)
        out = torch.zeros_like(h)
        for e in idx.unique().tolist():
            rows, slot = (idx == e).nonzero(as_tuple=True)
            g, u, d = experts[e]
            x = h[rows]
            y = self.linear(self.silu_mul(self.linear(x, g), self.linear(x, u)), d)
            out.index_add_(0, rows, w[rows, slot, None].to(self.dtype) * y)
        return out, idx.cpu().numpy()

    def vector(self, a):
        return self._t(np.asarray(a, np.float32), self.dtype)

    def alloc_kv(self, max_seq: int, n_kv: int, head_dim: int) -> KVCache:
        return KVCache(self.torch, self.device, self.dtype, max_seq, n_kv, head_dim)

    def from_numpy(self, x: np.ndarray):
        return self._t(np.asarray(x, np.float32), self.dtype)

    def to_numpy(self, x) -> np.ndarray:
        return x.float().cpu().numpy()

    # --- ops ----------------------------------------------------------------
    def _dense(self, lin: Linear):
        if lin.kind == "dense":
            return lin.w
        out, n_in = lin.shape
        nb = n_in // GROUP
        if lin.kind == "q8":
            vals = lin.w.view(out, nb, GROUP).to(self.dtype)
        else:  # q4: low nibble = first half of block, high nibble = second half
            p = lin.w.view(out, nb, GROUP // 2)
            lo = (p & 0x0F).to(self.dtype) - 8
            hi = (p >> 4).to(self.dtype) - 8
            vals = self.torch.cat([lo, hi], dim=-1)
        return (vals * lin.scales[..., None]).view(out, n_in)

    def rmsnorm(self, x, w, eps: float):
        xf = x.float()
        xf = xf * self.torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
        return xf.to(self.dtype) * w

    def linear(self, x, lin: Linear):
        y = x @ self._dense(lin).T
        if lin.bias is not None:
            y = y + lin.bias
        return y

    def rope(self, x, n_heads: int, pos: int):
        T = x.shape[0]
        hd = x.shape[1] // n_heads
        x = x.view(T, n_heads, hd).float()
        cos = self.cos[pos:pos + T, None, :]
        sin = self.sin[pos:pos + T, None, :]
        x1, x2 = x[..., : hd // 2], x[..., hd // 2:]
        return self.torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1).to(self.dtype)

    def attention(self, q, k, v, cache: KVCache, pos: int):
        torch = self.torch
        T, n_heads, hd = q.shape
        n_kv = k.shape[1]
        L = pos + T
        cache.k[:, pos:L] = k.transpose(0, 1)
        cache.v[:, pos:L] = v.view(T, n_kv, hd).transpose(0, 1)
        K = cache.k[:, :L]
        V = cache.v[:, :L]
        rep = n_heads // n_kv
        if rep > 1:
            K = K.repeat_interleave(rep, dim=0)
            V = V.repeat_interleave(rep, dim=0)
        qh = q.transpose(0, 1)  # (n_heads, T, hd)
        if T > 1:
            mask = torch.arange(L, device=self.device)[None, :] <= \
                (pos + torch.arange(T, device=self.device))[:, None]
        else:
            mask = None
        o = torch.nn.functional.scaled_dot_product_attention(
            qh[None], K[None], V[None], attn_mask=mask)[0]
        return o.transpose(0, 1).reshape(T, n_heads * hd)

    def silu_mul(self, a, b):
        return self.torch.nn.functional.silu(a) * b

    def add(self, a, b):
        return a + b

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            self.torch.cuda.synchronize(self.device)
