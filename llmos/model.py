"""A Llama-family transformer whose layers can live on different devices.

The first ``n_cpu_layers`` blocks run on the CPU backend and the rest (plus the
final norm and LM head) on the GPU backend, so activations cross the PCIe bus
exactly once per forward pass. Weights are converted to each device's planned
format while loading, one tensor at a time.
"""

from __future__ import annotations

import math
import zlib

import numpy as np

from .backends import NumpyBackend, make_gpu_backend
from .config import ModelConfig
from .planner import Plan
from .quant import QTensor, as_qtensor, dequantize, table_kind


def rope_tables(cfg: ModelConfig, max_seq: int) -> tuple[np.ndarray, np.ndarray]:
    hd = cfg.head_dim
    inv_freq = 1.0 / (cfg.rope_theta ** (np.arange(0, hd, 2, dtype=np.float64) / hd))
    rs = cfg.rope_scaling or {}
    if rs.get("rope_type", rs.get("type")) == "llama3":
        factor = rs.get("factor", 8.0)
        low, high = rs.get("low_freq_factor", 1.0), rs.get("high_freq_factor", 4.0)
        old = rs.get("original_max_position_embeddings", 8192)
        wavelen = 2 * math.pi / inv_freq
        smooth = np.clip((old / wavelen - low) / (high - low), 0.0, 1.0)
        scaled = (1 - smooth) * inv_freq / factor + smooth * inv_freq
        inv_freq = np.where(wavelen < old / high, inv_freq,
                            np.where(wavelen > old / low, inv_freq / factor, scaled))
    elif rs.get("rope_type", rs.get("type")) == "linear":
        inv_freq = inv_freq / rs.get("factor", 1.0)
    ang = np.outer(np.arange(max_seq, dtype=np.float64), inv_freq)
    return np.cos(ang).astype(np.float32), np.sin(ang).astype(np.float32)


class RandomSource:
    """Deterministic random weights for tests and benchmarks (no download needed)."""

    def __init__(self, cfg: ModelConfig, seed: int = 0):
        self.cfg, self.seed = cfg, seed
        self.shapes = hf_weight_shapes(cfg)

    def __contains__(self, name: str) -> bool:
        return name in self.shapes

    def names(self):
        return list(self.shapes)

    def get(self, name: str) -> np.ndarray:
        shape = self.shapes[name]
        if name.endswith("norm.weight"):
            return np.ones(shape, np.float32)
        rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
        std = 0.02 if len(shape) == 2 else 0.01
        return (rng.standard_normal(shape, dtype=np.float32) * std)


def hf_weight_shapes(cfg: ModelConfig) -> dict[str, tuple[int, ...]]:
    h, i = cfg.hidden_size, cfg.intermediate_size
    s: dict[str, tuple[int, ...]] = {"model.embed_tokens.weight": (cfg.vocab_size, h)}
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}."
        s[p + "input_layernorm.weight"] = (h,)
        s[p + "post_attention_layernorm.weight"] = (h,)
        s[p + "self_attn.q_proj.weight"] = (cfg.q_dim, h)
        s[p + "self_attn.k_proj.weight"] = (cfg.kv_dim, h)
        s[p + "self_attn.v_proj.weight"] = (cfg.kv_dim, h)
        s[p + "self_attn.o_proj.weight"] = (h, cfg.q_dim)
        if cfg.attention_bias:
            s[p + "self_attn.q_proj.bias"] = (cfg.q_dim,)
            s[p + "self_attn.k_proj.bias"] = (cfg.kv_dim,)
            s[p + "self_attn.v_proj.bias"] = (cfg.kv_dim,)
        s[p + "mlp.gate_proj.weight"] = (i, h)
        s[p + "mlp.up_proj.weight"] = (i, h)
        s[p + "mlp.down_proj.weight"] = (h, i)
    s["model.norm.weight"] = (h,)
    if not cfg.tie_word_embeddings:
        s["lm_head.weight"] = (cfg.vocab_size, h)
    return s


class Block:
    def __init__(self, be, cfg: ModelConfig, src, idx: int, kind: str, max_seq: int):
        p = f"model.layers.{idx}."
        self.be, self.cfg = be, cfg

        def lin(name, bias=False):
            b = src.get(p + name + ".bias") if bias and (p + name + ".bias") in src else None
            return be.linear_weight(as_qtensor(src.get(p + name + ".weight"), kind), b)

        self.attn_norm = be.vector(src.get(p + "input_layernorm.weight"))
        self.ffn_norm = be.vector(src.get(p + "post_attention_layernorm.weight"))
        self.wq = lin("self_attn.q_proj", True)
        self.wk = lin("self_attn.k_proj", True)
        self.wv = lin("self_attn.v_proj", True)
        self.wo = lin("self_attn.o_proj")
        self.wg = lin("mlp.gate_proj")
        self.wu = lin("mlp.up_proj")
        self.wd = lin("mlp.down_proj")
        self.kv = be.alloc_kv(max_seq, cfg.num_key_value_heads, cfg.head_dim)

    def forward(self, x, pos: int):
        be, cfg = self.be, self.cfg
        h = be.rmsnorm(x, self.attn_norm, cfg.rms_norm_eps)
        q = be.rope(be.linear(h, self.wq), cfg.num_attention_heads, pos)
        k = be.rope(be.linear(h, self.wk), cfg.num_key_value_heads, pos)
        v = be.linear(h, self.wv)
        a = be.attention(q, k, v, self.kv, pos)
        x = be.add(x, be.linear(a, self.wo))
        h = be.rmsnorm(x, self.ffn_norm, cfg.rms_norm_eps)
        m = be.silu_mul(be.linear(h, self.wg), be.linear(h, self.wu))
        return be.add(x, be.linear(m, self.wd))


class Model:
    def __init__(self, cfg: ModelConfig, src, plan: Plan, progress=None):
        self.cfg, self.plan = cfg, plan
        self.max_seq = plan.ctx
        cos, sin = rope_tables(cfg, self.max_seq)

        self.cpu = NumpyBackend(plan.threads)
        self.cpu.init_rope(cos, sin)
        self.gpu = None
        if plan.n_gpu_layers:
            self.gpu = make_gpu_backend(plan.gpu.device)
            self.gpu.init_rope(cos, sin)

        # Embedding table always stays in system RAM; only looked-up rows are touched.
        self.embed = as_qtensor(src.get("model.embed_tokens.weight"), table_kind(plan.cpu_quant))

        self.blocks: list[Block] = []
        L = cfg.num_hidden_layers
        for i in range(L):
            on_gpu = i >= L - plan.n_gpu_layers
            be = self.gpu if on_gpu else self.cpu
            kind = plan.gpu_quant if on_gpu else plan.cpu_quant
            self.blocks.append(Block(be, cfg, src, i, kind, self.max_seq))
            if progress:
                progress(i + 1, L)

        self.head_be = self.gpu if plan.n_gpu_layers else self.cpu
        head_kind = table_kind(plan.gpu_quant if plan.n_gpu_layers else plan.cpu_quant)
        self.norm = self.head_be.vector(src.get("model.norm.weight"))
        head_src = (self.embed if cfg.tie_word_embeddings or "lm_head.weight" not in src
                    else src.get("lm_head.weight"))
        self.lm_head = self.head_be.linear_weight(as_qtensor(head_src, head_kind))
        self.pos = 0

    def reset(self) -> None:
        self.pos = 0

    def embed_tokens(self, tokens) -> np.ndarray:
        ids = np.asarray(tokens, dtype=np.int64)
        return dequantize(self.embed, ids)

    def rollback(self, pos: int) -> None:
        """Forget everything from position ``pos`` on. KV entries past it are
        simply overwritten later, so this is free."""
        if not 0 <= pos <= self.pos:
            raise ValueError(f"cannot roll back to {pos} from {self.pos}")
        self.pos = pos

    def forward(self, tokens, all_logits: bool = False, layers=None) -> np.ndarray:
        """Run tokens at the current position; returns logits (T or 1, vocab).

        ``layers`` (indices) runs only those blocks: a cheap approximate model
        used for self-speculative drafting."""
        T = len(tokens)
        if self.pos + T > self.max_seq:
            raise ValueError(f"context full ({self.max_seq} tokens)")
        x = self.embed_tokens(tokens)
        cur = self.cpu
        blocks = self.blocks if layers is None else [self.blocks[i] for i in layers]
        for blk in blocks:
            if blk.be is not cur:
                x = blk.be.from_numpy(cur.to_numpy(x))
                cur = blk.be
            x = blk.forward(x, self.pos)
        if self.head_be is not cur:
            x = self.head_be.from_numpy(cur.to_numpy(x))
        if not all_logits:
            x = x[-1:]
        x = self.head_be.rmsnorm(x, self.norm, self.cfg.rms_norm_eps)
        logits = self.head_be.to_numpy(self.head_be.linear(x, self.lm_head))
        self.pos += T
        return np.asarray(logits, dtype=np.float32)

    def streamed_bytes(self) -> int:
        """Weight bytes read per generated token (everything except the embedding)."""
        def nbytes(lin):
            if hasattr(lin, "qt"):
                return lin.qt.nbytes
            return sum(t.numel() * t.element_size() for t in (lin.w, lin.scales) if t is not None)
        total = nbytes(self.lm_head)
        for blk in self.blocks:
            for lin in (blk.wq, blk.wk, blk.wv, blk.wo, blk.wg, blk.wu, blk.wd):
                total += nbytes(lin)
        return total
