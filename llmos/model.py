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
            if "q_norm" in name or "k_norm" in name:  # non-trivial, so tests see them
                rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
                return (1.0 + 0.2 * rng.standard_normal(shape)).astype(np.float32)
            return np.ones(shape, np.float32)
        if name.endswith(".gate.weight"):  # router: spread-out logits
            rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
            return rng.standard_normal(shape, dtype=np.float32) * 0.5
        rng = np.random.default_rng([self.seed, zlib.crc32(name.encode())])
        std = 0.02 if len(shape) == 2 else 0.01
        return (rng.standard_normal(shape, dtype=np.float32) * std)


def moe_names(cfg: ModelConfig, layer: int) -> tuple[str, list[tuple[str, str, str]]]:
    """Router name and (gate, up, down) weight names of every expert in a layer."""
    p = f"model.layers.{layer}."
    if cfg.architecture == "MixtralForCausalLM":
        b = p + "block_sparse_moe."
        return b + "gate.weight", [(b + f"experts.{e}.w1.weight", b + f"experts.{e}.w3.weight",
                                    b + f"experts.{e}.w2.weight") for e in range(cfg.num_experts)]
    b = p + "mlp."
    return b + "gate.weight", [tuple(b + f"experts.{e}.{n}_proj.weight" for n in ("gate", "up", "down"))
                               for e in range(cfg.num_experts)]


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
        if cfg.qk_norm == "full":
            s[p + "self_attn.q_norm.weight"] = (cfg.q_dim,)
            s[p + "self_attn.k_norm.weight"] = (cfg.kv_dim,)
        elif cfg.qk_norm == "head":
            s[p + "self_attn.q_norm.weight"] = (cfg.head_dim,)
            s[p + "self_attn.k_norm.weight"] = (cfg.head_dim,)
        if cfg.is_moe:
            mi = cfg.moe_intermediate_size
            router, experts = moe_names(cfg, l)
            s[router] = (cfg.num_experts, h)
            for g, u, d in experts:
                s[g], s[u], s[d] = (mi, h), (mi, h), (h, mi)
        else:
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

        def mat(name, bias_name=None):
            b = src.get(bias_name) if bias_name and bias_name in src else None
            return be.linear_weight(as_qtensor(src.get(name), kind), b)

        def lin(name, bias=False):
            return mat(p + name + ".weight", p + name + ".bias" if bias else None)

        self.attn_norm = be.vector(src.get(p + "input_layernorm.weight"))
        self.ffn_norm = be.vector(src.get(p + "post_attention_layernorm.weight"))
        self.wq = lin("self_attn.q_proj", True)
        self.wk = lin("self_attn.k_proj", True)
        self.wv = lin("self_attn.v_proj", True)
        self.wo = lin("self_attn.o_proj")
        self.q_norm = self.k_norm = None
        if cfg.qk_norm != "none":
            self.q_norm = be.vector(src.get(p + "self_attn.q_norm.weight"))
            self.k_norm = be.vector(src.get(p + "self_attn.k_norm.weight"))
        if cfg.is_moe:
            router, experts = moe_names(cfg, idx)
            # Routing decides which weights are read at all; keep it in f32.
            r = src.get(router)
            r = dequantize(r) if isinstance(r, QTensor) else np.asarray(r, np.float32)
            self.router = be.router_weight(r)
            self.experts = [(mat(g), mat(u), mat(d)) for g, u, d in experts]
            self.expert_counts = np.zeros(cfg.num_experts, dtype=np.int64)
        else:
            self.wg = lin("mlp.gate_proj")
            self.wu = lin("mlp.up_proj")
            self.wd = lin("mlp.down_proj")
        self.kv = be.alloc_kv(max_seq, cfg.num_key_value_heads, cfg.head_dim)

    def linears(self) -> list:
        mats = [self.wq, self.wk, self.wv, self.wo]
        if self.cfg.is_moe:
            return mats + [m for ex in self.experts for m in ex]
        return mats + [self.wg, self.wu, self.wd]

    def _qk(self, y, norm, n_heads):
        cfg, be = self.cfg, self.be
        if cfg.qk_norm == "full":
            y = be.rmsnorm(y, norm, cfg.rms_norm_eps)
        elif cfg.qk_norm == "head":
            T = y.shape[0]
            y = be.rmsnorm(y.reshape(T, n_heads, cfg.head_dim), norm,
                           cfg.rms_norm_eps).reshape(T, n_heads * cfg.head_dim)
        return y

    def forward(self, x, pos: int):
        be, cfg = self.be, self.cfg
        h = be.rmsnorm(x, self.attn_norm, cfg.rms_norm_eps)
        q = be.linear(h, self.wq)
        k = be.linear(h, self.wk)
        v = be.linear(h, self.wv)
        if cfg.clip_qkv is not None:
            c = cfg.clip_qkv
            q, k, v = q.clip(-c, c), k.clip(-c, c), v.clip(-c, c)
        q = be.rope(self._qk(q, self.q_norm, cfg.num_attention_heads), cfg.num_attention_heads, pos)
        k = be.rope(self._qk(k, self.k_norm, cfg.num_key_value_heads), cfg.num_key_value_heads, pos)
        a = be.attention(q, k, v, self.kv, pos)
        x = be.add(x, be.linear(a, self.wo))
        h = be.rmsnorm(x, self.ffn_norm, cfg.rms_norm_eps)
        if cfg.is_moe:
            out, chosen = be.moe(h, self.router, self.experts, cfg.num_experts_per_tok,
                                 cfg.norm_topk_prob)
            self.expert_counts += np.bincount(np.asarray(chosen).reshape(-1),
                                              minlength=cfg.num_experts)
            return be.add(x, out)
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
            for lin in blk.linears()[:4]:
                total += nbytes(lin)
            if self.cfg.is_moe:  # only the chosen experts are read
                ex = sum(nbytes(m) for m in blk.experts[0])
                total += self.cfg.num_experts_per_tok * ex
            else:
                total += sum(nbytes(m) for m in blk.linears()[4:])
        return total
