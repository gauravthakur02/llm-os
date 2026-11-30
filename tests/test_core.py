import json
import os

import numpy as np
import pytest

from llmos import kernels
from llmos.config import PRESETS, ModelConfig
from llmos.engine import Engine, convert, save_random_model
from llmos.hardware import GiB, CPUInfo, GPUInfo, Hardware
from llmos.model import Model, RandomSource
from llmos.planner import make_plan
from llmos.quant import GROUP, dequantize, quantize
from llmos.tensorfile import Checkpoint, SafetensorsFile, save_dict

TINY = PRESETS["test-tiny"]


def fake_hw(ram_gib=16.0, gpus=(), cores=4, bw=40.0):
    cpu = CPUInfo("test cpu", cores, cores, {"avx2"}, int(ram_gib * GiB), int(ram_gib * GiB),
                  bandwidth_gbs=bw)
    return Hardware("Linux", "x86_64", cpu, list(gpus))


def cpu_plan(cfg, quant, ctx=128):
    return make_plan(cfg, fake_hw(), ctx=ctx, quant=quant, use_gpu=False)


# ----------------------------------------------------------------- quantization

@pytest.mark.parametrize("kind,tol", [("f16", 1e-3), ("q8", 0.01), ("q4", 0.15)])
def test_quant_roundtrip(kind, tol):
    rng = np.random.default_rng(0)
    w = rng.standard_normal((64, 256)).astype(np.float32)
    qt = quantize(w, kind)
    err = np.abs(dequantize(qt) - w).max() / np.abs(w).max()
    assert err < tol
    if kind == "q4":
        assert qt.nbytes < w.nbytes / 6


def test_quant_unblockable_shape_falls_back_to_f16():
    w = np.ones((4, GROUP + 3), np.float32)
    assert quantize(w, "q4").kind == "f16"


def test_dequantize_rows():
    w = np.random.default_rng(1).standard_normal((40, 64)).astype(np.float32)
    for kind in ("q8", "q4", "f16"):
        qt = quantize(w, kind)
        ids = np.array([3, 0, 39, 3])
        np.testing.assert_allclose(dequantize(qt, ids), dequantize(qt)[ids])


@pytest.mark.parametrize("kind", ["q8", "q4", "f16", "f32"])
@pytest.mark.parametrize("T", [1, 3])
@pytest.mark.parametrize("n_in", [96, 128])  # odd and even block counts
def test_native_kernels_match_numpy(kind, T, n_in):
    if kernels.get() is None:
        pytest.skip("no C compiler")
    rng = np.random.default_rng(2)
    w = rng.standard_normal((70, n_in)).astype(np.float32)
    x = rng.standard_normal((T, n_in)).astype(np.float32)
    qt = quantize(w, kind)
    y = kernels.matmul(x, qt.kind, qt.data, qt.scales, GROUP)
    ref = x @ dequantize(qt).T
    # q8/q4 kernels also quantize activations to int8 per block (~0.5% error).
    tol = 0.02 if kind in ("q8", "q4") else 1e-5
    assert np.abs(y - ref).max() <= tol * np.abs(ref).max()


# ----------------------------------------------------------------- model math

def reference_forward(cfg: ModelConfig, src, tokens):
    """Independent, straightforward implementation (no KV cache, f32, no GQA tricks)."""
    from llmos.model import rope_tables
    g = lambda n: np.asarray(src.get(n), np.float32)
    T, hd = len(tokens), cfg.head_dim
    nh, nkv = cfg.num_attention_heads, cfg.num_key_value_heads
    cos, sin = rope_tables(cfg, T)

    def norm(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + cfg.rms_norm_eps) * w

    def rope(x):
        x1, x2 = x[..., :hd // 2], x[..., hd // 2:]
        c, s = cos[:, None], sin[:, None]
        return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], -1)

    x = g("model.embed_tokens.weight")[tokens]
    for l in range(cfg.num_hidden_layers):
        p = f"model.layers.{l}."
        h = norm(x, g(p + "input_layernorm.weight"))
        def proj(name):
            y = h @ g(p + f"self_attn.{name}.weight").T
            return y + g(p + f"self_attn.{name}.bias") if p + f"self_attn.{name}.bias" in src else y
        q, k = proj("q_proj"), proj("k_proj")
        if cfg.qk_norm == "full":
            q = norm(q, g(p + "self_attn.q_norm.weight"))
            k = norm(k, g(p + "self_attn.k_norm.weight"))
        q, k = q.reshape(T, nh, hd), k.reshape(T, nkv, hd)
        if cfg.qk_norm == "head":
            q = norm(q, g(p + "self_attn.q_norm.weight"))
            k = norm(k, g(p + "self_attn.k_norm.weight"))
        q, k = rope(q), rope(k)
        v = proj("v_proj").reshape(T, nkv, hd)
        out = np.zeros((T, nh, hd), np.float32)
        for head in range(nh):
            kh = head // (nh // nkv)
            s = q[:, head] @ k[:, kh].T / np.sqrt(hd)
            s[np.triu_indices(T, 1)] = -np.inf
            pr = np.exp(s - s.max(-1, keepdims=True))
            pr /= pr.sum(-1, keepdims=True)
            out[:, head] = pr @ v[:, kh]
        x = x + out.reshape(T, -1) @ g(p + "self_attn.o_proj.weight").T
        h = norm(x, g(p + "post_attention_layernorm.weight"))

        def swiglu(hh, gn, un, dn):
            a, b = hh @ g(gn).T, hh @ g(un).T
            return (a / (1 + np.exp(-a)) * b) @ g(dn).T

        if cfg.is_moe:  # plain per-token loop, independent of the engine's batching
            from llmos.model import moe_names
            router, experts = moe_names(cfg, l)
            out = np.zeros_like(h)
            for t in range(T):
                z = h[t] @ g(router).T
                pr = np.exp(z - z.max())
                pr /= pr.sum()
                top = np.argsort(-pr)[:cfg.num_experts_per_tok]
                wts = pr[top] / (pr[top].sum() if cfg.norm_topk_prob else 1.0)
                for e, wt in zip(top, wts):
                    out[t] += wt * swiglu(h[t:t + 1], *experts[e])[0]
            x = x + out
        else:
            x = x + swiglu(h, p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight",
                           p + "mlp.down_proj.weight")
    x = norm(x, g("model.norm.weight"))
    head = g("lm_head.weight") if "lm_head.weight" in src else g("model.embed_tokens.weight")
    return x @ head.T


def test_model_matches_reference_f32():
    src = RandomSource(TINY, seed=3)
    tokens = [5, 77, 300, 2, 9, 41]
    m = Model(TINY, src, cpu_plan(TINY, "f32"))
    got = m.forward(tokens, all_logits=True)
    # Small differences come from the f16 KV cache.
    np.testing.assert_allclose(got, reference_forward(TINY, src, tokens), rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("quant", ["f32", "q8", "q4"])
def test_kv_cache_incremental_equals_full(quant):
    src = RandomSource(TINY, seed=4)
    tokens = [1, 2, 3, 4, 5, 6, 7, 8]
    full = Model(TINY, src, cpu_plan(TINY, quant)).forward(tokens, all_logits=True)
    m = Model(TINY, src, cpu_plan(TINY, quant))
    inc = np.concatenate([m.forward(tokens[:5], all_logits=True)] +
                         [m.forward([t], all_logits=True) for t in tokens[5:]])
    np.testing.assert_allclose(inc, full, rtol=1e-3, atol=2e-4)


def test_quantized_models_track_f32():
    src = RandomSource(TINY, seed=5)
    tokens = list(range(10, 30))
    ref = Model(TINY, src, cpu_plan(TINY, "f32")).forward(tokens, all_logits=True)
    for quant, tol in (("f16", 0.999), ("q8", 0.999), ("q4", 0.97)):
        got = Model(TINY, src, cpu_plan(TINY, quant)).forward(tokens, all_logits=True)
        cos = (got * ref).sum() / np.linalg.norm(got) / np.linalg.norm(ref)
        assert cos > tol, (quant, cos)


def test_gqa_bias_and_tied_embeddings():
    cfg = ModelConfig(**{**TINY.__dict__, "attention_bias": True, "tie_word_embeddings": True,
                         "architecture": "Qwen2ForCausalLM"})
    src = RandomSource(cfg, seed=6)
    assert "lm_head.weight" not in src
    assert "model.layers.0.self_attn.q_proj.bias" in src
    tokens = [3, 1, 4, 1, 5]
    got = Model(cfg, src, cpu_plan(cfg, "f32")).forward(tokens, all_logits=True)
    np.testing.assert_allclose(got, reference_forward(cfg, src, tokens), rtol=1e-2, atol=1e-3)


def test_llama3_rope_scaling_runs():
    cfg = ModelConfig(**{**TINY.__dict__, "rope_scaling": {
        "rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
        "high_freq_factor": 4.0, "original_max_position_embeddings": 64}})
    from llmos.model import rope_tables
    cos, sin = rope_tables(cfg, 32)
    assert np.isfinite(cos).all() and cos.shape == (32, cfg.head_dim // 2)


# ----------------------------------------------------------------- files

def test_safetensors_roundtrip_with_bf16(tmp_path):
    a = np.arange(12, dtype=np.float32).reshape(3, 4)
    bf16 = (a.view(np.uint32) >> 16).astype(np.uint16)
    save_dict(tmp_path / "x.safetensors", {"a": a, "h": a.astype(np.float16)})
    # patch in a BF16 tensor by hand-writing a header
    import struct
    header = {"b": {"dtype": "BF16", "shape": [3, 4], "data_offsets": [0, bf16.nbytes]}}
    hb = json.dumps(header).encode()
    with open(tmp_path / "b.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(hb)) + hb + bf16.tobytes())
    np.testing.assert_array_equal(SafetensorsFile(tmp_path / "x.safetensors").get("a"), a)
    np.testing.assert_array_equal(SafetensorsFile(tmp_path / "b.safetensors").get("b"), a)


def test_convert_and_load_end_to_end(tmp_path):
    src_dir = save_random_model(TINY, tmp_path / "hf", seed=7)
    for q in ("q8", "q4"):
        out = convert(src_dir, tmp_path / q, q)
        ck = Checkpoint(out)
        assert ck.get("model.layers.0.mlp.up_proj.weight").kind == q
        size = os.path.getsize(out / "model.llmos.safetensors")
        assert size < os.path.getsize(src_dir / "model.safetensors")
    # The pre-quantized and load-time-quantized models must agree exactly.
    tokens = [9, 8, 7, 6]
    a = Engine.load(tmp_path / "q4", ctx=64, use_gpu=False, pin_cores=False)
    b = Engine.load(src_dir, ctx=64, quant="q4", use_gpu=False, pin_cores=False)
    np.testing.assert_allclose(a.model.forward(tokens), b.model.forward(tokens), rtol=1e-5)
    r = a.generate("hello", 10, ignore_eos=True)
    assert len(r.tokens) == 10 and r.decode_tok_s > 0


# ----------------------------------------------------------------- planner

def test_planner_cpu_only_picks_q4_when_memory_tight():
    cfg = PRESETS["llama-3.1-8b"]
    plan = make_plan(cfg, fake_hw(ram_gib=8), ctx=2048)
    assert plan.cpu_quant == "q4" and not plan.streaming and plan.n_gpu_layers == 0


def test_planner_streams_when_model_exceeds_ram():
    plan = make_plan(PRESETS["llama-3.1-70b"], fake_hw(ram_gib=16), ctx=2048)
    assert plan.streaming and plan.cpu_quant == "q4" and plan.notes


def test_planner_full_and_partial_gpu_offload():
    big = GPUInfo(0, "RTX 4090", "cuda", 24 * GiB, 24 * GiB, 1008, usable=True)
    plan = make_plan(PRESETS["llama-3.1-8b"], fake_hw(gpus=[big]), ctx=4096)
    assert plan.n_gpu_layers == 32 and plan.gpu_quant == "f16"

    small = GPUInfo(0, "RTX 3060", "cuda", 8 * GiB, 8 * GiB, 360, usable=True)
    plan = make_plan(PRESETS["llama-3.1-70b"], fake_hw(ram_gib=64, gpus=[small]), ctx=2048)
    assert 0 < plan.n_gpu_layers < 80 and plan.gpu_quant == "q4"
    cpu_only = make_plan(PRESETS["llama-3.1-70b"], fake_hw(ram_gib=64), ctx=2048)
    assert plan.est_decode_tok_s > cpu_only.est_decode_tok_s


def test_planner_ignores_unusable_gpu():
    g = GPUInfo(0, "RTX 4090", "cuda", 24 * GiB, 24 * GiB, 1008, usable=False, note="no torch")
    plan = make_plan(PRESETS["llama-3.1-8b"], fake_hw(gpus=[g]))
    assert plan.n_gpu_layers == 0 and any("PyTorch" in n for n in plan.notes)


# ----------------------------------------------------------------- GPU backend

def test_torch_backend_matches_numpy():
    torch = pytest.importorskip("torch")
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    from llmos.backends.torch_backend import TorchBackend
    src = RandomSource(TINY, seed=8)
    plan = cpu_plan(TINY, "q8")
    ref = Model(TINY, src, plan).forward([1, 2, 3, 4], all_logits=True)
    gpu = GPUInfo(0, "test", "cuda", 8 * GiB, 8 * GiB, 300, usable=True)
    plan.n_gpu_layers, plan.gpu_quant, plan.gpu = 1, "q4", gpu
    import llmos.model as mm
    orig = mm.make_gpu_backend
    mm.make_gpu_backend = lambda _dev: TorchBackend(device, "float32")
    try:
        got = Model(TINY, src, plan).forward([1, 2, 3, 4], all_logits=True)
    finally:
        mm.make_gpu_backend = orig
    cos = (got * ref).sum() / np.linalg.norm(got) / np.linalg.norm(ref)
    assert cos > 0.97


@pytest.mark.parametrize("kind", ["q8", "q4"])
def test_grouped_matmul_matches_separate_calls(kind):
    if kernels.get() is None:
        pytest.skip("no C compiler")
    rng = np.random.default_rng(9)
    qts = [quantize(rng.standard_normal((48, 128)).astype(np.float32), kind) for _ in range(5)]
    xs = [rng.standard_normal((t, 128)).astype(np.float32) for t in (1, 3, 2, 8, 1)]
    ys = kernels.grouped_matmul(kind, [q.data for q in qts], [q.scales for q in qts], xs)
    for q, x, y in zip(qts, xs, ys):
        np.testing.assert_array_equal(y, kernels.matmul(x, kind, q.data, q.scales, GROUP))
