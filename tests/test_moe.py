import numpy as np
import pytest

from llmos.config import PRESETS, ModelConfig
from llmos.engine import Engine, convert, save_random_model
from llmos.hardware import GiB, GPUInfo
from llmos.model import Model, RandomSource
from llmos.planner import make_plan
from llmos.sampler import SamplingParams
from llmos.speculative import ModelDrafter, NgramDrafter
from llmos.tensorfile import Checkpoint
from tests.test_core import cpu_plan, fake_hw, reference_forward

MOE = PRESETS["test-moe"]
VARIANTS = {
    "olmoe": MOE,
    "mixtral": ModelConfig(**{**MOE.__dict__, "qk_norm": "none", "norm_topk_prob": True,
                              "architecture": "MixtralForCausalLM"}),
    "qwen3moe": ModelConfig(**{**MOE.__dict__, "qk_norm": "head", "norm_topk_prob": True,
                               "moe_intermediate_size": 64,
                               "architecture": "Qwen3MoeForCausalLM"}),
}
TOKENS = [5, 77, 300, 2, 9, 41, 7, 7]


@pytest.mark.parametrize("name", VARIANTS)
def test_moe_matches_reference(name):
    cfg = VARIANTS[name]
    src = RandomSource(cfg, seed=11)
    got = Model(cfg, src, cpu_plan(cfg, "f32")).forward(TOKENS, all_logits=True)
    np.testing.assert_allclose(got, reference_forward(cfg, src, TOKENS), rtol=1e-2, atol=1e-3)


def test_qwen3_dense_head_norm_matches_reference():
    cfg = ModelConfig(**{**PRESETS["test-tiny"].__dict__, "qk_norm": "head",
                         "architecture": "Qwen3ForCausalLM"})
    src = RandomSource(cfg, seed=12)
    got = Model(cfg, src, cpu_plan(cfg, "f32")).forward(TOKENS, all_logits=True)
    np.testing.assert_allclose(got, reference_forward(cfg, src, TOKENS), rtol=1e-2, atol=1e-3)


@pytest.mark.parametrize("quant", ["f32", "q8", "q4"])
def test_moe_incremental_equals_full_and_routes_sparsely(quant):
    src = RandomSource(MOE, seed=13)
    full = Model(MOE, src, cpu_plan(MOE, quant)).forward(TOKENS, all_logits=True)
    m = Model(MOE, src, cpu_plan(MOE, quant))
    inc = np.concatenate([m.forward(TOKENS[:3], all_logits=True)] +
                         [m.forward([t], all_logits=True) for t in TOKENS[3:]])
    np.testing.assert_allclose(inc, full, rtol=1e-3, atol=2e-4)
    counts = m.blocks[0].expert_counts
    assert counts.sum() == len(TOKENS) * MOE.num_experts_per_tok
    assert (counts > 0).sum() > MOE.num_experts_per_tok  # different tokens, different experts


@pytest.mark.parametrize("quant", ["f32", "q4"])
def test_moe_speculative_greedy_identical(quant):
    plan = cpu_plan(MOE, quant, ctx=256)
    eng = Engine.from_source(MOE, RandomSource(MOE, 14), plan)
    greedy = SamplingParams(temperature=0, repetition_penalty=1.0)
    prompt = [3, 4, 5, 6, 3, 4, 5, 6, 3, 4]
    ref = eng.generate(prompt, 30, greedy, ignore_eos=True).tokens
    other = Engine.from_source(MOE, RandomSource(MOE, 15), cpu_plan(MOE, quant, ctx=256))
    for d in (NgramDrafter(k=4), ModelDrafter(other.model, greedy, k=3)):
        assert eng.generate(prompt, 30, greedy, ignore_eos=True, drafter=d).tokens == ref


def test_moe_convert_roundtrip(tmp_path):
    src_dir = save_random_model(MOE, tmp_path / "hf", seed=16)
    out = convert(src_dir, tmp_path / "q4", "q4")
    ck = Checkpoint(out)
    assert ck.get("model.layers.1.mlp.experts.7.down_proj.weight").kind == "q4"
    a = Engine.load(out, ctx=64, use_gpu=False, pin_cores=False)
    b = Engine.load(src_dir, ctx=64, quant="q4", use_gpu=False, pin_cores=False)
    np.testing.assert_allclose(a.model.forward(TOKENS), b.model.forward(TOKENS), rtol=1e-5)


def test_planner_uses_active_params_for_speed_and_total_for_memory():
    moe, dense = PRESETS["qwen3-30b-a3b"], PRESETS["llama-3.1-8b"]
    hw = fake_hw(ram_gib=32, bw=60)
    pm, pd = make_plan(moe, hw, quant="q4"), make_plan(dense, hw, quant="q4")
    assert pm.ram_bytes > 2 * pd.ram_bytes                 # stores ~4x the parameters
    assert pm.est_decode_tok_s > 1.5 * pd.est_decode_tok_s  # but reads ~2.5x fewer
    assert not pm.streaming


def test_torch_moe_matches_numpy():
    torch = pytest.importorskip("torch")
    from llmos.backends.torch_backend import TorchBackend
    import llmos.model as mm
    src = RandomSource(MOE, seed=17)
    plan = cpu_plan(MOE, "f32")
    ref = Model(MOE, src, plan).forward(TOKENS, all_logits=True)
    plan.n_gpu_layers, plan.gpu_quant = 2, "f32"
    plan.gpu = GPUInfo(0, "sim", "cuda", 8 * GiB, 8 * GiB, 300, usable=True)
    orig = mm.make_gpu_backend
    mm.make_gpu_backend = lambda _d: TorchBackend("cpu", "float32")
    try:
        got = Model(MOE, src, plan).forward(TOKENS, all_logits=True)
    finally:
        mm.make_gpu_backend = orig
    # differences come from the f16 KV cache on the numpy side
    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-3)
