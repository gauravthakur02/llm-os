import numpy as np
import pytest

from llmos.config import PRESETS, ModelConfig
from llmos.engine import Engine
from llmos.model import RandomSource
from llmos.planner import make_plan
from llmos.sampler import Sampler, SamplingParams
from llmos.speculative import (HybridDrafter, LayerSkipDrafter, ModelDrafter, NgramDrafter,
                               verify_draft)
from tests.test_core import fake_hw

TINY = PRESETS["test-tiny"]


def engine(seed=0, quant="f32", cfg=TINY):
    plan = make_plan(cfg, fake_hw(), ctx=256, quant=quant, use_gpu=False)
    return Engine.from_source(cfg, RandomSource(cfg, seed), plan)


@pytest.mark.parametrize("seed", range(3))
def test_rule_preserves_target_distribution(seed):
    """Drafts from a bad q, filtered by the rule, must be distributed as p."""
    rng = np.random.default_rng(seed)
    V = 6
    p = rng.dirichlet(np.ones(V))
    q = rng.dirichlet(np.ones(V) * 0.3)
    s = Sampler(SamplingParams(seed=seed))
    n = 60000
    counts = np.zeros(V)
    for _ in range(n):
        d = int(rng.choice(V, p=q))
        ok, tok = verify_draft(p, q, d, s)
        counts[d if ok else tok] += 1
    assert np.abs(counts / n - p).max() < 0.01


def test_rule_with_deterministic_draft():
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.0, 1.0, 0.0])        # n-gram style one-hot draft of token 1
    s = Sampler(SamplingParams(seed=1))
    counts = np.zeros(3)
    for _ in range(40000):
        ok, tok = verify_draft(p, q, 1, s)
        counts[1 if ok else tok] += 1
    assert np.abs(counts / 40000 - p).max() < 0.01


def test_ngram_drafter_finds_continuation():
    d = NgramDrafter(k=3)
    drafts, q = d.propose([5, 6, 7, 8, 9, 1, 2, 6, 7], 3)
    assert drafts == [8, 9, 1] and q is None
    assert d.propose([1, 2, 3, 4], 3)[0] == []


GREEDY = SamplingParams(temperature=0, repetition_penalty=1.0)
PROMPT = [3, 4, 5, 6, 7, 3, 4, 5, 6, 7, 3, 4, 5]


def drafters(eng):
    other = engine(seed=1)  # an unrelated "draft model": low acceptance, still exact
    return {
        "ngram": NgramDrafter(k=4),
        "layers": LayerSkipDrafter(eng.model, [0], GREEDY, k=3),
        "model": ModelDrafter(other.model, GREEDY, k=3),
        "self": ModelDrafter(engine(seed=0).model, GREEDY, k=5),  # perfect drafter
        "hybrid": HybridDrafter(NgramDrafter(k=4), ModelDrafter(engine(seed=1).model, GREEDY)),
    }


@pytest.mark.parametrize("quant", ["f32", "q8", "q4"])
def test_greedy_output_identical(quant):
    eng = engine(quant=quant)
    ref = eng.generate(PROMPT, 40, GREEDY, ignore_eos=True).tokens
    for name, d in drafters(eng).items():
        r = eng.generate(PROMPT, 40, GREEDY, ignore_eos=True, drafter=d)
        assert r.tokens == ref, name
        assert len(r.tokens) == 40
    # a drafter identical to the model is always right: 5 drafts accepted per pass
    r = eng.generate(PROMPT, 40, GREEDY, ignore_eos=True,
                     drafter=ModelDrafter(engine(seed=0, quant=quant).model, GREEDY, k=5,
                                          adaptive=False))
    assert r.spec.acceptance == 1.0 and r.spec.passes <= 40 // 6 + 1


def test_sampling_runs_and_respects_limits():
    eng = engine()
    sp = SamplingParams(temperature=0.9, seed=3)
    for d in drafters(eng).values():
        r = eng.generate(PROMPT, 25, sp, ignore_eos=True, drafter=d)
        assert len(r.tokens) == 25
    cfg = ModelConfig(**{**TINY.__dict__, "eos_token_id": [7]})
    eng = engine(cfg=cfg)
    r = eng.generate(PROMPT, 50, GREEDY, drafter=NgramDrafter(k=4))
    ref = eng.generate(PROMPT, 50, GREEDY)
    assert r.tokens == ref.tokens and r.stop_reason == ref.stop_reason


def test_context_limit():
    plan = make_plan(TINY, fake_hw(), ctx=24, quant="f32", use_gpu=False)
    eng = Engine.from_source(TINY, RandomSource(TINY), plan)
    r = eng.generate(PROMPT, 100, GREEDY, ignore_eos=True, drafter=NgramDrafter(k=8))
    assert len(PROMPT) + len(r.tokens) <= 24
