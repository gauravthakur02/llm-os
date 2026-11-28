"""Accuracy against Hugging Face transformers on a real checkpoint.

Opt-in (needs a download): point LLMOS_TEST_MODEL at a Llama-family model
directory, e.g. HuggingFaceTB/SmolLM2-135M, and install torch + transformers.

    LLMOS_TEST_MODEL=/path/to/SmolLM2-135M pytest tests/test_real_model.py

On a machine with a CUDA/ROCm/MPS GPU this also checks the GPU backend.
"""

import os

import numpy as np
import pytest

MODEL = os.environ.get("LLMOS_TEST_MODEL")
pytestmark = pytest.mark.skipif(not MODEL, reason="set LLMOS_TEST_MODEL to run")

TEXT = ("The history of computing is longer than the history of computing hardware and "
        "includes the history of methods intended for pen and paper or for chalk and slate. "
        "The earliest known tool for use in computation was the abacus, and it was thought "
        "to have been invented in Babylon circa 2400 BC.")

# Mean KL(reference || llmos) over the passage. q4 bounds are loose because
# 4-bit hurts very small models (~100M params) far more than 7B+ models.
MAX_KL = {"f32": 1e-4, "f16": 1e-3, "q8": 0.02, "q4": 0.5}


@pytest.fixture(scope="module")
def reference():
    torch = pytest.importorskip("torch")
    tr = pytest.importorskip("transformers")
    tok = tr.AutoTokenizer.from_pretrained(MODEL)
    ids = tok(TEXT).input_ids
    hf = tr.AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    with torch.no_grad():
        logits = hf(torch.tensor([ids])).logits[0].double().numpy()
    return ids, logits


def _logsoftmax(x):
    x = x - x.max(-1, keepdims=True)
    return x - np.log(np.exp(x).sum(-1, keepdims=True))


def _kl(ref, got):
    lr, lg = _logsoftmax(ref[1:]), _logsoftmax(got[1:].astype(np.float64))
    return float((np.exp(lr) * (lr - lg)).sum(-1).mean())


@pytest.mark.parametrize("quant", ["f32", "f16", "q8", "q4"])
def test_cpu_matches_transformers(reference, quant):
    from llmos.engine import Engine
    ids, ref = reference
    eng = Engine.load(MODEL, ctx=len(ids) + 8, quant=quant, use_gpu=False, pin_cores=False)
    assert _kl(ref, eng.model.forward(ids, all_logits=True)) < MAX_KL[quant]


@pytest.mark.parametrize("gpu_quant", ["f16", "q8", "q4"])
def test_gpu_matches_transformers(reference, gpu_quant):
    from llmos import hardware
    from llmos.engine import Engine
    if not hardware.detect().usable_gpus:
        pytest.skip("no usable GPU")
    ids, ref = reference
    eng = Engine.load(MODEL, ctx=len(ids) + 8, quant="q8", gpu_quant=gpu_quant,
                      pin_cores=False)
    assert eng.plan.n_gpu_layers > 0
    assert _kl(ref, eng.model.forward(ids, all_logits=True)) < MAX_KL[gpu_quant] + 1e-3
