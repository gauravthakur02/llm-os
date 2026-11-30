# llm-os

An operating layer for large language models: it looks at the machine it is on,
decides how a model should run there, and runs it with kernels compiled for that
exact CPU — offloading layers to a GPU when one is present.

```
$ llmos plan --preset llama-3.1-8b
Model        : llama-3.1-8b (8.03B params, 32 layers)
CPU layers   : 32/32 as q8, 4 threads
GPU offload  : none (CPU only)
Context      : 2048 tokens (KV cache 0.25 GiB, f16)
Memory       : 8.66 GiB RAM
Est. decode  : ~5.9 tokens/s (upper-bound estimate)
```

## The idea, and its limits

Generating one token requires reading **every weight of the model once**. On a
CPU, decode speed is therefore set by memory bandwidth, not by the number of
cores:

    tokens/s  ≈  memory bandwidth  /  bytes of weights

No software makes a 70B model fast on a laptop — 140 GB of f16 weights cannot
stream through 50 GB/s of RAM bandwidth more than a few times a minute. What a
runtime *can* do is attack both sides of that fraction, and that is what llm-os does:

| Lever | How | Effect |
|---|---|---|
| Fewer bytes per weight | q8 (9 bits) and q4 (5 bits), including scales block quantization | 3.6–6.4x less to read than f32 |
| Read them efficiently | integer-SIMD kernels (AVX-512 VNNI, AVX2/AVX-VNNI, ARM dotprod) compiled with `-march=native` on first use, OpenMP across cores | ~25–30 GB/s from DRAM on a 4-core VM |
| Read them less often | exact speculative decoding: draft cheaply, verify several tokens per pass | up to 3.2x decode on copy-heavy tasks, ~1.2–1.4x elsewhere |
| Read fewer of them | Mixture-of-Experts: each token runs 8 of 64 experts | OLMoE-7B 3.2x faster than a dense model of the same size |
| Use the fastest memory | put as many layers as fit on the GPU (VRAM is 5–30x faster than RAM), rest on CPU | the planner computes the split |
| Don't waste memory | memory-mapped weights, one-tensor-at-a-time conversion, f16 KV cache | models bigger than RAM still *run* (streamed from disk, slowly) |
| Tune the OS | pin to physical cores, keep BLAS threads off the cores the kernels use, mlock, mmap advice, `system/tune-linux.sh` | removes 2–100x slowdowns from contention |

## Measured results

All on a 4-vCPU cloud VM (Xeon, AVX-512/VNNI, ~30–40 GB/s RAM bandwidth, no GPU).
Numbers vary ±20% run to run on this shared machine.

**Real model — SmolLM2-135M (Llama architecture), vs Hugging Face `transformers`:**

| format | decode tok/s | perplexity (ref 22.89) | KL vs f32 ref | top-1 agreement |
|---|---|---|---|---|
| f32 | 23 | 22.89 | 0.00000 | 100% |
| f16 | 36 | 22.89 | 0.00000 | 100% |
| **q8** | **61** | 23.02 | 0.004 | 95.5% |
| q4 | 65 | 28.31 | 0.21 | 78.4% |

f32/f16/q8 produce identical greedy text. **q8 is the default**: 2.6x faster than f32 at
near-zero quality cost. 4-bit hurts tiny models much more than large ones; on this
135M model it costs +24% perplexity. Expect a much smaller penalty on 7B+ models,
but measure your own model (see [Accuracy tests](#tests)).

**Synthetic 836M-parameter model** (`llmos bench --preset bench-1b`):

| format | weights read per token | decode tok/s | vs f32 |
|---|---|---|---|
| f32 | 3081 MB | 8.8 | 1.0x |
| f16 | 1540 MB | 11.9 | 1.4x |
| q8 | 866 MB | 14–18 | 1.6–2.0x |
| q4 | 514 MB | 18–21 | 2.1–2.4x |

The bigger the model, the more decoding is purely bandwidth-bound and the closer
the speedup gets to the byte ratio. On this 4-core VM q4 is partly compute-bound
(see Roadmap).

**GPU path:** the PyTorch backend (CUDA / ROCm / Apple Metal) is verified against
`transformers` for f16/q8/q4 and for mixed CPU+GPU layer splits, **but only by running
it on CPU** — no GPU was available while building this. Run
`tests/test_real_model.py` on a GPU machine to confirm it there.

## Mixture-of-Experts: big models at small-model speed

An MoE layer holds many expert MLPs, and a router sends each token to only a
few of them. Memory scales with *total* parameters, decode speed with *active*
parameters. CPUs have cheap capacity and scarce bandwidth, which is exactly that
trade, so **MoE is the natural CPU architecture.**

OLMoE-1B-7B (6.9B total, 1.2B active: 8 of 64 experts per token), 4-vCPU VM, no GPU.
The dense twin has the same 6.9B parameters, all of them used for every token,
on the same kernels:

| | OLMoE-1B-7B | dense twin (same size) | MoE speedup |
|---|---|---|---|
| q8 decode | **16.8 tok/s** (perplexity 9.37) | 5.3 tok/s | 3.2x |
| q4 decode | **17.6 tok/s** (perplexity 10.13) | 6.7 tok/s | 2.6x |

- **Correctness:** truncated to 4 layers, llmos matches Hugging Face `transformers`
  on the real weights exactly in f32 (KL 0.00000, 100% top-1), with KL 0.0045 at q8.
- **Speed:** each token reads only its experts. All of a layer's selected experts
  run in two native calls (`llmos_grouped_matmul`) instead of 24.
- **Expert usage is skewed:** the 8 busiest of 64 experts take 30% of routings.
  With pre-converted checkpoints, a model larger than RAM still runs: weights are
  memory-mapped, the OS keeps hot experts resident, and each token pulls only
  the missing share of *its* experts from disk. That is untested on a
  larger-than-RAM model here (the planner estimates Qwen3-30B-A3B at q4 on this
  15 GB machine at ~2.7 tok/s).
- Supported: OLMoE, Qwen3-MoE, Mixtral (and dense Qwen3). `llmos plan --preset
  qwen3-30b-a3b` shows total vs active parameters.
- **Speculative decoding on MoE helps less:** verifying k drafts reads the union of
  their experts. The copy task gives 1.7–1.9x (2.6–2.9x on dense models); free text
  and code give 0.9–1.0x. So enable `--draft ngram` for copy-heavy work only.

```bash
llmos convert models/olmoe models/olmoe-q4 --quant q4   # once; then loads are a pure mmap
llmos run models/olmoe-q4 -p "The three most important inventions are"
```

## Speculative decoding: several tokens per pass over the weights

On a CPU, a decode step spends most of its time waiting for weights to arrive
from RAM. With the AVX-512 VNNI kernels, checking 4 tokens costs ~1.6–1.8x one
token and 8 tokens ~2–3x. So llm-os guesses tokens cheaply and verifies them in
one pass. It uses the speculative-sampling acceptance rule, so **the output is
exactly what normal decoding would produce**. With greedy decoding it is
bit-identical, which the tests and the benchmark below check.

SmolLM2-1.7B on the 4-vCPU VM, 96 tokens, draft model SmolLM2-135M (q8):

| task | baseline | `--draft ngram` | `--draft model` | `--draft hybrid` |
|---|---|---|---|---|
| greedy, q8: story | 10.6 tok/s | 1.03x | 1.09x | 1.16x |
| greedy, q8: rewrite a passage | 9.9 tok/s | 2.59x | 1.74x | **2.71x** |
| greedy, q8: code | 10.4 tok/s | 0.96x | 1.37x | 1.41x |
| greedy, q4: story | 12.3 tok/s | 0.99x | 1.29x | 1.18x |
| greedy, q4: rewrite a passage | 11.4 tok/s | 2.87x | 1.84x | **3.24x** (37 tok/s) |
| greedy, q4: code | 12.6 tok/s | 1.14x | 1.33x | 1.25x |
| sampled (T=0.7), q8: story | 11.0 tok/s | 1.00x | 1.07x | 1.00x |
| sampled (T=0.7), q8: rewrite | 9.7 tok/s | 1.04x | 2.11x | 2.12x |
| sampled (T=0.7), q8: code | 11.0 tok/s | 1.33x | 1.42x | 1.31x |

Run-to-run noise on this shared VM is about ±10%.

- `--draft ngram` (prompt lookup) costs nothing and shines when the output
  copies the input: summaries, edits, RAG answers, code refactors.
- `--draft model PATH` uses a small model of the same family. It only pays off
  when the target is ~10x bigger than the draft: with SmolLM2-360M as the target,
  the 135M draft *slowed it down* (0.67–1.22x).
- `--draft hybrid` combines them. Greedy tries prompt lookup first. Under
  sampling the draft model goes first, because deterministic drafts are accepted
  only with probability p(token), while the draft model's samples are accepted
  ~98% of the time on the copy task.
- `--draft layers` (self-speculation with the model's first half) is included,
  but it loses everywhere (0.5–0.7x). An untrained early exit predicts poorly.

```bash
llmos run models/smollm2-1.7b -p "..." --temp 0 --draft hybrid --draft-model models/smollm2-135m
```

## Quick start

```bash
pip install -e ".[hf]"          # numpy + tokenizers; a C compiler enables native kernels
pip install torch               # optional: GPU support (CUDA/ROCm/MPS build for your system)

llmos info --measure            # hardware, measured memory bandwidth, kernel status

# Any Llama / Mistral / Qwen2 checkpoint in Hugging Face format:
huggingface-cli download HuggingFaceTB/SmolLM2-135M --local-dir models/smollm2
llmos plan models/smollm2
llmos run  models/smollm2 -p "The three most important inventions are" -n 64
llmos chat models/smollm2

# Pre-quantize once: smaller on disk, instant load (pure mmap)
llmos convert models/smollm2 models/smollm2-q8 --quant q8
llmos run models/smollm2-q8 -p "Hello"

# What would a model do on this machine?
llmos plan --preset llama-3.1-70b
llmos bench --preset bench-1b
```

Useful flags: `--prefer speed|balanced|quality`, `--quant q4`, `--gpu-layers N`,
`--gpu-quant f16`, `--ctx 8192`, `--threads N`, `--mlock`.

Python API:

```python
from llmos.engine import Engine
from llmos.sampler import SamplingParams

eng = Engine.load("models/smollm2", ctx=4096)      # plans automatically
print(eng.plan.describe())
r = eng.generate("Once upon a time", 100, SamplingParams(temperature=0.8),
                 on_text=lambda s: print(s, end="", flush=True))
print(r.decode_tok_s)
```

## Supported models

Dense: **Llama 1/2/3.x** (including Llama 3 RoPE scaling), **Mistral**, **Qwen2/2.5**
(attention biases), **Qwen3** (per-head q/k norm). Mixture-of-Experts: **OLMoE**,
**Qwen3-MoE**, **Mixtral**. Tied or untied embeddings, grouped-query attention.
Weights in safetensors (F32/F16/BF16, sharded or not). Other architectures (Gemma,
Phi, DeepSeek-MoE with shared experts) are rejected with a clear error.

## Tests

```bash
pytest                                                    # 59 tests, no downloads
LLMOS_TEST_MODEL=models/smollm2 pytest tests/test_real_model.py  # vs transformers (+GPU)
LLMOS_KERNEL_FLAGS="-O3 -fopenmp" pytest                  # exercise portable C kernels
```

The core suite checks the engine against an independent reference implementation,
KV-cache decoding against full recomputation for every format, every native kernel
against NumPy, checkpoint conversion round-trips, and the planner's decisions.

## Layout

```
llmos/hardware.py      CPU/RAM/GPU discovery, bandwidth measurement
llmos/planner.py       quantization + GPU/CPU placement + speed/memory estimates
llmos/quant.py         q8 / q4 block quantization (MSE-optimal q4 scales)
llmos/kernels.py       C SIMD/OpenMP kernels compiled on first use; BLAS thread control
llmos/system.py        core pinning, mmap advice, mlock, thread env
llmos/tensorfile.py    zero-copy safetensors reader/writer (incl. BF16), llmos checkpoints
llmos/model.py         Llama-family transformer with per-layer device placement
llmos/backends/        numpy_backend (CPU) and torch_backend (CUDA/ROCm/MPS)
llmos/engine.py        load / generate / convert / make_drafter
llmos/speculative.py   exact speculative decoding and drafters
system/tune-linux.sh   machine-wide tuning (dry run by default)
docs/ARCHITECTURE.md   design and roadmap
```

## Roadmap

See [docs/CPU_STRATEGY.md](docs/CPU_STRATEGY.md) for the CPU plan and its
measurements, and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md#roadmap). Next:
moving the per-layer Python glue into C (~20% of MoE decode time, and most of a
small draft model's cost), a faster q4 unpack (q4 experts are compute-bound on 4
cores), sub-4-bit lookup-table kernels, and batching multiple requests.
