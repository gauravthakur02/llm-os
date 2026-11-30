# Architecture

llm-os is organised like a small operating system whose only workload is
transformer inference. Each layer has one job:

```
            ┌──────────────────────────────────────────────┐
  CLI / API │ llmos run · chat · plan · convert · bench     │  engine.py, cli.py
            ├──────────────────────────────────────────────┤
  Scheduler │ planner: format per device, GPU layer split,  │  planner.py
            │ threads, context size, memory policy          │
            ├──────────────────────────────────────────────┤
  Executor  │ transformer blocks, each bound to a backend;  │  model.py
            │ activations cross devices once per pass       │
            ├───────────────────────┬──────────────────────┤
  Drivers   │ CPU: numpy glue +     │ GPU: PyTorch          │  backends/
            │ native SIMD kernels   │ (CUDA / ROCm / MPS)   │  kernels.py
            ├───────────────────────┴──────────────────────┤
  Memory    │ mmap'd safetensors, quantized tensors, f16    │  tensorfile.py, quant.py
            │ KV cache, madvise / mlock                     │  system.py
            ├──────────────────────────────────────────────┤
  Hardware  │ CPU features, cores, RAM, bandwidth, GPUs     │  hardware.py
            └──────────────────────────────────────────────┘
```

## Why bandwidth is everything

For a dense model with `P` parameters stored at `b` bytes each, every decoded token
reads `P·b` bytes. With memory bandwidth `B`:

    t_token ≥ P·b / B

A 8B model in f16 (16 GB) on a 50 GB/s desktop is at most ~3 tokens/s however many
cores the CPU has. At q4 (~5 GB) the same machine can reach ~10. On a GPU with
1000 GB/s the ceiling is ~60 at f16. The planner is this equation applied
per device:

    t_token ≈ Σ_device bytes_on_device / (bandwidth_device · efficiency_device)
              + layers · fixed_overhead

Efficiencies are calibrated from `llmos bench` (CPU: f32 0.8, f16 0.6, q8 0.5,
q4 0.3 of measured bandwidth; q4 is partly compute-bound on few cores).

Prefill (processing the prompt) is different: many tokens share each weight read,
so it is compute-bound. That is why q8/q4 kernels process all prompt tokens per
weight row while it is hot in L1, and f32 prefill is handed to BLAS.

## Planner decisions

1. **GPU first.** Pick the usable GPU with the most free VRAM. Try f16, then q8,
   then q4 for *all* layers + LM head + KV cache. If none fits, use q4 and offload
   as many trailing layers as fit. Trailing layers are chosen so activations cross
   PCIe once per forward pass and the LM head sits on the GPU with them.
2. **CPU format.** `quality`: f16 → q8 → q4; `balanced` (default): q8 unless it is
   below 5 tok/s or doesn't fit, then q4; `speed`: q4. Pre-quantized checkpoints
   are used as stored.
3. **Too big for RAM?** Use q4 and stream: weights stay memory-mapped with
   `MADV_RANDOM`, the page cache holds what fits and the rest is re-read from disk
   every token. This works but is slow — the plan says so explicitly.
4. **Threads** = physical cores. Hyperthreads share the memory port and add
   contention to a bandwidth-bound loop.

## Weight formats

Block-wise symmetric quantization along the input dimension, 32 weights per block,
one f32 scale per block.

| kind | bits/weight | layout |
|---|---|---|
| q8 | 9.0 | int8 values |
| q4 | 5.0 | 16 bytes/block; byte j = (w[j]+8) \| (w[j+16]+8) << 4 |

- q4 scales are chosen per block by minimising squared error over 11 candidate
  divisors of the block max (≈2x lower KL than `max/7` on SmolLM2).
- In q4 mode the embedding table and LM head stay q8: they are the most
  quantization-sensitive matrices (another ≈2x lower KL), at small size cost.
- The q4 layout keeps each half-block contiguous so one AND and one shift yield
  32 int8 lanes in SIMD registers.

## CPU kernels

`kernels.py` holds C source compiled at first use into `~/.cache/llmos/kernels/`
with `-O3 -march=native -fopenmp`, falling back through simpler flag sets and
finally to pure NumPy if no compiler exists.

- Activations are quantized to int8 per 32-block on entry, so the inner loop is
  int8 x int8 → int32 (`vpdpbusd` with VNNI, `maddubs`+`madd` on AVX2, `vdotq` on
  ARM), with one float FMA per block.
- With AVX-512 VNNI, 64 weights go through each instruction. The quantization
  corrections are folded into the accumulator's initial value: q8 uses
  unsigned-offset activations with `-128·Σw` per row, q4 uses unsigned weights
  with `-8·Σx` per token. Tokens are tiled 8/4/2/1, so a weight block is loaded
  and unpacked once for a whole tile, which keeps speculative verification cheap.
- q4 weights are used *unsigned* (0..15). The kernel subtracts `8·Σx` per block
  (precomputed while quantizing activations), avoiding sign fix-ups.
- f16 uses F16C conversion + FMA; f32 is a plain vectorised dot product.
- Rows are split statically across OpenMP threads.

**Activation quantization trade-off.** Real models carry huge outlier channels
(SmolLM2's residual stream reaches ~19,000 while typical values are ~20). A 32-block
containing an outlier gets a coarse int8 step. Measured cost on SmolLM2 q8: KL
0.004 with int8 activations vs 0.0014 with float activations; perplexity +0.5%.
It also makes decode and prefill not bit-identical: tiny float differences can flip
a rounding. llama.cpp accepts the same trade-off.

**Thread contention.** NumPy's OpenBLAS keeps a thread pool that busy-waits after
each call. Combined with the OpenMP pool that made calls up to 100x slower. Decode
therefore runs every matmul in our kernels with OpenBLAS limited to one thread
(via `openblas_set_num_threads`, found in `/proc/self/maps`). OpenBLAS gets all
threads back for f32 prefill.

## Mixture-of-Experts

`Block` replaces the MLP with a router (kept in f32: it decides which weights
are read at all) and `num_experts` SwiGLU experts. Per token, it takes a softmax
over the router logits, picks the top-k experts, and renormalizes their weights
for Mixtral and Qwen3-MoE but not OLMoE. The NumPy backend groups tokens by
expert and runs every selected expert of a layer through two
`llmos_grouped_matmul` calls: gate+up for all experts at once, then down. One
OpenMP region covers (expert, output row) pairs. Outputs are summed in
expert-index order, so a batch is bit-identical to its tokens run one at a time,
which keeps speculative decoding exact. The planner counts total parameters for
memory and active parameters for speed. When the model exceeds RAM, it charges
disk reads only for the non-resident share of the active experts.

## Speculative decoding

`speculative.py` implements the speculative-sampling rule. A drafter proposes
k ≤ 7 tokens with their draft distribution q (one-hot for deterministic
drafters). The model scores `[pending, d1..dk]` in one pass, and draft i is
accepted with probability min(1, p/q). The first rejection is replaced by a
sample from max(p − q, 0), normalized. If every draft is accepted, the last row
yields a bonus token. The KV cache rolls back by moving `Model.pos`; stale
entries are overwritten later. Verification batches stay ≤ 8 tokens, where both
the matmul kernels and attention (computed one query row at a time) are
bit-identical to single-token decoding.

Drafters: `NgramDrafter` (prompt lookup), `ModelDrafter` (separate small model
with its own KV cache, re-synced to the longest common prefix each step),
`LayerSkipDrafter` (a subset of the target's own layers) and `HybridDrafter`.
Each adapts k by growing it after full acceptance and shrinking it after early
rejections.

## GPU backend

`torch_backend.py` keeps q8/q4 weights quantized in VRAM, so more layers fit,
and expands one matrix at a time to f16 right before the matmul. When the whole
model fits in f16 the planner picks f16 and no expansion happens. Attention
uses `scaled_dot_product_attention` (flash/memory-efficient kernels where
PyTorch has them).

## Checkpoints

Hugging Face safetensors are read with a dependency-free, zero-copy reader (BF16
is widened on access). `llmos convert` writes `model.llmos.safetensors`: a valid
safetensors file where a quantized matrix `X` is stored as `X.qdata` +
`X.qscales` and the header metadata `llmos.quant` records each format. Conversion
streams one tensor at a time, so peak memory is about one f32 tensor.

## Roadmap

Performance
- Cheaper drafting: per-layer Python glue dominates small draft models (~16 ms per
  draft token for a 30-layer 135M model); draft trees instead of single sequences.
- A q4 layout that removes the remaining lane shuffle in the AVX-512 unpack.
- Fused dequant+GEMV CUDA/Metal kernels instead of expanding q8/q4 to f16 per call.
- Continuous batching. Serving several requests shares each weight read, which is
  the biggest win available on bandwidth-bound hardware.
- Move per-layer Python glue (norm, RoPE, attention) into C to cut the
  ~0.25 ms/layer fixed overhead that dominates small models.

Quality
- Asymmetric (scale+min) and k-quant style mixed formats. A simulated asymmetric q4
  cut KL a further ~25% on SmolLM2.
- Importance-weighted quantization from a calibration set.

Coverage
- Qwen3 (q/k norm), Gemma, Phi, Mixture-of-Experts (where offloading experts makes
  huge models practical on CPU).
- GGUF import.
- Quantized KV cache for long contexts.

The "OS" proper
- A minimal bootable image (Linux kernel + llmos + model) that boots straight
  into an inference server. It would have the governor, NUMA, hugepage and memory
  policies set up front, no other processes competing for memory bandwidth, and an
  OpenAI-compatible HTTP API.
