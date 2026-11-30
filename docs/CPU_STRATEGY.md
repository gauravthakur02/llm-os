# Making LLMs cheap on CPU-only machines

## 1. The cost model

For one generated token on a CPU:

    time/token ≈ (bytes of weights read) / (memory bandwidth)

A CPU has plenty of **memory capacity** (64–512 GB is cheap) and plenty of
**arithmetic** during decode. It is short on **memory bandwidth** (50–100 GB/s on
desktops vs 1000–3000 GB/s on GPUs). Every optimisation pulls one of four levers:

| # | Lever | Question |
|---|---|---|
| A | More tokens per byte read | Can one weight read serve several tokens? |
| B | Fewer bytes per weight | How few bits can a weight have? |
| C | Fewer weights per token | Can a token skip most of the model? |
| D | A model designed for CPUs | What would we train if CPUs were the target? |

## 2. What we measured (SmolLM2-135M and synthetic models, 4-core Xeon VM)

**C, skipping FFN neurons in a dense SwiGLU model: does not work cheaply.**
FFN weights are 75% of per-token reads.

| strategy | FFN read | perplexity (dense 22.89) |
|---|---|---|
| oracle top-50% neurons (knows true activations) | 50% | 23.43 |
| oracle top-30% | 30% | 26.21 |
| low-rank predictor rank 128, keep 50% | 70% | 41.2 |
| low-rank predictor rank 64, keep 30% | 40% | 1020 |

Modern SwiGLU activations are dense, and cheap predictors find only 45–63% of
the right neurons. The PowerInfer / Deja Vu results depend on ReLU models, so this
lever needs retraining ("ReLU-fication"), not runtime tricks.

**A, verifying several tokens per weight read: works, and the headroom is large.**
Kernel time for T tokens relative to 1 token, weights streamed from DRAM:

| T | q4 | q8 |
|---|---|---|
| 2 | 0.93x | 1.32x |
| 4 | 1.30x | 1.70x |
| 8 | 1.98x | 4.32x (kernel defect, fixable) |
| 16 | 3.75x | 4.50x |

At T=1 the cores are mostly idle waiting for memory. Checking 4 candidate tokens
costs ~1.3x one token.

**B, fewer bits:** q8 costs +0.5% perplexity; q4 costs +24% on this tiny model
(much less on 7B+). Below 4 bits, simple rounding collapses, and lookup-table or
codebook methods are needed.

## 3. Ranked bets

### Bet 1: speculative decoding with CPU-friendly drafters (lever A, runtime only)
Guess k tokens cheaply, verify them in one forward pass, keep the accepted prefix.
Output is *identical* to normal decoding (exact acceptance rule), so there is no
quality risk.
- Drafters that cost almost nothing on CPU:
  - prompt/n-gram lookup (copies from context; strong for code, RAG, summaries)
  - self-speculation (run the first N layers + LM head as the draft)
  - a tiny draft model from the same family
- Needs: kernels that stay flat to T≈8 (fix the q8 cliff by tiling rows × tokens),
  KV-cache rollback, tree verification later.
- Expected: 1.5–2.5x decode on typical text, more on repetitive text.

### Bet 2: Mixture-of-Experts support (lever C, done at training time by others)
MoE models activate a few experts per token. A 30B-total / 3B-active model
(Qwen3-30B-A3B style) reads ~3B parameters per token but needs 30B of *capacity*.
That is exactly the CPU's profile: cheap capacity, scarce bandwidth. **MoE is the
natural CPU architecture.** Expected: roughly 30B-class quality at 3B-class speed
on a 32–64 GB machine. This is the biggest practical win available today.

### Bet 3: sub-4-bit weights with lookup-table kernels (lever B)
- Ternary models ({-1, 0, +1}, ~1.6 bits; BitNet b1.58 family): matmul becomes
  add/subtract. Requires models trained that way (some are published).
- 2-bit codebook / vector quantization of existing models (AQLM/QuIP#-style),
  with table-lookup kernels (T-MAC-style). CPUs do table lookups well.
- Expected: 2–3x fewer bytes than q4.

### Bet 4: a CPU-native model recipe (lever D, the "discover something new" part)
Combine what CPUs reward into one training recipe:
- many small experts (MoE): capacity is cheap
- ReLU² activations: real sparsity, so lever C becomes available inside experts
- ternary weights: fewest bytes, add-only math
- multi-token prediction heads: built-in drafter for lever A

Each piece is published separately. Their combination, and how speedups compound
on CPUs, is the open question. This needs GPU training compute, so start small:
fine-tune a ~100M model with ReLU² + MoE-ification and measure the
bytes-per-token vs perplexity frontier against dense q4.

### Not worth it here
- Hugepages: measured slightly slower on our VM.
- Naive activation sparsity on dense SwiGLU models: see table above.

## 4. Results so far

**Step 1, kernels: done.** AVX-512 VNNI kernels fold the quantization
corrections into the dot-product accumulator (q8: unsigned-offset activations;
q4: unsigned weights) and tile tokens 8/4/2/1 so each weight block is loaded and
unpacked once per tile. Out-of-cache cost relative to one token: q8 1.6x at 4
tokens and 2.1–2.7x at 8; q4 1.9x and 2.5–3.3x. q4 single-token decode got ~1.5x
faster than the AVX2 path. Batched results are bit-identical to single-token ones.

**Step 2, speculative decoding: done; gate met on copy-heavy tasks.** On
SmolLM2-1.7B: up to **3.24x** (q4, rewrite task, hybrid drafter), 1.2–1.4x on
free text and code, with greedy output bit-identical to plain decoding. Findings:
- Exactness needed care. In q8, int8-activation rounding made a batched pass
  differ from single-token passes at near-ties (a 0.2-logit gap flipped). Small
  verification batches now compute attention one query row at a time, as decode
  does, so outputs are bit-identical.
- Draft models help only when the target is ~10x larger (135M→1.7B yes,
  135M→360M no). Each draft token costs ~16 ms, mostly per-layer Python overhead
  in a 30-layer model, not bandwidth.
- Under sampling, deterministic prompt-lookup drafts lose most of their value
  (accepted with probability p); a same-family draft model keeps ~98% acceptance
  on copy tasks. The hybrid drafter picks the order by temperature.
- Layer-skip self-speculation (first half of the layers) is a loss everywhere.
  Without training for early exit its drafts are almost never accepted.

Next for this bet: cut per-draft-token overhead (move the per-layer glue into C,
or use a shallower draft model), and draft *trees* instead of single sequences.

**Step 3, Mixture-of-Experts: done for models that fit in RAM.** OLMoE-1B-7B
(6.9B total, 1.2B active) decodes at 16.8 tok/s (q8) and 17.6 tok/s (q4) on the
4-vCPU VM, against 5.3 / 6.7 tok/s for a dense model of identical size: **2.6–3.2x
at equal model size**. It matches `transformers` exactly in f32 on real weights.
Findings:
- Per-expert kernel calls (465 per token) cost ~1/3 of decode time. A grouped
  kernel runs all selected experts of a layer in 2 calls, and q8 expert weights
  then stream at ~27 GB/s, near this VM's bandwidth.
- q4 experts are compute-bound on 4 cores (~13.5 GB/s), so q4 is barely faster
  than q8 here. On machines with more cores per GB/s it should pull ahead.
- Routing is skewed: the top 8 of 64 experts per layer take ~30% of routings.
  That favours page-cache residency when the model exceeds RAM.
- MoE prefill is costlier per token than dense: a short prompt touches nearly
  every expert. Grouping raised it from 5 to 9.3 tok/s.
- Speculative decoding helps less (copy task 1.7–1.9x vs 2.6–2.9x dense), because
  verification reads the union of the draft tokens' experts. The n-gram drafter
  now backs off after failures and needs 3-token matches on MoE targets.
- Not yet verified: running a model *larger* than RAM. The planner's estimate
  (Qwen3-30B-A3B q4 on 15 GB: ~2.7 tok/s) needs a machine and disk to confirm.

## 5. Plan with go/no-go gates

| step | work | gate |
|---|---|---|
| 1 ✅ | Tile kernels so cost(T=8) ≤ 2x cost(T=1) for q8/q4 | reached 1.6–1.9x at T=4, 2.1–3.3x at T=8 |
| 2 ✅ | Speculative decoding: prompt-lookup, draft-model and hybrid drafters, KV rollback | ≥1.5x decode with bit-identical greedy output: met on copy-heavy tasks (2.7–3.2x), 1.2–1.4x on free text/code |
| 3 ✅ (in-RAM) | MoE support (OLMoE, Qwen3-MoE, Mixtral), grouped expert kernels, experts mmap'd | OLMoE-7B 2.6–3.2x faster than a dense model of the same size; 30B-A3B on a 32 GB desktop still to verify |
| 4 | Ternary + 2-bit LUT kernels; load a published ternary model | ≥2x tokens/s vs q4 at matched quality |
| 5 | Research: CPU-native recipe at small scale | better perplexity-per-byte than dense q4 |
