"""High-level API: load a model directory with an automatic plan and generate."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from . import hardware, system
from .config import ModelConfig
from .model import Model, hf_weight_shapes
from .planner import Plan, make_plan
from .quant import as_qtensor, can_quantize, table_kind
from .sampler import Sampler, SamplingParams
from .tensorfile import Checkpoint, checkpoint_quant, write_safetensors
from .tokenizer import ByteTokenizer, StreamDecoder, load_tokenizer

PREFILL_CHUNK = 256


@dataclass
class GenerationResult:
    text: str
    tokens: list[int]
    prompt_tokens: int
    prefill_s: float
    decode_s: float
    stop_reason: str
    spec: object = None  # SpecStats when speculative decoding was used

    @property
    def prefill_tok_s(self) -> float:
        return self.prompt_tokens / self.prefill_s if self.prefill_s else 0.0

    @property
    def decode_tok_s(self) -> float:
        n = max(0, len(self.tokens) - 1)  # first token's time is counted in prefill
        return n / self.decode_s if self.decode_s else 0.0


def with_checkpoint_quant(model_dir, plan_kw: dict) -> dict:
    """A pre-quantized checkpoint is used as stored: plan with its format."""
    q = checkpoint_quant(model_dir)
    if q and not plan_kw.get("quant"):
        plan_kw = {**plan_kw, "quant": q}
        if not plan_kw.get("gpu_quant") and q in ("q8", "q4", "f16"):
            plan_kw["gpu_quant"] = q
    return plan_kw


class Engine:
    def __init__(self, model: Model, tokenizer, cfg: ModelConfig, plan: Plan):
        self.model, self.tokenizer, self.cfg, self.plan = model, tokenizer, cfg, plan

    @classmethod
    def load(cls, model_dir: str | Path, *, plan: Plan | None = None, progress=None,
             pin_cores: bool = True, mlock: bool = False, **plan_kw) -> "Engine":
        model_dir = Path(model_dir)
        cfg = ModelConfig.load(model_dir)
        hw = hardware.detect()
        if plan is None:
            plan_kw = with_checkpoint_quant(model_dir, plan_kw)
            plan = make_plan(cfg, hw, **plan_kw)
        if pin_cores:
            system.pin_to_physical_cores(plan.threads)
        system.apply_threads(plan.threads)
        ckpt = Checkpoint(model_dir, advice=plan.mmap_advice)
        model = Model(cfg, ckpt, plan, progress=progress)
        if mlock and not plan.streaming and not system.lock_memory():
            plan.notes.append("mlock failed (needs CAP_IPC_LOCK or a higher ulimit -l)")
        return cls(model, load_tokenizer(model_dir, cfg), cfg, plan)

    @classmethod
    def from_source(cls, cfg: ModelConfig, src, plan: Plan, tokenizer=None) -> "Engine":
        system.apply_threads(plan.threads)
        tok = tokenizer or ByteTokenizer(min(cfg.vocab_size, 256), cfg.eos_token_id)
        return cls(Model(cfg, src, plan), tok, cfg, plan)

    def generate(self, prompt: str | list[int], max_new_tokens: int = 128,
                 sampling: SamplingParams | None = None,
                 on_text: Callable[[str], None] | None = None,
                 ignore_eos: bool = False, drafter=None) -> GenerationResult:
        """Generate text. With a ``drafter`` (see ``make_drafter``) decoding is
        speculative: same output distribution, fewer passes over the weights."""
        sampler = Sampler(sampling or SamplingParams())
        ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else list(prompt)
        if not ids:
            raise ValueError("empty prompt")
        m = self.model
        m.reset()
        budget = m.max_seq - len(ids)
        if budget <= 0:
            raise ValueError(f"prompt is {len(ids)} tokens; context is {m.max_seq}")
        max_new_tokens = min(max_new_tokens, budget)

        if drafter is not None:
            from .speculative import speculative_generate
            out, pre_s, dec_s, stop, stats = speculative_generate(
                m, self.tokenizer, set(self.cfg.eos_token_id), ids, max_new_tokens, sampler,
                drafter, on_text, ignore_eos)
            return GenerationResult(self.tokenizer.decode(out), out, len(ids), pre_s, dec_s,
                                    stop, stats)

        t0 = time.perf_counter()
        for i in range(0, len(ids), PREFILL_CHUNK):
            logits = m.forward(ids[i:i + PREFILL_CHUNK])
        history = list(ids)
        out: list[int] = []
        dec = StreamDecoder(self.tokenizer)
        stop = "length"
        tok = sampler(logits[-1], history)
        t1 = time.perf_counter()
        eos = set(self.cfg.eos_token_id)
        while True:
            if tok in eos and not ignore_eos:
                stop = "eos"
                break
            out.append(tok)
            history.append(tok)
            if on_text:
                delta = dec.push(tok)
                if delta:
                    on_text(delta)
            if len(out) >= max_new_tokens:
                break
            logits = m.forward([tok])
            tok = sampler(logits[-1], history)
        t2 = time.perf_counter()
        return GenerationResult(self.tokenizer.decode(out), out, len(ids), t1 - t0, t2 - t1, stop)


def make_drafter(engine: "Engine", kind: str, sampling: SamplingParams | None = None,
                 k: int | None = None, draft_model: str | Path | None = None,
                 skip_fraction: float = 0.5, **load_kw):
    """Build a drafter for speculative decoding.

    kind: "ngram"  prompt lookup (free; best when output copies the context)
          "layers" self-speculation with the first layers + the last one
          "model"  a small model of the same family at ``draft_model``
          "hybrid" prompt lookup when it finds a match, else the draft model
    """
    from . import speculative as sp
    sampling = sampling or SamplingParams()
    # MoE targets: verifying a draft reads the union of its tokens' experts, so a
    # failed guess costs several plain tokens; only draft on stronger matches.
    n_min = 3 if engine.cfg.is_moe else 2
    if kind == "ngram":
        return sp.NgramDrafter(k=k or 6, n_min=n_min)
    if kind == "layers":
        L = engine.cfg.num_hidden_layers
        keep = max(1, round(L * (1 - skip_fraction)))
        layers = list(range(keep - 1)) + [L - 1]
        return sp.LayerSkipDrafter(engine.model, layers, sampling, k=k or 3)
    if kind in ("model", "hybrid"):
        if draft_model is None:
            raise ValueError("--draft model needs --draft-model PATH")
        d = Engine.load(draft_model, ctx=engine.model.max_seq, pin_cores=False, **load_kw)
        if d.cfg.vocab_size > engine.cfg.vocab_size:
            raise ValueError("draft model vocabulary is larger than the target's")
        md = sp.ModelDrafter(d.model, sampling, k=k or 4)
        return md if kind == "model" else sp.HybridDrafter(sp.NgramDrafter(k=k or 6, n_min=n_min), md)
    raise ValueError(f"unknown drafter {kind!r}")


def convert(src_dir: str | Path, dst_dir: str | Path, quant: str,
            progress: Callable[[int, int], None] | None = None) -> Path:
    """Pre-quantize a Hugging Face checkpoint into an llmos checkpoint.

    Loading the result is a pure mmap: no quantization work at startup, and the
    file on disk is 2-6x smaller than the original.
    """
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    cfg = ModelConfig.load(src_dir)
    ckpt = Checkpoint(src_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)
    expected = hf_weight_shapes(cfg)

    shapes: dict = {}
    qmap: dict[str, str] = {}
    names = [n for n in expected if n in ckpt]
    routers = {n for n in names if n.endswith(".gate.weight")}  # MoE routers stay f32
    for n in names:
        shape = expected[n]
        if n in routers:
            shapes[n] = (np.float32, shape)
            continue
        k = table_kind(quant) if n in ("model.embed_tokens.weight", "lm_head.weight") else quant
        if len(shape) == 2 and can_quantize(shape) and k in ("q8", "q4"):
            qmap[n] = k
            shapes[n + ".qscales"] = (np.float32, (shape[0], shape[1] // 32))
            shapes[n + ".qdata"] = ((np.int8, shape) if k == "q8"
                                    else (np.uint8, (shape[0], shape[1] // 2)))
        elif len(shape) == 2:
            k = "f32" if k == "f32" else "f16"
            qmap[n] = k
            shapes[n + ".qdata"] = (np.float32 if k == "f32" else np.float16, shape)
        else:
            shapes[n] = (np.float32, shape)

    cache: dict = {}
    done = [0]

    def get(name: str):
        if name.endswith((".qscales", ".qdata")):
            base = name.rsplit(".", 1)[0]
            if base not in cache:
                cache.clear()  # one quantized tensor in memory at a time
                cache[base] = as_qtensor(ckpt.get(base), qmap[base])
                done[0] += 1
                if progress:
                    progress(done[0], len(qmap))
            qt = cache[base]
            return qt.scales if name.endswith(".qscales") else qt.data
        return ckpt.get(name)

    write_safetensors(dst_dir / "model.llmos.safetensors", shapes, get,
                      metadata={"llmos.quant": json.dumps(qmap), "llmos.format": "1"})
    with open(dst_dir / "config.json", "w") as f:
        json.dump({**json.loads((src_dir / "config.json").read_text())}, f, indent=2)
    for extra in ("tokenizer.json", "tokenizer_config.json", "generation_config.json",
                  "special_tokens_map.json"):
        if (src_dir / extra).exists():
            shutil.copy(src_dir / extra, dst_dir / extra)
    return dst_dir


def save_random_model(cfg: ModelConfig, out_dir: str | Path, seed: int = 0) -> Path:
    """Write a randomly initialized model in Hugging Face layout (for demos/tests)."""
    from .model import RandomSource
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    src = RandomSource(cfg, seed)
    shapes = {n: (np.float16 if len(s) == 2 else np.float32, s) for n, s in src.shapes.items()}
    write_safetensors(out_dir / "model.safetensors", shapes, src.get)
    with open(out_dir / "config.json", "w") as f:
        json.dump(cfg.to_hf_dict(), f, indent=2)
    return out_dir
