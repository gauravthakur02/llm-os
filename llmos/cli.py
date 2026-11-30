"""llmos command line.

  llmos info [--measure]                 what hardware do I have?
  llmos plan MODEL_DIR | --preset NAME   how would a model run here?
  llmos run MODEL_DIR -p "prompt"        generate text
  llmos chat MODEL_DIR                   interactive loop
  llmos convert SRC DST --quant q4       pre-quantize a checkpoint
  llmos bench [--preset bench-100m]      measure tokens/s per weight format
  llmos make-test-model DIR              write a small random model for demos
"""

from __future__ import annotations

import argparse
import os
import sys
import time


def _plan_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("planning")
    g.add_argument("--ctx", type=int, default=2048, help="context length (tokens)")
    g.add_argument("--prefer", choices=["speed", "balanced", "quality"], default="balanced")
    g.add_argument("--quant", choices=["f32", "f16", "q8", "q4"], help="force CPU weight format")
    g.add_argument("--gpu-quant", choices=["f16", "q8", "q4"], help="force GPU weight format")
    g.add_argument("--gpu-layers", type=int, help="layers to offload (0 = CPU only)")
    g.add_argument("--gpu", type=int, dest="gpu_index", help="GPU index to use")
    g.add_argument("--threads", type=int, help="CPU threads (default: physical cores)")


def _plan_kw(a) -> dict:
    return dict(ctx=a.ctx, prefer=a.prefer, quant=a.quant, gpu_quant=a.gpu_quant,
                gpu_layers=a.gpu_layers, gpu_index=a.gpu_index, threads=a.threads)


def _progress(label: str):
    def cb(i: int, n: int) -> None:
        sys.stderr.write(f"\r{label} {i}/{n}")
        if i == n:
            sys.stderr.write("\n")
        sys.stderr.flush()
    return cb if sys.stderr.isatty() else None


def cmd_info(a) -> None:
    from . import hardware, kernels
    hw = hardware.detect(measure=a.measure)
    print(hardware.describe(hw))
    print(f"Kernels   : {kernels.status()}")


def cmd_plan(a) -> None:
    from . import hardware
    from .config import PRESETS, ModelConfig
    from .planner import make_plan
    if a.preset:
        cfg = PRESETS[a.preset]
    elif a.model:
        cfg = ModelConfig.load(a.model)
    else:
        sys.exit("give a model directory or --preset")
    hw = hardware.detect(measure=a.measure)
    kw = _plan_kw(a)
    if a.model and not a.preset:
        from .engine import with_checkpoint_quant
        kw = with_checkpoint_quant(a.model, kw)
    moe = (f", MoE: {cfg.num_experts_per_tok} of {cfg.num_experts} experts, "
           f"{cfg.active_params() / 1e9:.2f}B active per token" if cfg.is_moe else "")
    print(f"Model        : {a.preset or a.model} ({cfg.total_params() / 1e9:.2f}B params, "
          f"{cfg.num_hidden_layers} layers{moe})")
    print(make_plan(cfg, hw, **kw).describe())


def _load(a):
    from .engine import Engine
    t = time.perf_counter()
    eng = Engine.load(a.model, progress=_progress("loading layers"), mlock=a.mlock,
                      **_plan_kw(a))
    print(eng.plan.describe(), file=sys.stderr)
    print(f"Loaded in {time.perf_counter() - t:.1f}s\n", file=sys.stderr)
    return eng


def _sampling(a):
    from .sampler import SamplingParams
    return SamplingParams(temperature=a.temp, top_k=a.top_k, top_p=a.top_p,
                          repetition_penalty=a.repeat_penalty, seed=a.seed)


def _stats(r) -> str:
    spec = ""
    if r.spec is not None:
        spec = (f" | speculative: {r.spec.acceptance:.0%} of drafts accepted, "
                f"{len(r.tokens) / max(1, r.spec.passes):.2f} tokens/pass")
    return (f"[{r.prompt_tokens} prompt tokens @ {r.prefill_tok_s:.1f} tok/s | "
            f"{len(r.tokens)} generated @ {r.decode_tok_s:.1f} tok/s{spec} | "
            f"stop: {r.stop_reason}]")


def _drafter(a, eng):
    if not a.draft:
        return None
    from .engine import make_drafter
    return make_drafter(eng, a.draft, _sampling(a), k=a.draft_k, draft_model=a.draft_model,
                        use_gpu=False if a.gpu_layers == 0 else True)


def cmd_run(a) -> None:
    eng = _load(a)
    drafter = _drafter(a, eng)
    prompt = a.prompt if a.prompt is not None else sys.stdin.read()
    r = eng.generate(prompt, a.max_tokens, _sampling(a), drafter=drafter,
                     on_text=lambda s: (sys.stdout.write(s), sys.stdout.flush()))
    print("\n" + _stats(r), file=sys.stderr)


def cmd_chat(a) -> None:
    eng = _load(a)
    drafter = _drafter(a, eng)
    transcript = ""
    print("Type a message (Ctrl-D to quit).", file=sys.stderr)
    while True:
        try:
            msg = input("> ")
        except EOFError:
            print()
            return
        transcript += f"User: {msg}\nAssistant:"
        r = eng.generate(transcript, a.max_tokens, _sampling(a), drafter=drafter,
                         on_text=lambda s: (sys.stdout.write(s), sys.stdout.flush()))
        transcript += r.text + "\n"
        print("\n" + _stats(r), file=sys.stderr)


def cmd_convert(a) -> None:
    from .engine import convert
    t = time.perf_counter()
    out = convert(a.src, a.dst, a.quant, progress=_progress("quantizing"))
    size = sum(f.stat().st_size for f in out.glob("*.safetensors"))
    print(f"wrote {out} ({size / 1024**3:.2f} GiB) in {time.perf_counter() - t:.1f}s")


def cmd_bench(a) -> None:
    from . import hardware, kernels
    from .config import PRESETS
    from .engine import Engine
    from .model import RandomSource
    from .planner import make_plan
    cfg = PRESETS[a.preset]
    hw = hardware.detect(measure=True)
    print(f"{a.preset}: {cfg.total_params() / 1e6:.0f}M params | {hw.cpu.name} | "
          f"{hw.cpu.bandwidth_gbs:.0f} GB/s measured | kernels: {kernels.status()}")
    print(f"{'format':<7}{'read/tok':>10}{'prefill tok/s':>15}{'decode tok/s':>14}"
          f"{'GB/s eff.':>11}")
    for q in a.formats.split(","):
        plan = make_plan(cfg, hw, ctx=a.prompt + a.tokens + 8, quant=q,
                         threads=a.threads, use_gpu=not a.cpu_only)
        eng = Engine.from_source(cfg, RandomSource(cfg), plan)
        eng.generate(list(range(1, 9)), 4, ignore_eos=True)  # warm-up
        r = eng.generate(list(range(1, a.prompt + 1)), a.tokens, ignore_eos=True)
        sb = eng.model.streamed_bytes()
        print(f"{q:<7}{sb / 1e6:>8.0f}MB{r.prefill_tok_s:>15.1f}{r.decode_tok_s:>14.1f}"
              f"{sb * r.decode_tok_s / 1e9:>11.1f}")
        del eng


def cmd_make_test_model(a) -> None:
    from .config import PRESETS
    from .engine import save_random_model
    out = save_random_model(PRESETS[a.preset], a.dir, seed=a.seed)
    print(f"wrote random {a.preset} model to {out}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="llmos", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("info", help="show detected hardware")
    p.add_argument("--measure", action="store_true", help="benchmark memory bandwidth")
    p.set_defaults(fn=cmd_info)

    p = sub.add_parser("plan", help="show how a model would be run on this machine")
    p.add_argument("model", nargs="?")
    p.add_argument("--preset", help="plan a known architecture, e.g. llama-3.1-70b")
    p.add_argument("--measure", action="store_true")
    _plan_args(p)
    p.set_defaults(fn=cmd_plan)

    for name, fn in (("run", cmd_run), ("chat", cmd_chat)):
        p = sub.add_parser(name, help="generate text" if name == "run" else "interactive chat")
        p.add_argument("model")
        if name == "run":
            p.add_argument("-p", "--prompt", help="prompt (default: read stdin)")
        p.add_argument("-n", "--max-tokens", type=int, default=256)
        p.add_argument("--temp", type=float, default=0.7)
        p.add_argument("--top-k", type=int, default=40)
        p.add_argument("--top-p", type=float, default=0.95)
        p.add_argument("--repeat-penalty", type=float, default=1.1)
        p.add_argument("--seed", type=int)
        p.add_argument("--mlock", action="store_true", help="pin weights in RAM")
        g = p.add_argument_group("speculative decoding (same output, fewer passes)")
        g.add_argument("--draft", choices=["ngram", "layers", "model", "hybrid"],
                       help="ngram: prompt lookup; layers: self-speculation; "
                            "model: small model of the same family; "
                            "hybrid: prompt lookup, falling back to the draft model")
        g.add_argument("--draft-model", help="draft model path for --draft model/hybrid")
        g.add_argument("--draft-k", type=int, help="initial tokens drafted per step")
        _plan_args(p)
        p.set_defaults(fn=fn)

    p = sub.add_parser("convert", help="pre-quantize a Hugging Face checkpoint")
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--quant", choices=["f32", "f16", "q8", "q4"], default="q4")
    p.set_defaults(fn=cmd_convert)

    p = sub.add_parser("bench", help="benchmark weight formats on a synthetic model")
    p.add_argument("--preset", default="bench-100m")
    p.add_argument("--formats", default="f32,f16,q8,q4")
    p.add_argument("--prompt", type=int, default=64)
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument("--threads", type=int)
    p.add_argument("--cpu-only", action="store_true")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("make-test-model", help="write a random model (HF layout)")
    p.add_argument("dir")
    p.add_argument("--preset", default="test-tiny")
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(fn=cmd_make_test_model)

    a = ap.parse_args(argv)
    threads = getattr(a, "threads", None)
    if threads is None and "OMP_NUM_THREADS" not in os.environ:
        from .hardware import _detect_cpu  # cheap: no numpy
        threads = _detect_cpu().physical_cores
    if threads and "OMP_NUM_THREADS" not in os.environ:
        from .system import set_thread_env
        set_thread_env(threads)
    a.fn(a)


if __name__ == "__main__":
    main()
