"""The scheduler: decide how a model should run on this machine.

Inputs:  the model architecture + detected hardware + user preferences.
Outputs: weight format per device, how many layers go to the GPU, thread
         count, KV-cache size, memory policy, and a speed estimate.

The core physics: generating one token reads every weight once, so

    seconds/token ≈ Σ_devices (bytes of weights on device) / (device bandwidth)

Everything here is about shrinking the numerator (quantization) and moving
bytes to the device with the biggest denominator (GPU offload).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .config import ModelConfig
from .hardware import GiB, GPUInfo, Hardware
from .quant import BYTES_PER_WEIGHT, table_kind

RAM_RESERVE = int(0.75 * GiB)    # OS + Python + activations
VRAM_RESERVE = int(0.6 * GiB)    # CUDA context + workspace
DISK_BW_GBS = 1.5                # typical NVMe for page-cache misses
KV_BYTES = 2                     # f16 KV cache
# Fraction of measured memory bandwidth the CPU kernels reach end-to-end,
# calibrated with `llmos bench --preset bench-1b` on a 4-core AVX2/VNNI Xeon.
# q4 is partly compute-bound (nibble unpacking), so it reaches less.
CPU_EFFICIENCY = {"f32": 0.8, "f16": 0.6, "q8": 0.5, "q4": 0.3}
GPU_EFFICIENCY = {"f16": 0.7, "f32": 0.7, "q8": 0.35, "q4": 0.3}
LAYER_OVERHEAD_S = {"cpu": 2.5e-4, "gpu": 3e-4}  # per-layer fixed cost (dispatch, glue)
TARGET_TOK_S = 5.0               # "interactive" threshold used by prefer=balanced


@dataclass
class Plan:
    cpu_quant: str
    gpu_quant: str | None
    n_layers: int
    n_gpu_layers: int
    gpu: GPUInfo | None
    threads: int
    ctx: int
    kv_bytes: int
    ram_bytes: int
    vram_bytes: int
    streaming: bool
    est_decode_tok_s: float
    notes: list[str] = field(default_factory=list)

    @property
    def n_cpu_layers(self) -> int:
        return self.n_layers - self.n_gpu_layers

    @property
    def mmap_advice(self) -> str:
        return "random" if self.streaming else "willneed"

    def describe(self) -> str:
        gpu = (f"{self.n_gpu_layers}/{self.n_layers} layers on {self.gpu.name} "
               f"({self.gpu_quant})" if self.n_gpu_layers else "none (CPU only)")
        lines = [
            f"CPU layers   : {self.n_cpu_layers}/{self.n_layers} as {self.cpu_quant}, "
            f"{self.threads} threads",
            f"GPU offload  : {gpu}",
            f"Context      : {self.ctx} tokens (KV cache {self.kv_bytes / GiB:.2f} GiB, f16)",
            f"Memory       : {self.ram_bytes / GiB:.2f} GiB RAM"
            + (f", {self.vram_bytes / GiB:.2f} GiB VRAM" if self.vram_bytes else "")
            + (" [streaming from disk]" if self.streaming else ""),
            f"Est. decode  : {_fmt_speed(self.est_decode_tok_s)} (upper-bound estimate)",
        ]
        lines += [f"Note         : {n}" for n in self.notes]
        return "\n".join(lines)


def _fmt_speed(tok_s: float) -> str:
    if tok_s >= 1:
        return f"~{tok_s:.1f} tokens/s"
    return f"~{tok_s:.2f} tokens/s (~{1 / tok_s:.0f} s per token)"


def _layer_bytes(cfg: ModelConfig, kind: str, active: bool = False) -> float:
    """Bytes a layer occupies, or (active=True) bytes one token reads from it.
    They differ for Mixture-of-Experts layers, where a token uses k of n experts."""
    params = cfg.layer_active_params() if active else cfg.layer_matrix_params()
    return params * BYTES_PER_WEIGHT[kind] + 2 * cfg.hidden_size * 4


def _head_bytes(cfg: ModelConfig, kind: str) -> float:
    return cfg.embed_params() * BYTES_PER_WEIGHT[table_kind(kind)]


def _pick_gpu(hw: Hardware, index: int | None) -> GPUInfo | None:
    gpus = hw.usable_gpus
    if index is not None:
        gpus = [g for g in gpus if g.index == index]
    return max(gpus, key=lambda g: g.vram_free, default=None)


def make_plan(cfg: ModelConfig, hw: Hardware, *, ctx: int = 2048, prefer: str = "balanced",
              quant: str | None = None, gpu_quant: str | None = None,
              gpu_layers: int | None = None, gpu_index: int | None = None,
              threads: int | None = None, use_gpu: bool = True) -> Plan:
    if prefer not in ("speed", "balanced", "quality"):
        raise ValueError("prefer must be speed, balanced or quality")
    notes: list[str] = []
    L = cfg.num_hidden_layers
    ctx = max(16, min(ctx, cfg.max_position_embeddings))
    kv_layer = cfg.kv_dim * 2 * KV_BYTES * ctx
    ram_budget = max(0, hw.cpu.ram_available - RAM_RESERVE)

    # ---- GPU: put as many layers (+ the LM head) on the fastest device as fit.
    gpu = _pick_gpu(hw, gpu_index) if use_gpu else None
    ngl, gk, vram = 0, None, 0
    if gpu is not None and gpu_layers != 0:
        budget = gpu.vram_free * 0.95 - VRAM_RESERVE
        candidates = [gpu_quant] if gpu_quant else ["f16", "q8", "q4"]
        for k in candidates:
            per = _layer_bytes(cfg, k) + kv_layer
            fit = int((budget - _head_bytes(cfg, k)) // per) if budget > _head_bytes(cfg, k) else 0
            fit = max(0, min(L, fit))
            if fit == L or k == candidates[-1]:
                ngl, gk = fit, k
                break
        if gpu_layers is not None:
            if gpu_layers > ngl:
                notes.append(f"requested {gpu_layers} GPU layers but only ~{ngl} fit; "
                             "using the request anyway (may run out of VRAM)")
            ngl = min(L, gpu_layers)
        if ngl:
            vram = int(ngl * (_layer_bytes(cfg, gk) + kv_layer) + _head_bytes(cfg, gk))
        else:
            gk = None
            notes.append(f"{gpu.name}: not enough free VRAM for even one layer + LM head")
    elif any(not g.usable for g in hw.gpus):
        notes.append("a GPU was found but PyTorch with GPU support is not installed; "
                     "running on CPU")

    n_cpu = L - ngl

    def cpu_bytes(k: str) -> float:
        b = n_cpu * (_layer_bytes(cfg, k) + kv_layer) + _head_bytes(cfg, k)  # embedding
        if ngl == 0 and not cfg.tie_word_embeddings:
            b += _head_bytes(cfg, k)  # separate LM head on CPU
        return b

    def decode_time(k: str, streaming: bool) -> float:
        cpu_bw = (hw.cpu.bandwidth_gbs or 20.0) * 1e9 * CPU_EFFICIENCY[k]
        read_cpu = n_cpu * _layer_bytes(cfg, k, active=True) + (
            _head_bytes(cfg, k) if ngl == 0 else 0)
        t = read_cpu / cpu_bw + n_cpu * LAYER_OVERHEAD_S["cpu"]
        if streaming:
            if cfg.is_moe:
                # A token reads only its experts; the page cache keeps most of the
                # model resident, so only the non-resident share of *those* bytes
                # comes from disk (assumes uniform expert use; real routing is
                # skewed toward hot experts, which helps further).
                miss = max(0.0, 1.0 - ram_budget / cpu_bytes(k))
                t += read_cpu * miss / (DISK_BW_GBS * 1e9)
            else:  # a dense model streams everything that does not fit, every token
                t += max(0.0, cpu_bytes(k) - ram_budget) / (DISK_BW_GBS * 1e9)
        if ngl:
            gpu_bw = gpu.bandwidth_gbs * 1e9 * GPU_EFFICIENCY[gk]
            t += (ngl * _layer_bytes(cfg, gk, active=True) + _head_bytes(cfg, gk)) / gpu_bw
            t += ngl * LAYER_OVERHEAD_S["gpu"]
        return t

    # ---- CPU: choose the weight format.
    if quant:
        order = [quant]
    elif n_cpu == 0:
        order = ["f16", "q8"] if prefer == "quality" else ["q8"]  # only the embedding table
    else:
        order = {"quality": ["f16", "q8", "q4"], "balanced": ["q8", "q4"],
                 "speed": ["q4"]}[prefer]
    ck, streaming = order[-1], False
    for k in order:
        fits = cpu_bytes(k) <= ram_budget
        fast_enough = prefer != "balanced" or 1.0 / decode_time(k, False) >= TARGET_TOK_S
        if fits and (fast_enough or k == order[-1]):
            ck = k
            break
    else:
        ck = order[-1]
    if cpu_bytes(ck) > ram_budget:
        if not quant and ck != "q4":
            ck = "q4"
        streaming = cpu_bytes(ck) > ram_budget
        if streaming:
            if cfg.is_moe:
                notes.append(
                    f"MoE model needs {cpu_bytes(ck) / GiB:.1f} GiB, {ram_budget / GiB:.1f} GiB "
                    "free: experts are memory-mapped and the OS keeps the most-used ones "
                    "in RAM; each token reads only its experts, so streaming stays usable. "
                    "Pre-convert with `llmos convert` so experts load straight from disk")
            else:
                notes.append(
                    f"model needs {cpu_bytes(ck) / GiB:.1f} GiB but only {ram_budget / GiB:.1f} GiB "
                    "RAM is free: weights will be memory-mapped and streamed from disk "
                    "(works, but slow; more RAM or a GPU is the real fix)")

    if threads is None:
        threads = max(1, hw.cpu.physical_cores)

    if cfg.rope_scaling and cfg.rope_scaling.get("rope_type", cfg.rope_scaling.get("type")) \
            not in (None, "llama3", "default"):
        notes.append(f"rope_scaling {cfg.rope_scaling} is not implemented; "
                     "long-context quality may degrade")

    return Plan(cpu_quant=ck, gpu_quant=gk, n_layers=L, n_gpu_layers=ngl,
                gpu=gpu if ngl else None, threads=threads, ctx=ctx,
                kv_bytes=int(kv_layer * L), ram_bytes=int(min(cpu_bytes(ck), ram_budget)
                                                          if streaming else cpu_bytes(ck)),
                vram_bytes=vram, streaming=streaming,
                est_decode_tok_s=1.0 / decode_time(ck, streaming), notes=notes)
