"""Model architecture description (Llama-family decoder-only transformers).

Dense: Llama 1/2/3.x, Mistral, Qwen2/2.5, Qwen3 (RMSNorm, RoPE, grouped-query
attention, SwiGLU MLP; Qwen3 adds per-head q/k norm).
Mixture-of-Experts: OLMoE, Qwen3-MoE, Mixtral. Each layer's MLP is replaced by
``num_experts`` SwiGLU experts, of which a router picks ``num_experts_per_tok``
per token. Memory scales with *total* parameters, decode speed with *active*.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPORTED_ARCHS = {"LlamaForCausalLM", "MistralForCausalLM", "Qwen2ForCausalLM",
                   "Qwen3ForCausalLM", "OlmoeForCausalLM", "Qwen3MoeForCausalLM",
                   "MixtralForCausalLM"}
QK_NORM = {"OlmoeForCausalLM": "full", "Qwen3ForCausalLM": "head", "Qwen3MoeForCausalLM": "head"}


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int = 0
    rms_norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    rope_scaling: dict | None = None
    max_position_embeddings: int = 4096
    tie_word_embeddings: bool = False
    attention_bias: bool = False
    qk_norm: str = "none"          # "none" | "full" (OLMoE) | "head" (Qwen3)
    clip_qkv: float | None = None
    num_experts: int = 0           # 0 = dense MLP
    num_experts_per_tok: int = 0
    norm_topk_prob: bool = False   # renormalize the chosen experts' weights
    moe_intermediate_size: int = 0
    bos_token_id: int | None = None
    eos_token_id: list[int] = field(default_factory=list)
    architecture: str = "LlamaForCausalLM"

    def __post_init__(self):
        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_attention_heads
        if self.num_experts and not self.moe_intermediate_size:
            self.moe_intermediate_size = self.intermediate_size
        if isinstance(self.eos_token_id, int):
            self.eos_token_id = [self.eos_token_id]
        self.eos_token_id = list(self.eos_token_id or [])

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        arch = (d.get("architectures") or [d.get("architecture", "LlamaForCausalLM")])[0]
        if arch not in SUPPORTED_ARCHS:
            raise ValueError(f"architecture {arch!r} is not supported yet "
                             f"(supported: {', '.join(sorted(SUPPORTED_ARCHS))})")
        heads = d["num_attention_heads"]
        if arch == "Qwen3MoeForCausalLM" and (d.get("mlp_only_layers")
                                              or d.get("decoder_sparse_step", 1) != 1):
            raise ValueError("Qwen3-MoE with dense layers mixed in is not supported yet")
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=heads,
            num_key_value_heads=d.get("num_key_value_heads") or heads,
            head_dim=d.get("head_dim") or 0,
            rms_norm_eps=d.get("rms_norm_eps", 1e-5),
            rope_theta=d.get("rope_theta", 10000.0),
            rope_scaling=d.get("rope_scaling"),
            max_position_embeddings=d.get("max_position_embeddings", 4096),
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            attention_bias=d.get("attention_bias", arch == "Qwen2ForCausalLM"),
            qk_norm=QK_NORM.get(arch, "none"),
            clip_qkv=d.get("clip_qkv"),
            num_experts=d.get("num_experts") or d.get("num_local_experts") or 0,
            num_experts_per_tok=d.get("num_experts_per_tok") or 0,
            norm_topk_prob=(True if arch == "MixtralForCausalLM"
                            else bool(d.get("norm_topk_prob", False))),
            moe_intermediate_size=d.get("moe_intermediate_size") or 0,
            bos_token_id=d.get("bos_token_id"),
            eos_token_id=d.get("eos_token_id") or [],
            architecture=arch,
        )

    @classmethod
    def load(cls, model_dir: str | Path) -> "ModelConfig":
        with open(Path(model_dir) / "config.json") as f:
            return cls.from_dict(json.load(f))

    def to_hf_dict(self) -> dict:
        d = asdict(self)
        d["architectures"] = [d.pop("architecture")]
        return d

    # --- sizes ---------------------------------------------------------------

    @property
    def q_dim(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_dim(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0

    def attn_params(self) -> int:
        h = self.hidden_size
        return h * self.q_dim + 2 * h * self.kv_dim + self.q_dim * h

    def expert_params(self) -> int:
        return 3 * self.hidden_size * self.moe_intermediate_size

    def layer_matrix_params(self) -> int:
        """All matrix parameters of one layer (what must be stored)."""
        if self.is_moe:
            return (self.attn_params() + self.num_experts * self.expert_params()
                    + self.num_experts * self.hidden_size)
        return self.attn_params() + 3 * self.hidden_size * self.intermediate_size

    def layer_active_params(self) -> int:
        """Matrix parameters one token actually reads (what sets decode speed)."""
        if self.is_moe:
            return (self.attn_params() + self.num_experts_per_tok * self.expert_params()
                    + self.num_experts * self.hidden_size)
        return self.layer_matrix_params()

    def active_params(self) -> int:
        head = 0 if self.tie_word_embeddings else self.embed_params()
        return head + self.num_hidden_layers * self.layer_active_params()

    def embed_params(self) -> int:
        return self.vocab_size * self.hidden_size

    def total_params(self) -> int:
        head = 0 if self.tie_word_embeddings else self.embed_params()
        return self.embed_params() + head + self.num_hidden_layers * self.layer_matrix_params()

    def kv_bytes_per_token(self, kv_bytes: int = 2) -> int:
        return 2 * self.num_hidden_layers * self.kv_dim * kv_bytes


def _p(**kw) -> ModelConfig:
    return ModelConfig(**kw)


# Published architectures, for "what would happen if I ran X here?" planning.
PRESETS: dict[str, ModelConfig] = {
    "qwen2.5-0.5b": _p(vocab_size=151936, hidden_size=896, intermediate_size=4864,
                       num_hidden_layers=24, num_attention_heads=14, num_key_value_heads=2,
                       tie_word_embeddings=True, attention_bias=True, rope_theta=1e6,
                       max_position_embeddings=32768, architecture="Qwen2ForCausalLM"),
    "llama-3.2-1b": _p(vocab_size=128256, hidden_size=2048, intermediate_size=8192,
                       num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=8,
                       tie_word_embeddings=True, rope_theta=5e5, max_position_embeddings=131072),
    "llama-3.2-3b": _p(vocab_size=128256, hidden_size=3072, intermediate_size=8192,
                       num_hidden_layers=28, num_attention_heads=24, num_key_value_heads=8,
                       tie_word_embeddings=True, rope_theta=5e5, max_position_embeddings=131072),
    "mistral-7b": _p(vocab_size=32768, hidden_size=4096, intermediate_size=14336,
                     num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
                     rope_theta=1e6, max_position_embeddings=32768,
                     architecture="MistralForCausalLM"),
    "qwen2.5-7b": _p(vocab_size=152064, hidden_size=3584, intermediate_size=18944,
                     num_hidden_layers=28, num_attention_heads=28, num_key_value_heads=4,
                     attention_bias=True, rope_theta=1e6, max_position_embeddings=32768,
                     architecture="Qwen2ForCausalLM"),
    "llama-3.1-8b": _p(vocab_size=128256, hidden_size=4096, intermediate_size=14336,
                       num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
                       rope_theta=5e5, max_position_embeddings=131072),
    "llama-3.1-70b": _p(vocab_size=128256, hidden_size=8192, intermediate_size=28672,
                        num_hidden_layers=80, num_attention_heads=64, num_key_value_heads=8,
                        rope_theta=5e5, max_position_embeddings=131072),
    "qwen2.5-72b": _p(vocab_size=152064, hidden_size=8192, intermediate_size=29568,
                      num_hidden_layers=80, num_attention_heads=64, num_key_value_heads=8,
                      attention_bias=True, rope_theta=1e6, max_position_embeddings=32768,
                      architecture="Qwen2ForCausalLM"),
    "llama-3.1-405b": _p(vocab_size=128256, hidden_size=16384, intermediate_size=53248,
                         num_hidden_layers=126, num_attention_heads=128, num_key_value_heads=8,
                         rope_theta=5e5, max_position_embeddings=131072),
    "olmoe-1b-7b": _p(vocab_size=50304, hidden_size=2048, intermediate_size=1024,
                      num_hidden_layers=16, num_attention_heads=16, num_key_value_heads=16,
                      qk_norm="full", num_experts=64, num_experts_per_tok=8,
                      max_position_embeddings=4096, architecture="OlmoeForCausalLM"),
    "mixtral-8x7b": _p(vocab_size=32000, hidden_size=4096, intermediate_size=14336,
                       num_hidden_layers=32, num_attention_heads=32, num_key_value_heads=8,
                       num_experts=8, num_experts_per_tok=2, norm_topk_prob=True,
                       rope_theta=1e6, max_position_embeddings=32768,
                       architecture="MixtralForCausalLM"),
    "qwen3-30b-a3b": _p(vocab_size=151936, hidden_size=2048, intermediate_size=6144,
                        num_hidden_layers=48, num_attention_heads=32, num_key_value_heads=4,
                        head_dim=128, qk_norm="head", num_experts=128, num_experts_per_tok=8,
                        norm_topk_prob=True, moe_intermediate_size=768, rope_theta=1e6,
                        rms_norm_eps=1e-6, max_position_embeddings=40960,
                        architecture="Qwen3MoeForCausalLM"),
    "qwen3-235b-a22b": _p(vocab_size=151936, hidden_size=4096, intermediate_size=12288,
                          num_hidden_layers=94, num_attention_heads=64, num_key_value_heads=4,
                          head_dim=128, qk_norm="head", num_experts=128, num_experts_per_tok=8,
                          norm_topk_prob=True, moe_intermediate_size=1536, rope_theta=1e6,
                          rms_norm_eps=1e-6, max_position_embeddings=40960,
                          architecture="Qwen3MoeForCausalLM"),
    # Synthetic sizes for benchmarks and tests.
    "test-tiny": _p(vocab_size=512, hidden_size=128, intermediate_size=352, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512),
    "test-moe": _p(vocab_size=512, hidden_size=128, intermediate_size=96, num_hidden_layers=2,
                   num_attention_heads=4, num_key_value_heads=2, qk_norm="full",
                   num_experts=8, num_experts_per_tok=2, max_position_embeddings=512,
                   architecture="OlmoeForCausalLM"),
    "bench-100m": _p(vocab_size=32000, hidden_size=768, intermediate_size=2048,
                     num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=4,
                     max_position_embeddings=2048),
    "bench-1b": _p(vocab_size=32000, hidden_size=2048, intermediate_size=5632,
                   num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=4,
                   max_position_embeddings=2048),
}
