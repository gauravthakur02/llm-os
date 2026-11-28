"""Model architecture description (Llama-family decoder-only transformers).

Supported: Llama 1/2/3.x, Mistral, Qwen2/2.5 and other checkpoints that use the
same layout (RMSNorm, RoPE, grouped-query attention, SwiGLU MLP).
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

SUPPORTED_ARCHS = {"LlamaForCausalLM", "MistralForCausalLM", "Qwen2ForCausalLM"}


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
    bos_token_id: int | None = None
    eos_token_id: list[int] = field(default_factory=list)
    architecture: str = "LlamaForCausalLM"

    def __post_init__(self):
        if not self.head_dim:
            self.head_dim = self.hidden_size // self.num_attention_heads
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

    def layer_matrix_params(self) -> int:
        h, i = self.hidden_size, self.intermediate_size
        return h * self.q_dim + 2 * h * self.kv_dim + self.q_dim * h + 3 * h * i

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
    # Synthetic sizes for benchmarks and tests.
    "test-tiny": _p(vocab_size=512, hidden_size=128, intermediate_size=352, num_hidden_layers=2,
                    num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=512),
    "bench-100m": _p(vocab_size=32000, hidden_size=768, intermediate_size=2048,
                     num_hidden_layers=12, num_attention_heads=12, num_key_value_heads=4,
                     max_position_embeddings=2048),
    "bench-1b": _p(vocab_size=32000, hidden_size=2048, intermediate_size=5632,
                   num_hidden_layers=16, num_attention_heads=32, num_key_value_heads=4,
                   max_position_embeddings=2048),
}
