from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class SamplingParams:
    temperature: float = 0.7
    top_k: int = 40
    top_p: float = 0.95
    repetition_penalty: float = 1.1
    seed: int | None = None


class Sampler:
    def __init__(self, params: SamplingParams):
        self.p = params
        self.rng = np.random.default_rng(params.seed)

    def distribution(self, logits: np.ndarray, history: list[int]) -> np.ndarray:
        """The exact distribution this sampler draws from (dense, float64).

        Speculative decoding needs it explicitly to accept or reject drafts
        without changing the output distribution. Greedy is a one-hot."""
        p = self.p
        logits = np.array(logits, dtype=np.float64).reshape(-1)
        if p.repetition_penalty != 1.0 and history:
            ids = np.unique(np.asarray(history[-256:]))
            ids = ids[ids < logits.size]
            v = logits[ids]
            logits[ids] = np.where(v > 0, v / p.repetition_penalty, v * p.repetition_penalty)
        out = np.zeros(logits.size, dtype=np.float64)
        if p.temperature <= 0:
            out[int(np.argmax(logits))] = 1.0
            return out
        logits /= p.temperature
        k = min(p.top_k, logits.size) if p.top_k > 0 else logits.size
        idx = np.argpartition(-logits, k - 1)[:k]
        idx = idx[np.argsort(-logits[idx])]
        probs = np.exp(logits[idx] - logits[idx[0]])
        probs /= probs.sum()
        if p.top_p < 1.0:
            cut = int(np.searchsorted(np.cumsum(probs), p.top_p)) + 1
            idx, probs = idx[:cut], probs[:cut] / probs[:cut].sum()
        out[idx] = probs
        return out

    def sample(self, probs: np.ndarray) -> int:
        c = np.cumsum(probs)
        i = int(np.searchsorted(c, self.rng.random() * c[-1], side="right"))
        return min(i, probs.size - 1)

    def __call__(self, logits: np.ndarray, history: list[int]) -> int:
        return self.sample(self.distribution(logits, history))
