"""Speculative decoding: generate several tokens per pass over the weights.

On a CPU, decoding one token streams every weight from RAM while the cores
mostly wait. Checking k guessed tokens in one batched pass costs only a little
more than checking one (the weights are read once), so every accepted guess
is nearly free.

    1. a cheap *drafter* proposes k tokens
    2. the model scores [pending, d1..dk] in one forward pass
    3. draft i is accepted with probability min(1, p(d_i) / q(d_i)); on the first
       rejection we sample from the normalized residual max(p - q, 0) and stop
    4. the KV cache rolls back past the rejected drafts

Step 3 is the speculative-sampling rule (Leviathan et al. 2023; Chen et al.
2023): the output has exactly the distribution of ordinary decoding, so speed
is gained with no change in quality. With greedy decoding it reduces to
"accept while the draft equals the argmax".
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .backends.numpy_backend import KERNEL_MAX_T
from .sampler import Sampler, SamplingParams
from .tokenizer import StreamDecoder


@dataclass
class SpecStats:
    passes: int = 0          # forward passes of the target model during decode
    proposed: int = 0
    accepted: int = 0
    draft_s: float = 0.0     # time spent drafting

    @property
    def acceptance(self) -> float:
        return self.accepted / self.proposed if self.proposed else 0.0


class Drafter:
    """Proposes up to k next tokens. ``q`` gives the distribution each draft was
    sampled from (None = deterministic proposals, i.e. one-hot q)."""

    def __init__(self, k: int = 4, adaptive: bool = True, k_max: int = 7):
        self.k, self.k_max, self.adaptive = k, k_max, adaptive

    def propose(self, history: list[int], k: int) -> tuple[list[int], list[np.ndarray] | None]:
        raise NotImplementedError

    def feedback(self, proposed: int, accepted: int) -> None:
        """Grow k after full acceptance, shrink it after early rejections."""
        if not self.adaptive or proposed == 0:
            return
        if accepted == proposed:
            self.k = min(self.k_max, self.k + 1)
        elif accepted < proposed // 2:
            self.k = max(1, self.k - 1)

    def reset(self) -> None:
        pass


class NgramDrafter(Drafter):
    """Prompt lookup: if the last n tokens occurred earlier in the context,
    propose what followed them. Free to compute; strong whenever output copies
    from input (summaries, edits, code, RAG, repeated names and phrases)."""

    def __init__(self, k: int = 6, n_max: int = 4, n_min: int = 2, backoff_max: int = 16, **kw):
        super().__init__(k=k, **kw)
        self.n_max, self.n_min = n_max, n_min
        self.backoff_max = backoff_max
        self._wait = self._backoff = 0

    def reset(self):
        self._wait = self._backoff = 0

    def feedback(self, proposed, accepted):
        """Back off exponentially after wholly rejected drafts. A failed draft is
        not free: verification reads extra weights (and, in MoE models, the extra
        experts the draft tokens route to), so on free-form text it pays to stop
        guessing until the context starts repeating again."""
        super().feedback(proposed, accepted)
        if proposed and accepted == 0:
            self._backoff = min(self.backoff_max, max(1, 2 * self._backoff))
            self._wait = self._backoff
        elif accepted:
            self._backoff = 0

    def propose(self, history, k):
        if self._wait > 0:
            self._wait -= 1
            return [], None
        return self._lookup(history, k)

    def _lookup(self, history, k):
        h = np.asarray(history, dtype=np.int64)
        L = len(h)
        for n in range(min(self.n_max, L - 1), self.n_min - 1, -1):
            pat = h[L - n:]
            # candidate start positions of earlier occurrences (most recent first)
            cand = np.nonzero(h[:L - n] == pat[0])[0][::-1]
            for i in cand:
                if i + n < L and np.array_equal(h[i:i + n], pat):
                    follow = h[i + n:i + n + k]
                    if len(follow):
                        return [int(t) for t in follow], None
        return [], None


class LayerSkipDrafter(Drafter):
    """Self-speculation: draft with a subset of the model's own layers.

    No second model and no extra memory. Drafted KV entries are overwritten by
    the full verification pass, so they never affect the output."""

    def __init__(self, model, layers: list[int], sampling: SamplingParams, k: int = 4, **kw):
        super().__init__(k=k, **kw)
        self.model, self.layers = model, layers
        self.sampler = Sampler(sampling)

    def propose(self, history, k):
        m = self.model
        base = m.pos
        drafts, qs = [], []
        tok = history[-1]
        hist = list(history)
        for _ in range(k):
            logits = m.forward([tok], layers=self.layers)[-1]
            q = self.sampler.distribution(logits, hist)
            tok = self.sampler.sample(q)
            drafts.append(tok)
            qs.append(q)
            hist.append(tok)
        m.rollback(base)
        return drafts, qs


class ModelDrafter(Drafter):
    """A small model from the same family (same tokenizer) drafts for a big one."""

    def __init__(self, model, sampling: SamplingParams, k: int = 4, **kw):
        super().__init__(k=k, **kw)
        self.model = model
        self.sampler = Sampler(sampling)
        self.cached: list[int] = []   # tokens currently in the draft model's KV cache

    def reset(self):
        self.model.reset()
        self.cached = []

    def propose(self, history, k):
        m = self.model
        # keep the longest common prefix of the draft cache and the history
        n = 0
        for a, b in zip(self.cached, history):
            if a != b:
                break
            n += 1
        n = min(n, len(history) - 1)        # always re-run the last token for fresh logits
        m.rollback(n)
        k = min(k, m.max_seq - len(history) - 1)
        if k <= 0:
            return [], None
        logits = None
        for i in range(n, len(history), 256):
            logits = m.forward(history[i:i + 256])
        self.cached = list(history)
        drafts, qs = [], []
        hist = list(history)
        for j in range(k):
            q = self.sampler.distribution(logits[-1], hist)
            tok = self.sampler.sample(q)
            drafts.append(tok)
            qs.append(q)
            hist.append(tok)
            if j + 1 < k:
                logits = m.forward([tok])
                self.cached.append(tok)
        return drafts, qs


def _onehot(i: int, size: int) -> np.ndarray:
    q = np.zeros(size)
    q[i] = 1.0
    return q


def _fit(q: np.ndarray, size: int) -> np.ndarray:
    if q.size == size:
        return q
    out = np.zeros(size)
    n = min(size, q.size)
    out[:n] = q[:n]
    return out


def verify_draft(p: np.ndarray, q: np.ndarray, d: int, sampler: Sampler) -> tuple[bool, int | None]:
    """One step of the speculative-sampling rule.

    ``d`` was drawn from ``q``; returns (accepted, replacement). Over the
    randomness of both the draft and this step, the emitted token is
    distributed exactly as ``p``."""
    if q[d] > 0 and sampler.rng.random() < min(1.0, p[d] / q[d]):
        return True, None
    resid = np.maximum(p - q, 0.0)
    return False, sampler.sample(resid if resid.sum() > 0 else p)


def speculative_generate(model, tokenizer, eos: set[int], ids: list[int], max_new_tokens: int,
                         sampler: Sampler, drafter: Drafter, on_text=None,
                         ignore_eos: bool = False):
    """Returns (tokens, prefill_s, decode_s, stop_reason, SpecStats)."""
    from .engine import PREFILL_CHUNK
    stats = SpecStats()
    drafter.reset()
    t0 = time.perf_counter()
    for i in range(0, len(ids), PREFILL_CHUNK):
        logits = model.forward(ids[i:i + PREFILL_CHUNK])
    history = list(ids)
    pending = sampler(logits[-1], history)
    t1 = time.perf_counter()

    out: list[int] = []
    dec = StreamDecoder(tokenizer)
    stop = "length"

    def emit(tok: int) -> bool:
        """Append a token; return True when generation must stop."""
        nonlocal stop
        if tok in eos and not ignore_eos:
            stop = "eos"
            return True
        out.append(tok)
        history.append(tok)
        if on_text:
            delta = dec.push(tok)
            if delta:
                on_text(delta)
        return len(out) >= max_new_tokens

    done = emit(pending)
    while not done:
        # the pending token (already emitted) is not yet in the KV cache
        # pending + drafts <= KERNEL_MAX_T keeps verification on the exact
        # per-row path, so greedy output is bit-identical to plain decoding
        room = min(max_new_tokens - len(out), model.max_seq - model.pos - 1, KERNEL_MAX_T - 1)
        k = min(drafter.k, room)
        td = time.perf_counter()
        drafts, qs = drafter.propose(history, k) if k > 0 else ([], None)
        drafts = drafts[:k]
        stats.draft_s += time.perf_counter() - td

        base = model.pos
        logits = model.forward([history[-1]] + drafts, all_logits=True)
        stats.passes += 1
        stats.proposed += len(drafts)
        V = logits.shape[-1]
        accepted, nxt = 0, None
        for i, d in enumerate(drafts):
            p = sampler.distribution(logits[i], history)
            q = _onehot(d, V) if qs is None else _fit(qs[i], V)
            ok, nxt = verify_draft(p, q, d, sampler)
            if not ok:
                break
            accepted += 1
            if emit(d):
                done = True
                break
        stats.accepted += accepted
        drafter.feedback(len(drafts), accepted)
        # keep KV for the pending token and the accepted drafts only
        model.rollback(base + 1 + accepted)
        if done:
            break
        if nxt is None:  # every draft accepted: the last row predicts a bonus token
            nxt = sampler.sample(sampler.distribution(logits[len(drafts)], history))
        done = emit(nxt)
    t2 = time.perf_counter()
    return out, t1 - t0, t2 - t1, stop, stats


class HybridDrafter(Drafter):
    """Combine the free prompt-lookup drafter with a draft model.

    Greedy: try prompt lookup first (free, and with greedy decoding a copied
    token is accepted whenever it is the argmax), fall back to the model.
    Sampling: a deterministic draft is accepted only with probability p(token),
    while a same-family draft model samples from a distribution close to the
    target's and is accepted far more often, so the model goes first. Measured
    on SmolLM2-1.7B: copy task 2.28x vs 1.75x greedy, 1.04x vs 1.79x sampled."""

    def __init__(self, ngram: NgramDrafter, model: ModelDrafter):
        super().__init__(k=model.k, adaptive=False)
        self.ngram, self.model = ngram, model
        self.greedy = model.sampler.p.temperature <= 0
        self.last = None

    @property
    def k(self):  # each part keeps its own adaptive k
        return max(self.ngram.k, self.model.k)

    @k.setter
    def k(self, value):
        pass

    def reset(self):
        self.model.reset()
        self.last = None

    def propose(self, history, k):
        if not self.greedy:
            self.last = self.model
            return self.model.propose(history, min(k, self.model.k))
        drafts, q = self.ngram.propose(history, min(k, self.ngram.k))
        if drafts:
            self.last = self.ngram
            return drafts, q
        self.last = self.model
        return self.model.propose(history, min(k, self.model.k))

    def feedback(self, proposed, accepted):
        if self.last is not None:
            self.last.feedback(proposed, accepted)
