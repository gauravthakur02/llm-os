"""Tokenizers: Hugging Face ``tokenizer.json`` (via the optional ``tokenizers``
package) or a byte-level fallback for synthetic test models."""

from __future__ import annotations

from pathlib import Path


class ByteTokenizer:
    """Bytes 0..255 are tokens 0..255. Only meaningful for test/benchmark models."""

    def __init__(self, vocab_size: int = 256, eos: list[int] | None = None):
        self.vocab_size = vocab_size
        self.eos_ids = eos or []

    def encode(self, text: str) -> list[int]:
        return [b % self.vocab_size for b in text.encode("utf-8")]

    def decode(self, ids: list[int]) -> str:
        return bytes(i for i in ids if i < 256).decode("utf-8", errors="replace")


class HFTokenizer:
    def __init__(self, path: Path, bos_id: int | None, add_bos: bool):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_file(str(path))
        self.bos_id, self.add_bos = bos_id, add_bos

    def encode(self, text: str) -> list[int]:
        ids = self.tok.encode(text, add_special_tokens=False).ids
        if self.add_bos and self.bos_id is not None and (not ids or ids[0] != self.bos_id):
            ids = [self.bos_id] + ids
        return ids

    def decode(self, ids: list[int]) -> str:
        return self.tok.decode(ids, skip_special_tokens=True)


class StreamDecoder:
    """Turn a growing token list into text increments without breaking UTF-8."""

    def __init__(self, tok):
        self.tok, self.ids, self.emitted = tok, [], ""

    def push(self, token: int) -> str:
        self.ids.append(token)
        text = self.tok.decode(self.ids)
        if text.endswith("�"):
            return ""  # incomplete multi-byte character; wait for more tokens
        delta, self.emitted = text[len(self.emitted):], text
        return delta


def load_tokenizer(model_dir: str | Path, cfg) -> object:
    d = Path(model_dir)
    tj = d / "tokenizer.json"
    if tj.exists():
        try:
            import json
            add_bos = cfg.architecture != "Qwen2ForCausalLM"
            tc = d / "tokenizer_config.json"
            if tc.exists():
                add_bos = json.loads(tc.read_text()).get("add_bos_token", add_bos)
            return HFTokenizer(tj, cfg.bos_token_id, add_bos)
        except ImportError:
            raise RuntimeError("this model needs the 'tokenizers' package: "
                               "pip install tokenizers") from None
    return ByteTokenizer(min(cfg.vocab_size, 256), cfg.eos_token_id)
