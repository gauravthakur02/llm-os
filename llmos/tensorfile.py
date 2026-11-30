"""Zero-copy model weight I/O (safetensors format, no external dependencies).

Files are memory-mapped, so "loading" a model is nearly free: the OS pages
weights in on first touch and can evict them under memory pressure. That lets
a model larger than free RAM still run (slowly, streaming from disk) instead
of crashing.

Pre-quantized llmos checkpoints are ordinary safetensors files: a quantized
matrix ``X`` is stored as ``X.qdata`` + ``X.qscales`` and its format is
recorded in the header metadata under ``llmos.quant``.
"""

from __future__ import annotations

import json
import mmap
import os
import struct
from pathlib import Path
from typing import Callable

import numpy as np

from .quant import QTensor

_DTYPES = {
    "F64": np.float64, "F32": np.float32, "F16": np.float16, "BF16": np.uint16,
    "I64": np.int64, "I32": np.int32, "I16": np.int16, "I8": np.int8,
    "U8": np.uint8, "U16": np.uint16, "BOOL": np.bool_,
}
_REVERSE = {np.dtype(v): k for k, v in _DTYPES.items() if k not in ("BF16", "U16")}
_REVERSE[np.dtype(np.uint16)] = "U16"


def bf16_to_f32(a: np.ndarray) -> np.ndarray:
    return (a.astype(np.uint32) << 16).view(np.float32)


class SafetensorsFile:
    def __init__(self, path: str | os.PathLike, advice: str = "normal"):
        self.path = Path(path)
        self._f = open(self.path, "rb")
        n = struct.unpack("<Q", self._f.read(8))[0]
        header = json.loads(self._f.read(n))
        self.metadata: dict = header.pop("__metadata__", {}) or {}
        self.entries: dict = header
        self._base = 8 + n
        size = os.fstat(self._f.fileno()).st_size
        need = self._base + max((e["data_offsets"][1] for e in header.values()), default=0)
        if size < need:
            raise ValueError(f"{self.path} is truncated ({size} of {need} bytes); "
                             "the download was probably interrupted")
        self._mm = mmap.mmap(self._f.fileno(), size, access=mmap.ACCESS_READ) if size else None
        if self._mm is not None:
            from . import system
            system.advise(self._mm, advice)

    def keys(self):
        return self.entries.keys()

    def raw(self, name: str) -> np.ndarray:
        """Zero-copy view of a tensor (BF16 is returned as uint16 bits)."""
        e = self.entries[name]
        start, end = e["data_offsets"]
        dt = np.dtype(_DTYPES[e["dtype"]])
        count = (end - start) // dt.itemsize
        arr = np.frombuffer(self._mm, dtype=dt, count=count, offset=self._base + start)
        return arr.reshape(e["shape"])

    def get(self, name: str) -> np.ndarray:
        """Tensor as a usable numpy array (BF16 is upcast to float32)."""
        a = self.raw(name)
        return bf16_to_f32(a) if self.entries[name]["dtype"] == "BF16" else a

    def dtype(self, name: str) -> str:
        return self.entries[name]["dtype"]

    def close(self):
        # Views may still reference the map; let GC unmap it when they die.
        self._f.close()


class Checkpoint:
    """All safetensors files of a model directory, addressed by tensor name."""

    def __init__(self, directory: str | os.PathLike, advice: str = "normal"):
        d = Path(directory)
        files = sorted(d.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {d}")
        llmos_files = [f for f in files if f.name.startswith("model.llmos")]
        if llmos_files:  # a converted checkpoint takes precedence over originals
            files = llmos_files
        self.files = [SafetensorsFile(f, advice) for f in files]
        self._where: dict[str, SafetensorsFile] = {}
        self.quant: dict[str, str] = {}
        for sf in self.files:
            for k in sf.keys():
                self._where[k] = sf
            q = sf.metadata.get("llmos.quant")
            if q:
                self.quant.update(json.loads(q))

    def __contains__(self, name: str) -> bool:
        return name in self._where or name in self.quant

    def names(self) -> list[str]:
        out = [k for k in self._where if not k.endswith((".qdata", ".qscales"))]
        return out + list(self.quant)

    def get(self, name: str):
        """Return a numpy array, or a QTensor for pre-quantized matrices."""
        if name in self.quant:
            kind = self.quant[name]
            data = self._where[name + ".qdata"].raw(name + ".qdata")
            if kind in ("f16", "f32"):
                return QTensor(kind, tuple(data.shape), data)
            scales = self._where[name + ".qscales"].raw(name + ".qscales")
            n_in = data.shape[1] * (2 if kind == "q4" else 1)
            return QTensor(kind, (data.shape[0], n_in), data, scales)
        return self._where[name].get(name)

    def nbytes(self) -> int:
        return sum(sf.path.stat().st_size for sf in self.files)


def write_safetensors(path: str | os.PathLike, shapes: dict, get: Callable[[str], np.ndarray],
                      metadata: dict | None = None) -> None:
    """Stream tensors to a safetensors file, one tensor in memory at a time.

    ``shapes`` maps name -> (dtype, shape) in the order tensors are written;
    ``get(name)`` produces each tensor when its turn comes.
    """
    header: dict = {}
    off = 0
    for n, (dt, shape) in shapes.items():
        dt = np.dtype(dt)
        size = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        header[n] = {"dtype": _REVERSE[dt], "shape": list(shape), "data_offsets": [off, off + size]}
        off += size
    if metadata:
        header["__metadata__"] = {k: str(v) for k, v in metadata.items()}
    hb = json.dumps(header, separators=(",", ":")).encode()
    hb += b" " * (-(len(hb) + 8) % 64)  # keep the data section 64-byte aligned
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "wb") as f:
        f.write(struct.pack("<Q", len(hb)))
        f.write(hb)
        for n, (dt, shape) in shapes.items():
            arr = np.ascontiguousarray(get(n), dtype=dt)
            if tuple(arr.shape) != tuple(shape):
                raise ValueError(f"{n}: expected shape {tuple(shape)}, got {arr.shape}")
            f.write(memoryview(arr.reshape(-1)).cast("B"))
    os.replace(tmp, path)


def save_dict(path: str | os.PathLike, tensors: dict, metadata: dict | None = None) -> None:
    shapes = {n: (np.asarray(a).dtype, np.asarray(a).shape) for n, a in tensors.items()}
    write_safetensors(path, shapes, lambda n: tensors[n], metadata)


def checkpoint_quant(directory: str | os.PathLike) -> str | None:
    """Format of a pre-quantized llmos checkpoint (reads headers only), else None."""
    kinds: dict[str, int] = {}
    for f in sorted(Path(directory).glob("model.llmos*.safetensors")):
        with open(f, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            meta = json.loads(fh.read(n)).get("__metadata__") or {}
        for k in json.loads(meta.get("llmos.quant", "{}")).values():
            kinds[k] = kinds.get(k, 0) + 1
    return max(kinds, key=kinds.get) if kinds else None
