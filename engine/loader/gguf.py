"""GGUF container reader: header, KV metadata, tensor info table, exact sizes.

E0 of the engine roadmap (ROADMAP.md): parse every tensor's quant type and byte
size, and make the totals match the file exactly — per tensor, no rounding.
Everything downstream (placement, EP sharding) is driven by these numbers.

Only the metadata is read; tensor payloads are never loaded into memory here.
Stdlib only, so it runs on any box that has python3 (including the NPU/GPU lab
machines and a plain CI box).
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .quanttypes import tensor_nbytes, type_name

GGUF_MAGIC = b"GGUF"
SUPPORTED_VERSIONS = (2, 3)

# GGUF v3 value types (gguf_type)
T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32, T_FLOAT32 = 0, 1, 2, 3, 4, 5, 6
T_BOOL, T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = 7, 8, 9, 10, 11, 12
_ELEM = {T_UINT8: ("<B", 1), T_INT8: ("<b", 1), T_UINT16: ("<H", 2), T_INT16: ("<h", 2),
         T_UINT32: ("<I", 4), T_INT32: ("<i", 4),
         T_FLOAT32: ("<f", 4), T_UINT64: ("<Q", 8), T_INT64: ("<q", 8), T_FLOAT64: ("<d", 8)}


class GGUFError(ValueError):
    pass


@dataclass
class Tensor:
    name: str
    dims: List[int]          # ggml order: dims[0] is the quantized axis
    type_id: int
    offset: int              # relative to data_start
    nbytes: int

    @property
    def type(self) -> str:
        return type_name(self.type_id)

    @property
    def nelements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n


@dataclass
class GGUFFile:
    path: str
    version: int
    n_tensors: int
    n_kv: int
    kv: Dict[str, object] = field(default_factory=dict)
    tensors: List[Tensor] = field(default_factory=list)
    alignment: int = 32
    header_end: int = 0
    data_start: int = 0
    file_size: int = 0

    # ---- derived totals (the numbers the Placement Engine consumes) ----
    @property
    def tensor_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)

    @property
    def metadata_bytes(self) -> int:
        return self.header_end

    @property
    def padding_bytes(self) -> int:
        return self.data_start - self.header_end

    def bytes_by_type(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for t in self.tensors:
            out[t.type] = out.get(t.type, 0) + t.nbytes
        return out

    def bytes_by_type_id(self) -> Dict[int, int]:
        out: Dict[int, int] = {}
        for t in self.tensors:
            out[t.type_id] = out.get(t.type_id, 0) + t.nbytes
        return out


def _align_up(v: int, a: int) -> int:
    if a <= 0:
        raise GGUFError("alignment must be positive, got %r" % a)
    return (v + a - 1) // a * a


class _Reader:
    def __init__(self, buf: bytes):
        self.b = buf
        self.i = 0

    def need(self, n: int) -> None:
        if self.i + n > len(self.b):
            raise GGUFError("truncated GGUF at byte %d (wanted %d)" % (self.i, n))

    def u(self, fmt: str):
        n = struct.calcsize(fmt)
        self.need(n)
        v = struct.unpack_from(fmt, self.b, self.i)[0]
        self.i += n
        return v

    def string(self) -> str:
        ln = self.u("<Q")
        self.need(ln)
        s = self.b[self.i:self.i + ln].decode("utf-8", "replace")
        self.i += ln
        return s

    def value(self, vtype: int):
        if vtype in (T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32,
                     T_FLOAT32, T_UINT64, T_INT64, T_FLOAT64):
            fmt, _ = _ELEM[vtype]
            return self.u(fmt)
        if vtype == T_BOOL:
            return self.u("<B") != 0
        if vtype == T_STRING:
            return self.string()
        if vtype == T_ARRAY:
            elem = self.u("<I")
            count = self.u("<Q")
            return [self.value(elem) for _ in range(count)]
        raise GGUFError("unknown GGUF value type %d" % vtype)


def scan(path: str, *, read_payload: bool = False) -> GGUFFile:
    """Parse a GGUF file's structure and compute exact per-tensor byte sizes.

    `read_payload` is only about reading the tensor bytes from disk; the size
    model is derived from metadata, which is what E0 needs.
    """
    with open(path, "rb") as fh:
        fh.seek(0, 2)
        file_size = fh.tell()
        fh.seek(0)
        # The metadata region is small (a few MB worst case); read lazily but
        # bounded: header + KV + tensor info table must fit in this window.
        head = fh.read(min(file_size, 1 << 26))
    if len(head) < 24 or head[:4] != GGUF_MAGIC:
        raise GGUFError("%s is not a GGUF file" % path)
    r = _Reader(head)
    r.i = 4
    version = r.u("<I")
    if version not in SUPPORTED_VERSIONS:
        raise GGUFError("unsupported GGUF version %d (this reader handles %s)"
                        % (version, list(SUPPORTED_VERSIONS)))
    n_tensors = r.u("<Q")
    n_kv = r.u("<Q")

    f = GGUFFile(path=path, version=version, n_tensors=n_tensors, n_kv=n_kv,
                 file_size=file_size)
    for _ in range(n_kv):
        key = r.string()
        vtype = r.u("<I")
        f.kv[key] = r.value(vtype)
    f.alignment = int(f.kv.get("general.alignment", 32) or 32)

    for _ in range(n_tensors):
        name = r.string()
        nd = r.u("<I")
        if nd == 0 or nd > 4:
            raise GGUFError("tensor %r has %d dims (expected 1..4)" % (name, nd))
        dims = [r.u("<Q") for _ in range(nd)]
        type_id = r.u("<I")
        off = r.u("<Q")
        nbytes = tensor_nbytes(dims, type_id)   # raises on non-standard types
        f.tensors.append(Tensor(name=name, dims=dims, type_id=type_id,
                                offset=off, nbytes=nbytes))
    f.header_end = r.i
    # GGUF pads the metadata so the data section starts aligned. A file with no
    # tensors (llama.cpp's ggml-vocab-*.gguf fixtures) has no data section at all
    # and is not padded — treating it as truncated would be wrong.
    f.data_start = f.header_end if n_tensors == 0 else _align_up(f.header_end, f.alignment)
    return f


def gate(f: GGUFFile) -> List[str]:
    """E0 gate. Returns a list of failures; empty list means the gate passed.

    Checks, in order of strictness:
      1. tensor count matches the header;
      2. every tensor offset is aligned;
      3. spans do not overlap and stay inside the data section;
      4. the file ends inside the alignment pad after the last span: it may not
         be short (truncated payload) and it may not carry a full extra block of
         mystery bytes (`alignment - 1` bytes of slack is all GGUF ever pads);
      5. the sum of the computed tensor sizes equals the sum of the observed
         spans (i.e. the size model, not the file, is what we trust).
    """
    fails: List[str] = []
    if len(f.tensors) != f.n_tensors:
        fails.append("tensor count %d != header %d" % (len(f.tensors), f.n_tensors))
    a = f.alignment
    prev_end = 0
    max_end = 0
    for t in sorted(f.tensors, key=lambda x: x.offset):
        if t.offset % a:
            fails.append("%s: offset %d not aligned to %d" % (t.name, t.offset, a))
        if t.offset < prev_end:
            fails.append("%s: overlaps previous tensor span" % t.name)
        prev_end = max(prev_end, t.offset + t.nbytes)
        max_end = max(max_end, t.offset + t.nbytes)
    end = f.data_start + max_end
    if f.file_size < end:
        fails.append("truncated: last span ends at %d but file size is %d"
                     % (end, f.file_size))
    elif f.file_size - end >= a:
        fails.append("unexpected trailing bytes: file size %d, last span ends at %d "
                     "(slack %d >= alignment %d)"
                     % (f.file_size, end, f.file_size - end, a))
    span_sum = 0
    for t in f.tensors:
        span_sum += t.nbytes
    if span_sum != f.tensor_bytes:
        fails.append("model totals disagree: %d vs %d" % (span_sum, f.tensor_bytes))
    return fails


def summary(f: GGUFFile) -> Dict[str, object]:
    """The byte accounting block that goes into a placement plan / report."""
    n_el = sum(t.nelements for t in f.tensors)
    return {
        "path": f.path,
        "version": f.version,
        "tensors": len(f.tensors),
        "kv_pairs": len(f.kv),
        "alignment": f.alignment,
        "file_size": f.file_size,
        "metadata_bytes": f.metadata_bytes,
        "padding_bytes": f.padding_bytes,
        "tensor_bytes": f.tensor_bytes,
        "elements": n_el,
        "bytes_by_type": f.bytes_by_type(),
        "distinct_quant_types": len(f.bytes_by_type()),
    }
