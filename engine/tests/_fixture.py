"""Synthetic GGUF writer used by the E0 tests.

The point is not realism of the weights but exact byte arithmetic: a file with
deliberately mixed quant types (a non-uniform, GSQ-RCO-style checkpoint) and
bulk 3-D expert tensors, written with the same alignment rules a real GGUF
writer uses, so the reader's gate can be checked against ground truth.
"""
from __future__ import annotations

import os
import struct
from typing import Dict, List, Tuple

MAGIC = b"GGUF"


def _s(v: str) -> bytes:
    b = v.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _kv_str(k: str, v: str) -> bytes:
    return _s(k) + struct.pack("<I", 8) + _s(v)


def _kv_u32(k: str, v: int) -> bytes:
    return _s(k) + struct.pack("<I", 4) + struct.pack("<I", v)


def _kv_bool(k: str, v: bool) -> bytes:
    return _s(k) + struct.pack("<I", 7) + struct.pack("<B", 1 if v else 0)


def _kv_arr_f32(k: str, vals: List[float]) -> bytes:
    body = struct.pack("<I", 6) + struct.pack("<Q", len(vals))
    body += b"".join(struct.pack("<f", x) for x in vals)
    return _s(k) + struct.pack("<I", 9) + body


def align_up(v: int, a: int) -> int:
    return (v + a - 1) // a * a


def write(path: str, tensors: List[Tuple[str, List[int], int]],
          kv: Dict[str, object], alignment: int = 32) -> Dict[str, int]:
    """Write a GGUF v3 file. `tensors` = [(name, dims, type_id)] in file order.

    Payload is written sparsely (seek + one byte): the size model, not the
    bytes, is what is under test. Returns the ground truth per tensor.
    """
    from engine.loader.quanttypes import tensor_nbytes

    meta = MAGIC + struct.pack("<I", 3)
    meta += struct.pack("<Q", len(tensors)) + struct.pack("<Q", len(kv))
    for k, v in kv.items():
        if isinstance(v, str):
            meta += _kv_str(k, v)
        elif isinstance(v, bool):
            meta += _kv_bool(k, v)
        elif isinstance(v, int):
            meta += _kv_u32(k, v)
        elif isinstance(v, list):
            meta += _kv_arr_f32(k, [float(x) for x in v])
        else:
            raise ValueError("unsupported kv value %r" % (v,))
    infos = b""
    off = 0
    truth = {}
    for name, dims, tid in tensors:
        nb = tensor_nbytes(dims, tid)
        infos += _s(name) + struct.pack("<I", len(dims))
        for d in dims:
            infos += struct.pack("<Q", d)
        infos += struct.pack("<I", tid) + struct.pack("<Q", off)
        truth[name] = {"bytes": nb, "offset": off, "dims": list(dims), "type": tid}
        off = align_up(off + nb, alignment)
    header = meta + infos
    data_start = align_up(len(header), alignment)
    total_data = off                      # `off` is already padded past the last tensor
    with open(path, "wb") as fh:
        fh.write(header)
        fh.write(b"\0" * (data_start - len(header)))
        fh.seek(data_start + max(total_data - alignment, 0))
        for name, dims, tid in tensors:
            nb = truth[name]["bytes"]
            fh.seek(data_start + truth[name]["offset"] + nb - 1)
            fh.write(b"\0")
        fh.truncate(data_start + total_data)
    return {"data_start": data_start, "file_size": data_start + total_data,
            "tensor_bytes": sum(t["bytes"] for t in truth.values()), "truth": truth}
