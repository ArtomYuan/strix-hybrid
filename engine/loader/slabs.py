"""Byte-exact slab reader: placement must not change what a tensor's bytes are.

E1 data-invariance leg (see engine/README.md): whatever tier a unit is planned
into, the bytes read from the file for that unit are identical — same offsets,
same lengths, same hashes. This is the loader-side half of the lab's md5
discipline; the compute-side half (output tokens identical) needs a real
backend and is scheduled with E3.
"""
from __future__ import annotations

import hashlib
import mmap
import os
from contextlib import contextmanager
from typing import Iterable, Iterator

from engine.loader import gguf
from engine.loader.gsq_rco import Unit, slab_bytes_per_expert, units_of


@contextmanager
def open_mapped(path: str) -> Iterator[mmap.mmap]:
    with open(path, "rb") as fh:
        if os.path.getsize(fh.fileno()) == 0:
            raise gguf.GGUFError("empty file: %s" % path)
        mm = mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ)
        try:
            yield mm
        finally:
            mm.close()


def unit_bytes(mm: mmap.mmap, data_start: int, unit: Unit) -> bytes:
    return mm[data_start + unit.offset: data_start + unit.offset + unit.bytes]


def unit_sha256(mm: mmap.mmap, data_start: int, unit: Unit) -> str:
    return hashlib.sha256(unit_bytes(mm, data_start, unit)).hexdigest()


def check_slabs_against_model(path: str, units: Iterable[Unit]) -> int:
    """Assert every unit's declared byte span fits inside the file. Returns count checked."""
    size = os.path.getsize(path)
    f = gguf.scan(path)
    n = 0
    for u in units:
        end = f.data_start + u.offset + u.bytes
        if end > size:
            raise AssertionError("unit %r span ends at %d > file size %d" % (u.uid, end, size))
        n += 1
    return n


def slabs_hash_stable(path: str, plans) -> dict:
    """Hash every expert unit's bytes once per plan; the maps must be identical.

    `plans` is any iterable of (label, list_of_units). Placement choices —
    tiering, eviction policy, budget — may reorder which units are resident,
    never what their bytes are. Returns {uid: sha256} from the first plan and
    asserts every later plan produces the identical mapping.
    """
    f = gguf.scan(path)
    base = None
    per_plan = {}
    with open_mapped(path) as mm:
        for label, units in plans:
            h = {}
            for u in units:
                if u.kind != "expert":
                    continue
                h[u.uid] = unit_sha256(mm, f.data_start, u)
            per_plan[label] = h
            if base is None:
                base = h
            elif h != base:
                diff = [k for k in set(h) | set(base) if h.get(k) != base.get(k)]
                raise AssertionError("placement changed expert bytes for %d unit(s): %s"
                                     % (len(diff), ", ".join(sorted(diff)[:5])))
    return {"units": len(base), "hashes": base, "plans": list(per_plan)}
