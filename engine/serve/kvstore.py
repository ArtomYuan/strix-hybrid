"""Index + budget for document-keyed KV slot files.

The slot file itself is written by llama-server into its own `--slot-save-path`;
this module only remembers *which document owns which file, under which model
fingerprint*, and enforces a byte budget. The index lives next to the router (not
on the model node), so it survives a router restart but never guesses about files
it cannot see.

Fingerprint: the four things that make a saved KV unusable if they change --
model bytes, build, context length, KV cache type. L7 measured the mechanism;
the "KV format is not guaranteed across builds" caveat is why the fingerprint is
part of the key instead of a comment.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class Fingerprint:
    model_sha256: str
    build_id: str
    ctx: int
    kv_type: str = "f16"

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class Entry:
    key: str
    filename: str
    doc_id: str
    fingerprint: Dict[str, Any]
    node: str
    size_bytes: Optional[int]
    last_used: float
    slot: int = 0


class KvDiskStore:
    """Per-node view of the KV files that node has written."""

    def __init__(self, node: str, save_dir: str, state_path: str,
                 budget_bytes: int, local: bool = False, kv_bytes_per_token: int = 30_976):
        self.node = node
        self.save_dir = save_dir
        self.state_path = state_path
        self.budget_bytes = budget_bytes
        self.local = local
        self.kv_bytes_per_token = kv_bytes_per_token
        self._entries: Dict[str, Entry] = {}
        self._load()

    # -- key / naming -----------------------------------------------------
    @staticmethod
    def key(fp: Fingerprint, doc_id: str) -> str:
        raw = "|".join([fp.model_sha256, fp.build_id, str(fp.ctx), fp.kv_type, doc_id])
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()

    def filename(self, key: str) -> str:
        return "engine-%s.bin" % key[:32]

    def path(self, key: str) -> str:
        return os.path.join(self.save_dir, self.filename(key))

    # -- lookups ----------------------------------------------------------
    def lookup(self, key: str, fp: Fingerprint) -> bool:
        e = self._entries.get(key)
        if e is None or e.fingerprint != fp.as_dict():
            return False
        if self.local and not os.path.exists(self.path(key)):
            self._entries.pop(key, None)
            self._save()
            return False
        return True

    def remember(self, key: str, filename: str, doc_id: str, fp: Fingerprint,
                 n_tokens: Optional[int] = None, slot: int = 0) -> Entry:
        size = None
        if self.local:
            try:
                size = os.path.getsize(self.path(key))
            except OSError:
                size = None
        if size is None and n_tokens:
            size = int(n_tokens) * self.kv_bytes_per_token
        e = Entry(key=key, filename=filename, doc_id=doc_id,
                  fingerprint=fp.as_dict(), node=self.node, size_bytes=size,
                  last_used=time.time(), slot=slot)
        self._entries[key] = e
        self._save()
        return e

    def touch(self, key: str) -> None:
        if key in self._entries:
            self._entries[key].last_used = time.time()
            self._save()

    def forget(self, key: str) -> bool:
        existed = self._entries.pop(key, None) is not None
        if existed:
            self._save()
        return existed

    # -- budget -----------------------------------------------------------
    def total_bytes(self) -> int:
        return sum(e.size_bytes or 0 for e in self._entries.values())

    def over_budget(self) -> bool:
        return self.total_bytes() > self.budget_bytes

    def projected_bytes(self, n_tokens: Optional[int]) -> int:
        """What a new slot file would cost. Without a local file, estimate from tokens."""
        if not n_tokens:
            return 0
        return int(n_tokens) * self.kv_bytes_per_token

    def can_accept(self, n_tokens: Optional[int]) -> Tuple[bool, str]:
        """Would saving this document leave the budget honest?

        A local node is always fine: `evict()` can delete files here, so exceeding the
        budget is temporary. A remote node cannot delete anything, so once the budget is
        spent a new file would never be reclaimed -- refuse it instead of letting the disk
        grow behind an index that has already forgotten the file.
        """
        if self.local:
            return True, ""
        after = self.total_bytes() + self.projected_bytes(n_tokens)
        if after > self.budget_bytes:
            return False, ("remote node cannot evict: %d bytes used + %d for this document "
                           "would exceed the %d budget"
                           % (self.total_bytes(), self.projected_bytes(n_tokens),
                              self.budget_bytes))
        return True, ""

    def evict(self) -> List[str]:
        """Drop oldest entries until the budget holds; delete files we can see.

        On a remote node nothing can be freed: deleting the index entry would leave the
        file on that node's disk with no record of it, which is worse than being over
        budget and saying so. `can_accept()` is what keeps that node inside its budget.
        """
        if not self.local:
            return []
        removed: List[str] = []
        while self.total_bytes() > self.budget_bytes and self._entries:
            oldest = min(self._entries.values(), key=lambda e: e.last_used)
            p = self.path(oldest.key)
            try:
                os.remove(p)
            except OSError:
                pass
            self._entries.pop(oldest.key, None)
            removed.append(oldest.key)
        if removed:
            self._save()
        return removed

    def stats(self) -> Dict[str, Any]:
        return {
            "node": self.node,
            "entries": len(self._entries),
            "bytes": self.total_bytes(),
            "budget_bytes": self.budget_bytes,
            "over_budget": self.over_budget(),
            "local": self.local,
            "slots_used": sorted({e.slot for e in self._entries.values()}),
        }

    # -- persistence ------------------------------------------------------
    def _load(self) -> None:
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError):
            return
        for node, entries in (raw.get("nodes") or {}).items():
            if node != self.node:
                continue
            for key, e in entries.items():
                try:
                    self._entries[key] = Entry(**e)
                except TypeError:
                    continue

    def _save(self) -> None:
        os.makedirs(os.path.dirname(self.state_path) or ".", exist_ok=True)
        raw: Dict[str, Any] = {"nodes": {}}
        try:
            with open(self.state_path, "r", encoding="utf-8") as fh:
                raw = json.load(fh)
        except (OSError, ValueError):
            pass
        raw.setdefault("nodes", {})[self.node] = {
            k: asdict(v) for k, v in self._entries.items()}
        tmp = self.state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(raw, fh, indent=1, sort_keys=True)
        os.replace(tmp, self.state_path)

