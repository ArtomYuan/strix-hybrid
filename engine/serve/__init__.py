"""Serving layer: request routing and a document-keyed KV cache in front of llama-server.

Why this exists (S1, ADR-0023): the measurements left two things that actually move a
number and are ours to do --

* two replicas give ~2x aggregate decode throughput, because each box has its own bus
  (P3-B: within one box, np=8 aggregate 19.64 t/s is *below* np=1's 21.56 at 32k slots);
* a long prefix costs minutes to prefill and seconds to restore (L7: 262k prefix
  2,207.6 s recomputed vs 1.8 s restored, ids identical).

Both are scheduling, not placement: nothing here decides where a tensor lives.
"""
from __future__ import annotations

__all__ = ["upstream", "kvstore", "router"]
