# 0012 — Two-machine EP starts as zero-communication sharding with local-first routing

**Date:** 2026-11-10
**Status:** accepted

## Context

The engine runs across two machines. MoE expert parallelism is the obvious way to use the second box, but
the textbook form — every token routed to whichever machine owns the expert, All-to-All every layer — pays
interconnect cost on every token, and the lab's own measurements showed that on this hardware class the
fixed costs dominate anything dynamic.

## Options

1. Full dynamic EP: per-token All-to-All, expert placement decided at runtime.
2. Static sharding sized so that most experts are local: assign shards to balance byte size, route locally,
   and only fetch remotely on a cache miss.
3. No EP in v1: replicate experts and only shard attention (TP).

## Decision

**Option 2**, and the first milestone keeps it deliberately simple: static, zero-communication expert
shards plus a local expert cache; All-to-All only on a miss. Dynamic rebalancing is deferred to E5 and
needs its own ADR.

## Evidence

- The lab's accounting rule (a completion is post-first tokens, everything else reported separately) exists
  because the fixed-cost buckets were larger than the compute buckets: 13.2 s of CRC per request, 1.35 GiB
  re-read per request, 672 ms of scratch allocation — all "repetition", not "arithmetic". A per-token
  All-to-All adds a new repetition on the network.
- Only three of ten lab optimisation rounds were "compute faster"; the rest were "stop doing the same work
  twice". Local-first routing is the same rule applied across machines.
- Cache arithmetic is in bytes, not bit width (ADR 0010): smaller expert shards fit more experts resident,
  which raises the local hit rate directly.

## Consequences

- Expert-to-shard assignment becomes a first-class artifact of the placement plan and must be reported with
  the placement table.
- Measurements must state hit rate and All-to-All bytes per request; without them a throughput number is
  meaningless here.
- Option 1 is not rejected forever; it is out of order.

## Revisit trigger

Measured local hit rate below the point where All-to-All cost is still smaller than the eviction cost it
avoids — i.e. when dynamic placement would win. That comparison needs numbers from E2 and E4 gates.
