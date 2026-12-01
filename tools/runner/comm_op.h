// tools/runner/comm_op.h — R2: collectives as graph operators.
//
// The whole point: communication must not be a side channel next to the graph,
// it has to be a node *in* the graph, so the scheduler can order it against
// compute and (later, R3) slice attention/MLP around it.
//
// Mechanism: GGML_OP_MAP_CUSTOM1/2 with a CPU-backend callback. The callback
// runs the real transport from tools/roce (T1/T2, all green) on the tensor's
// host memory. That is why the op is CPU-only by construction: RoCE moves bytes
// from host memory, and ggml's CPU backend executes map_custom. On an APU the
// "copy to CPU" is the same memory, so the op costs the memcpy the scheduler
// would insert anyway — measured in e3/artifacts/runner-r2.md §4.
//
// Design choice recorded for ADR-0018: the collective is *explicit* in the
// graph. There is no hidden peer call: whatever the graph says, that is what
// goes on the wire, which is what makes the later TP/EP patches auditable.
//
// Accounting: every op carries a caller-supplied tag, and the times/bytes are
// kept per tag. R3 needs per-layer volumes ("which layer's allreduce costs
// what"), and the wall clock of a whole model is not a substitute: it cannot
// say *where* the time went. The tag is a string literal owned by the caller,
// so it has to outlive the graph — literals do.
//
// Every call's latency is also kept (bounded) so the table reports p50/p99 next
// to avg/max: a collective's distribution is bimodal by construction (fast
// calls, plus outliers when the peer is late), and an average over a bimodal
// distribution is a number with no meaning.
#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <utility>
#include <vector>

#include "ggml.h"
#include "ops.h"  // tools/roce: allreduce / allgather / alltoallv_i64

// One row of per-tag accounting.
//
// p50/p99 exist because avg hid the answer once already: the same 1 MiB
// allreduce measured 0.749 / 1.004 / 1.238 ms as three run averages while the
// individual calls were 0.43-0.52 ms with a few 2.0-2.8 ms outliers, at a rate
// that differed per run (runner-r2b.md section 3). "Is it slower after a rail
// was pulled" cannot be answered from avg and max.
struct ggml_comm_stat {
    const char * tag = nullptr;
    uint64_t calls = 0;
    uint64_t bytes = 0;    // payload handed to the transport (send direction)
    int64_t total_us = 0;  // in-callback time: copy + collective, no queueing
    int64_t max_us = 0;
    int64_t p50_us = 0;  // filled by ggml_comm_report(), from samples
    int64_t p99_us = 0;
    uint64_t samples_dropped = 0;  // calls past the cap: counted, not timed
    // Calls at or above ggml_comm::slow_us. A counter, not a sample, so it is
    // never dropped by the sample cap. Only touched when slow_us > 0.
    uint64_t slow_calls = 0;
    int64_t slow_total_us = 0;  // sum over the slow calls: cost of the tail
    // The tag's first call, timed separately. Round 19's census counted it, and in
    // a decode loop every layer's first collective is the one that pays
    // "re-entering the transport path" (state section 9.15) — so without this
    // column R3's per-layer slow_pct is inflated by one call per layer by
    // construction. The subtraction is left to the reader: slow_calls minus
    // (first_us >= threshold) is the number to report, and both terms are printed.
    uint64_t first_calls = 0;  // 1 once the first call of this tag has been timed
    int64_t first_us = 0;
    // The slow census split in two bands by ggml_comm::slow_out_us: the RNR peak
    // (threshold <= us < out) and outliers (us >= out). State section 9.16's rule
    // ("4.7-32 ms single points are not the peak") then reads off the row instead
    // of being reconstructed from slow_total_us by hand.
    uint64_t peak_calls = 0;
    int64_t peak_total_us = 0;
    uint64_t out_calls = 0;
    int64_t out_total_us = 0;
    std::vector<uint32_t> samples;  // per-call us, capped (see kCommSampleCap)
};

// One op's userdata, one per graph node. Lives in ggml_comm::args so the pointer
// stays valid for as long as the graph can execute (map_custom keeps it raw).
// `idx` is a row in ggml_comm::stats, interned when the node is created.
struct ggml_comm_arg {
    struct ggml_comm * comm = nullptr;
    int idx = -1;
};

// One comm context per rank. `active == false` turns every op into a pure local
// copy, which is how the single-machine reference is built from the exact same
// graph — no second code path to drift.
struct ggml_comm {
    roce::RailSet * rs = nullptr;  // live transport, or nullptr when inactive
    bool active = false;
    uint64_t calls = 0;
    uint64_t bytes = 0;
    bool verbose = false;
    // Slow-peak threshold in us, from COMM_SLOW_US (default 0 = off). Round 17/18
    // established that a collective's distribution here is bimodal: a fast peak
    // (28-60 us) and a slow peak that moves with the receiver's min_rnr_timer
    // (1.4-2.4 ms at the default 0.64 ms step). p50/p99 say *that* it is bimodal,
    // not *how much* of a layer's calls landed in the peak, so R3's per-layer
    // budget cannot be read off the existing row. With the threshold set, each
    // tag also counts calls >= threshold, and the report prints one COMM_SLOW row
    // per tag. Off by default: with no env var the COMM_STAT line is byte-identical
    // to the pre-round-19 one.
    int64_t slow_us = 0;
    // Upper edge of the RNR peak in us, from COMM_SLOW_OUT_US (default 3000).
    // Round 18 moved the peak between 1.4-2.4 ms (timer 12) and 45-450 us (timer 1),
    // and round 19 saw outliers at 6.2-15.1 ms on both profiles, so 3 ms separates
    // "the peak" from "a single point" on both. Only read when slow_us > 0; the
    // value actually used is printed as out_threshold_us on every COMM_SLOW row.
    int64_t slow_out_us = 0;
    std::vector<ggml_comm_stat> stats;              // by tag, in first-use order
    std::vector<std::unique_ptr<ggml_comm_arg>> args;  // op userdata, stable addresses

    // Call-aligned wait log (round 25). One line per collective, keyed by
    // (step, seq): `step` is set by the caller before each graph and `seq` counts
    // calls inside that graph, so the same key names the same node on both ranks.
    // Null = off, and then nothing about the existing output changes. The line is
    //     step seq tag bytes us entry_us
    // where us is the in-callback time (round 25) and entry_us is the offset from
    // this rank's own step origin to the call's entry (round 26).
    //
    // Why a log and not a histogram: p50/p99 already say *that* the distribution is
    // bimodal (round 24: p50 21-30 us, p99 250-430 us). They cannot say which side
    // of the pair the delay was on. A collective is symmetric, so if layer L took
    // 300 us on rank 0 and 25 us on rank 1, the extra 275 us is rank 1 being late
    // to the rendezvous — peer skew, not a slow wire. That distinction decides
    // whether the next change belongs in the transport or in the schedule, and it
    // is not recoverable from either end's aggregate.
    std::FILE * wait_log = nullptr;
    int64_t step = 0;
    int64_t seq = 0;
    // Round 29: per-step call count, kept whether or not the wait log is open.
    // `seq` cannot do this job — it is only incremented inside the wait-log branch
    // of account(), so on a run without --tp-wait-log it stays 0 and set_step()
    // concluded "nothing happened this step" and closed nothing. TP_STEPBUDGET then
    // printed decode_graphs=0 / prompt_graph_us=-1 for two rounds (r27-time-d1/d2,
    // all of round 28) while TP_BUDGET on the same line showed calls=256. A counter
    // that only moves when a debug file is open is not a counter.
    int64_t step_calls = 0;

    // Round 26: the arrival side of the same pair. Round 25 measured *how long*
    // each rank's call took and paired the two, which says who waited; it cannot
    // say whether the wait is a constant offset (the ranks start a graph at
    // different times) or a per-layer drift (one rank's compute between two
    // collectives is slower). Those two want opposite fixes, and neither end's
    // aggregate separates them.
    //
    // `step_origin_us` is set when the caller opens a step, i.e. immediately before
    // the graph is built, so the wait log's sixth field — microseconds from the
    // step's origin to this call's entry — covers graph construction plus the
    // execution of every node ahead of the collective. Comparing *differences of
    // consecutive entries inside a rank* needs no clock alignment between the
    // machines, which is why that is the number the analysis reads: entry delta is
    // "what this rank computed between two collectives", and the two ranks' deltas
    // are directly comparable.
    int64_t step_origin_us = 0;
    // Sum of the current step's in-callback times, and one row per closed step.
    // Round 25's TP_BUDGET divided the run total by all graphs, which averaged the
    // prompt graph (16 layers over ~50 tokens) into a per-decode-step figure — 615
    // against the 565 us that summing per step gives. Per-step totals make "what
    // one decode step costs on the wire" a measured number instead of a division
    // with a caveat.
    int64_t step_us = 0;
    std::vector<std::pair<int64_t, int64_t>> step_totals;  // (step, us), closed steps

    // Round 49: where inside a collective the time went. Rounds 47/48 priced the residual
    // by subtraction and were left with one sentence that fit the numbers without being
    // measured: "the call contains the other rank's progress". The transport already
    // splits an exchange into post / first completion / second completion / copy-out and
    // says which direction the first completion carried (rail.h, ExchPhases); this is the
    // graph-side caller that asks for it, per call, under TP_CALL_LOG=<path>:
    //
    //     # step seq tag bytes us post_us wait1_us wait2_us move_us first entry_us
    //
    // `first=s` means the local SEND completed first (the peer had already posted its
    // receive and its NIC acked), `first=r` means the peer's message arrived first. The
    // two mean opposite things about who was late, so they are counted apart. Null log =
    // off, and then the callback passes `nullptr` to the transport: nothing about the
    // default path changes.
    std::FILE * call_log = nullptr;
    uint64_t ph_calls = 0;
    uint64_t ph_first_send = 0;
    uint64_t ph_first_recv = 0;
    int64_t ph_post_ns = 0;
    int64_t ph_wait1_ns = 0;
    int64_t ph_wait2_ns = 0;
    int64_t ph_move_ns = 0;
    int64_t ph_us_sum = 0;

    int stat_index(const char * tag);  // intern a tag; -1 only for nullptr
};

// Start a new graph in the wait log: `step` becomes the line's first field, the
// per-graph call counter restarts at 0, and the step origin is stamped here (so the
// entry column counts from just before the graph is built). The step that just
// finished is closed into step_totals. No-op when comm is null.
void ggml_comm_set_step(struct ggml_comm * comm, int64_t step);

// Per-graph collective budget from the closed steps: one sample per graph, the
// prompt graph (step 0) kept apart because it is a different shape. Decode samples
// are steps >= 1. Any output pointer may be null. Returns the number of decode
// samples.
int ggml_comm_step_budget(const struct ggml_comm * comm,
                          int64_t * n_decode,
                          int64_t * min_us,
                          int64_t * p50_us,
                          int64_t * max_us,
                          int64_t * prompt_us);

// Sum of the per-tag times (all calls), in us: the collective budget of the whole
// run, for the caller's per-token arithmetic. 0 when no call happened.
int64_t ggml_comm_total_us(const struct ggml_comm * comm);

// Sum over tags of each tag's avg and p50, in us. Both are "per graph" only after
// the caller divides by the number of graphs: avg_sum is what the run actually
// paid, p50_sum is what it would have paid with no tail. The gap between them is
// round 24's "cost is round trips x long tail" as two numbers instead of a
// paragraph. p50 needs the samples, so it is computed here rather than stored.
void ggml_comm_sum_us(const struct ggml_comm * comm, double * avg_sum, int64_t * p50_sum);

// AllReduce(SUM) over the tensor, in float32. Result has the same shape.
struct ggml_tensor * ggml_comm_allreduce(struct ggml_context * ctx,
                                         struct ggml_tensor * a,
                                         struct ggml_comm * comm);

// Same, with a tag for the accounting table (e.g. "blk.3.attn"). `tag` must be
// a string literal or otherwise outlive the graph.
struct ggml_tensor * ggml_comm_allreduce_tagged(struct ggml_context * ctx,
                                                struct ggml_tensor * a,
                                                struct ggml_comm * comm,
                                                const char * tag);

// AllGather, with the wire carrying one rank's block only.
//
// `a` is a 2-D tensor whose first dimension is `world` blocks wide (rank r's block
// is the column range [r * ne0/world, (r+1) * ne0/world) of every row), and exactly
// one block is meaningful: this rank's own. The result is the rank-ordered
// concatenation, i.e. `dst` receives the whole tensor in natural order at both
// ranks. Note the layout: a block is a column range of every row, not a contiguous
// half of the buffer — the callback packs and interleaves around the transport,
// because what it moves has to be contiguous.
//
// Why this exists next to the tagged AllReduce: round 23 made the output-channel
// slice whole by summing a masked vector (own block in place, zeros elsewhere),
// which sends the *full* tensor — 8,192 B per layer for a payload of two 4,096 B
// halves. A sum of one real block and one zero block is a gather, so this op is
// the same arithmetic with half the bytes; the graph keeps the masked shape, and
// only the transport traffic changes.
//
// `bytes` in the accounting table is the send direction (nbytes/world), so
// COMM_OPS bytes per layer halves against the AllReduce formulation. Comparing
// that number across the two ops compares wire traffic, not work done.
struct ggml_tensor * ggml_comm_allgather_tagged(struct ggml_context * ctx,
                                                struct ggml_tensor * a,
                                                struct ggml_comm * comm,
                                                const char * tag);

// AllToAllV with per-rank counts, int64 payload. map_custom duplicates the input
// shape, so the result is sized like `snd`; the consumer reads the first
// recvcounts[0]+recvcounts[1] entries, which must fit. `cfg` is owned by the
// caller and must outlive graph execution (it is the op's userdata).
struct ggml_comm_a2av {
    struct ggml_comm * comm = nullptr;
    size_t sendcounts[2] = {0, 0};
    size_t recvcounts[2] = {0, 0};
    const char * tag = "alltoallv";
};

struct ggml_tensor * ggml_comm_alltoallv_i64(struct ggml_context * ctx,
                                             struct ggml_tensor * snd,
                                             struct ggml_tensor * guard,
                                             struct ggml_comm_a2av * cfg);

// Expert-parallel merge (round 51, apply_tp.py v26). `experts` is
// [n_embd, n_expert_used, n_tokens] f32 — the local expert GEMM output, where a slot
// whose expert lives on the peer holds a *placeholder* (v6's remap points a foreign
// id at local expert 0). `ids` is [n_expert_used, n_tokens] i32 and carries the
// **global** expert id of every slot, i.e. the router's choice before that remap.
//
// The op exchanges the whole block with the peer and then picks, slot by slot: a slot
// this rank owns keeps its own value, a slot the peer owns takes the peer's. No
// floating point arithmetic happens here — the tensor is moved and selected, never
// combined — so the epilogue that follows (router-weight multiply, then the per-slot
// sum) runs on the same values in the same order as the single machine, which is what
// makes the result bit-exact instead of merely close.
//
// Why a whole block and not just the missed slots: the tensor's shape is what the
// static graph was built around (ggml has no runtime-shaped node here), so both ranks
// always produce [n_embd, n_expert_used, n_tokens] and the exchange carries the
// placeholder slots too. Sending only the slots the peer actually misses is the
// obvious next optimisation and is deliberately not done in this round.
struct ggml_tensor * ggml_comm_ep_merge(struct ggml_context * ctx,
                                        struct ggml_tensor * experts,
                                        struct ggml_tensor * ids,
                                        struct ggml_comm * comm,
                                        const char * tag);

// Counters for the runner's `EP_MERGE` line: calls, payload bytes handed to the
// transport (one direction), and the number of slots whose ownership the two ranks
// disagreed on. `ndiff` is 0 in every correct run by construction: a disagreement
// fails the run instead of picking a side (see ep_merge_cb).
void ggml_comm_ep_stats(uint64_t * calls, uint64_t * bytes, uint64_t * ndiff);

// The routing split behind those bytes: slots this rank owned, and slots merged. Their
// ratio is the local-first hit rate, and it is the only number here that a routing change
// can move without touching the traffic accounting.
void ggml_comm_ep_hit(uint64_t * own, uint64_t * total);

// Chunk-padding bytes: the part of the packed exchange that carries no slot. Reported
// apart from the payload so a "traffic halved" claim cannot hide it.
void ggml_comm_ep_pad(uint64_t * pad);

// Timing control: keep the merge node, drop the wire. The output is wrong by
// construction; the runner labels such a leg EP_CTRL and it is never evidence.
void ggml_comm_ep_set_nocomm(int on);

// Print the per-tag table (COMM_STAT lines) plus the COMM_OPS total. Safe to
// call with an empty table. Returns the number of rows printed.
int ggml_comm_report(const struct ggml_comm * comm);
