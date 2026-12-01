// tools/runner/comm_op.cpp — the two collectives as ggml graph nodes.
//
// Both callbacks are `n_tasks = 1` on purpose: tools/roce's exchange() is a
// symmetric SEND/RECV pair with an internal phase order, so splitting the
// payload across ggml worker threads would hand the transport concurrent calls
// from the same RailSet — it is not designed for that, and pretending otherwise
// would be a correctness bug hidden behind a thread count.
#include "comm_op.h"

#include "llama.h"  // the expert-axis geometry the merge needs (llama_tp_shard_local)

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <string>

namespace {
// Per-tag sample cap: 128 Ki calls * 4 B = 512 KiB per tag. A model with 48
// layers makes 48 tags, so a full short run still fits in ~24 MiB worst case;
// past the cap calls are counted but not timed (samples_dropped says how many).
constexpr size_t kCommSampleCap = 1u << 17;

// COMM_SLOW_US is read once per process and cached: getenv on every collective
// would be a syscall-free but pointless walk of environ inside the timed path.
int64_t slow_threshold_us() {
    static const int64_t thr = [] {
        const char * e = std::getenv("COMM_SLOW_US");
        if (e == nullptr || *e == '\0') {
            return (int64_t) 0;
        }
        const long long v = std::strtoll(e, nullptr, 10);
        return v > 0 ? (int64_t) v : (int64_t) 0;
    }();
    return thr;
}

// COMM_SLOW_OUT_US is the upper edge of the RNR peak (default 3000 us). Same
// reasoning as the threshold: read once, and an explicit non-zero slow_out_us
// set by a caller wins.
int64_t slow_out_threshold_us() {
    static const int64_t thr = [] {
        const char * e = std::getenv("COMM_SLOW_OUT_US");
        if (e == nullptr || *e == '\0') {
            return (int64_t) 3000;
        }
        const long long v = std::strtoll(e, nullptr, 10);
        return v > 0 ? (int64_t) v : (int64_t) 3000;
    }();
    return thr;
}

int64_t percentile(std::vector<uint32_t> v, double q) {
    if (v.empty()) {
        return 0;
    }
    std::sort(v.begin(), v.end());
    size_t i = static_cast<size_t>(q * (double) (v.size() - 1) + 0.5);
    if (i >= v.size()) i = v.size() - 1;
    return static_cast<int64_t>(v[i]);
}
}  // namespace

int ggml_comm::stat_index(const char * tag) {
    if (tag == nullptr) {
        return -1;
    }
    // Lazily pick up COMM_SLOW_US at graph-build time: a node is created before
    // it can be executed, so the first tag also marks the threshold used by the
    // whole run. An explicit non-zero slow_us set by a caller wins.
    if (slow_us == 0) {
        slow_us = slow_threshold_us();
    }
    // Round 49: the per-call phase log is opened here too — stat_index() runs while the
    // graph is being built, before the first collective can execute, and only when the
    // caller asked for it.
    if (call_log == nullptr) {
        const char * path = std::getenv("TP_CALL_LOG");
        if (path != nullptr && *path != '\0') {
            call_log = std::fopen(path, "w");
            if (call_log != nullptr) {
                std::fprintf(call_log,
                             "# step seq tag bytes us post_us wait1_us wait2_us move_us first"
                             " entry_us\n");
            }
        }
    }
    if (slow_us > 0 && slow_out_us == 0) {
        slow_out_us = slow_out_threshold_us();
        // A split at or below the threshold would file every slow call as an
        // outlier and none in the peak, which reads as data but means nothing.
        if (slow_out_us <= slow_us) {
            slow_out_us = slow_us + 1;
        }
    }
    for (size_t i = 0; i < stats.size(); ++i) {
        if (std::strcmp(stats[i].tag, tag) == 0) {
            return static_cast<int>(i);
        }
    }
    ggml_comm_stat s;
    s.tag = tag;
    stats.push_back(s);
    return static_cast<int>(stats.size()) - 1;
}

namespace {

// Round 49: one row per collective, the transport's own decomposition of it. `seq` is
// sampled by the caller *before* account() advances it, so the key is the same one the
// wait log uses: (step, seq) names the same node on both ranks.
void log_phases(struct ggml_comm * comm, int idx, size_t bytes, int64_t t_entry, int64_t us,
                const roce::ExchPhases & ph, int64_t seq) {
    comm->ph_calls++;
    comm->ph_post_ns += ph.post_ns;
    comm->ph_wait1_ns += ph.wait1_ns;
    comm->ph_wait2_ns += ph.wait2_ns;
    comm->ph_move_ns += ph.move_ns;
    comm->ph_us_sum += us;
    if (ph.wait1_is_send) {
        comm->ph_first_send++;
    } else {
        comm->ph_first_recv++;
    }
    if (comm->call_log == nullptr) {
        return;
    }
    const char * tag = (idx >= 0 && static_cast<size_t>(idx) < comm->stats.size())
                           ? comm->stats[static_cast<size_t>(idx)].tag : "?";
    std::fprintf(comm->call_log, "%lld %lld %s %zu %lld %lld %lld %lld %lld %c %lld\n",
                 (long long) comm->step, (long long) seq, tag, bytes, (long long) us,
                 (long long) (ph.post_ns / 1000), (long long) (ph.wait1_ns / 1000),
                 (long long) (ph.wait2_ns / 1000), (long long) (ph.move_ns / 1000),
                 ph.wait1_is_send ? 's' : 'r', (long long) (t_entry - comm->step_origin_us));
}

}  // namespace

namespace {

void account(struct ggml_comm * comm, int idx, size_t bytes, int64_t t_entry, int64_t us) {
    comm->calls++;
    comm->bytes += bytes;
    const int64_t thr = comm->slow_us > 0 ? comm->slow_us : 0;
    const bool have_row = idx >= 0 && static_cast<size_t>(idx) < comm->stats.size();
    // Per-graph budget sample, kept whether or not the wait log is open.
    comm->step_us += us;
    comm->step_calls++;
    if (comm->wait_log != nullptr) {
        // (step, seq) is the pairing key across ranks: both ends build the same
        // graph, so call number k of step s is the same node on either side. The
        // sixth field is the entry offset from this rank's own step origin; the
        // *differences* between consecutive entries within one rank are what the
        // analysis compares, so the two machines' clocks never have to agree.
        std::fprintf(comm->wait_log, "%lld %lld %s %zu %lld %lld\n",
                     (long long) comm->step, (long long) comm->seq++,
                     have_row ? comm->stats[static_cast<size_t>(idx)].tag : "?", bytes,
                     (long long) us, (long long) (t_entry - comm->step_origin_us));
    }
    if (have_row) {
        ggml_comm_stat & s = comm->stats[static_cast<size_t>(idx)];
        const bool first = s.calls == 0;
        s.calls++;
        s.bytes += bytes;
        s.total_us += us;
        if (us > s.max_us) {
            s.max_us = us;
        }
        if (first) {
            s.first_calls = 1;
            s.first_us = us;
        }
        if (thr > 0 && us >= thr) {
            s.slow_calls++;
            s.slow_total_us += us;
            // Never let the band edge sit at or below the threshold: without the
            // guard an explicit slow_us set without slow_out_us would turn every
            // slow call into an "outlier".
            const int64_t out_thr = comm->slow_out_us > thr ? comm->slow_out_us : thr + 1;
            if (us >= out_thr) {
                s.out_calls++;
                s.out_total_us += us;
            } else {
                s.peak_calls++;
                s.peak_total_us += us;
            }
        }
        if (s.samples.size() < kCommSampleCap) {
            s.samples.push_back(static_cast<uint32_t>(us < 0 ? 0 : us));
        } else {
            s.samples_dropped++;
        }
    }
    if (comm->verbose) {
        std::fprintf(stderr, "comm_op: tag=%s bytes=%zu us=%lld\n",
                     idx >= 0 && static_cast<size_t>(idx) < comm->stats.size()
                         ? comm->stats[static_cast<size_t>(idx)].tag
                         : "?",
                     bytes, static_cast<long long>(us));
    }
}

// A graph node is a plain function: ggml orders it, the CPU backend calls it.
void allreduce_cb(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth,
                  void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    auto * arg = static_cast<ggml_comm_arg *>(userdata);
    struct ggml_comm * comm = arg->comm;
    const size_t bytes = ggml_nbytes(a);
    if (bytes != ggml_nbytes(dst)) {
        std::fprintf(stderr, "comm_op: allreduce shape mismatch\n");
        return;
    }
    if (a->type != GGML_TYPE_F32) {
        std::fprintf(stderr, "comm_op: allreduce wants f32, got %s\n",
                     ggml_type_name(a->type));
        return;
    }
    const int64_t t0 = ggml_time_us();
    // The wait log's key, taken before account() advances it (round 49).
    const int64_t t_seq = comm->seq;
    std::memcpy(dst->data, a->data, bytes);
    // SUM over the two ranks. Inactive comm keeps the copy only, so the exact
    // same graph runs as the single-machine reference.
    if (comm->active && comm->rs) {
        const bool want_ph = comm->call_log != nullptr;
        roce::ExchPhases ph;
        try {
            roce::allreduce(*comm->rs, dst->data, bytes, roce::DType::F32,
                            want_ph ? &ph : nullptr);
        } catch (const std::exception & e) {
            // A rail deadline expiring inside a graph node used to surface as an
            // anonymous `terminate called after throwing` (round 23 saw three of
            // them, all `completion timeout on rail enp101s0d1`, with no way to
            // tell which layer or step stalled). Name the node and the payload,
            // then let the abort happen: the peer is gone, the graph cannot finish.
            const int tidx = arg->idx;
            const char * tag = (tidx >= 0 && static_cast<size_t>(tidx) < comm->stats.size())
                                   ? comm->stats[static_cast<size_t>(tidx)].tag : "?";
            std::fprintf(stderr, "COMM_FAIL tag=%s bytes=%zu polls_us=%lld what=%s\n",
                         tag, bytes, (long long) (ggml_time_us() - t0), e.what());
            std::fflush(stderr);
            throw;
        }
        if (want_ph) {
            log_phases(comm, arg->idx, bytes, t0, ggml_time_us() - t0, ph, t_seq);
        }
    }
    account(comm, arg->idx, bytes, t0, ggml_time_us() - t0);
}

// AllGather: this rank sends its own block and receives the peer's, so the wire
// carries nbytes/world instead of nbytes. `a` holds `world` blocks of which only
// this rank's own is read; the others are whatever the graph put there (zeros, for
// the masked formulation) and are never sent.
//
// Layout, which cost a run to get wrong: `world` blocks are the *columns* of a
// 2-D tensor (`ggml_concat(..., 0)` of an [n_local, n_tokens] slice), so a block
// is one column range of every row, not one contiguous half of the buffer. The
// transport moves contiguous bytes, so the own halves are packed row by row into
// a scratch buffer, gathered, then interleaved back: dst row r = [rank 0's half of
// row r | rank 1's half of row r], which is exactly what the masked sum produced.
// The two local copies are nbytes/(2*world) each — 4 KiB per layer here, next to a
// ~25 us collective.
void allgather_cb(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth,
                  void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    auto * arg = static_cast<ggml_comm_arg *>(userdata);
    struct ggml_comm * comm = arg->comm;
    const size_t total = ggml_nbytes(a);
    if (total != ggml_nbytes(dst)) {
        std::fprintf(stderr, "comm_op: allgather shape mismatch\n");
        return;
    }
    if (a->type != GGML_TYPE_F32) {
        std::fprintf(stderr, "comm_op: allgather wants f32, got %s\n", ggml_type_name(a->type));
        return;
    }
    // The block layout is only meaningful when the transport has a peer, and
    // tools/roce's allgather is the 2-rank algorithm (ops.h). Anything else is a
    // local copy plus a line, never a silent half-gather.
    const int world = (comm->rs != nullptr && comm->rs->size > 1) ? comm->rs->size : 1;
    const int64_t row_width = a->ne[0];
    if (world != 2 || total % 2 != 0 || row_width % 2 != 0 || row_width <= 0) {
        static bool warned = false;
        if (!warned) {
            std::fprintf(stderr, "comm_op: allgather with world=%d total=%zu ne0=%lld: local copy only\n",
                         world, total, (long long) row_width);
            warned = true;
        }
        std::memcpy(dst->data, a->data, total);
        account(comm, arg->idx, total, ggml_time_us(), 0);
        return;
    }
    const int64_t rows = (int64_t) (ggml_nelements(a) / row_width);
    const size_t row_bytes = (size_t) row_width * sizeof(float);
    const size_t half_row = row_bytes / 2;
    const size_t half_bytes = total / 2;  // == rows * half_row
    const int rank = comm->rs->rank;
    const int64_t t0 = ggml_time_us();

    if (!comm->active) {
        // no_comm negative control: the padded tensor (own block + zeros) is the
        // answer and must be wrong. Same as the AllReduce path.
        std::memcpy(dst->data, a->data, total);
        account(comm, arg->idx, half_bytes, t0, ggml_time_us() - t0);
        return;
    }

    // Scratch lives across calls: graph nodes run in order on one thread
    // (n_tasks=1 by construction, see the header), so one buffer is enough.
    static std::vector<uint8_t> packed_in, packed_out;
    if (packed_in.size() < half_bytes) {
        packed_in.resize(half_bytes);
        packed_out.resize(2 * half_bytes);
    }
    const auto * src = static_cast<const uint8_t *>(a->data);
    for (int64_t r = 0; r < rows; ++r) {
        std::memcpy(packed_in.data() + (size_t) r * half_row,
                    src + (size_t) r * row_bytes + (size_t) rank * half_row, half_row);
    }
    const bool want_ph = comm->call_log != nullptr;
    const int64_t t_seq = comm->seq;  // same key as the wait log (round 49)
    roce::ExchPhases ph;
    try {
        roce::allgather(*comm->rs, packed_in.data(), half_bytes, packed_out.data(),
                        want_ph ? &ph : nullptr);
    } catch (const std::exception & e) {
        // Same reasoning as allreduce_cb: name the node before the abort.
        const int tidx = arg->idx;
        const char * tag = (tidx >= 0 && static_cast<size_t>(tidx) < comm->stats.size())
                               ? comm->stats[tidx].tag : "?";
        std::fprintf(stderr, "COMM_FAIL tag=%s bytes=%zu polls_us=%lld what=%s\n",
                     tag, half_bytes, (long long) (ggml_time_us() - t0), e.what());
        std::fflush(stderr);
        throw;
    }
    if (want_ph) {
        log_phases(comm, arg->idx, half_bytes, t0, ggml_time_us() - t0, ph, t_seq);
    }
    auto * d = static_cast<uint8_t *>(dst->data);
    for (int64_t r = 0; r < rows; ++r) {
        // world == 2 (checked above): rank 0's half goes left, rank 1's goes right,
        // which is the sum the masked formulation produced (x + 0 == x).
        std::memcpy(d + (size_t) r * row_bytes,
                    packed_out.data() + (size_t) r * half_row, half_row);
        std::memcpy(d + (size_t) r * row_bytes + half_row,
                    packed_out.data() + half_bytes + (size_t) r * half_row, half_row);
    }
    account(comm, arg->idx, half_bytes, t0, ggml_time_us() - t0);
}

void alltoallv_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
                  const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    (void) nth;
    (void) b;
    if (ith != 0) {
        return;
    }
    auto * cfg = static_cast<ggml_comm_a2av *>(userdata);
    const size_t n_snd_max = (size_t) a->ne[0];
    const size_t n_rcv = cfg->recvcounts[0] + cfg->recvcounts[1];
    if (n_rcv > n_snd_max) {
        std::fprintf(stderr, "comm_op: alltoallv recv %zu > capacity %zu\n", n_rcv, n_snd_max);
        return;
    }
    if (a->type != GGML_TYPE_I64) {
        std::fprintf(stderr, "comm_op: alltoallv wants i64, got %s\n", ggml_type_name(a->type));
        return;
    }
    const size_t bytes = (cfg->sendcounts[0] + cfg->sendcounts[1]) * sizeof(int64_t);
    const int64_t t0 = ggml_time_us();
    std::memset(dst->data, 0, ggml_nbytes(dst));
    if (cfg->comm && cfg->comm->active && cfg->comm->rs) {
        roce::alltoallv_i64(*cfg->comm->rs, static_cast<const int64_t *>(a->data),
                            cfg->sendcounts, static_cast<int64_t *>(dst->data),
                            cfg->recvcounts);
    }
    // Inactive comm still accounts (the memset + copy), same as allreduce: the
    // reference run then shows up in the table with calls>0 and no transport.
    if (cfg->comm) {
        account(cfg->comm, cfg->comm->stat_index(cfg->tag), bytes, t0, ggml_time_us() - t0);
    }
}

// ── expert-parallel merge (round 51, apply_tp.py v26) ────────────────────────
// Counters, not samples: what the merge's `EP_MERGE` line has to answer is "did it
// run, how much did it move, and did the two ranks ever disagree about a slot" — the
// COMM_STAT table answers the first two per tag, but only for tags a graph built.
uint64_t g_ep_merge_calls = 0;
uint64_t g_ep_merge_bytes = 0;
uint64_t g_ep_merge_ndiff = 0;
// Local-first is a claim about routing, so it needs the split, not just the traffic:
// how many of the merged slots this rank owned. Rate = own / total over all layers and
// steps. Uniform routing would put it at 1/world; anything else is the router's shape.
uint64_t g_ep_own_slots = 0;
uint64_t g_ep_total_slots = 0;
// Bytes spent on chunk padding (the difference between the packed length and the grid
// the two ranks chunk on). Reported separately so "traffic" never silently includes it.
uint64_t g_ep_merge_pad = 0;
// Timing control: skip the wire, keep the node. Never a run.
int g_ep_nocomm = 0;

// One block, one peer. The whole [n_embd, n_expert_used, n_tokens] expert output goes
// out, the peer's whole block comes back, and then each slot is taken from whoever
// owns its expert. Nothing here adds, multiplies or re-associates: the epilogue after
// this node sees the same values in the same order as the single machine, which is why
// the result can be bit-exact instead of merely close.
//
// The exchange is chunked by msg_cap(): a 6-token prompt row is 384 KiB of expert
// output against a 256 KiB ring slot (round 31's slot rule), so one alltoallv_bytes
// would be refused. Chunking moves the same bytes and only costs the extra
// control-plane count handshakes.
void ep_merge_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
                 const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    auto * arg = static_cast<ggml_comm_arg *>(userdata);
    struct ggml_comm * comm = arg->comm;
    const size_t bytes = ggml_nbytes(a);
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_I32) {
        std::fprintf(stderr, "comm_op: ep_merge wants f32 experts + i32 ids, got %s / %s\n",
                     ggml_type_name(a->type), ggml_type_name(b->type));
        return;
    }
    if (!ggml_is_contiguous(a) || bytes != ggml_nbytes(dst)) {
        std::fprintf(stderr, "comm_op: ep_merge layout: a=%zu dst=%zu contiguous=%d\n",
                     bytes, ggml_nbytes(dst), (int) ggml_is_contiguous(a));
        return;
    }
    const int64_t n_embd  = a->ne[0];
    const int64_t n_slots = a->ne[1];
    const int64_t n_tok   = a->ne[2];
    if (b->ne[0] != n_slots || b->ne[1] != n_tok) {
        std::fprintf(stderr, "comm_op: ep_merge ids %lldx%lld vs experts %lldx%lldx%lld\n",
                     (long long) b->ne[0], (long long) b->ne[1],
                     (long long) n_embd, (long long) n_slots, (long long) n_tok);
        return;
    }
    const int64_t t0 = ggml_time_us();
    auto * d = static_cast<uint8_t *>(dst->data);
    std::memcpy(d, a->data, bytes);

    int n_local = 0, base = 0, n_expert = 0;
    const int world = comm->rs != nullptr && comm->rs->size > 1 ? comm->rs->size : 1;
    const int me = comm->rs != nullptr ? comm->rs->rank : 0;
    if (llama_tp_shard_local(&n_local, &base, &n_expert) == 0 || n_local <= 0 ||
        world != 2 || !comm->active || comm->rs == nullptr) {
        // No expert shard in this process, or no peer: every slot was computed here,
        // so there is nothing to merge and the local copy is the answer. Saying so is
        // the point — selecting by ownership anyway would overwrite good values with
        // the peer's, identical only by luck.
        static bool warned = false;
        if (!warned && n_local <= 0) {
            std::fprintf(stderr, "comm_op: ep_merge without an expert shard (n_local=%d); "
                                 "local copy only\n", n_local);
            warned = true;
        }
        account(comm, arg->idx, 0, t0, ggml_time_us() - t0);
        return;
    }
    const int peer_rank = 1 - me;

    // R52: send only what the peer cannot compute. Ownership splits the slots into two
    // disjoint halves, so the slots I own are exactly the slots the peer is missing.
    // Both ranks walk the same canonical order (t outer, s inner — the order `a` is
    // laid out in), so the k-th entry I send is the k-th remote slot the peer fills.
    // No index exchange is needed, and no arithmetic touches a value.
    //
    // Scratch lives across calls: graph nodes run in order on one thread (n_tasks=1 by
    // construction, see the header), so one buffer each is enough.
    static std::vector<uint8_t> packed, gathered, snd2, rcv2;
    const size_t elem = (size_t) n_embd * sizeof(float);
    const int64_t total = n_slots * n_tok;
    const size_t row_stride = (size_t) b->nb[1];
    const auto * src = static_cast<const uint8_t *>(a->data);

    auto owner_of = [&](int32_t id) -> int { return id >= 0 ? (int) (id / n_local) : -1; };

    int64_t n_own = 0;
    for (int64_t t = 0; t < n_tok; ++t) {
        const int32_t * ids_row = reinterpret_cast<const int32_t *>(
                static_cast<const uint8_t *>(b->data) + (size_t) t * row_stride);
        for (int64_t s = 0; s < n_slots; ++s) {
            const int owner = owner_of(ids_row[s]);
            if (owner != me && owner != peer_rank) {
                roce::fail("ep_merge: expert id " + std::to_string(ids_row[s]) +
                           " has no owner (n_local=" + std::to_string(n_local) +
                           ", world=" + std::to_string(world) + ")");
            }
            if (owner == me) {
                ++n_own;
            }
        }
    }

    const size_t send_len = (size_t) n_own * elem;
    const size_t recv_len = (size_t) (total - n_own) * elem;  // what the peer owns
    g_ep_own_slots += (uint64_t) n_own;
    g_ep_total_slots += (uint64_t) total;

    if (g_ep_nocomm) {
        // Control leg: pack, self-copy, scatter. The wire is the only thing removed, so
        // the number this leg reports is this node's own cost. Its output is wrong by
        // construction — the runner labels it `EP_CTRL` and it is never evidence.
    }

    int64_t sent = 0;
    try {
        // Four buffers, because the chunk staging must never alias the packed payload:
        // packed[0..send_len) is the source, snd2/rcv2 are the per-chunk windows, and
        // gathered[0..recv_len) is the receive-side packed stream.
        if (packed.size() < send_len + 1) {
            packed.resize(send_len + 1);
        }
        if (gathered.size() < recv_len + 1) {
            gathered.resize(recv_len + 1);
        }
        size_t sp = 0;
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t * ids_row = reinterpret_cast<const int32_t *>(
                    static_cast<const uint8_t *>(b->data) + (size_t) t * row_stride);
            for (int64_t s = 0; s < n_slots; ++s) {
                if (owner_of(ids_row[s]) != me) {
                    continue;
                }
                const size_t o = (size_t) (t * n_slots + s) * elem;
                std::memcpy(packed.data() + sp, src + o, elem);
                sp += elem;
            }
        }
        if (sp != send_len) {
            roce::fail("ep_merge: packed " + std::to_string(sp) + " of " +
                       std::to_string(send_len) + " bytes");
        }

        // Chunk both directions on a fixed window, but send only the bytes that exist.
        // Both sides derive the same two lengths (my send is the peer's receive and the
        // peer owns the rest), so the per-iteration counts agree without exchanging
        // them. Rounding up to a full window instead would have made a 32 KiB half look
        // like 64 KiB of traffic — the first version of this code did that, and the
        // padding counter is what made it visible.
        const size_t cap = comm->rs->msg_cap();
        size_t chunk = cap < (size_t) 64 * 1024 ? cap : (size_t) 64 * 1024;
        chunk -= chunk % elem;
        if (chunk == 0) {
            roce::fail("ep_merge: exchange window smaller than one expert row");
        }
        const size_t n_chunks = ((send_len + chunk - 1) / chunk) > ((recv_len + chunk - 1) / chunk)
                                    ? (send_len + chunk - 1) / chunk
                                    : (recv_len + chunk - 1) / chunk;

        if (snd2.size() < 2 * chunk) {
            snd2.resize(2 * chunk);
        }
        if (rcv2.size() < 2 * chunk) {
            rcv2.resize(2 * chunk);
        }
        size_t send_off = 0, recv_off = 0;
        for (size_t i = 0; i < n_chunks; ++i) {
            const size_t sc = send_len - send_off < chunk ? send_len - send_off : chunk;
            const size_t rc = recv_len - recv_off < chunk ? recv_len - recv_off : chunk;
            // The transport reads my block at `snd_bytes[0]` (ops.cpp), and my received
            // block lands at `rcv_bytes[0]`; with both counts mirrored that is exactly
            // the peer's segment offset. It has to be the *count*, not the window: a
            // short tail chunk has sc < chunk, and using chunk here is what segfaulted.
            const size_t snd_off = peer_rank == 0 ? (size_t) 0 : sc;
            const size_t rcv_off = peer_rank == 0 ? (size_t) 0 : rc;
            std::memset(snd2.data(), 0, 2 * chunk);
            std::memset(rcv2.data(), 0, 2 * chunk);
            if (sc != 0) {
                std::memcpy(snd2.data() + snd_off, packed.data() + send_off, sc);
            }
            size_t cnt[2] = {sc, sc};
            size_t rcnt[2] = {rc, rc};
            if (g_ep_nocomm) {
                // Self-copy in place of the exchange: same buffer traffic, no wire.
                std::memcpy(rcv2.data() + rcv_off, snd2.data() + snd_off, rc);
            } else {
                roce::alltoallv_bytes(*comm->rs, snd2.data(), cnt, rcv2.data(), rcnt);
            }
            if (rc != 0) {
                std::memcpy(gathered.data() + recv_off, rcv2.data() + rcv_off, rc);
            }
            sent += (int64_t) sc;
            send_off += sc;
            recv_off += rc;
        }

        // Scatter: walk the same canonical order and take the next received entry for
        // every slot the peer owns. Byte movement only — the epilogue downstream still
        // sees the single machine's values in the single machine's order.
        size_t rp = 0;
        for (int64_t t = 0; t < n_tok; ++t) {
            const int32_t * ids_row = reinterpret_cast<const int32_t *>(
                    static_cast<const uint8_t *>(b->data) + (size_t) t * row_stride);
            for (int64_t s = 0; s < n_slots; ++s) {
                if (owner_of(ids_row[s]) == me) {
                    continue;
                }
                const size_t o = (size_t) (t * n_slots + s) * elem;
                std::memcpy(d + o, gathered.data() + rp, elem);
                rp += elem;
            }
        }
        if (rp != recv_len) {
            roce::fail("ep_merge: scattered " + std::to_string(rp) + " of " +
                       std::to_string(recv_len) + " bytes");
        }
    } catch (const std::exception & e) {
        // Same reasoning as allreduce_cb: name the node and the payload before the
        // abort, so a dead peer does not surface as an anonymous terminate.
        const int tidx = arg->idx;
        const char * tag = (tidx >= 0 && static_cast<size_t>(tidx) < comm->stats.size())
                               ? comm->stats[static_cast<size_t>(tidx)].tag : "?";
        std::fprintf(stderr, "COMM_FAIL tag=%s bytes=%zu polls_us=%lld what=%s\n",
                     tag, bytes, (long long) (ggml_time_us() - t0), e.what());
        std::fflush(stderr);
        throw;
    }
    ++g_ep_merge_calls;
    g_ep_merge_bytes += (uint64_t) sent;
    account(comm, arg->idx, (size_t) sent, t0, ggml_time_us() - t0);
}

}  // namespace

void ggml_comm_ep_stats(uint64_t * calls, uint64_t * bytes, uint64_t * ndiff) {
    if (calls != nullptr) { *calls = g_ep_merge_calls; }
    if (bytes != nullptr) { *bytes = g_ep_merge_bytes; }
    if (ndiff != nullptr) { *ndiff = g_ep_merge_ndiff; }
}

void ggml_comm_ep_hit(uint64_t * own, uint64_t * total) {
    if (own != nullptr) { *own = g_ep_own_slots; }
    if (total != nullptr) { *total = g_ep_total_slots; }
}

void ggml_comm_ep_pad(uint64_t * pad) {
    if (pad != nullptr) { *pad = g_ep_merge_pad; }
}

void ggml_comm_ep_set_nocomm(int on) {
    g_ep_nocomm = on != 0 ? 1 : 0;
}

struct ggml_tensor * ggml_comm_allreduce_tagged(struct ggml_context * ctx, struct ggml_tensor * a,
                                                struct ggml_comm * comm, const char * tag) {
    auto arg = std::make_unique<ggml_comm_arg>();
    arg->comm = comm;
    arg->idx = comm->stat_index(tag);
    comm->args.push_back(std::move(arg));
    struct ggml_tensor * y = ggml_map_custom1(ctx, a, allreduce_cb, /*n_tasks=*/1,
                                              comm->args.back().get());
    // The node name is what a graph dump shows, so keep it meaningful.
    ggml_set_name(y, tag);
    return y;
}

struct ggml_tensor * ggml_comm_allreduce(struct ggml_context * ctx, struct ggml_tensor * a,
                                         struct ggml_comm * comm) {
    return ggml_comm_allreduce_tagged(ctx, a, comm, "allreduce");
}

struct ggml_tensor * ggml_comm_allgather_tagged(struct ggml_context * ctx, struct ggml_tensor * a,
                                                struct ggml_comm * comm, const char * tag) {
    auto arg = std::make_unique<ggml_comm_arg>();
    arg->comm = comm;
    arg->idx = comm->stat_index(tag);
    comm->args.push_back(std::move(arg));
    struct ggml_tensor * y = ggml_map_custom1(ctx, a, allgather_cb, /*n_tasks=*/1,
                                              comm->args.back().get());
    ggml_set_name(y, tag);
    return y;
}

struct ggml_tensor * ggml_comm_alltoallv_i64(struct ggml_context * ctx, struct ggml_tensor * snd,
                                             struct ggml_tensor * guard,
                                             struct ggml_comm_a2av * cfg) {
    // custom2 (not custom1) so the graph sees a second edge: `guard` is a real
    // tensor that must be produced before the exchange, which is how a caller
    // expresses "wait for this to land before moving bytes".
    struct ggml_tensor * y = ggml_map_custom2(ctx, snd, guard, alltoallv_cb, /*n_tasks=*/1, cfg);
    ggml_set_name(y, cfg->tag);
    return y;
}

struct ggml_tensor * ggml_comm_ep_merge(struct ggml_context * ctx, struct ggml_tensor * experts,
                                        struct ggml_tensor * ids, struct ggml_comm * comm,
                                        const char * tag) {
    // custom2 with `ids` as the guard, the same shape of edge v6's two mask ops use: the
    // ids are a graph node of their own and the merge must not run before they land.
    auto arg = std::make_unique<ggml_comm_arg>();
    arg->comm = comm;
    arg->idx = comm->stat_index(tag);
    comm->args.push_back(std::move(arg));
    struct ggml_tensor * y = ggml_map_custom2(ctx, experts, ids, ep_merge_cb, /*n_tasks=*/1,
                                              comm->args.back().get());
    ggml_set_name(y, tag);
    return y;
}

void ggml_comm_set_step(struct ggml_comm * comm, int64_t step) {
    if (comm == nullptr) {
        return;
    }
    // Close the step that just ran. A step with no collective (a graph that took the
    // unsliced path, or a reference run) must not enter the table as a zero: that
    // would drag the per-graph p50 down with graphs that never used the wire.
    //
    // The test is `step_calls`, not `seq` (round 29 fix): `seq` only advances inside
    // the wait-log branch, so every run without --tp-wait-log silently closed
    // nothing and reported decode_graphs=0 for two rounds.
    if (comm->step_calls > 0) {
        comm->step_totals.emplace_back(comm->step, comm->step_us);
    }
    comm->step = step;
    comm->seq = 0;
    comm->step_us = 0;
    comm->step_calls = 0;
    // Stamped here, before the graph is built: the wait log's entry column then
    // covers graph construction plus every node ahead of the collective.
    comm->step_origin_us = ggml_time_us();
}

int ggml_comm_step_budget(const struct ggml_comm * comm,
                          int64_t * n_decode,
                          int64_t * min_us,
                          int64_t * p50_us,
                          int64_t * max_us,
                          int64_t * prompt_us) {
    std::vector<int64_t> decode;
    int64_t prompt = -1;
    for (const auto & row : comm->step_totals) {
        if (row.first <= 0) {
            prompt = row.second;  // step 0 = the prompt graph
        } else {
            decode.push_back(row.second);
        }
    }
    if (n_decode != nullptr) *n_decode = (int64_t) decode.size();
    if (min_us != nullptr) *min_us = decode.empty() ? 0 : *std::min_element(decode.begin(), decode.end());
    if (max_us != nullptr) *max_us = decode.empty() ? 0 : *std::max_element(decode.begin(), decode.end());
    if (p50_us != nullptr) {
        // Integer percentile, same convention as COMM_STAT: one graph per sample,
        // so with 15 decode steps this is the 8th smallest, not a smooth quantile.
        int64_t p50 = 0;
        if (!decode.empty()) {
            std::sort(decode.begin(), decode.end());
            size_t i = static_cast<size_t>(0.50 * (double) (decode.size() - 1) + 0.5);
            p50 = decode[std::min(i, decode.size() - 1)];
        }
        *p50_us = p50;
    }
    if (prompt_us != nullptr) *prompt_us = prompt;
    return static_cast<int>(decode.size());
}

int64_t ggml_comm_total_us(const struct ggml_comm * comm) {
    int64_t total = 0;
    for (const auto & s : comm->stats) {
        total += s.total_us;
    }
    return total;
}

void ggml_comm_sum_us(const struct ggml_comm * comm, double * avg_sum, int64_t * p50_sum) {
    // avg_sum over tags, because a tag IS a layer's sync point: summing across tags
    // sums one call per layer, which is exactly one token's worth when the tag
    // count equals the layer count. p50_sum uses the same weights.
    double avg = 0.0;
    int64_t p50 = 0;
    for (const auto & s : comm->stats) {
        if (s.calls == 0) {
            continue;
        }
        avg += static_cast<double>(s.total_us) / static_cast<double>(s.calls);
        // percentile() sorts its argument, so hand it a copy; the sample vector can
        // hit 128 Ki entries per tag and this runs once per process.
        p50 += percentile(s.samples, 0.50);
    }
    if (avg_sum != nullptr) *avg_sum = avg;
    if (p50_sum != nullptr) *p50_sum = p50;
}

int ggml_comm_report(const struct ggml_comm * comm) {    std::printf("COMM_OPS calls=%llu bytes=%llu\n", (unsigned long long) comm->calls,
                (unsigned long long) comm->bytes);
    std::vector<uint32_t> pooled;
    const char * worst_tag = nullptr;
    int64_t worst_p99 = 0;
    for (size_t i = 0; i < comm->stats.size(); ++i) {
        const ggml_comm_stat & s = comm->stats[i];
        const double avg = s.calls ? (double) s.total_us / (double) s.calls : 0.0;
        const int64_t p50 = percentile(s.samples, 0.50);
        const int64_t p99 = percentile(s.samples, 0.99);
        std::printf("COMM_STAT tag=%s calls=%llu bytes=%llu avg_us=%.1f p50_us=%lld p99_us=%lld "
                    "max_us=%lld samples=%zu dropped=%llu\n",
                    s.tag, (unsigned long long) s.calls, (unsigned long long) s.bytes, avg,
                    (long long) p50, (long long) p99, (long long) s.max_us, s.samples.size(),
                    (unsigned long long) s.samples_dropped);
        if (p99 > worst_p99) {
            worst_p99 = p99;
            worst_tag = s.tag;
        }
        if (!s.samples.empty()) {
            pooled.insert(pooled.end(), s.samples.begin(), s.samples.end());
        }
    }
    // Pooled row: the whole graph's collective latency distribution. Two ends
    // differ here for the same reason as per tag — the slow rank is waiting.
    if (!pooled.empty()) {
        std::printf("COMM_ALL calls=%zu p50_us=%lld p99_us=%lld max_us=%lld worst_tag=%s\n",
                    pooled.size(), (long long) percentile(pooled, 0.50),
                    (long long) percentile(pooled, 0.99), (long long) worst_p99,
                    worst_tag != nullptr ? worst_tag : "-");
    }
    // Slow-peak census (COMM_SLOW_US > 0 only). One row per tag so a layer's
    // budget reads as "N of M calls were in the peak", which is exactly the
    // number p50/p99 cannot give. Rows appear only when the knob is on, so the
    // default output (and every digest taken from it) is unchanged.
    if (comm->slow_us > 0) {
        // The edge actually used, same rule as account(), so "peak + out == slow"
        // always holds on a row.
        const int64_t out_thr = comm->slow_out_us > comm->slow_us ? comm->slow_out_us
                                                                  : comm->slow_us + 1;
        uint64_t sc_all = 0;
        uint64_t c_all = 0;
        int64_t st_all = 0;
        uint64_t pk_all = 0;
        int64_t pkt_all = 0;
        uint64_t out_all = 0;
        int64_t outt_all = 0;
        uint64_t first_slow_tags = 0;
        for (size_t i = 0; i < comm->stats.size(); ++i) {
            const ggml_comm_stat & s = comm->stats[i];
            if (s.calls == 0) {
                continue;
            }
            const double pct = 100.0 * (double) s.slow_calls / (double) s.calls;
            std::printf("COMM_SLOW tag=%s threshold_us=%lld calls=%llu slow=%llu slow_pct=%.1f "
                        "slow_total_us=%lld first_us=%lld out_threshold_us=%lld peak=%llu "
                        "peak_total_us=%lld out=%llu out_total_us=%lld\n",
                        s.tag, (long long) comm->slow_us, (unsigned long long) s.calls,
                        (unsigned long long) s.slow_calls, pct, (long long) s.slow_total_us,
                        (long long) s.first_us, (long long) out_thr,
                        (unsigned long long) s.peak_calls, (long long) s.peak_total_us,
                        (unsigned long long) s.out_calls, (long long) s.out_total_us);
            sc_all += s.slow_calls;
            c_all += s.calls;
            st_all += s.slow_total_us;
            pk_all += s.peak_calls;
            pkt_all += s.peak_total_us;
            out_all += s.out_calls;
            outt_all += s.out_total_us;
            if (s.first_calls != 0 && s.first_us >= comm->slow_us) {
                first_slow_tags++;
            }
        }
        if (c_all > 0) {
            std::printf("COMM_SLOW_ALL threshold_us=%lld calls=%llu slow=%llu slow_pct=%.1f "
                        "slow_total_us=%lld first_slow_tags=%llu out_threshold_us=%lld peak=%llu "
                        "peak_total_us=%lld out=%llu out_total_us=%lld\n",
                        (long long) comm->slow_us, (unsigned long long) c_all,
                        (unsigned long long) sc_all,
                        100.0 * (double) sc_all / (double) c_all, (long long) st_all,
                        (unsigned long long) first_slow_tags, (long long) out_thr,
                        (unsigned long long) pk_all, (long long) pkt_all,
                        (unsigned long long) out_all, (long long) outt_all);
        }
    }
    // Round 49: the per-call phase split, summarised. Printed only when the caller opened
    // TP_CALL_LOG, so every existing digest of this report is unchanged. `us_mean` is the
    // callback time (what COMM_STAT averages); the four phase means decompose it, and
    // first_send + first_recv == calls is the check that every call was decomposed.
    if (comm->call_log != nullptr) {
        const double n = comm->ph_calls > 0 ? (double) comm->ph_calls : 1.0;
        std::printf("TP_CALL_SUM calls=%llu first_send=%llu first_recv=%llu us_mean=%.1f "
                    "post_us_mean=%.1f wait1_us_mean=%.1f wait2_us_mean=%.1f "
                    "move_us_mean=%.1f\n",
                    (unsigned long long) comm->ph_calls,
                    (unsigned long long) comm->ph_first_send,
                    (unsigned long long) comm->ph_first_recv,
                    (double) comm->ph_us_sum / n, (double) comm->ph_post_ns / 1000.0 / n,
                    (double) comm->ph_wait1_ns / 1000.0 / n,
                    (double) comm->ph_wait2_ns / 1000.0 / n,
                    (double) comm->ph_move_ns / 1000.0 / n);
        std::fflush(comm->call_log);
    }
    return static_cast<int>(comm->stats.size());
}
