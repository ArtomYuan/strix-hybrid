// tools/runner/comm_op.cpp — the two collectives as ggml graph nodes.
//
// Both callbacks are `n_tasks = 1` on purpose: tools/roce's exchange() is a
// symmetric SEND/RECV pair with an internal phase order, so splitting the
// payload across ggml worker threads would hand the transport concurrent calls
// from the same RailSet — it is not designed for that, and pretending otherwise
// would be a correctness bug hidden behind a thread count.
#include "comm_op.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>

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

void account(struct ggml_comm * comm, int idx, size_t bytes, int64_t us) {
    comm->calls++;
    comm->bytes += bytes;
    const int64_t thr = comm->slow_us > 0 ? comm->slow_us : 0;
    if (idx >= 0 && static_cast<size_t>(idx) < comm->stats.size()) {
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
    std::memcpy(dst->data, a->data, bytes);
    // SUM over the two ranks. Inactive comm keeps the copy only, so the exact
    // same graph runs as the single-machine reference.
    if (comm->active && comm->rs) {
        try {
            roce::allreduce(*comm->rs, dst->data, bytes, roce::DType::F32);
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
    }
    account(comm, arg->idx, bytes, ggml_time_us() - t0);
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
        account(cfg->comm, cfg->comm->stat_index(cfg->tag), bytes, ggml_time_us() - t0);
    }
}

}  // namespace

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

int ggml_comm_report(const struct ggml_comm * comm) {
    std::printf("COMM_OPS calls=%llu bytes=%llu\n", (unsigned long long) comm->calls,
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
    return static_cast<int>(comm->stats.size());
}
