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
#include <cstring>

namespace {
// Per-tag sample cap: 128 Ki calls * 4 B = 512 KiB per tag. A model with 48
// layers makes 48 tags, so a full short run still fits in ~24 MiB worst case;
// past the cap calls are counted but not timed (samples_dropped says how many).
constexpr size_t kCommSampleCap = 1u << 17;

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
    if (idx >= 0 && static_cast<size_t>(idx) < comm->stats.size()) {
        ggml_comm_stat & s = comm->stats[static_cast<size_t>(idx)];
        s.calls++;
        s.bytes += bytes;
        s.total_us += us;
        if (us > s.max_us) {
            s.max_us = us;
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
        roce::allreduce(*comm->rs, dst->data, bytes, roce::DType::F32);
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
    return static_cast<int>(comm->stats.size());
}
