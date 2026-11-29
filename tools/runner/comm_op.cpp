// tools/runner/comm_op.cpp — the two collectives as ggml graph nodes.
//
// Both callbacks are `n_tasks = 1` on purpose: tools/roce's exchange() is a
// symmetric SEND/RECV pair with an internal phase order, so splitting the
// payload across ggml worker threads would hand the transport concurrent calls
// from the same RailSet — it is not designed for that, and pretending otherwise
// would be a correctness bug hidden behind a thread count.
#include "comm_op.h"

#include <cstdio>
#include <cstring>

namespace {

// A graph node is a plain function: ggml orders it, the CPU backend calls it.
void allreduce_cb(struct ggml_tensor * dst, const struct ggml_tensor * a, int ith, int nth,
                  void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    auto * comm = static_cast<ggml_comm *>(userdata);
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
    std::memcpy(dst->data, a->data, bytes);
    // SUM over the two ranks. Inactive comm keeps the copy only, so the exact
    // same graph runs as the single-machine reference.
    if (comm->active && comm->rs) {
        roce::allreduce(*comm->rs, dst->data, bytes, roce::DType::F32);
    }
    comm->calls++;
    comm->bytes += bytes;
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
    std::memset(dst->data, 0, ggml_nbytes(dst));
    if (cfg->comm && cfg->comm->active && cfg->comm->rs) {
        roce::alltoallv_i64(*cfg->comm->rs, static_cast<const int64_t *>(a->data),
                            cfg->sendcounts, static_cast<int64_t *>(dst->data),
                            cfg->recvcounts);
        cfg->comm->calls++;
        cfg->comm->bytes += (cfg->sendcounts[0] + cfg->sendcounts[1]) * sizeof(int64_t);
    }
}

}  // namespace

struct ggml_tensor * ggml_comm_allreduce(struct ggml_context * ctx, struct ggml_tensor * a,
                                         struct ggml_comm * comm) {
    return ggml_map_custom1(ctx, a, allreduce_cb, /*n_tasks=*/1, comm);
}

struct ggml_tensor * ggml_comm_alltoallv_i64(struct ggml_context * ctx, struct ggml_tensor * snd,
                                             struct ggml_tensor * guard,
                                             struct ggml_comm_a2av * cfg) {
    // custom2 (not custom1) so the graph sees a second edge: `guard` is a real
    // tensor that must be produced before the exchange, which is how a caller
    // expresses "wait for this to land before moving bytes".
    return ggml_map_custom2(ctx, snd, guard, alltoallv_cb, /*n_tasks=*/1, cfg);
}
