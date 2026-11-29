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
#pragma once

#include <cstddef>
#include <cstdint>

#include "ggml.h"
#include "ops.h"  // tools/roce: allreduce / alltoallv_i64

// One comm context per rank. `active == false` turns every op into a pure local
// copy, which is how the single-machine reference is built from the exact same
// graph — no second code path to drift.
struct ggml_comm {
    roce::RailSet * rs = nullptr;  // live transport, or nullptr when inactive
    bool active = false;
    uint64_t calls = 0;
    uint64_t bytes = 0;
    bool verbose = false;
};

// AllReduce(SUM) over the tensor, in float32. Result has the same shape.
struct ggml_tensor * ggml_comm_allreduce(struct ggml_context * ctx,
                                         struct ggml_tensor * a,
                                         struct ggml_comm * comm);

// AllToAllV with per-rank counts, int64 payload. map_custom duplicates the input
// shape, so the result is sized like `snd`; the consumer reads the first
// recvcounts[0]+recvcounts[1] entries, which must fit. `cfg` is owned by the
// caller and must outlive graph execution (it is the op's userdata).
struct ggml_comm_a2av {
    struct ggml_comm * comm = nullptr;
    size_t sendcounts[2] = {0, 0};
    size_t recvcounts[2] = {0, 0};
};

struct ggml_tensor * ggml_comm_alltoallv_i64(struct ggml_context * ctx,
                                             struct ggml_tensor * snd,
                                             struct ggml_tensor * guard,
                                             struct ggml_comm_a2av * cfg);
