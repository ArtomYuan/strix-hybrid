// tools/roce/ops.h — collective operations over the two rails.
//
// M1 scope: exactly 2 ranks (395-A rank 0, 395-B rank 1). That makes the
// optimal 2-rank algorithms embarrassingly simple and exact:
//   allreduce = exchange full vector once, then add locally
//   allgather = exchange full vector once (each side owns half of the output)
//   alltoallv = one irregular exchange, counts carried on the control plane
// Every step goes through RailSet::exchange(), which marks a dead rail down and
// retries on the surviving one, so a pulled rail degrades bandwidth, not
// correctness.
#pragma once

#include <cstddef>
#include <cstdint>

#include "rail.h"

namespace roce {

enum class DType { I64, F32 };

// In-place: data[i] = data_rank0[i] <op> data_rank1[i].
// `ph` (optional) receives the phase split of the data-plane exchange, same contract
// as allgather's below. A payload larger than one exchange is chunked; the split then
// describes the *last* chunk, which is why callers that want to attribute a delay ask
// only for payloads that fit one exchange (the MoE collectives are 4 KiB).
void allreduce(RailSet& rs, void* data, size_t bytes, DType dt, ExchPhases* ph = nullptr);

// out receives rank 0's `in` at [rank==0 ? 0 : 0] layout: out is the peer-ordered
// concatenation, i.e. out[rank * in_bytes .. +in_bytes) is this rank's own input
// and the other half is the peer's.
// `ph` (optional) receives the phase split of the one data-plane exchange, for
// callers that need to say *why* a collective took what it took.
void allgather(RailSet& rs, const void* in, size_t in_bytes, void* out, ExchPhases* ph = nullptr);

// Variable-size blocks, int64 payload. Counts are exchanged, so the two ranks may
// disagree on how much they send to each other.
void alltoallv_i64(RailSet& rs, const int64_t* snd, const size_t* sendcounts, int64_t* rcv,
                   const size_t* recvcounts);

// Same exchange as alltoallv_i64 (segment i goes to peer i), but the counts are
// bytes rather than int64 elements. A payload whose length is not a multiple of 8
// -- f32 hidden states with an odd tail -- therefore moves as-is instead of being
// truncated or padded to a whole element. Counts are still exchanged and
// cross-checked, so a disagreement between the ranks fails rather than quietly
// moving a different number of bytes.
void alltoallv_bytes(RailSet& rs, const void* snd, const size_t* snd_bytes, void* rcv,
                     const size_t* rcv_bytes);

int ops_retries();
void ops_reset_retries();

}  // namespace roce
