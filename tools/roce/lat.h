// tools/roce/lat.h — paired timestamps inside one transport call (round 18).
//
// Round 17 falsified every process-environment explanation for the ~2 ms slow
// peak of a 64 KiB collective (GPU work, cores, ROCr interrupts/queues, CPU
// pool, nanosleep quantisation) and left exactly one layer unmeasured: *where*
// inside the transport call the delay sits. A collective is two verbs calls plus
// a wait, so stamp the boundaries and the question becomes binary:
//
//   pre  = send posted - call entry      large  -> the host never got the WR out
//   send = send completion - send posted large  -> NIC/PCIe/peer arrival
//   recv = recv completion - send completion    large  -> peer's SEND was late
//   all  = recv completion - call entry         (what the caller reports)
//
// Off by default. ROCE_LAT_HIST=1 turns it on; the report is printed at exit so
// no driver has to call anything. Cost when off: one predictable branch per
// timestamp site.
#pragma once

#include <cstdint>

namespace roce {

enum LatStage : int {
    kLatExchPre = 0,  // exchange2: entry -> SEND posted  (post_recv + post_send)
    kLatExchSend,     // exchange2: SEND posted -> SEND completion
    kLatExchRecv,     // exchange2: SEND completion -> RECV completion
    kLatExchAll,      // exchange2: entry -> both completions
    kLatWritePre,     // write_to: entry -> RDMA WRITE posted
    kLatWriteCqe,     // write_to: WRITE posted -> completion
    kLatCtrl,         // ctrl_bytes: entry -> peer bytes arrived (TCP round trip)
    kLatArPre,        // allreduce: entry -> staging memcpy done, before exchange
    kLatArAll,        // allreduce: entry -> chunk added locally (one chunk)
    kLatNAll
};

const char* lat_stage_name(int stage);

// True when ROCE_LAT_HIST is set to a non-zero value. Callers use it to skip the
// now_ns() pairs entirely.
bool lat_on();

// Record one sample (nanoseconds). No-op when disabled.
void lat_set(int stage, uint64_t ns);

// exchange2 posts SEND and RECV on one CQ and then waits twice; CQEs come in
// arrival order, so the first wait can reap the RECV. Record which opcode each
// of the two completions carried ('S'/'R', which = 0 or 1), otherwise a swapped
// pair gets attributed to the wrong side of the exchange.
void lat_order(int which, char c);

// One line per stage: n min p50 p90 p99 max mean, a µs histogram and the sample
// sequence in call order. Called automatically via atexit when enabled; safe to
// call twice.
void lat_report();

}  // namespace roce
