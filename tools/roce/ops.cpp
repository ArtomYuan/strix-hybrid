// tools/roce/ops.cpp
#include "ops.h"

#include <cstring>
#include <string>

#include "lat.h"

namespace roce {
namespace {

int g_retries = 0;

// Any TransportError names the rail it happened on. Both ends see the same
// physical failure, so both mark the same rail down and re-run the step on the
// next live rail — the pair stays in lock step without extra messages.
template <typename F>
void with_failover(RailSet& rs, F&& fn) {
    for (int attempt = 0; attempt < 8; ++attempt) {
        try {
            fn();
            return;
        } catch (const TransportError& e) {
            if (e.rail < 0 || rs.rails_up() <= 1) throw;
            rs.mark_down(e.rail);
            ++g_retries;
        }
    }
    fail("collective gave up after 8 failover attempts");
}

// Every rail registers the same staging size, so half of it is a safe
// send/recv split.
size_t half(const RailSet& rs) { return rs.buf_len / 2; }

}  // namespace

int ops_retries() { return g_retries; }
void ops_reset_retries() { g_retries = 0; }

void allreduce(RailSet& rs, void* data, size_t bytes, DType dt, ExchPhases* ph) {
    if (rs.rank < 0) fail("allreduce before handshake");
    if (rs.size != 2) fail("allreduce: M1 supports exactly 2 ranks");
    const size_t k = half(rs);
    // Chunk by what one exchange can actually carry: with a receive ring armed
    // that is the ring slot, not the staging half (a payload bigger than a slot
    // is refused by exchange2, so chunking by k would throw on a 512 KiB op with
    // a 1 MiB staging buffer -- round 31).
    const size_t cap = rs.msg_cap();
    const size_t elem = (dt == DType::I64) ? sizeof(int64_t) : sizeof(float);
    auto* d = static_cast<uint8_t*>(data);
    size_t done = 0;
    // Round 18: the caller-visible op is "copy into staging, exchange, add".
    // ar_pre isolates the host side up to the point the WR is about to be posted;
    // if ar_pre carries the 2 ms peak the transport never saw the delay.
    const bool L = lat_on();
    while (done < bytes) {
        size_t n = bytes - done < cap ? bytes - done : cap;
        n -= n % elem;
        if (n == 0) break;
        const uint64_t t0 = L ? now_ns() : 0;
        uint64_t t_mem = 0;
        with_failover(rs, [&] {
            Rail& r = rs.staging();
            std::memcpy(r.buf.addr, d + done, n);
            if (L) t_mem = now_ns();
            rs.exchange(/*off_send=*/0, /*off_recv=*/k, n, ph);
            const void* peer = static_cast<uint8_t*>(r.buf.addr) + k;
            if (dt == DType::I64) {
                auto* a = reinterpret_cast<int64_t*>(d + done);
                const auto* b = static_cast<const int64_t*>(peer);
                const size_t c = n / sizeof(int64_t);
                for (size_t i = 0; i < c; ++i) a[i] += b[i];
            } else {
                auto* a = reinterpret_cast<float*>(d + done);
                const auto* b = static_cast<const float*>(peer);
                const size_t c = n / sizeof(float);
                for (size_t i = 0; i < c; ++i) a[i] += b[i];
            }
        });
        if (L) {
            lat_set(kLatArPre, t_mem - t0);
            lat_set(kLatArAll, now_ns() - t0);
        }
        done += n;
    }
}

void allgather(RailSet& rs, const void* in, size_t in_bytes, void* out, ExchPhases* ph) {
    if (rs.rank < 0) fail("allgather before handshake");
    if (rs.size != 2) fail("allgather: M1 supports exactly 2 ranks");
    const size_t k = half(rs);
    const size_t cap = rs.msg_cap();
    if (in_bytes > cap) fail("allgather: input larger than one exchange (" +
                            std::to_string(cap) + " bytes)");
    auto* o = static_cast<uint8_t*>(out);
    const size_t self_off = static_cast<size_t>(rs.rank) * in_bytes;
    const size_t peer_off = static_cast<size_t>(1 - rs.rank) * in_bytes;
    std::memcpy(o + self_off, in, in_bytes);
    with_failover(rs, [&] {
        Rail& r = rs.staging();
        std::memcpy(r.buf.addr, in, in_bytes);
        rs.exchange(/*off_send=*/0, /*off_recv=*/k, in_bytes, ph);
        std::memcpy(o + peer_off, static_cast<uint8_t*>(r.buf.addr) + k, in_bytes);
    });
}

void alltoallv_i64(RailSet& rs, const int64_t* snd, const size_t* sendcounts, int64_t* rcv,
                   const size_t* recvcounts) {
    if (rs.rank < 0) fail("alltoallv before handshake");
    if (rs.size != 2) fail("alltoallv: M1 supports exactly 2 ranks");
    const int me = rs.rank;
    const int peer = 1 - me;
    const size_t k = half(rs);

    // ctrl_bytes() is in-place: after the call the buffer holds the peer's copy.
    size_t peer_send[2] = {sendcounts[0], sendcounts[1]};
    rs.ctrl_bytes(peer_send, sizeof(peer_send));
    size_t peer_recv[2] = {recvcounts[0], recvcounts[1]};
    rs.ctrl_bytes(peer_recv, sizeof(peer_recv));

    if (peer_recv[me] != sendcounts[peer]) {
        fail("alltoallv: peer's recvcount from me (" + std::to_string(peer_recv[me]) +
             ") != my sendcount to it (" + std::to_string(sendcounts[peer]) + ")");
    }
    if (peer_send[me] != recvcounts[peer]) {
        fail("alltoallv: my recvcount from peer (" + std::to_string(recvcounts[peer]) +
             ") != peer's sendcount to me (" + std::to_string(peer_send[me]) + ")");
    }

    const size_t my_send_bytes = sendcounts[peer] * sizeof(int64_t);
    const size_t my_recv_bytes = peer_send[me] * sizeof(int64_t);
    if (my_send_bytes > rs.msg_cap() || my_recv_bytes > rs.msg_cap())
        fail("alltoallv: block larger than one exchange");

    const int64_t* my_block = snd + (peer == 0 ? 0 : sendcounts[0]);
    int64_t* my_out = rcv + (peer == 0 ? 0 : recvcounts[0]);

    with_failover(rs, [&] {
        Rail& r = rs.staging();
        std::memcpy(r.buf.addr, my_block, my_send_bytes);
        rs.exchange2(/*off_send=*/0, my_send_bytes, /*off_recv=*/k, my_recv_bytes);
        std::memcpy(my_out, static_cast<uint8_t*>(r.buf.addr) + k, my_recv_bytes);
    });
}

// Byte-counted twin of alltoallv_i64: identical control-plane handshake and
// validation, only the payload unit changes, so the two `* sizeof(int64_t)`
// scalings above become the counts themselves.
void alltoallv_bytes(RailSet& rs, const void* snd, const size_t* snd_bytes, void* rcv,
                     const size_t* rcv_bytes) {
    if (rs.rank < 0) fail("alltoallv_bytes before handshake");
    if (rs.size != 2) fail("alltoallv_bytes: M1 supports exactly 2 ranks");
    const int me = rs.rank;
    const int peer = 1 - me;
    const size_t k = half(rs);

    size_t peer_send[2] = {snd_bytes[0], snd_bytes[1]};
    rs.ctrl_bytes(peer_send, sizeof(peer_send));
    size_t peer_recv[2] = {rcv_bytes[0], rcv_bytes[1]};
    rs.ctrl_bytes(peer_recv, sizeof(peer_recv));

    if (peer_recv[me] != snd_bytes[peer]) {
        fail("alltoallv_bytes: peer's recvcount from me (" + std::to_string(peer_recv[me]) +
             ") != my sendcount to it (" + std::to_string(snd_bytes[peer]) + ")");
    }
    if (peer_send[me] != rcv_bytes[peer]) {
        fail("alltoallv_bytes: my recvcount from peer (" + std::to_string(rcv_bytes[peer]) +
             ") != peer's sendcount to me (" + std::to_string(peer_send[me]) + ")");
    }

    const size_t my_send_bytes = snd_bytes[peer];
    const size_t my_recv_bytes = peer_send[me];
    if (my_send_bytes > rs.msg_cap() || my_recv_bytes > rs.msg_cap())
        fail("alltoallv_bytes: block larger than one exchange");

    const auto* s = static_cast<const uint8_t*>(snd);
    auto* o = static_cast<uint8_t*>(rcv);
    const uint8_t* my_block = s + (peer == 0 ? 0 : snd_bytes[0]);
    uint8_t* my_out = o + (peer == 0 ? 0 : rcv_bytes[0]);

    with_failover(rs, [&] {
        Rail& r = rs.staging();
        std::memcpy(r.buf.addr, my_block, my_send_bytes);
        rs.exchange2(/*off_send=*/0, my_send_bytes, /*off_recv=*/k, my_recv_bytes);
        std::memcpy(my_out, static_cast<uint8_t*>(r.buf.addr) + k, my_recv_bytes);
    });
}

}  // namespace roce
