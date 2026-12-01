// tools/roce/rail.cpp
#include "rail.h"

#include "lat.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace roce {
namespace {

constexpr int kCqe = 4096;
constexpr int kMaxWr = 1024;
constexpr uint32_t kMagic = 0x524f4345u;  // 'ROCE'
constexpr uint32_t kVersion = 1;
// Completion deadline when the caller does not set one. See RailSet::poll_slice_ns.
constexpr uint64_t kPollSlice = 2000000000ull;  // 2 s per completion by default
// Clamp for ROCE_POLL_SLICE_US: below this a scheduling hiccup looks like a dead
// rail; above the default there is no point in being configurable.
constexpr long long kPollSliceMinUs = 50;
constexpr long long kPollSliceMaxUs = 60000000;
// How long poll_one spins hot before it starts yielding (ROCE_SPIN_US). Round 17
// measured why this matters: the 50 us nanosleep below really costs 1-2 ms of
// timer slack on these boxes, so any wait that crosses this budget is quantised
// to ~2 ms. A collective that arrives early (skew from the work between ops)
// therefore either shows ~40 us or ~2.2 ms and almost nothing in between. The
// default is unchanged; raising it is how the sleep path is taken out of the
// picture without changing the transport.
constexpr long long kSpinDefaultUs = 200;
constexpr long long kSpinMinUs = 0;
constexpr long long kSpinMaxUs = 2000000;
uint64_t g_spin_ns = static_cast<uint64_t>(kSpinDefaultUs) * 1000ull;

struct __attribute__((packed)) Hdr {
    uint32_t magic;
    uint32_t version;
    int32_t rank;
    int32_t size;
    uint64_t buf_len;
    uint32_t nrails;
    uint32_t pad;
};

struct __attribute__((packed)) RailEx {
    char netdev[32];
    QpInfo qp;
    MrInfo mr;
    uint32_t up;
    uint32_t pad;
};

std::string wc_name(ibv_wc_status st) {
    const char* s = ibv_wc_status_str(st);
    return s != nullptr ? std::string(s) : std::string("unknown");
}

void check_wc(const Rail& r, const ibv_wc& wc, const char* what) {
    if (wc.status == IBV_WC_SUCCESS) return;
    throw TransportError(r.idx, wc.status,
                         std::string(what) + " failed on rail " + r.netdev + " (idx " +
                             std::to_string(r.idx) + "): " + wc_name(wc.status));
}

void set_timeouts(int fd) {
    timeval tv{};
    tv.tv_sec = 120;
    setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

}  // namespace

void send_all(int fd, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::send(fd, b + off, n - off, 0);
        if (w <= 0) {
            if (errno == EINTR) continue;
            fail(std::string("control-plane send: ") + std::strerror(errno));
        }
        off += static_cast<size_t>(w);
    }
}

void recv_all(int fd, void* p, size_t n) {
    auto* b = static_cast<uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
        const ssize_t r = ::recv(fd, b + off, n - off, 0);
        if (r <= 0) {
            if (errno == EINTR) continue;
            fail(std::string("control-plane recv: ") + std::strerror(errno));
        }
        off += static_cast<size_t>(r);
    }
}

// ---------------------------------------------------------------- Rail ------

void Rail::open(int index, const std::string& nd, size_t buf_len) {
    idx = index;
    netdev = nd;
    dev.open(nd);
    cq = dev.create_cq(kCqe);
    qp = dev.create_rc_qp(cq, kMaxWr);
    buf = alloc_buffer(dev.pd, buf_len);
    self = dev.qp_info(qp);
    up = true;
}

void Rail::rebuild_qp() {
    if (qp != nullptr) ibv_destroy_qp(qp);
    // A link flap re-registers the RoCE GID under a new index; refresh before
    // reusing the port binding, otherwise RTR fails with ENODATA.
    const bool refreshed = dev.refresh_binding();
    if (std::getenv("ROCE_DEBUG") != nullptr) {
        std::fprintf(stderr, "INFO rebuild_qp netdev=%s refreshed=%d gid_index=%d port=%u\n",
                     netdev.c_str(), refreshed ? 1 : 0, dev.port.gid_index,
                     dev.port.port_num);
    }
    qp = dev.create_rc_qp(cq, kMaxWr);
    self = dev.qp_info(qp);
    up = true;
}

void Rail::close() {
    if (qp != nullptr) {
        ibv_destroy_qp(qp);
        qp = nullptr;
    }
    if (cq != nullptr) {
        ibv_destroy_cq(cq);
        cq = nullptr;
    }
    free_buffer(buf);
    dev.close();
}

// ------------------------------------------------------------ primitives -----

void post_send(Rail& r, ibv_wr_opcode op, ibv_mr* mr, size_t off, size_t len, uint64_t raddr,
               uint32_t rkey, uint32_t imm, bool signaled) {
    ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(mr->addr) + off;
    sge.length = static_cast<uint32_t>(len);
    sge.lkey = mr->lkey;

    ibv_send_wr wr{};
    wr.wr_id = static_cast<uint64_t>(off);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    wr.opcode = op;
    wr.send_flags = signaled ? IBV_SEND_SIGNALED : 0;
    if (op == IBV_WR_RDMA_WRITE || op == IBV_WR_RDMA_WRITE_WITH_IMM || op == IBV_WR_RDMA_READ) {
        wr.wr.rdma.remote_addr = raddr;
        wr.wr.rdma.rkey = rkey;
    }
    if (op == IBV_WR_RDMA_WRITE_WITH_IMM || op == IBV_WR_SEND_WITH_IMM) {
        wr.imm_data = htonl(imm);
    }
    ibv_send_wr* bad = nullptr;
    if (ibv_post_send(r.qp, &wr, &bad) != 0) {
        throw TransportError(r.idx, IBV_WC_GENERAL_ERR,
                             "ibv_post_send failed on rail " + r.netdev + ": " +
                                 std::strerror(errno));
    }
}

void post_recv(Rail& r, ibv_mr* mr, size_t off, size_t len) {
    ibv_sge sge{};
    sge.addr = reinterpret_cast<uintptr_t>(mr->addr) + off;
    sge.length = static_cast<uint32_t>(len);
    sge.lkey = mr->lkey;

    ibv_recv_wr wr{};
    wr.wr_id = static_cast<uint64_t>(off);
    wr.sg_list = &sge;
    wr.num_sge = 1;
    ibv_recv_wr* bad = nullptr;
    if (ibv_post_recv(r.qp, &wr, &bad) != 0) {
        throw TransportError(r.idx, IBV_WC_GENERAL_ERR,
                             "ibv_post_recv failed on rail " + r.netdev + ": " +
                                 std::strerror(errno));
    }
}

int poll_one(Rail& r, ibv_wc* wc, uint64_t deadline_ns) {
    const uint64_t start = now_ns();
    uint64_t spins = 0;
    for (;;) {
        const int n = ibv_poll_cq(r.cq, 1, wc);
        if (n < 0) {
            throw TransportError(r.idx, IBV_WC_GENERAL_ERR,
                                 "ibv_poll_cq failed on rail " + r.netdev);
        }
        if (n == 1) return 1;
        const uint64_t now = now_ns();
        if (now >= deadline_ns) return 0;
        ++spins;
        // Spin hot first: a 1 us nanosleep really costs 1-2 ms of timer slack on
        // these boxes, which would dominate every small-message measurement.
        if (now - start > g_spin_ns && spins % 4096 == 0) sleep_us(50);
    }
}

void wait_one(Rail& r, ibv_wc* wc, uint64_t timeout_ns) {
    const uint64_t deadline = now_ns() + (timeout_ns == 0 ? kPollSlice : timeout_ns);
    if (poll_one(r, wc, deadline) == 0) {
        throw TransportError(r.idx, IBV_WC_GENERAL_ERR,
                             "completion timeout on rail " + r.netdev);
    }
    check_wc(r, *wc, "wait_one");
}

// ------------------------------------------------------------ RailSet --------

void RailSet::open(const std::vector<std::string>& netdevs, size_t blen, size_t max_msg) {
    buf_len = (blen + 4095) & ~static_cast<size_t>(4095);
    if (const char * e = std::getenv("ROCE_POLL_SLICE_US")) {
        const long long us = std::atoll(e);
        if (us >= kPollSliceMinUs && us <= kPollSliceMaxUs) {
            poll_slice_ns = static_cast<uint64_t>(us) * 1000ull;
            std::fprintf(stderr, "INFO poll_slice_us=%lld source=env\n", us);
        } else {
            std::fprintf(stderr, "INFO poll_slice_us=%lld ignored (out of [%lld,%lld])\n", us,
                         kPollSliceMinUs, kPollSliceMaxUs);
        }
    }
    if (poll_slice_ns == 0) poll_slice_ns = kPollSlice;
    // Preposted receive ring depth. 1 = historical behaviour (post the RECV
    // inside exchange, i.e. only once this rank got here). Round 29 measured what
    // the default costs: the R4 expert split is 8.374 ms/token at depth 1 and
    // 6.772 at depth 2, so the whole 1.07 ms win of the MoE slice rides on this
    // number. It stayed opt-in because the slot was carved out of the staging
    // buffer, so depth 2 refused anything bigger than 256 KiB on a 1 MiB buffer.
    // Round 31 sizes the slot from the payload instead (below), which removes
    // that reason: depth 2 is the default now, and ROCE_RX_DEPTH=1 still
    // reproduces the old behaviour for an A/B leg.
    int depth = 2;
    bool depth_env = false;
    if (const char * e = std::getenv("ROCE_RX_DEPTH")) {
        const long long d = std::atoll(e);
        if (d >= 1 && d <= 8) {
            depth = static_cast<int>(d);
            depth_env = true;
        } else {
            std::fprintf(stderr, "INFO rx_depth=%lld ignored (out of [1,8])\n", d);
        }
    }
    if (const char * e = std::getenv("ROCE_SPIN_US")) {
        const long long us = std::atoll(e);
        if (us >= kSpinMinUs && us <= kSpinMaxUs) {
            g_spin_ns = static_cast<uint64_t>(us) * 1000ull;
            std::fprintf(stderr, "INFO spin_us=%lld source=env\n", us);
        } else {
            std::fprintf(stderr, "INFO spin_us=%lld ignored (out of [%lld,%lld])\n", us, kSpinMinUs,
                         kSpinMaxUs);
        }
    }
    // Ring slot sizing (round 31). Reported honestly by the INFO line below so a
    // leg can be audited without guessing: slot_bytes comes from max_msg when the
    // caller knows its biggest message, and buf_bytes shows whether that made the
    // staging buffer grow.
    const size_t slot_len =
        max_msg > 0 ? ((max_msg + 4095) & ~static_cast<size_t>(4095)) : 0;
    if (depth > 1 && slot_len > 0) {
        // The receive half (k..buf_len) is where the ring lives, so it has to hold
        // `depth` slots *and* still be roomy enough for the caller's own payload
        // region. Growing is the only safe direction: shrinking the slot is what
        // made depth 2 refuse a 512 KiB message on a 1 MiB staging buffer.
        const size_t half = buf_len / 2;
        const size_t want = half > slot_len * static_cast<size_t>(depth)
                                ? half
                                : slot_len * static_cast<size_t>(depth);
        buf_len = (2 * want + 4095) & ~static_cast<size_t>(4095);
    }
    rails.clear();
    for (size_t i = 0; i < netdevs.size(); ++i) {
        auto rail = std::make_unique<Rail>();
        rail->open(static_cast<int>(i), netdevs[i], buf_len);
        rail->rx_depth = depth;
        // Slot size: max_msg when given (the buffer above was grown to fit
        // `depth` of them), otherwise the historical "carve the receive half"
        // rule, which is correct only while the caller's messages stay small.
        rail->rx_slot = depth > 1 ? (slot_len > 0 ? slot_len : (buf_len / 2) / static_cast<size_t>(depth))
                                  : 0;
        rails.push_back(std::move(rail));
    }
    bytes_.assign(rails.size(), 0);
    size = static_cast<int>(rails.size());
    std::fprintf(stderr, "INFO rx_depth=%d slot_bytes=%zu buf_bytes=%zu max_msg=%zu source=%s\n",
                 depth, rails.empty() ? 0 : rails[0]->rx_slot, buf_len, max_msg,
                 depth_env ? "env" : "default");
}

size_t RailSet::msg_cap() const {
    const size_t half = buf_len / 2;
    if (rails.empty()) return half;
    const Rail& r = *rails[0];
    if (r.rx_armed && r.rx_depth > 1 && r.rx_slot > 0) {
        return r.rx_slot < half ? r.rx_slot : half;
    }
    return half;
}

void RailSet::close() {
    close_ctrl();
    for (auto& r : rails) r->close();
    rails.clear();
}

void RailSet::close_ctrl() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
}

void RailSet::listen_and_accept(int ctrl_rail) {
    ctrl_rail_ = ctrl_rail;
    const uint32_t ip = rails[static_cast<size_t>(ctrl_rail)]->dev.netdev_ipv4();
    if (ip == 0) fail("control rail has no IPv4 address");

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) fail(std::string("socket: ") + std::strerror(errno));
    int one = 1;
    setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));

    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(ctrl_port);
    sa.sin_addr.s_addr = htonl(ip);
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) != 0) {
        fail(std::string("bind: ") + std::strerror(errno));
    }
    if (::listen(listen_fd_, 2) != 0) fail(std::string("listen: ") + std::strerror(errno));

    sockaddr_in peer{};
    socklen_t plen = sizeof(peer);
    fd_ = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&peer), &plen);
    if (fd_ < 0) fail(std::string("accept: ") + std::strerror(errno));
    set_timeouts(fd_);
    rank = 1;
    size = 2;
}

void RailSet::dial(const std::string& peer_ip, int ctrl_rail) {
    ctrl_rail_ = ctrl_rail;
    const uint32_t local_ip = rails[static_cast<size_t>(ctrl_rail)]->dev.netdev_ipv4();
    if (local_ip == 0) fail("control rail has no IPv4 address");

    for (int attempt = 0; attempt < 60; ++attempt) {
        fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd_ < 0) fail(std::string("socket: ") + std::strerror(errno));
        int one = 1;
        setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in la{};
        la.sin_family = AF_INET;
        la.sin_port = 0;
        la.sin_addr.s_addr = htonl(local_ip);
        if (::bind(fd_, reinterpret_cast<sockaddr*>(&la), sizeof(la)) != 0) {
            fail(std::string("bind(control src): ") + std::strerror(errno));
        }
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(ctrl_port);
        sa.sin_addr.s_addr = inet_addr(peer_ip.c_str());
        if (::connect(fd_, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0) {
            set_timeouts(fd_);
            rank = 0;
            size = 2;
            return;
        }
        ::close(fd_);
        fd_ = -1;
        sleep_us(250000);
    }
    fail("control-plane connect to " + peer_ip + " timed out");
}

void RailSet::exchange_tables() {
    Hdr mine{};
    mine.magic = kMagic;
    mine.version = kVersion;
    mine.rank = rank;
    mine.size = size;
    mine.buf_len = buf_len;
    mine.nrails = static_cast<uint32_t>(rails.size());
    send(&mine, sizeof(mine), "hdr");

    Hdr theirs{};
    recv(&theirs, sizeof(theirs), "hdr");
    if (theirs.magic != kMagic || theirs.version != kVersion) fail("control-plane handshake mismatch");
    if (theirs.nrails != mine.nrails) fail("rail count mismatch");
    if (theirs.buf_len != buf_len) fail("staging buffer size mismatch");

    std::vector<RailEx> out(rails.size());
    for (size_t i = 0; i < rails.size(); ++i) {
        std::memset(&out[i], 0, sizeof(RailEx));
        std::snprintf(out[i].netdev, sizeof(out[i].netdev), "%s", rails[i]->netdev.c_str());
        out[i].qp = rails[i]->self;
        out[i].mr.addr = reinterpret_cast<uint64_t>(rails[i]->buf.mr->addr);
        out[i].mr.rkey = rails[i]->buf.mr->rkey;
        out[i].mr.lkey = rails[i]->buf.mr->lkey;
        out[i].mr.len = rails[i]->buf.len;
        out[i].up = rails[i]->up ? 1u : 0u;
    }
    send(out.data(), out.size() * sizeof(RailEx), "rails");

    std::vector<RailEx> in(rails.size());
    recv(in.data(), in.size() * sizeof(RailEx), "rails");
    for (size_t i = 0; i < rails.size(); ++i) {
        const std::string peer_name(in[i].netdev, strnlen(in[i].netdev, sizeof(in[i].netdev)));
        if (peer_name != rails[i]->netdev) {
            fail("rail " + std::to_string(i) + " netdev mismatch: peer has '" + peer_name +
                 "', local has '" + rails[i]->netdev + "'");
        }
        if (in[i].mr.len < buf_len) fail("peer staging buffer smaller than local");
        rails[i]->peer_mr = in[i].mr;
        rails[i]->peer = in[i].qp;
        connect_rail(i, in[i].up != 0);
    }
}

void RailSet::connect_rail(size_t i, bool peer_up) {
    Rail& r = *rails[i];
    if (!r.up || !peer_up) {
        r.up = false;
        return;
    }
    // After a link flap the netdev is IFF_UP long before the verbs port reaches
    // ACTIVE; connecting RTR against a down port fails with ENODATA.
    const bool active = r.dev.wait_port_active(5000);
    std::string last;
    for (int attempt = 0; attempt < 20; ++attempt) {
        try {
            r.dev.reset_qp(r.qp);
            r.self = r.dev.qp_info(r.qp);
            r.dev.connect_qp(r.qp, r.self.psn, r.peer);
            return;
        } catch (const std::exception& e) {
            last = e.what();
            r.dev.refresh_binding();
            r.dev.wait_port_active(500);
            sleep_us(200000);
        }
    }
    ibv_port_attr pa{};
    ibv_query_port(r.dev.ctx, r.dev.port.port_num, &pa);
    fail("rail " + r.netdev + " reconnect failed: " + last + " (port_state=" +
         std::to_string(static_cast<int>(pa.state)) + " gid_index=" +
         std::to_string(r.dev.port.gid_index) + " active_wait=" +
         (active ? "ok" : "timeout") + ")");
}

void RailSet::handshake() {
    exchange_tables();
    // Only after every QP is RTS: a RECV posted on a QP that is not yet ready
    // is rejected by the driver. Both ranks arm here, before either can send a
    // graph node's payload, so the ring is outstanding for the first SEND too.
    arm_rx_rings();
}

void RailSet::arm_rx_rings() {
    for (auto& r : rails) {
        if (!r->up) {
            r->rx_armed = false;
            continue;
        }
        if (r->rx_slot == 0 || r->rx_depth <= 1) {
            r->rx_armed = false;
            continue;
        }
        const size_t k = buf_len / 2;
        for (int s = 0; s < r->rx_depth; ++s) {
            post_recv(*r, r->buf.mr, k + static_cast<size_t>(s) * r->rx_slot, r->rx_slot);
        }
        r->rx_next = 0;
        r->rx_armed = true;
    }
}

void RailSet::send(void* p, size_t n, const char* what) {
    try {
        send_all(fd_, p, n);
    } catch (const std::exception& e) {
        fail(std::string("control-plane send ") + what + ": " + e.what());
    }
}

void RailSet::recv(void* p, size_t n, const char* what) {
    try {
        recv_all(fd_, p, n);
    } catch (const std::exception& e) {
        fail(std::string("control-plane recv ") + what + ": " + e.what());
    }
}

void RailSet::sync_point(const char* what) {
    uint32_t token = 0x53594e43u;  // 'SYNC'
    send(&token, sizeof(token), what);
    uint32_t got = 0;
    recv(&got, sizeof(got), what);
    if (got != token) fail("phase sync mismatch");
}

int RailSet::rails_up() const {
    int n = 0;
    for (const auto& r : rails) n += r->up ? 1 : 0;
    return n;
}

void RailSet::mark_down(int idx) { rails[static_cast<size_t>(idx)]->up = false; }

void RailSet::recover() {
    bool any = false;
    for (auto& r : rails) {
        if (!r->up && netdev_up(r->netdev)) {
            r->rebuild_qp();
            any = true;
        }
    }
    (void)any;
    sync_point("recover");
    exchange_tables();
    arm_rx_rings();
}

int RailSet::pick() const {
    for (const auto& r : rails) {
        if (r->up) return r->idx;
    }
    fail("no rail is up");
}

Rail& RailSet::staging() { return *rails[static_cast<size_t>(pick())]; }

int RailSet::exchange(size_t off_send, size_t off_recv, size_t len, ExchPhases* ph) {
    return exchange2(off_send, len, off_recv, len, ph);
}

int RailSet::exchange2(size_t off_send, size_t send_len, size_t off_recv, size_t recv_len,
                       ExchPhases* ph) {
    const int idx = pick();
    Rail& r = *rails[static_cast<size_t>(idx)];
    ibv_wc wc_s{}, wc_r{};
    const size_t k = buf_len / 2;
    // Ring path: the RECV for this message was already posted (at handshake or
    // by the refill after the previous exchange), so the peer's SEND finds a
    // matching WQE even when it arrives before this rank finishes its own
    // compute. The payload lands in a slot; it is copied to off_recv and the
    // slot is re-posted before returning, so exactly rx_depth RECVs stay
    // outstanding.
    const bool ring = r.rx_armed && r.rx_depth > 1 && r.rx_slot > 0 &&
                      recv_len <= r.rx_slot && send_len <= r.rx_slot && off_recv == k;
    if (!ring && r.rx_armed) {
        // Mixing the two schemes would leave unconsumed RECVs ahead of the fresh
        // one in the CQ, so the payload would land in a slot nobody reads.
        throw TransportError(idx, IBV_WC_GENERAL_ERR,
                             "exchange: payload " + std::to_string(recv_len) + "/" +
                                 std::to_string(send_len) + " exceeds the preposted ring slot " +
                                 std::to_string(r.rx_slot) + " (rail " + r.netdev +
                                 "); run with ROCE_RX_DEPTH=1 for payloads this large");
    }
    const size_t slot_off = ring ? k + static_cast<size_t>(r.rx_next) * r.rx_slot : off_recv;
    // Paired stamps (round 18): splits the call into "did the host post" vs
    // "did the NIC complete". Off unless ROCE_LAT_HIST is set or the caller
    // asked for the phases.
    const bool L = lat_on();
    const bool P = ph != nullptr;
    const uint64_t t0 = (L || P) ? now_ns() : 0;
    if (!ring) {
        post_recv(r, r.buf.mr, off_recv, recv_len);
    }
    post_send(r, IBV_WR_SEND, r.buf.mr, off_send, send_len, 0, 0, 0, true);
    const uint64_t t1 = (L || P) ? now_ns() : 0;
    wait_one(r, &wc_s, poll_slice_ns);
    const uint64_t t2 = (L || P) ? now_ns() : 0;
    wait_one(r, &wc_r, poll_slice_ns);
    const uint64_t t3 = (L || P) ? now_ns() : 0;
    uint64_t t4 = t3;
    ibv_wc* wc_recv = wc_s.opcode == IBV_WC_RECV ? &wc_s : &wc_r;
    if (ring) {
        // The slot the next RECV lands in is a function of the call count, so a
        // mismatched wr_id means the two ranks' exchange sequences diverged —
        // fail here instead of silently copying the wrong slot.
        if (wc_recv->wr_id != slot_off) {
            throw TransportError(idx, IBV_WC_GENERAL_ERR,
                                 "exchange: recv landed in wr_id " +
                                     std::to_string(wc_recv->wr_id) + ", expected " +
                                     std::to_string(slot_off) + " (rail " + r.netdev + ")");
        }
        std::memcpy(static_cast<uint8_t*>(r.buf.addr) + off_recv,
                    static_cast<uint8_t*>(r.buf.addr) + slot_off, recv_len);
        post_recv(r, r.buf.mr, slot_off, r.rx_slot);
        r.rx_next = (r.rx_next + 1) % r.rx_depth;
        t4 = (L || P) ? now_ns() : 0;
    }
    if (L) {
        // Both WRs share the CQ, so wait_one() returns whichever completion came
        // first. Attribute the two intervals by opcode, not by call order.
        const bool first_is_send = wc_s.opcode == IBV_WC_SEND;
        lat_order(0, first_is_send ? 'S' : 'R');
        lat_order(1, first_is_send ? 'R' : 'S');
        lat_set(kLatExchPre, t1 - t0);
        lat_set(first_is_send ? kLatExchSend : kLatExchRecv, t2 - t1);
        lat_set(first_is_send ? kLatExchRecv : kLatExchSend, t3 - t2);
        lat_set(kLatExchAll, t4 - t0);
    }
    if (P) {
        ph->post_ns = static_cast<int64_t>(t1 - t0);
        ph->wait1_ns = static_cast<int64_t>(t2 - t1);
        ph->wait2_ns = static_cast<int64_t>(t3 - t2);
        ph->move_ns = static_cast<int64_t>(t4 - t3);
        ph->wait1_is_send = wc_s.opcode == IBV_WC_SEND;
    }
    bytes_[static_cast<size_t>(idx)] += send_len + recv_len;
    return idx;
}

void RailSet::ctrl_bytes(void* p, size_t n) {
    const bool L = lat_on();
    const uint64_t t0 = L ? now_ns() : 0;
    send(p, n, "ctrl");
    recv(p, n, "ctrl");
    if (L) lat_set(kLatCtrl, now_ns() - t0);
}

int RailSet::write(size_t off, size_t len) {
    const int idx = pick();
    Rail& r = *rails[static_cast<size_t>(idx)];
    return write_to(off, len, r.peer_mr.addr + off, r.peer_mr.rkey);
}

int RailSet::write_to(size_t off, size_t len, uint64_t raddr, uint32_t rkey) {
    const int idx = pick();
    Rail& r = *rails[static_cast<size_t>(idx)];
    ibv_wc wc{};
    const bool L = lat_on();
    const uint64_t t0 = L ? now_ns() : 0;
    post_send(r, IBV_WR_RDMA_WRITE, r.buf.mr, off, len, raddr, rkey, 0, true);
    const uint64_t t1 = L ? now_ns() : 0;
    wait_one(r, &wc, poll_slice_ns);
    if (L) {
        lat_set(kLatWritePre, t1 - t0);
        lat_set(kLatWriteCqe, now_ns() - t1);
    }
    bytes_[static_cast<size_t>(idx)] += len;
    return idx;
}

}  // namespace roce
