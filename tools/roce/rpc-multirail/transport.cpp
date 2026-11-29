#include "transport.h"
#include "log.h"

#ifdef _WIN32
#  define WIN32_LEAN_AND_MEAN
#  ifndef NOMINMAX
#     define NOMINMAX
#  endif
#  include <windows.h>
#  include <winsock2.h>
#else
#  include <arpa/inet.h>
#  include <sys/socket.h>
#  include <sys/types.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <netdb.h>
#  include <unistd.h>
#endif
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>

#ifdef GGML_RPC_RDMA
#  include <infiniband/verbs.h>
#  include <array>
#  include <cerrno>
#  include <chrono>
#  include <time.h>
#  ifndef _WIN32
#    include <poll.h>
#  endif
#  ifdef GGML_RPC_RDMA_APPLE
#    include "transport-apple.h"
#  endif
#endif // GGML_RPC_RDMA

#ifdef _WIN32
typedef SOCKET sockfd_t;
using ssize_t = __int64;
#else
typedef int sockfd_t;
#endif

#ifdef GGML_RPC_RDMA
static constexpr size_t RDMA_GID_SIZE = 16;            // RoCE GID / IB GID is always 16 bytes
using rdma_gid_t = std::array<uint8_t, RDMA_GID_SIZE>;
#endif // GGML_RPC_RDMA

#if defined(GGML_RPC_RDMA) && !defined(GGML_RPC_RDMA_APPLE)
// One SEND carries a 16-byte frame header plus up to RDMA_CHUNK payload bytes. Keeping the header
// in the same message as its payload means the rail a chunk travelled on is self-describing, so a
// chunk that had to be retried on the other rail can never be misread: there is nothing to correct.
static constexpr size_t RDMA_HDR        = 16;
static constexpr size_t RDMA_CHUNK      = 256 * 1024;   // payload bytes per send
static constexpr size_t RDMA_SLOT       = RDMA_CHUNK + RDMA_HDR;
// Pre-posted recv slots per rail. The wire protocol never has more than one message in flight
// (framed_send waits for each send completion before posting the next), so a deep ring buys
// nothing -- but it costs locked memory, and that budget is the difference between one rail and
// two: at depth 24 a single socket registers 262160 B + 24*262160 B per rail, i.e. 13.1 MB for
// two rails, and a host with the default RLIMIT_MEMLOCK of 8 MiB fails the second rail's
// registration with ENOMEM. Measured on 395-A: depth 8 -> both rails fit (4.7 MB), depth 24 ->
// "no second rail found on this device" on every connection (r6-mr2-a.txt).
static constexpr int    RDMA_RX_DEPTH   = 8;             // pre-posted recv slots per rail (2.1 MiB)
// How many out-of-order frames one socket may hold while the stream waits for the frame on the
// other rail. These are ordinary heap copies, not registered memory, and bounded on purpose: an
// unbounded park would hide a dead rail instead of failing over to it.
static constexpr int    RDMA_PARK_DEPTH = 16;
static constexpr uint32_t RDMA_FRAME_MAGIC = 0x524d4131u; // "RMA1"
// keep polling the CQ for this long after the last activity, then sleep until the next completion
static constexpr auto   RDMA_SPIN_TIME  = std::chrono::milliseconds(100);

// Transport capabilities ride in the unused high byte of the 24-byte caps blob: its psn field only
// ever uses 24 bits. An older peer leaves that byte zero, keeps the plain single-QP byte stream and
// stays compatible in both directions -- no wire format change, no caps size change.
static constexpr uint32_t RDMA_CAP_FRAME = 1u << 24;   // framed stream (header+payload per send)
static constexpr uint32_t RDMA_CAP_RAIL2 = 1u << 25;   // a second rail was probed locally
static constexpr uint32_t RDMA_PSN_MASK  = 0x00ffffffu;

struct rdma_frame {
    uint32_t magic;
    uint32_t len;   // payload bytes that follow in this message
    uint32_t seq;   // monotonic; diagnostics only, the stream is consumed strictly in order
    uint32_t rail;  // rail this frame was sent on
};
static_assert(sizeof(rdma_frame) == RDMA_HDR, "frame header must be exactly RDMA_HDR bytes");

// Second-rail parameters, exchanged over the primary rail once it is live (symmetric send+recv).
struct rdma_rail2_desc {
    uint32_t qpn;
    uint32_t psn;
    uint8_t  gid[RDMA_GID_SIZE];
};
static_assert(sizeof(rdma_rail2_desc) == 24, "rail2 descriptor is a fixed 24-byte message");

// Staging copies of early frames. A frame that arrives out of order is memcpy'd out of its recv
// slot and the slot is posted back to the sender right away, so the parked bytes cost heap instead
// of receive credits; holding the slot instead is what turned a mild skew between the two rails
// into an RNR that killed the QP (e3/artifacts/rpc-multirail.md §10).
struct rdma_park_pool {
    struct entry {
        uint8_t * p    = nullptr;
        bool      busy = false;
    };
    entry slot[RDMA_PARK_DEPTH];

    ~rdma_park_pool() { for (auto & e : slot) free(e.p); }

    uint8_t * acquire() {
        for (auto & e : slot) {
            if (e.busy) continue;
            if (!e.p) e.p = static_cast<uint8_t *>(aligned_alloc(4096, RDMA_SLOT));
            if (!e.p) return nullptr;
            e.busy = true;
            return e.p;
        }
        return nullptr;
    }

    void release(uint8_t * p) {
        for (auto & e : slot) {
            if (e.p == p) { e.busy = false; return; }
        }
    }
};

struct rdma_conn {
    struct ibv_context * ctx = nullptr;
    struct ibv_pd * pd  = nullptr;
    struct ibv_cq * scq = nullptr;   // send completions
    struct ibv_cq * rcq = nullptr;   // recv completions
    struct ibv_qp * qp  = nullptr;
    struct ibv_comp_channel * ch = nullptr; // CQ events, shared by both rails so an idle link sleeps

    // the second rail borrows ctx/pd/ch from the first; only these flags decide who frees what
    bool owns_ctx = true;
    bool owns_pd  = true;
    bool owns_ch  = true;

    int             port     = 1;
    int             gid_idx  = -1;
    enum ibv_mtu    path_mtu = IBV_MTU_1024;
    int             rail     = 0;
    bool            up       = true;

    std::chrono::steady_clock::time_point last_active; // last completion or posted send

    void          * tx_buf = nullptr;
    struct ibv_mr * tx_mr  = nullptr;

    void          * rx_buf = nullptr; // RDMA_RX_DEPTH × RDMA_SLOT contiguous
    struct ibv_mr * rx_mr  = nullptr;

    // received slot that is only partly consumed, so recv sizes need not match send sizes
    int             rx_cur  = -1;
    size_t          rx_off  = 0;
    size_t          rx_len  = 0;

    uint32_t        max_inline = 0;

    uint8_t * rx_slot(int i) const {
        return static_cast<uint8_t *>(rx_buf) + static_cast<size_t>(i) * RDMA_SLOT;
    }

    bool post_rx(int i) {
        struct ibv_sge sge = {};
        sge.addr   = (uintptr_t)rx_slot(i);
        sge.length = RDMA_SLOT;
        sge.lkey   = rx_mr->lkey;
        struct ibv_recv_wr wr = {}, * bad = nullptr;
        wr.wr_id   = (uint64_t)i;
        wr.sg_list = &sge;
        wr.num_sge = 1;
        const int rc = ibv_post_recv(qp, &wr, &bad);
        if (rc != 0) {
            LOG_ERROR("RDMA post_recv failed on rail %d slot %d: rc=%d errno=%d\n", rail, i, rc, errno);
            return false;
        }
        return true;
    }

    ~rdma_conn() {
        if (tx_mr) ibv_dereg_mr(tx_mr);
        if (rx_mr) ibv_dereg_mr(rx_mr);
        free(tx_buf);
        free(rx_buf);
        if (qp)  ibv_destroy_qp(qp);
        if (scq) ibv_destroy_cq(scq);
        if (rcq) ibv_destroy_cq(rcq);
        if (ch && owns_ch) ibv_destroy_comp_channel(ch);
        if (pd && owns_pd) ibv_dealloc_pd(pd);
        if (ctx && owns_ctx) ibv_close_device(ctx);
    }
};

// Local RDMA parameters captured during the probe phase and later consumed
// by the activate step after the remote side's caps arrive via HELLO.
struct rdma_local_info {
    uint32_t qpn     = 0;
    uint32_t psn     = 0;
    uint8_t  gid[RDMA_GID_SIZE] = {};
    uint8_t  ib_port = 0;
    int      gid_idx = 0;
    enum ibv_mtu path_mtu = IBV_MTU_1024;
};

struct rdma_caps {
    uint32_t qpn;
    uint32_t psn;
    uint8_t  gid[RDMA_GID_SIZE];
};

static_assert(sizeof(rdma_caps) == RPC_CONN_CAPS_SIZE, "rdma_caps must match conn_caps size");

// True for the IPv4 (v2 UDP-encapsulated) GID shape ::ffff:a.b.c.d, skipping loopback and
// link-local addresses, which never identify a rail.
static bool rdma_gid_ipv4(const uint8_t * gid, uint32_t * ipv4_be) {
    if (gid[10] != 0xff || gid[11] != 0xff) return false;
    if (gid[12] == 0 && gid[13] == 0 && gid[14] == 0 && gid[15] == 0) return false;
    if (gid[12] == 127) return false;
    if (gid[12] == 169 && gid[13] == 254) return false;
    if (ipv4_be) {
        *ipv4_be = ((uint32_t) gid[12] << 24) | ((uint32_t) gid[13] << 16) |
                   ((uint32_t) gid[14] <<  8) |  (uint32_t) gid[15];
    }
    return true;
}

#endif // GGML_RPC_RDMA && !GGML_RPC_RDMA_APPLE

struct socket_t::impl {
    impl(sockfd_t fd) : use_rdma(false), fd(fd) {}
    ~impl();
    bool send_data(const void * data, size_t size);
    bool recv_data(void * data, size_t size);
    bool flush();
    void get_caps(uint8_t * local_caps);
    void update_caps(const uint8_t * remote_caps);

#ifdef GGML_RPC_RDMA
    std::optional<rdma_gid_t> rdma_build_target_gid();

#  ifdef GGML_RPC_RDMA_APPLE
    std::unique_ptr<apple_rdma> rdma;
#  else
    bool rdma_probe();
    bool rdma_probe_rail2();
    bool rdma_conn_setup(rdma_conn * c, struct ibv_context * ctx, struct ibv_pd * pd,
                         struct ibv_comp_channel * ch, int port, int gid_idx,
                         enum ibv_mtu mtu, int rail);
    bool rdma_activate(rdma_conn * c, uint32_t remote_qpn, uint32_t remote_psn, const uint8_t * remote_gid);
    bool rdma_send_raw(rdma_conn * c, const void * data, size_t size);
    bool rdma_recv_raw(rdma_conn * c, void * data, size_t size);
    bool framed_send(const void * data, size_t size);
    bool framed_recv(void * data, size_t size);
    bool framed_emit(rdma_conn * c, const uint8_t * src, size_t len, uint32_t seq);
    bool rx_next_frame();
    rdma_conn * rail_for_chunk();
    bool tcp_peer_closed();
    bool rdma_poll(rdma_conn * c, struct ibv_cq * cq, struct ibv_wc * wc);
    bool rdma_poll_any(rdma_conn ** out, struct ibv_wc * wc);
    bool rdma_wait_event(rdma_conn * c);
    void rdma_drain_async(rdma_conn * c);

    std::unique_ptr<rdma_conn> rdma;   // rail 0, always present once probed
    std::unique_ptr<rdma_conn> rdma2;  // rail 1, optional (probed best effort)
    rdma_local_info            rdma_local  = {};
    rdma_local_info            rdma_local2 = {};
    rdma_conn *                rx_active = nullptr; // rail holding the partly consumed frame
    uint8_t *                  rx_active_stage = nullptr; // set when that frame was parked (heap copy)
    bool     framed    = false;   // both sides speak the header+payload framing
    bool     use_rail2 = false;   // rail 1 activated and usable
    uint32_t send_seq  = 0;       // chunk counter, also drives the rail alternation

    // Two rails are two completion queues polled in a fixed order, so a frame can be polled out of
    // sequence; frames are parked here until their seq comes up (see rx_next_frame()).
    struct rx_frame_ref {
        rdma_conn * c     = nullptr;
        int         slot  = -1;   // recv slot, already re-posted when stage is set
        size_t      len   = 0;    // payload bytes, header excluded
        uint32_t    seq   = 0;
        uint8_t *   stage = nullptr;
    };
    rx_frame_ref rx_parked[RDMA_PARK_DEPTH];
    int          rx_parked_n = 0;
    uint64_t     rx_parked_total = 0;  // diagnostics: how often the reorder path was taken
    uint32_t     rx_seq_next = 0;  // seq this socket expects next
    rdma_park_pool rx_park;
#  endif
#endif // GGML_RPC_RDMA
    bool     use_rdma;
    sockfd_t fd;
};

socket_t::impl::~impl() {
#ifdef GGML_RPC_RDMA
#  ifndef GGML_RPC_RDMA_APPLE
    rdma2.reset();   // borrows ctx/pd/ch from rail 0, so it has to be torn down first
#  endif
    rdma.reset();
#endif // GGML_RPC_RDMA
    LOG_DBG("[%s] closing socket %d\n", __func__, this->fd);
#ifdef _WIN32
    if (fd != INVALID_SOCKET) closesocket(this->fd);
#else
    if (fd >= 0) close(this->fd);
#endif
}

#ifdef GGML_RPC_RDMA

// A failed memory registration is the quietest way for the second rail to vanish, so the
// transport prints both the rlimit and the footprint it needed (see rdma_conn_setup below).
#include <sys/resource.h>
#include <cerrno>
#include <cstdio>

// Build a RoCE GID-shaped 16-byte target from a TCP socket's local address.
// Used to match the socket's local IP against the kernel's GID table so that
// a single memcmp handles IPv4, IPv4-mapped IPv6, and native IPv6 uniformly:
//   AF_INET                -> ::ffff:a.b.c.d  (bytes 10-11 = 0xff, last 4 = IPv4)
//   AF_INET6 (IPv4-mapped) -> ::ffff:a.b.c.d  (already in GID shape)
//   AF_INET6 (native v6)   -> the 16-byte IPv6 address as-is
// Returns std::nullopt on unsupported family or getsockname failure.
std::optional<rdma_gid_t> socket_t::impl::rdma_build_target_gid() {
    sockaddr_storage addr = {};
    socklen_t addr_len = sizeof(addr);
    if (getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &addr_len) != 0) {
        return std::nullopt;
    }
    rdma_gid_t target = {};
    if (addr.ss_family == AF_INET) {
        const auto * a = reinterpret_cast<const sockaddr_in *>(&addr);
        target[10] = 0xff;
        target[11] = 0xff;
        memcpy(&target[12], &a->sin_addr, 4);
        return target;
    }
    if (addr.ss_family == AF_INET6) {
        const auto * a = reinterpret_cast<const sockaddr_in6 *>(&addr);
        memcpy(target.data(), &a->sin6_addr, RDMA_GID_SIZE);
        return target;
    }
    return std::nullopt;
}

#ifndef GGML_RPC_RDMA_APPLE

bool socket_t::impl::tcp_peer_closed() {
    if (fd < 0) return false;
#ifndef _WIN32
    struct pollfd pfd = { fd, POLLIN | POLLRDHUP, 0 };
    int r = poll(&pfd, 1, 0);
    return r > 0 && (pfd.revents & (POLLHUP | POLLERR | POLLRDHUP));
#else
    return false;
#endif
}

// Locked memory left for one more rail, or RLIM_INFINITY. Registered memory is accounted
// against RLIMIT_MEMLOCK, and a failed registration is the least obvious way for a second
// rail to disappear, so both the limit and the footprint are worth printing.
static rlim_t rdma_memlock_soft() {
    struct rlimit rl = {};
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return 0;
    return rl.rlim_cur;
}

// Control-plane exchange over the TCP socket. A SEND that reaches a peer whose QP has not reached
// RTS yet is silently dropped by that HCA and only recovered by the requester's retransmission
// timer (timeout=14 -> 67 ms, doubling per retry): measured 250-450 ms per connection on BOTH
// sides when the second-rail descriptor went over rail 0 (e3/state/r6-srv-strace-slow.txt,
// r6-strace.txt). The control socket is open and idle at that point on both sides, so this is
// where a handshake belongs.
static bool ctl_send(sockfd_t fd, const void * data, size_t size) {
    const char * p = (const char *) data;
    size_t done = 0;
    while (done < size) {
        const ssize_t n = send(fd, p + done, size - done, 0);
        if (n <= 0) {
            LOG_ERROR("control send failed after %zu/%zu B (errno=%d)\n", done, size, errno);
            return false;
        }
        done += (size_t) n;
    }
    return true;
}

static bool ctl_recv(sockfd_t fd, void * data, size_t size) {
    char * p = (char *) data;
    size_t done = 0;
    while (done < size) {
        const ssize_t n = recv(fd, p + done, size - done, 0);
        if (n < 0) {
            LOG_ERROR("control recv failed after %zu/%zu B (errno=%d)\n", done, size, errno);
            return false;
        }
        if (n == 0) {
            LOG_ERROR("control recv: peer closed after %zu/%zu B\n", done, size);
            return false;
        }
        done += (size_t) n;
    }
    return true;
}

// Allocate the per-rail resources. ctx/pd/ch are passed in so the second rail can borrow the
// first one's device objects instead of opening the HCA twice.
bool socket_t::impl::rdma_conn_setup(rdma_conn * c, struct ibv_context * ctx, struct ibv_pd * pd,
                                     struct ibv_comp_channel * ch, int port, int gid_idx,
                                     enum ibv_mtu mtu, int rail) {
    c->ctx      = ctx;
    c->pd       = pd;
    c->ch       = ch;
    c->port     = port;
    c->gid_idx  = gid_idx;
    c->path_mtu = mtu;
    c->rail     = rail;

    // both CQs share one completion channel, so an idle link can sleep on a single fd
    c->scq = ibv_create_cq(ctx, 16, nullptr, ch, 0);
    c->rcq = ibv_create_cq(ctx, RDMA_RX_DEPTH + 4, nullptr, ch, 0);
    if (!c->scq || !c->rcq) {
        LOG_ERROR("RDMA rail %d: create_cq failed (scq=%p rcq=%p) errno=%d\n",
                  rail, (void *) c->scq, (void *) c->rcq, errno);
        return false;
    }

    ibv_qp_init_attr qia = {};
    qia.send_cq = c->scq;
    qia.recv_cq = c->rcq;
    qia.qp_type = IBV_QPT_RC;
    qia.cap.max_send_wr     = 4;
    qia.cap.max_recv_wr     = RDMA_RX_DEPTH + 4;
    qia.cap.max_send_sge    = 1;
    qia.cap.max_recv_sge    = 1;
    qia.cap.max_inline_data = 256;

    c->qp = ibv_create_qp(pd, &qia);
    if (!c->qp) {
        LOG_ERROR("RDMA rail %d: create_qp failed errno=%d (port=%d gid=%d)\n",
                  rail, errno, port, gid_idx);
        return false;
    }
    c->max_inline = qia.cap.max_inline_data;

    c->tx_buf = aligned_alloc(4096, RDMA_SLOT);
    c->rx_buf = aligned_alloc(4096, static_cast<size_t>(RDMA_RX_DEPTH) * RDMA_SLOT);
    if (!c->tx_buf || !c->rx_buf) {
        LOG_ERROR("RDMA rail %d: buffer allocation failed (tx=%p rx=%p)\n",
                  rail, c->tx_buf, c->rx_buf);
        return false;
    }

    const size_t tx_bytes = RDMA_SLOT;
    const size_t rx_bytes = static_cast<size_t>(RDMA_RX_DEPTH) * RDMA_SLOT;
    errno = 0;
    c->tx_mr = ibv_reg_mr(pd, c->tx_buf, tx_bytes, IBV_ACCESS_LOCAL_WRITE);
    const int tx_errno = errno;
    errno = 0;
    c->rx_mr = ibv_reg_mr(pd, c->rx_buf, rx_bytes,
                          IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE);
    const int rx_errno = errno;
    if (!c->tx_mr || !c->rx_mr) {
        const rlim_t lim = rdma_memlock_soft();
        char limbuf[32];
        if (lim == RLIM_INFINITY) {
            std::snprintf(limbuf, sizeof(limbuf), "unlimited");
        } else {
            std::snprintf(limbuf, sizeof(limbuf), "%llu", (unsigned long long) lim);
        }
        LOG_ERROR("RDMA rail %d: reg_mr failed (tx=%zu B errno=%d, rx=%zu B errno=%d, "
                  "this rail needs %zu B; RLIMIT_MEMLOCK soft=%s) -- raise the limit or lower "
                  "RDMA_RX_DEPTH, otherwise this rail silently disappears\n",
                  rail, tx_bytes, c->tx_mr ? 0 : tx_errno, rx_bytes, c->rx_mr ? 0 : rx_errno,
                  tx_bytes + rx_bytes, limbuf);
        return false;
    }
    return true;
}

// Rail 0: find the GID that matches the local TCP address the RPC connection arrived on. Ports are
// searched in order rather than assuming port 1 -- a two-rail host reaches port 2 through its own
// address, and hardcoding port 1 silently demotes those connections to TCP.
bool socket_t::impl::rdma_probe() {
    const char * dev_env = std::getenv("GGML_RDMA_DEV");
    const char * gid_env = std::getenv("GGML_RDMA_GID");

    auto target_gid = rdma_build_target_gid();
    if (!target_gid) {
        return false;
    }

    int num_devs = 0;
    ibv_device ** devs = ibv_get_device_list(&num_devs);
    if (!devs || num_devs == 0) return false;

    ibv_context * ibctx    = nullptr;
    struct ibv_pd * ibpd   = nullptr;
    const char * matched_dev = nullptr;
    int  match_port = 1;
    int  match_gid  = -1;
    int  match_version = IBV_GID_TYPE_IB;
    enum ibv_mtu match_mtu = IBV_MTU_1024;
    const int explicit_gid = gid_env ? atoi(gid_env) : -1;

    for (int d = 0; d < num_devs && !ibctx; d++) {
        const char * dn = ibv_get_device_name(devs[d]);
        if (dev_env && strcmp(dev_env, dn) != 0) continue;

        ibv_context * ctx = ibv_open_device(devs[d]);
        if (!ctx) continue;

        struct ibv_device_attr da = {};
        if (ibv_query_device(ctx, &da) != 0) { ibv_close_device(ctx); continue; }

        // GGML_RDMA_GID pins an index, which is only meaningful on port 1
        const int last_port = explicit_gid >= 0 ? 1 : (int) da.phys_port_cnt;
        for (int p = 1; p <= last_port && !ibctx; p++) {
            struct ibv_port_attr pa = {};
            if (ibv_query_port(ctx, (uint8_t) p, &pa) != 0) continue;
            if (pa.state != IBV_PORT_ACTIVE) continue;

            int found_gid = -1;
            int found_version = IBV_GID_TYPE_IB;
            if (explicit_gid >= 0) {
                ibv_gid_entry entry = {};
                if (ibv_query_gid_ex(ctx, (uint8_t) p, explicit_gid, &entry, 0) != 0) continue;
                found_gid = explicit_gid;
                found_version = entry.gid_type;
            } else {
                // Prefer RoCE v2 (UDP/IP, L3-routable) over v1 (raw Ethernet, same-L2 only)
                int v2_idx = -1;
                int v1_idx = -1;
                for (int i = 0; i < pa.gid_tbl_len; i++) {
                    ibv_gid_entry entry = {};
                    if (ibv_query_gid_ex(ctx, (uint8_t) p, i, &entry, 0) != 0) continue;
                    if (memcmp(entry.gid.raw, target_gid->data(), RDMA_GID_SIZE) != 0) continue;
                    if (entry.gid_type == IBV_GID_TYPE_ROCE_V2 && v2_idx < 0) {
                        v2_idx = i;
                    } else if (entry.gid_type == IBV_GID_TYPE_ROCE_V1 && v1_idx < 0) {
                        v1_idx = i;
                    }
                }
                if (v2_idx >= 0) {
                    found_gid = v2_idx;
                    found_version = IBV_GID_TYPE_ROCE_V2;
                } else if (v1_idx >= 0) {
                    found_gid = v1_idx;
                    found_version = IBV_GID_TYPE_ROCE_V1;
                }
            }
            if (found_gid < 0) continue;

            ibpd = ibv_alloc_pd(ctx);
            if (!ibpd) continue;

            ibctx        = ctx;
            match_port   = p;
            match_gid    = found_gid;
            match_version = found_version;
            match_mtu    = pa.active_mtu;
            matched_dev  = dn;
        }
        if (!ibctx) ibv_close_device(ctx);
    }
    ibv_free_device_list(devs);
    if (!ibctx) return false;

    rdma_local.ib_port  = (uint8_t) match_port;
    rdma_local.gid_idx  = match_gid;
    rdma_local.path_mtu = match_mtu;

    rdma = std::make_unique<rdma_conn>();
    rdma->ch = ibv_create_comp_channel(ibctx);
    if (!rdma->ch) return false;

    if (!rdma_conn_setup(rdma.get(), ibctx, ibpd, rdma->ch, match_port, match_gid, match_mtu, 0)) {
        return false;
    }

    ibv_gid local_gid;
    if (ibv_query_gid(ibctx, (uint8_t) match_port, match_gid, &local_gid) != 0) return false;

    rdma_local.qpn = rdma->qp->qp_num;
    rdma_local.psn = rdma->qp->qp_num & 0xffffff;
    memcpy(&rdma_local.gid, &local_gid, RDMA_GID_SIZE);

    const char * ver_str = "";
    if (match_version == IBV_GID_TYPE_ROCE_V2) {
        ver_str = " RoCEv2";
    } else if (match_version == IBV_GID_TYPE_ROCE_V1) {
        ver_str = " RoCEv1";
    }
    LOG_INFO("RDMA probed: dev=%s port=%d gid=%d%s qpn=%u inline=%u\n",
                  matched_dev, match_port, match_gid, ver_str, rdma_local.qpn, rdma->max_inline);
    return true;
}

// Rail 1: another ACTIVE port of the same HCA with a RoCE v2 IPv4 GID that is not the one rail 0
// already uses. Best effort -- returning false just means the connection stays single rail.
bool socket_t::impl::rdma_probe_rail2() {
    if (std::getenv("GGML_RPC_NO_RAIL2")) {
        LOG_DBG("[%s] GGML_RPC_NO_RAIL2 set, single rail only\n", __func__);
        return false;
    }
    if (!rdma || !rdma->ctx) return false;

    struct ibv_device_attr da = {};
    if (ibv_query_device(rdma->ctx, &da) != 0) return false;
    if (da.phys_port_cnt < 2) return false;

    {
        const rlim_t lim = rdma_memlock_soft();
        char limbuf[32];
        if (lim == RLIM_INFINITY) std::snprintf(limbuf, sizeof(limbuf), "unlimited");
        else std::snprintf(limbuf, sizeof(limbuf), "%llu", (unsigned long long) lim);
        LOG_DBG("[%s] ports=%u memlock soft=%s, per rail needs %zu B, two rails %zu B\n",
                __func__, da.phys_port_cnt, limbuf,
                (size_t) RDMA_SLOT + (size_t) RDMA_RX_DEPTH * RDMA_SLOT,
                2 * ((size_t) RDMA_SLOT + (size_t) RDMA_RX_DEPTH * RDMA_SLOT));
    }

    uint32_t primary_ip = 0;
    {
        ibv_gid g = {};
        if (ibv_query_gid(rdma->ctx, (uint8_t) rdma->port, rdma->gid_idx, &g) != 0) return false;
        rdma_gid_ipv4(g.raw, &primary_ip);
    }

    for (int p = 1; p <= (int) da.phys_port_cnt; p++) {
        if (p == rdma->port) continue;
        struct ibv_port_attr pa = {};
        if (ibv_query_port(rdma->ctx, (uint8_t) p, &pa) != 0) continue;
        if (pa.state != IBV_PORT_ACTIVE) continue;
        for (int i = 0; i < pa.gid_tbl_len; i++) {
            ibv_gid_entry entry = {};
            if (ibv_query_gid_ex(rdma->ctx, (uint8_t) p, i, &entry, 0) != 0) continue;
            if (entry.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
            uint32_t ip = 0;
            if (!rdma_gid_ipv4(entry.gid.raw, &ip)) continue;
            if (ip == primary_ip) continue;

            auto c = std::make_unique<rdma_conn>();
            c->owns_ctx = false;
            c->owns_pd  = false;
            c->owns_ch  = false;
            if (!rdma_conn_setup(c.get(), rdma->ctx, rdma->pd, rdma->ch, p, i, pa.active_mtu, 1)) {
                LOG_WARN("second rail setup failed on port %d gid %d, staying on rail 0\n", p, i);
                continue;
            }
            ibv_gid lg = {};
            if (ibv_query_gid(rdma->ctx, (uint8_t) p, i, &lg) != 0) continue;

            rdma_local2.ib_port  = (uint8_t) p;
            rdma_local2.gid_idx  = i;
            rdma_local2.path_mtu = pa.active_mtu;
            rdma_local2.qpn      = c->qp->qp_num;
            rdma_local2.psn      = c->qp->qp_num & 0xffffff;
            memcpy(rdma_local2.gid, &lg, RDMA_GID_SIZE);

            rdma2 = std::move(c);
            LOG_INFO("RDMA rail2 probed: port=%d gid=%d qpn=%u mtu=%d\n",
                     p, i, rdma_local2.qpn, 128 << pa.active_mtu);
            return true;
        }
    }
    LOG_INFO("second rail unavailable: no other ACTIVE port of this HCA exposes a distinct "
             "RoCE v2 IPv4 GID (primary port=%d)\n", rdma->port);
    return false;
}

// Phase 2: Given remote QPN/PSN/GID, transition the QP: RESET->INIT->pre-post->RTR->RTS.
// On success, the connection is live and ready for rdma_send_raw/rdma_recv_raw.
bool socket_t::impl::rdma_activate(rdma_conn * c, uint32_t remote_qpn, uint32_t remote_psn, const uint8_t * remote_gid) {
    // RESET -> INIT
    {
        struct ibv_qp_attr a = {};
        a.qp_state        = IBV_QPS_INIT;
        a.port_num        = (uint8_t) c->port;
        a.pkey_index      = 0;
        a.qp_access_flags = IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ | IBV_ACCESS_LOCAL_WRITE;
        if (ibv_modify_qp(c->qp, &a,
                IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
            return false;
        }
    }

    for (int i = 0; i < RDMA_RX_DEPTH; i++) {
        if (!c->post_rx(i)) return false;
    }

    // INIT -> RTR
    {
        struct ibv_qp_attr a = {};
        a.qp_state           = IBV_QPS_RTR;
        a.path_mtu           = c->path_mtu;
        a.dest_qp_num        = remote_qpn;
        a.rq_psn             = remote_psn;
        a.max_dest_rd_atomic = 1;
        // 14 = 1.28 ms per RNR retry, rnr_retry=7 below: about 9 ms of "the peer has no receive
        // slot yet" is survivable. The old value (1 = 0.01 ms) gave ~70 us, which a busy receiver
        // cannot honour, and an exhausted RNR budget is not a retry -- it is a QP in error state,
        // i.e. the rail is gone for the rest of the connection (rpc-multirail.md §10).
        a.min_rnr_timer      = 14;
        a.ah_attr.is_global  = 1;
        memcpy(&a.ah_attr.grh.dgid, remote_gid, RDMA_GID_SIZE);
        a.ah_attr.grh.hop_limit  = 1;
        a.ah_attr.grh.sgid_index = (uint8_t) c->gid_idx;
        a.ah_attr.dlid       = 0;
        a.ah_attr.port_num   = (uint8_t) c->port;
        if (ibv_modify_qp(c->qp, &a,
                IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
            return false;
        }
    }

    // RTR -> RTS
    {
        struct ibv_qp_attr a = {};
        a.qp_state      = IBV_QPS_RTS;
        // Timeout 12 = 16.8 ms per local-ack retry, retry_cnt 7. Round 8 tried 10 (4.2 ms) to make
        // a pulled cable surface faster: the failover detection did not move (4.19-4.25 s vs
        // 4.36 s), and ibv_query_qp on this driver reports timeout=16 no matter what is requested
        // (e3/state/r8-f4-run.txt), so the requested value is not what the hardware arms. Back to
        // 12: the number that was actually in the round-7 build, no behaviour change without gain.
        a.timeout       = 12;
        a.retry_cnt     = 7;
        a.rnr_retry     = 7;
        a.sq_psn        = (uint32_t) (c->qp->qp_num & 0xffffff);
        a.max_rd_atomic = 1;
        if (ibv_modify_qp(c->qp, &a,
                IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
            return false;
        }
        // read back what the driver applied: an A/B on `timeout` means nothing if the value is
        // clamped silently (round 8 measured no change in failover detection after 12 -> 10)
        struct ibv_qp_attr eff = {};
        struct ibv_qp_init_attr eff_init = {};
        if (ibv_query_qp(c->qp, &eff, IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY,
                         &eff_init) != 0) {
            LOG_ERROR("RDMA query_qp failed on rail %d: errno=%d\n", c->rail, errno);
        } else if (eff.timeout != a.timeout) {
            LOG_WARN("RDMA rail %d: asked for timeout=%d, driver reports %d\n",
                     c->rail, a.timeout, eff.timeout);
        } else {
            LOG_INFO("RDMA rail %d: effective timeout=%d retry_cnt=%d rnr_retry=%d\n",
                     c->rail, eff.timeout, eff.retry_cnt, eff.rnr_retry);
        }
    }

    c->last_active = std::chrono::steady_clock::now();

    LOG_INFO("RDMA activated: rail=%d qpn=%u->%u mtu=%d rx_depth=%d\n",
                  c->rail, c->qp->qp_num, remote_qpn, 128 << c->path_mtu, RDMA_RX_DEPTH);
    return true;
}

// Sleep until the shared completion channel has an event or the TCP peer closes.
bool socket_t::impl::rdma_wait_event(rdma_conn * c) {
    struct ibv_comp_channel * ch = c ? c->ch : (rdma ? rdma->ch : nullptr);
    if (!ch) return false;
    // POLLHUP and POLLERR are always reported, the TCP socket carries no data after the RDMA upgrade
    struct pollfd pfds[2] = {
        { ch->fd,   POLLIN,    0 },
        { fd,       POLLRDHUP, 0 },
    };
    if (poll(pfds, 2, -1) < 0) {
        const int e = errno;
        if (e == EINTR) return true;
        LOG_ERROR("RDMA wait_event poll failed: errno=%d\n", e);
        return false;
    }
    if (pfds[1].revents & (POLLHUP | POLLERR | POLLRDHUP)) {
        LOG_ERROR("RDMA wait_event: control socket hung up (revents=0x%x)\n", pfds[1].revents);
        return false;
    }
    if (pfds[0].revents & POLLIN) {
        struct ibv_cq * ev_cq  = nullptr;
        void          * ev_ctx = nullptr;
        if (ibv_get_cq_event(ch, &ev_cq, &ev_ctx) != 0) {
            LOG_ERROR("RDMA ibv_get_cq_event failed: errno=%d\n", errno);
            return false;
        }
        ibv_ack_cq_events(ev_cq, 1);
    }
    return true;
}

// Drain the context's asynchronous events. Nothing in this transport used to read them, so a QP
// that died mid-stream (RNR budget exhausted, retry exceeded, link reset) went silent instead of
// being reported. The fd is non-blocking, but poll() first so a driver that leaves it blocking
// cannot wedge the data path.
void socket_t::impl::rdma_drain_async(rdma_conn * c) {
    if (!c || !c->ctx) return;
    for (int i = 0; i < 8; i++) {
        struct pollfd pfd = { c->ctx->async_fd, POLLIN, 0 };
        if (poll(&pfd, 1, 0) <= 0) return;
        struct ibv_async_event ev = {};
        if (ibv_get_async_event(c->ctx, &ev) != 0) return;

        bool fatal = false;
        int  rail  = -1;
        switch (ev.event_type) {
            case IBV_EVENT_QP_FATAL:
            case IBV_EVENT_QP_REQ_ERR:
            case IBV_EVENT_QP_ACCESS_ERR:
            case IBV_EVENT_PATH_MIG_ERR:
            case IBV_EVENT_CQ_ERR:
                fatal = true;
                break;
            default:
                break;
        }
        bool qp_event = false;
        switch (ev.event_type) {
            case IBV_EVENT_QP_FATAL:
            case IBV_EVENT_QP_REQ_ERR:
            case IBV_EVENT_QP_ACCESS_ERR:
            case IBV_EVENT_COMM_EST:
            case IBV_EVENT_SQ_DRAINED:
            case IBV_EVENT_PATH_MIG:
            case IBV_EVENT_PATH_MIG_ERR:
            case IBV_EVENT_QP_LAST_WQE_REACHED:
                qp_event = true;
                break;
            default:
                break;
        }
        if (qp_event) {
            if (ev.element.qp == c->qp) {
                rail = c->rail;
            } else if (rdma2 && ev.element.qp == rdma2->qp) {
                rail = 1;
            } else if (rdma && ev.element.qp == rdma->qp) {
                rail = 0;
            }
        }
        ibv_ack_async_event(&ev);

        if (rail >= 0) {
            if (fatal) {
                rdma_conn * r = (rail == 1) ? rdma2.get() : rdma.get();
                r->up = false;
                LOG_ERROR("RDMA async event on rail %d: %s -- this rail is dead for the rest of "
                          "the connection\n", rail, ibv_event_type_str(ev.event_type));
            } else {
                LOG_WARN("RDMA async event on rail %d: %s\n", rail,
                         ibv_event_type_str(ev.event_type));
            }
        } else if (fatal) {
            LOG_ERROR("RDMA async event (no rail match): %s\n", ibv_event_type_str(ev.event_type));
        } else {
            LOG_DBG("RDMA async event: %s\n", ibv_event_type_str(ev.event_type));
        }
    }
}

bool socket_t::impl::rdma_poll(rdma_conn * c, struct ibv_cq * cq, struct ibv_wc * wc) {
    bool armed = false;
    for (uint64_t s = 1; ; s++) {
        int n = ibv_poll_cq(cq, 1, wc);
        if (n > 0) {
            c->last_active = std::chrono::steady_clock::now();
            if (wc->status != IBV_WC_SUCCESS) {
                rdma_drain_async(c);
                LOG_ERROR("RDMA CQ wc error: rail=%d status=%d (%s) opcode=%d wr_id=%llu "
                          "vendor_err=0x%x\n",
                    c->rail, wc->status, ibv_wc_status_str(wc->status), wc->opcode,
                    (unsigned long long) wc->wr_id, wc->vendor_err);
            }
            return wc->status == IBV_WC_SUCCESS;
        }
        if (n < 0) return false;
        if (armed) {
            // armed and still empty: sleep until the next completion
            if (!rdma_wait_event(c)) {
                return false;
            }
            armed = false;
            continue;
        }
        // spin while the connection is busy, arm the CQ once it has been idle for RDMA_SPIN_TIME
        // a completion that arrives before arming raises no event, so poll once more after arming
        if (c->ch && (s & 0x3FF) == 0 && std::chrono::steady_clock::now() - c->last_active > RDMA_SPIN_TIME) {
            rdma_drain_async(c);
            if (ibv_req_notify_cq(cq, 0) != 0) {
                return false;
            }
            armed = true;
            continue;
        }
        if ((s & 0xFFFFF) == 0) {
            if (tcp_peer_closed()) {
                return false;
            }
        }
    }
}

// Receive from whichever rail has a completion. As of the seq-ordering fix this only picks the
// next frame to hand to rx_next_frame(); the ordered stream itself is assembled there.
bool socket_t::impl::rdma_poll_any(rdma_conn ** out, struct ibv_wc * wc) {
    rdma_conn * rails[2] = { rdma.get(), rdma2 ? rdma2.get() : nullptr };
    const int nrails = rails[1] && use_rail2 ? 2 : 1;
    bool armed = false;
    for (uint64_t s = 1; ; s++) {
        for (int i = 0; i < nrails; i++) {
            rdma_conn * c = rails[i];
            if (!c || !c->rcq || !c->up) continue;
            int n = ibv_poll_cq(c->rcq, 1, wc);
            if (n > 0) {
                c->last_active = std::chrono::steady_clock::now();
                if (wc->status != IBV_WC_SUCCESS) {
                    rdma_drain_async(c);
                    LOG_ERROR("RDMA CQ wc error on rail %d: status=%d (%s) opcode=%d wr_id=%llu "
                              "vendor_err=0x%x\n",
                              c->rail, wc->status, ibv_wc_status_str(wc->status), wc->opcode,
                              (unsigned long long) wc->wr_id, wc->vendor_err);
                    // A dead second rail must not kill the stream. Everything that was in flight on
                    // it is lost, but the sender learns the same thing from its own failed send and
                    // re-posts that chunk on rail 0, so consuming rail 0 in seq order still works.
                    // Measured before this change: a mid-stream `ip link set enp101s0d1 down` did
                    // exactly this flush on rail 1 and the abort came from here, two lines below
                    // the successful "marking rail 1 down" on the other side (r7-failover2.txt).
                    if (c->rail != 0 && rdma && rdma->up) {
                        LOG_WARN("rail %d is unusable (flush/retry error), continuing on rail 0\n",
                                 c->rail);
                        c->up = false;
                        continue;
                    }
                    return false;
                }
                *out = c;
                return true;
            }
            if (n < 0) {
                LOG_ERROR("RDMA ibv_poll_cq failed on rail %d\n", c->rail);
                return false;
            }
        }
        if (armed) {
            if (!rdma_wait_event(nullptr)) return false;
            armed = false;
            continue;
        }
        if (rdma->ch && (s & 0x3FF) == 0) {
            bool idle = true;
            for (int i = 0; i < nrails; i++) {
                if (rails[i] && std::chrono::steady_clock::now() - rails[i]->last_active <= RDMA_SPIN_TIME) {
                    idle = false;
                }
            }
            if (idle) {
                bool ok = true;
                for (int i = 0; i < nrails; i++) {
                    if (!rails[i] || !rails[i]->up) continue;
                    rdma_drain_async(rails[i]);
                    if (rails[i]->rcq && ibv_req_notify_cq(rails[i]->rcq, 0) != 0) {
                        LOG_ERROR("RDMA ibv_req_notify_cq failed on rail %d\n", rails[i]->rail);
                        ok = false;
                    }
                }
                if (!ok) return false;
                armed = true;
                continue;
            }
        }
        if ((s & 0xFFFFF) == 0) {
            if (tcp_peer_closed()) {
                LOG_ERROR("RDMA recv: control socket closed by peer while waiting on %d rail(s)\n", nrails);
                return false;
            }
        }
    }
}

// Unframed byte stream on one rail: the pre-multirail behaviour, still used by peers that do not
// advertise RDMA_CAP_FRAME and by the second-rail descriptor exchange.
bool socket_t::impl::rdma_send_raw(rdma_conn * c, const void * data, size_t size) {
    const uint8_t * src = (const uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        size_t chunk = std::min(rem, RDMA_CHUNK);

        struct ibv_sge sge = {};
        struct ibv_send_wr wr = {}, * bad = nullptr;
        wr.opcode  = IBV_WR_SEND;
        wr.sg_list = &sge;
        wr.num_sge = 1;

        if (chunk <= c->max_inline) {
            sge.addr   = (uintptr_t)src;
            sge.length = chunk;
            wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        } else {
            memcpy(c->tx_buf, src, chunk);
            sge.addr   = (uintptr_t)c->tx_buf;
            sge.length = chunk;
            sge.lkey   = c->tx_mr->lkey;
            wr.send_flags = IBV_SEND_SIGNALED;
        }

        if (ibv_post_send(c->qp, &wr, &bad) != 0) return false;
        c->last_active = std::chrono::steady_clock::now();
        struct ibv_wc wc;
        if (!rdma_poll(c, c->scq, &wc)) return false;

        src += chunk;
        rem -= chunk;
    }
    return true;
}

bool socket_t::impl::rdma_recv_raw(rdma_conn * c, void * data, size_t size) {
    uint8_t * dst = (uint8_t *)data;
    size_t rem = size;
    while (rem > 0) {
        if (c->rx_cur < 0) {
            struct ibv_wc wc;
            if (!rdma_poll(c, c->rcq, &wc)) return false;

            c->rx_cur = (int)wc.wr_id;
            c->rx_off = 0;
            c->rx_len = wc.byte_len;
        }

        size_t got = std::min(rem, c->rx_len - c->rx_off);
        memcpy(dst, c->rx_slot(c->rx_cur) + c->rx_off, got);
        c->rx_off += got;

        // repost the slot only once it is fully consumed
        if (c->rx_off == c->rx_len) {
            if (!c->post_rx(c->rx_cur)) return false;
            c->rx_cur = -1;
        }

        dst += got;
        rem -= got;
    }
    return true;
}

// Emit one header+payload message on the given rail. The header names the rail it was physically
// posted on, so the receiver never has to guess where a chunk is.
bool socket_t::impl::framed_emit(rdma_conn * c, const uint8_t * src, size_t len, uint32_t seq) {
    rdma_frame h = {};
    h.magic = RDMA_FRAME_MAGIC;
    h.len   = (uint32_t) len;
    h.seq   = seq;
    h.rail  = (uint32_t) c->rail;

    struct ibv_sge sge = {};
    struct ibv_send_wr wr = {}, * bad = nullptr;
    wr.opcode  = IBV_WR_SEND;
    wr.sg_list = &sge;
    wr.num_sge = 1;

    if (RDMA_HDR + len <= c->max_inline) {
        uint8_t inl[512];
        if (RDMA_HDR + len > sizeof(inl)) return false;
        memcpy(inl, &h, RDMA_HDR);
        memcpy(inl + RDMA_HDR, src, len);
        sge.addr   = (uintptr_t) inl;
        sge.length = RDMA_HDR + len;
        wr.send_flags = IBV_SEND_SIGNALED | IBV_SEND_INLINE;
        const int rc = ibv_post_send(c->qp, &wr, &bad);
        if (rc != 0) {
            LOG_ERROR("RDMA post_send(inline) failed on rail %d len=%zu: rc=%d errno=%d\n",
                      c->rail, RDMA_HDR + len, rc, errno);
            return false;
        }
    } else {
        memcpy(c->tx_buf, &h, RDMA_HDR);
        memcpy((uint8_t *) c->tx_buf + RDMA_HDR, src, len);
        sge.addr   = (uintptr_t) c->tx_buf;
        sge.length = RDMA_HDR + len;
        sge.lkey   = c->tx_mr->lkey;
        wr.send_flags = IBV_SEND_SIGNALED;
        const int rc = ibv_post_send(c->qp, &wr, &bad);
        if (rc != 0) {
            LOG_ERROR("RDMA post_send failed on rail %d len=%zu: rc=%d errno=%d\n",
                      c->rail, RDMA_HDR + len, rc, errno);
            return false;
        }
    }

    c->last_active = std::chrono::steady_clock::now();
    struct ibv_wc wc;
    return rdma_poll(c, c->scq, &wc);
}

// Alternate rails per chunk. Both rails share the HCA's PCIe link, so this is about spreading
// queueing and surviving a failure, not about adding bandwidth (measured: 27.58 vs 27.76 Gb/s).
rdma_conn * socket_t::impl::rail_for_chunk() {
    // Striping is ON by default (owner decision 2026-11-30, ADR-0018 addendum 6). It used to be
    // opt-in while the give-up bound was one frame too small; that was fixed, and two gates then
    // ran it green: 30 legs / 390 connections with byte-identical payloads on both ends
    // (addendum 4, request direction) and 3 more legs with identical get digests (addendum 5,
    // response direction), including legs with a rail physically down.
    // Turn it off with GGML_RPC_NO_STRIPE=1 (or GGML_RPC_STRIPE=0) to get the old behaviour:
    // every payload stays on the rail the RPC connection arrived on, both rails still monitored.
    static const bool stripe = [] {
        const char * off = std::getenv("GGML_RPC_NO_STRIPE");
        if (off != nullptr && off[0] != '0') {
            return false;
        }
        const char * on = std::getenv("GGML_RPC_STRIPE");
        if (on != nullptr && (on[0] == '0' || on[0] == 'n' || on[0] == 'N')) {
            return false;
        }
        return true;
    }();
    if (!stripe) {
        return rdma.get();
    }
    if (rdma2 && use_rail2 && rdma2->up && (send_seq & 1u) == 1u) {
        return rdma2.get();
    }
    return rdma.get();
}

bool socket_t::impl::framed_send(const void * data, size_t size) {
    const uint8_t * src = (const uint8_t *) data;
    size_t rem = size;
    while (rem > 0) {
        size_t chunk = std::min(rem, RDMA_CHUNK);
        rdma_conn * c = rail_for_chunk();
        if (!framed_emit(c, src, chunk, send_seq)) {
            if (c->rail == 0) {
                LOG_ERROR("RDMA send failed on the primary rail\n");
                return false;
            }
            // the chunk never landed: retry it on the primary and stop using this rail
            LOG_WARN("RDMA send failed on rail %d, retrying on rail 0 and marking rail %d down\n",
                     c->rail, c->rail);
            c->up = false;
            if (!framed_emit(rdma.get(), src, chunk, send_seq)) return false;
        }
        src += chunk;
        rem -= chunk;
        send_seq++;
    }
    return true;
}

// Take the next frame in seq order, parking anything that arrives early.
//
// One rail is a single FIFO and needs no reordering. Two rails are two completion queues that
// rdma_poll_any() scans in a fixed order (rail 0 first), while the sender alternates writes
// between them and only waits for the send completion -- i.e. for the peer's HCA to take the
// message into a posted slot, not for the peer to consume it. Any hiccup on the receiving side
// therefore leaves the rail 0 queue ahead of the rail 1 queue and the payloads interleave:
// measured with GGML_RPC_STRIPE=1, a 80.60 MiB SET_TENSOR desyncs and a GET_DEVICE_MEMORY
// response size comes back as 128693673984 instead of 16 (e3/state/r6-3rounds-stripe.txt).
//
// A frame that is early is parked and the expected one is polled for next.
//
// The parked bytes are copied out of the recv slot and the slot is posted back immediately. Holding
// the slot instead -- which is what this did first -- turns a mild skew between the rails into a
// deadlock: the parked frames consume the sender's receive credits, the rail that is behind
// eventually gets an RNR, and with a 70 us RNR budget that is not a retry but a QP in error state.
// Measured with GGML_RPC_STRIPE=1: a 80.60 MiB SET_TENSOR died at seq 13 with 7 frames parked
// (e3/state/r6-3rounds-stripe2.txt, r7-b-x1-err.txt), i.e. exactly at the ring boundary.
bool socket_t::impl::rx_next_frame() {
    for (;;) {
        for (int i = 0; i < rx_parked_n; i++) {
            if (rx_parked[i].seq != rx_seq_next) continue;
            rdma_conn *  c     = rx_parked[i].c;
            const size_t len   = rx_parked[i].len;
            uint8_t *    stage = rx_parked[i].stage;
            rx_parked[i] = rx_parked[--rx_parked_n];
            c->rx_cur = -1;          // the bytes are in the staging copy, no slot is held
            c->rx_off = RDMA_HDR;
            c->rx_len = RDMA_HDR + len;
            rx_active = c;
            rx_active_stage = stage;
            return true;
        }

        rdma_conn * c = nullptr;
        struct ibv_wc wc;
        if (!rdma_poll_any(&c, &wc)) return false;

        const int slot = (int) wc.wr_id;
        rdma_frame h = {};
        memcpy(&h, c->rx_slot(slot), RDMA_HDR);
        if (h.magic != RDMA_FRAME_MAGIC || h.len > RDMA_CHUNK || RDMA_HDR + h.len > wc.byte_len) {
            LOG_ERROR("RDMA frame desync on rail %d: magic=0x%x len=%u byte_len=%u seq=%u "
                      "(expected seq %u, %d parked)\n",
                      c->rail, h.magic, h.len, wc.byte_len, h.seq, rx_seq_next, rx_parked_n);
            return false;
        }
        if (h.seq == rx_seq_next) {
            c->rx_cur = slot;
            c->rx_off = RDMA_HDR;
            c->rx_len = RDMA_HDR + h.len;
            rx_active = c;
            rx_active_stage = nullptr;
            return true;
        }
        if (h.seq < rx_seq_next) {
            LOG_ERROR("RDMA frame out of sequence on rail %d: seq=%u, expected %u, %d parked "
                      "(already consumed, the stream cannot be resynchronised)\n",
                      c->rail, h.seq, rx_seq_next, rx_parked_n);
            return false;
        }
        uint8_t * stage = rx_park.acquire();
        if (!stage) {
            LOG_ERROR("RDMA park pool exhausted on rail %d: seq=%u, expected %u, %d parked "
                      "(giving up, the stream cannot be resynchronised)\n",
                      c->rail, h.seq, rx_seq_next, rx_parked_n);
            return false;
        }
        memcpy(stage, c->rx_slot(slot), RDMA_HDR + h.len);
        if (!c->post_rx(slot)) {
            rx_park.release(stage);
            return false;
        }
        rx_frame_ref & ref = rx_parked[rx_parked_n++];
        ref = rx_frame_ref{};
        ref.c     = c;
        ref.len   = h.len;
        ref.seq   = h.seq;
        ref.stage = stage;
        // proves the reorder path is exercised (and shows the skew) without logging every frame
        if (rx_parked_total == 0 || (rx_parked_total & 0xff) == 0) {
            LOG_DBG("[%s] parked seq=%u from rail %d, waiting for seq %u (%u B, parked=%d)\n",
                    __func__, h.seq, c->rail, rx_seq_next, (unsigned) h.len, rx_parked_n);
        }
        rx_parked_total++;
    }
}

bool socket_t::impl::framed_recv(void * data, size_t size) {
    uint8_t * dst = (uint8_t *) data;
    size_t rem = size;
    while (rem > 0) {
        if (rx_active == nullptr) {
            if (!rx_next_frame()) return false;
        }

        const uint8_t * base = rx_active_stage ? rx_active_stage : rx_active->rx_slot(rx_active->rx_cur);
        size_t got = std::min(rem, rx_active->rx_len - rx_active->rx_off);
        memcpy(dst, base + rx_active->rx_off, got);
        rx_active->rx_off += got;

        if (rx_active->rx_off == rx_active->rx_len) {
            if (rx_active_stage) {
                rx_park.release(rx_active_stage);   // the slot was already posted back when parked
                rx_active_stage = nullptr;
            } else if (!rx_active->post_rx(rx_active->rx_cur)) {
                return false;
            }
            rx_active->rx_cur = -1;
            rx_active = nullptr;
            rx_seq_next++;
        }

        dst += got;
        rem -= got;
    }
    return true;
}

#endif // !GGML_RPC_RDMA_APPLE (Linux RC transport)

#endif // GGML_RPC_RDMA

bool socket_t::impl::send_data(const void * data, size_t size) {
    LOG_DBG3("[%s] transport: %s, size: %s\n", __func__, use_rdma ? "RDMA" : "TCP", rpc_log_format_size(size).c_str());
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->send(data, size);
    }
#elif defined(GGML_RPC_RDMA)
    if (use_rdma) {
        return framed ? framed_send(data, size) : rdma_send_raw(rdma.get(), data, size);
    }
#endif
    size_t bytes_sent = 0;
    while (bytes_sent < size) {
        size_t size_to_send = std::min(size - bytes_sent, MAX_CHUNK_SIZE);
        ssize_t n = send(fd, (const char *)data + bytes_sent, size_to_send, 0);
        if (n < 0) {
            LOG_ERROR("send failed (bytes_sent=%zu, size_to_send=%zu)\n",
                           bytes_sent, size_to_send);
            return false;
        }
        bytes_sent += (size_t)n;
    }
    return true;
}

bool socket_t::impl::recv_data(void * data, size_t size) {
    LOG_DBG3("[%s] transport: %s, size: %s\n", __func__, use_rdma ? "RDMA" : "TCP", rpc_log_format_size(size).c_str());
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->recv(data, size);
    }
#elif defined(GGML_RPC_RDMA)
    if (use_rdma) {
        return framed ? framed_recv(data, size) : rdma_recv_raw(rdma.get(), data, size);
    }
#endif
    size_t bytes_recv = 0;
    while (bytes_recv < size) {
        size_t size_to_recv = std::min(size - bytes_recv, MAX_CHUNK_SIZE);
        ssize_t n = recv(fd, (char *)data + bytes_recv, size_to_recv, 0);
        if (n < 0) {
            LOG_ERROR("recv failed (bytes_recv=%zu, size_to_recv=%zu)\n",
                           bytes_recv, size_to_recv);
            return false;
        }
        if (n == 0) {
            LOG_WARN("recv returned 0 (peer closed?)\n");
            return false;
        }
        bytes_recv += (size_t)n;
    }
    return true;
}

void socket_t::impl::get_caps(uint8_t * local_caps) {
    memset(local_caps, 0, RPC_CONN_CAPS_SIZE);
#ifdef GGML_RPC_RDMA
    if (std::getenv("GGML_RPC_NO_RDMA")) {
        return;
    }
#  ifdef GGML_RPC_RDMA_APPLE
    auto target_gid = rdma_build_target_gid();
    if (target_gid) {
        rdma = apple_rdma::probe(fd, target_gid->data(), local_caps);
    }
    if (!rdma) {
        LOG_DBG2("[%s] RDMA probe failed, continuing with TCP\n", __func__);
    }
#  else
    rdma_local = {};
    if (rdma_probe()) {
        rdma_probe_rail2();   // best effort: no second port just means one rail
        rdma_caps rc = {};
        rc.qpn = rdma_local.qpn;
        rc.psn = (rdma_local.psn & RDMA_PSN_MASK) | RDMA_CAP_FRAME |
                 (rdma2 ? RDMA_CAP_RAIL2 : 0u);
        memcpy(rc.gid, rdma_local.gid, RDMA_GID_SIZE);
        memcpy(local_caps, &rc, sizeof(rc));
    } else {
        rdma.reset();
        rdma2.reset();
        LOG_DBG2("[%s] RDMA probe failed, continuing with TCP\n", __func__);
    }
#  endif
#endif // GGML_RPC_RDMA
}

void socket_t::impl::update_caps(const uint8_t * remote_caps) {
#ifdef GGML_RPC_RDMA
    // a peer that has no RDMA advertises all-zero caps and takes no further part
    // in the negotiation, so drop to TCP without reporting a failure
    bool remote_rdma = false;
    for (size_t i = 0; i < RPC_CONN_CAPS_SIZE; i++) {
        remote_rdma |= remote_caps[i] != 0;
    }
    if (!rdma || !remote_rdma) {
        if (rdma && !remote_rdma) {
            LOG_WARN("[%s] peer does not support RDMA, continuing with TCP\n", __func__);
        }
        rdma.reset();
        rdma2.reset();
        return;
    }
#  ifdef GGML_RPC_RDMA_APPLE
    bool activated = rdma->activate(remote_caps);
    if (activated) {
        use_rdma = true;
    } else {
        LOG_WARN("RDMA activate failed, staying on TCP\n");
        rdma.reset();
    }
#  else
    rdma_caps rc = {};
    memcpy(&rc, remote_caps, sizeof(rc));
    const uint32_t remote_flags = rc.psn & ~RDMA_PSN_MASK;
    const uint32_t remote_psn   = rc.psn & RDMA_PSN_MASK;
    if (!rdma_activate(rdma.get(), rc.qpn, remote_psn, rc.gid)) {
        LOG_WARN("RDMA activate failed, staying on TCP\n");
        rdma.reset();
        rdma2.reset();
        return;
    }
    use_rdma = true;
    framed   = (remote_flags & RDMA_CAP_FRAME) != 0;
    if (!framed) {
        LOG_INFO("peer speaks the unframed stream, single rail\n");
        rdma2.reset();
        return;
    }
    // The second rail only comes up when both sides probed one: the 24-byte descriptor
    // exchange below is symmetric, so a one-sided rail would desync the stream.
    if (rdma2 && !(remote_flags & RDMA_CAP_RAIL2)) {
        LOG_INFO("peer has no second rail, staying on rail 0\n");
        rdma2.reset();
        return;
    }
    if (!rdma2) return;
    {
        rdma_rail2_desc mine = {};
        rdma_rail2_desc peer = {};
        mine.qpn = rdma_local2.qpn;
        mine.psn = rdma_local2.psn & RDMA_PSN_MASK;
        memcpy(mine.gid, rdma_local2.gid, RDMA_GID_SIZE);
        // over TCP, not over rail 0: see ctl_send() for the measured 250-450 ms stall
        // that an RDMA descriptor exchange costs while the peer's QP is still coming up
        if (!ctl_send(fd, &mine, sizeof(mine)) ||
            !ctl_recv(fd, &peer, sizeof(peer))) {
            LOG_WARN("second rail descriptor exchange failed, staying on rail 0\n");
            rdma2.reset();
            return;
        }
        if (rdma_activate(rdma2.get(), peer.qpn, peer.psn & RDMA_PSN_MASK, peer.gid)) {
            use_rail2 = true;
            LOG_INFO("second rail active: rail1 qpn=%u <-> %u\n", rdma_local2.qpn, peer.qpn);
        } else {
            LOG_WARN("second rail activate failed, staying on rail 0\n");
            rdma2.reset();
        }
    }
#  endif
#else
    (void)remote_caps;
#endif // GGML_RPC_RDMA
}

bool socket_t::impl::flush() {
#ifdef GGML_RPC_RDMA_APPLE
    if (use_rdma) {
        return rdma->flush();
    }
#endif
    return true;
}

/////////////////////////////////////////////////////////////////////////////

socket_t::socket_t(std::unique_ptr<impl> p) : pimpl(std::move(p)) {}

socket_t::~socket_t() = default;

bool socket_t::send_data(const void * data, size_t size) {
    return pimpl->send_data(data, size);
}

bool socket_t::recv_data(void * data, size_t size) {
    return pimpl->recv_data(data, size);
}

bool socket_t::flush() {
    return pimpl->flush();
}

void socket_t::get_caps(uint8_t * local_caps) {
    return pimpl->get_caps(local_caps);
}

void socket_t::update_caps(const uint8_t * remote_caps) {
    return pimpl->update_caps(remote_caps);
}

const char * socket_t::transport_name() const {
    if (!pimpl->use_rdma) return "TCP";
#if defined(GGML_RPC_RDMA) && !defined(GGML_RPC_RDMA_APPLE)
    return pimpl->use_rail2 ? "RDMA(2 rails)" : "RDMA(1 rail)";
#else
    return "RDMA";
#endif
}

static bool is_valid_fd(sockfd_t sockfd) {
#ifdef _WIN32
    return sockfd != INVALID_SOCKET;
#else
    return sockfd >= 0;
#endif
}

static bool set_no_delay(sockfd_t sockfd) {
    int flag = 1;
    // set TCP_NODELAY to disable Nagle's algorithm
    int ret = setsockopt(sockfd, IPPROTO_TCP, TCP_NODELAY, (char *)&flag, sizeof(int));
    return ret == 0;
}

static bool set_reuse_addr(sockfd_t sockfd) {
    int flag = 1;
    int ret = setsockopt(sockfd, SOL_SOCKET, SO_REUSEADDR, (char *)&flag, sizeof(int));
    return ret == 0;
}

socket_ptr socket_t::accept() {
    auto client_socket_fd = ::accept(pimpl->fd, NULL, NULL);
    if (!is_valid_fd(client_socket_fd)) {
        return nullptr;
    }
    if (!set_no_delay(client_socket_fd)) {
        LOG_ERROR("Failed to set TCP_NODELAY\n");
        return nullptr;
    }
    LOG_DBG("[%s] accepted client connection\n", __func__);
    return socket_ptr(new socket_t(std::make_unique<impl>(client_socket_fd)));
}

socket_ptr socket_t::create_server(const char * host, int port) {
    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
    if (!is_valid_fd(sockfd)) {
        return nullptr;
    }
    if (!set_reuse_addr(sockfd)) {
        LOG_ERROR("Failed to set SO_REUSEADDR\n");
        return nullptr;
    }
    if (inet_addr(host) == INADDR_NONE) {
        LOG_ERROR("Invalid host address: %s\n", host);
        return nullptr;
    }
    struct sockaddr_in serv_addr;
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = inet_addr(host);
    serv_addr.sin_port = htons(port);

    if (bind(sockfd, (struct sockaddr *) &serv_addr, sizeof(serv_addr)) < 0) {
        return nullptr;
    }
    if (listen(sockfd, 1) < 0) {
        return nullptr;
    }
    LOG_DBG("[%s] listening on %s:%d\n", __func__, host, port);
    return socket_ptr(new socket_t(std::make_unique<impl>(sockfd)));
}

socket_ptr socket_t::connect(const char * host, int port) {
    auto sockfd = socket(AF_INET, SOCK_STREAM, 0);
    if (!is_valid_fd(sockfd)) {
        return nullptr;
    }
    if (!set_no_delay(sockfd)) {
        LOG_ERROR("Failed to set TCP_NODELAY\n");
        return nullptr;
    }
    struct sockaddr_in addr;
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    struct hostent * server = gethostbyname(host);
    if (server == NULL) {
        LOG_ERROR("Cannot resolve host '%s'\n", host);
        return nullptr;
    }
    memcpy(&addr.sin_addr.s_addr, server->h_addr, server->h_length);
    if (::connect(sockfd, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        return nullptr;
    }
    LOG_DBG("[%s] connected to %s:%d\n", __func__, host, port);
    return socket_ptr(new socket_t(std::make_unique<impl>(sockfd)));
}

#ifdef _WIN32
static std::mutex g_rpc_transport_mu;
static bool g_rpc_transport_wsa_started = false;
#endif

bool rpc_transport_init() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(g_rpc_transport_mu);
    if (g_rpc_transport_wsa_started) {
        return true;
    }
    WSADATA wsaData;
    int res = WSAStartup(MAKEWORD(2, 2), &wsaData);
    if (res != 0) {
        return false;
    }
    g_rpc_transport_wsa_started = true;
    return true;
#else
    return true;
#endif
}

void rpc_transport_shutdown() {
#ifdef _WIN32
    std::lock_guard<std::mutex> lock(g_rpc_transport_mu);
    if (!g_rpc_transport_wsa_started) {
        return;
    }
    WSACleanup();
    g_rpc_transport_wsa_started = false;
#endif
}
