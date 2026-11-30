// tools/roce/verbs.cpp — device/GID resolution and RC QP bring-up.
#include "verbs.h"

#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <sys/ioctl.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace roce {
namespace {

std::string errstr(const char* what) {
    return std::string(what) + ": " + std::strerror(errno);
}

void check(int rc, const char* what) {
    if (rc != 0) fail(errstr(what));
}

uint32_t ipv4_of(const std::string& netdev) {
    struct ifaddrs* ifa = nullptr;
    if (getifaddrs(&ifa) != 0) return 0;
    uint32_t out = 0;
    for (struct ifaddrs* p = ifa; p != nullptr; p = p->ifa_next) {
        if (p->ifa_addr == nullptr || p->ifa_addr->sa_family != AF_INET) continue;
        if (netdev != p->ifa_name) continue;
        const auto* sin = reinterpret_cast<const sockaddr_in*>(p->ifa_addr);
        out = ntohl(sin->sin_addr.s_addr);
        break;
    }
    freeifaddrs(ifa);
    return out;
}

}  // namespace

// Picks the verbs port + GID that belongs to `netdev`. pass 0 requires the RoCE v2
// IPv4-mapped GID to equal the netdev's own address; pass 1 relaxes that to any
// RoCE v2 GID whose ndev_ifindex matches.
bool find_binding(ibv_context* c, const std::string& netdev, unsigned want_ifindex,
                  uint32_t want_ip, int pass, PortBinding* out) {
    (void)netdev;
    ibv_device_attr da{};
    if (ibv_query_device(c, &da) != 0) return false;
    for (uint8_t p = 1; p <= da.phys_port_cnt; ++p) {
        ibv_port_attr pa{};
        if (ibv_query_port(c, p, &pa) != 0) continue;
        if (pa.link_layer != IBV_LINK_LAYER_ETHERNET) continue;
        for (int gi = 0; gi < pa.gid_tbl_len; ++gi) {
            ibv_gid_entry e{};
            if (ibv_query_gid_ex(c, p, static_cast<uint32_t>(gi), &e, 0) != 0) continue;
            if (e.gid_type != IBV_GID_TYPE_ROCE_V2) continue;
            if (e.ndev_ifindex != want_ifindex) continue;
            const uint8_t* raw = e.gid.raw;
            const bool v4 = raw[10] == 0xff && raw[11] == 0xff;
            uint32_t gid_ip = 0;
            if (v4) {
                std::memcpy(&gid_ip, raw + 12, 4);
                gid_ip = ntohl(gid_ip);
            }
            const bool ip_ok = v4 && want_ip != 0 && gid_ip == want_ip;
            if (pass == 0 && !ip_ok) continue;
            if (pass == 1 && v4 && want_ip != 0 && !ip_ok) continue;
            out->port_num = p;
            out->gid_index = gi;
            out->gid = e.gid;
            out->attr = pa;
            return true;
        }
    }
    return false;
}

void fail(const std::string& what) { throw std::runtime_error(what); }

uint64_t now_ns() {
    timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1000000000ull + static_cast<uint64_t>(ts.tv_nsec);
}

void sleep_us(uint64_t us) {
    timespec req{static_cast<time_t>(us / 1000000ull),
                 static_cast<long>((us % 1000000ull) * 1000ull)};
    nanosleep(&req, nullptr);
}

bool netdev_up(const std::string& netdev) {
    int fd = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd < 0) return false;
    struct ifreq ifr{};
    std::snprintf(ifr.ifr_name, sizeof(ifr.ifr_name), "%s", netdev.c_str());
    bool up = false;
    if (ioctl(fd, SIOCGIFFLAGS, &ifr) == 0) {
        up = (ifr.ifr_flags & IFF_UP) != 0 && (ifr.ifr_flags & IFF_RUNNING) != 0;
    }
    ::close(fd);
    return up;
}

std::string netdev_ipv4_str(const std::string& netdev) {
    const uint32_t ip = ipv4_of(netdev);
    if (ip == 0) return std::string();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", (ip >> 24) & 0xff, (ip >> 16) & 0xff,
                  (ip >> 8) & 0xff, ip & 0xff);
    return std::string(buf);
}

std::string peer_ipv4_for(const std::string& netdev) {
    const uint32_t ip = ipv4_of(netdev);
    if (ip == 0) return std::string();
    const uint32_t peer = ip ^ 1u;  // /31 peer
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%u.%u.%u.%u", (peer >> 24) & 0xff, (peer >> 16) & 0xff,
                  (peer >> 8) & 0xff, peer & 0xff);
    return std::string(buf);
}

Device::~Device() { close(); }
void Device::close() {
    if (pd != nullptr) {
        ibv_dealloc_pd(pd);
        pd = nullptr;
    }
    if (ctx != nullptr) {
        ibv_close_device(ctx);
        ctx = nullptr;
    }
}

uint32_t Device::netdev_ipv4() const { return ipv4_of(netdev); }

bool Device::refresh_binding() {
    ibv_device_attr da{};
    if (ctx == nullptr || ibv_query_device(ctx, &da) != 0) return false;
    PortBinding found;
    const unsigned want_ifindex = if_nametoindex(netdev.c_str());
    const uint32_t want_ip = ipv4_of(netdev);
    // After a link flap the kernel re-registers the RoCE GID, usually at a new
    // index; the old sgid_index then makes RTR fail with ENODATA.
    for (int pass = 0; pass < 2; ++pass) {
        if (find_binding(ctx, netdev, want_ifindex, want_ip, pass, &found)) {
            port = found;
            return true;
        }
    }
    return false;
}

void Device::open(const std::string& nd) {
    netdev = nd;
    const unsigned want_ifindex = if_nametoindex(nd.c_str());
    if (want_ifindex == 0) fail("if_nametoindex(" + nd + ") failed");
    const uint32_t want_ip = ipv4_of(nd);

    int ndev_count = 0;
    ibv_device** list = ibv_get_device_list(&ndev_count);
    if (list == nullptr) fail(errstr("ibv_get_device_list"));

    // Exact match first pass (ndev_index + IPv4-mapped GID == netdev IPv4), then
    // relax to ndev_index alone (IPv6-only or not-yet-addressed netdev).
    for (int pass = 0; pass < 2 && ctx == nullptr; ++pass) {
        for (int i = 0; i < ndev_count && ctx == nullptr; ++i) {
            ibv_context* c = ibv_open_device(list[i]);
            if (c == nullptr) continue;
            PortBinding found;
            if (find_binding(c, nd, want_ifindex, want_ip, pass, &found)) {
                ctx = c;
                dev_name = ibv_get_device_name(list[i]);
                port = found;
            } else {
                ibv_close_device(c);
            }
        }
    }
    ibv_free_device_list(list);
    if (ctx == nullptr) {
        fail("no RoCE v2 device/port with a GID for netdev '" + nd + "'");
    }
    pd = ibv_alloc_pd(ctx);
    if (pd == nullptr) fail(errstr("ibv_alloc_pd"));
}

ibv_cq* Device::create_cq(int cqe) {
    ibv_cq* cq = ibv_create_cq(ctx, cqe, nullptr, nullptr, 0);
    if (cq == nullptr) fail(errstr("ibv_create_cq"));
    return cq;
}

ibv_qp* Device::create_rc_qp(ibv_cq* cq, int max_wr) {
    ibv_qp_init_attr ia{};
    ia.qp_type = IBV_QPT_RC;
    ia.send_cq = cq;
    ia.recv_cq = cq;
    ia.cap.max_send_wr = static_cast<uint32_t>(max_wr);
    ia.cap.max_recv_wr = static_cast<uint32_t>(max_wr);
    ia.cap.max_send_sge = 1;
    ia.cap.max_recv_sge = 1;
    ia.cap.max_inline_data = 0;
    ibv_qp* qp = ibv_create_qp(pd, &ia);
    if (qp == nullptr) fail(errstr("ibv_create_qp"));
    return qp;
}

QpInfo Device::qp_info(const ibv_qp* qp) const {
    QpInfo info{};
    info.qpn = qp->qp_num;
    info.psn = qp->qp_num & 0x00ffffffu;
    info.lid = port.attr.lid;
    std::memcpy(info.gid, port.gid.raw, 16);
    info.mtu = static_cast<uint8_t>(port.attr.active_mtu);
    info.port = port.port_num;
    return info;
}

void Device::reset_qp(ibv_qp* qp) {
    ibv_qp_attr a{};
    a.qp_state = IBV_QPS_RESET;
    check(ibv_modify_qp(qp, &a, IBV_QP_STATE), "ibv_modify_qp(RESET)");
}

bool Device::wait_port_active(int ms) {
    for (int i = 0; i < ms; ++i) {
        ibv_port_attr pa{};
        if (ibv_query_port(ctx, port.port_num, &pa) == 0 && pa.state == IBV_PORT_ACTIVE) return true;
        sleep_us(1000);
    }
    return false;
}

void Device::connect_qp(ibv_qp* qp, uint32_t local_psn, const QpInfo& peer) {
    // Round 18 knob. The paired timestamps show both ranks post SEND+RECV within
    // 0.2 us of entering the collective and then the *same* transfer completes
    // ~2.0-2.5 ms late on both ends, with zero port error counters moving. If
    // that is an RNR retry (the receiver's RQ WQE not visible yet when the
    // sender's packet lands), the retry interval is this receiver-side timer;
    // lowering it shrinks the peak in proportion. Default 12 (=0.64 ms) is the
    // historical value and stays unless ROCE_MIN_RNR says otherwise.
    int min_rnr = 12;
    if (const char* e = std::getenv("ROCE_MIN_RNR")) {
        const int v = std::atoi(e);
        if (v >= 0 && v <= 18) {
            min_rnr = v;
            std::fprintf(stderr, "INFO min_rnr_timer=%d source=env\n", v);
        } else {
            std::fprintf(stderr, "INFO min_rnr_timer=%d ignored (out of [0,18])\n", v);
        }
    }
    int rnr_retry = 7;
    if (const char* e = std::getenv("ROCE_RNR_RETRY")) {
        const int v = std::atoi(e);
        if (v >= 0 && v <= 7) {
            rnr_retry = v;
            std::fprintf(stderr, "INFO rnr_retry=%d source=env\n", v);
        }
    }
    ibv_qp_attr ia{};
    ia.qp_state = IBV_QPS_INIT;
    ia.pkey_index = 0;
    ia.port_num = port.port_num;
    ia.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE |
                         IBV_ACCESS_REMOTE_READ;
    check(ibv_modify_qp(qp, &ia,
                        IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS),
          "ibv_modify_qp(INIT)");

    ibv_qp_attr ra{};
    ra.qp_state = IBV_QPS_RTR;
    ra.path_mtu = static_cast<enum ibv_mtu>(peer.mtu);
    ra.dest_qp_num = peer.qpn;
    ra.rq_psn = peer.psn;
    ra.max_dest_rd_atomic = 1;
    ra.min_rnr_timer = static_cast<uint8_t>(min_rnr);
    ra.ah_attr.is_global = 1;
    ra.ah_attr.port_num = port.port_num;
    std::memcpy(ra.ah_attr.grh.dgid.raw, peer.gid, 16);
    ra.ah_attr.grh.flow_label = 0;
    ra.ah_attr.grh.sgid_index = static_cast<uint32_t>(port.gid_index);
    ra.ah_attr.grh.hop_limit = 64;
    ra.ah_attr.grh.traffic_class = 0;
    check(ibv_modify_qp(qp, &ra,
                        IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                            IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER),
          "ibv_modify_qp(RTR)");

    ibv_qp_attr ta{};
    ta.qp_state = IBV_QPS_RTS;
    ta.sq_psn = local_psn;
    ta.timeout = 14;
    ta.retry_cnt = 7;
    ta.rnr_retry = static_cast<uint8_t>(rnr_retry);
    ta.max_rd_atomic = 1;
    check(ibv_modify_qp(qp, &ta,
                        IBV_QP_STATE | IBV_QP_SQ_PSN | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT |
                            IBV_QP_RNR_RETRY | IBV_QP_MAX_QP_RD_ATOMIC),
          "ibv_modify_qp(RTS)");
}

}  // namespace roce
