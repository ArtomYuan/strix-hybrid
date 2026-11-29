// tools/roce/verbs.h — verbs layer for the dual-rail RoCE transport (M1/T1).
//
// Structure follows ggml-rpc's transport.cpp (same problem: verbs + TCP control
// plane) but the code is written from scratch, not copied: ADR-0018 records why.
//
// One rail == one physical 40G port == one Ethernet netdev. The verbs device is
// resolved from the netdev by walking the GID table and matching either
// ndev_ifindex (the gid_attrs/ndevs idea, surfacing in verbs as
// ibv_gid_entry::ndev_ifindex) or the RoCE v2 IPv4-mapped GID bytes against the
// netdev's own IPv4 address.
#pragma once

#include <infiniband/verbs.h>

#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace roce {

[[noreturn]] void fail(const std::string& what);

// Monotonic nanoseconds.
uint64_t now_ns();
void sleep_us(uint64_t us);

// Wire structs for the TCP control plane. Both ends run the same build, so the
// handshake asserts a magic + version instead of doing byte-order conversion.
struct __attribute__((packed)) QpInfo {
    uint32_t qpn;
    uint32_t psn;
    uint32_t lid;
    uint8_t gid[16];
    uint8_t mtu;   // IBV_MTU_* ordinal
    uint8_t port;  // verbs port number on the local device
};

struct __attribute__((packed)) MrInfo {
    uint64_t addr;
    uint32_t rkey;
    uint32_t lkey;
    uint64_t len;
};

struct PortBinding {
    uint32_t port_num = 1;
    int gid_index = -1;
    ibv_gid gid{};
    ibv_port_attr attr{};
};

// One verbs context bound to one Ethernet netdev.
class Device {
  public:
    std::string dev_name;
    std::string netdev;
    ibv_context* ctx = nullptr;
    ibv_pd* pd = nullptr;
    PortBinding port;

    Device() = default;
    ~Device();
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    // Resolves the verbs device + port that owns a RoCE v2 GID for `netdev`.
    // Throws when no device/port/GID matches.
    void open(const std::string& netdev);
    // Re-selects the GID index/port on the existing context (after a link flap the
    // kernel re-registers the RoCE GID at a different index). PD/MRs stay valid.
    bool refresh_binding();
    void close();

    ibv_cq* create_cq(int cqe);
    ibv_qp* create_rc_qp(ibv_cq* cq, int max_wr);
    QpInfo qp_info(const ibv_qp* qp) const;
    void connect_qp(ibv_qp* qp, uint32_t local_psn, const QpInfo& peer);
    void reset_qp(ibv_qp* qp);
    // Busy-waits (max `ms` milliseconds) for IBV_PORT_ACTIVE on the bound port.
    bool wait_port_active(int ms);

    // IPv4 address of the bound netdev, host byte order; 0 when absent.
    uint32_t netdev_ipv4() const;
};

// Is the netdev administratively up and carrying (IFF_UP|IFF_RUNNING)?
bool netdev_up(const std::string& netdev);

// The peer address of a /31 rail: local IPv4 with the low bit flipped. Returns
// "" when the netdev has no IPv4 address. This keeps every IP out of the source
// tree — the pair is derived from the live interface.
std::string peer_ipv4_for(const std::string& netdev);

// IPv4 of a netdev as "a.b.c.d"; "" when absent.
std::string netdev_ipv4_str(const std::string& netdev);

}  // namespace roce
