// tools/roce/rail.h — one rail (port) + the rail set with its TCP control plane.
//
// Layering:
//   data plane   : RC QP per rail, RDMA WRITE / READ / SEND-RECV on registered MRs
//   control plane: one TCP stream over the rail marked control=true (rail1 here),
//                  exchanges QpInfo/MrInfo and doubles as the phase-sync channel
//
// Failure model: every transport error carries the rail index so the collective
// layer can mark that rail down and re-run the step on the remaining rails.
#pragma once

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "mem.h"
#include "verbs.h"

namespace roce {

struct TransportError : std::runtime_error {
    int rail = -1;
    ibv_wc_status status = IBV_WC_SUCCESS;
    TransportError(int rail_idx, ibv_wc_status st, const std::string& what)
        : std::runtime_error(what), rail(rail_idx), status(st) {}
};

class Rail {
  public:
    int idx = -1;
    std::string netdev;
    Device dev;
    ibv_cq* cq = nullptr;
    ibv_qp* qp = nullptr;
    Buffer buf;  // staging buffer, buf.len bytes, registered
    QpInfo self{};
    QpInfo peer{};
    MrInfo peer_mr{};
    bool up = true;

    void open(int index, const std::string& nd, size_t buf_len);
    void close();
    void rebuild_qp();  // after link flap: fresh QP on the same PD/CQ
};

// --- primitives (all on one rail, all asynchronous + explicit wait) --------
void post_send(Rail& r, ibv_wr_opcode op, ibv_mr* mr, size_t off, size_t len, uint64_t raddr,
               uint32_t rkey, uint32_t imm, bool signaled);
void post_recv(Rail& r, ibv_mr* mr, size_t off, size_t len);
// 1 = a completion arrived, 0 = timeout.
int poll_one(Rail& r, ibv_wc* wc, uint64_t deadline_ns);
void wait_one(Rail& r, ibv_wc* wc, uint64_t timeout_ns);

class RailSet {
  public:
    std::vector<std::unique_ptr<Rail>> rails;
    size_t buf_len = 0;
    int rank = -1;
    int size = 0;
    uint16_t ctrl_port = 18515;

    // Deadline for one data-plane completion (exchange / write). This number is
    // the entire cost of a dead rail: the completion never comes, so the wait
    // burns the whole slice before TransportError can trigger failover to the
    // other rail. 2 s (the historical kPollSlice) is fine for a gate and
    // impossible inside a decode loop. Set by open() from ROCE_POLL_SLICE_US, or
    // by the caller before exchange(); 0 keeps the 2 s default.
    //
    // Measured side effect, which is the reason it is not just made small: the
    // failover path assumes *both* ranks see the same failure. A slice short
    // enough that one rank times out while the other's completion still lands
    // splits the pair (one has rail 0 down, the other rail 1) and the retry
    // deadlocks. See e3/artifacts/runner-r2c.md.
    uint64_t poll_slice_ns = 0;

    void open(const std::vector<std::string>& netdevs, size_t buf_len);
    void close();

    // Control plane. `ctrl_rail` is the index whose netdev carries TCP.
    void listen_and_accept(int ctrl_rail);
    void dial(const std::string& peer_ip, int ctrl_rail);
    void handshake();  // exchange rail table + QpInfo/MrInfo, then connect all QPs
    void sync_point(const char* what);  // 4-byte token round trip, keeps both ends in phase
    int ctrl_fd() const { return fd_; }

    int pick() const;
    // The staging buffer of the rail that exchange()/write() will use. Collectives
    // copy into it before calling exchange(), so a failover retry re-fills the
    // buffer that will actually carry the data.
    Rail& staging();
    int rails_up() const;
    void mark_down(int idx);
    void recover();  // recreate + reconnect rails that are down again

    // Symmetric SEND/RECV: both ranks call with identical arguments. Data is read
    // from the staging buffer at `off_send` and written to `off_recv` (the two
    // regions must not overlap: the send buffer has to survive until the SEND
    // completion). Returns the rail index that carried it.
    int exchange(size_t off_send, size_t off_recv, size_t len);
    // Same, with different lengths per direction (alltoallv).
    int exchange2(size_t off_send, size_t send_len, size_t off_recv, size_t recv_len);
    // Control-plane byte exchange (counts, tags). Same size both ways.
    void ctrl_bytes(void* p, size_t n);
    // One-sided write: local staging[off..off+len) -> peer staging[off..).
    int write(size_t off, size_t len);
    // One-sided write into an explicit remote address (used by bench for MR slabs).
    int write_to(size_t off, size_t len, uint64_t raddr, uint32_t rkey);

    uint64_t bytes_moved(int rail_idx) const { return bytes_[rail_idx]; }

  private:
    int fd_ = -1;
    int listen_fd_ = -1;
    int ctrl_rail_ = -1;
    std::vector<uint64_t> bytes_;
    void close_ctrl();
    void connect_rail(size_t i, bool peer_up);
    void exchange_tables();
    void send(void* p, size_t n, const char* what);
    void recv(void* p, size_t n, const char* what);
};

void send_all(int fd, const void* p, size_t n);
void recv_all(int fd, void* p, size_t n);

}  // namespace roce
