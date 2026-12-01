// tools/roce/bench.cpp — measurements for M1 (make roce-bench).
//
// Modes (client drives, server follows; both print the same RESULT lines):
//   rtt    strict ping-pong SEND/RECV, half-RTT per exchange in microseconds
//   bw     one-sided RDMA WRITE stream on 1 or 2 rails, Gb/s
//   tcp    same byte count over plain TCP on the control rail (kernel path)
//   msg    single-message latency + implied Gb/s, RDMA vs TCP, 1/8 MiB
//
// Every number carries its measurement definition only via the mode name + the
// printed iteration/size fields; the report in e3/artifacts/roce-bench.md states
// the exact perftest/bench knobs used.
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
#include <vector>

#include "mem.h"
#include "ops.h"
#include "rail.h"
#include "verbs.h"

using namespace roce;

namespace {

struct Args {
    std::string role = "server";
    std::vector<std::string> devs;
    std::string peer_ip;
    int ctrl_rail = 1;
    uint16_t port = 18515;
    size_t staging_mib = 32;
    std::string mode = "all";
    int iters = 20000;
    size_t total_mib = 1024;
    size_t chunk_mib = 8;
    int reps = 3;
    int depth = 8;
};

std::vector<std::string> split(const std::string& s, char sep) {
    std::vector<std::string> out;
    size_t start = 0;
    for (;;) {
        const size_t p = s.find(sep, start);
        out.push_back(s.substr(start, p == std::string::npos ? std::string::npos : p - start));
        if (p == std::string::npos) break;
        start = p + 1;
    }
    return out;
}

Args parse(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() -> std::string {
            if (i + 1 >= argc) fail("missing value for " + k);
            return argv[++i];
        };
        if (k == "--role") a.role = next();
        else if (k == "--devs") a.devs = split(next(), ',');
        else if (k == "--peer-ip") a.peer_ip = next();
        else if (k == "--ctrl-rail") a.ctrl_rail = std::stoi(next());
        else if (k == "--port") a.port = static_cast<uint16_t>(std::stoi(next()));
        else if (k == "--staging-mib") a.staging_mib = static_cast<size_t>(std::stoi(next()));
        else if (k == "--mode") a.mode = next();
        else if (k == "--iters") a.iters = std::stoi(next());
        else if (k == "--total-mib") a.total_mib = static_cast<size_t>(std::stoi(next()));
        else if (k == "--chunk-mib") a.chunk_mib = static_cast<size_t>(std::stoi(next()));
        else if (k == "--reps") a.reps = std::stoi(next());
        else if (k == "--depth") a.depth = std::stoi(next());
        else fail("unknown argument " + k);
    }
    if (a.devs.size() != 2) fail("--devs needs exactly two netdevs for M1");
    if (a.peer_ip.empty()) a.peer_ip = peer_ipv4_for(a.devs[static_cast<size_t>(a.ctrl_rail)]);
    if (a.peer_ip.empty()) fail("cannot derive the peer address; pass --peer-ip");
    return a;
}

void drain(Rail& r, int count) {
    for (int i = 0; i < count; ++i) {
        ibv_wc wc{};
        wait_one(r, &wc, 0);
    }
}

// --------------------------------------------------------------- TCP pipe ----

int tcp_accept_one(uint16_t port, uint32_t bind_ip) {
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) fail(std::string("socket: ") + std::strerror(errno));
    int one = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in sa{};
    sa.sin_family = AF_INET;
    sa.sin_port = htons(port);
    sa.sin_addr.s_addr = htonl(bind_ip);
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) != 0) {
        fail(std::string("tcp bind: ") + std::strerror(errno));
    }
    if (::listen(lfd, 1) != 0) fail(std::string("tcp listen: ") + std::strerror(errno));
    sockaddr_in peer{};
    socklen_t plen = sizeof(peer);
    const int fd = ::accept(lfd, reinterpret_cast<sockaddr*>(&peer), &plen);
    ::close(lfd);
    if (fd < 0) fail(std::string("tcp accept: ") + std::strerror(errno));
    int nd = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
    int bufsz = 4 << 20;
    setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufsz, sizeof(bufsz));
    setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufsz, sizeof(bufsz));
    return fd;
}

int tcp_connect_one(const std::string& peer_ip, uint16_t port, uint32_t local_ip) {
    for (int attempt = 0; attempt < 100; ++attempt) {
        const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd < 0) fail(std::string("socket: ") + std::strerror(errno));
        sockaddr_in la{};
        la.sin_family = AF_INET;
        la.sin_addr.s_addr = htonl(local_ip);
        if (::bind(fd, reinterpret_cast<sockaddr*>(&la), sizeof(la)) != 0) {
            fail(std::string("tcp bind src: ") + std::strerror(errno));
        }
        sockaddr_in sa{};
        sa.sin_family = AF_INET;
        sa.sin_port = htons(port);
        sa.sin_addr.s_addr = inet_addr(peer_ip.c_str());
        if (::connect(fd, reinterpret_cast<sockaddr*>(&sa), sizeof(sa)) == 0) {
            int nd = 1;
            setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &nd, sizeof(nd));
            int bufsz = 4 << 20;
            setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &bufsz, sizeof(bufsz));
            setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &bufsz, sizeof(bufsz));
            return fd;
        }
        ::close(fd);
        sleep_us(100000);
    }
    fail("tcp connect timed out");
}

void tcp_send_all(int fd, const void* p, size_t n) {
    const auto* b = static_cast<const uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
        const ssize_t w = ::send(fd, b + off, n - off, MSG_NOSIGNAL);
        if (w <= 0) {
            if (errno == EINTR) continue;
            fail(std::string("tcp send: ") + std::strerror(errno));
        }
        off += static_cast<size_t>(w);
    }
}

void tcp_recv_all(int fd, void* p, size_t n) {
    auto* b = static_cast<uint8_t*>(p);
    size_t off = 0;
    while (off < n) {
        const ssize_t r = ::recv(fd, b + off, n - off, 0);
        if (r <= 0) {
            if (errno == EINTR) continue;
            fail(std::string("tcp recv: ") + std::strerror(errno));
        }
        off += static_cast<size_t>(r);
    }
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    try {
        a = parse(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "roce-bench: %s\n", e.what());
        return 2;
    }
    const bool is_server = (a.role == "server");
    const bool run_all = (a.mode == "all");
    try {
        RailSet rs;
        rs.ctrl_port = a.port;
        rs.open(a.devs, a.staging_mib << 20);
        if (is_server) {
            rs.listen_and_accept(a.ctrl_rail);
        } else {
            rs.dial(a.peer_ip, a.ctrl_rail);
        }
        rs.handshake();
        const uint32_t ctrl_ip = rs.rails[static_cast<size_t>(a.ctrl_rail)]->dev.netdev_ipv4();
        const size_t half = rs.buf_len / 2;
        std::printf("INFO role=%s rank=%d rails_up=%d staging_mib=%zu mode=%s\n", a.role.c_str(),
                    rs.rank, rs.rails_up(), rs.buf_len >> 20, a.mode.c_str());

        // ------------------------------------------------------------- rtt ----
        if (run_all || a.mode == "rtt") {
            const size_t sizes[] = {2, 64, 1024, 4096};
            const int warm = a.iters / 10 > 200 ? a.iters / 10 : 200;
            for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); ++si) {
                const size_t n = sizes[si];
                Rail& r = rs.staging();
                fill_pattern(r.buf.addr, n, 1);
                // Warmup: the first exchanges pay page faults and CQ arming costs.
                for (int i = 0; i < warm; ++i) {
                    ibv_wc wc{};
                    if (rs.rank == 0) {
                        post_recv(r, r.buf.mr, half, n);
                        post_send(r, IBV_WR_SEND, r.buf.mr, 0, n, 0, 0, 0, true);
                        wait_one(r, &wc, 0);
                        wait_one(r, &wc, 0);
                    } else {
                        post_recv(r, r.buf.mr, half, n);
                        wait_one(r, &wc, 0);
                        post_send(r, IBV_WR_SEND, r.buf.mr, half, n, 0, 0, 0, true);
                        wait_one(r, &wc, 0);
                    }
                }
                const uint64_t t0 = now_ns();
                for (int i = 0; i < a.iters; ++i) {
                    ibv_wc wc{};
                    if (rs.rank == 0) {
                        post_recv(r, r.buf.mr, half, n);
                        post_send(r, IBV_WR_SEND, r.buf.mr, 0, n, 0, 0, 0, true);
                        wait_one(r, &wc, 0);
                        wait_one(r, &wc, 0);
                    } else {
                        post_recv(r, r.buf.mr, half, n);
                        wait_one(r, &wc, 0);
                        post_send(r, IBV_WR_SEND, r.buf.mr, half, n, 0, 0, 0, true);
                        wait_one(r, &wc, 0);
                    }
                }
                const uint64_t t1 = now_ns();
                std::printf("RESULT mode=rtt size=%zu iters=%d rtt_us=%.3f rail=%s\n", n, a.iters,
                            static_cast<double>(t1 - t0) / 1000.0 / a.iters, r.netdev.c_str());
            }
            rs.sync_point("rtt");
        }

        // -------------------------------------------------------------- bw ----
        // Only rank 0 writes; rank 1 just keeps the QP alive and joins the sync
        // points, so the measured traffic is strictly one-way.
        auto bw_run = [&](int nrails) {
            const size_t chunk = a.chunk_mib << 20;
            if (chunk > half) fail("chunk larger than staging half");
            const size_t total = a.total_mib << 20;
            double best = 0.0;
            for (int rep = 0; rep < a.reps; ++rep) {
                if (rs.rank == 0) {
                    std::vector<int> outstanding(rs.rails.size(), 0);
                    size_t sent = 0;
                    size_t off = 0;
                    const uint64_t t0 = now_ns();
                    while (sent < total) {
                        const size_t n = (total - sent) < chunk ? (total - sent) : chunk;
                        const int idx = static_cast<int>(sent / chunk) % nrails;
                        Rail& r = *rs.rails[static_cast<size_t>(idx)];
                        post_send(r, IBV_WR_RDMA_WRITE, r.buf.mr, 0, n, r.peer_mr.addr + off,
                                  r.peer_mr.rkey, 0, true);
                        outstanding[static_cast<size_t>(idx)] += 1;
                        if (outstanding[static_cast<size_t>(idx)] >= a.depth) {
                            drain(r, outstanding[static_cast<size_t>(idx)]);
                            outstanding[static_cast<size_t>(idx)] = 0;
                        }
                        sent += n;
                        off = (off + n) % (half - chunk + 1);
                    }
                    for (size_t i = 0; i < rs.rails.size(); ++i) drain(*rs.rails[i], outstanding[i]);
                    const uint64_t t1 = now_ns();
                    const double secs = static_cast<double>(t1 - t0) / 1e9;
                    const double gbps = static_cast<double>(total) * 8.0 / secs / 1e9;
                    if (gbps > best) best = gbps;
                }
                rs.sync_point("bw_rep");
            }
            if (rs.rank == 0) {
                std::printf("RESULT mode=bw rails=%d chunk_mib=%zu total_mib=%zu reps=%d "
                            "gbps=%.2f\n",
                            nrails, a.chunk_mib, a.total_mib, a.reps, best);
            }
        };
        if (run_all || a.mode == "bw") {
            bw_run(1);
            bw_run(2);
        }

        // ------------------------------------------------------------- tcp ----
        if (run_all || a.mode == "tcp") {
            const size_t chunk = a.chunk_mib << 20;
            const size_t total = a.total_mib << 20;
            Buffer b = alloc_buffer(rs.rails[0]->dev.pd, a.staging_mib << 20);
            fill_pattern(b.addr, chunk, 5);
            const uint16_t tport = static_cast<uint16_t>(a.port + 1);
            const double gbps = [&]() -> double {
                if (rs.rank == 1) {
                    const int fd = tcp_accept_one(tport, ctrl_ip);
                    size_t got = 0;
                    while (got < total) {
                        const size_t n = (total - got) < chunk ? (total - got) : chunk;
                        tcp_recv_all(fd, b.addr, n);
                        got += n;
                    }
                    uint8_t ack = 1;
                    tcp_send_all(fd, &ack, 1);
                    ::close(fd);
                    return 0.0;
                }
                const int fd = tcp_connect_one(a.peer_ip, tport, ctrl_ip);
                const uint64_t t0 = now_ns();
                size_t sent = 0;
                while (sent < total) {
                    const size_t n = (total - sent) < chunk ? (total - sent) : chunk;
                    tcp_send_all(fd, b.addr, n);
                    sent += n;
                }
                uint8_t ack = 0;
                tcp_recv_all(fd, &ack, 1);
                const uint64_t t1 = now_ns();
                ::close(fd);
                const double secs = static_cast<double>(t1 - t0) / 1e9;
                return static_cast<double>(total) * 8.0 / secs / 1e9;
            }();
            free_buffer(b);
            if (rs.rank == 0) {
                std::printf("RESULT mode=tcp proto=tcp chunk_mib=%zu total_mib=%zu gbps=%.2f\n",
                            a.chunk_mib, a.total_mib, gbps);
            }
        }

        // ------------------------------------------------------------- msg ----
        if (run_all || a.mode == "msg") {
            const size_t sizes[] = {1u << 20, 8u << 20};
            for (size_t si = 0; si < 2; ++si) {
                const size_t n = sizes[si];
                if (n > half) continue;
                // RDMA: one WRITE, wait for completion, rank0 times it.
                Rail& r = rs.staging();
                fill_pattern(r.buf.addr, n, 6);
                double us = 0.0;
                if (rs.rank == 0) {
                    const int reps = 5;
                    uint64_t best = ~0ull;
                    for (int i = 0; i < reps; ++i) {
                        const uint64_t t0 = now_ns();
                        ibv_wc wc{};
                        post_send(r, IBV_WR_RDMA_WRITE, r.buf.mr, 0, n, r.peer_mr.addr,
                                  r.peer_mr.rkey, 0, true);
                        wait_one(r, &wc, 0);
                        const uint64_t t1 = now_ns();
                        if (t1 - t0 < best) best = t1 - t0;
                    }
                    us = static_cast<double>(best) / 1000.0;
                }
                rs.sync_point("msg_rdma");
                if (rs.rank == 0) {
                    const double gbps = static_cast<double>(n) * 8.0 / (us * 1e-6) / 1e9;
                    std::printf("RESULT mode=msg proto=rdma size_mib=%zu us=%.3f gbps=%.2f\n",
                                n >> 20, us, gbps);
                }

                // TCP: one send (+1 byte ack); both sides repeat so the reported
                // number is the best of 5, matching the RDMA side.
                const uint16_t tport = static_cast<uint16_t>(a.port + 2);
                double tcp_us = 0.0;
                const int treps = 5;
                for (int rep = 0; rep < treps; ++rep) {
                    if (rs.rank == 1) {
                        const int fd = tcp_accept_one(tport, ctrl_ip);
                        tcp_recv_all(fd, r.buf.addr, n);
                        uint8_t ack = 1;
                        tcp_send_all(fd, &ack, 1);
                        ::close(fd);
                    } else {
                        const int fd = tcp_connect_one(a.peer_ip, tport, ctrl_ip);
                        const uint64_t t0 = now_ns();
                        tcp_send_all(fd, r.buf.addr, n);
                        uint8_t ack = 0;
                        tcp_recv_all(fd, &ack, 1);
                        const uint64_t t1 = now_ns();
                        ::close(fd);
                        const double us = static_cast<double>(t1 - t0) / 1000.0;
                        if (rep == 0 || us < tcp_us) tcp_us = us;
                    }
                }
                if (rs.rank == 0) {
                    const double gbps = static_cast<double>(n) * 8.0 / (tcp_us * 1e-6) / 1e9;
                    std::printf("RESULT mode=msg proto=tcp size_mib=%zu us=%.3f gbps=%.2f\n",
                                n >> 20, tcp_us, gbps);
                    std::printf("RESULT mode=compare size_mib=%zu rdma_us=%.3f tcp_us=%.3f x=%.2f\n",
                                n >> 20, us, tcp_us, tcp_us > 0 ? tcp_us / us : 0.0);
                }
            }
        }

        rs.close();
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL %s\n", e.what());
        return 99;
    }
}
