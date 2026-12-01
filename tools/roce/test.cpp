// tools/roce/test.cpp — correctness gate for the M1 transport (make roce-test).
//
// Run as a client/server pair (see e3/scripts/roce_run.py). Every case prints
//   TEST <name> result=PASS|FAIL detail=...
// and the exit code is the number of failed cases.
//
// Cases: local pattern/checksum, 2-sided send/recv, 1-sided rdma_write, bulk
// stream (default 10 GiB, --gib to change), allreduce / allgather / alltoallv
// with exact integer results, the byte-counted alltoallv (8-byte multiple, 37
// bytes, empty segment), and a physical rail pull + recover.
#include <unistd.h>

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
    double gib = 10.0;
    bool failover = true;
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
        else if (k == "--gib") a.gib = std::stod(next());
        else if (k == "--no-failover") a.failover = false;
        else fail("unknown argument " + k);
    }
    if (a.devs.empty()) fail("--devs is required");
    if (a.devs.size() != 2) fail("--devs needs exactly two netdevs for M1");
    if (a.peer_ip.empty()) a.peer_ip = peer_ipv4_for(a.devs[static_cast<size_t>(a.ctrl_rail)]);
    if (a.peer_ip.empty()) fail("cannot derive the peer address; pass --peer-ip");
    return a;
}

int g_fail = 0;

void report(const char* name, bool ok, const std::string& detail) {
    std::printf("TEST %s result=%s detail=%s\n", name, ok ? "PASS" : "FAIL", detail.c_str());
    if (!ok) ++g_fail;
}

// 64-bit word accumulator: fast enough to fold 10 GiB on the CPU.
uint64_t word_sum(const void* p, size_t len) {
    const auto* w = static_cast<const uint64_t*>(p);
    const size_t n = len / 8;
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ w[i]) * 1099511628211ull + (i + 1);
    return h;
}

void fill_stream(void* p, size_t len, uint32_t seed, uint32_t chunk_id) {
    fill_pattern(p, len, seed * 65537u + chunk_id);
}

bool link_set(const std::string& dev, bool up) {
    if (geteuid() != 0) return false;
    const std::string cmd = "ip link set dev " + dev + (up ? " up" : " down");
    return std::system(cmd.c_str()) == 0;
}

bool wait_until(bool want_up, const std::string& dev, int tries) {
    for (int i = 0; i < tries; ++i) {
        if (netdev_up(dev) == want_up) return true;
        sleep_us(100000);
    }
    return netdev_up(dev) == want_up;
}

}  // namespace

int main(int argc, char** argv) {
    Args a;
    try {
        a = parse(argc, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "roce-test: %s\n", e.what());
        return 2;
    }

    const bool is_server = (a.role == "server");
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

        std::printf("INFO role=%s rank=%d size=%d ctrl_rail=%s rails_up=%d staging_mib=%zu\n",
                    a.role.c_str(), rs.rank, rs.size,
                    a.devs[static_cast<size_t>(a.ctrl_rail)].c_str(), rs.rails_up(),
                    rs.buf_len >> 20);
        for (auto& r : rs.rails) {
            const uint8_t* g = r->dev.port.gid.raw;
            std::printf("INFO rail=%d netdev=%s dev=%s port=%u gid_index=%d "
                        "gid=%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x:%02x%02x "
                        "mtu=%d qpn=%u up=%d\n",
                        r->idx, r->netdev.c_str(), r->dev.dev_name.c_str(), r->dev.port.port_num,
                        r->dev.port.gid_index, g[0], g[1], g[2], g[3], g[4], g[5], g[6], g[7], g[8],
                        g[9], g[10], g[11], g[12], g[13], g[14], g[15],
                        static_cast<int>(r->dev.port.attr.active_mtu), r->self.qpn, r->up ? 1 : 0);
        }

        // 1. local buffer plumbing
        {
            Buffer b = alloc_buffer(rs.rails[0]->dev.pd, 1 << 20);
            fill_pattern(b.addr, b.len, 7);
            const uint64_t h1 = checksum(b.addr, b.len);
            fill_pattern(b.addr, b.len, 7);
            const uint64_t h2 = checksum(b.addr, b.len);
            report("local_pattern", h1 == h2, "checksum stable across refill");
            free_buffer(b);
        }

        // 2. two-sided SEND/RECV, 1 KiB, verified byte for byte
        {
            const size_t n = 1024;
            const size_t k = rs.buf_len / 2;
            Rail& r = rs.staging();
            const uint32_t self_seed = static_cast<uint32_t>(rs.rank) + 11;
            const uint32_t peer_seed = static_cast<uint32_t>(1 - rs.rank) + 11;
            fill_pattern(r.buf.addr, n, self_seed);
            rs.exchange(/*off_send=*/0, /*off_recv=*/k, n);
            std::vector<uint8_t> want(n);
            fill_pattern(want.data(), n, peer_seed);
            const bool ok = std::memcmp(static_cast<uint8_t*>(r.buf.addr) + k, want.data(), n) == 0;
            report("send_recv_1k", ok, "n=" + std::to_string(n));
        }

        // 3. one-sided RDMA WRITE, 8 MiB on every rail. Only rank 0 writes and only
        // rank 1 verifies: having both sides write into each other's staging at the
        // same offsets races the outgoing DMA against the incoming write.
        {
            const size_t n = 8u << 20;
            if (n > rs.buf_len / 2) {
                report("rdma_write_8m", false, "staging too small");
            } else {
                const uint32_t seed = 41;
                if (rs.rank == 0) {
                    for (auto& rp : rs.rails) fill_pattern(rp->buf.addr, n, seed);
                    for (auto& rp : rs.rails) {
                        post_send(*rp, IBV_WR_RDMA_WRITE, rp->buf.mr, 0, n, rp->peer_mr.addr,
                                  rp->peer_mr.rkey, 0, true);
                    }
                    for (auto& rp : rs.rails) {
                        ibv_wc wc{};
                        wait_one(*rp, &wc, 0);
                    }
                }
                rs.sync_point("write");
                uint32_t verdict[1] = {0};
                if (rs.rank == 1) {
                    std::vector<uint8_t> want(n);
                    fill_pattern(want.data(), n, seed);
                    bool ok = true;
                    std::string detail = "n=" + std::to_string(n);
                    for (auto& rp : rs.rails) {
                        if (std::memcmp(rp->buf.addr, want.data(), n) != 0) {
                            ok = false;
                            detail += " mismatch_on=" + rp->netdev;
                            const auto* got = static_cast<const uint8_t*>(rp->buf.addr);
                            std::printf("INFO rdma_write diff_netdev=%s got=%02x%02x%02x%02x "
                                        "want=%02x%02x%02x%02x\n",
                                        rp->netdev.c_str(), got[0], got[1], got[2], got[3],
                                        want[0], want[1], want[2], want[3]);
                        }
                    }
                    verdict[0] = ok ? 1 : 0;
                    if (!ok) std::printf("INFO rdma_write %s\n", detail.c_str());
                }
                rs.ctrl_bytes(verdict, sizeof(verdict));
                if (rs.rank == 0) {
                    report("rdma_write_8m", verdict[0] == 1, "receiver verdict");
                }
            }
        }

        // 4. bulk stream, two-sided, default 10 GiB. Two passes on purpose: the
        // first one folds a checksum (correctness, CPU work inside the timer) and
        // the second moves the same bytes with a pre-filled buffer so the reported
        // rate is transport-only.
        if (a.gib > 0.0) {
            const size_t total = static_cast<size_t>(a.gib * 1024.0 * 1024.0 * 1024.0);
            const size_t k = rs.buf_len / 2;
            // Chunk by what a single exchange can carry: with a receive ring armed
            // that is the ring slot, not the staging half (round 31).
            const size_t cap = rs.msg_cap();
            size_t chunks = (total + cap - 1) / cap;
            size_t done = 0;
            uint64_t acc = 0;
            uint32_t chunk = 0;
            const uint64_t t0 = now_ns();
            while (done < total) {
                const size_t n = (total - done) < cap ? (total - done) : cap;
                Rail& r = rs.staging();
                fill_stream(r.buf.addr, n, static_cast<uint32_t>(rs.rank) + 101, chunk);
                rs.exchange(0, k, n);
                acc += word_sum(static_cast<uint8_t*>(r.buf.addr) + k, n);
                done += n;
                ++chunk;
            }
            const uint64_t t1 = now_ns();
            // Rebuild what the peer must have produced and compare.
            uint64_t expect = 0;
            done = 0;
            chunk = 0;
            Buffer scratch = alloc_buffer(rs.rails[0]->dev.pd, a.staging_mib << 20);
            while (done < total) {
                const size_t n = (total - done) < cap ? (total - done) : cap;
                fill_stream(scratch.addr, n, static_cast<uint32_t>(1 - rs.rank) + 101, chunk);
                expect += word_sum(scratch.addr, n);
                done += n;
                ++chunk;
            }
            free_buffer(scratch);
            const double secs = static_cast<double>(t1 - t0) / 1e9;
            std::printf("RESULT mode=test_stream_verified gib=%.3f secs=%.3f chunks=%zu\n", a.gib,
                        secs, chunks);
            report("bulk_stream", acc == expect,
                   "gib=" + std::to_string(a.gib) + " secs=" + std::to_string(secs) +
                       " expect=" + std::to_string(expect) + " got=" + std::to_string(acc));

            // Transport-only pass: identical buffers, no checksum in the timer.
            for (auto& rp : rs.rails) fill_pattern(rp->buf.addr, k, 77);
            const uint64_t t2 = now_ns();
            done = 0;
            while (done < total) {
                const size_t n = (total - done) < cap ? (total - done) : cap;
                rs.exchange(0, k, n);
                done += n;
            }
            const uint64_t t3 = now_ns();
            const double secs2 = static_cast<double>(t3 - t2) / 1e9;
            // Both directions move `total` bytes at once.
            const double gbps = 2.0 * static_cast<double>(total) * 8.0 / secs2 / 1e9;
            std::printf("RESULT mode=test_stream_bw gib_per_direction=%.3f secs=%.3f "
                        "bidirectional_gbps=%.2f\n",
                        a.gib, secs2, gbps);
        }

        // 5. collectives with exact integer results
        {
            const size_t count = 1u << 16;  // 64 Ki elements = 512 KiB
            std::vector<int64_t> data(count);
            for (size_t i = 0; i < count; ++i) {
                data[i] = static_cast<int64_t>(i) * (rs.rank + 1) - 3;
            }
            std::vector<int64_t> expect(count);
            for (size_t i = 0; i < count; ++i) {
                expect[i] = (static_cast<int64_t>(i) - 3) + (static_cast<int64_t>(i) * 2 - 3);
            }
            allreduce(rs, data.data(), count * sizeof(int64_t), DType::I64);
            const bool ok = std::memcmp(data.data(), expect.data(), count * sizeof(int64_t)) == 0;
            report("allreduce_i64", ok, "count=" + std::to_string(count));
        }
        {
            const size_t n = 4096;
            std::vector<int64_t> in(n), out(2 * n);
            fill_pattern(in.data(), n * sizeof(int64_t), static_cast<uint32_t>(rs.rank) + 5);
            std::vector<int64_t> peer(n);
            fill_pattern(peer.data(), n * sizeof(int64_t), static_cast<uint32_t>(1 - rs.rank) + 5);
            allgather(rs, in.data(), n * sizeof(int64_t), out.data());
            const size_t self_off = static_cast<size_t>(rs.rank) * n;
            const size_t peer_off = static_cast<size_t>(1 - rs.rank) * n;
            const bool ok =
                std::memcmp(out.data() + self_off, in.data(), n * sizeof(int64_t)) == 0 &&
                std::memcmp(out.data() + peer_off, peer.data(), n * sizeof(int64_t)) == 0;
            report("allgather", ok, "n=" + std::to_string(n));
        }
        {
            const size_t sc[2] = {4096, 8192};
            const size_t rc_[2] = {8192, 4096};
            std::vector<int64_t> snd(sc[0] + sc[1]);
            std::vector<int64_t> rcv(rc_[0] + rc_[1], -1);
            for (size_t i = 0; i < sc[0]; ++i) snd[i] = static_cast<int64_t>(rs.rank) * 1000000 + i;
            for (size_t i = 0; i < sc[1]; ++i)
                snd[sc[0] + i] = -static_cast<int64_t>(rs.rank) * 1000000 - static_cast<int64_t>(i);
            alltoallv_i64(rs, snd.data(), sc, rcv.data(), rc_);
            // Whatever the peer sent me landed where its rank prescribes. The
            // payload encodes (sender rank, index) with a sign that flips for the
            // block addressed to rank 1.
            const size_t peer = static_cast<size_t>(1 - rs.rank);
            const int64_t sign = (rs.rank == 0) ? 1 : -1;
            const size_t off = (peer == 0) ? 0 : rc_[0];
            const size_t cnt = sc[static_cast<size_t>(rs.rank)];
            bool ok = true;
            for (size_t i = 0; i < cnt; ++i) {
                const int64_t want =
                    sign * (static_cast<int64_t>(peer) * 1000000 + static_cast<int64_t>(i));
                if (rcv[off + i] != want) {
                    ok = false;
                    std::printf("INFO alltoallv first_bad idx=%zu got=%lld want=%lld\n", i,
                                static_cast<long long>(rcv[off + i]),
                                static_cast<long long>(want));
                    break;
                }
            }
            report("alltoallv_i64", ok,
                   "to_rank0=" + std::to_string(sc[0]) + " to_rank1=" + std::to_string(sc[1]));
        }
        {
            // Byte-counted alltoallv: MoE hidden states are f32, so a block length
            // is not a multiple of the element size. Three configs cover an 8-byte
            // multiple, a 37-byte odd tail and an empty segment. `from` is the
            // reverse of `to` because both ranks run the same table.
            struct BytesCase {
                const char* name;
                size_t to[2];
                size_t from[2];
            };
            const BytesCase cases[] = {
                {"mult8", {64, 16}, {16, 64}},
                {"odd37", {37, 5}, {5, 37}},
                {"zero", {0, 37}, {37, 0}},
                // R52: the packed EP merge sends what it owns and receives what the peer
                // owns, so the two directions carry different lengths. This case is the
                // first one where the pairing is not just a swap of equal blocks:
                // rank0 sends 64 / receives 37, rank1 sends 37 / receives 64.
                {"asym", {37, 64}, {64, 37}},
            };
            auto payload = [](size_t sender, size_t block, size_t i) {
                return static_cast<uint8_t>((sender * 64 + block * 100 + i) % 251);
            };
            const size_t me = static_cast<size_t>(rs.rank);
            const size_t peer = static_cast<size_t>(1 - rs.rank);
            bool ok = true;
            std::string detail;
            for (const BytesCase& c : cases) {
                std::vector<uint8_t> snd(c.to[0] + c.to[1]);
                for (size_t j = 0; j < 2; ++j) {
                    const size_t off = (j == 0) ? 0 : c.to[0];
                    for (size_t i = 0; i < c.to[j]; ++i) snd[off + i] = payload(me, j, i);
                }
                std::vector<uint8_t> rcv(c.from[0] + c.from[1], 0xa5);
                alltoallv_bytes(rs, snd.data(), c.to, rcv.data(), c.from);
                // What arrived is the block the peer addressed to me (its block
                // `me`), placed at the peer's slot in the peer-ordered layout.
                const size_t off = (peer == 0) ? 0 : c.from[0];
                std::vector<uint8_t> want(c.from[peer]);
                for (size_t i = 0; i < want.size(); ++i) want[i] = payload(peer, me, i);
                bool one = want.empty() || std::memcmp(rcv.data() + off, want.data(), want.size()) == 0;
                // Bytes outside the peer's block are not part of this exchange (with
                // a 0-byte block that is the whole buffer), so the 0xa5 fill has to
                // survive: it catches a write past either end of the block.
                for (size_t i = 0; one && i < rcv.size(); ++i) {
                    if (i >= off && i < off + want.size()) continue;
                    one = rcv[i] == 0xa5;
                }
                if (!one) {
                    std::printf("INFO alltoallv_bytes case=%s to=%zu,%zu from=%zu,%zu mismatch\n",
                                c.name, c.to[0], c.to[1], c.from[0], c.from[1]);
                }
                ok = ok && one;
                detail += std::string(c.name) + "=" + (one ? "ok " : "BAD ");
            }
            report("alltoallv_bytes", ok, detail + "me=" + std::to_string(me));
        }

        // 6. pull rail0, finish the allreduce on rail1, then bring it back
        if (a.failover && rs.rails.size() == 2) {
            const std::string victim = rs.rails[0]->netdev;
            if (geteuid() != 0) {
                std::printf("SKIP failover detail=needs root for ip link\n");
            } else {
                const bool downed = link_set(victim, false) && wait_until(false, victim, 30);
                rs.sync_point("down");
                rs.mark_down(0);
                const size_t count = 4096;
                std::vector<int64_t> data(count, 7);
                allreduce(rs, data.data(), count * sizeof(int64_t), DType::I64);
                bool ok = true;
                for (auto v : data) ok = ok && (v == 14);
                report("failover_single_rail", downed && ok,
                       "victim_down=" + std::to_string(downed) + " rails_up=" +
                           std::to_string(rs.rails_up()) +
                           " value=" + std::to_string(data[0]));

                const bool upped = link_set(victim, true) && wait_until(true, victim, 50);
                rs.sync_point("up");
                rs.recover();
                std::vector<int64_t> again(count, 3);
                allreduce(rs, again.data(), count * sizeof(int64_t), DType::I64);
                bool ok2 = true;
                for (auto v : again) ok2 = ok2 && (v == 6);
                report("failover_recover", upped && ok2 && rs.rails_up() == 2,
                       "rails_up=" + std::to_string(rs.rails_up()) +
                           " value=" + std::to_string(again[0]));
            }
        }

        std::printf("SUMMARY failures=%d ops_retries=%d\n", g_fail, ops_retries());
        rs.close();
        return g_fail;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL %s\n", e.what());
        return 99;
    }
}
