// tools/runner/comm_pair.cpp — R2 gate driver: collectives as graph operators.
//
// Two processes, one per box. Each rank:
//   * runs the *same* ggml graph  y = AllReduce(MatMul(W_rank, x))  then
//     z = MatMul(V, y)  on a CPU backend,
//   * the reference is the same graph with the collective switched off and
//     W replaced by W0 + W1 — i.e. the single-machine computation, same
//     kernels, so a mismatch means the collective is wrong, not that we
//     compared two different numerics.
//
// Both ranks can build the reference locally because W0/W1/x/V are generated
// from fixed seeds. Nothing is exchanged to verify, only to compute.
//
// Modes:
//   graph     correctness of matmul -> allreduce -> matmul   (the R2 gate)
//   bench     one allreduce op of --bench-mib, --iters runs   (op latency/band)
//   alltoall  variable-length alltoallv, mismatched counts both ways
//   d2h       GPU -> host copy cost for the sizes a graph would need
//   sched     same graph under ggml_backend_sched(accel, cpu): does the scheduler
//             put the CPU-only collective on the CPU and copy around it, and
//             what do those copies cost (R2 gap 1)
//   survive   one allreduce node executed --iters times while an external
//             process pulls a rail: does the *op layer* fail over the way the
//             transport layer does (R2 gap 2)
//   staged    explicit D2H -> CPU collective -> H2D around accel matmuls, with
//             per-stage p50/p99 and two single-machine references (the R3 base)
//   idle      transport only (bring-up check, no ggml)
//
// Roles: server = rank 0 (395-A), client = rank 1 (395-B).
//
// No credentials, no paths outside HOME; driven by e3/scripts/r2_gate.py.

#include "comm_op.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ops.h"
#include "rail.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <time.h>
#include <vector>

namespace {

struct Args {
    std::string role = "server";  // server | client
    std::string mode = "graph";
    std::string peer = "";
    int port = 18516;
    std::vector<std::string> devs = {"enp101s0", "enp101s0d1"};
    size_t staging_mib = 8;
    bool no_comm = false;
    int iters = 20;
    int bench_mib = 1;
    int bench_kib = 0;  // overrides bench_mib when > 0 (payload sweep below 1 MiB)
    int check_every = 50;
    int report_every = 200;
    bool verbose = false;
    // Data-plane completion deadline, ms. 0 = the runner default below. This is
    // the cost of a dead rail, so R3 needs it tunable; see RailSet::poll_slice_ns.
    // The tools/roce library keeps its own 2 s (gates, one-off bench runs); the
    // runner's default is 100 ms because that is 37x the measured p99 of an
    // idle-link collective (2.7 ms) and turns a rail pull into a 100 ms hole
    // instead of a 2 s one.
    int poll_ms = 0;
    // sched mode only: pin the second matmul (and its weight) back to the accel
    // backend. Without it the scheduler leaves everything after the CPU-only
    // collective on the CPU, so "sched costs ~1 ms" would really be "sched
    // pushed the graph onto the CPU".
    bool pin_accel = false;
    // staged mode only, diagnostic: keep the big accel buffers allocated but skip
    // the matmuls inside the loop. Separates 'the allocation exists' from 'the GPU
    // is executing' when the collective's in-pipeline cost is being accounted.
    bool skip_compute = false;
    // staged mode only: the three knobs round 16 asked for, one per candidate
    // mechanism. All three are diagnostic, none changes what is computed.
    //   cpu_threads  ggml_backend_cpu_set_n_threads()   -> is it the CPU pool?
    //   pre_d2h_us   sleep between the accel matmul and the D2H copy
    //                -> does the collective recover when the GPU gets time to
    //                   finish whatever the synchronise did not wait for?
    //   first_probe  N collectives *before* any accel work
    //                -> is the cost a function of the collective, or of the
    //                   process having run GPU work already?
    int cpu_threads = 0;  // 0 = backend default (one per core)
    int pre_d2h_us = 0;   // 0 = no gap (round 16 behaviour)
    int first_probe = 0;  // 0 = no pre-compute probe
    // Run the collective twice per iteration and time both. If the second one is
    // fast, the ~2 ms band is a per-call cold path (something sleeps between
    // calls); if both are slow, it is the peer or the transport.
    bool double_comm = false;
    // problem sizes for the graph mode
    int64_t K = 512;  // in-features
    int64_t M = 256;  // out-features (per-rank partials sum to the same M)
    int64_t L = 64;   // second matmul out-features
};

void usage(const char * p) {
    std::printf(
        "usage: %s [--role server|client] [--mode graph|bench|alltoall|d2h|sched|staged|survive|idle]\n"
        "          [--peer IP] [--port N] [--devs a,b] [--staging-mib N]\n"
        "          [--no-comm] [--iters N] [--bench-mib N|--bench-kib N] [--K N] [--M N] [--L N]\n"
        "          [--check-every N] [--report-every N] [--poll-ms N] [--pin-accel] [--verbose]\n"
        "          [--skip-compute] [--cpu-threads N] [--pre-d2h-us N] [--first-probe N] "
        "[--double-comm]\n"
        "        (--poll-ms defaults to 100; 2000 restores the old 2 s behaviour)\n",
        p);
}

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto val = [&]() { return std::string(argv[++i]); };
        if (k == "--role" && i + 1 < argc) a.role = val();
        else if (k == "--mode" && i + 1 < argc) a.mode = val();
        else if (k == "--peer" && i + 1 < argc) a.peer = val();
        else if (k == "--port" && i + 1 < argc) a.port = std::stoi(val());
        else if (k == "--devs" && i + 1 < argc) {
            const std::string v = val();
            a.devs.clear();
            size_t s = 0;
            while (s <= v.size()) {
                const size_t c = v.find(',', s);
                a.devs.push_back(v.substr(s, c == std::string::npos ? std::string::npos : c - s));
                if (c == std::string::npos) break;
                s = c + 1;
            }
        }
        else if (k == "--staging-mib" && i + 1 < argc) a.staging_mib = (size_t) std::stoul(val());
        else if (k == "--iters" && i + 1 < argc) a.iters = std::stoi(val());
        else if (k == "--bench-mib" && i + 1 < argc) a.bench_mib = std::stoi(val());
        else if (k == "--bench-kib" && i + 1 < argc) a.bench_kib = std::stoi(val());
        else if (k == "--K" && i + 1 < argc) a.K = std::stoll(val());
        else if (k == "--M" && i + 1 < argc) a.M = std::stoll(val());
        else if (k == "--L" && i + 1 < argc) a.L = std::stoll(val());
        else if (k == "--no-comm") a.no_comm = true;
        else if (k == "--check-every" && i + 1 < argc) a.check_every = std::max(1, std::stoi(val()));
        else if (k == "--report-every" && i + 1 < argc) a.report_every = std::max(1, std::stoi(val()));
        else if (k == "--poll-ms" && i + 1 < argc) a.poll_ms = std::stoi(val());
        else if (k == "--pin-accel") a.pin_accel = true;
        else if (k == "--skip-compute") a.skip_compute = true;
        else if (k == "--cpu-threads" && i + 1 < argc) a.cpu_threads = std::max(0, std::stoi(val()));
        else if (k == "--pre-d2h-us" && i + 1 < argc) a.pre_d2h_us = std::max(0, std::stoi(val()));
        else if (k == "--first-probe" && i + 1 < argc) a.first_probe = std::max(0, std::stoi(val()));
        else if (k == "--double-comm") a.double_comm = true;
        else if (k == "--verbose") a.verbose = true;
        else { usage(argv[0]); std::exit(2); }
    }
    return a;
}

// Set by main() once the transport is up; the graph ops read it as userdata.
ggml_comm g_comm;

uint64_t fnv1a(const void * p, size_t n) {
    const auto * b = static_cast<const uint8_t *>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

// Deterministic filler. Values are kept small and exactly representable so an
// fp32 mismatch is a real mismatch and not a rounding of the fixture.
void fill_lcg(float * p, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; ++i) {
        s = s * 1664525u + 1013904223u;
        p[i] = (float) ((int32_t) (s >> 16) % 1000) / 1000.0f;  // [-1, 1) in 1e-3 steps
    }
}

struct GraphPair {
    ggml_context * ctx = nullptr;
    ggml_cgraph * graph = nullptr;
    ggml_backend_buffer_t buf = nullptr;
};

bool make_ctx(ggml_context ** ctx, size_t bytes) {
    ggml_init_params ip{};
    ip.mem_size = bytes;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    *ctx = ggml_init(ip);
    return *ctx != nullptr;
}

int run_graph_mode(const Args & a) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::fprintf(stderr, "comm_pair: no CPU backend\n");
        return 1;
    }

    const int64_t K = a.K, M = a.M, L = a.L;

    // --- graph 1: the distributed one -------------------------------------
    ggml_context * ctx = nullptr;
    if (!make_ctx(&ctx, ggml_tensor_overhead() * 32 + ggml_graph_overhead())) return 1;
    ggml_tensor * W_loc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);  // [in, out]
    ggml_tensor * W1   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);  // peer's copy (reference only)
    ggml_tensor * x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * V    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, L);
    ggml_tensor * y0   = ggml_mul_mat(ctx, W_loc, x);   // [M, 1] partial product of this rank
    ggml_tensor * y    = ggml_comm_allreduce_tagged(ctx, y0, &g_comm, "graph.allreduce");  // [M, 1] full product
    ggml_tensor * z    = ggml_mul_mat(ctx, V, y);       // [L, 1]
    ggml_cgraph * g1   = ggml_new_graph(ctx);
    ggml_build_forward_expand(g1, z);

    // --- graph 2: single-machine reference, same kernels -------------------
    ggml_context * rctx = nullptr;
    if (!make_ctx(&rctx, ggml_tensor_overhead() * 32 + ggml_graph_overhead())) return 1;
    ggml_tensor * rW0 = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, M);
    ggml_tensor * rW1 = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, M);
    ggml_tensor * rx  = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * rV  = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, M, L);
    ggml_tensor * rY  = ggml_mul_mat(rctx, ggml_add(rctx, rW0, rW1), rx);
    ggml_tensor * rZ  = ggml_mul_mat(rctx, rV, rY);
    ggml_cgraph * g2  = ggml_new_graph(rctx);
    ggml_build_forward_expand(g2, rZ);

    ggml_backend_buffer_t b1 = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    ggml_backend_buffer_t b2 = ggml_backend_alloc_ctx_tensors(rctx, cpu);
    if (!b1 || !b2) {
        std::fprintf(stderr, "comm_pair: alloc_ctx_tensors failed\n");
        return 1;
    }

    // Fixtures: W0 and W1 are generated identically on both ranks; each rank
    // owns one of them, and the reference owns the sum.
    std::vector<float> h(K * M), h1(K * M), hx((size_t) K), hv((size_t) (M * L));
    fill_lcg(h.data(), h.size(), 1000u);   // W0
    fill_lcg(h1.data(), h1.size(), 2000u); // W1
    fill_lcg(hx.data(), hx.size(), 3000u); // x
    fill_lcg(hv.data(), hv.size(), 4000u); // V

    const int rank = g_comm.rs ? g_comm.rs->rank : 0;
    ggml_backend_tensor_set(W_loc, (rank == 0 ? h : h1).data(), 0, ggml_nbytes(W_loc));
    ggml_backend_tensor_set(W1, h1.data(), 0, ggml_nbytes(W1));
    ggml_backend_tensor_set(x, hx.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(V, hv.data(), 0, ggml_nbytes(V));
    ggml_backend_tensor_set(rW0, h.data(), 0, ggml_nbytes(rW0));
    ggml_backend_tensor_set(rW1, h1.data(), 0, ggml_nbytes(rW1));
    ggml_backend_tensor_set(rx, hx.data(), 0, ggml_nbytes(rx));
    ggml_backend_tensor_set(rV, hv.data(), 0, ggml_nbytes(rV));

    // --- run -------------------------------------------------------------
    const int64_t t0 = ggml_time_us();
    const ggml_status s1 = ggml_backend_graph_compute(cpu, g1);
    const int64_t t1 = ggml_time_us();
    const ggml_status s2 = ggml_backend_graph_compute(cpu, g2);
    ggml_backend_synchronize(cpu);
    const int64_t t2 = ggml_time_us();
    if (s1 != GGML_STATUS_SUCCESS || s2 != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "comm_pair: compute failed %d/%d\n", (int) s1, (int) s2);
        return 1;
    }

    std::vector<float> hz((size_t) a.L), hzr((size_t) a.L);
    ggml_backend_tensor_get(z, hz.data(), 0, ggml_nbytes(z));
    ggml_backend_tensor_get(rZ, hzr.data(), 0, ggml_nbytes(rZ));

    double max_abs = 0.0, max_rel = 0.0, scale = 0.0;
    for (int64_t i = 0; i < L; ++i) scale = std::fmax(scale, std::fabs((double) hzr[(size_t) i]));
    for (int64_t i = 0; i < L; ++i) {
        const double d = std::fabs((double) hz[(size_t) i] - (double) hzr[(size_t) i]);
        max_abs = std::fmax(max_abs, d);
        if (scale > 0) max_rel = std::fmax(max_rel, d / scale);
    }

    std::printf("MODE graph BLOCK 1\n");
    std::printf("RANK %d ACTIVE %d\n", rank, g_comm.active ? 1 : 0);
    std::printf("PROBLEM K=%lld M=%lld L=%lld\n", (long long) K, (long long) M, (long long) L);
    ggml_comm_report(&g_comm);
    std::printf("ALLREDUCE_ELEMS %lld\n", (long long) M);
    std::printf("Z_FIRST4 %.8f %.8f %.8f %.8f\n", hz[0], hz[1], hz[2], hz[3]);
    std::printf("ZREF_FIRST4 %.8f %.8f %.8f %.8f\n", hzr[0], hzr[1], hzr[2], hzr[3]);
    std::printf("Z_FNV64 %016llx\n", (unsigned long long) fnv1a(hz.data(), hz.size() * sizeof(float)));
    std::printf("ZREF_FNV64 %016llx\n", (unsigned long long) fnv1a(hzr.data(), hzr.size() * sizeof(float)));
    std::printf("MAX_ABS_ERR %.9g\n", max_abs);
    std::printf("MAX_REL_ERR %.9g\n", max_rel);
    // fp16 has ~1e-3 relative resolution; the gate is "equal within fp16 tol".
    std::printf("EQUAL_WITHIN_FP16 %s\n", max_rel <= 1e-3 ? "PASS" : "FAIL");
    std::printf("T_GRAPH_US %lld T_REF_US %lld\n", (long long) (t1 - t0), (long long) (t2 - t1));

    ggml_backend_buffer_free(b1);
    ggml_backend_buffer_free(b2);
    ggml_free(ctx);
    ggml_free(rctx);
    ggml_backend_free(cpu);
    return max_rel <= 1e-3 ? 0 : 1;
}

int run_bench_mode(const Args & a) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return 1;

    const size_t bytes = a.bench_kib > 0 ? (size_t) a.bench_kib * 1024u
                                        : (size_t) a.bench_mib * 1024u * 1024u;
    const size_t n = bytes / sizeof(float);
    ggml_context * ctx = nullptr;
    if (!make_ctx(&ctx, ggml_tensor_overhead() * 8 + ggml_graph_overhead())) return 1;
    ggml_tensor * a0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) n);
    ggml_tensor * y = ggml_comm_allreduce(ctx, a0, &g_comm);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buf) return 1;

    std::vector<float> h(n);
    fill_lcg(h.data(), n, 77u);
    ggml_backend_tensor_set(a0, h.data(), 0, ggml_nbytes(a0));

    // warm-up (QP caches, page faults, staging alloc)
    ggml_backend_graph_compute(cpu, g);
    ggml_backend_synchronize(cpu);

    std::vector<double> ms;
    ms.reserve((size_t) a.iters);
    for (int i = 0; i < a.iters; ++i) {
        const int64_t t0 = ggml_time_us();
        ggml_backend_graph_compute(cpu, g);
        ggml_backend_synchronize(cpu);
        ms.push_back((double) (ggml_time_us() - t0) / 1000.0);
    }
    double sum = 0, best = 1e30;
    for (double v : ms) { sum += v; best = std::fmin(best, v); }
    const double avg = sum / (double) ms.size();

    std::printf("MODE bench BLOCK 1\n");
    std::printf("RANK %d ACTIVE %d\n", g_comm.rs ? g_comm.rs->rank : 0, g_comm.active ? 1 : 0);
    std::printf("BYTES %zu ITERS %d\n", bytes, a.iters);
    std::printf("OP_AVG_MS %.3f OP_BEST_MS %.3f\n", avg, best);
    std::printf("GBPS_AVG %.3f (payload bytes moved per direction, wall clock of one op)\n",
                bytes / (avg / 1000.0) / 1e9);
    ggml_comm_report(&g_comm);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return 0;
}

int run_alltoall_mode(const Args & a) {
    (void) a;
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return 1;

    // Mismatched on purpose: rank 0 ships 8 int64 and receives 5,
    // rank 1 ships 5 and receives 8. Capacity must hold the larger side.
    ggml_context * ctx = nullptr;
    if (!make_ctx(&ctx, ggml_tensor_overhead() * 8 + ggml_graph_overhead())) return 1;
    ggml_tensor * snd = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, 8);
    ggml_tensor * guard = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    ggml_comm_a2av cfg;
    cfg.comm = &g_comm;
    const int rank = g_comm.rs ? g_comm.rs->rank : 0;
    if (rank == 0) {
        cfg.sendcounts[0] = 0; cfg.sendcounts[1] = 8;
        cfg.recvcounts[0] = 0; cfg.recvcounts[1] = 5;
    } else {
        cfg.sendcounts[0] = 5; cfg.sendcounts[1] = 0;
        cfg.recvcounts[0] = 8; cfg.recvcounts[1] = 0;
    }
    ggml_tensor * out = ggml_comm_alltoallv_i64(ctx, snd, guard, &cfg);
    ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buf) return 1;

    const int32_t one = 1;
    ggml_backend_tensor_set(guard, &one, 0, sizeof(one));
    std::vector<int64_t> mine(8);
    for (int i = 0; i < 8; ++i) mine[(size_t) i] = (int64_t) rank * 1000 + i;  // rank-tagged
    ggml_backend_tensor_set(snd, mine.data(), 0, ggml_nbytes(snd));

    const ggml_status st = ggml_backend_graph_compute(cpu, g);
    ggml_backend_synchronize(cpu);
    if (st != GGML_STATUS_SUCCESS) {
        std::printf("A2AV_COMPUTE FAIL %d\n", (int) st);
        return 1;
    }

    std::vector<int64_t> got(8, -1);
    ggml_backend_tensor_get(out, got.data(), 0, ggml_nbytes(out));

    // Expected: the peer's block at the front, laid out by source rank.
    const int peer = 1 - rank;
    const size_t n_expect = (size_t) (rank == 0 ? 5 : 8);
    bool ok = true;
    for (size_t i = 0; i < n_expect; ++i) {
        const int64_t want = (int64_t) peer * 1000 + (int64_t) i;
        if (got[i] != want) {
            ok = false;
            std::printf("A2AV_MISMATCH idx=%zu got=%lld want=%lld\n", i, (long long) got[i],
                        (long long) want);
        }
    }
    std::printf("MODE alltoall BLOCK 1\n");
    std::printf("RANK %d ACTIVE %d\n", rank, g_comm.active ? 1 : 0);
    std::printf("SENDS %zu RECVS %zu\n", cfg.sendcounts[peer], cfg.recvcounts[peer]);
    std::printf("GOT:");
    for (size_t i = 0; i < n_expect; ++i) std::printf(" %lld", (long long) got[i]);
    std::printf("\n");
    std::printf("A2AV_VERIFY %s\n", ok ? "PASS" : "FAIL");
    ggml_comm_report(&g_comm);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}

int run_d2h_mode(const Args & a) {
    (void) a;
    ggml_backend_load_all();
    const size_t nd = ggml_backend_dev_count();
    ggml_backend_dev_t gpu = nullptr;
    for (size_t i = 0; i < nd; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        std::printf("DEV %zu %s type=%d\n", i, ggml_backend_dev_name(d), (int) ggml_backend_dev_type(d));
        // Strix Halo reports its ROCm device as IGPU (host memory), not GPU.
        // Both matter here: what we measure is the copy the scheduler would
        // insert for a CPU-side collective.
        if (!gpu && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            gpu = d;
        }
    }
    if (!gpu) {
        std::printf("D2H_NO_GPU\n");
        return 0;
    }
    ggml_backend_t be = ggml_backend_dev_init(gpu, nullptr);
    if (!be) {
        std::printf("D2H_INIT_FAIL\n");
        return 1;
    }

    // Sizes that matter for the collectives: an attention/MLP allreduce payload.
    const size_t sizes[] = {64u << 10, 256u << 10, 1u << 20, 4u << 20, 16u << 20};
    for (size_t sz : sizes) {
        ggml_init_params ip{};
        ip.mem_size = ggml_tensor_overhead() * 4;
        ip.no_alloc = true;
        ip.mem_buffer = nullptr;
        ggml_context * ctx = ggml_init(ip);
        ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) (sz / sizeof(float)));
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
        if (!buf) {
            std::printf("SIZE %zu ALLOC_FAIL\n", sz);
            ggml_free(ctx);
            continue;
        }
        std::vector<uint8_t> host(sz, 1);
        ggml_backend_tensor_set(t, host.data(), 0, sz);
        ggml_backend_synchronize(be);
        // warm-up then a small series; H2D is measured too so the asymmetry of
        // the APU path is visible in the table rather than assumed.
        double best_g = 1e30, best_s = 1e30;
        for (int i = 0; i < 6; ++i) {
            int64_t t0 = ggml_time_us();
            ggml_backend_tensor_get(t, host.data(), 0, sz);
            ggml_backend_synchronize(be);
            best_g = std::fmin(best_g, (double) (ggml_time_us() - t0));
            t0 = ggml_time_us();
            ggml_backend_tensor_set(t, host.data(), 0, sz);
            ggml_backend_synchronize(be);
            best_s = std::fmin(best_s, (double) (ggml_time_us() - t0));
        }
        std::printf("SIZE %zu D2H_US %.1f D2H_GBPS %.2f H2D_US %.1f H2D_GBPS %.2f\n", sz, best_g,
                    sz / (best_g * 1e3), best_s, sz / (best_s * 1e3));
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
    }
    ggml_backend_free(be);
    return 0;
}

// Best-of-6 D2H/H2D for `bytes` on `be`. Own context, so it can run after the
// scheduler has already allocated its own buffers.
bool measure_copy(ggml_backend_t be, size_t bytes, double & d2h_us, double & h2d_us) {
    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() * 4;
    ip.mem_buffer = nullptr;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return false;
    ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) (bytes / sizeof(float)));
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, be);
    if (!buf) {
        ggml_free(ctx);
        return false;
    }
    std::vector<uint8_t> host(bytes, 1);
    ggml_backend_tensor_set(t, host.data(), 0, bytes);
    ggml_backend_synchronize(be);
    double bg = 1e30, bs = 1e30;
    for (int i = 0; i < 6; ++i) {
        int64_t t0 = ggml_time_us();
        ggml_backend_tensor_get(t, host.data(), 0, bytes);
        ggml_backend_synchronize(be);
        bg = std::fmin(bg, (double) (ggml_time_us() - t0));
        t0 = ggml_time_us();
        ggml_backend_tensor_set(t, host.data(), 0, bytes);
        ggml_backend_synchronize(be);
        bs = std::fmin(bs, (double) (ggml_time_us() - t0));
    }
    d2h_us = bg;
    h2d_us = bs;
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

// --- sched: let ggml_backend_sched place a graph containing a CPU-only op ----
//
// R2's first gap. Same graph shape as `graph` mode, but here the scheduler
// decides where every node runs: the accel backend is registered first (higher
// priority), the CPU second, and nothing is assigned by hand. What we want to
// know is (a) does the scheduler move the collective to the CPU instead of
// failing, (b) how many splits/copies that costs, and (c) what the copies cost
// at the payload size the collective actually carries.
int run_sched_mode(const Args & a) {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::printf("SCHED_NO_CPU\n");
        return 1;
    }

    ggml_backend_dev_t accdev = nullptr;
    const size_t nd = ggml_backend_dev_count();
    for (size_t i = 0; i < nd; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        std::printf("DEV %zu %s type=%d\n", i, ggml_backend_dev_name(d),
                    (int) ggml_backend_dev_type(d));
        // Strix Halo reports its ROCm device as IGPU (host memory), not GPU, so
        // "not CPU" is the test (same as d2h mode).
        if (!accdev && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            accdev = d;
        }
    }
    if (!accdev) {
        std::printf("SCHED_NO_ACCEL detail=only-CPU-devices\n");
        ggml_backend_free(cpu);
        return 0;
    }
    ggml_backend_t acc = ggml_backend_dev_init(accdev, nullptr);
    if (!acc) {
        std::printf("SCHED_ACCEL_INIT_FAIL dev=%s\n", ggml_backend_dev_name(accdev));
        ggml_backend_free(cpu);
        return 1;
    }

    ggml_backend_t backs[2] = {acc, cpu};
    ggml_backend_sched_t sched =
        ggml_backend_sched_new(backs, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, false);
    if (!sched) {
        std::printf("SCHED_NEW_FAIL\n");
        ggml_backend_free(acc);
        ggml_backend_free(cpu);
        return 1;
    }

    const int64_t K = a.K, M = a.M, L = a.L;

    ggml_context * ctx = nullptr;
    if (!make_ctx(&ctx, ggml_tensor_overhead() * 32 + ggml_graph_overhead())) return 1;
    ggml_tensor * W_loc = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    ggml_tensor * x     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * V     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, M, L);
    ggml_tensor * y0    = ggml_mul_mat(ctx, W_loc, x);
    ggml_tensor * y     = ggml_comm_allreduce_tagged(ctx, y0, &g_comm, "sched.allreduce");
    ggml_tensor * z     = ggml_mul_mat(ctx, V, y);
    ggml_cgraph * g1    = ggml_new_graph(ctx);
    ggml_build_forward_expand(g1, z);

    ggml_context * rctx = nullptr;
    if (!make_ctx(&rctx, ggml_tensor_overhead() * 32 + ggml_graph_overhead())) return 1;
    ggml_tensor * rW0 = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, M);
    ggml_tensor * rW1 = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, M);
    ggml_tensor * rx  = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, K, 1);
    ggml_tensor * rV  = ggml_new_tensor_2d(rctx, GGML_TYPE_F32, M, L);
    ggml_tensor * rY  = ggml_mul_mat(rctx, ggml_add(rctx, rW0, rW1), rx);
    ggml_tensor * rZ  = ggml_mul_mat(rctx, rV, rY);
    ggml_cgraph * g2  = ggml_new_graph(rctx);
    ggml_build_forward_expand(g2, rZ);

    ggml_backend_buffer_t b2 = ggml_backend_alloc_ctx_tensors(rctx, cpu);
    if (!b2) {
        std::printf("SCHED_REF_ALLOC_FAIL\n");
        return 1;
    }
    if (a.pin_accel) {
        // Everything downstream of the collective goes back to the accelerator;
        // the scheduler has to insert the H2D copy that makes that legal.
        ggml_backend_sched_set_tensor_backend(sched, V, acc);
        ggml_backend_sched_set_tensor_backend(sched, z, acc);
    }
    if (!ggml_backend_sched_alloc_graph(sched, g1)) {
        std::printf("SCHED_ALLOC_FAIL\n");
        ggml_backend_buffer_free(b2);
        return 1;
    }

    auto where = [&](ggml_tensor * t) -> const char * {
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched, t);
        return b ? ggml_backend_name(b) : "none";
    };

    std::vector<float> h(K * M), h1(K * M), hx((size_t) K), hv((size_t) (M * L));
    fill_lcg(h.data(), h.size(), 1000u);   // W0
    fill_lcg(h1.data(), h1.size(), 2000u); // W1
    fill_lcg(hx.data(), hx.size(), 3000u); // x
    fill_lcg(hv.data(), hv.size(), 4000u); // V

    const int rank = g_comm.rs ? g_comm.rs->rank : 0;
    ggml_backend_tensor_set(W_loc, (rank == 0 ? h : h1).data(), 0, ggml_nbytes(W_loc));
    ggml_backend_tensor_set(x, hx.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(V, hv.data(), 0, ggml_nbytes(V));
    ggml_backend_tensor_set(rW0, h.data(), 0, ggml_nbytes(rW0));
    ggml_backend_tensor_set(rW1, h1.data(), 0, ggml_nbytes(rW1));
    ggml_backend_tensor_set(rx, hx.data(), 0, ggml_nbytes(rx));
    ggml_backend_tensor_set(rV, hv.data(), 0, ggml_nbytes(rV));

    // First run pays any one-off split/allocation work; the average below is of
    // the three runs after it.
    const int64_t t0 = ggml_time_us();
    const ggml_status s1 = ggml_backend_sched_graph_compute(sched, g1);
    ggml_backend_sched_synchronize(sched);
    const int64_t t_first = ggml_time_us() - t0;
    int64_t t_sched_sum = 0;
    for (int i = 0; i < 3; ++i) {
        const int64_t ti = ggml_time_us();
        ggml_backend_sched_graph_compute(sched, g1);
        ggml_backend_sched_synchronize(sched);
        t_sched_sum += ggml_time_us() - ti;
    }

    const ggml_status s2 = ggml_backend_graph_compute(cpu, g2);
    ggml_backend_synchronize(cpu);
    int64_t t_ref_sum = 0;
    for (int i = 0; i < 3; ++i) {
        const int64_t ti = ggml_time_us();
        ggml_backend_graph_compute(cpu, g2);
        ggml_backend_synchronize(cpu);
        t_ref_sum += ggml_time_us() - ti;
    }
    if (s1 != GGML_STATUS_SUCCESS || s2 != GGML_STATUS_SUCCESS) {
        std::printf("SCHED_COMPUTE_FAIL %d/%d\n", (int) s1, (int) s2);
        return 1;
    }

    std::vector<float> hz((size_t) a.L), hzr((size_t) a.L);
    ggml_backend_tensor_get(z, hz.data(), 0, ggml_nbytes(z));
    ggml_backend_tensor_get(rZ, hzr.data(), 0, ggml_nbytes(rZ));

    // Read the collective's own output back and compare it to rY = (W0+W1)*x.
    // This separates "the collective produced the wrong value" from "the value
    // did not survive the trip to whichever backend runs the consumer" — the
    // pinned layout fails Z but this stays correct (runner-r2c.md).
    {
        std::vector<float> hy((size_t) M), hyr((size_t) M);
        ggml_backend_tensor_get(y, hy.data(), 0, ggml_nbytes(y));
        ggml_backend_tensor_get(rY, hyr.data(), 0, ggml_nbytes(rY));
        double y_max_abs = 0.0, y_scale = 0.0;
        for (int64_t i = 0; i < M; ++i) {
            y_scale = std::fmax(y_scale, std::fabs((double) hyr[(size_t) i]));
        }
        for (int64_t i = 0; i < M; ++i) {
            y_max_abs =
                std::fmax(y_max_abs, std::fabs((double) hy[(size_t) i] - (double) hyr[(size_t) i]));
        }
        std::printf("Y_FNV64 %016llx YREF_FNV64 %016llx Y_MAX_REL_ERR %.9g\n",
                    (unsigned long long) fnv1a(hy.data(), hy.size() * sizeof(float)),
                    (unsigned long long) fnv1a(hyr.data(), hyr.size() * sizeof(float)),
                    y_scale > 0 ? y_max_abs / y_scale : y_max_abs);
    }

    double max_abs = 0.0, max_rel = 0.0, scale = 0.0;
    for (int64_t i = 0; i < L; ++i) scale = std::fmax(scale, std::fabs((double) hzr[(size_t) i]));
    for (int64_t i = 0; i < L; ++i) {
        const double d = std::fabs((double) hz[(size_t) i] - (double) hzr[(size_t) i]);
        max_abs = std::fmax(max_abs, d);
        if (scale > 0) max_rel = std::fmax(max_rel, d / scale);
    }

    const size_t payload = ggml_nbytes(y);
    double d2h = -1, h2d = -1;
    const bool copied = measure_copy(acc, payload, d2h, h2d);

    // Control: the same three matmuls with no CPU-only node, so the whole graph
    // stays on the accel backend. Without this number "sched is slow" cannot be
    // separated from "this iGPU backend has a fixed per-graph cost".
    int64_t t_accel_avg = -1;
    {
        ggml_context * gctx = nullptr;
        if (make_ctx(&gctx, ggml_tensor_overhead() * 16 + ggml_graph_overhead())) {
            ggml_tensor * gW = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, M);
            ggml_tensor * gx = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 1);
            ggml_tensor * gV = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, M, L);
            ggml_tensor * gY = ggml_mul_mat(gctx, gW, gx);
            ggml_tensor * gZ = ggml_mul_mat(gctx, gV, gY);
            ggml_cgraph * g3 = ggml_new_graph(gctx);
            ggml_build_forward_expand(g3, gZ);
            ggml_backend_buffer_t bg = ggml_backend_alloc_ctx_tensors(gctx, acc);
            if (bg) {
                ggml_backend_tensor_set(gW, (rank == 0 ? h : h1).data(), 0, ggml_nbytes(gW));
                ggml_backend_tensor_set(gx, hx.data(), 0, ggml_nbytes(gx));
                ggml_backend_tensor_set(gV, hv.data(), 0, ggml_nbytes(gV));
                ggml_backend_synchronize(acc);  // warm: first launch loads kernels
                ggml_backend_graph_compute(acc, g3);
                ggml_backend_synchronize(acc);
                int64_t sum = 0;
                for (int i = 0; i < 3; ++i) {
                    const int64_t ti = ggml_time_us();
                    ggml_backend_graph_compute(acc, g3);
                    ggml_backend_synchronize(acc);
                    sum += ggml_time_us() - ti;
                }
                t_accel_avg = sum / 3;
                ggml_backend_buffer_free(bg);
            }
            ggml_free(gctx);
        }
    }

    std::printf("MODE sched BLOCK 1\n");
    std::printf("RANK %d ACTIVE %d\n", rank, g_comm.active ? 1 : 0);
    std::printf("SCHED_ACCEL %s\n", ggml_backend_name(acc));
    std::printf("SCHED_PIN pin_accel=%d\n", a.pin_accel ? 1 : 0);
    std::printf("SCHED_SPLITS n=%d copies=%d\n", ggml_backend_sched_get_n_splits(sched),
                ggml_backend_sched_get_n_copies(sched));
    std::printf("SCHED_LAYOUT W_loc=%s x=%s y0=%s allreduce=%s z=%s\n", where(W_loc), where(x),
                where(y0), where(y), where(z));
    // Which buffer actually holds the collective's output. The callback writes
    // dst->data on the host, so this must be a host-visible buffer — after a pin
    // it is not, and the result is silently wrong (runner-r2c.md).
    std::printf("SCHED_BUF allreduce_out=%s\n",
                y->buffer ? ggml_backend_buffer_name(y->buffer) : "none");
    std::printf("PROBLEM K=%lld M=%lld L=%lld PAYLOAD_BYTES %zu\n", (long long) K, (long long) M,
                (long long) L, payload);
    std::printf("T_SCHED_FIRST_US %lld T_SCHED_AVG_US %.1f T_CPUREF_AVG_US %.1f\n",
                (long long) t_first, t_sched_sum / 3.0, t_ref_sum / 3.0);
    if (t_accel_avg >= 0) {
        std::printf("T_ACCEL_ONLY_AVG_US %lld (same 3 matmuls, no CPU node)\n",
                    (long long) t_accel_avg);
    }
    if (copied) {
        std::printf("COPY_AT_PAYLOAD D2H_US %.1f H2D_US %.1f ROUNDTRIP_PCT_OF_SCHED %.1f\n", d2h,
                    h2d, 100.0 * (d2h + h2d) / (t_sched_sum / 3.0));
    } else {
        std::printf("COPY_AT_PAYLOAD FAIL\n");
    }
    std::printf("Z_FNV64 %016llx\n", (unsigned long long) fnv1a(hz.data(), hz.size() * sizeof(float)));
    std::printf("ZREF_FNV64 %016llx\n",
                (unsigned long long) fnv1a(hzr.data(), hzr.size() * sizeof(float)));
    std::printf("MAX_ABS_ERR %.9g\n", max_abs);
    std::printf("MAX_REL_ERR %.9g\n", max_rel);
    std::printf("EQUAL_WITHIN_FP16 %s\n", max_rel <= 1e-3 ? "PASS" : "FAIL");
    ggml_comm_report(&g_comm);

    ggml_backend_sched_free(sched);
    ggml_backend_buffer_free(b2);
    ggml_free(ctx);
    ggml_free(rctx);
    ggml_backend_free(acc);
    ggml_backend_free(cpu);
    return max_rel <= 1e-3 ? 0 : 1;
}

// --- staged: explicit D2H/H2D around a CPU-side collective -------------------
//
// The R3 foundation, gated before any graph in the fork is touched. The
// alternative route died in round 12: asking ggml_backend_sched to keep the
// consumer on the accel backend after a CPU-only collective produced values that
// were wrong by 1.0e7 *and* bit-identical on both ranks (ADR-0018 addendum 8),
// so cross-rank digest equality would have certified it. R3 therefore stages the
// collective through host memory by hand, and this mode is that handoff:
//
//   matmul on accel -> tensor_get straight into the CPU tensor (D2H)
//   -> allreduce as a CPU graph node -> tensor_set straight out of it (H2D)
//   -> matmul on accel
//
// No intermediate host buffers: the copy lands in, and leaves from, the exact
// memory the collective callback reads and writes. That is what R3 would do.
//
// Two single-machine references from the same fixtures:
//   * CPU   (W0+W1, same kernels)       — the gate criterion
//   * accel (same graph, no collective) — so a numeric delta of the iGPU backend
//     is not blamed on the handoff, and so "staging costs X" has a control
//
// Per-stage cost is reported as p50/p99 next to the mean: R3's "is TP=2 faster"
// is a budget question, and round 14/15 measured the same op-level mean drifting
// 834 -> 1513 -> 8671 us across runs, which a single mean cannot express.
int run_staged_mode(const Args & a) {
    ggml_backend_load_all();
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) {
        std::printf("STAGED_NO_CPU\n");
        return 1;
    }
    // Candidate 3 of the round-16 coupling: the CPU backend pool competes with the
    // collective's single-threaded completion path. A graph this small does not
    // need nproc threads.
    if (a.cpu_threads > 0) {
        ggml_backend_cpu_set_n_threads(cpu, a.cpu_threads);
    }

    ggml_backend_dev_t accdev = nullptr;
    const size_t nd = ggml_backend_dev_count();
    for (size_t i = 0; i < nd; ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        std::printf("DEV %zu %s type=%d\n", i, ggml_backend_dev_name(d),
                    (int) ggml_backend_dev_type(d));
        if (!accdev && ggml_backend_dev_type(d) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            accdev = d;
        }
    }
    if (!accdev) {
        std::printf("STAGED_NO_ACCEL detail=only-CPU-devices\n");
        ggml_backend_free(cpu);
        return 1;
    }
    ggml_backend_t acc = ggml_backend_dev_init(accdev, nullptr);
    if (!acc) {
        std::printf("STAGED_ACCEL_INIT_FAIL dev=%s\n", ggml_backend_dev_name(accdev));
        ggml_backend_free(cpu);
        return 1;
    }

    const int64_t K = a.K, M = a.M, L = a.L;
    const size_t payload = (size_t) M * sizeof(float);
    const int iters = a.iters < 1 ? 1 : a.iters;

    ggml_context * cA = nullptr;   // accel: partial product of this rank
    ggml_context * cB = nullptr;   // accel: consumer matmul, y fed from host
    ggml_context * cR = nullptr;   // accel: single-machine reference
    ggml_context * cX = nullptr;   // CPU:   single-machine reference
    ggml_context * cC = nullptr;   // CPU:   the collective
    ggml_cgraph * gA = nullptr;
    ggml_cgraph * gB = nullptr;
    ggml_cgraph * gR = nullptr;
    ggml_cgraph * gX = nullptr;
    ggml_cgraph * gC = nullptr;
    ggml_backend_buffer_t bA = nullptr, bB = nullptr, bR = nullptr, bX = nullptr,
                          bC = nullptr;
    ggml_tensor *W_loc = nullptr, *x = nullptr, *yA = nullptr;
    ggml_tensor *V2 = nullptr, *yH = nullptr, *zA = nullptr;
    ggml_tensor *Wsum = nullptr, *rx = nullptr, *rV = nullptr, *zAR = nullptr;
    ggml_tensor *rW0 = nullptr, *rW1 = nullptr, *rxx = nullptr, *rVV = nullptr, *rY = nullptr,
                *rZ = nullptr;
    ggml_tensor *hIn = nullptr, *yC = nullptr;

    const size_t ctx_bytes = ggml_tensor_overhead() * 32 + ggml_graph_overhead();
    auto cleanup = [&]() {
        if (bA) ggml_backend_buffer_free(bA);
        if (bB) ggml_backend_buffer_free(bB);
        if (bR) ggml_backend_buffer_free(bR);
        if (bX) ggml_backend_buffer_free(bX);
        if (bC) ggml_backend_buffer_free(bC);
        if (cA) ggml_free(cA);
        if (cB) ggml_free(cB);
        if (cR) ggml_free(cR);
        if (cX) ggml_free(cX);
        if (cC) ggml_free(cC);
    };

    if (!make_ctx(&cA, ctx_bytes) || !make_ctx(&cB, ctx_bytes) || !make_ctx(&cR, ctx_bytes) ||
        !make_ctx(&cX, ctx_bytes) || !make_ctx(&cC, ctx_bytes)) {
        std::printf("STAGED_CTX_FAIL\n");
        cleanup();
        ggml_backend_free(acc);
        ggml_backend_free(cpu);
        return 1;
    }

    // (1) accel: y_partial = W_loc * x
    W_loc = ggml_new_tensor_2d(cA, GGML_TYPE_F32, K, M);
    x     = ggml_new_tensor_2d(cA, GGML_TYPE_F32, K, 1);
    yA    = ggml_mul_mat(cA, W_loc, x);
    gA    = ggml_new_graph(cA);
    ggml_build_forward_expand(gA, yA);

    // (2) accel: z = V * y, y written by the host copy
    V2 = ggml_new_tensor_2d(cB, GGML_TYPE_F32, M, L);
    yH = ggml_new_tensor_2d(cB, GGML_TYPE_F32, M, 1);
    zA = ggml_mul_mat(cB, V2, yH);
    gB = ggml_new_graph(cB);
    ggml_build_forward_expand(gB, zA);

    // (3) accel reference: same two matmuls, no collective at all
    Wsum = ggml_new_tensor_2d(cR, GGML_TYPE_F32, K, M);
    rx   = ggml_new_tensor_2d(cR, GGML_TYPE_F32, K, 1);
    rV   = ggml_new_tensor_2d(cR, GGML_TYPE_F32, M, L);
    zAR  = ggml_mul_mat(cR, rV, ggml_mul_mat(cR, Wsum, rx));
    gR   = ggml_new_graph(cR);
    ggml_build_forward_expand(gR, zAR);

    // (4) CPU reference: the same computation, same kernels as the graph mode
    rW0 = ggml_new_tensor_2d(cX, GGML_TYPE_F32, K, M);
    rW1 = ggml_new_tensor_2d(cX, GGML_TYPE_F32, K, M);
    rxx = ggml_new_tensor_2d(cX, GGML_TYPE_F32, K, 1);
    rVV = ggml_new_tensor_2d(cX, GGML_TYPE_F32, M, L);
    rY  = ggml_mul_mat(cX, ggml_add(cX, rW0, rW1), rxx);
    rZ  = ggml_mul_mat(cX, rVV, rY);
    gX  = ggml_new_graph(cX);
    ggml_build_forward_expand(gX, rZ);

    // (5) CPU: the collective, reading/writing the tensors the copies target
    hIn = ggml_new_tensor_2d(cC, GGML_TYPE_F32, M, 1);
    yC  = ggml_comm_allreduce_tagged(cC, hIn, &g_comm, "staged.allreduce");
    gC  = ggml_new_graph(cC);
    ggml_build_forward_expand(gC, yC);

    bA = ggml_backend_alloc_ctx_tensors(cA, acc);
    bB = ggml_backend_alloc_ctx_tensors(cB, acc);
    bR = ggml_backend_alloc_ctx_tensors(cR, acc);
    bX = ggml_backend_alloc_ctx_tensors(cX, cpu);
    bC = ggml_backend_alloc_ctx_tensors(cC, cpu);
    if (!bA || !bB || !bR || !bX || !bC) {
        std::printf("STAGED_ALLOC_FAIL A=%d B=%d R=%d X=%d C=%d\n", bA != nullptr, bB != nullptr,
                    bR != nullptr, bX != nullptr, bC != nullptr);
        cleanup();
        ggml_backend_free(acc);
        ggml_backend_free(cpu);
        return 1;
    }

    std::vector<float> h((size_t) (K * M)), h1((size_t) (K * M)), hsum((size_t) (K * M));
    std::vector<float> hx((size_t) K), hv((size_t) (M * L));
    fill_lcg(h.data(), h.size(), 1000u);    // W0
    fill_lcg(h1.data(), h1.size(), 2000u);  // W1
    fill_lcg(hx.data(), hx.size(), 3000u);  // x
    fill_lcg(hv.data(), hv.size(), 4000u);  // V
    for (size_t i = 0; i < h.size(); ++i) hsum[i] = h[i] + h1[i];

    const int rank = g_comm.rs ? g_comm.rs->rank : 0;
    ggml_backend_tensor_set(W_loc, (rank == 0 ? h : h1).data(), 0, ggml_nbytes(W_loc));
    ggml_backend_tensor_set(x, hx.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(V2, hv.data(), 0, ggml_nbytes(V2));
    ggml_backend_tensor_set(yH, hx.data(), 0, ggml_nbytes(yH));  // placeholder, overwritten
    ggml_backend_tensor_set(Wsum, hsum.data(), 0, ggml_nbytes(Wsum));
    ggml_backend_tensor_set(rx, hx.data(), 0, ggml_nbytes(rx));
    ggml_backend_tensor_set(rV, hv.data(), 0, ggml_nbytes(rV));
    ggml_backend_tensor_set(rW0, h.data(), 0, ggml_nbytes(rW0));
    ggml_backend_tensor_set(rW1, h1.data(), 0, ggml_nbytes(rW1));
    ggml_backend_tensor_set(rxx, hx.data(), 0, ggml_nbytes(rxx));
    ggml_backend_tensor_set(rVV, hv.data(), 0, ggml_nbytes(rVV));
    ggml_backend_tensor_set(hIn, std::vector<float>((size_t) M, 0.0f).data(), 0,
                            ggml_nbytes(hIn));

    std::vector<double> t_mm1, t_d2h, t_comm, t_h2d, t_mm2, t_all, t_comm2;
    int fail_stage = -1;

    // Pre-compute probe: the same collective, same buffers, before this process has
    // ever launched GPU work. If these are fast, the 40x is a function of the
    // process state (runtime threads/queues), not of the payload or the op.
    if (a.first_probe > 0) {
        std::vector<double> tp;
        for (int i = 0; i < a.first_probe; ++i) {
            const int64_t p0 = ggml_time_us();
            if (ggml_backend_graph_compute(cpu, gC) != GGML_STATUS_SUCCESS) {
                std::printf("STAGED_PREPROBE_FAIL\n");
                break;
            }
            ggml_backend_synchronize(cpu);
            tp.push_back((double) (ggml_time_us() - p0));
        }
        if (!tp.empty()) {
            std::vector<double> s = tp;
            std::sort(s.begin(), s.end());
            double sum = 0.0;
            for (double v : tp) sum += v;
            std::printf("STAGED_PREPROBE n=%zu p50=%.1f mean=%.1f min=%.1f max=%.1f\n", tp.size(),
                        s[(size_t) (0.5 * (double) (s.size() - 1) + 0.5)], sum / (double) tp.size(),
                        s.front(), s.back());
        }
    }

    // it == -1 is the untimed warm-up: first ROCm launch loads kernels, first
    // transport call touches QP caches, and neither belongs in a p50.
    for (int it = -1; it < iters && fail_stage < 0; ++it) {
        const int64_t t0 = ggml_time_us();
        if (!a.skip_compute && ggml_backend_graph_compute(acc, gA) != GGML_STATUS_SUCCESS) {
            fail_stage = 1;
            break;
        }
        ggml_backend_synchronize(acc);
        const int64_t t1 = ggml_time_us();
        // Candidate 2: give the runtime time to finish anything the synchronise did
        // not wait for. Only the D2H/collective boundary moves; the payload does not.
        if (a.pre_d2h_us > 0) {
            struct timespec ts;
            ts.tv_sec = a.pre_d2h_us / 1000000;
            ts.tv_nsec = (long) (a.pre_d2h_us % 1000000) * 1000L;
            nanosleep(&ts, nullptr);
        }
        // D2H straight into the CPU tensor the collective will read.
        ggml_backend_tensor_get(yA, hIn->data, 0, payload);
        ggml_backend_synchronize(acc);
        const int64_t t2 = ggml_time_us();
        // The collective itself: a graph node, not a side channel.
        if (ggml_backend_graph_compute(cpu, gC) != GGML_STATUS_SUCCESS) {
            fail_stage = 3;
            break;
        }
        ggml_backend_synchronize(cpu);
        const int64_t t3 = ggml_time_us();
        // Second identical collective, back to back: the difference between the two
        // is the part of the cost that is per-call rather than per-byte.
        if (a.double_comm) {
            if (ggml_backend_graph_compute(cpu, gC) != GGML_STATUS_SUCCESS) {
                fail_stage = 4;
                break;
            }
            ggml_backend_synchronize(cpu);
            if (it >= 0) t_comm2.push_back((double) (ggml_time_us() - t3));
        }
        // H2D straight out of the collective's output tensor.
        ggml_backend_tensor_set(yH, yC->data, 0, payload);
        ggml_backend_synchronize(acc);
        const int64_t t4 = ggml_time_us();
        if (!a.skip_compute && ggml_backend_graph_compute(acc, gB) != GGML_STATUS_SUCCESS) {
            fail_stage = 5;
            break;
        }
        ggml_backend_synchronize(acc);
        const int64_t t5 = ggml_time_us();
        if (it >= 0) {
            t_mm1.push_back((double) (t1 - t0));
            t_d2h.push_back((double) (t2 - t1));
            t_comm.push_back((double) (t3 - t2));
            t_h2d.push_back((double) (t4 - t3));
            t_mm2.push_back((double) (t5 - t4));
            t_all.push_back((double) (t5 - t0));
        }
    }
    if (fail_stage >= 0) {
        std::printf("STAGED_COMPUTE_FAIL stage=%d\n", fail_stage);
        cleanup();
        ggml_backend_free(acc);
        ggml_backend_free(cpu);
        return 1;
    }

    // --- references (computed after the timed loop, so they cost it nothing) --
    if (ggml_backend_graph_compute(acc, gR) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(cpu, gX) != GGML_STATUS_SUCCESS) {
        std::printf("STAGED_REF_FAIL\n");
        cleanup();
        ggml_backend_free(acc);
        ggml_backend_free(cpu);
        return 1;
    }
    ggml_backend_synchronize(acc);
    ggml_backend_synchronize(cpu);

    int64_t t_ref_sum = 0;
    for (int i = 0; i < 3; ++i) {
        const int64_t ti = ggml_time_us();
        ggml_backend_graph_compute(cpu, gX);
        ggml_backend_synchronize(cpu);
        t_ref_sum += ggml_time_us() - ti;
    }
    int64_t t_accref_sum = 0;
    for (int i = 0; i < 3; ++i) {
        const int64_t ti = ggml_time_us();
        ggml_backend_graph_compute(acc, gR);
        ggml_backend_synchronize(acc);
        t_accref_sum += ggml_time_us() - ti;
    }

    std::vector<float> hz((size_t) L), hzcpu((size_t) L), hzacc((size_t) L);
    std::vector<float> hy((size_t) M), hyref((size_t) M);
    ggml_backend_tensor_get(zA, hz.data(), 0, ggml_nbytes(zA));
    ggml_backend_tensor_get(rZ, hzcpu.data(), 0, ggml_nbytes(rZ));
    ggml_backend_tensor_get(zAR, hzacc.data(), 0, ggml_nbytes(zAR));
    ggml_backend_tensor_get(rY, hyref.data(), 0, ggml_nbytes(rY));
    std::memcpy(hy.data(), yC->data, ggml_nbytes(yC) < payload ? ggml_nbytes(yC) : payload);

    auto rel = [](const std::vector<float> & got, const std::vector<float> & want, double & mx) {
        double scale = 0.0;
        mx = 0.0;
        for (float v : want) scale = std::fmax(scale, std::fabs((double) v));
        for (size_t i = 0; i < got.size(); ++i) {
            const double d = std::fabs((double) got[i] - (double) want[i]);
            if (scale > 0) mx = std::fmax(mx, d / scale);
        }
    };
    double z_vs_cpu = 0.0, z_vs_acc = 0.0, acc_vs_cpu = 0.0, y_vs_cpu = 0.0;
    rel(hz, hzcpu, z_vs_cpu);
    rel(hz, hzacc, z_vs_acc);
    rel(hzacc, hzcpu, acc_vs_cpu);
    rel(hy, hyref, y_vs_cpu);

    auto mean = [](const std::vector<double> & v) {
        if (v.empty()) return 0.0;
        double s = 0.0;
        for (double x : v) s += x;
        return s / (double) v.size();
    };
    auto quant = [](std::vector<double> v, double q) {
        if (v.empty()) return 0.0;
        std::sort(v.begin(), v.end());
        size_t i = (size_t) (q * (double) (v.size() - 1) + 0.5);
        if (i >= v.size()) i = v.size() - 1;
        return v[i];
    };

    const double p50_mm1 = quant(t_mm1, 0.50), p50_d2h = quant(t_d2h, 0.50);
    const double p50_comm = quant(t_comm, 0.50), p50_h2d = quant(t_h2d, 0.50);
    const double p50_mm2 = quant(t_mm2, 0.50), p50_all = quant(t_all, 0.50);
    const double sum_p50 = p50_mm1 + p50_d2h + p50_comm + p50_h2d + p50_mm2;

    std::printf("MODE staged BLOCK 1\n");
    std::printf("RANK %d ACTIVE %d\n", rank, g_comm.active ? 1 : 0);
    std::printf("STAGED_ACCEL %s\n", ggml_backend_name(acc));
    if (a.cpu_threads > 0 || a.pre_d2h_us > 0 || a.first_probe > 0) {
        std::printf("STAGED_KNOBS cpu_threads=%d pre_d2h_us=%d first_probe=%d\n", a.cpu_threads,
                    a.pre_d2h_us, a.first_probe);
    }
    if (a.double_comm && !t_comm2.empty()) {
        std::printf("STAGE_COMM2_P50_US %.1f STAGE_COMM2_MEAN_US %.1f STAGE_COMM2_P99_US %.1f "
                    "STAGE_COMM2_MAX_US %.1f n=%zu\n",
                    quant(t_comm2, 0.50), mean(t_comm2), quant(t_comm2, 0.99),
                    *std::max_element(t_comm2.begin(), t_comm2.end()), t_comm2.size());
    }
    std::printf("PROBLEM K=%lld M=%lld L=%lld PAYLOAD_BYTES %zu ITERS %d\n", (long long) K,
                (long long) M, (long long) L, payload, iters);
    std::printf("STAGE_P50_US matmul1=%.1f d2h=%.1f comm=%.1f h2d=%.1f matmul2=%.1f total=%.1f\n",
                p50_mm1, p50_d2h, p50_comm, p50_h2d, p50_mm2, p50_all);
    std::printf("STAGE_P99_US matmul1=%.1f d2h=%.1f comm=%.1f h2d=%.1f matmul2=%.1f total=%.1f\n",
                quant(t_mm1, 0.99), quant(t_d2h, 0.99), quant(t_comm, 0.99), quant(t_h2d, 0.99),
                quant(t_mm2, 0.99), quant(t_all, 0.99));
    std::printf("STAGE_MEAN_US matmul1=%.1f d2h=%.1f comm=%.1f h2d=%.1f matmul2=%.1f total=%.1f\n",
                mean(t_mm1), mean(t_d2h), mean(t_comm), mean(t_h2d), mean(t_mm2), mean(t_all));
    if (sum_p50 > 0) {
        std::printf("STAGE_SHARE_P50 d2h=%.1f%% h2d=%.1f%% copies=%.1f%% comm=%.1f%% "
                    "matmul=%.1f%%\n",
                    100.0 * p50_d2h / sum_p50, 100.0 * p50_h2d / sum_p50,
                    100.0 * (p50_d2h + p50_h2d) / sum_p50, 100.0 * p50_comm / sum_p50,
                    100.0 * (p50_mm1 + p50_mm2) / sum_p50);
    }
    std::printf("COPY_BW_GBPS d2h=%.2f h2d=%.2f comm_p05=%.2f\n",
                p50_d2h > 0 ? payload / (p50_d2h * 1e3) : 0.0,
                p50_h2d > 0 ? payload / (p50_h2d * 1e3) : 0.0,
                p50_comm > 0 ? payload / (p50_comm * 1e3) : 0.0);
    std::printf("T_CPUREF_AVG_US %.1f T_ACCELREF_AVG_US %.1f\n", t_ref_sum / 3.0, t_accref_sum / 3.0);
    std::printf("Y_FNV64 %016llx YREF_FNV64 %016llx Y_MAX_REL_ERR %.9g\n",
                (unsigned long long) fnv1a(hy.data(), hy.size() * sizeof(float)),
                (unsigned long long) fnv1a(hyref.data(), hyref.size() * sizeof(float)), y_vs_cpu);
    std::printf("Z_FNV64 %016llx\n", (unsigned long long) fnv1a(hz.data(), hz.size() * sizeof(float)));
    std::printf("ZREF_FNV64 %016llx\n",
                (unsigned long long) fnv1a(hzcpu.data(), hzcpu.size() * sizeof(float)));
    std::printf("ZACC_FNV64 %016llx\n",
                (unsigned long long) fnv1a(hzacc.data(), hzacc.size() * sizeof(float)));
    std::printf("MAX_REL_ERR %.9g MAX_REL_ERR_VS_ACCEL %.9g ACCEL_REF_VS_CPU %.9g\n", z_vs_cpu,
                z_vs_acc, acc_vs_cpu);
    std::printf("EQUAL_WITHIN_FP16 %s\n", z_vs_cpu <= 1e-3 ? "PASS" : "FAIL");
    ggml_comm_report(&g_comm);

    const int rc = z_vs_cpu <= 1e-3 ? 0 : 1;
    cleanup();
    ggml_backend_free(acc);
    ggml_backend_free(cpu);
    return rc;
}

// --- survive: the op layer under a physical rail pull ------------------------
//
// R2's second gap. One allreduce node, executed --iters times, each iteration
// checked against the value two ranks must produce (2*base + 1). The rail is
// pulled by an external process (e3/scripts/r11_op_failover.sh), so this binary
// only has to be honest about what happened: iteration progress, rails_up,
// the shared ops_retries() counter, and whether every checked value was right.
int run_survive_mode(const Args & a) {
    ggml_backend_t cpu = ggml_backend_cpu_init();
    if (!cpu) return 1;

    const size_t bytes = a.bench_kib > 0 ? (size_t) a.bench_kib * 1024u
                                        : (size_t) a.bench_mib * 1024u * 1024u;
    const size_t n = bytes / sizeof(float);
    ggml_context * ctx = nullptr;
    if (!make_ctx(&ctx, ggml_tensor_overhead() * 8 + ggml_graph_overhead())) return 1;
    ggml_tensor * a0 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, (int64_t) n);
    ggml_tensor * y  = ggml_comm_allreduce_tagged(ctx, a0, &g_comm, "survive.allreduce");
    ggml_cgraph * g  = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
    if (!buf) {
        std::printf("SURVIVE_ALLOC_FAIL\n");
        return 1;
    }

    const int rank = g_comm.rs ? g_comm.rs->rank : 0;
    std::vector<float> base(n), mine(n);
    fill_lcg(base.data(), n, 77u);
    for (size_t i = 0; i < n; ++i) mine[i] = base[i] + (float) rank;
    ggml_backend_tensor_set(a0, mine.data(), 0, ggml_nbytes(a0));

    // No warm-up call: the first iteration is part of the contract (a rail can
    // fail on the first op too), and its cost is visible in max_ms.
    roce::ops_reset_retries();
    std::vector<float> got(n, 0.0f);
    int fails = 0, checked = 0;
    double sum_ms = 0.0, max_ms = 0.0;
    int it = 0;
    for (; it < a.iters; ++it) {
        const int64_t t0 = ggml_time_us();
        const ggml_status st = ggml_backend_graph_compute(cpu, g);
        ggml_backend_synchronize(cpu);
        const double dt = (double) (ggml_time_us() - t0) / 1000.0;
        sum_ms += dt;
        max_ms = std::fmax(max_ms, dt);
        if (st != GGML_STATUS_SUCCESS) {
            std::printf("SURVIVE_COMPUTE_FAIL iter=%d st=%d us=%.1f\n", it, (int) st, dt * 1000.0);
            ++fails;
            break;
        }
        if (it % a.check_every == 0 || it + 1 == a.iters) {
            ggml_backend_tensor_get(y, got.data(), 0, ggml_nbytes(y));
            ++checked;
            bool ok = true;
            size_t first_bad = 0;
            const double want0 = (double) base[0] * 2.0 + 1.0;
            for (size_t i = 0; i < n; ++i) {
                const double want = (double) base[i] * 2.0 + 1.0;
                if (std::fabs((double) got[i] - want) > 1e-4 * std::fmax(1.0, want)) {
                    ok = false;
                    first_bad = i;
                    break;
                }
            }
            if (!ok) {
                std::printf("SURVIVE_BAD iter=%zu idx=%zu got=%.6f want=%.6f want0=%.6f\n", (size_t) it,
                            first_bad, (double) got[first_bad], (double) base[first_bad] * 2.0 + 1.0,
                            want0);
                ++fails;
                break;
            }
        }
        if (it % a.report_every == 0) {
            std::printf("SURVIVE_ITER %d rails_up=%d retries=%d avg_ms=%.3f us_last=%.1f\n", it,
                        g_comm.rs ? g_comm.rs->rails_up() : 0, roce::ops_retries(),
                        sum_ms / (double) (it + 1), dt * 1000.0);
            std::fflush(stdout);
        }
    }

    std::printf("SURVIVE result=%s iters_done=%d checked=%d fails=%d avg_ms=%.3f max_ms=%.3f "
                "retries=%d rails_up=%d\n",
                fails == 0 ? "PASS" : "FAIL", it, checked, fails,
                it > 0 ? sum_ms / (double) it : 0.0, max_ms, roce::ops_retries(),
                g_comm.rs ? g_comm.rs->rails_up() : 0);
    ggml_comm_report(&g_comm);

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(cpu);
    return fails == 0 ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv) {
    const Args a = parse(argc, argv);

    // Transport bring-up is common to every mode except d2h.
    roce::RailSet rs;
    if (a.mode != "d2h") {
        rs.ctrl_port = (uint16_t) a.port;
        // Largest single message this run can put on the wire: bench/survive send
        // the whole --bench-kib/--bench-mib payload as one exchange, everything
        // else moves one tensor per node (well under a MiB). Handing it to the
        // transport lets the receive-ring slots be sized from the payload, so
        // --staging-mib 1 --bench-kib 512 works with a ring depth of 2 instead of
        // throwing "exceeds the preposted ring slot".
        const size_t max_msg = a.bench_kib > 0 ? (size_t) a.bench_kib * 1024u
                                              : (size_t) a.bench_mib * 1024u * 1024u;
        try {
            rs.open(a.devs, a.staging_mib << 20, max_msg);
            // Runner default (see Args::poll_ms). --poll-ms overrides it, and
            // --poll-ms 2000 reproduces the pre-round-12 behaviour exactly.
            rs.poll_slice_ns = a.poll_ms > 0 ? (uint64_t) a.poll_ms * 1000000ull
                                             : 100000000ull;
            if (a.role == "server") {
                rs.listen_and_accept(1);
            } else {
                if (a.peer.empty()) {
                    std::fprintf(stderr, "comm_pair: --peer required for client\n");
                    return 2;
                }
                rs.dial(a.peer, 1);
            }
            rs.handshake();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "comm_pair: transport setup failed: %s\n", e.what());
            return 1;
        }
        g_comm.rs = &rs;
        g_comm.active = !a.no_comm;
        g_comm.verbose = a.verbose;
        std::printf("INFO role=%s rank=%d size=%d rails_up=%d staging_mib=%zu active=%d "
                    "poll_slice_us=%llu\n",
                    a.role.c_str(), rs.rank, rs.size, rs.rails_up(), rs.buf_len >> 20,
                    g_comm.active ? 1 : 0, (unsigned long long) (rs.poll_slice_ns / 1000ull));
        std::fflush(stdout);
    }

    int rc = 0;
    if (a.mode == "graph") rc = run_graph_mode(a);
    else if (a.mode == "bench") rc = run_bench_mode(a);
    else if (a.mode == "alltoall") rc = run_alltoall_mode(a);
    else if (a.mode == "d2h") rc = run_d2h_mode(a);
    else if (a.mode == "sched") rc = run_sched_mode(a);
    else if (a.mode == "staged") rc = run_staged_mode(a);
    else if (a.mode == "survive") rc = run_survive_mode(a);
    else if (a.mode == "idle") std::printf("MODE idle OK\n");
    else { std::printf("MODE unknown %s\n", a.mode.c_str()); rc = 2; }

    if (a.mode != "d2h") rs.close();
    std::printf("RUN_RC %d\n", rc);
    return rc;
}
