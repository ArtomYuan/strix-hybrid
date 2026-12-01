// tools/runner/runner.cpp — R1 (single-machine loop) and R3 (TP slicing) of the
// M2 line (self-hosted runner, no ggml-rpc).
//
// What this is: a minimal standalone inference loop built directly on libllama.
// It exists so the distributed work (R2 comm ops, R3 TP slicing, R4 expert
// sharding) has a reference executable we own, instead of `llama-cli`.
//
// What this is NOT: a replacement CLI. No chat templates, no interactive mode,
// no sampling beyond greedy. Deliberately: every knob that could make the token
// stream differ from `llama-cli` is pinned on both sides and compared byte for
// byte (see e3/scripts/r1_gate.sh).
//
// R3 (added this round): with --tp-world N the runner brings up the tools/roce
// transport, hands libllama an AllReduce callback (llama_tp_configure), and then
// runs the *same* decode loop as the reference. The graph slices the attention
// output projection by head range per rank and AllReduces the partial sums; both
// ranks hold the full weights, so both can sample their own (identical) logits
// and neither needs a token broadcast. --tp-no-comm keeps the slice and drops the
// collective: that is the negative control, and its token ids MUST differ.
//
// Every run prints the ids it sampled, so "TP == single machine" is a comparison
// of two runs of one binary, not two builds of two programs.
//
// API note: the fork at ~/src/llama-k1 is newer than the classic llama.cpp
// batch API — `llama_batch_init`/`llama_decode` are deprecated there in favour
// of `llama_batch_ext_*` + `llama_process(LLAMA_PROCESS_TYPE_DECODE)`. This file
// uses the new API on purpose: it is the path `llama-cli` actually takes, so a
// byte-identical token stream is a meaningful statement about our loop and not
// about a compatibility shim.
//
// Build: make -C tools/runner   (needs LLAMA_SRC pointing at the fork checkout)

#include "llama.h"

#include "ggml-backend.h"

#include "comm_op.h"
#include "rail.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unistd.h>
#include <vector>

#include <execinfo.h>
#include <dlfcn.h>
#include <ucontext.h>

namespace {

struct Args {
    std::string model;
    std::string prompt = "The capital of France is";
    int n_predict = 32;
    int n_ctx = 512;
    int n_batch = 2048;
    int n_ubatch = 512;
    int ngl = 99;
    int n_threads = 16;
    int n_threads_batch = 16;
    std::string ids_out;
    std::string text_out;
    // Raw f32 logits, one block of n_vocab per generated step. R3's gate compares
    // two runs of this binary, so the comparison has to be a number, not "the text
    // looks similar": the ids can only be equal if the logits agree.
    std::string logits_out;
    bool verbose = false;
    bool show_help = false;
    // v14: an argument combination that would silently measure something else.
    // `show_help` prints the usage and returns 0 when a model was given, which is
    // the right exit for `-h` and the wrong one for a refused combination.
    bool fatal_args = false;
    // Print the per-token wall clock. Off by default so the R1 gate's output
    // stays byte-comparable with the pre-R3 binary.
    bool timing = false;
    // ── R3: tensor parallel ──
    int tp_world = 1;                 // 1 = single machine, the reference
    int tp_rank = 0;
    std::string tp_role = "server";   // server listens, client dials (control plane)
    std::string tp_peer;
    int tp_port = 18516;
    std::vector<std::string> tp_devs = {"enp101s0", "enp101s0d1"};
    size_t tp_staging_mib = 1;        // 1 MiB/rail x 2 rails << A's 8 MiB non-root cap
    int tp_poll_ms = 100;             // runner default (round 12): rail pull = 100 ms
    bool tp_no_comm = false;          // negative control
    // Which axis the attention output projection is split on:
    //   input  = head rows of the attention output  -> AllReduce(SUM) of partial
    //            sums; re-associates every dot product, so it is not bit-exact.
    //   output = head rows of the hidden dimension   -> AllGather of complete
    //            dot products; bit-exact against the unsliced projection.
    std::string tp_split = "input";
    // Plumbing control: bring the transport up but leave the graph on the
    // unsliced path, so "is the pipe innocent" gets its own run instead of being
    // inferred from a difference that also contains the split.
    bool tp_no_slice = false;
    // Which collective makes the slice whole.
    //   auto      -> follows the split axis: output channels are gathered, input
    //                rows are summed. This is the graph's intake, not a knob.
    //   allreduce -> round 23's formulation: a masked vector summed over ranks.
    //                Sends the full tensor (8,192 B per layer here); kept so the
    //                byte accounting and the numbers can be compared on one binary.
    //   allgather -> real gather: own block on the wire, half the bytes.
    std::string tp_comm = "auto";
    // Which layers are sliced at all (round 28). 1 = every layer (rounds 23-27),
    // K > 1 = only blocks whose index is a multiple of K, 0 = no layer. A skipped
    // layer is the unsliced projection on both ranks: bit-identical to the
    // reference and no collective, so the number of graph collectives per token
    // becomes an input axis. The point is to measure what one graph-side
    // collective costs a token — the slope of ms/token against calls/graph.
    int tp_stride = 1;
    // R4 (round 29): split the expert FFN's intermediate dimension as well. Each
    // rank computes n_ff/world columns of every selected expert and one collective
    // per MoE layer sums the partials. R3's attention split is 6.2% of a layer's
    // MAC (round 24) and could never pay for a ~40 us collective (round 28); the
    // MoE block is 75.0%, so this is the split whose arithmetic can. Independent of
    // --tp-stride so the two axes can be measured one at a time.
    int tp_moe = 0;
    // v6: load only this rank's half of the expert weights (needs --tp-world > 1
    // and a fork patched with apply_tp.py v6).
    int tp_shard_experts = 0;
    // R51 v26: expert parallel. The expert axis is sharded (v6) as usual, but instead
    // of zeroing the foreign slots' weights and summing the two half-answers, the two
    // expert-output blocks are exchanged whole and each slot is taken from the rank
    // that owns its expert. Needs --tp-world 2 and --tp-shard-experts 1.
    int ep = 0;
    // R52: timing control — keep the merge node, drop the wire. Never a run.
    int ep_no_comm = 0;
    // v8: the same configuration point, other axis. --tp-shard-nff 1 asks the
    // loader for this rank's half of every expert matrix's *intermediate*
    // dimension instead of half of the experts, so one arm gets both what v4 was
    // buying (half the expert arithmetic per rank) and what v6 was buying (half
    // the resident expert bytes). It needs the load mode NONE: an n_ff half is not
    // a contiguous file range, so the loader assembles it per expert and the mmap
    // path cannot back it.
    int tp_shard_nff = 0;
    std::string load_mode = "auto";
    // Pay the first collective's cost before the graph instead of inside it. The
    // first call after model load measured 17-93 ms (round 23) against a 100 ms
    // dead-rail deadline, and 3 of 15 two-rank runs aborted on it. The warm-up is
    // a real collective under its own wide deadline; the strict deadline is
    // restored afterwards, so it keeps its meaning as a bad-rail detector.
    int tp_warmup = 1;
    int tp_warmup_poll_ms = 500;
    // Call-aligned wait log (round 25). p50/p99 already show the distribution is
    // bimodal; they cannot say which rank was late. One line per collective, keyed
    // by (step, seq), and the two ranks' logs pair up line for line because they
    // run the same graph. Empty = off.
    std::string tp_wait_log;
    // ── R3 floor probe (round 27) ──
    // Runs the collective the graph node calls, with no graph, no model and no
    // thread pool, N times back to back, and splits each call into post / first
    // completion / second completion. A wait-log number cannot separate "the wire
    // is slow" from "the peer had not posted yet"; this can. `--tp-probe-delays`
    // makes rank 1 sleep before each call, turning peer skew into a controlled
    // input. 0 = off.
    int tp_probe = 0;
    // ── v15 (round 40): the decode shape's first executions are not steady state ──
    // Round 39 left "nff's p99 did not improve" open. DECODE_MS in those same legs
    // answers it: step 0 and step 1 are 2x the other thirteen, in the single-machine
    // reference too (ref 6.8/9.9 against a flat 5.0; nff 9.7/8.4 against a flat 4.6).
    // With fifteen samples the "p99" is literally the largest of fifteen, so the tail
    // was a two-step start-up transient and the arms were being compared on it.
    // This knob pays those first executions before the timed window: N decode-shaped
    // passes on one token at position 0, after which the cell is dropped again so the
    // prompt rewrites [0, n_p) exactly as in a run without it. The token ids and the
    // logits must therefore be unchanged — the gates check that, not the comment.
    int warm_decode = 0;
    size_t tp_probe_bytes = 4096;  // one rank's half of a layer's wo slice
    std::vector<int> tp_probe_delays;  // µs, applied on rank 1 only
};

void usage(const char * argv0) {
    std::printf(
        "usage: %s --model FILE [options]\n"
        "\n"
        "  --model FILE        gguf to load (required)\n"
        "  --prompt TEXT       prompt, used verbatim, no chat template\n"
        "  -n, --n-predict N   tokens to generate greedily (default 32)\n"
        "  --ctx N             n_ctx (default 512)\n"
        "  --batch N           n_batch (default 2048)\n"
        "  --ubatch N          n_ubatch (default 512)\n"
        "  --ngl N             gpu layers, -1 = all on CPU (default 99)\n"
        "  --threads N         n_threads (default 16)\n"
        "  --threads-batch N   n_threads_batch (default 16)\n"
        "  --ids-out FILE      write sampled token ids, one per line\n"
        "  --text-out FILE     write the detokenised generation, no trailing newline\n"
        "  --logits-out FILE   write raw f32 logits per generated step (n_vocab each)\n"
        "  --timing            print prompt/token wall clock (PIPE line)\n"
        "  --verbose           let llama.cpp INFO logs through to stderr\n"
        "\n"
        "R3 tensor parallel (all default off; --tp-world 1 is the reference):\n"
        "  --tp-world N        ranks (2 = two machines, each holding the whole model)\n"
        "  --tp-rank N         0-based rank\n"
        "  --tp-role S|C       server | client, control plane only\n"
        "  --tp-peer IP        peer address (client)\n"
        "  --tp-port N         control port (default 18516)\n"
        "  --tp-devs a,b       rails, comma separated\n"
        "  --tp-staging-mib N  per-rail staging MiB (default 1)\n"
        "  --tp-poll-ms N      dead-rail deadline in ms (default 100)\n"
        "  --tp-no-comm        negative control: slice, do not communicate\n"
        "  --tp-split input|output  split axis: input-head rows (AllReduce, not\n"
        "                      bit-exact) or output channels (AllGather, bit-exact)\n"
        "  --tp-no-slice       transport up, graph unsliced: plumbing control\n"
        "  --tp-comm auto|allreduce|allgather\n"
        "                      how the slice is made whole (default auto: output\n"
        "                      channels gather, input rows sum)\n"
        "  --tp-stride K       slice only every K-th layer (default 1 = every layer,\n"
        "                      0 = none: transport up, no traffic in the graph)\n"
        "  --tp-moe 0|1        R4: also split the expert FFN intermediate dimension\n"
        "  --tp-shard-experts 0|1  R4 v6: load only this rank's half of the\n"
        "                      expert weights (memory axis; ids are remapped)\n"
        "                      (default 0). One collective per MoE layer, and the\n"
        "                      answer is no longer bit-exact against the reference\n"
        "  --ep 0|1            R51 v26: expert parallel. Each rank computes the slots\n"
        "  --ep-no-comm 0|1    R52: timing control — pack and scatter, no exchange.\n"
        "                      Wrong output by construction; priced as EP_CTRL\n"
        "                      whose expert it holds and the two expert-output blocks\n"
        "                      are merged (picked, not summed) before the router\n"
        "                      weights apply. Needs --tp-world 2 and --tp-shard-experts\n"
        "                      1; must not be combined with --tp-moe (default 0)\n"
        "  --tp-shard-nff 0|1  R4 v8: load only this rank's half of every expert\n"
        "                      matrix's intermediate dimension (memory AND arithmetic\n"
        "                      axis; the tensors are the v4 views, materialised).\n"
        "                      Forces --load-mode none unless told otherwise\n"
        "                      Both shard flags at once (v18) = mode 3: this rank holds\n"
        "                      one rank's run of experts, each cut to n_ff/world\n"
        "  --load-mode M       auto|none|mmap|mlock|direct (default auto). An n_ff\n"
        "                      shard needs none: its half is not a file range\n"
        "  --tp-warmup N       0 disables the pre-graph warm-up collective (default 1)\n"
        "  --tp-warmup-poll-ms N  deadline for the warm-up only (default 500)\n"
        "  --tp-wait-log FILE  one line per collective: step seq tag bytes us\n"
        "  --tp-probe N        floor probe: N back-to-back collectives, no graph/model\n"
        "  --tp-probe-bytes B  payload per rank for the probe (default 4096)\n"
        "  --tp-probe-delays L comma list of rank-1 pre-call delays in us (default 0)\n"
        "  --warm-decode N     v15: N decode-shaped passes on a throwaway cell before\n"
        "                      the prompt, outside every timed window (default 0). The\n"
        "                      cell is dropped again, so ids and logits are unchanged\n"
        "  -h, --help\n"
        "\n"
        "stdout: 'IDS: a,b,c' then 'TEXT_SHA256: <hex of the generation>'.\n",
        argv0);
}

bool need_value(int i, int argc, const char * argv0) {
    if (i + 1 >= argc) {
        std::fprintf(stderr, "%s: option %s needs a value\n", argv0, argv0);
        return false;
    }
    return true;
}

std::vector<std::string> split_devs(const std::string & v) {
    std::vector<std::string> out;
    size_t s = 0;
    while (s <= v.size()) {
        const size_t c = v.find(',', s);
        out.push_back(v.substr(s, c == std::string::npos ? std::string::npos : c - s));
        if (c == std::string::npos) break;
        s = c + 1;
    }
    return out;
}

Args parse(int argc, char ** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        const std::string k = argv[i];
        auto next = [&]() { return std::string(argv[++i]); };
        if (k == "--model" && need_value(i, argc, argv[0])) { a.model = next(); }
        else if (k == "--prompt" && need_value(i, argc, argv[0])) { a.prompt = next(); }
        else if ((k == "-n" || k == "--n-predict") && need_value(i, argc, argv[0])) { a.n_predict = std::stoi(next()); }
        else if (k == "--ctx" && need_value(i, argc, argv[0])) { a.n_ctx = std::stoi(next()); }
        else if (k == "--batch" && need_value(i, argc, argv[0])) { a.n_batch = std::stoi(next()); }
        else if (k == "--ubatch" && need_value(i, argc, argv[0])) { a.n_ubatch = std::stoi(next()); }
        else if (k == "--ngl" && need_value(i, argc, argv[0])) { a.ngl = std::stoi(next()); }
        else if (k == "--threads" && need_value(i, argc, argv[0])) { a.n_threads = std::stoi(next()); }
        else if (k == "--threads-batch" && need_value(i, argc, argv[0])) { a.n_threads_batch = std::stoi(next()); }
        else if (k == "--ids-out" && need_value(i, argc, argv[0])) { a.ids_out = next(); }
        else if (k == "--text-out" && need_value(i, argc, argv[0])) { a.text_out = next(); }
        else if (k == "--logits-out" && need_value(i, argc, argv[0])) { a.logits_out = next(); }
        else if (k == "--timing") { a.timing = true; }
        else if (k == "--verbose") { a.verbose = true; }
        else if (k == "--tp-world" && need_value(i, argc, argv[0])) { a.tp_world = std::stoi(next()); }
        else if (k == "--tp-rank" && need_value(i, argc, argv[0])) { a.tp_rank = std::stoi(next()); }
        else if (k == "--tp-role" && need_value(i, argc, argv[0])) { a.tp_role = next(); }
        else if (k == "--tp-peer" && need_value(i, argc, argv[0])) { a.tp_peer = next(); }
        else if (k == "--tp-port" && need_value(i, argc, argv[0])) { a.tp_port = std::stoi(next()); }
        else if (k == "--tp-devs" && need_value(i, argc, argv[0])) { a.tp_devs = split_devs(next()); }
        else if (k == "--tp-staging-mib" && need_value(i, argc, argv[0])) { a.tp_staging_mib = (size_t) std::stoul(next()); }
        else if (k == "--tp-poll-ms" && need_value(i, argc, argv[0])) { a.tp_poll_ms = std::stoi(next()); }
        else if (k == "--tp-no-comm") { a.tp_no_comm = true; }
        else if (k == "--tp-split" && need_value(i, argc, argv[0])) {
            a.tp_split = next();
            if (a.tp_split != "input" && a.tp_split != "output") {
                std::fprintf(stderr, "%s: --tp-split wants input or output, got %s\n",
                             argv[0], a.tp_split.c_str());
                a.show_help = true;
            }
        }
        else if (k == "--tp-no-slice") { a.tp_no_slice = true; }
        else if (k == "--tp-comm" && need_value(i, argc, argv[0])) {
            a.tp_comm = next();
            if (a.tp_comm != "auto" && a.tp_comm != "allreduce" && a.tp_comm != "allgather") {
                std::fprintf(stderr, "%s: --tp-comm wants auto, allreduce or allgather, got %s\n",
                             argv[0], a.tp_comm.c_str());
                a.show_help = true;
            }
        }
        else if (k == "--tp-stride" && need_value(i, argc, argv[0])) {
            a.tp_stride = std::stoi(next());
            if (a.tp_stride < 0) {
                std::fprintf(stderr, "%s: --tp-stride wants K >= 0, got %d\n",
                             argv[0], a.tp_stride);
                a.show_help = true;
            }
        }
        else if (k == "--tp-moe" && need_value(i, argc, argv[0])) {
            a.tp_moe = std::stoi(next());
            if (a.tp_moe < 0) {
                std::fprintf(stderr, "%s: --tp-moe wants 0 or 1, got %d\n", argv[0], a.tp_moe);
                a.show_help = true;
            }
        }
        else if (k == "--tp-shard-experts" && need_value(i, argc, argv[0])) {
            a.tp_shard_experts = std::stoi(next());
            if (a.tp_shard_experts != 0 && a.tp_shard_experts != 1) {
                std::fprintf(stderr, "%s: --tp-shard-experts wants 0 or 1, got %d\n",
                             argv[0], a.tp_shard_experts);
                a.show_help = true;
            }
        }
        else if (k == "--ep-no-comm" && need_value(i, argc, argv[0])) {
            a.ep_no_comm = std::stoi(next());
            if (a.ep_no_comm != 0 && a.ep_no_comm != 1) {
                std::fprintf(stderr, "%s: --ep-no-comm wants 0 or 1, got %d\n",
                             argv[0], a.ep_no_comm);
                a.show_help = true;
            }
        }
        else if (k == "--ep" && need_value(i, argc, argv[0])) {
            a.ep = std::stoi(next());
            if (a.ep != 0 && a.ep != 1) {
                std::fprintf(stderr, "%s: --ep wants 0 or 1, got %d\n", argv[0], a.ep);
                a.show_help = true;
                a.fatal_args = true;
            }
        }
        else if (k == "--tp-shard-nff" && need_value(i, argc, argv[0])) {
            a.tp_shard_nff = std::stoi(next());
            if (a.tp_shard_nff != 0 && a.tp_shard_nff != 1) {
                std::fprintf(stderr, "%s: --tp-shard-nff wants 0 or 1, got %d\n",
                             argv[0], a.tp_shard_nff);
                a.show_help = true;
            }
        }
        else if (k == "--load-mode" && need_value(i, argc, argv[0])) {
            a.load_mode = next();
            static const char * modes[] = { "auto", "none", "mmap", "mlock", "direct" };
            bool known = false;
            for (const char * m : modes) { known = known || a.load_mode == m; }
            if (!known) {
                std::fprintf(stderr, "%s: --load-mode wants auto|none|mmap|mlock|direct, got %s\n",
                             argv[0], a.load_mode.c_str());
                a.show_help = true;
            }
        }
        else if (k == "--tp-warmup" && need_value(i, argc, argv[0])) { a.tp_warmup = std::stoi(next()); }
        else if (k == "--tp-warmup-poll-ms" && need_value(i, argc, argv[0])) {
            a.tp_warmup_poll_ms = std::stoi(next());
        }
        else if (k == "--tp-wait-log" && need_value(i, argc, argv[0])) { a.tp_wait_log = next(); }
        else if (k == "--warm-decode" && need_value(i, argc, argv[0])) {
            a.warm_decode = std::stoi(next());
            if (a.warm_decode < 0 || a.warm_decode > 64) {
                std::fprintf(stderr, "%s: --warm-decode wants 0..64, got %d\n",
                             argv[0], a.warm_decode);
                a.show_help = true;
            }
        }
        else if (k == "--tp-probe" && need_value(i, argc, argv[0])) { a.tp_probe = std::stoi(next()); }
        else if (k == "--tp-probe-bytes" && need_value(i, argc, argv[0])) {
            a.tp_probe_bytes = (size_t) std::stoul(next());
        }
        else if (k == "--tp-probe-delays" && need_value(i, argc, argv[0])) {
            for (const auto & s : split_devs(next())) {
                if (!s.empty()) a.tp_probe_delays.push_back(std::stoi(s));
            }
        }
        else if (k == "-h" || k == "--help") { a.show_help = true; }
        else {
            std::fprintf(stderr, "%s: unknown option %s\n", argv[0], k.c_str());
            a.show_help = true;
        }
    }
    // ─── v14 (round 39): the redundant combination is now an error ────────────
    // Round 37 let `--tp-moe 1 --tp-shard-nff 1` through with a warning. The graph's
    // v4 slice is disabled under v8 (`g_tp_shard.axis != 2`), so the pair ran the
    // nff arm and only added `moe=1` to a log line: round 38 measured the two legs
    // with logits identical to nff byte for byte, the same ledger and p50 4.643 vs
    // 4.646 ms/token. A flag that decorates a log line is worse than no flag, since
    // a reader can quote `moe=1` from a run whose graph never sliced.
    if (a.tp_moe > 0 && a.tp_shard_nff) {
        std::fprintf(stderr,
            "%s: --tp-moe %d and --tp-shard-nff 1 are mutually exclusive\n"
            "  --tp-shard-nff loads this rank's half of every expert matrix, so the\n"
            "  graph-side --tp-moe slice has nothing left to cut (round 38: identical\n"
            "  logits and ledger against plain nff). Drop one of the two.\n",
            argv[0], a.tp_moe);
        a.fatal_args = true;
    }
    // R51 v26: EP merges the two ranks' expert-output blocks whole. `--tp-moe` splits
    // each expert's intermediate dimension instead, so a slot's value would be a
    // partial sum over half of n_ff, and picking whole slots from two half-sums is
    // neither rank's answer. The two axes cannot be combined without a second
    // collective that this round does not have.
    if (a.ep > 0 && a.tp_moe > 0) {
        std::fprintf(stderr,
            "%s: --ep 1 and --tp-moe %d are mutually exclusive\n"
            "  EP needs each rank to hold its own experts whole (the merge picks slots,\n"
            "  it does not add partial sums), so the n_ff split has to be off.\n",
            argv[0], a.tp_moe);
        a.fatal_args = true;
    }
    if (a.ep > 0 && !a.tp_shard_experts) {
        std::fprintf(stderr,
            "%s: --ep 1 without --tp-shard-experts 1: nothing is sharded, so the merge\n"
            "  has no owner to pick from and the graph will not insert it.\n", argv[0]);
        a.fatal_args = true;
    }
    return a;
}

// FNV-1a 64: enough to compare two runs without pulling in a hash dependency.
uint64_t fnv1a(const void * p, size_t n) {
    const auto * b = static_cast<const uint8_t *>(p);
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

std::string token_text(const llama_vocab * vocab, llama_token t) {
    char small[128];
    int32_t n = llama_token_to_piece(vocab, t, small, (int32_t) sizeof(small), /*lstrip=*/0, /*special=*/false);
    if (n >= 0) {
        return std::string(small, (size_t) n);
    }
    std::vector<char> big((size_t) (-n));
    n = llama_token_to_piece(vocab, t, big.data(), (int32_t) big.size(), 0, false);
    if (n < 0) {
        return std::string();
    }
    return std::string(big.data(), (size_t) n);
}

void log_sink(enum ggml_log_level level, const char * text, void * user_data) {
    const bool verbose = *static_cast<const bool *>(user_data);
    if (level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) {
        std::fputs(text, stderr);
    } else if (verbose) {
        std::fputs(text, stderr);
    }
}

bool write_file(const std::string & path, const void * data, size_t n) {
    if (path.empty()) {
        return true;
    }
    FILE * f = std::fopen(path.c_str(), "wb");
    if (!f) {
        std::fprintf(stderr, "runner: cannot open %s\n", path.c_str());
        return false;
    }
    const bool ok = n == 0 || std::fwrite(data, 1, n, f) == n;
    std::fclose(f);
    return ok;
}

// ── memory, read from the kernel, not from our own accounting ────────────────
// R4's memory claim is "each rank only holds its half of the expert weights".
// mmap and the HIP allocator both make the process's real footprint something
// only /proc knows, so the number is taken from /proc/self/status at named
// points instead of being summed by hand. VmRSS is resident, VmHWM the high
// water mark (which is what a "did the other half ever get touched" question
// actually asks), VmSize the virtual size.
void memstat(const char * when) {
    int64_t vm_rss = -1, vm_hwm = -1, vm_size = -1, vm_swap = -1, threads = -1;
    if (FILE * f = std::fopen("/proc/self/status", "r")) {
        char line[256];
        while (std::fgets(line, sizeof(line), f) != nullptr) {
            long long v = 0;
            if (std::sscanf(line, "VmRSS: %lld", &v) == 1)         { vm_rss   = v; continue; }
            if (std::sscanf(line, "VmHWM: %lld", &v) == 1)         { vm_hwm   = v; continue; }
            if (std::sscanf(line, "VmSize: %lld", &v) == 1)        { vm_size  = v; continue; }
            if (std::sscanf(line, "VmSwap: %lld", &v) == 1)        { vm_swap  = v; continue; }
            if (std::sscanf(line, "Threads: %lld", &v) == 1)       { threads  = v; continue; }
        }
        std::fclose(f);
    }
    std::printf("MEMSTAT when=%s pid=%d VmRSS_kb=%lld VmHWM_kb=%lld VmSize_kb=%lld "
                "VmSwap_kb=%lld threads=%lld\n",
                when, (int) getpid(), (long long) vm_rss, (long long) vm_hwm,
                (long long) vm_size, (long long) vm_swap, (long long) threads);
    std::fflush(stdout);
}

// ── device memory, from the backend, not from our own accounting ─────────────
// VmRSS cannot answer R4's question on the GPU backend: with --ngl 99 the
// weights live in device memory and the process's resident set barely moves
// (round 32 measured 409,648 -> 415,824 kB while 4.2 GB of model was loaded).
// So the same three sampling points also report what the *device* allocator
// sees, straight from ggml_backend_dev_memory() — for the ROCm backend that is
// hipMemGetInfo(), i.e. the driver's own free/total, with no bookkeeping of
// ours in the path.
//
// Caveats that belong next to the number, not in a footnote:
//   * `used = total - free` is the whole device, so it includes the graph
//     buffers, the allocator's cache and anything else on the box. Every leg is
//     run with no other runner and an idle GPU (checked before each leg), and
//     what is compared is the delta between two runs of the same shape.
//   * the ROCm backend on an APU reports the GTT/UMA carve-out the driver
//     exposes, not "physical VRAM"; it is a driver number, not a die number.
//   * dev_count == 0 means the backend registry was not loaded at this point;
//     that is printed instead of a fake zero.
void vramstat(const char * when) {
    const size_t ndev = ggml_backend_dev_count();
    std::printf("VRAMSTAT when=%s pid=%d devs=%zu\n", when, (int) getpid(), ndev);
    for (size_t i = 0; i < ndev; ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (dev == nullptr) {
            continue;
        }
        ggml_backend_dev_props props{};
        ggml_backend_dev_get_props(dev, &props);
        size_t free_b = 0, total_b = 0;
        ggml_backend_dev_memory(dev, &free_b, &total_b);
        const char * name = props.name != nullptr ? props.name : "?";
        const char * desc = props.description != nullptr ? props.description : "";
        std::printf("VRAMSTAT when=%s idx=%zu type=%d name=%s free_mib=%.1f total_mib=%.1f "
                    "used_mib=%.1f props_free_mib=%.1f props_total_mib=%.1f desc=%s\n",
                    when, i, (int) props.type, name,
                    (double) free_b / 1048576.0, (double) total_b / 1048576.0,
                    (double) (total_b - free_b) / 1048576.0,
                    (double) props.memory_free / 1048576.0,
                    (double) props.memory_total / 1048576.0, desc);
    }
    std::fflush(stdout);
}

// One comm context for the process. Inactive (world == 1) it turns the collective
// into a local copy, which is how the single-machine reference can run the very
// same graph — see ggml_comm in comm_op.h.
ggml_comm g_comm;

// Which collective the hook runs, fixed once from --tp-comm before the graph is
// built. The hook signature carries the tensor and the tag, not the args, and both
// ranks run the same command line, so one global is enough — and it keeps the
// libllama side ignorant of the transport's internals (ADR-0018 §0.5).
bool g_tp_gather = true;

// R51 v26: the expert-output merge, handed to the graph as a second hook. It cannot
// ride tp_collective: that signature carries (tensor, tag) and the merge needs the
// expert ids as well, which the graph already holds. So the graph calls
// ggml_comm_ep_merge() itself and this is the pointer it calls through.
ggml_tensor * tp_ep_merge(ggml_context * ctx, ggml_tensor * experts, ggml_tensor * ids,
                          void * user, const char * tag) {
    return ggml_comm_ep_merge(ctx, experts, ids, static_cast<ggml_comm *>(user), tag);
}

ggml_tensor * tp_collective(ggml_context * ctx, ggml_tensor * a, const char * tag, void * user) {
    ggml_comm * comm = static_cast<ggml_comm *>(user);
    // R51 v26: an `ep.` tag names an expert-output merge, which this hook cannot serve
    // (no ids tensor here). Falling through to the gather is the failure this guard
    // exists for: it would concatenate the two ranks' half-blocks into a tensor the
    // epilogue then sums as if it were whole — silent garbage. Refuse loudly instead;
    // in the v26 graph the merge never arrives here, because llama-graph.cpp calls
    // ggml_comm_ep_merge() directly with the ids it already has.
    if (tag != nullptr && std::strncmp(tag, "ep.", 3) == 0) {
        std::fprintf(stderr, "runner: EP tag %s reached tp_collective without ids; the graph "
                             "must call ggml_comm_ep_merge() with the expert ids\n", tag);
        std::fflush(stderr);
        std::abort();
    }
    // The expert FFN split hands back a *partial sum* over its half of n_ff, so the
    // only operation that completes it is addition — a gather under --tp-comm
    // allgather would concatenate two half-sums and produce nonsense. The tag says
    // which layer family asked; the choice lives here so llama.h did not need a
    // second callback and the graph stays ignorant of the transport.
    if (tag != nullptr && std::strncmp(tag, "moe.", 4) == 0) {
        return ggml_comm_allreduce_tagged(ctx, a, comm, tag);
    }
    if (!g_tp_gather) {
        return ggml_comm_allreduce_tagged(ctx, a, comm, tag);
    }
    return ggml_comm_allgather_tagged(ctx, a, comm, tag);
}

int64_t env_i64(const char * name, int64_t def) {
    const char * s = std::getenv(name);
    if (s == nullptr || *s == '\0') {
        return def;
    }
    return (int64_t) std::strtoll(s, nullptr, 10);
}

double pct(std::vector<double> v, double q) {
    if (v.empty()) {
        return 0.0;
    }
    std::sort(v.begin(), v.end());
    const size_t i = (size_t) std::ceil(q * (double) v.size()) - 1;
    return v[std::min(i, v.size() - 1)];
}

int64_t now_ms_us() {
    using namespace std::chrono;
    return duration_cast<microseconds>(steady_clock::now().time_since_epoch()).count();
}

// ── R3 floor probe (round 27) ─────────────────────────────────────────────
// Two explanations fit "21 us per 4 KiB collective" and they need different
// fixes: (a) the exchange itself costs 21 us, so the only lever is the number of
// round trips; (b) the exchange is cheap and the number is the wait for a peer
// whose graph node started late, so the lever is the rendezvous. The wait log
// cannot separate them — it only sees entry and exit of the same node. This runs
// roce::allgather (the exact function the graph callback calls) in a bare loop
// with no graph, no model load and no thread pool, and splits each call into
// post / first completion / second completion / copy-out. `delays` adds a
// controlled rank-1 pre-call sleep, which turns peer skew from an inference into
// an input axis.
static void tp_probe(roce::RailSet & rs, int n, size_t bytes, const std::vector<int> & delays,
                     int rank) {
    std::vector<uint8_t> in(bytes), out(bytes * (size_t) rs.size);
    for (size_t i = 0; i < bytes; ++i) {
        in[i] = (uint8_t) ((i * 131u + 7u) & 0xffu);
    }
    std::printf("TP_PROBE_CFG rank=%d n=%d bytes=%zu rx_depth=%d delays=%zu rails_up=%d\n", rank, n,
                bytes, rs.rx_depth(), delays.size(), rs.rails_up());
    std::fflush(stdout);
    auto q = [](const std::vector<int64_t> & v, double f) {
        if (v.empty()) return (int64_t) 0;
        std::vector<int64_t> s = v;
        std::sort(s.begin(), s.end());
        const size_t i = (size_t) std::floor(f * (double) (s.size() - 1) + 0.5);
        return s[std::min(i, s.size() - 1)];
    };
    for (int d : delays) {
        std::vector<int64_t> tot, w1, w2, mv, post, wsend, wrecv;
        int first_send = 0, first_recv = 0;
        const int warm = 8;  // first-touch + the ring refill settles in()
        for (int i = 0; i < n + warm; ++i) {
            if (d > 0 && rank == 1) {
                // Busy-wait, not sleep_us(): on these boxes a 5 us nanosleep costs
                // ~2 ms of timer slack, which would be measured as transport.
                const uint64_t until = roce::now_ns() + (uint64_t) d * 1000ull;
                while (roce::now_ns() < until) {
                }
            }
            roce::ExchPhases ph;
            const uint64_t t0 = roce::now_ns();
            roce::allgather(rs, in.data(), bytes, out.data(), &ph);
            const uint64_t t1 = roce::now_ns();
            if (i < warm) continue;
            tot.push_back((int64_t) ((t1 - t0) / 1000));
            post.push_back(ph.post_ns / 1000);
            w1.push_back(ph.wait1_ns / 1000);
            w2.push_back(ph.wait2_ns / 1000);
            mv.push_back(ph.move_ns / 1000);
            if (ph.wait1_is_send) {
                ++first_send;
                wsend.push_back(ph.wait1_ns / 1000);
                wrecv.push_back(ph.wait2_ns / 1000);
            } else {
                ++first_recv;
                wrecv.push_back(ph.wait1_ns / 1000);
                wsend.push_back(ph.wait2_ns / 1000);
            }
        }
        std::printf("TP_PROBE rank=%d rx_depth=%d delay_us=%d bytes=%zu n=%zu "
                    "total_p50=%lld total_p99=%lld total_min=%lld total_max=%lld "
                    "wait1_p50=%lld wait1_p99=%lld wait2_p50=%lld wait2_p99=%lld "
                    "sendwait_p50=%lld sendwait_p99=%lld recvwait_p50=%lld recvwait_p99=%lld "
                    "post_p50=%lld move_p50=%lld first_send=%d first_recv=%d\n",
                    rank, rs.rx_depth(), d, bytes, tot.size(), (long long) q(tot, 0.50),
                    (long long) q(tot, 0.99), (long long) q(tot, 0.0), (long long) q(tot, 1.0),
                    (long long) q(w1, 0.50), (long long) q(w1, 0.99), (long long) q(w2, 0.50),
                    (long long) q(w2, 0.99), (long long) q(wsend, 0.50), (long long) q(wsend, 0.99),
                    (long long) q(wrecv, 0.50), (long long) q(wrecv, 0.99),
                    (long long) q(post, 0.50), (long long) q(mv, 0.50), first_send, first_recv);
        std::fflush(stdout);
    }
}

}  // namespace

// ── crash location without a debugger ────────────────────────────────────────
// Neither end has gdb or lldb, and the shipped libllama is a Release build, so a
// SIGSEGV only ever produced "si_addr=NULL" from strace and no frame.
//
// First attempt was backtrace() from the handler. That is useless here and the log
// proves it: frames=2, the first one being fault_backtrace() itself and the second
// the signal trampoline — unwinding stops at the signal frame, so the faulting
// frame is never seen. What does work is to read the interrupted context the
// kernel hands over (SA_SIGINFO): RIP is the faulting instruction's address, and
// dladdr() turns it into module+offset, which addr2line resolves even without
// debug info (the symbol table is intact). As a second signal, the same handler
// scans the interrupted stack for pointers into our own text segments — with -O2
// there is no frame-pointer chain, but a return address is still on the stack
// somewhere, and a handful of candidates is enough to see which call path it was.
void fault_backtrace(int sig, siginfo_t * si, void * uc) {
    ucontext_t * c = (ucontext_t *) uc;
    void * rip = nullptr;
    void * rsp = nullptr;
    void * rbp = nullptr;
#if defined(__x86_64__)
    if (c != nullptr) {
        rip = (void *) (uintptr_t) c->uc_mcontext.gregs[REG_RIP];
        rsp = (void *) (uintptr_t) c->uc_mcontext.gregs[REG_RSP];
        rbp = (void *) (uintptr_t) c->uc_mcontext.gregs[REG_RBP];
    }
#endif
    Dl_info di;
    std::memset(&di, 0, sizeof(di));
    const bool have_sym = rip != nullptr && dladdr(rip, &di) != 0;
    std::fprintf(stderr,
                 "FAULT sig=%d si_addr=%p rip=%p module=%s base=%p off=0x%llx sym=%s "
                 "rsp=%p rbp=%p\n",
                 sig, si != nullptr ? si->si_addr : nullptr, rip,
                 have_sym ? (di.dli_fname ? di.dli_fname : "?") : "?",
                 have_sym ? di.dli_fbase : nullptr,
                 have_sym ? (unsigned long long) ((uintptr_t) rip - (uintptr_t) di.dli_fbase) : 0ULL,
                 have_sym && di.dli_sname ? di.dli_sname : "?",
                 rsp, rbp);
    std::fflush(stderr);

    // Stack scan: any 8-byte word in the faulting thread's stack that points into
    // the text segment of the runner or of a llama/ggml library, printed as
    // module+offset. Crude, but readable after the fact with addr2line.
    struct region { uintptr_t lo, hi; char name[96]; };
    static region regions[16];
    int nreg = 0;
    if (FILE * maps = std::fopen("/proc/self/maps", "r")) {
        char line[512];
        while (nreg < 16 && std::fgets(line, sizeof(line), maps) != nullptr) {
            unsigned long lo = 0, hi = 0;
            char perms[8] = {0};
            char path[256] = {0};
            if (std::sscanf(line, "%lx-%lx %7s %*s %*s %*s %255s", &lo, &hi, perms, path) < 3) {
                continue;
            }
            if (perms[2] != 'x') {  // not executable
                continue;
            }
            const char * slash = std::strrchr(path, '/');
            const char * base = slash ? slash + 1 : path;
            if (std::strstr(base, "runner") == nullptr && std::strstr(base, "llama") == nullptr &&
                std::strstr(base, "ggml") == nullptr) {
                continue;
            }
            std::snprintf(regions[nreg].name, sizeof(regions[nreg].name), "%s", base);
            regions[nreg].lo = lo;
            regions[nreg].hi = hi;
            ++nreg;
        }
        std::fclose(maps);
    }
    if (rsp != nullptr) {
        const uintptr_t * p = (const uintptr_t *) rsp;
        for (int i = 0; i < 8192; ++i) {  // 64 KiB of stack
            const uintptr_t v = p[i];
            for (int r = 0; r < nreg; ++r) {
                if (v >= regions[r].lo && v < regions[r].hi) {
                    std::fprintf(stderr, "SCAN w=%d %s+0x%llx\n", i, regions[r].name,
                                 (unsigned long long) (v - regions[r].lo));
                }
            }
        }
    }
    std::fflush(stderr);
    std::signal(sig, SIG_DFL);
    std::raise(sig);
}

int main(int argc, char ** argv) {
    struct sigaction sa;
    std::memset(&sa, 0, sizeof(sa));
    sa.sa_sigaction = fault_backtrace;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, nullptr);
    sigaction(SIGABRT, &sa, nullptr);
    sigaction(SIGBUS,  &sa, nullptr);
    const Args a = parse(argc, argv);
    if (a.fatal_args) {
        return 2;
    }
    if (a.show_help) {
        usage(argv[0]);
        return a.model.empty() ? 2 : 0;
    }
    if (a.model.empty() && a.tp_probe == 0) {
        usage(argv[0]);
        return 2;
    }

    static bool g_verbose = false;
    g_verbose = a.verbose;
    llama_log_set(log_sink, &g_verbose);

    // ── R3: transport first, so a broken rail fails before a 4 GB model load ──
    roce::RailSet rs;
    const bool tp_on = a.tp_world > 1;
    if (tp_on) {
        rs.ctrl_port = (uint16_t) a.tp_port;
        // No max_msg here on purpose: a TP node's payload is tokens x hidden x
        // elem, and the number of tokens in the *prompt* graph is not a constant
        // the runner knows at open() time. So this path keeps the historical
        // slot rule (receive half / depth = 256 KiB at --tp-staging-mib 1 and
        // depth 2), which is what every measured depth-2 leg used. A prompt long
        // enough to push one layer past 256 KiB needs a bigger --tp-staging-mib,
        // and exchange2 still refuses instead of overrunning a slot.
        try {
            rs.open(a.tp_devs, a.tp_staging_mib << 20);
            rs.poll_slice_ns = a.tp_poll_ms > 0 ? (uint64_t) a.tp_poll_ms * 1000000ull
                                                : 100000000ull;
            if (a.tp_role == "server") {
                rs.listen_and_accept(1);
            } else {
                if (a.tp_peer.empty()) {
                    std::fprintf(stderr, "runner: --tp-peer required for --tp-role client\n");
                    return 2;
                }
                rs.dial(a.tp_peer, 1);
            }
            rs.handshake();
        } catch (const std::exception & e) {
            std::fprintf(stderr, "runner: transport setup failed: %s\n", e.what());
            return 1;
        }
        g_comm.rs = &rs;
        g_comm.active = !a.tp_no_comm;
        g_comm.verbose = a.verbose;
        g_comm.slow_us = env_i64("COMM_SLOW_US", 0);
        g_comm.slow_out_us = env_i64("COMM_SLOW_OUT_US", 3000);
        if (g_comm.slow_us > 0 && g_comm.slow_out_us <= g_comm.slow_us) {
            g_comm.slow_out_us = g_comm.slow_us + 1;
        }
        // Which collective makes the slice whole, fixed before anything prints it.
        // auto follows the split axis: output channels are gathered (bit-exact),
        // input rows are summed (re-associates every dot product).
        g_tp_gather = (a.tp_comm == "allgather")
                      || (a.tp_comm == "auto" && a.tp_split == "output");
        const char * hooks =
            a.tp_no_slice ? "unsliced-plumbing-control"
            : (a.tp_split == "output"
                   ? (g_tp_gather ? "output-slice+gather" : "output-slice+masked-allreduce")
                   : (g_tp_gather ? "input-slice+gather-MISMATCH" : "input-slice+allreduce"));
        std::printf("TP_INFO world=%d rank=%d role=%s rails_up=%d staging_mib=%zu "
                    "poll_slice_us=%llu no_comm=%d hooks=%s\n",
                    a.tp_world, a.tp_rank, a.tp_role.c_str(), rs.rails_up(),
                    rs.buf_len >> 20, (unsigned long long) (rs.poll_slice_ns / 1000ull),
                    a.tp_no_comm ? 1 : 0, hooks);
        std::printf("TP_SPLIT axis=%s no_slice=%d comm=%s gather=%d warmup=%d stride=%d moe=%d\n",
                    a.tp_split.c_str(), a.tp_no_slice ? 1 : 0, a.tp_comm.c_str(),
                    g_tp_gather ? 1 : 0, a.tp_warmup, a.tp_stride, a.tp_moe);
        if (!a.tp_wait_log.empty()) {
            // Unbuffered on purpose: a run that dies on a rail deadline still has to
            // leave the calls it made, otherwise the interesting run is the one with
            // no evidence.
            g_comm.wait_log = std::fopen(a.tp_wait_log.c_str(), "w");
            if (g_comm.wait_log == nullptr) {
                std::fprintf(stderr, "runner: cannot open --tp-wait-log %s\n",
                             a.tp_wait_log.c_str());
            } else {
                std::setvbuf(g_comm.wait_log, nullptr, _IOLBF, 0);
                std::printf("TP_WAIT_LOG path=%s\n", a.tp_wait_log.c_str());
            }
        }
        // Floor probe: transport only, so it runs before the model load and exits.
        // Both ranks have to be given it (the exchange is symmetric).
        if (a.tp_probe > 0) {
            const std::vector<int> delays =
                a.tp_probe_delays.empty() ? std::vector<int>{0} : a.tp_probe_delays;
            try {
                tp_probe(rs, a.tp_probe, a.tp_probe_bytes, delays, a.tp_rank);
            } catch (const std::exception & e) {
                std::printf("TP_PROBE_FAIL what=%s\n", e.what());
                std::fflush(stdout);
                return 1;
            }
            return 0;
        }
    }

    llama_backend_init();

    // Baseline before a single weight byte is touched: on this APU the driver
    // reports unified memory, so "used" at this point is whatever the desktop,
    // other processes and the driver's own pools already hold. Without it the
    // after_load number cannot be attributed (round 34 found 3.4 GiB "used" even
    // with --ngl 0, where no weight is a VRAM buffer).
    vramstat("before_load");
    // Same point, process side: R4 v8's crash sits somewhere between this line and
    // the after_load pair, so both ends of the interval have to be sampled or the
    // interval cannot be told apart from "the load never moved RSS".
    memstat("before_load");

    // v6 has to be configured before the load: the loader decides per tensor
    // whether to create the full expert matrix or only this rank's half. v8 reuses
    // the same call with mode 2, which means "half of every expert along n_ff".
    // v18: both flags = mode 3 (a run of experts, each cut to n_ff/world). Until round
    // 43 the mode was derived as `nff ? 2 : experts`, so asking for both ran nff and
    // dropped the expert request without a word — this makes the pair an arm.
    const int tp_shard_mode = tp_on
        ? (a.tp_shard_nff ? (a.tp_shard_experts ? 3 : 2) : a.tp_shard_experts)
        : 0;
    llama_tp_shard_configure(tp_on ? a.tp_world : 1, a.tp_rank, tp_shard_mode);
    std::printf("TP_SHARD mode=%d (0=off 1=experts 2=nff 3=both)\n", tp_shard_mode);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;
    // The load mode is part of the arm, not a hidden default: an n_ff shard has to
    // assemble its half, so the mmap path cannot back it and the loader refuses
    // (throws) rather than silently writing into a mapping. Only auto is upgraded;
    // an explicit --load-mode is obeyed and the refusal becomes the error.
    if (a.load_mode == "auto" && a.tp_shard_nff) {
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        std::printf("LOAD_MODE none (forced by --tp-shard-nff)\n");
    } else if (a.load_mode == "auto" && llama_tp_shard_sentinel() != 0) {
        // Round 42: the sentinel expert has no bytes in the file — it is allocated and
        // then zeroed. An mmap'd expert tensor is the file itself, so the loader would
        // either write into the mapping or have nowhere to put the zero expert. Same
        // rule as above: only `auto` is upgraded, an explicit mode is obeyed.
        //
        // Round 45: the line names the value that asked for it instead of hard-coding
        // "sentinel" — the extra-op arms (xop/xop3) widen the same tensor, and a log that
        // says `sentinel` on an `xop` leg is the kind of mislabel these gates exist for.
        const char * tp_mask_env = std::getenv("TP_MASK_OPS");
        mp.load_mode = LLAMA_LOAD_MODE_NONE;
        std::printf("LOAD_MODE none (forced by TP_MASK_OPS=%s)\n",
                    tp_mask_env != nullptr ? tp_mask_env : "sentinel");
    } else {
        mp.load_mode = llama_load_mode_from_str(a.load_mode.c_str());
    }
    std::printf("LOAD_MODE_PARAM %s\n", llama_load_mode_name(mp.load_mode));

    std::printf("STAGE model_load_begin\n");
    std::fflush(stdout);
    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    std::printf("STAGE model_load_ok next=ctx_init\n");
    std::fflush(stdout);
    if (!model) {
        std::fprintf(stderr, "runner: failed to load %s\n", a.model.c_str());
        llama_backend_free();
        return 1;
    }
    memstat("after_model_load");

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.n_ctx;
    cp.n_batch = (uint32_t) a.n_batch;
    cp.n_ubatch = (uint32_t) a.n_ubatch;
    cp.n_threads = a.n_threads;
    cp.n_threads_batch = a.n_threads_batch;
    cp.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cp);
    std::printf("STAGE ctx_init_ok\n");
    std::fflush(stdout);
    if (!ctx) {
        std::fprintf(stderr, "runner: llama_init_from_model failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    llama_set_n_threads(ctx, a.n_threads, a.n_threads_batch);

    // Which timing discipline produced the numbers below, in the run's own words.
    // Every round before 32 measured --ngl 0, where this line changes nothing.
    std::printf("TIMING_SYNC on=1 ngl=%d\n", a.ngl);
    memstat("after_load");
    vramstat("after_load");

    // The hook has to be installed before the first graph is built.
    // --tp-no-slice passes world=1 on purpose: the graph then takes the plain
    // build_lora_mm() path while the transport stays connected, which separates
    // "the pipe disturbs the numbers" from "the split changes the arithmetic".
    const int tp_cfg_world = a.tp_no_slice ? 1 : a.tp_world;
    const int tp_cfg_mode = (a.tp_split == "output") ? 1 : 0;
    llama_tp_configure(tp_cfg_world, a.tp_rank, a.tp_no_comm, tp_cfg_mode, a.tp_stride,
                       a.tp_moe,
                       tp_on ? tp_collective : nullptr,
                       tp_on ? &g_comm : nullptr);
    // R51 v26: the merge hook. Installed next to the collective hook and before the
    // first graph, because the graph reads `g_tp.ep` when it builds the expert block.
    // With --ep 0 the hook is null and every v26 branch in the graph is dead code, so
    // the single-machine path is the pre-v26 path.
    llama_tp_ep_configure(a.ep, tp_on ? tp_ep_merge : nullptr, tp_on ? &g_comm : nullptr);
    ggml_comm_ep_set_nocomm(a.ep != 0 && a.ep_no_comm);
    std::printf("EP_CFG mode=%d hook=%s\n", a.ep, a.ep != 0 && tp_on ? "set" : "null");

    // ── R3: warm-up collective, before the first graph ────────────────────────
    // The first collective of a run pays the peer skew that model loading left
    // behind plus first-touch faults on the freshly allocated graph buffers. Round
    // 23 measured that first call at 17-93 ms inside the graph, against the 100 ms
    // dead-rail deadline, and 3 of 15 two-rank runs died on it ("completion timeout
    // on rail enp101s0d1"). Paying it here, under a wide deadline, leaves the
    // strict deadline in charge of what it was built for (a rail that is really
    // gone). Payload = one rank's half of a layer's slice, i.e. the real size.
    if (tp_on && a.tp_warmup > 0 && !a.tp_no_comm && !a.tp_no_slice) {
        const size_t warm_in = 4096;
        std::vector<uint8_t> win(warm_in, 0), wout(warm_in * (size_t) a.tp_world, 0);
        const uint64_t saved_poll = rs.poll_slice_ns;
        rs.poll_slice_ns = (uint64_t) a.tp_warmup_poll_ms * 1000000ull;
        const int64_t t0 = ggml_time_us();
        int warm_rc = 0;
        std::string warm_err;
        try {
            roce::allgather(rs, win.data(), warm_in, wout.data());
        } catch (const std::exception & e) {
            warm_rc = 1;
            warm_err = e.what();
        }
        const int64_t warm_us = ggml_time_us() - t0;
        rs.poll_slice_ns = saved_poll;
        std::printf("COMM_WARM kind=allgather bytes=%zu us=%lld rc=%d poll_ms=%d back_to_ms=%llu\n",
                    warm_in, (long long) warm_us, warm_rc, a.tp_warmup_poll_ms,
                    (unsigned long long) (saved_poll / 1000000ull));
        if (!warm_err.empty()) {
            std::printf("COMM_WARM_FAIL what=%s\n", warm_err.c_str());
        }
        std::fflush(stdout);
    } else if (tp_on) {
        std::printf("COMM_WARM skipped=%s\n",
                    a.tp_no_comm ? "no_comm" : (a.tp_no_slice ? "no_slice" : "disabled"));
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    // Prompt tokenisation: add_special=true is what common_tokenize() does for a
    // raw prompt; parse_special=false because we never inject control tokens.
    std::vector<llama_token> ptoks(a.prompt.size() + 8);
    int32_t n_p = llama_tokenize(vocab, a.prompt.c_str(), (int32_t) a.prompt.size(),
                                 ptoks.data(), (int32_t) ptoks.size(), /*add_special=*/true,
                                 /*parse_special=*/false);
    if (n_p < 0) {
        ptoks.resize((size_t) (-n_p));
        n_p = llama_tokenize(vocab, a.prompt.c_str(), (int32_t) a.prompt.size(),
                             ptoks.data(), (int32_t) ptoks.size(), true, false);
    }
    if (n_p <= 0) {
        std::fprintf(stderr, "runner: tokenize failed (%d)\n", n_p);
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    ptoks.resize((size_t) n_p);

    llama_batch_ext * batch = llama_batch_ext_init(ctx);
    if (!batch) {
        std::fprintf(stderr, "runner: llama_batch_ext_init failed\n");
        llama_free(ctx);
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    // ─── v15 (round 40): the decode shape's first executions, outside timing ────
    // One token at position 0 on sequence 0, then the cell is removed again: the
    // prompt immediately below writes [0, n_p) itself, so a run with N warm passes
    // must end with the same ids and the same logits as a run with N = 0. That is
    // asserted by the gate (ids + logits byte comparison), not by this comment.
    if (a.warm_decode > 0) {
        // Its own bucket: -1 lands in ggml_comm_step_budget's non-positive row, and
        // the real prompt graph (step 0) closes after it, so prompt_graph_us keeps
        // meaning the prompt. These collectives are warm-up, not a decode step.
        ggml_comm_set_step(&g_comm, -1);
        double w_first = 0.0, w_total = 0.0;
        int w_done = 0;
        for (int w = 0; w < a.warm_decode; ++w) {
            const int32_t idx = llama_batch_ext_add_token(batch, /*seq_id=*/0, ptoks[0]);
            if (idx < 0) {
                std::fprintf(stderr, "runner: warm decode add failed at %d (%d)\n", w, idx);
                break;
            }
            llama_pos p = 0;
            llama_batch_ext_set_pos(batch, idx, &p);
            llama_batch_ext_set_output_logits(batch, idx, true);
            const int64_t t0 = now_ms_us();
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                std::fprintf(stderr, "runner: warm decode failed at %d\n", w);
                break;
            }
            llama_synchronize(ctx);   // same discipline as the timed steps
            const double ms = (double) (now_ms_us() - t0) / 1000.0;
            if (w == 0) w_first = ms;
            w_total += ms;
            llama_memory_seq_rm(llama_get_memory(ctx), 0, 0, 1);
            llama_batch_ext_clear(batch);
            ++w_done;
        }
        std::printf("WARM_DECODE want=%d done=%d first_ms=%.3f total_ms=%.3f token=%d "
                    "seq_rm=%d\n", a.warm_decode, w_done, w_first, w_total,
                    (int) ptoks[0], w_done == a.warm_decode ? 1 : 0);
        std::fflush(stdout);
        memstat("after_warm_decode");
    }

    llama_pos pos = 0;
    int32_t last_idx = -1;
    for (int32_t i = 0; i < n_p; ++i) {
        const int32_t idx = llama_batch_ext_add_token(batch, /*seq_id=*/0, ptoks[(size_t) i]);
        if (idx < 0) {
            std::fprintf(stderr, "runner: batch add failed at %d (%d)\n", i, idx);
            return 1;
        }
        const llama_pos p = pos++;
        llama_batch_ext_set_pos(batch, idx, &p);
        llama_batch_ext_set_output_logits(batch, idx, i == n_p - 1);
        last_idx = idx;
    }

    const int64_t t_prompt0 = now_ms_us();
    // step 0 = the prompt graph, step i+1 = the i-th decode graph. Both ranks walk
    // the same sequence, so (step, seq) names the same collective on either side.
    ggml_comm_set_step(&g_comm, 0);
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        std::fprintf(stderr, "runner: prompt decode failed\n");
        return 1;
    }
    // Round 32: decode() ends with its synchronize() commented out, so on the GPU
    // backend everything measured here would be *submission* time, not compute
    // time — the first GPU leg reported 1435 tok/s on a 7B-MoE model, which is how
    // that was caught. One synchronize inside the timed window makes the number
    // the wall clock the objective asks for. On CPU it costs nothing measurable,
    // and the CPU reference was re-measured with it so that the two arms are
    // comparable (TIMING_SYNC says which discipline produced a given run).
    llama_synchronize(ctx);
    const double prompt_ms = (double) (now_ms_us() - t_prompt0) / 1000.0;
    llama_batch_ext_clear(batch);
    memstat("after_prompt");
    vramstat("after_prompt");

    std::vector<llama_token> out_ids;
    std::string text;
    std::vector<double> step_ms;
    std::vector<float> logit_dump;
    out_ids.reserve((size_t) a.n_predict);
    step_ms.reserve((size_t) a.n_predict);
    if (!a.logits_out.empty()) {
        logit_dump.reserve((size_t) a.n_predict * (size_t) n_vocab);
    }

    for (int i = 0; i < a.n_predict; ++i) {
        const float * logits = llama_get_logits_ith(ctx, last_idx);
        if (!logits) {
            std::fprintf(stderr, "runner: no logits at step %d\n", i);
            return 1;
        }
        // Greedy: first index wins ties, same tie-break as ggml_vec_argmax.
        int32_t best = 0;
        float best_v = logits[0];
        for (int32_t v = 1; v < n_vocab; ++v) {
            if (logits[v] > best_v) {
                best_v = logits[v];
                best = v;
            }
        }
        // Second place, so a token flip can be read as "near tie" or "wrong
        // answer" instead of being guessed at. Only printed with --timing, which
        // keeps the R1 gate's stdout unchanged.
        if (a.timing) {
            int32_t second = -1;
            float second_v = -INFINITY;
            for (int32_t v = 0; v < n_vocab; ++v) {
                if (v == best) continue;
                if (logits[v] > second_v) { second_v = logits[v]; second = v; }
            }
            std::printf("STEP %d top1=%d %.6f top2=%d %.6f margin=%.6f\n",
                        i, (int) best, (double) best_v, (int) second, (double) second_v,
                        (double) (best_v - second_v));
        }
        if (!a.logits_out.empty()) {
            logit_dump.insert(logit_dump.end(), logits, logits + n_vocab);
        }
        const llama_token tok = (llama_token) best;
        if (llama_vocab_is_eog(vocab, tok)) {
            break;
        }
        out_ids.push_back(tok);
        text += token_text(vocab, tok);
        if (i + 1 == a.n_predict) {
            break;
        }

        const int32_t idx = llama_batch_ext_add_token(batch, 0, tok);
        if (idx < 0) {
            std::fprintf(stderr, "runner: batch add failed at step %d\n", i);
            return 1;
        }
        const llama_pos p = pos++;
        llama_batch_ext_set_pos(batch, idx, &p);
        llama_batch_ext_set_output_logits(batch, idx, true);
        const int64_t t0 = now_ms_us();
        ggml_comm_set_step(&g_comm, (int64_t) i + 1);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "runner: decode failed at step %d\n", i);
            return 1;
        }
        // Same reason as the prompt graph above: without this the GPU arm reports
        // launch time. Every step, not just the last one, so no sample is a
        // submission-only outlier.
        llama_synchronize(ctx);
        step_ms.push_back((double) (now_ms_us() - t0) / 1000.0);
        llama_batch_ext_clear(batch);
        last_idx = idx;
    }

    // Close the last graph. Every other decode step was closed by the next
    // set_step; without this line the per-graph table would silently drop the final
    // step (one sample of fifteen here) and the tail figure would be a sample short.
    ggml_comm_set_step(&g_comm, -1);

    std::printf("PROMPT_TOKENS: %d\n", n_p);
    std::printf("GEN_TOKENS: %zu\n", out_ids.size());
    std::printf("IDS:");
    for (size_t i = 0; i < out_ids.size(); ++i) {
        std::printf("%s%d", i ? "," : " ", (int) out_ids[i]);
    }
    std::printf("\n");
    std::printf("IDS_FNV64: %016llx\n", (unsigned long long) fnv1a(out_ids.data(), out_ids.size() * sizeof(llama_token)));
    std::printf("TEXT_FNV64: %016llx\n", (unsigned long long) fnv1a(text.data(), text.size()));
    std::printf("TEXT: %s\n", text.c_str());

    if (a.timing || tp_on) {
        // p99 over 16 samples is the 16th sample: printed anyway because "one
        // tail number per run" is what the objective asks for, and the sample
        // count travels with it so nobody reads it as a percentile of thousands.
        double total_ms = 0.0;
        for (double v : step_ms) total_ms += v;
        std::printf("PIPE prompt_ms=%.3f tokens=%zu total_ms=%.3f mean_ms=%.3f "
                    "p50_ms=%.3f p99_ms=%.3f max_ms=%.3f tok_s=%.3f\n",
                    prompt_ms, step_ms.size(), total_ms,
                    step_ms.empty() ? 0.0 : total_ms / (double) step_ms.size(),
                    pct(step_ms, 0.50), pct(step_ms, 0.99), pct(step_ms, 1.0),
                    total_ms > 0.0 ? 1000.0 * (double) step_ms.size() / total_ms : 0.0);
        std::printf("DECODE_MS");
        for (double v : step_ms) std::printf(" %.1f", v);
        std::printf("\n");
    }
    if (tp_on) {
        ggml_comm_report(&g_comm);
        // The budget in one line, computed here so that "is this split paying for
        // itself" is answered by the run instead of by hand after the fact. Graphs =
        // 1 prompt + one per decode step; every tag fires once per graph (one sync
        // per layer), so sum-over-tags is one graph's worth.
        const int64_t graphs = (int64_t) step_ms.size() + 1;
        const int64_t coll_total_us = ggml_comm_total_us(&g_comm);
        double tag_avg_sum = 0.0;
        int64_t tag_p50_sum = 0;
        ggml_comm_sum_us(&g_comm, &tag_avg_sum, &tag_p50_sum);
        const double step_p50_us = pct(step_ms, 0.50) * 1000.0;
        const double coll_per_graph = graphs > 0 ? (double) coll_total_us / (double) graphs : 0.0;
        std::printf("TP_BUDGET graphs=%lld calls=%llu calls_per_graph=%.2f bytes=%llu "
                    "coll_us_total=%lld coll_us_per_graph=%.1f tag_avg_sum_us=%.1f "
                    "tag_p50_sum_us=%lld step_p50_us=%.1f coll_share_pct=%.2f\n",
                    (long long) graphs, (unsigned long long) g_comm.calls,
                    graphs > 0 ? (double) g_comm.calls / (double) graphs : 0.0,
                    (unsigned long long) g_comm.bytes, (long long) coll_total_us,
                    coll_per_graph, tag_avg_sum, (long long) tag_p50_sum, step_p50_us,
                    step_p50_us > 0.0 ? 100.0 * coll_per_graph / step_p50_us : 0.0);
        // Per-graph instead of per-run: the line above divides by every graph, which
        // puts the prompt graph (16 layers over ~50 tokens) into the same average as
        // a decode step (16 layers over 1 token) and reads high. One sample per
        // graph, prompt kept apart.
        int64_t nb_decode = 0, nb_min = 0, nb_p50 = 0, nb_max = 0, nb_prompt = -1;
        ggml_comm_step_budget(&g_comm, &nb_decode, &nb_min, &nb_p50, &nb_max, &nb_prompt);
        std::printf("TP_STEPBUDGET decode_graphs=%lld coll_us_min=%lld coll_us_p50=%lld "
                    "coll_us_max=%lld prompt_graph_us=%lld\n",
                    (long long) nb_decode, (long long) nb_min, (long long) nb_p50,
                    (long long) nb_max, (long long) nb_prompt);
        // What the graph decided, counted where the decision is made (round 28).
        // calls/graph from the transport says how many collectives ran; this says
        // how many layers were left whole. Read it as *build-time* decisions: the
        // context builds one graph per shape (prompt, then decode) and re-executes
        // it, so with 16 layers `sliced + skipped` is 32 here while `calls` is
        // 256 — two shape builds times sixteen layers, sixteen executions of
        // sixteen nodes. The two numbers answering different questions is exactly
        // why both are printed.
        uint64_t st_sliced = 0, st_skipped = 0, st_moe_sliced = 0, st_moe_skipped = 0;
        llama_tp_stats(&st_sliced, &st_skipped, &st_moe_sliced, &st_moe_skipped);
        std::printf("TP_GRAPHSTAT sliced=%llu skipped=%llu layers=%llu stride=%d "
                    "calls=%llu bytes=%llu\n",
                    (unsigned long long) st_sliced, (unsigned long long) st_skipped,
                    (unsigned long long) (st_sliced + st_skipped), a.tp_stride,
                    (unsigned long long) g_comm.calls, (unsigned long long) g_comm.bytes);
        // The expert-FFN half of the same question (round 29). `layers` here counts
        // MoE blocks built, not MoE blocks executed: the context builds one graph per
        // shape and re-executes it, so a value of 32 with 16 MoE layers means the
        // prompt and decode shapes were both built.
        uint64_t st_wload = 0, st_shard_t = 0, st_nexp = 0, st_nlocal = 0;
        uint64_t st_ffn_local = 0, st_ffn_total = 0;
        int st_axis = 0;
        llama_tp_memstat(&st_wload, &st_shard_t, &st_nexp, &st_nlocal,
                         &st_ffn_local, &st_ffn_total, &st_axis);
        // Round 37: the denominator. `weights_bytes_loaded` is bumped where a sharded
        // tensor is read, so it is the shard's saving and cannot say what share of the
        // file this rank holds — moeshard and nff both report 1,950,351,360 B for
        // different cuts. The VmRSS column cannot answer it either on this APU: with
        // --ngl 99 the weights are device memory and the host sits at ~410 MB. Both
        // numbers and their ratio are printed on one line so neither gets quoted alone.
        const uint64_t st_wall = llama_tp_weights_all();
        // Round 38: the plan's side of the same ledger. `_file` is what the tensors
        // the plan cut would cost whole, `_resident` what they cost after the cut.
        // v12's st_wload is the observed counterpart of `_resident` — both printed,
        // so "the plan and the read loop agree" is a run-time fact, not an argument.
        const uint64_t st_wfile = llama_tp_weights_shard_file();
        const uint64_t st_wres = llama_tp_weights_shard_resident();
        const uint64_t st_wun = st_wall > st_wres ? st_wall - st_wres : 0;
        const uint64_t st_wsaved = st_wfile > st_wres ? st_wfile - st_wres : 0;
        // v14: two splits, two counters. `moe_sliced` is the graph slice (v4/v5);
        // `moe_load_split` is the load-time half (v8), where the tensors already are
        // the half and nothing was cut in the graph. Round 38 printed `moe=0` next to
        // `moe_sliced=32` on every nff leg — the layer count was the sum of two
        // different events. `moe_layers` stays the number of blocks whose expert FFN
        // was split by either mechanism, which is the question it was meant to answer.
        const uint64_t st_moe_load = llama_tp_moe_load_layers();
        std::printf("TP_MOESTAT moe_sliced=%llu moe_skipped=%llu moe_load_split=%llu "
                    "moe_layers=%llu moe=%d "
                    "calls=%llu calls_per_graph=%.2f sharded_tensors=%llu "
                    "weights_bytes_loaded=%llu weights_bytes_all=%llu "
                    "shard_share_of_held=%.3f "
                    "weights_shard_file=%llu weights_shard_resident=%llu "
                    "weights_unsharded=%llu weights_saved=%llu "
                    "experts_total=%llu experts_local=%llu "
                    "shard_axis=%d nff_shard=%d ffn_local=%llu ffn_total=%llu\n",
                    (unsigned long long) st_moe_sliced, (unsigned long long) st_moe_skipped,
                    (unsigned long long) st_moe_load,
                    (unsigned long long) (st_moe_sliced + st_moe_skipped + st_moe_load),
                    a.tp_moe,
                    (unsigned long long) g_comm.calls,
                    (step_ms.size() + 1) > 0
                        ? (double) g_comm.calls / (double) (step_ms.size() + 1) : 0.0,
                    (unsigned long long) st_shard_t, (unsigned long long) st_wload,
                    (unsigned long long) st_wall,
                    st_wall > 0 ? 100.0 * (double) st_wload / (double) st_wall : 0.0,
                    (unsigned long long) st_wfile, (unsigned long long) st_wres,
                    (unsigned long long) st_wun, (unsigned long long) st_wsaved,
                    (unsigned long long) st_nexp, (unsigned long long) st_nlocal,
                    st_axis, a.tp_shard_nff,
                    (unsigned long long) st_ffn_local, (unsigned long long) st_ffn_total);
        if (g_comm.wait_log != nullptr) {
            std::fclose(g_comm.wait_log);
            g_comm.wait_log = nullptr;
        }
    }
    // R51 v26: the EP ledger. `mode` is what was asked for, `merge_calls` what the graph
    // actually inserted and ran, so "EP was on" and "EP did something" cannot be read as
    // the same fact. `ndiff` counts slots whose ownership the two ranks disagreed on —
    // 0 in every correct run, because a disagreement aborts instead of picking a side.
    {
        uint64_t ep_calls = 0, ep_bytes = 0, ep_ndiff = 0;
        ggml_comm_ep_stats(&ep_calls, &ep_bytes, &ep_ndiff);
        uint64_t ep_pad = 0;
        ggml_comm_ep_pad(&ep_pad);
        std::printf("EP mode=%d merge_calls=%llu merge_bytes=%llu ndiff=%llu pad_bytes=%llu\n",
                    a.ep, (unsigned long long) ep_calls, (unsigned long long) ep_bytes,
                    (unsigned long long) ep_ndiff, (unsigned long long) ep_pad);
        if (a.ep != 0 && a.ep_no_comm) {
            // Labelled so a control leg can never be quoted as a result.
            std::printf("EP_CTRL mode=nocomm note=output-invalid timing-only\n");
        }
        // R51: local-first is a routing claim, so print the split it actually produced.
        // 1/world is what uniform routing gives; the olMoE router is not uniform.
        uint64_t ep_own = 0, ep_total = 0;
        ggml_comm_ep_hit(&ep_own, &ep_total);
        std::printf("EP_HIT own=%llu total=%llu rate=%.4f world=%d\n",
                    (unsigned long long) ep_own, (unsigned long long) ep_total,
                    ep_total > 0 ? (double) ep_own / (double) ep_total : 0.0, a.tp_world);
    }
    std::fflush(stdout);

    // Round 37: the model's own weight footprint, printed on *every* arm including
    // the single machine. TP_MOESTAT below only exists when world > 1, and the
    // denominator of the memory claim ("this rank holds 2.26 of 4.21 GB") has to be
    // readable on the reference as well — otherwise the ratio would be quoted from a
    // run that cannot be checked against its own reference. `bytes_sharded` is the
    // shard-only counter: 0 on the single machine and on `moe`, which is the correct
    // reading and not a failure.
    //
    // Round 38 adds the two numbers that make the sentence one line instead of a
    // subtraction of differently-defined counters: `shard_file` (what the tensors the
    // plan cut would cost whole) and `shard_resident` (what they cost after the cut).
    // held = unsharded + shard_resident; file = held + saved; held/size(file) is the
    // fraction of the model one rank pays for. Both sides are printed even when one
    // of them must be zero, so "the plan stopped sharding" reads as saved=0 rather
    // than as a smaller file.
    {
        uint64_t w_all = llama_tp_weights_all();
        uint64_t w_shard = 0, w_t = 0, w_e = 0, w_l = 0, w_fl = 0, w_ft = 0;
        int w_axis = 0;
        llama_tp_memstat(&w_shard, &w_t, &w_e, &w_l, &w_fl, &w_ft, &w_axis);
        const uint64_t w_file = llama_tp_weights_shard_file();
        const uint64_t w_res = llama_tp_weights_shard_resident();
        const uint64_t w_un = w_all > w_res ? w_all - w_res : 0;
        const uint64_t w_saved = w_file > w_res ? w_file - w_res : 0;
        // v14: the two ratios are not the same question and shared one word. This one
        // is "what share of what this rank holds did the cut produce" (86.246 on nff);
        // `held_pct_of_file` below is "what share of the model this rank holds"
        // (53.692). Both are printed, now with names a reader cannot swap.
        std::printf("WEIGHTS bytes_all=%llu bytes_sharded=%llu shard_share_of_held=%.3f "
                    "tensors_sharded=%llu shard_file=%llu shard_resident=%llu "
                    "unsharded=%llu saved=%llu held_pct_of_file=%.3f\n",
                    (unsigned long long) w_all, (unsigned long long) w_shard,
                    w_all > 0 ? 100.0 * (double) w_shard / (double) w_all : 0.0,
                    (unsigned long long) w_t, (unsigned long long) w_file,
                    (unsigned long long) w_res, (unsigned long long) w_un,
                    (unsigned long long) w_saved,
                    (w_all + w_saved) > 0
                        ? 100.0 * (double) w_all / (double) (w_all + w_saved) : 0.0);
    }

    std::string ids_blob;
    for (size_t i = 0; i < out_ids.size(); ++i) {
        ids_blob += std::to_string((int) out_ids[i]);
        ids_blob += "\n";
    }
    bool ok = write_file(a.ids_out, ids_blob.data(), ids_blob.size());
    ok = write_file(a.text_out, text.data(), text.size()) && ok;
    ok = write_file(a.logits_out, logit_dump.data(), logit_dump.size() * sizeof(float)) && ok;
    memstat("before_exit");
    vramstat("before_exit");

    if (tp_on) {
        rs.close();
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
