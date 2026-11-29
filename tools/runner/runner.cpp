// tools/runner/runner.cpp — R1 of the M2 line (self-hosted runner, no ggml-rpc).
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
// API note: the fork at ~/src/llama-k1 is newer than the classic llama.cpp
// batch API — `llama_batch_init`/`llama_decode` are deprecated there in favour
// of `llama_batch_ext_*` + `llama_process(LLAMA_PROCESS_TYPE_DECODE)`. This file
// uses the new API on purpose: it is the path `llama-cli` actually takes, so a
// byte-identical token stream is a meaningful statement about our loop and not
// about a compatibility shim.
//
// Build: make -C tools/runner   (needs LLAMA_SRC pointing at the fork checkout)

#include "llama.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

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
    bool verbose = false;
    bool show_help = false;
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
        "  --verbose           let llama.cpp INFO logs through to stderr\n"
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
        else if (k == "--verbose") { a.verbose = true; }
        else if (k == "-h" || k == "--help") { a.show_help = true; }
        else {
            std::fprintf(stderr, "%s: unknown option %s\n", argv[0], k.c_str());
            a.show_help = true;
        }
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

}  // namespace

int main(int argc, char ** argv) {
    const Args a = parse(argc, argv);
    if (a.show_help) {
        usage(argv[0]);
        return a.model.empty() ? 2 : 0;
    }
    if (a.model.empty()) {
        usage(argv[0]);
        return 2;
    }

    static bool g_verbose = false;
    g_verbose = a.verbose;
    llama_log_set(log_sink, &g_verbose);

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = a.ngl;

    llama_model * model = llama_model_load_from_file(a.model.c_str(), mp);
    if (!model) {
        std::fprintf(stderr, "runner: failed to load %s\n", a.model.c_str());
        llama_backend_free();
        return 1;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t) a.n_ctx;
    cp.n_batch = (uint32_t) a.n_batch;
    cp.n_ubatch = (uint32_t) a.n_ubatch;
    cp.n_threads = a.n_threads;
    cp.n_threads_batch = a.n_threads_batch;
    cp.no_perf = true;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) {
        std::fprintf(stderr, "runner: llama_init_from_model failed\n");
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }
    llama_set_n_threads(ctx, a.n_threads, a.n_threads_batch);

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

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        std::fprintf(stderr, "runner: prompt decode failed\n");
        return 1;
    }
    llama_batch_ext_clear(batch);

    std::vector<llama_token> out_ids;
    std::string text;
    out_ids.reserve((size_t) a.n_predict);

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
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            std::fprintf(stderr, "runner: decode failed at step %d\n", i);
            return 1;
        }
        llama_batch_ext_clear(batch);
        last_idx = idx;
    }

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

    std::string ids_blob;
    for (size_t i = 0; i < out_ids.size(); ++i) {
        ids_blob += std::to_string((int) out_ids[i]);
        ids_blob += "\n";
    }
    bool ok = write_file(a.ids_out, ids_blob.data(), ids_blob.size());
    ok = write_file(a.text_out, text.data(), text.size()) && ok;

    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return ok ? 0 : 1;
}
