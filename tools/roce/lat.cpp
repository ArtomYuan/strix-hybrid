// tools/roce/lat.cpp — see lat.h for why this exists.
#include "lat.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace roce {
namespace {

constexpr size_t kCap = 8192;  // per stage; the gates do <= 200 calls
constexpr size_t kSeqMax = 512;

struct Hist {
    std::vector<uint64_t> v;
    uint64_t dropped = 0;
};

Hist g_h[kLatNAll];
std::string g_order[2];  // per-call: opcode of the 1st and 2nd completion
bool g_init = false;
bool g_on = false;
bool g_reported = false;

// µs edges for the printed histogram (half-open [lo,hi)).
const uint64_t kEdgesUs[] = {2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192};
constexpr int kNEdges = static_cast<int>(sizeof(kEdgesUs) / sizeof(kEdgesUs[0]));

void init_once() {
    if (g_init) return;
    g_init = true;
    const char* e = std::getenv("ROCE_LAT_HIST");
    if (e == nullptr) return;
    g_on = std::atoll(e) != 0;
    if (!g_on) return;
    std::fprintf(stderr, "INFO lat_hist=1 cap=%zu source=env\n", kCap);
    std::atexit(&lat_report);
}

uint64_t pct(const std::vector<uint64_t>& s, double p) {
    if (s.empty()) return 0;
    size_t i = static_cast<size_t>(p * static_cast<double>(s.size() - 1) + 0.5);
    if (i >= s.size()) i = s.size() - 1;
    return s[i];
}

}  // namespace

bool lat_on() {
    init_once();
    return g_on;
}

void lat_set(int stage, uint64_t ns) {
    if (!g_on || stage < 0 || stage >= kLatNAll) return;
    Hist& h = g_h[stage];
    if (h.v.size() >= kCap) {
        ++h.dropped;
        return;
    }
    h.v.push_back(ns);
}

void lat_order(int which, char c) {
    if (!g_on || which < 0 || which > 1) return;
    if (g_order[which].size() < kSeqMax) g_order[which].push_back(c);
}

const char* lat_stage_name(int stage) {
    switch (stage) {
        case kLatExchPre: return "exch_pre";
        case kLatExchSend: return "exch_send";
        case kLatExchRecv: return "exch_recv";
        case kLatExchAll: return "exch_all";
        case kLatWritePre: return "write_pre";
        case kLatWriteCqe: return "write_cqe";
        case kLatCtrl: return "ctrl_rt";
        case kLatArPre: return "ar_pre";
        case kLatArAll: return "ar_all";
        default: return "?";
    }
}

void lat_report() {
    if (!g_on || g_reported) return;
    g_reported = true;
    for (int st = 0; st < kLatNAll; ++st) {
        Hist& h = g_h[st];
        if (h.v.empty()) continue;
        std::vector<uint64_t> s = h.v;
        std::sort(s.begin(), s.end());
        uint64_t sum = 0;
        for (uint64_t x : s) sum += x;
        const double mean = static_cast<double>(sum) / static_cast<double>(s.size());
        std::fprintf(stderr,
                     "LAT stage=%s n=%zu drop=%llu min_us=%.1f p50_us=%.1f p90_us=%.1f p99_us=%.1f "
                     "max_us=%.1f mean_us=%.1f\n",
                     lat_stage_name(st), s.size(), static_cast<unsigned long long>(h.dropped),
                     static_cast<double>(s.front()) / 1000.0, static_cast<double>(pct(s, 0.50)) / 1000.0,
                     static_cast<double>(pct(s, 0.90)) / 1000.0,
                     static_cast<double>(pct(s, 0.99)) / 1000.0,
                     static_cast<double>(s.back()) / 1000.0, mean / 1000.0);

        // Histogram: [0,2) [2,4) ... [8192,inf) µs.
        std::fprintf(stderr, "LATH stage=%s", lat_stage_name(st));
        uint64_t lo = 0;
        size_t i = 0;
        for (int b = 0; b < kNEdges; ++b) {
            const uint64_t hi = kEdgesUs[b];
            size_t c = 0;
            while (i < s.size() && s[i] < hi * 1000ull) {
                ++c;
                ++i;
            }
            std::fprintf(stderr, " %llu-%llu:%zu", static_cast<unsigned long long>(lo),
                         static_cast<unsigned long long>(hi), c);
            lo = hi;
        }
        std::fprintf(stderr, " >=%llu:%zu\n", static_cast<unsigned long long>(lo), s.size() - i);

        // Call-order sequence (µs), so a slow call can be matched to its index.
        const size_t nseq = h.v.size() < kSeqMax ? h.v.size() : kSeqMax;
        std::fprintf(stderr, "LATSEQ stage=%s n=%zu", lat_stage_name(st), h.v.size());
        for (size_t k = 0; k < nseq; ++k) {
            std::fprintf(stderr, " %.1f", static_cast<double>(h.v[k]) / 1000.0);
        }
        if (h.v.size() > nseq) std::fprintf(stderr, " ...");
        std::fprintf(stderr, "\n");
    }
    std::fprintf(stderr, "LATORDER first=%s second=%s (S=SEND cqe, R=RECV cqe; both ranks post "
                         "SEND and RECV back to back, so R-first means the peer's data landed "
                         "before our SEND completed)\n",
                 g_order[0].empty() ? "-" : g_order[0].c_str(),
                 g_order[1].empty() ? "-" : g_order[1].c_str());
    std::fflush(stderr);
}

}  // namespace roce
