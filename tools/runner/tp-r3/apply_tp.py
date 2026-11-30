#!/usr/bin/env python3
"""Apply (or check/revert) the R3/R4 tensor-parallel patch to a llama.cpp tree.  v4.

What it does — nothing else:

  include/llama.h        declares the TP hook (llama_tp_configure + callback type)
  src/llama-graph.h      declares llm_graph_context::build_attn_out_tp
  src/llama-graph.cpp    the hook state + the sliced attention output projection
                         + the collective through the hook
  src/models + graph     every `cur = build_lora_mm(wo, cur, wo_s);` in a
                         build_attn body becomes `build_attn_out_tp(wo, cur,
                         wo_s, il)` — the attention *output* projection, the place
                         a TP slice can be inserted without touching QKV/attention.

Two split axes, because they are not numerically equivalent:

  mode 0 ("input", v1)  split the *input* rows of wo, i.e. the head blocks of the
                        attention output. Each rank forms a partial sum over its
                        half of K, so the collective after it is AllReduce(SUM).
                        This is textbook Megatron row-parallel, and it changes the
                        accumulation order of every dot product: full = one f32
                        sum over n inputs, slice = two f32 sums over n/2 plus an
                        add. Measured gap 4.4e-09..4.8e-07 relative (round 22).

  mode 1 ("output", v2) split the *output* channels of wo, i.e. whole heads of
                        the hidden dimension. Each rank computes a different,
                        complete set of dot products with the same K, the same
                        weights and the same kernel, so nothing is re-associated:
                        the collective is AllGather, and the gathered tensor is
                        bit-for-bit the single-machine projection. AllGather is
                        expressed as a *masked* AllReduce (this rank's block in
                        place, zeros elsewhere; x + 0 == x), which keeps one
                        collective operator in the graph.

v3 (round 28) adds one knob and two counters, and nothing else:

  stride  slice only every `stride`-th layer (il % stride == 0). A skipped layer
          is the plain build_lora_mm() on both ranks — bit-identical to the
          single-machine projection — and issues no collective. stride 1 is
          rounds 23-27 behaviour; stride 0 slices nothing at all while the hook
          stays installed, which is the control "transport up, graph carries
          nothing" and must reproduce the reference exactly.

          Why this is worth a knob: rounds 24-27 closed R3's arithmetic to
          "16 round trips x per-node cost", and measured the per-node cost at
          ~135 us against a 16 us bare-loop floor, without ever measuring what
          one *graph-side* collective adds to a token's wall clock. Varying
          `stride` turns the number of graph collectives into an input axis:
          the slope of ms/token against calls/graph is that cost, measured on
          the same binary and the same graph. It also states the break-even for
          any later split (R4): an extra collective per layer is worth adding
          only if it buys more compute than that slope.

  stats   llama_tp_stats() exports the per-process counters the graph bumps:
          `sliced` (layer split + collective issued) and `skipped` (layer left
          whole). Every round so far could only report calls/graph from the
          transport's side, which cannot distinguish "the layer did not
          communicate" from "the collective did not run".

v4 (round 29) adds the second split, and it is the one the arithmetic points at:

  moe    split the expert FFN's *intermediate* dimension (n_ff) across ranks.
         up/gate are cut on their column axis, down on its row axis, so each rank
         computes n_ff/world columns of every selected expert — about half the
         expert arithmetic — and one collective after the router weights sums the
         partial outputs. R3's attention split touched 6.2% of a layer's MAC and
         could never pay for its collective (round 28 priced one at ~40 us); the
         MoE block is 75.0% (round 24), so the same 40 us buys ~150 us of
         arithmetic per layer. This is the measurement of that trade, not a claim
         about it.

         Not bit-exact, unlike the attention output split: the down projection
         accumulates over n_ff/world on each rank and the ranks' partials are
         added afterwards, so the summation order differs (round 22 measured the
         analogous re-association at 4.4e-09..4.8e-07 relative). The gate is the
         id vector plus a relative gap against the fp16 tolerance, not byte
         equality.

         Falls back to the unsliced FFN (and says so in the counters) when the
         shape is not cuttable — merged gate_up tensor, expert biases, host MoE
         cache, the amax rescale path — because a silently wrong answer is worse
         than an unsliced layer.

v5 (round 30) adds the measuring stick the MoE split was missing:

   probe  With TP_DEBUG=1, build_moe_ffn() now also recomputes the *same* layer
          with the full expert matrices (one extra FFN per layer, debug legs only)
          and reports |collective(halves) - full| per layer at execution time, as
          `TP_MOE_DIFF blk=… ndiff=… max_abs=… scale=… rel=…`. Round 29 could only
          report the end-to-end gap (rel=2.440e-02) and had to leave open whether
          it was created inside a layer by the re-associated down projection or
          amplified across 16 layers by the router; this is the number that
          separates the two. The attention probe (TP_DIFF) is the same op, so the
          two axes are now measured with one instrument and one print format.

Why a hook instead of calling the transport here: libllama must not depend on
tools/roce (ADR-0018 §0.5: the transport is the runner's). The graph asks for a
collective; the process supplies one. With world == 1, or no hook, the call is
literally build_lora_mm(), so the single-machine reference runs the same binary
and the same code path — including the `--tp-no-slice` plumbing control, which
brings the transport up and leaves the graph untouched.

`no_comm` keeps the slice and drops the collective. In mode 0 that yields half a
sum; in mode 1 half the channels are zeros. Either way the answer must be wrong:
that is the only way to tell "the ranks agreed" from "the ranks were both right"
(ADR-0018 appendix 8).

Every edit is anchored on an exact snippet and applied all-or-nothing; the diff
is printed so it can be archived. `check` prints which marks are present.

Usage
    python3 apply_tp.py --root ~/src/tp-clean apply
    python3 apply_tp.py --root ~/src/tp-clean check
    python3 apply_tp.py --root ~/src/tp-clean revert
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import os
import re
import shutil
import sys

MARK_HDR = "llama_tp_configure"
MARK_GRAPH = "build_attn_out_tp"
MARK_V2 = "E3 R3 v2"
MARK_V3 = "E3 R3 v3"
MARK_V4 = "E3 R4 v4"
MARK_V5 = "E3 R5 v5"
MARK_STRIDE = "int                       stride,"
MARK_MOE_ARG = "int                       moe,"

ANCHOR_H = "            ggml_opt_epoch_callback   callback_eval);\n"
H_INSERT = """
    // E3 R3: tensor-parallel hook. The graph can slice the attention output
    // projection and run the collective that makes the slice whole; *how* to
    // move the bytes is the caller's business (tools/runner supplies a callback
    // that runs our own RoCE transport). world <= 1 or a null callback = no TP.
    typedef struct ggml_tensor * (*llama_tp_allreduce_fn)(
            struct ggml_context * ctx,
            struct ggml_tensor   * a,
            const char           * tag,
            void                 * user);

    // rank is 0-based and must be < world.
    // mode 0 = slice the input rows (attention-output heads), collective is an
    //          AllReduce(SUM) of partial sums;
    // mode 1 = slice the output channels (hidden-dim heads), collective is an
    //          AllGather, which reproduces the unsliced projection bit for bit.
    // stride = slice only every stride-th layer (il % stride == 0); 1 = every
    //          layer, 0 = no layer at all (transport up, nothing on the wire).
    //          Skipped layers are the unsliced projection on both ranks.
    // moe    > 0 splits the expert FFN intermediate dimension instead of (or as
    //          well as) the attention output: half of n_ff per rank, one
    //          collective after the router weights. Not bit-exact — see
    //          apply_tp.py v4.
    // no_comm = negative control: slice the projection but do not communicate,
    // so the answer must come out wrong.
    LLAMA_API void llama_tp_configure(
            int                       world,
            int                       rank,
            bool                      no_comm,
            int                       mode,
            int                       stride,
            int                       moe,
            llama_tp_allreduce_fn     fn,
            void                    * user);

    // What the graph did, counted where the decision is made: `sliced` layers
    // issued a collective, `skipped` layers stayed whole (no wire traffic); the
    // `moe_*` pair counts the same for the expert FFN split. Any pointer may be
    // null. All four are per process and cumulative.
    LLAMA_API void llama_tp_stats(uint64_t * sliced, uint64_t * skipped,
                                  uint64_t * moe_sliced, uint64_t * moe_skipped);
"""

ANCHOR_GH = """    ggml_tensor * build_lora_mm(
              ggml_tensor * w,
              ggml_tensor * cur,
              ggml_tensor * w_s = nullptr) const;
"""
GH_INSERT = """
    // Attention output projection with the TP slice applied: this rank's share of
    // `wo` times the matching rows of `cur`, then the collective that makes it
    // whole, through the installed hook. With no hook (or world == 1) it is
    // build_lora_mm(), byte for byte.
    ggml_tensor * build_attn_out_tp(
              ggml_tensor * wo,
              ggml_tensor * cur,
              ggml_tensor * wo_s,
              int           il) const;
"""

ANCHOR_GC_INC = "#include <unordered_set>\n"
# <cstdint> is added explicitly because the counters below are declared
# `uint64_t` at namespace scope right here — a transitive include would make the
# build depend on an unrelated header, which is exactly the class of thing that
# breaks silently on a compiler update.
GC_HOOK = r'''#include <cstdint>
// ─── E3 R3 v3: tensor-parallel hook state ────────────────────────────────────
// Two split axes, see apply_tp.py:
//   mode 0  input rows  = head blocks of the attention output  -> AllReduce(SUM)
//   mode 1  output rows = head blocks of the hidden dimension  -> AllGather
// Only mode 1 is bit-exact against the unsliced projection, because it keeps
// every dot product's accumulation intact; mode 0 re-associates each dot.
//
// v3 adds `stride`: slice only layers whose index is a multiple of it. A skipped
// layer runs the unsliced projection on both ranks — the single-machine result,
// bit for bit — and puts nothing on the wire. That makes the number of
// graph-side collectives an input axis instead of a constant.
//
// Numbers this is NOT allowed to hide: `no_comm` keeps the slice and drops the
// collective. The result is then wrong on purpose, which is the only way to tell
// "the ranks agreed" from "the ranks were both right" (ADR-0018 appendix 8).
struct llama_tp_state {
    int                   world   = 1;
    int                   rank    = 0;
    bool                  no_comm = false;
    int                   mode    = 0;      // 0 = input rows + AllReduce, 1 = output rows + AllGather
    int                   stride  = 1;      // slice il % stride == 0; 0 = no layer at all
    int                   moe     = 0;      // > 0: also split the expert FFN intermediate dim (R4)
    bool                  debug   = false;  // TP_DEBUG=1: also compute the unsliced product and report the gap
    llama_tp_allreduce_fn fn      = nullptr;
    void                * user    = nullptr;
};

static llama_tp_state g_tp;

// v3 counters. Bumped where the slice decision is made, so "this layer did not
// communicate" is a reported number and not an inference from call totals.
static uint64_t g_tp_sliced  = 0;
static uint64_t g_tp_skipped = 0;
// v4 counters for the expert FFN split, same discipline.
static uint64_t g_tp_moe_sliced   = 0;
static uint64_t g_tp_moe_skipped  = 0;
static uint64_t g_tp_moe_nocomm   = 0;

void llama_tp_configure(int world, int rank, bool no_comm, int mode, int stride, int moe,
                        llama_tp_allreduce_fn fn, void * user) {
    g_tp.world   = world;
    g_tp.rank    = rank;
    g_tp.no_comm = no_comm;
    g_tp.mode    = mode;
    g_tp.stride  = stride;
    g_tp.moe     = moe;
    g_tp.fn      = fn;
    g_tp.user    = user;
    g_tp.debug   = std::getenv("TP_DEBUG") != nullptr;
    g_tp_sliced  = 0;
    g_tp_skipped = 0;
    g_tp_moe_sliced  = 0;
    g_tp_moe_skipped = 0;
    g_tp_moe_nocomm  = 0;
    LLAMA_LOG_INFO("%s: TP world=%d rank=%d mode=%d stride=%d moe=%d no_comm=%d debug=%d hook=%s\n",
                   __func__, world, rank, mode, stride, moe, (int) no_comm, (int) g_tp.debug,
                   fn ? "set" : "null");
}

void llama_tp_stats(uint64_t * sliced, uint64_t * skipped,
                    uint64_t * moe_sliced, uint64_t * moe_skipped) {
    if (sliced     != nullptr) { *sliced     = g_tp_sliced;  }
    if (skipped    != nullptr) { *skipped    = g_tp_skipped; }
    // `nocomm` is folded into moe_sliced: a negative-control layer *is* a sliced
    // layer, it just does not talk, and the caller's "did the split happen" question
    // should not answer 0 for the very run that proves the split matters.
    if (moe_sliced  != nullptr) { *moe_sliced  = g_tp_moe_sliced + g_tp_moe_nocomm; }
    if (moe_skipped != nullptr) { *moe_skipped = g_tp_moe_skipped; }
}

// The collective keeps the tag pointer for as long as the graph can execute, so
// the strings must not move. A vector<std::string> would (SSO moves the buffer
// when the vector grows), hence one heap string per layer.
static const char * llama_tp_tag(int il) {
    static std::vector<std::unique_ptr<std::string>> pool;
    if (il < 0) {
        return "tp.attn";
    }
    while ((int) pool.size() <= il) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "blk.%d.attn_tp", (int) pool.size());
        pool.emplace_back(new std::string(buf));
    }
    return pool[(size_t) il]->c_str();
}

// Same contract for the expert FFN collective, and the `moe.` prefix is load
// bearing: the runner's hook picks AllReduce(SUM) for these tags regardless of
// --tp-comm, because a partial sum over half of n_ff can only be completed by
// adding, never by gathering. Keeping the choice in the tag rather than in the
// hook signature means llama.h did not have to grow a second callback.
static const char * llama_tp_tag_moe(int il) {
    static std::vector<std::unique_ptr<std::string>> pool;
    if (il < 0) {
        return "moe.blk";
    }
    while ((int) pool.size() <= il) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "moe.blk.%d.moe_tp", (int) pool.size());
        pool.emplace_back(new std::string(buf));
    }
    return pool[(size_t) il]->c_str();
}

// TP_DEBUG=1 measuring stick. The graph computes the unsliced projection too and
// this op reports |collective(slice) - full| per layer, at execution time, on the
// CPU. "Ids match" alone cannot say whether the split is right or the two ranks
// are merely equally wrong (ADR-0018 appendix 8); this is the number instead.
//
// v5: `kind` labels the line. The expert FFN path reuses this op verbatim
// (TP_MOE_DIFF), so both split axes are measured by one instrument and the two
// reports cannot drift apart in what they compute.
struct llama_tp_probe {
    int          il   = 0;
    const char * kind = "TP_DIFF";
};

static std::vector<std::unique_ptr<llama_tp_probe>> g_tp_probes;

static void llama_tp_diff_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
                             const struct ggml_tensor * b, int ith, int nth, void * userdata) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto * pr = static_cast<const llama_tp_probe *>(userdata);
    std::memcpy(dst->data, a->data, ggml_nbytes(a));
    if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32) {
        std::printf("%s blk=%d SKIP types %s/%s\n", pr->kind, pr->il,
                    ggml_type_name(a->type), ggml_type_name(b->type));
        return;
    }
    const float * pa = static_cast<const float *>(a->data);
    const float * pb = static_cast<const float *>(b->data);
    const size_t n = (size_t) ggml_nelements(a);
    double max_abs = 0.0;
    double amax    = 0.0;
    size_t ndiff   = 0;
    for (size_t i = 0; i < n; ++i) {
        const double d = std::fabs((double) pa[i] - (double) pb[i]);
        if (d > 0.0) ++ndiff;
        if (d > max_abs) max_abs = d;
        const double v = std::fabs((double) pb[i]);
        if (v > amax) amax = v;
    }
    std::printf("%s blk=%d n=%zu ndiff=%zu max_abs=%.6e scale=%.4f rel=%.3e\n",
                pr->kind, pr->il, n, ndiff, max_abs, amax, amax > 0.0 ? max_abs / amax : 0.0);
}

static struct ggml_tensor * llama_tp_probe_kind(struct ggml_context * ctx,
                                                struct ggml_tensor * total,
                                                struct ggml_tensor * full,
                                                int il, const char * kind) {
    g_tp_probes.emplace_back(new llama_tp_probe());
    g_tp_probes.back()->il   = il;
    g_tp_probes.back()->kind = kind;
    return ggml_map_custom2(ctx, total, full, llama_tp_diff_cb, /*n_tasks=*/1,
                            g_tp_probes.back().get());
}

static struct ggml_tensor * llama_tp_probe_tensor(struct ggml_context * ctx,
                                                  struct ggml_tensor * total,
                                                  struct ggml_tensor * full,
                                                  int il) {
    return llama_tp_probe_kind(ctx, total, full, il, "TP_DIFF");
}
'''

ANCHOR_GC_IMPL = """ggml_tensor * llm_graph_context::build_attn(
        llm_graph_input_attn_kv * inp,
"""
GC_IMPL = '''ggml_tensor * llm_graph_context::build_attn_out_tp(
          ggml_tensor * wo,
          ggml_tensor * cur,
          ggml_tensor * wo_s,
          int il) const {
    if (wo == nullptr || g_tp.world <= 1 || g_tp.fn == nullptr) {
        return build_lora_mm(wo, cur, wo_s);
    }

    // wo consumes exactly the attention output: if this ever stops holding, both
    // splits below would silently mix head ranges.
    GGML_ASSERT(cur->ne[0] == wo->ne[0]);

    const int64_t n_in   = wo->ne[0];
    const int64_t n_out  = wo->ne[1];
    const int     world  = g_tp.world;
    const int     n_head = (int) hparams.n_head((uint32_t) il);

    if (world <= 0 || n_head <= 0 || n_in % n_head != 0 || n_out % world != 0) {
        LLAMA_LOG_WARN("%s: blk %d: cannot split %lldx%lld over %d ranks (%d heads)\\n",
                       __func__, il, (long long) n_in, (long long) n_out, world, n_head);
        return build_lora_mm(wo, cur, wo_s);
    }
    const int64_t n_embd_hd = n_in / n_head;

    // ── v3: stride. Slice only every `stride`-th layer ────────────────────────
    // An unsliced layer is build_lora_mm() on both ranks: same weights, same
    // inputs, same kernel, so it equals the single-machine projection bit for
    // bit — and the graph issues no collective for it. stride 0 slices nothing
    // (the control that must equal the reference exactly).
    if (g_tp.stride < 1 || (il >= 0 && (il % g_tp.stride) != 0)) {
        ++g_tp_skipped;
        return build_lora_mm(wo, cur, wo_s);
    }
    ++g_tp_sliced;

    // ── mode 1: split the OUTPUT channels (hidden-dim heads), gather ──────────
    // Every output channel is computed by exactly one rank, from all n_in inputs,
    // with the same weights and the same kernel as the unsliced projection. No
    // dot product is re-associated, so the gathered tensor equals the
    // single-machine one bit for bit; only the bytes travel. A row of wo is one
    // output channel, so the view below is valid for any row bound (rows are
    // always byte-aligned for every quantised type, unlike a slice inside a row).
    if (g_tp.mode == 1) {
        const int64_t n_local   = n_out / world;
        const int64_t row_start = (int64_t) g_tp.rank * n_local;
        if (n_local % n_embd_hd != 0) {
            LLAMA_LOG_WARN("%s: blk %d: %lld output channels is not a whole number of %lld-wide heads\\n",
                           __func__, il, (long long) n_local, (long long) n_embd_hd);
            return build_lora_mm(wo, cur, wo_s);
        }
        if (g_tp.rank < 0 || row_start + n_local > n_out) {
            LLAMA_LOG_WARN("%s: blk %d: rank %d outside world %d\\n",
                           __func__, il, g_tp.rank, world);
            return build_lora_mm(wo, cur, wo_s);
        }

        ggml_tensor * w_local = ggml_view_2d(ctx0, wo, n_in, n_local, wo->nb[1],
                                            (size_t) row_start * (size_t) wo->nb[1]);
        ggml_tensor * part = build_lora_mm(w_local, cur, wo_s);  // [n_local, n_tokens]

        // Masked AllReduce = AllGather: this rank fills its own block and leaves
        // zeros in everyone else's, so the sum over ranks reproduces the full
        // tensor exactly (x + 0 == x). One collective operator, not two.
        ggml_tensor * padded = nullptr;
        for (int r = 0; r < world; ++r) {
            ggml_tensor * blk = (r == g_tp.rank) ? part : ggml_scale(ctx0, part, 0.0f);
            padded = (padded == nullptr) ? blk : ggml_concat(ctx0, padded, blk, 0);
        }
        if (g_tp.no_comm) {
            return padded;  // negative control: every other rank's block stays zero
        }
        ggml_tensor * total = g_tp.fn(ctx0, padded, llama_tp_tag(il), g_tp.user);
        if (g_tp.debug) {
            ggml_tensor * full = build_lora_mm(wo, cur, wo_s);
            total = llama_tp_probe_tensor(ctx0, total, full, il);
        }
        return total;
    }

    // ── mode 0: split the INPUT rows (attention-output heads), AllReduce(SUM) ─
    // rank r owns rows [r*n/world, (r+1)*n/world) of wo, so each rank contributes
    // a partial output and the sum of the partials is the full projection.
    const int64_t n_local = n_in / world;
    if (n_in % world != 0 || n_local % n_embd_hd != 0) {
        LLAMA_LOG_WARN("%s: blk %d: %lld rows is not a whole number of %lld-wide heads\\n",
                       __func__, il, (long long) n_local, (long long) n_embd_hd);
        return build_lora_mm(wo, cur, wo_s);
    }

    const int64_t row_start = (int64_t) g_tp.rank * n_local;
    if (g_tp.rank < 0 || row_start + n_local > n_in) {
        LLAMA_LOG_WARN("%s: blk %d: rank %d outside world %d\\n",
                       __func__, il, g_tp.rank, world);
        return build_lora_mm(wo, cur, wo_s);
    }

    // This rank's head range of the attention output, and the matching weight
    // rows. ggml_row_size() is the byte offset of a quantised row boundary: for a
    // K-quant it is row_start/256*type_size, not row_start*element_size, which is
    // the arithmetic error this comment exists to prevent.
    ggml_tensor * cur_local = ggml_view_2d(ctx0, cur, n_local, cur->ne[1], cur->nb[1],
                                           (size_t) row_start * ggml_element_size(cur));
    ggml_tensor * w_local   = ggml_view_2d(ctx0, wo, n_local, n_out, wo->nb[1],
                                           ggml_row_size(wo->type, row_start));

    ggml_tensor * part = build_lora_mm(w_local, cur_local, wo_s);

    if (g_tp.no_comm) {
        return part;  // negative control: the sum is missing one rank's half
    }
    ggml_tensor * total = g_tp.fn(ctx0, part, llama_tp_tag(il), g_tp.user);
    if (g_tp.debug) {
        // Same graph, extra measuring stick: the unsliced projection, compared
        // against the collective result at execution time.
        ggml_tensor * full = build_lora_mm(wo, cur, wo_s);
        total = llama_tp_probe_tensor(ctx0, total, full, il);
    }
    return total;
}

'''

# `cur = build_lora_mm(wo, cur, wo_s);` inside a build_attn body is the
# attention output projection. The iswa variant calls it through `gctx`.
SITE_RE = re.compile(r"(?m)^(\s*)cur = (gctx\.)?build_lora_mm\(wo, cur, wo_s\);$")
SITE_SUB = r"\1cur = \2build_attn_out_tp(wo, cur, wo_s, il);"
SITES_EXPECTED = 7

# ── v4: the expert FFN split ─────────────────────────────────────────────────
# Four one-line anchors plus the tail of build_moe_ffn. Every one must match
# exactly once or the applier refuses: a second match would mean the expert GEMM
# calls look different from what this patch was written against, and patching the
# wrong one would produce a graph that runs and answers wrong.
MOE_ANCHOR_INPUT = "    cur = ggml_reshape_3d(ctx0, cur, n_embd, 1, n_tokens);\n"
MOE_ANCHOR_UP = ("            up = build_lora_mm_id(up_exps, cur, ids, mm_ids, cached);"
                 " // [n_ff, n_expert_used, n_tokens]\n")
MOE_ANCHOR_GATE = ("                cur = build_lora_mm_id(gate_exps, cur, ids, mm_ids, cached);"
                   " // [n_ff, n_expert_used, n_tokens]\n")
MOE_ANCHOR_DOWN = ("        ggml_tensor * experts = build_lora_mm_id(down_exps, cur, ids, mm_ids, cached);"
                   " // [n_embd, n_expert_used, n_tokens]\n")
MOE_ANCHOR_OUT = '    cb(moe_out, "ffn_moe_out", il);\n'

# v5 anchors: the tensor the expert GEMMs consume, and the slot-aggregation
# epilogue (so the probe can repeat it for the unsliced result).
MOE_ANCHOR_EXPERTS = "    ggml_tensor * experts = cache.slots == nullptr ?\n"
MOE_ANCHOR_AGG = ("    if (n_expert_used_il == 1) {\n"
                  "        // avoid returning a non-contiguous tensor\n"
                  "        moe_out = ggml_cont(ctx0, moe_out);\n"
                  "    }\n")

MOE_INPUT = r'''    // ─── E3 R4 v4: split the expert FFN's intermediate dimension ─────────────
    // R3 split the attention output projection, 6.2% of a layer's MAC (round 24
    // arithmetic); the MoE block is 75.0%. Cutting n_ff puts half of the expert
    // arithmetic on each rank and costs exactly one collective per MoE layer,
    // issued after the router weights and the per-token slot sum, on [n_embd,
    // n_tokens] — the smallest tensor on the path.
    //
    // Not bit-exact, and this comment exists so nobody gates it on bytes: every
    // dot product keeps its terms, but down now accumulates over n_ff/world per
    // rank and the partials are added afterwards, so the order differs from the
    // single machine (round 22 measured the analogous re-association at
    // 4.4e-09..4.8e-07 relative). The gate is the id vector plus a relative gap
    // against the fp16 tolerance.
    //
    // The condition list is the "do not silently lie" list: merged gate_up, expert
    // biases, the host MoE cache, random-routing benchmarking and the amax rescale
    // all read tensors that are not "the local half of every expert matrix", so
    // those fall back to the unsliced FFN and are counted as skipped.
    bool          tp_moe    = false;
    ggml_tensor * tp_up_w   = up_exps;
    ggml_tensor * tp_gate_w = gate_exps;
    ggml_tensor * tp_down_w = down_exps;
    if (g_tp.world > 1 && g_tp.fn != nullptr && g_tp.moe > 0 &&
        up_exps != nullptr && gate_exps != nullptr && down_exps != nullptr &&
        gate_up_exps == nullptr && up_exps_b == nullptr && gate_exps_b == nullptr &&
        down_exps_b == nullptr && moe_cache == nullptr && !cparams.moe_random_routing &&
        !llm_arch_mmid_down_bf16(arch)) {
        const int64_t n_ff    = up_exps->ne[1];
        const int64_t n_local = n_ff / g_tp.world;
        const int64_t lo      = (int64_t) g_tp.rank * n_local;
        const int64_t blck    = (int64_t) ggml_blck_size(down_exps->type);
        const bool    cuttable =
            up_exps->ne[0] == n_embd && gate_exps->ne[0] == n_embd &&
            gate_exps->ne[1] == n_ff && gate_exps->ne[2] == up_exps->ne[2] &&
            down_exps->ne[0] == n_ff && down_exps->ne[2] == up_exps->ne[2] &&
            g_tp.rank >= 0 && g_tp.rank < g_tp.world &&
            n_local > 0 && blck > 0 && (n_local % blck) == 0;
        if (cuttable) {
            // up/gate: dim0 is n_embd, so a row of the second axis is a whole
            // contiguous row and the offset is plain lo*nb[1]. down: dim0 *is*
            // n_ff, quantised in blocks, so the byte offset is
            // ggml_row_size(type, lo) — lo*element_size would be wrong for every
            // K-quant (the same trap build_attn_out_tp() documents for wo).
            tp_up_w = ggml_view_3d(ctx0, up_exps, n_embd, n_local, up_exps->ne[2],
                                   up_exps->nb[1], up_exps->nb[2], (size_t) lo * up_exps->nb[1]);
            tp_gate_w = ggml_view_3d(ctx0, gate_exps, n_embd, n_local, gate_exps->ne[2],
                                     gate_exps->nb[1], gate_exps->nb[2], (size_t) lo * gate_exps->nb[1]);
            tp_down_w = ggml_view_3d(ctx0, down_exps, n_local, down_exps->ne[1], down_exps->ne[2],
                                     down_exps->nb[1], down_exps->nb[2],
                                     ggml_row_size(down_exps->type, lo));
            tp_moe = true;
        } else {
            LLAMA_LOG_WARN("%s: blk %d: cannot split expert FFN over %d ranks "
                           "(n_ff=%lld n_embd=%lld blck=%lld)\n",
                           __func__, il, g_tp.world, (long long) n_ff,
                           (long long) n_embd, (long long) blck);
        }
    }
'''

MOE_OUT = r'''    // E3 R4 v4: complete the expert FFN. Each rank summed only its half of n_ff,
    // so the two partial sums are added here — one collective per MoE layer, after
    // the router weights (they are applied per slot above, and the sum of scaled
    // partials equals the scaled sum). With no_comm the half is all the answer
    // gets, which is the negative control: it must be wrong.
    if (tp_moe) {
        if (g_tp.no_comm) {
            ++g_tp_moe_nocomm;
        } else {
            moe_out = g_tp.fn(ctx0, moe_out, llama_tp_tag_moe(il), g_tp.user);
            ggml_build_forward_expand(gf, moe_out);
            ++g_tp_moe_sliced;
        }
    } else if (g_tp.moe > 0 && g_tp.world > 1) {
        ++g_tp_moe_skipped;
    }
'''
MOE_PROBE_IN = r'''    // E3 R5 v5: the expert GEMMs' input, kept for the debug probe below (which
    // recomputes this layer unsliced and compares). Recording a pointer cannot
    // change the real path; nothing reads it unless TP_DEBUG is on.
    ggml_tensor * tp_ffn_in = cur;
'''

MOE_SUM_SLOTS = r'''    // E3 R5 v5: the slot aggregation above, as a reusable lambda, so the debug
    // probe can sum the unsliced result the same way instead of growing a second
    // copy of that loop. Not called unless TP_DEBUG is on.
    auto tp_sum_slots = [&](ggml_tensor * tp_ex) {
        ggml_tensor * tp_sum = ggml_view_2d(ctx0, tp_ex, n_embd, n_tokens, tp_ex->nb[2], 0);
        for (uint32_t i = 1; i < n_expert_used_il; ++i) {
            tp_sum = ggml_add(ctx0, tp_sum,
                              ggml_view_2d(ctx0, tp_ex, n_embd, n_tokens, tp_ex->nb[2],
                                           i * tp_ex->nb[1]));
        }
        if (n_expert_used_il == 1) {
            tp_sum = ggml_cont(ctx0, tp_sum);
        }
        return tp_sum;
    };
'''

MOE_PROBE_OUT = r'''    // E3 R5 v5: the in-layer measuring stick for the expert path. Round 29 could
    // only report the end-to-end gap (rel 2.44e-02) and had to leave open whether
    // the split creates it inside a layer or the router amplifies it across 16.
    // This recomputes the same layer with the full expert matrices, in the same
    // graph and with the same router ids/weights, and reports
    // |collective(halves) - full| per layer at execution time (TP_MOE_DIFF).
    // One extra FFN per layer: a measurement leg, not a mode for production.
    if (tp_moe && g_tp.debug) {
        const bool tp_saved = tp_moe;
        tp_moe = false;   // build_experts() reads this flag: false = full matrices
        ggml_tensor * tp_full_experts = build_experts(tp_ffn_in, selected_experts, nullptr, true);
        tp_moe = tp_saved;
        if (down_exps_b) {
            tp_full_experts = ggml_add_id(ctx0, tp_full_experts, down_exps_b, selected_experts);
        }
        if (post_exp_norm) {
            tp_full_experts = ggml_mul(ctx0, tp_full_experts, post_exp_norm);
            tp_full_experts = ggml_rms_norm(ctx0, tp_full_experts, post_exp_norm_eps);
        }
        if (!weight_before_ffn) {
            tp_full_experts = ggml_mul(ctx0, tp_full_experts, weights);
        }
        ggml_tensor * tp_full_out = tp_sum_slots(tp_full_experts);
        ggml_build_forward_expand(gf, tp_full_out);
        moe_out = llama_tp_probe_kind(ctx0, moe_out, tp_full_out, il, "TP_MOE_DIFF");
    }
'''


def read(p: str) -> str:
    with open(p, "r", encoding="utf-8") as fh:
        return fh.read()


def write(p: str, text: str) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def patch_h(text: str) -> str:
    if MARK_MOE_ARG in text and MARK_HDR in text:
        return text
    if MARK_HDR in text:
        raise SystemExit("llama.h already carries an older hook (no moe argument); "
                         "run `revert` first, then apply")
    if text.count(ANCHOR_H) != 1:
        raise SystemExit("llama.h: anchor matched %d times, refusing to guess"
                         % text.count(ANCHOR_H))
    return text.replace(ANCHOR_H, ANCHOR_H + H_INSERT, 1)


def patch_gh(text: str) -> str:
    if MARK_GRAPH in text:
        return text
    if text.count(ANCHOR_GH) != 1:
        raise SystemExit("llama-graph.h: anchor matched %d times, refusing to guess"
                         % text.count(ANCHOR_GH))
    return text.replace(ANCHOR_GH, ANCHOR_GH + GH_INSERT, 1)


def _one(text: str, anchor: str, what: str) -> None:
    n = text.count(anchor)
    if n != 1:
        raise SystemExit("llama-graph.cpp: %s anchor matched %d times, refusing to guess"
                         % (what, n))


def patch_moe(text: str) -> str:
    """The v4 expert-FFN split + the v5 probe: state, views, collective, stick."""
    if MARK_V5 in text:
        return text
    if MARK_V4 in text:
        raise SystemExit("llama-graph.cpp carries v4 without the v5 probe; "
                         "run `revert` first, then apply")
    _one(text, MOE_ANCHOR_INPUT, "build_moe_ffn input reshape")
    text = text.replace(MOE_ANCHOR_INPUT, MOE_INPUT + MOE_ANCHOR_INPUT, 1)

    # The three expert GEMMs keep their arguments, they only stop reading the whole
    # weight tensor. Naming the pair in a ternary keeps the unsliced path a literal
    # no-op rather than a second copy of the call.
    _one(text, MOE_ANCHOR_UP, "up projection")
    text = text.replace(
        MOE_ANCHOR_UP,
        '            up = build_lora_mm_id(tp_moe ? tp_up_w : up_exps, cur, ids, mm_ids, cached);'
        ' // [n_ff, n_expert_used, n_tokens]  E3 R4 v4\n', 1)
    _one(text, MOE_ANCHOR_GATE, "gate projection")
    text = text.replace(
        MOE_ANCHOR_GATE,
        '                cur = build_lora_mm_id(tp_moe ? tp_gate_w : gate_exps, cur, ids, mm_ids,'
        ' cached); // [n_ff, n_expert_used, n_tokens]  E3 R4 v4\n', 1)
    _one(text, MOE_ANCHOR_DOWN, "down projection")
    text = text.replace(
        MOE_ANCHOR_DOWN,
        '        ggml_tensor * experts = build_lora_mm_id(tp_moe ? tp_down_w : down_exps, cur,'
        ' ids, mm_ids, cached); // [n_embd, n_expert_used, n_tokens]  E3 R4 v4\n', 1)

    # v5: the probe needs the GEMM input and the slot epilogue. Both anchors sit
    # outside the GEMM calls, so they are still pristine at this point.
    _one(text, MOE_ANCHOR_EXPERTS, "experts build site")
    text = text.replace(MOE_ANCHOR_EXPERTS, MOE_PROBE_IN + MOE_ANCHOR_EXPERTS, 1)
    _one(text, MOE_ANCHOR_AGG, "slot aggregation epilogue")
    text = text.replace(MOE_ANCHOR_AGG, MOE_ANCHOR_AGG + "\n" + MOE_SUM_SLOTS, 1)

    _one(text, MOE_ANCHOR_OUT, "ffn_moe_out")
    text = text.replace(MOE_ANCHOR_OUT, MOE_OUT + MOE_PROBE_OUT + MOE_ANCHOR_OUT, 1)
    return text


def patch_gc(text: str) -> str:
    v5 = (MARK_V5 in text and "llama_tp_probe_kind" in text and "TP_MOE_DIFF" in text)
    if v5:
        return text
    v4 = (MARK_V4 in text and "g_tp.moe" in text and "tp_up_w" in text
          and "llama_tp_tag_moe" in text)
    if v4:
        raise SystemExit("llama-graph.cpp carries v4 without the v5 probe; "
                         "run `revert` first, then apply")
    if "struct llama_tp_state" in text:
        raise SystemExit("llama-graph.cpp already carries an older TP patch "
                         "(v1/v2/v3); run `revert` first, then apply")
    if MARK_GRAPH not in text:
        if text.count(ANCHOR_GC_INC) != 1:
            raise SystemExit("llama-graph.cpp: include anchor matched %d times"
                             % text.count(ANCHOR_GC_INC))
        text = text.replace(ANCHOR_GC_INC, ANCHOR_GC_INC + GC_HOOK, 1)
        if text.count(ANCHOR_GC_IMPL) != 1:
            raise SystemExit("llama-graph.cpp: build_attn anchor matched %d times"
                             % text.count(ANCHOR_GC_IMPL))
        text = text.replace(ANCHOR_GC_IMPL, GC_IMPL + ANCHOR_GC_IMPL, 1)
    out, n = SITE_RE.subn(SITE_SUB, text)
    if n != SITES_EXPECTED:
        raise SystemExit("llama-graph.cpp: rewrote %d attn-out call sites, expected %d"
                         % (n, SITES_EXPECTED))
    return patch_moe(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/src/llama-k1"))
    ap.add_argument("--backup", default="/tmp/e3tp")
    ap.add_argument("mode", choices=("apply", "check", "revert", "diff"))
    a = ap.parse_args()

    root = os.path.abspath(os.path.expanduser(a.root))
    hp = os.path.join(root, "include", "llama.h")
    gh = os.path.join(root, "src", "llama-graph.h")
    gc = os.path.join(root, "src", "llama-graph.cpp")
    for p in (hp, gh, gc):
        if not os.path.isfile(p):
            raise SystemExit("missing %s" % p)

    if a.mode == "check":
        h, g, c = read(hp), read(gh), read(gc)
        print("include/llama.h     : hook=%s stride_arg=%s moe_arg=%s stats4=%s"
              % (MARK_HDR in h, MARK_STRIDE in h, MARK_MOE_ARG in h,
                 "uint64_t * moe_sliced" in h))
        print("src/llama-graph.h   : decl=%s" % (MARK_GRAPH in g))
        print("src/llama-graph.cpp : hook=%s impl=%s v3=%s v4=%s v5=%s sites=%d/%d moe_views=%d probe=%d"
              % (MARK_GRAPH in c, "struct llama_tp_state" in c,
                 MARK_V3 in c and "g_tp.stride" in c,
                 MARK_V4 in c and "g_tp.moe" in c and "llama_tp_tag_moe" in c,
                 MARK_V5 in c and "llama_tp_probe_kind" in c and "TP_MOE_DIFF" in c,
                 len(SITE_RE.findall(c)), SITES_EXPECTED,
                 c.count("tp_moe ? tp_"), c.count("TP_MOE_DIFF")))
        return 0

    os.makedirs(a.backup, exist_ok=True)

    if a.mode == "revert":
        for dst in ("llama.h", "llama-graph.h", "llama-graph.cpp"):
            bak = os.path.join(a.backup, dst + ".e3bak")
            if not os.path.isfile(bak):
                raise SystemExit("no backup %s" % bak)
        shutil.copyfile(os.path.join(a.backup, "llama.h.e3bak"), hp)
        shutil.copyfile(os.path.join(a.backup, "llama-graph.h.e3bak"), gh)
        shutil.copyfile(os.path.join(a.backup, "llama-graph.cpp.e3bak"), gc)
        print("reverted from %s" % a.backup)
        return 0

    h0, g0, c0 = read(hp), read(gh), read(gc)
    h1, g1, c1 = patch_h(h0), patch_gh(g0), patch_gc(c0)

    if a.mode in ("diff", "apply"):
        for name, x, y in (("include/llama.h", h0, h1),
                           ("src/llama-graph.h", g0, g1),
                           ("src/llama-graph.cpp", c0, c1)):
            sys.stdout.writelines(difflib.unified_diff(
                x.splitlines(True), y.splitlines(True), "a/" + name, "b/" + name, n=3))
    if a.mode == "diff":
        return 0

    if (h1, g1, c1) == (h0, g0, c0):
        print("already patched, nothing to do")
        return 0

    for dst, text in (("llama.h", h0), ("llama-graph.h", g0), ("llama-graph.cpp", c0)):
        bak = os.path.join(a.backup, dst + ".e3bak")
        write(bak, text)
        print("backup %s (sha %s)" % (bak, sha(text)))
    write(hp, h1)
    write(gh, g1)
    write(gc, c1)
    print("patched: llama.h +%d, llama-graph.h +%d, llama-graph.cpp +%d bytes"
          % (len(h1) - len(h0), len(g1) - len(g0), len(c1) - len(c0)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
