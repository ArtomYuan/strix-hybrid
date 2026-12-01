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

v6 (round 32) adds the memory axis:

  shard  each rank loads only its own half of the experts, so `up_exps` /
         `gate_exps` / `down_exps` are created ne[2]/world deep and the loader
         reads one contiguous half of each file range; the graph remaps the
         router ids into local numbering and multiplies a foreign expert's weight
         by exactly 0.0f, so the slot sum only counts the experts this rank owns
         and the one collective after it is the whole layer. The expert axis is
         GGML's outermost one, which is what makes "my half" a single byte range
         instead of a per-expert loop.

v7 (round 33) fixes a defect in v6 that round 32's gate caught but could not
localise:

  view   the id tensor handed to those callbacks is a *view* of the full argsort
         result, so one token's slots are 4 bytes apart while two tokens are
         n_expert*4 apart. v6 walked it with ggml_nelements() and a linear index,
         which is correct only for n_tokens == 1: in a 5-token prompt every
         token after the first read another token's ids. The mask now addresses
         both sides through nb[], and `TP_SHARD_DBG=1` dumps the first two calls
         (two MoE layers) so the read can be inspected rather than argued about.

v8-v11 (rounds 35-36) added the load-time n_ff half, the context/graph milestones
and the null-call fix; they are documented where they are written, and in
`docs/decisions/0018` appendices 32-33.

v12 (round 37) adds the number v8 could not state:

  weights_all  a loader counter over *every* file-backed tensor this rank
         materialises, sharded or not and whatever the load mode. v6's
         `weights_bytes_loaded` is written where a sharded tensor is read, so it
         answers "how many bytes did sharding save me" but never "how much of the
         4.21 GB file did this rank actually take": on `moeshard` and on `nff` it
         reads the same 1,950,351,360 B for two different cuts, and it says
         nothing at all about the tensors that were not sharded. Exporting the
         total makes the ratio a measured statement ("this rank holds 2.26 of
         4.21 GB") instead of an inference from VmRSS, which on this APU cannot
         see device memory at all.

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


# ── v6 (round 32): expert-dim sharding — the memory axis ─────────────────────
# v4/v5 split every expert matrix's *intermediate* dimension: half the arithmetic
# per rank, one collective, all weights still resident. v6 is the other axis:
# each rank loads only its own half of the experts. The expert axis is GGML's
# outermost one, so "my half" is a contiguous byte range of the file tensor — the
# loader reads that range and nothing else, and the untouched half never becomes
# resident (mmap pages are not faulted, GPU copies never see them).
#
# The graph half of the patch is routing surgery: ids are remapped into local
# numbering and the weights of foreign experts are multiplied by exactly 0.0f, so
# a rank's slot sum only counts its own experts and the AllReduce(SUM) of the two
# ranks is the full layer. x + 0.0f == x, so no dot product is re-associated by
# the mask itself; the sum over ranks is a re-association, exactly as in v4.
MOE_ANCHOR_V6 = ("    // compute the expert input before the slot lookup, so that the scheduler "
                 "prefetches it for the CPU part (the router can read a different tensor)\n")

MARK_V6 = "E3 R4 v6"

# ── v7 (round 33): the router ids are a view, walk them with nb[] ────────────
# The tensor ggml_argsort_top_k() hands to build_moe_ffn is
# ggml_view_4d(full_argsort, k, n_tokens, ...): one token's k slots are 4 bytes
# apart, two tokens are n_expert*sizeof(int32) apart. v6 read it as
# ggml_nelements() contiguous ints, which is the same memory only when
# n_tokens == 1 — in a 5-token prompt row r came from token 0's slots 8r..8r+7.
# That is round 32's `rel=1.052` with both ranks agreeing and both backends
# wrong: the prompt pass filled the KV cache with ids the router never chose.
# ggml_map_custom1's output is ggml_dup_tensor() = ggml_new_tensor(), i.e. packed,
# so nb_in[1] != nb_out[1] is the normal case and both sides need nb[].
MARK_V7 = "E3 R4 v7"

V7_INC_ANCHOR = "#include <cassert>\n"
V7_INC_ADD = "#include <cstdlib>\n"

V7_INSERT_BEFORE = "// ids -> local ids. A foreign expert is redirected to local 0; its weight is\n"

V7_HELPER = r'''// ─── E3 R4 v7: the router ids are a view — address them through nb[] ────────
// ggml_argsort_top_k() returns a ggml_view_4d() of the full argsort result: a
// token's n_expert_used slots are 4 bytes apart, two tokens are n_expert*4
// apart, while ggml_nelements() counts only n_expert_used per token. v6 walked
// that linearly, so with a 5-token prompt row r was read from token 0's slots
// 8r..8r+7 — a different token's router choice, and the pass that fills the KV
// cache. Nothing downstream could recover from it: round 32 measured rel=1.052
// on both ranks and both backends.
//
// Both sides go through nb[] here because they are not laid out the same way:
// ggml_map_custom1's output is created by ggml_dup_tensor(), which is
// ggml_new_tensor() — packed — while the input keeps the view's strides.
static void llama_tp_shard_map(const struct ggml_tensor * a, struct ggml_tensor * dst,
                               const llama_tp_shard_mask * m, bool one_hot) {
    for (int64_t i3 = 0; i3 < a->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < a->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < a->ne[1]; ++i1) {
                const int32_t * in = (const int32_t *) ((const char *) a->data
                        + i3*a->nb[3] + i2*a->nb[2] + i1*a->nb[1]);
                int32_t * out = (int32_t *) ((char *) dst->data
                        + i3*dst->nb[3] + i2*dst->nb[2] + i1*dst->nb[1]);
                for (int64_t i0 = 0; i0 < a->ne[0]; ++i0) {
                    const bool own = in[i0] >= m->base && in[i0] < m->base + m->n_local;
                    out[i0] = one_hot ? (int32_t) (own ? 1 : 0)
                                      : (int32_t) (own ? in[i0] - m->base : 0);
                }
            }
        }
    }
}

// TP_SHARD_DBG=1 prints the first two *calls* of the id remap — two MoE layers
// of the same graph, which already route differently. Two rows are the point:
// the print carries nb_in[] and nb_out[], and rows 0 and 1 are two different
// tokens, where the v6 walk would have taken two packed windows of one token.
static void llama_tp_shard_dump(const struct ggml_tensor * a, const struct ggml_tensor * dst,
                                const llama_tp_shard_mask * m) {
    static int calls_left = -1;
    if (calls_left < 0) {
        calls_left = std::getenv("TP_SHARD_DBG") != nullptr ? 2 : 0;
    }
    if (calls_left == 0) {
        return;
    }
    --calls_left;
    std::string s = format("TP_SHARD_DBG ne=%lldx%lld nb_in=[%lld,%lld] nb_out=[%lld,%lld] "
                           "base=%d n_local=%d",
                           (long long) a->ne[0], (long long) a->ne[1],
                           (long long) a->nb[0], (long long) a->nb[1],
                           (long long) dst->nb[0], (long long) dst->nb[1],
                           (int) m->base, (int) m->n_local);
    if (a->ne[0] < 8) {
        s += " (ne0 < 8, values skipped)";
    }
    for (int64_t r = 0; r < a->ne[1] && r < 2 && a->ne[0] >= 8; ++r) {
        const int32_t * in  = (const int32_t *) ((const char *) a->data  + r*a->nb[1]);
        const int32_t * out = (const int32_t *) ((const char *) dst->data + r*dst->nb[1]);
        s += format(" r%lld in=%d,%d,%d,%d,%d,%d,%d,%d out=%d,%d,%d,%d,%d,%d,%d,%d",
                    (long long) r,
                    in[0], in[1], in[2], in[3], in[4], in[5], in[6], in[7],
                    out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7]);
    }
    LLAMA_LOG_INFO("%s\n", s.c_str());
}

'''

V7_IDS_OLD = """    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    const int32_t * in  = static_cast<const int32_t *>(a->data);
    int32_t       * out = static_cast<int32_t *>(dst->data);
    const size_t n = (size_t) ggml_nelements(a);
    for (size_t i = 0; i < n; ++i) {
        const int32_t id = in[i];
        out[i] = (id >= m->base && id < m->base + m->n_local) ? (id - m->base) : 0;
    }
}
"""
V7_IDS_NEW = """    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    llama_tp_shard_dump(a, dst, m);
    llama_tp_shard_map(a, dst, m, false);
}
"""

V7_IR_OLD = """    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    const int32_t * in  = static_cast<const int32_t *>(a->data);
    int32_t       * out = static_cast<int32_t *>(dst->data);
    const size_t n = (size_t) ggml_nelements(a);
    for (size_t i = 0; i < n; ++i) {
        out[i] = (in[i] >= m->base && in[i] < m->base + m->n_local) ? 1 : 0;
    }
}
"""
V7_IR_NEW = """    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    llama_tp_shard_map(a, dst, m, true);
}
"""


def patch_v7_gc(text: str) -> str:
    """v6's two id callbacks -> the nb[]-aware pair (+ the one-shot dump)."""
    if MARK_V7 in text:
        return text
    for old, new, what in ((V7_IDS_OLD, V7_IDS_NEW, "ids callback"),
                           (V7_IR_OLD, V7_IR_NEW, "in-range callback")):
        if text.count(old) != 1:
            raise SystemExit("llama-graph.cpp: v7 %s body matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    if text.count(V7_INSERT_BEFORE) != 1:
        raise SystemExit("llama-graph.cpp: v7 helper anchor matched %d times"
                         % text.count(V7_INSERT_BEFORE))
    text = text.replace(V7_INSERT_BEFORE, V7_HELPER + V7_INSERT_BEFORE, 1)
    if text.count(V7_INC_ANCHOR) != 1:
        raise SystemExit("llama-graph.cpp: v7 include anchor matched %d times"
                         % text.count(V7_INC_ANCHOR))
    # std::getenv lives in <cstdlib>, which this file does not include directly.
    return text.replace(V7_INC_ANCHOR, V7_INC_ANCHOR + V7_INC_ADD, 1)


# ── v8 (round 35): apply the n_ff split at LOAD time ────────────────────────
# Round 34 closed with the two axes standing apart: v4 (`--tp-moe`) halves the
# arithmetic per rank and keeps every weight resident; v6 (`--tp-shard-experts`)
# halves the resident weights and keeps every slot's arithmetic. Same 1.86 GiB per
# rank was on the v6 side only, and the 28.8% slowdown was on the v6 side only.
#
# v8 asks the loader for the *same* half v4 used to take a view of: for `up_exps`
# and `gate_exps` the intermediate dimension is dim 1, so a rank's half is one
# contiguous run per expert; for `down_exps` the intermediate dimension is the
# contraction axis (dim 0), which is quantised, so the half is the first
# `n_ff/world` elements of every row and the tensor has to be assembled row by
# row. Both are reads from the file followed by one `ggml_backend_tensor_set()`
# per expert — the mmap path cannot express "this half of every expert matrix",
# so this arm runs with the load mode forced to `NONE` (the caller sets it and
# says so in the arm name).
#
# The graph side is the v4 graph with the view already materialised: the tensors
# are half-size, so the three GEMMs are called on them unchanged and the
# AllReduce(SUM) after the slot sum is what completes the layer. What must NOT
# happen is the v4 view block running on top — slicing a half-size tensor again
# would quarter it and keep the answer plausible, which is the failure class this
# project keeps catching.
MARK_V8 = "E3 R4 v8"

V8_STRUCT_OLD = "    int      on      = 0;   // 0 = off (default): every rank loads every expert\n"
V8_STRUCT_NEW = (V8_STRUCT_OLD +
                 "    int      axis    = 0;   // E3 R4 v8: 0 = experts (v6), 2 = n_ff (v8)\n"
                 "    uint64_t ffn_local = 0;  // E3 R4 v8: n_ff this rank holds\n"
                 "    uint64_t ffn_total = 0;  // E3 R4 v8: n_ff in the file\n")

V8_CFG_OLD = "    g_tp_shard.on    = shard_experts;\n"
V8_CFG_NEW = ("    g_tp_shard.on    = shard_experts;\n"
              "    g_tp_shard.axis  = shard_experts == 2 ? 2 : 0;  // E3 R4 v8\n")

V8_ACTIVE_ANCHOR = "// Called once per sharded tensor, from the loader, after the bytes are read.\n"
V8_ADD_API = r'''// E3 R4 v8: which axis the loader split on. The loader reads it to decide the
// file ranges; build_moe_ffn reads it so the graph does not take a v4 view of a
// tensor that is already the local half.
int llama_tp_shard_mode(void) {
    return g_tp_shard.on;
}

// E3 R4 v8: the n_ff numbers the shard actually used, so a run can report
// "512 of 1024" from the loader instead of recomputing it from the model.
void llama_tp_shard_note_ffn(uint64_t n_ff_local, uint64_t n_ff_total) {
    g_tp_shard.ffn_local = n_ff_local;
    g_tp_shard.ffn_total = n_ff_total;
}

'''

V8_MEMSTAT_OLD = """void llama_tp_memstat(uint64_t * weights_bytes_loaded, uint64_t * shard_tensors,
                      uint64_t * n_expert, uint64_t * n_local) {
    if (weights_bytes_loaded != nullptr) { *weights_bytes_loaded = g_tp_shard.bytes_loaded; }
    if (shard_tensors       != nullptr) { *shard_tensors       = g_tp_shard.tensors; }
    if (n_expert            != nullptr) { *n_expert            = (uint64_t) g_tp_shard.n_expert; }
    if (n_local             != nullptr) { *n_local             = (uint64_t) g_tp_shard.n_local; }
}
"""
V8_MEMSTAT_NEW = """void llama_tp_memstat(uint64_t * weights_bytes_loaded, uint64_t * shard_tensors,
                      uint64_t * n_expert, uint64_t * n_local,
                      uint64_t * ffn_local, uint64_t * ffn_total, int * axis) {
    if (weights_bytes_loaded != nullptr) { *weights_bytes_loaded = g_tp_shard.bytes_loaded; }
    if (shard_tensors       != nullptr) { *shard_tensors       = g_tp_shard.tensors; }
    if (n_expert            != nullptr) { *n_expert            = (uint64_t) g_tp_shard.n_expert; }
    if (n_local             != nullptr) { *n_local             = (uint64_t) g_tp_shard.n_local; }
    if (ffn_local           != nullptr) { *ffn_local           = g_tp_shard.ffn_local; }
    if (ffn_total           != nullptr) { *ffn_total           = g_tp_shard.ffn_total; }
    if (axis                != nullptr) { *axis                = g_tp_shard.axis; }
}
"""

V8_H_OLD = """    LLAMA_API void llama_tp_memstat(uint64_t * weights_bytes_loaded, uint64_t * shard_tensors,
                                    uint64_t * n_expert, uint64_t * n_local);
"""
V8_H_NEW = """    LLAMA_API void llama_tp_memstat(uint64_t * weights_bytes_loaded, uint64_t * shard_tensors,
                                    uint64_t * n_expert, uint64_t * n_local,
                                    uint64_t * ffn_local, uint64_t * ffn_total, int * axis);
    LLAMA_API int  llama_tp_shard_mode(void);
    LLAMA_API void llama_tp_shard_note_ffn(uint64_t n_ff_local, uint64_t n_ff_total);
"""

V8_MOE = r'''    // ─── E3 R4 v8: the local half is already in memory ───────────────────────
    // `--tp-shard-nff` made the loader read only this rank's half of every expert
    // matrix along n_ff (up/gate: dim 1, one contiguous run per expert; down: the
    // first half of every quantised row on the contraction axis). So the three
    // expert tensors ARE the v4 views, materialised: the GEMMs below take them
    // unchanged, and the AllReduce after the slot sum is still what puts the two
    // halves back together. Two things are checked instead of assumed — that the
    // router's slot cache/bias/merged-gate conditions did not change (they decide
    // whether "the tensor is the local half" is even meaningful), and that this
    // layer's shapes are consistent with a split tensor (up->ne[1] == down->ne[0]).
    //
    // The `world > 1 && fn != nullptr` half of this condition is not decoration
    // (round 36): the context constructor builds a reserve graph BEFORE the runner
    // calls llama_tp_configure(), so the shard is on (axis == 2, set before the
    // load) while the collective hook is still null. The version without it built
    // the half-tensor path in that graph and then called g_tp.fn(...) — a jump
    // through a null function pointer (rip = 0 in the fault record). A reserve
    // graph only sizes buffers and never runs, so falling back to whole arithmetic
    // there is correct as well as safe: with half tensors up->ne1 == down->ne0, so
    // the plain GEMMs still type-check.
    const bool tp_pre = g_tp_shard.axis == 2 && g_tp.world > 1 && g_tp.fn != nullptr;
    if (tp_pre) {
        if (g_tp.moe > 0) {
            LLAMA_LOG_WARN("%s: blk %d: --tp-moe and --tp-shard-nff are both on; the "
                           "load-time half wins and the graph view is skipped\n", __func__, il);
        }
        if (up_exps == nullptr || gate_exps == nullptr || down_exps == nullptr ||
            gate_up_exps != nullptr || up_exps_b != nullptr || gate_exps_b != nullptr ||
            down_exps_b != nullptr || moe_cache != nullptr || cparams.moe_random_routing ||
            weight_before_ffn) {
            LLAMA_LOG_WARN("%s: blk %d: --tp-shard-nff set but this layer does not read "
                           "the split expert tensors; left whole\n", __func__, il);
        } else if (down_exps->ne[0] != up_exps->ne[1] || down_exps->ne[2] != up_exps->ne[2]) {
            LLAMA_LOG_WARN("%s: blk %d: --tp-shard-nff shape mismatch: up->ne1=%lld "
                           "down->ne0=%lld ne2=%lld/%lld\n", __func__, il,
                           (long long) up_exps->ne[1], (long long) down_exps->ne[0],
                           (long long) down_exps->ne[2], (long long) up_exps->ne[2]);
        } else {
            tp_moe = true;
        }
    }
'''

V8_SLICE_GUARD_OLD = ("    if (g_tp.world > 1 && g_tp.fn != nullptr && g_tp.moe > 0 &&\n")
V8_SLICE_GUARD_NEW = ("    if (g_tp.world > 1 && g_tp.fn != nullptr && g_tp.moe > 0 &&\n"
                      "        g_tp_shard.axis != 2 &&  // E3 R4 v8: never slice a load-time half\n")

V8_PROBE_OLD = "    if (tp_moe && g_tp.debug) {\n"
V8_PROBE_NEW = ("    // E3 R4 v8: with --tp-shard-nff there are no full matrices in the process,\n"
                "    // so the v5 probe has nothing to compare against and is skipped.\n"
                "    if (tp_moe && g_tp.debug && !tp_pre) {\n")


V8_V6_MASK_OLD = ("    if (g_tp.world > 1 && g_tp.fn != nullptr && g_tp_shard.on > 0 &&\n"
                  "        g_tp_shard.n_expert > 0 && g_tp_shard.n_local > 0 &&\n")
V8_V6_MASK_NEW = ("    if (g_tp.world > 1 && g_tp.fn != nullptr && g_tp_shard.on > 0 &&\n"
                  "        g_tp_shard.axis != 2 &&  // E3 R4 v8: nff keeps every expert's id\n"
                  "        g_tp_shard.n_expert > 0 && g_tp_shard.n_local > 0 &&\n")


def patch_v8_gc(text: str) -> str:
    """Load-time n_ff half: state, guard against slicing twice, preloaded path."""
    if MARK_V8 in text:
        return text
    for old, new, what in ((V8_STRUCT_OLD, V8_STRUCT_NEW, "shard state"),
                           (V8_CFG_OLD,    V8_CFG_NEW,    "shard configure"),
                           (V8_MEMSTAT_OLD, V8_MEMSTAT_NEW, "memstat"),
                           (V8_V6_MASK_OLD, V8_V6_MASK_NEW, "v6 routing mask condition"),
                           (V8_SLICE_GUARD_OLD, V8_SLICE_GUARD_NEW, "v4 slice condition"),
                           (V8_PROBE_OLD, V8_PROBE_NEW, "v5 probe guard")):
        if text.count(old) != 1:
            raise SystemExit("llama-graph.cpp: v8 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    if text.count(V8_ACTIVE_ANCHOR) != 1:
        raise SystemExit("llama-graph.cpp: v8 api anchor matched %d times"
                         % text.count(V8_ACTIVE_ANCHOR))
    text = text.replace(V8_ACTIVE_ANCHOR, V8_ADD_API + V8_ACTIVE_ANCHOR, 1)
    # The v8 block needs the v4 declarations (tp_moe, tp_up_w, ...) in scope, so it
    # goes at the v4 anchor, not at the v6 one (which sits before them).
    if text.count(MOE_ANCHOR_INPUT) != 1:
        raise SystemExit("llama-graph.cpp: v8 moe anchor matched %d times"
                         % text.count(MOE_ANCHOR_INPUT))
    return text.replace(MOE_ANCHOR_INPUT, V8_MOE + MOE_ANCHOR_INPUT, 1)


# ── v8, loader half: the n_ff half is assembled, not pointed at ─────────────
V8_KIND_ANCHOR = """static bool tp_is_expert_weight(const std::string & name) {
"""
V8_KIND_ADD = r'''static bool tp_is_expert_weight(const std::string & name) {
'''
V8_KIND_TAIL = """            return true;
        }
    }
    return false;
}
"""
V8_KIND_TAIL_NEW = """            return true;
        }
    }
    return false;
}
// E3 R4 v8: which of the three matrices this is, because the intermediate
// dimension is dim 1 for up/gate and dim 0 for down. Returns -1 for anything else.
static int tp_expert_weight_kind(const std::string & name) {
    static const char * suffixes[] = { ".ffn_up_exps.weight", ".ffn_gate_exps.weight",
                                       ".ffn_down_exps.weight" };
    for (int i = 0; i < 3; ++i) {
        const size_t n = std::strlen(suffixes[i]);
        if (name.size() > n && name.compare(name.size() - n, n, suffixes[i]) == 0) {
            return i;
        }
    }
    return -1;
}
"""

V8_LH_OLD = """    struct tp_shard {
        int64_t n_expert = 0;
        int64_t n_local  = 0;
        size_t  byte_off = 0;
    };
"""
V8_LH_NEW = """    struct tp_shard {
        int64_t n_expert = 0;
        int64_t n_local  = 0;
        size_t  byte_off = 0;
        // E3 R4 v8: axis 0 = the v6 contiguous expert half; 1/2 = an n_ff half of
        // every expert (1 = the cut dimension is dim 1, contiguous per expert,
        // 2 = dim 0, quantised, assembled row by row).
        int     axis = 0;
        int64_t n_dim_local = 0;   // elements of the cut dimension this rank keeps
        int64_t n_rows = 0;        // rows per expert (axis 2 only)
        size_t  src_expert_bytes = 0;
        size_t  dst_expert_bytes = 0;
        size_t  local_off_bytes = 0;  // where the local slice starts inside every row
        size_t  row_bytes_src = 0;
        size_t  row_bytes_dst = 0;
    };
"""

V8_CREATE_OLD = """        if (llama_tp_shard_active(&tp_w, &tp_r)) {
            const struct ggml_tensor * tp_full = get_tensor_meta(tn.str().c_str());
            const size_t  tp_nbytes = tp_full == nullptr ? 0 : ggml_nbytes(tp_full);
"""
V8_CREATE_NEW = r'''        if (llama_tp_shard_active(&tp_w, &tp_r)) {
            // E3 R4 v8: the n_ff axis. Same decision point as v6, different half:
            // every expert keeps its identity and only its intermediate dimension
            // is cut, so what this rank keeps is *not* one contiguous file range.
            // up/gate cut dim 1 (one contiguous run per expert); down cuts dim 0,
            // which is quantised in blocks, so the half is the first n_ff/world
            // elements of every row and has to be repacked.
            if (llama_tp_shard_mode() == 2) {
                const struct ggml_tensor * tp_full = get_tensor_meta(tn.str().c_str());
                if (tp_full != nullptr) {
                    const int     tp_kind = tp_expert_weight_kind(tn.str());
                    const int64_t tp_nexp = tp_full->ne[2];
                    const int64_t tp_blck = (int64_t) ggml_blck_size(tp_full->type);
                    const int64_t tp_dim  = tp_kind == 2 ? 0 : 1;   // down: contraction axis
                    const int64_t tp_full_dim = tp_full->ne[tp_dim];
                    const int64_t tp_nloc = tp_w > 0 ? tp_full_dim / tp_w : 0;
                    if (tp_kind >= 0 && tp_nexp > 1 && tp_w > 0 && tp_full_dim % tp_w == 0 &&
                        tp_nloc > 0 && (tp_kind != 2 || tp_nloc % tp_blck == 0) &&
                        tp_r >= 0 && tp_r < tp_w) {
                        tp_shard tp_sh;
                        tp_sh.axis    = tp_kind == 2 ? 2 : 1;
                        tp_sh.n_expert = tp_nexp;
                        tp_sh.n_local  = tp_nexp;   // every expert, half of each
                        tp_sh.n_dim_local = tp_nloc;
                        tp_sh.n_rows = tp_kind == 2 ? tp_full->ne[1] : 0;
                        if (tp_kind == 2) {
                            tp_sh.row_bytes_src = (size_t) ggml_row_size(tp_full->type, tp_full_dim);
                            tp_sh.row_bytes_dst = (size_t) ggml_row_size(tp_full->type, tp_nloc);
                            tp_sh.local_off_bytes =
                                (size_t) ggml_row_size(tp_full->type, (int64_t) tp_r * tp_nloc);
                            tp_sh.src_expert_bytes = tp_sh.row_bytes_src * (size_t) tp_full->ne[1];
                            tp_sh.dst_expert_bytes = tp_sh.row_bytes_dst * (size_t) tp_full->ne[1];
                        } else {
                            tp_sh.row_bytes_src = (size_t) ggml_row_size(tp_full->type, tp_full->ne[0]);
                            tp_sh.row_bytes_dst = tp_sh.row_bytes_src;
                            tp_sh.local_off_bytes =
                                (size_t) tp_r * (size_t) tp_nloc * tp_sh.row_bytes_src;
                            tp_sh.src_expert_bytes = tp_sh.row_bytes_src * (size_t) tp_full->ne[1];
                            tp_sh.dst_expert_bytes = tp_sh.row_bytes_src * (size_t) tp_nloc;
                        }
                        tp_shards.emplace(tn.str(), tp_sh);
                        llama_tp_shard_note_ffn((uint64_t) tp_nloc, (uint64_t) tp_full_dim);
                        LLAMA_LOG_INFO("%s: TP nff shard %s: n_ff [%lld,%lld) of %lld, %lld experts, "
                                       "reading %zu of %zu bytes\n", __func__, tn.str().c_str(),
                                       (long long) ((int64_t) tp_r * tp_nloc),
                                       (long long) ((int64_t) (tp_r + 1) * tp_nloc),
                                       (long long) tp_full_dim, (long long) tp_nexp,
                                       tp_sh.dst_expert_bytes * (size_t) tp_nexp,
                                       tp_sh.src_expert_bytes * (size_t) tp_nexp);
                    } else {
                        LLAMA_LOG_WARN("%s: TP nff shard wants %s but cannot (n_ff=%lld world=%d "
                                       "blck=%lld)\n", __func__, tn.str().c_str(),
                                       (long long) tp_full_dim, tp_w, (long long) tp_blck);
                    }
                }
            } else {
            const struct ggml_tensor * tp_full = get_tensor_meta(tn.str().c_str());
            const size_t  tp_nbytes = tp_full == nullptr ? 0 : ggml_nbytes(tp_full);
'''

V8_CREATE_TAIL_OLD = """                               __func__, tn.str().c_str(), (long long) tp_nexp, tp_nbytes, tp_w);
            }
        }
    }
"""
V8_CREATE_TAIL_NEW = """                               __func__, tn.str().c_str(), (long long) tp_nexp, tp_nbytes, tp_w);
            }
            }  // E3 R4 v8: end of the v6 (expert-axis) branch
        }
    }
"""

V8_META_OLD = "        tp_meta.ne[2] = tp_sh->n_local;\n"
V8_META_NEW = """        // E3 R4 v8: which dimension is the cut one. All three cases leave the
        // tensor contiguous (the loader creates it from the reduced ne[]), which is
        // what lets the graph read it with plain GEMMs.
        if (tp_sh->axis == 0) {
            tp_meta.ne[2] = tp_sh->n_local;
        } else if (tp_sh->axis == 1) {
            tp_meta.ne[1] = tp_sh->n_dim_local;
        } else {
            tp_meta.ne[0] = tp_sh->n_dim_local;
        }
"""

V8_NOTE_OLD = """        size_t tp_off = 0;
        if (const tp_shard * tp_sh = tp_shard_find(ggml_get_name(cur))) {
            tp_off = tp_sh->byte_off;
            llama_tp_shard_note(ggml_nbytes(cur), (uint64_t) tp_sh->n_expert,
                                (uint64_t) tp_sh->n_local);
        }
"""
V8_NOTE_NEW = r'''        size_t tp_off = 0;
        if (const tp_shard * tp_sh = tp_shard_find(ggml_get_name(cur))) {
            tp_off = tp_sh->byte_off;
            llama_tp_shard_note(ggml_nbytes(cur), (uint64_t) tp_sh->n_expert,
                                (uint64_t) tp_sh->n_local);
        }
        // E3 R4 v8: an n_ff half cannot be pointed at. The local slice of every
        // expert is a different region of the file, so it is read and assembled
        // here, expert by expert, and handed to whatever buffer the tensor got
        // (host or device — tensor_set is the same call for both). The mapping
        // path is refused on purpose: writing into the mmap would either corrupt
        // the shared file view or fault in the half we came to avoid, so a run
        // that reaches this point with a mapped tensor throws instead of guessing.
        if (const tp_shard * tp_sh = tp_shard_find(ggml_get_name(cur));
            tp_sh != nullptr && tp_sh->axis != 0) {
            // First few tensors print their plan at WARN level: the INFO line in
            // create_tensor is only visible with verbose logging, and "which half was
            // asked for" has to be checkable on a run that failed.
            static int tp_nff_seen = 0;
            if (tp_nff_seen < 4) {  // the plan of the first shard tensors, at WARN
                LLAMA_LOG_WARN("%s: nff %s axis=%d experts=%lld n_rows=%lld src=%zu dst=%zu "
                               "off=%zu data=%p buffer=%p\n", __func__, ggml_get_name(cur),
                               tp_sh->axis, (long long) tp_sh->n_expert,
                               (long long) tp_sh->n_rows, tp_sh->src_expert_bytes,
                               tp_sh->dst_expert_bytes, tp_sh->local_off_bytes,
                               (void *) cur->data, (void *) cur->buffer);
            }
            ++tp_nff_seen;
            for (const auto & mp : mappings) {
                const uint8_t * mbase = (const uint8_t *) mp->addr();
                const uint8_t * tdata = (const uint8_t *) cur->data;
                if (tdata != nullptr && tdata >= mbase && tdata < mbase + mp->size()) {
                    throw std::runtime_error(format(
                        "TP nff shard: tensor '%s' lives in the mmap; this arm needs load mode "
                        "NONE (run with --load-mode none)", ggml_get_name(cur)));
                }
            }
            if (cur->data != nullptr) {
                const auto & tp_file = files.at(weight->idx);
                std::vector<uint8_t> tp_src(tp_sh->src_expert_bytes);
                std::vector<uint8_t> tp_dst(tp_sh->dst_expert_bytes);
                for (int64_t tp_e = 0; tp_e < tp_sh->n_expert; ++tp_e) {
                    const size_t tp_base = weight->offs + (size_t) tp_e * tp_sh->src_expert_bytes;
                    if (tp_sh->axis == 1) {
                        tp_file->seek(tp_base + tp_sh->local_off_bytes, SEEK_SET);
                        tp_file->read_raw(tp_dst.data(), tp_sh->dst_expert_bytes);
                    } else {
                        tp_file->seek(tp_base, SEEK_SET);
                        tp_file->read_raw(tp_src.data(), tp_sh->src_expert_bytes);
                        for (int64_t tp_r2 = 0; tp_r2 < tp_sh->n_rows; ++tp_r2) {
                            std::memcpy(tp_dst.data() + (size_t) tp_r2 * tp_sh->row_bytes_dst,
                                   tp_src.data() + (size_t) tp_r2 * tp_sh->row_bytes_src
                                                 + tp_sh->local_off_bytes,
                                   tp_sh->row_bytes_dst);
                        }
                    }
                    ggml_backend_tensor_set(cur, tp_dst.data(),
                                            (size_t) tp_e * tp_sh->dst_expert_bytes,
                                            tp_sh->dst_expert_bytes);
                }
            }
            size_done += ggml_nbytes(cur);
            continue;
        }
'''

V8_RANGES_OLD = """        size_t tp_range_off = 0;
        if (const tp_shard * tp_sh = tp_shard_find(ggml_get_name(tensor))) {
            tp_range_off = tp_sh->byte_off;
        }
        own_ranges.push_back({ weight->offs + tp_range_off,
                               weight->offs + tp_range_off + ggml_nbytes(tensor) });
"""
V8_RANGES_NEW = """        const tp_shard * tp_sh = tp_shard_find(ggml_get_name(tensor));
        if (tp_sh != nullptr && tp_sh->axis != 0) {
            // E3 R4 v8: an assembled n_ff half is not backed by the file at any
            // single range, so it contributes no mapped region at all.
            continue;
        }
        size_t tp_range_off = tp_sh != nullptr ? tp_sh->byte_off : 0;
        own_ranges.push_back({ weight->offs + tp_range_off,
                               weight->offs + tp_range_off + ggml_nbytes(tensor) });
"""


def patch_v8_h(text: str) -> str:
    """llama.h: the wider memstat plus the two new shard queries."""
    # The v8 replacement text carries no marker comment (it is a declaration block),
    # so `MARK_V8 in text` is not true on an already-patched header and a second
    # `apply` used to die with "matched 0 times". Round 36 hit that: the header was
    # patched by round 35, the applier was the same, and only an added v9 step made
    # anyone re-run it. Detect the new signature instead — it is unique to v8.
    if MARK_V8 in text or "llama_tp_shard_note_ffn" in text:
        return text
    if text.count(V8_H_OLD) != 1:
        raise SystemExit("llama.h: v8 memstat declaration matched %d times"
                         % text.count(V8_H_OLD))
    return text.replace(V8_H_OLD, V8_H_NEW, 1)


def patch_v8_loader_h(text: str) -> str:
    if MARK_V8 in text:
        return text
    if text.count(V8_LH_OLD) != 1:
        raise SystemExit("llama-model-loader.h: v8 tp_shard anchor matched %d times"
                         % text.count(V8_LH_OLD))
    return text.replace(V8_LH_OLD, V8_LH_NEW, 1)


def patch_v8_loader_cpp(text: str) -> str:
    if MARK_V8 in text:
        return text
    if text.count(V8_KIND_TAIL) != 1:
        raise SystemExit("llama-model-loader.cpp: v8 kind anchor matched %d times"
                         % text.count(V8_KIND_TAIL))
    text = text.replace(V8_KIND_TAIL, V8_KIND_TAIL_NEW, 1)
    for old, new, what in ((V8_CREATE_OLD, V8_CREATE_NEW, "create branch"),
                           (V8_CREATE_TAIL_OLD, V8_CREATE_TAIL_NEW, "create tail"),
                           (V8_META_OLD, V8_META_NEW, "tensor meta"),
                           (V8_NOTE_OLD, V8_NOTE_NEW, "read loop"),
                           (V8_RANGES_OLD, V8_RANGES_NEW, "mapping ranges")):
        if text.count(old) != 1:
            raise SystemExit("llama-model-loader.cpp: v8 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


H_V6 = """
    // E3 R4 v6: expert-dim sharding. Configure this BEFORE the model is loaded —
    // the loader decides, per tensor name, whether to create the full matrix or
    // only this rank's half, and it cannot revisit that afterwards.
    //
    // The point is resident memory, not arithmetic: `up_exps`/`gate_exps`/
    // `down_exps` of every MoE layer are loaded half-size, and the graph routes
    // the other rank's experts into an exact zero contribution. Byte counts and
    // tensor counts are exported so a run can report what it actually read
    // instead of claiming it.
    LLAMA_API void llama_tp_shard_configure(int world, int rank, int shard_experts);
    LLAMA_API int  llama_tp_shard_active(int * world, int * rank);
    LLAMA_API void llama_tp_shard_note(uint64_t bytes_loaded, uint64_t n_expert, uint64_t n_local);
    LLAMA_API void llama_tp_memstat(uint64_t * weights_bytes_loaded, uint64_t * shard_tensors,
                                    uint64_t * n_expert, uint64_t * n_local);
"""

GC_V6 = r'''// ─── E3 R4 v6: expert-dim sharding state ────────────────────────────────────
// Unlike the v2-v5 hook this is not a graph-time option: it has to be known
// before llama_model_load_from_file(), because the loader creates the expert
// tensors half-size. Everything here is process-global for the same reason the
// counters are — one model, one rank, one process.
struct llama_tp_shard_state {
    int      on      = 0;   // 0 = off (default): every rank loads every expert
    int      world   = 1;
    int      rank    = 0;
    int64_t  n_expert = 0;  // global expert count, learned from the file
    int64_t  n_local  = 0;  // experts this rank holds
    uint64_t bytes_loaded = 0;
    uint64_t tensors = 0;
};

static llama_tp_shard_state g_tp_shard;

void llama_tp_shard_configure(int world, int rank, int shard_experts) {
    g_tp_shard.on    = shard_experts;
    g_tp_shard.world = world;
    g_tp_shard.rank  = rank;
    g_tp_shard.n_expert     = 0;
    g_tp_shard.n_local      = 0;
    g_tp_shard.bytes_loaded = 0;
    g_tp_shard.tensors      = 0;
    LLAMA_LOG_INFO("%s: expert shard on=%d world=%d rank=%d\n",
                   __func__, shard_experts, world, rank);
}

int llama_tp_shard_active(int * world, int * rank) {
    if (g_tp_shard.on == 0 || g_tp_shard.world <= 1) {
        return 0;
    }
    if (world != nullptr) { *world = g_tp_shard.world; }
    if (rank  != nullptr) { *rank  = g_tp_shard.rank;  }
    return 1;
}

// Called once per sharded tensor, from the loader, after the bytes are read.
void llama_tp_shard_note(uint64_t bytes_loaded, uint64_t n_expert, uint64_t n_local) {
    g_tp_shard.bytes_loaded += bytes_loaded;
    ++g_tp_shard.tensors;
    if (n_expert > 0) { g_tp_shard.n_expert = (int64_t) n_expert; }
    if (n_local  > 0) { g_tp_shard.n_local  = (int64_t) n_local;  }
}

void llama_tp_memstat(uint64_t * weights_bytes_loaded, uint64_t * shard_tensors,
                      uint64_t * n_expert, uint64_t * n_local) {
    if (weights_bytes_loaded != nullptr) { *weights_bytes_loaded = g_tp_shard.bytes_loaded; }
    if (shard_tensors       != nullptr) { *shard_tensors       = g_tp_shard.tensors; }
    if (n_expert            != nullptr) { *n_expert            = (uint64_t) g_tp_shard.n_expert; }
    if (n_local             != nullptr) { *n_local             = (uint64_t) g_tp_shard.n_local; }
}

// Routing mask state: `base` is this rank's first expert id in the global
// numbering, `n_local` how many it owns. One heap object per (layer, graph build)
// because the id strings of a graph must stay alive as long as it can execute.
struct llama_tp_shard_mask {
    int32_t base    = 0;
    int32_t n_local = 0;
};

static std::vector<std::unique_ptr<llama_tp_shard_mask>> g_tp_masks;
static uint64_t g_tp_esh_layers = 0;

// ids -> local ids. A foreign expert is redirected to local 0; its weight is
// zeroed by the second op, so which local expert it names cannot matter.
static void llama_tp_shard_ids_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
                                  int ith, int nth, void * ud) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    const int32_t * in  = static_cast<const int32_t *>(a->data);
    int32_t       * out = static_cast<int32_t *>(dst->data);
    const size_t n = (size_t) ggml_nelements(a);
    for (size_t i = 0; i < n; ++i) {
        const int32_t id = in[i];
        out[i] = (id >= m->base && id < m->base + m->n_local) ? (id - m->base) : 0;
    }
}

// ids -> 1 when this rank owns the expert, else 0. I32 output because
// ggml_map_custom1 gives the output the input's type; the graph casts to f32 and
// multiplies it into the router weights.
static void llama_tp_shard_inrange_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
                                      int ith, int nth, void * ud) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    const int32_t * in  = static_cast<const int32_t *>(a->data);
    int32_t       * out = static_cast<int32_t *>(dst->data);
    const size_t n = (size_t) ggml_nelements(a);
    for (size_t i = 0; i < n; ++i) {
        out[i] = (in[i] >= m->base && in[i] < m->base + m->n_local) ? 1 : 0;
    }
}

'''

MOE_V6 = r'''    // ─── E3 R4 v6: route into this rank's half of the experts ────────────────
    // The three expert weight tensors were loaded half-size (see
    // llama-model-loader.cpp), so the ids the GEMMs see must be *local* ids and a
    // foreign expert's weight must be exactly 0.0f: otherwise the lookup either
    // reads out of the local range or counts an expert twice.
    //
    // Cost: two CPU-hosted custom ops per MoE layer on [n_expert_used, n_tokens]
    // ints — 128 elements for a one-token decode. They run in the CPU part of the
    // graph, where the collective already runs, so a GPU backend pays the same
    // kind of small D2H/H2D it already pays for the collective.
    //
    // Not bit-exact against the single machine, and for the same reason v4 is
    // not: each rank sums only its own slots and the ranks' partials are added
    // afterwards, so the order of the per-slot additions differs (round 22
    // measured that class of re-association at 4.4e-09..4.8e-07 relative).
    bool tp_esh = false;
    if (g_tp.world > 1 && g_tp.fn != nullptr && g_tp_shard.on > 0 &&
        g_tp_shard.n_expert > 0 && g_tp_shard.n_local > 0 &&
        up_exps != nullptr && gate_exps != nullptr && down_exps != nullptr &&
        gate_up_exps == nullptr && up_exps_b == nullptr && gate_exps_b == nullptr &&
        down_exps_b == nullptr && moe_cache == nullptr && !cparams.moe_random_routing &&
        !weight_before_ffn) {
        if (n_expert == g_tp_shard.n_expert &&
            up_exps->ne[2] == g_tp_shard.n_local &&
            gate_exps->ne[2] == g_tp_shard.n_local &&
            down_exps->ne[2] == g_tp_shard.n_local) {
            g_tp_masks.emplace_back(new llama_tp_shard_mask());
            llama_tp_shard_mask * tp_m = g_tp_masks.back().get();
            tp_m->base    = (int32_t) (g_tp_shard.rank * g_tp_shard.n_local);
            tp_m->n_local = (int32_t) g_tp_shard.n_local;
            ggml_tensor * tp_ids = ggml_map_custom1(ctx0, selected_experts,
                                                    llama_tp_shard_ids_cb, 1, tp_m);
            ggml_tensor * tp_own = ggml_map_custom1(ctx0, selected_experts,
                                                    llama_tp_shard_inrange_cb, 1, tp_m);
            tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
            tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            selected_experts = tp_ids;
            weights = ggml_mul(ctx0, weights, tp_own);
            cb(weights, "ffn_moe_weights_sharded", il);
            ggml_build_forward_expand(gf, weights);
            tp_esh = true;
            ++g_tp_esh_layers;
        } else {
            LLAMA_LOG_WARN("%s: blk %d: expert shard shape mismatch: n_expert=%lld local=%lld "
                           "up=%lld gate=%lld down=%lld — layer left whole\n",
                           __func__, il, (long long) n_expert, (long long) g_tp_shard.n_local,
                           (long long) up_exps->ne[2], (long long) gate_exps->ne[2],
                           (long long) down_exps->ne[2]);
        }
    }

'''

LOADER_H_V6 = r'''    // E3 R4 v6: expert-dim sharding. The three per-expert weight tensors are the
    // only ones created half-size, and only when llama_tp_shard_configure() said
    // so before the load. The expert axis is GGML's outermost one, so "this
    // rank's half" is a contiguous byte range of the file tensor: no strided
    // reads, no per-expert loop, and the other half's pages are never faulted in.
    struct tp_shard {
        int64_t n_expert = 0;
        int64_t n_local  = 0;
        size_t  byte_off = 0;
    };
    std::unordered_map<std::string, tp_shard> tp_shards;
    const tp_shard * tp_shard_find(const std::string & name) const;
'''

LOADER_CPP_MEMBERS = r'''// E3 R4 v6: the sharding decision is made from the tensor's own name and the
// file's shape, so no model-architecture code (llama-model.cpp) has to know that
// TP exists. Three suffixes, because those are the three per-expert matrices a
// MoE layer has; a merged `ffn_gate_up_exps` is deliberately not sharded (the
// loader cannot split one file range into two differently-ordered halves).
const llama_model_loader::tp_shard * llama_model_loader::tp_shard_find(const std::string & name) const {
    const auto it = tp_shards.find(name);
    return it == tp_shards.end() ? nullptr : &it->second;
}

static bool tp_is_expert_weight(const std::string & name) {
    static const char * suffixes[] = { ".ffn_up_exps.weight", ".ffn_gate_exps.weight",
                                       ".ffn_down_exps.weight" };
    for (const char * s : suffixes) {
        const size_t n = std::strlen(s);
        if (name.size() > n && name.compare(name.size() - n, n, s) == 0) {
            return true;
        }
    }
    return false;
}

'''

LOADER_CPP_CREATE = r'''    // E3 R4 v6: expert-dim sharding. Registered lazily on the first sight of an
    // expert weight name; every other tensor takes the untouched path below.
    if (tp_shard_find(tn.str()) == nullptr && tp_is_expert_weight(tn.str())) {
        int tp_w = 0;
        int tp_r = 0;
        if (llama_tp_shard_active(&tp_w, &tp_r)) {
            const struct ggml_tensor * tp_full = get_tensor_meta(tn.str().c_str());
            const size_t  tp_nbytes = tp_full == nullptr ? 0 : ggml_nbytes(tp_full);
            const int64_t tp_nexp   = tp_full == nullptr ? 0 : tp_full->ne[2];
            if (tp_nbytes > 0 && tp_nexp > 1 && tp_nexp % tp_w == 0 &&
                tp_r >= 0 && tp_r < tp_w && tp_nbytes % (size_t) tp_w == 0) {
                tp_shard tp_sh;
                tp_sh.n_expert = tp_nexp;
                tp_sh.n_local  = tp_nexp / tp_w;
                tp_sh.byte_off = (size_t) tp_r * (tp_nbytes / (size_t) tp_w);
                tp_shards.emplace(tn.str(), tp_sh);
                LLAMA_LOG_INFO("%s: TP shard %s: experts [%lld,%lld) of %lld, reading %zu of %zu bytes\n",
                               __func__, tn.str().c_str(),
                               (long long) (tp_r * tp_sh.n_local),
                               (long long) ((tp_r + 1) * tp_sh.n_local), (long long) tp_nexp,
                               tp_nbytes / (size_t) tp_w, tp_nbytes);
            } else {
                LLAMA_LOG_WARN("%s: TP shard wants %s but cannot (%lld experts, %zu bytes, world %d)\n",
                               __func__, tn.str().c_str(), (long long) tp_nexp, tp_nbytes, tp_w);
            }
        }
    }
    if (const tp_shard * tp_sh = tp_shard_find(tn.str())) {
        const struct ggml_tensor * tp_full = get_tensor_meta(tn.str().c_str());
        if (tp_full == nullptr) {
            throw std::runtime_error(format("missing tensor '%s'", tn.str().c_str()));
        }
        ggml_tensor tp_meta = *tp_full;
        // Only the expert axis. It is the last one, so nb[0], nb[1] and nb[2] are
        // unchanged and the tensor stays a plain contiguous block — which is what
        // makes "this rank's half" a single byte range in the file.
        tp_meta.ne[2] = tp_sh->n_local;
        ggml_set_name(&tp_meta, tn.str().c_str());
        ggml_backend_buffer_type_t tp_buft = buft_for_tensor(&tp_meta);
        if (tp_buft == nullptr) {
            return nullptr;
        }
        ggml_context * tp_ctx = ctx_for_buft(tp_buft);
        ggml_tensor * tp_tensor = ggml_dup_tensor(tp_ctx, &tp_meta);
        ggml_set_name(tp_tensor, tn.str().c_str());
        ++n_created;
        return tp_tensor;
    }

'''

LOADER_CPP_READ = r'''        // E3 R4 v6: a sharded expert tensor reads its own contiguous half of the
        // file range and nothing else — the other half's pages are never touched,
        // so they are never resident. Counted here, where the bytes are read, not
        // computed from the model's sizes afterwards.
        size_t tp_off = 0;
        if (const tp_shard * tp_sh = tp_shard_find(ggml_get_name(cur))) {
            tp_off = tp_sh->byte_off;
            llama_tp_shard_note(ggml_nbytes(cur), (uint64_t) tp_sh->n_expert,
                                (uint64_t) tp_sh->n_local);
        }
'''

LOADER_CPP_RANGES = r'''        // E3 R4 v6: a sharded tensor is backed by its own half of the file range.
        size_t tp_range_off = 0;
        if (const tp_shard * tp_sh = tp_shard_find(ggml_get_name(tensor))) {
            tp_range_off = tp_sh->byte_off;
        }
        own_ranges.push_back({ weight->offs + tp_range_off,
                               weight->offs + tp_range_off + ggml_nbytes(tensor) });
'''


def patch_v6_loader_h(text: str) -> str:
    if MARK_V6 in text:
        return text
    anchor = "    // release a weight's mmap pages\n"
    if text.count(anchor) != 1:
        raise SystemExit("llama-model-loader.h: unmap_weight anchor matched %d times, "
                         "refusing to guess" % text.count(anchor))
    return text.replace(anchor, LOADER_H_V6 + anchor, 1)


def patch_v6_loader_cpp(text: str) -> str:
    if MARK_V6 in text:
        return text
    anchor_members = "struct ggml_tensor * llama_model_loader::create_tensor(\n"
    if text.count(anchor_members) != 1:
        raise SystemExit("llama-model-loader.cpp: create_tensor definition matched %d times"
                         % text.count(anchor_members))
    text = text.replace(anchor_members, LOADER_CPP_MEMBERS + anchor_members, 1)

    anchor_cur = ("    const struct ggml_tensor * cur = check_tensor_dims(tn.str(), ne, "
                  "!(flags & TENSOR_NOT_REQUIRED), flags & TENSOR_ALLOW_RESHAPE);\n")
    if text.count(anchor_cur) != 1:
        raise SystemExit("llama-model-loader.cpp: check_tensor_dims anchor matched %d times"
                         % text.count(anchor_cur))
    text = text.replace(anchor_cur, LOADER_CPP_CREATE + anchor_cur, 1)

    anchor_weight = ("        const auto * weight = get_weight(ggml_get_name(cur));\n"
                     "        if (weight == nullptr) {\n"
                     "            // this can happen with split experts models\n"
                     "            continue;\n"
                     "        }\n")
    if text.count(anchor_weight) != 1:
        raise SystemExit("llama-model-loader.cpp: get_weight anchor matched %d times"
                         % text.count(anchor_weight))
    text = text.replace(anchor_weight, anchor_weight + LOADER_CPP_READ, 1)

    # every place that turns "the tensor's file offset" into a read offset
    for old, new in (
        ("            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs;",
         "            uint8_t * data = (uint8_t *) mapping->addr() + weight->offs + tp_off;"),
        ("                file->seek(weight->offs, SEEK_SET);",
         "                file->seek(weight->offs + tp_off, SEEK_SET);"),
        ("                    size_t offset = weight->offs;",
         "                    size_t offset = weight->offs + tp_off;"),
        ("                    const size_t aligned_offset = weight->offs & ~(align - 1);",
         "                    const size_t aligned_offset = (weight->offs + tp_off) & ~(align - 1);"),
        ("                    const size_t pad            = weight->offs - aligned_offset;",
         "                    const size_t pad            = (weight->offs + tp_off) - aligned_offset;"),
    ):
        if text.count(old) != 1:
            raise SystemExit("llama-model-loader.cpp: read offset anchor matched %d times: %s"
                             % (text.count(old), old.strip()))
        text = text.replace(old, new, 1)

    anchor_ranges = ("        own_ranges.push_back({ weight->offs, weight->offs + ggml_nbytes(tensor) });\n")
    if text.count(anchor_ranges) != 1:
        raise SystemExit("llama-model-loader.cpp: mapping range anchor matched %d times"
                         % text.count(anchor_ranges))
    text = text.replace(anchor_ranges, LOADER_CPP_RANGES, 1)
    return text


def patch_v6_gc(text: str) -> str:
    """Shard state + routing mask, on top of the v5 text."""
    if MARK_V6 in text:
        return text
    anchor_state = "static uint64_t g_tp_moe_nocomm   = 0;\n"
    if text.count(anchor_state) != 1:
        raise SystemExit("llama-graph.cpp: v6 state anchor matched %d times"
                         % text.count(anchor_state))
    text = text.replace(anchor_state, anchor_state + "\n" + GC_V6, 1)
    anchor_moe = MOE_ANCHOR_V6
    if text.count(anchor_moe) != 1:
        raise SystemExit("llama-graph.cpp: v6 moe anchor matched %d times"
                         % text.count(anchor_moe))
    text = text.replace(anchor_moe, MOE_V6 + anchor_moe, 1)
    # the collective after the slot sum now also completes an expert-dim split
    old = "    if (tp_moe) {\n        if (g_tp.no_comm) {\n"
    if text.count(old) != 1:
        raise SystemExit("llama-graph.cpp: v6 moe_out anchor matched %d times" % text.count(old))
    text = text.replace(old, "    if (tp_moe || tp_esh) {  // E3 R4 v6\n        if (g_tp.no_comm) {\n", 1)
    return text


def read(p: str) -> str:
    with open(p, "r", encoding="utf-8") as fh:
        return fh.read()


def write(p: str, text: str) -> None:
    with open(p, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def patch_h(text: str) -> str:
    if MARK_V6 in text and MARK_MOE_ARG in text and MARK_HDR in text:
        return text
    if MARK_MOE_ARG in text and MARK_HDR in text:
        # v5 header in place, v6 declarations missing: append them after the stats
        # declaration, which is the last block the v5 insert added.
        anchor_stats = ("    LLAMA_API void llama_tp_stats(uint64_t * sliced, uint64_t * skipped,\n"
                        "                                  uint64_t * moe_sliced, uint64_t * moe_skipped);\n")
        if text.count(anchor_stats) != 1:
            raise SystemExit("llama.h: v5 stats declaration matched %d times"
                             % text.count(anchor_stats))
        return text.replace(anchor_stats, anchor_stats + H_V6, 1)
    if MARK_HDR in text:
        raise SystemExit("llama.h already carries an older hook (no moe argument); "
                         "run `revert` first, then apply")
    if text.count(ANCHOR_H) != 1:
        raise SystemExit("llama.h: anchor matched %d times, refusing to guess"
                         % text.count(ANCHOR_H))
    return text.replace(ANCHOR_H, ANCHOR_H + H_INSERT + H_V6, 1)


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


# ── v9 (round 36): milestones on the context-creation path ──────────────────
# v8's crash is a null *call* (the runner's SIGSEGV handler reads RIP out of the
# interrupted context and RIP is 0), and it lands after `llama_model_load_from_file`
# returned — i.e. somewhere inside `llama_init_from_model`, which builds a reserve
# graph before the runner ever sets up its own hook. Neither end has a debugger, so
# the cheapest way to name the frame is to print one line at each step of that path
# and read which line never appears. WARN level on purpose: INFO needs --verbose and
# a run that dies has no verbose log.
MARK_V9 = "CTXSTAGE "

V9_STAGES = (
    # (old, new, what) — every anchor must match exactly once
    ('    LLAMA_LOG_INFO("%s: constructing llama_context\\n", __func__);\n',
     '    LLAMA_LOG_WARN("CTXSTAGE ctor_begin\\n");\n'
     '    LLAMA_LOG_INFO("%s: constructing llama_context\\n", __func__);\n',
     "ctor begin"),
    ("    sched_need_reserve = false;\n",
     '    LLAMA_LOG_WARN("CTXSTAGE graph_init_begin\\n");\n'
     "    sched_need_reserve = false;\n",
     "graph_init begin"),
    ("    resolve_fused_ops(mctx.get(), n_seqs);\n",
     '    LLAMA_LOG_WARN("CTXSTAGE fused_ops_begin\\n");\n'
     "    resolve_fused_ops(mctx.get(), n_seqs);\n"
     '    LLAMA_LOG_WARN("CTXSTAGE fused_ops_ok\\n");\n',
     "fused ops"),
    ('    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, '
     'n_outputs = %4u\\n", __func__, n_tokens, n_seqs, n_outputs);\n    GGML_ASSERT(n_outputs >= 1);\n',
     '    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, '
     'n_outputs = %4u\\n", __func__, n_tokens, n_seqs, n_outputs);\n    GGML_ASSERT(n_outputs >= 1);\n'
     '    LLAMA_LOG_WARN("CTXSTAGE graph_reserve n_tokens=%u n_seqs=%u n_outputs=%u\\n",\n'
     "                   n_tokens, n_seqs, n_outputs);\n",
     "graph_reserve enter"),
    ("    const auto gparams = graph_params(res, ubatch, mctx, "
     "ctx_type_to_graph_type(cparams.ctx_type));\n\n    res->reset();\n\n"
     "    auto * gf = model.build_graph(gparams);\n",
     "    const auto gparams = graph_params(res, ubatch, mctx, "
     "ctx_type_to_graph_type(cparams.ctx_type));\n\n    res->reset();\n\n"
     "    auto * gf = model.build_graph(gparams);\n"
     '    LLAMA_LOG_WARN("CTXSTAGE build_graph_ok gf=%p nodes=%d\\n", (void *) gf,\n'
     "                   gf != nullptr ? ggml_graph_n_nodes(gf) : -1);\n",
     "build_graph"),
    ("    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {\n",
     '    LLAMA_LOG_WARN("CTXSTAGE sched_reserve_begin split_only=%d\\n", (int) split_only);\n'
     "    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {\n",
     "sched reserve"),
    ('        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\\n", __func__);\n'
     "        return nullptr;\n    }\n\n    return gf;\n",
     '        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\\n", __func__);\n'
     "        return nullptr;\n    }\n"
     '    LLAMA_LOG_WARN("CTXSTAGE graph_reserve_ok\\n");\n'
     "\n    return gf;\n",
     "graph_reserve return"),
)


def patch_v9_stages(text: str) -> str:
    """llama-context.cpp: one WARN per step of the context-creation path."""
    if MARK_V9 in text:
        return text
    for old, new, what in V9_STAGES:
        if text.count(old) != 1:
            raise SystemExit("llama-context.cpp: v9 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


# ── v10 (round 36): inside the graph build ──────────────────────────────────
# v9 showed the fault is inside `model.build_graph()` during the fused-op probe
# (graph_reserve printed, build_graph_ok did not). One more level: a mark after the
# arch graph, after pooling/logits/outputs, and one at the head of the MoE FFN with
# the three expert tensors' shapes — those shapes are what the n_ff shard changed,
# so a mark per layer says whether the graph dies before or inside the MoE block.
MARK_V10 = "CTXSTAGE2 "

V10_MODEL = (
    ("    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);\n",
     "    std::unique_ptr<llm_graph_context> llm = build_arch_graph(params);\n"
     '    LLAMA_LOG_WARN("CTXSTAGE2 arch_graph_ok\\n");\n',
     "arch graph"),
    ("    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);\n",
     "    llm->build_pooling(cls, cls_b, cls_out, cls_out_b, cls_norm);\n"
     '    LLAMA_LOG_WARN("CTXSTAGE2 pooling_ok\\n");\n',
     "pooling"),
    ("    llm->build_logits();\n",
     "    llm->build_logits();\n"
     '    LLAMA_LOG_WARN("CTXSTAGE2 logits_ok\\n");\n',
     "logits"),
    ("    llm->res->set_outputs(params);\n",
     "    llm->res->set_outputs(params);\n"
     '    LLAMA_LOG_WARN("CTXSTAGE2 outputs_ok\\n");\n',
     "outputs"),
)

V10_GC = (
    ("    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; "
     "// for llama4, we apply the sigmoid-ed weights before the FFN\n",
     '    LLAMA_LOG_WARN("CTXSTAGE2 moe_ffn il=%d n_tokens=%lld used=%lld "'
     "                   \"up=[%lld,%lld,%lld] gate=[%lld,%lld,%lld] down=[%lld,%lld,%lld]\\n\",\n"
     "                   il, (long long) n_tokens, (long long) n_expert_used,\n"
     "                   up_exps ? (long long) up_exps->ne[0] : -1,\n"
     "                   up_exps ? (long long) up_exps->ne[1] : -1,\n"
     "                   up_exps ? (long long) up_exps->ne[2] : -1,\n"
     "                   gate_exps ? (long long) gate_exps->ne[0] : -1,\n"
     "                   gate_exps ? (long long) gate_exps->ne[1] : -1,\n"
     "                   gate_exps ? (long long) gate_exps->ne[2] : -1,\n"
     "                   down_exps ? (long long) down_exps->ne[0] : -1,\n"
     "                   down_exps ? (long long) down_exps->ne[1] : -1,\n"
     "                   down_exps ? (long long) down_exps->ne[2] : -1);\n"
     "    const bool weight_before_ffn = arch == LLM_ARCH_LLAMA4; "
     "// for llama4, we apply the sigmoid-ed weights before the FFN\n",
     "moe ffn head"),
)


# ── v11 (round 36): the load-time half must not arm the collective hook ─────
# The fix itself: a tree patched by v8 has the unguarded `tp_pre`. V8_MOE above
# writes the guarded line for a fresh apply; this rewrites it in a tree that
# already carries v8. Kept separate so `check` can say which of the two a tree has.
MARK_V11 = "E3 R36 tp_pre"
V11_PRE_OLD = "    const bool tp_pre = g_tp_shard.axis == 2;\n"
V11_PRE_NEW = ("    const bool tp_pre = g_tp_shard.axis == 2 && g_tp.world > 1 && "
               "g_tp.fn != nullptr;  // " + MARK_V11 + "\n")
# A from-scratch apply never sees V11_PRE_OLD: V8_MOE above already writes the guarded
# line (it was written post-v11, round 32 onward), so the tree arrives at v11 carrying
# v11's own fix without v11's marker. Round 50 found this the first time the chain was
# replayed on a pristine tree since round 32 — every round 33-49 applied on top of a
# deployed tree, so the from-scratch entry point was never exercised and had been broken
# for 14 rounds. The repair is one marker, not a rewrite: v18 anchors on the marker
# (V18_TPPRE_OLD), so normalising v8's line here is what keeps the rest of the chain
# applicable. Nothing about the *graph* changes; only the bookkeeping that lets a clean
# tree report where it is.
V11_PRE_V8 = ("    const bool tp_pre = g_tp_shard.axis == 2 && g_tp.world > 1 && "
              "g_tp.fn != nullptr;\n")


def patch_v11_gc(text: str) -> str:
    if MARK_V11 in text:
        return text
    if text.count(V11_PRE_OLD) == 1:
        return text.replace(V11_PRE_OLD, V11_PRE_NEW, 1)
    if text.count(V11_PRE_V8) == 1:
        # from-scratch: v8 already wrote the guard; add the marker v11 would have added.
        return text.replace(V11_PRE_V8, V11_PRE_NEW, 1)
    raise SystemExit("llama-graph.cpp: v11 tp_pre anchor matched %d times "
                     "(unguarded %d, v8-guarded %d)"
                     % (text.count(V11_PRE_OLD), text.count(V11_PRE_OLD),
                        text.count(V11_PRE_V8)))


def patch_v10_model(text: str) -> str:
    if MARK_V10 in text:
        return text
    for old, new, what in V10_MODEL:
        if text.count(old) != 1:
            raise SystemExit("llama-model.cpp: v10 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


def patch_v10_gc(text: str) -> str:
    if MARK_V10 in text:
        return text
    for old, new, what in V10_GC:
        if text.count(old) != 1:
            raise SystemExit("llama-graph.cpp: v10 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


# ── v12 (round 37): how much of the file this rank actually took ────────────
# The instrument the memory story was missing. `weights_bytes_loaded` (v6) is
# bumped inside the shard read, so it counts shard savings and nothing else:
# `moeshard` (32 of 64 experts) and `nff` (half of every expert's n_ff) both
# report 1,950,351,360 B while holding different things, and neither number says
# what fraction of the 4,213,511,776 B file stayed in this process. Counting every
# file-backed tensor the loader materialises answers that directly, and it works
# for mmap/direct/none alike because it counts the tensor, not the copy.
#
# It is deliberately a second counter rather than a redefinition of the first: the
# difference of the two is the shard's share, and both are printed on the same
# line so neither can be quoted without the other.
MARK_V12 = "E3 R4 v12"

V12_STATE_OLD = "    uint64_t ffn_total = 0;  // E3 R4 v8: n_ff in the file\n"
V12_STATE_NEW = (V12_STATE_OLD +
                 "    uint64_t bytes_all = 0;  // E3 R4 v12: every file-backed tensor\n")

V12_API_ANCHOR = """void llama_tp_shard_note_ffn(uint64_t n_ff_local, uint64_t n_ff_total) {
    g_tp_shard.ffn_local = n_ff_local;
    g_tp_shard.ffn_total = n_ff_total;
}
"""
V12_API_ADD = """
// E3 R4 v12: the size of this rank's model, counted once per tensor the loader
// materialises (mapped or read, whole or sharded). Two things VmRSS cannot do on
// the GPU backend: the weights are in device memory, and page-faulted file pages
// are not attributable to a process that only read them once.
void llama_tp_weights_count(uint64_t nbytes) {
    g_tp_shard.bytes_all += nbytes;
}

uint64_t llama_tp_weights_all(void) {
    return g_tp_shard.bytes_all;
}
"""

V12_H_OLD = """    LLAMA_API int  llama_tp_shard_mode(void);
    LLAMA_API void llama_tp_shard_note_ffn(uint64_t n_ff_local, uint64_t n_ff_total);
"""
V12_H_NEW = (V12_H_OLD +
             """    // E3 R4 v12: total weight bytes this rank holds, next to the shard-only
    // counter above. Read the two together: the gap is what the shard saved.
    LLAMA_API void     llama_tp_weights_count(uint64_t nbytes);
    LLAMA_API uint64_t llama_tp_weights_all(void);
""")

V12_LOADER_OLD = "        // E3 R4 v6: a sharded expert tensor reads its own contiguous half of the\n"
V12_LOADER_NEW = """        // E3 R4 v12: this tensor's bytes, counted for every tensor the model owns —
        // the shard-only counter below only sees the ones sharding touched. One add
        // per tensor per load; nothing per token.
        llama_tp_weights_count((uint64_t) ggml_nbytes(cur));
""" + V12_LOADER_OLD


def patch_v12_gc(text: str) -> str:
    """llama-graph.cpp: the total-bytes counter and its two entry points."""
    if MARK_V12 in text:
        return text
    for old, new, what in ((V12_STATE_OLD, V12_STATE_NEW, "shard state"),):
        if text.count(old) != 1:
            raise SystemExit("llama-graph.cpp: v12 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    if text.count(V12_API_ANCHOR) != 1:
        raise SystemExit("llama-graph.cpp: v12 api anchor matched %d times"
                         % text.count(V12_API_ANCHOR))
    return text.replace(V12_API_ANCHOR, V12_API_ANCHOR + V12_API_ADD, 1)


def patch_v12_h(text: str) -> str:
    """llama.h: the two declarations (checked by symbol, the block has no mark)."""
    if "llama_tp_weights_all" in text:
        return text
    if text.count(V12_H_OLD) != 1:
        raise SystemExit("llama.h: v12 declaration anchor matched %d times"
                         % text.count(V12_H_OLD))
    return text.replace(V12_H_OLD, V12_H_NEW, 1)


def patch_v12_loader_cpp(text: str) -> str:
    if "llama_tp_weights_count" in text:
        return text
    if text.count(V12_LOADER_OLD) != 1:
        raise SystemExit("llama-model-loader.cpp: v12 read-loop anchor matched %d times"
                         % text.count(V12_LOADER_OLD))
    return text.replace(V12_LOADER_OLD, V12_LOADER_NEW, 1)


# ── v13 (round 38): the plan's half of the ledger, and a gate on the milestones ─
# Two things the round-37 binary could not answer.
#
# (a) The ledger only had the observed side: bytes_all (v12, every tensor the loader
#     materialised) and bytes_sharded (v6, bumped inside the shard read). "This rank
#     holds 2.26 of 4.21 GB" was derived by subtracting two counters with different
#     definitions, and the sentence R4 needs — how much of the 4.21 GB is a half and
#     how much is duplicated — had no number at all. The plan knows both: at
#     create_tensor it has the whole tensor's bytes and the reduced ne[] it is about
#     to allocate. One call per sharded tensor, at plan time, on the loader's side.
#
# (b) v9/v10's milestones print ~700 lines per leg and were compiled in
#     unconditionally, i.e. paid for on every timed arm. They exist to name a crash
#     frame. Behind E3_CTXSTAGE now: same call sites, one environment read each.
MARK_V13 = "E3 R38"

V13_IMPL_OLD = "#define LLAMA_LOG_CONT(...)  llama_log_internal(GGML_LOG_LEVEL_CONT , __VA_ARGS__)\n"
V13_IMPL_NEW = V13_IMPL_OLD + """
// E3 R38: one switch for the v9/v10 milestones. They are crash-frame probes, not
// measurements, and they print hundreds of lines per leg; off unless asked.
#define E3_STAGE(...) do { if (std::getenv("E3_CTXSTAGE") != nullptr) { LLAMA_LOG_WARN(__VA_ARGS__); } } while (0)
"""

V13_IMPL_INC_OLD = "#include <string>\n#include <type_traits>\n#include <vector>\n"
V13_IMPL_INC_NEW = "#include <cstdlib>  // E3 R38: E3_STAGE reads the environment\n" + V13_IMPL_INC_OLD

V13_STATE_OLD = "    uint64_t bytes_all = 0;  // E3 R4 v12: every file-backed tensor\n"
V13_STATE_NEW = (V13_STATE_OLD +
                 "    uint64_t shard_file = 0;      // E3 R38: file bytes the plan cut\n"
                 "    uint64_t shard_resident = 0;  // E3 R38: what those tensors cost after the cut\n")

V13_API_ANCHOR = """uint64_t llama_tp_weights_all(void) {
    return g_tp_shard.bytes_all;
}
"""
V13_API_ADD = """
// E3 R38: the plan's side of the ledger. One call per sharded tensor, where the plan
// is registered, with the whole tensor's file bytes and the bytes this rank keeps.
// v12's bytes_all is what the loader observed; these two are what the plan intended,
// and their gap is the saving. The run prints the observed and the planned number
// side by side so a plan that quietly stops sharding reads as saved=0, not as a
// smaller file.
void llama_tp_weights_note_plan(uint64_t nbytes_file, uint64_t nbytes_resident) {
    g_tp_shard.shard_file += nbytes_file;
    g_tp_shard.shard_resident += nbytes_resident;
}

uint64_t llama_tp_weights_shard_file(void) {
    return g_tp_shard.shard_file;
}

uint64_t llama_tp_weights_shard_resident(void) {
    return g_tp_shard.shard_resident;
}
"""

V13_H_OLD = """    LLAMA_API void     llama_tp_weights_count(uint64_t nbytes);
    LLAMA_API uint64_t llama_tp_weights_all(void);
"""
V13_H_NEW = (V13_H_OLD + """    // E3 R38: the shard plan's own arithmetic. `_file` is the whole tensor,
    // `_resident` is what this rank keeps after the cut; their gap is the saving.
    LLAMA_API void     llama_tp_weights_note_plan(uint64_t nbytes_file, uint64_t nbytes_resident);
    LLAMA_API uint64_t llama_tp_weights_shard_file(void);
    LLAMA_API uint64_t llama_tp_weights_shard_resident(void);
""")

V13_LOADER_AXIS0_OLD = """                tp_shards.emplace(tn.str(), tp_sh);
                LLAMA_LOG_INFO("%s: TP shard %s: experts"""
V13_LOADER_AXIS0_NEW = """                // E3 R38: this tensor's ledger entry, at plan time (whole vs kept).
                llama_tp_weights_note_plan((uint64_t) tp_nbytes,
                                           (uint64_t) (tp_nbytes / (size_t) tp_w));
                tp_shards.emplace(tn.str(), tp_sh);
                LLAMA_LOG_INFO("%s: TP shard %s: experts"""

V13_LOADER_AXISN_OLD = """                        tp_shards.emplace(tn.str(), tp_sh);
                        llama_tp_shard_note_ffn"""
V13_LOADER_AXISN_NEW = """                        // E3 R38: whole tensor's bytes vs the half this rank keeps.
                        llama_tp_weights_note_plan((uint64_t) ggml_nbytes(tp_full),
                                                   (uint64_t) tp_sh.dst_expert_bytes
                                                       * (uint64_t) tp_nexp);
                        tp_shards.emplace(tn.str(), tp_sh);
                        llama_tp_shard_note_ffn"""


def patch_v13_stage_impl(text: str) -> str:
    """llama-impl.h: the E3_STAGE gate and the <cstdlib> it needs."""
    if "E3_STAGE(" in text:
        return text
    if text.count(V13_IMPL_OLD) != 1:
        raise SystemExit("llama-impl.h: v13 log-macro anchor matched %d times"
                         % text.count(V13_IMPL_OLD))
    if text.count(V13_IMPL_INC_OLD) != 1:
        raise SystemExit("llama-impl.h: v13 include anchor matched %d times"
                         % text.count(V13_IMPL_INC_OLD))
    text = text.replace(V13_IMPL_INC_OLD, V13_IMPL_INC_NEW, 1)
    return text.replace(V13_IMPL_OLD, V13_IMPL_NEW, 1)


def patch_v13_stage_sites(text: str, name: str, expected: int) -> str:
    """llama-context.cpp / llama-model.cpp / llama-graph.cpp: route the milestones."""
    if "E3_STAGE(" in text:
        return text
    if text.count('LLAMA_LOG_WARN("CTXSTAGE') != expected:
        raise SystemExit("%s: v13 milestone sites matched %d, expected %d"
                         % (name, text.count('LLAMA_LOG_WARN("CTXSTAGE'), expected))
    return text.replace('LLAMA_LOG_WARN("CTXSTAGE', 'E3_STAGE("CTXSTAGE')


def patch_v13_gc(text: str) -> str:
    """llama-graph.cpp: the plan-side counters and their three entry points."""
    if "llama_tp_weights_note_plan" in text:
        return text
    if text.count(V13_STATE_OLD) != 1:
        raise SystemExit("llama-graph.cpp: v13 shard-state anchor matched %d times"
                         % text.count(V13_STATE_OLD))
    text = text.replace(V13_STATE_OLD, V13_STATE_NEW, 1)
    if text.count(V13_API_ANCHOR) != 1:
        raise SystemExit("llama-graph.cpp: v13 api anchor matched %d times"
                         % text.count(V13_API_ANCHOR))
    return text.replace(V13_API_ANCHOR, V13_API_ANCHOR + V13_API_ADD, 1)


def patch_v13_h(text: str) -> str:
    if "llama_tp_weights_shard_file" in text:
        return text
    if text.count(V13_H_OLD) != 1:
        raise SystemExit("llama.h: v13 declaration anchor matched %d times"
                         % text.count(V13_H_OLD))
    return text.replace(V13_H_OLD, V13_H_NEW, 1)


def patch_v13_loader_cpp(text: str) -> str:
    """llama-model-loader.cpp: one ledger entry at each of the two plan sites."""
    if "llama_tp_weights_note_plan" in text:
        return text
    for old, new, what in ((V13_LOADER_AXIS0_OLD, V13_LOADER_AXIS0_NEW, "axis-0 plan"),
                           (V13_LOADER_AXISN_OLD, V13_LOADER_AXISN_NEW, "n_ff plan")):
        if text.count(old) != 1:
            raise SystemExit("llama-model-loader.cpp: v13 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


# ── v14 (round 39): the router dump becomes checkable, the counters stop lying ─
# Three lines of work, all of them prompted by round 38's own report:
#
#  (a) TP_SHARD_DBG printed the destination tensor *before* llama_tp_shard_map()
#      wrote it, so every `out=` column of round 33's dump was allocator leftovers.
#      The call order is swapped here, and the line now carries `step` and `layer`
#      — `step` from llama_moe_trace::ubatch_seq(), i.e. the same counter MOE_TRACE
#      stamps, so "the routing was read correctly" becomes a join over
#      (step, layer, row) instead of a human comparing two files.
#  (b) `TP_SHARD_DBG=all` (or a number) dumps every layer; the old value 1 keeps
#      round 33's "first two calls". The route check needs every layer.
#  (c) `moe_sliced` counted the v8 load-time half as a graph slice, so every nff
#      leg printed `moe=0` beside `moe_sliced=32`. The two events get two counters
#      (`moe_sliced` stays the graph slice, `moe_load_split` is the loader's), and
#      the runner prints both plus `moe_layers` as their sum.
MARK_V14 = "E3 R39"

V14_STRUCT_OLD = """struct llama_tp_shard_mask {
    int32_t base    = 0;
    int32_t n_local = 0;
};
"""
V14_STRUCT_NEW = """struct llama_tp_shard_mask {
    int32_t base    = 0;
    int32_t n_local = 0;
    int32_t layer   = -1;  // E3 R39: the block this mask belongs to (TP_SHARD_DBG)
};
"""

V14_DBG_STATE_OLD = """static std::vector<std::unique_ptr<llama_tp_shard_mask>> g_tp_masks;
static uint64_t g_tp_esh_layers = 0;
"""
V14_DBG_STATE_NEW = """static std::vector<std::unique_ptr<llama_tp_shard_mask>> g_tp_masks;
static uint64_t g_tp_esh_layers = 0;

// E3 R39: TP_SHARD_DBG's budget, parsed once. -2 = not parsed, 0 = off, -1 =
// unlimited ("all"), N > 0 = the first N calls. `TP_SHARD_DBG=1` keeps round 33's
// two calls; the route check needs every layer, which is what "all" is for.
static long long g_tp_shard_dbg_left = -2;
"""

V14_CB_OLD = """    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    llama_tp_shard_dump(a, dst, m);
    llama_tp_shard_map(a, dst, m, false);
}
"""
V14_CB_NEW = """    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    // E3 R39: the dump goes *after* the map. v7 printed dst before it was written,
    // so round 33's `out=` columns were whatever the allocator had left there.
    llama_tp_shard_map(a, dst, m, false);
    llama_tp_shard_dump(a, dst, m);
}
"""

V14_CTOR_OLD = """            tp_m->base    = (int32_t) (g_tp_shard.rank * g_tp_shard.n_local);
            tp_m->n_local = (int32_t) g_tp_shard.n_local;
"""
V14_CTOR_NEW = """            tp_m->base    = (int32_t) (g_tp_shard.rank * g_tp_shard.n_local);
            tp_m->n_local = (int32_t) g_tp_shard.n_local;
            tp_m->layer   = il;  // E3 R39: so the dump can be joined to MOE_TRACE
"""

V14_DUMP_RE = re.compile(
    r"static void llama_tp_shard_dump\(const struct ggml_tensor \* a, "
    r"const struct ggml_tensor \* dst,\n"
    r"                                const llama_tp_shard_mask \* m\) \{.*?\n\}\n", re.S)

V14_DUMP_NEW = r'''static void llama_tp_shard_dump(const struct ggml_tensor * a, const struct ggml_tensor * dst,
                                const llama_tp_shard_mask * m) {
    if (g_tp_shard_dbg_left == -2) {
        const char * e = std::getenv("TP_SHARD_DBG");
        if (e == nullptr || e[0] == '\0') {
            g_tp_shard_dbg_left = 0;
        } else if (e[0] == 'a' || e[0] == '*') {
            g_tp_shard_dbg_left = -1;              // "all" / "*"
        } else {
            g_tp_shard_dbg_left = std::atoll(e);
            if (g_tp_shard_dbg_left == 1) {
                g_tp_shard_dbg_left = 2;           // round 33's value
            }
            if (g_tp_shard_dbg_left < 0) {
                g_tp_shard_dbg_left = -1;
            }
        }
    }
    if (g_tp_shard_dbg_left == 0) {
        return;
    }
    if (g_tp_shard_dbg_left > 0) {
        --g_tp_shard_dbg_left;
    }
    // `ubatch_seq()` is the counter MOE_TRACE prints as `step`, and it is still
    // this ubatch's index here: the trace increments it when it dumps, after the
    // graph has run. Without MOE_TRACE it is never incremented and reads 0, which
    // is why the check treats a step mismatch as "no trace", not as a failure.
    const long long step = llama_moe_trace::ubatch_seq();
    std::string s = format("TP_SHARD_DBG step=%lld layer=%d ne=%lldx%lld base=%d n_local=%d",
                           step, (int) m->layer,
                           (long long) a->ne[0], (long long) a->ne[1],
                           (int) m->base, (int) m->n_local);
    const int64_t n_slots = a->ne[0];
    for (int64_t r = 0; r < a->ne[1]; ++r) {
        const int32_t * in  = (const int32_t *) ((const char *) a->data  + r*a->nb[1]);
        const int32_t * out = (const int32_t *) ((const char *) dst->data + r*dst->nb[1]);
        s += format(" row=%lld in=", (long long) r);
        for (int64_t i = 0; i < n_slots; ++i) {
            s += format("%s%d", i == 0 ? "" : ",", (int) in[i]);
        }
        s += " out=";
        for (int64_t i = 0; i < n_slots; ++i) {
            s += format("%s%d", i == 0 ? "" : ",", (int) out[i]);
        }
    }
    LLAMA_LOG_WARN("%s\n", s.c_str());
}
'''

# The runner sets a log sink that forwards WARN and above; libllama's INFO never
# reaches a leg's log. First v14 draft used INFO and printed nothing — both the
# natural level for a debug dump and a silent failure in a gate. WARN it is.
V14_LEVEL_OLD = '''    LLAMA_LOG_INFO("%s\\n", s.c_str());
}
'''
V14_LEVEL_NEW = '''    // WARN, not INFO: the runner's log sink forwards WARN and above only, and a
    // dump that prints nothing is worse than no dump (it looks like "no calls").
    LLAMA_LOG_WARN("%s\\n", s.c_str());
}
'''

V14_COUNTER_OLD = """static uint64_t g_tp_moe_sliced   = 0;
static uint64_t g_tp_moe_skipped  = 0;
static uint64_t g_tp_moe_nocomm   = 0;
"""
V14_COUNTER_NEW = """static uint64_t g_tp_moe_sliced   = 0;
static uint64_t g_tp_moe_skipped  = 0;
static uint64_t g_tp_moe_nocomm   = 0;
// E3 R39: the load-time half is a different event from the graph-side slice. Under
// --tp-shard-nff the tensors already are the half, nothing is cut in the graph, and
// counting it in `moe_sliced` made every nff leg print `moe=0 moe_sliced=32`.
static uint64_t g_tp_moe_load     = 0;
"""

V14_RESET_OLD = """    g_tp_moe_nocomm  = 0;
"""
V14_RESET_NEW = """    g_tp_moe_nocomm  = 0;
    g_tp_moe_load    = 0;
"""

V14_BRANCH_OLD = """            moe_out = g_tp.fn(ctx0, moe_out, llama_tp_tag_moe(il), g_tp.user);
            ggml_build_forward_expand(gf, moe_out);
            ++g_tp_moe_sliced;
"""
V14_BRANCH_NEW = """            moe_out = g_tp.fn(ctx0, moe_out, llama_tp_tag_moe(il), g_tp.user);
            ggml_build_forward_expand(gf, moe_out);
            // E3 R39: `tp_pre` means the v8 loader already handed us the half, so the
            // graph did not slice anything — the collective is what puts the halves
            // back together, and the counter says which of the two mechanisms ran.
            if (tp_pre) { ++g_tp_moe_load; } else { ++g_tp_moe_sliced; }
"""

V14_API_ANCHOR = """uint64_t llama_tp_weights_shard_resident(void) {
    return g_tp_shard.shard_resident;
}
"""
V14_API_ADD = """
// E3 R39: how many MoE blocks got the v8 load-time half. Separate from
// llama_tp_stats' moe_sliced, which is the graph-side v4/v5 slice: one run can only
// have one of them (`--tp-moe` with `--tp-shard-nff` is refused by the runner), so
// the two numbers together say which mechanism the leg measured.
uint64_t llama_tp_moe_load_layers(void) {
    return g_tp_moe_load;
}
"""

V14_H_OLD = """    LLAMA_API uint64_t llama_tp_weights_shard_resident(void);
"""
V14_H_NEW = """    LLAMA_API uint64_t llama_tp_weights_shard_resident(void);
    // E3 R39: blocks that got the load-time n_ff half (v8), not the graph slice.
    LLAMA_API uint64_t llama_tp_moe_load_layers(void);
"""


def patch_v14_gc(text: str) -> str:
    """llama-graph.cpp: dump after map, step/layer on the line, two moe counters.

    Written as an idempotent upgrade rather than an all-or-nothing patch: the first
    v14 build put the dump at LLAMA_LOG_INFO, which the runner's log sink filters out
    (it only forwards WARN and up unless --verbose), so the dump printed nothing on a
    leg — a quiet wrong answer that the check below cannot see. Each step is therefore
    keyed on its own anchor.
    """
    if "llama-moe-trace.h" not in text:
        raise SystemExit("llama-graph.cpp: v14 needs the MOE_TRACE header for ubatch_seq()")
    steps = ((V14_STRUCT_OLD, V14_STRUCT_NEW, "mask struct"),
             (V14_DBG_STATE_OLD, V14_DBG_STATE_NEW, "dbg state"),
             (V14_CB_OLD, V14_CB_NEW, "id callback order"),
             (V14_CTOR_OLD, V14_CTOR_NEW, "mask ctor"),
             (V14_COUNTER_OLD, V14_COUNTER_NEW, "moe counters"),
             (V14_RESET_OLD, V14_RESET_NEW, "moe counter reset"),
             (V14_BRANCH_OLD, V14_BRANCH_NEW, "moe collective branch"),
             (V14_API_ANCHOR, V14_API_ANCHOR + V14_API_ADD, "load-layer accessor"))
    for old, new, what in steps:
        if new in text:
            continue  # this step is already in the file
        if text.count(old) != 1:
            raise SystemExit("llama-graph.cpp: v14 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    if "const long long step = llama_moe_trace::ubatch_seq();" not in text:
        if len(V14_DUMP_RE.findall(text)) != 1:
            raise SystemExit("llama-graph.cpp: v14 dump function matched %d times"
                             % len(V14_DUMP_RE.findall(text)))
        text = V14_DUMP_RE.sub(lambda _m: V14_DUMP_NEW, text, count=1)
    # The runner installs a log sink that forwards WARN and above; INFO from inside
    # libllama never reaches a leg's log. Everything this dump exists for is already
    # behind an environment variable, so WARN is the level that actually prints.
    if V14_LEVEL_OLD in text:
        text = text.replace(V14_LEVEL_OLD, V14_LEVEL_NEW, 1)
    if MARK_V14 not in text:
        text += "\n// " + MARK_V14 + ": TP_SHARD_DBG carries (step, layer, row).\n"
    return text


def patch_v14_h(text: str) -> str:
    if "llama_tp_moe_load_layers" in text:
        return text
    if text.count(V14_H_OLD) != 1:
        raise SystemExit("llama.h: v14 declaration anchor matched %d times"
                         % text.count(V14_H_OLD))
    return text.replace(V14_H_OLD, V14_H_NEW, 1)


# ── v16 (round 41): the v6 mask gets a price per op, not per pair ──────────────
# Round 39/40 priced the v6 mask as a pair: `moeshard` is 87.5–90.4 µs/layer above
# the single-machine reference and above the `moe` arm, and the stated mechanism
# ("two CPU-hosted custom ops per MoE layer, hence two host round trips") was never
# split. Two things about that pair can be measured separately, and one arm is not
# enough for either:
#
#   ids       only the id remap is in the graph. Foreign slots then keep their
#             router weight and read local expert 0, so the answer is wrong *on
#             purpose* — and it stays in bounds: the remap is what keeps every id
#             inside [0, n_local). Difference to `both` = the price of one op.
#   maskidle  both ops are still in the graph, but the mask op's body is `out[i]=1`
#             (no compare, no branch). Same plumbing, no arithmetic, same wrong
#             answer as `ids`. If `maskidle` ≈ `both`, the arithmetic is free and
#             what the pair costs is the plumbing: node count and host round trips.
#
# With the pair at 87.5 µs/layer, `ids` at X and `maskidle` at Y:
#   X ≈ both  ⇒ adding a second op is free, so the cost is not per op at all;
#   X ≈ both − 44 µs and Y ≈ both ⇒ the cost is per op, and per op it is plumbing;
#   Y > both  ⇒ the mask's arithmetic is not free either, which would put the price
#              back on the compare and not on the movement.
# The CPU-backend control is already on record (round 32: `moeshard` 6.30 ms/token
# on 16 threads vs 7.96 for the single-machine CPU reference — the same two ops cost
# nothing when the ids are already in host memory), which is why a GPU-only
# difference is the plumbing and not the code.
MARK_V16 = "E3 R41"

V16_MODE_ANCHOR = """    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    llama_tp_shard_map(a, dst, m, true);
}
"""

V16_MODE_ADD = """
// E3 R41: which of the two v6 ops this process builds into the graph.
enum {
    LLAMA_TP_MASK_BOTH     = 0,  // ids remap + weight mask: what R4 v8 needs
    LLAMA_TP_MASK_IDS_ONLY = 1,  // remap only -- foreign slots count, wrong by design
    LLAMA_TP_MASK_MASKIDLE = 2,  // both ops, mask body is `1` -- wrong by design
};

// Parsed once (the environment cannot change mid-run), and *not* silently
// defaulted: an unknown value falls back to BOTH exactly like an unset one, so a
// typo cannot produce a third arm that looks like a fourth.
//
// The first v16 build compared the maskidle value as if it were spelled "idle", so
// `TP_MASK_OPS=maskidle` fell through to BOTH — the gate caught it on the first leg
// matrix (MASK_GATE=0 want=maskidle ran=both, ids identical to the reference as a
// consequence) and this is the fix: 'm','a','s' plus the short 'i','d','l' alias.
static int llama_tp_mask_mode(void) {
    static int m = -2;
    if (m == -2) {
        const char * e = std::getenv("TP_MASK_OPS");
        m = LLAMA_TP_MASK_BOTH;
        if (e != nullptr && e[0] == 'i' && e[1] == 'd' && e[2] == 's') {
            m = LLAMA_TP_MASK_IDS_ONLY;
        }
        if (e != nullptr && e[0] == 'm' && e[1] == 'a' && e[2] == 's') {
            m = LLAMA_TP_MASK_MASKIDLE;
        }
        if (e != nullptr && e[0] == 'i' && e[1] == 'd' && e[2] == 'l') {
            m = LLAMA_TP_MASK_MASKIDLE;
        }
    }
    return m;
}

// `maskidle`'s body: the same call, the same output tensor, `1` instead of a compare.
static void llama_tp_shard_ones_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
                                   int ith, int nth, void * ud) {
    (void) nth;
    (void) a;
    (void) ud;
    if (ith != 0) {
        return;
    }
    int32_t * out = static_cast<int32_t *>(dst->data);
    const int64_t n = dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
    for (int64_t i = 0; i < n; ++i) {
        out[i] = 1;
    }
}

// Once per process, on the first masked layer: a leg's log has to say which arm it
// ran. Silent fallback would turn three arms into one and the price into a rumour.
static void llama_tp_mask_note(int mode, int il) {
    static bool said = false;
    if (said) {
        return;
    }
    said = true;
    LLAMA_LOG_WARN("TP_MASK_MODE mode=%s ops=%d first_layer=%d\\n",
                   mode == LLAMA_TP_MASK_IDS_ONLY ? "ids" :
                   (mode == LLAMA_TP_MASK_MASKIDLE ? "maskidle" : "both"),
                   mode == LLAMA_TP_MASK_IDS_ONLY ? 1 : 2, il);
}
"""

V16_BLOCK_OLD = """            ggml_tensor * tp_ids = ggml_map_custom1(ctx0, selected_experts,
                                                    llama_tp_shard_ids_cb, 1, tp_m);
            ggml_tensor * tp_own = ggml_map_custom1(ctx0, selected_experts,
                                                    llama_tp_shard_inrange_cb, 1, tp_m);
            tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
            tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            selected_experts = tp_ids;
            weights = ggml_mul(ctx0, weights, tp_own);
            cb(weights, "ffn_moe_weights_sharded", il);
            ggml_build_forward_expand(gf, weights);
"""

V16_BLOCK_NEW = """            // E3 R41: TP_MASK_OPS picks which op(s) the graph gets (see the enum at
            // the top of this file). `tp_own` is built from the *original* ids, so
            // the second op reads what v6 read; in the `ids` arm it does not exist
            // at all and the router weights reach the slot sum unmasked.
            const int tp_mask_mode = llama_tp_mask_mode();
            llama_tp_mask_note(tp_mask_mode, il);
            ggml_tensor * tp_own = nullptr;
            if (tp_mask_mode != LLAMA_TP_MASK_IDS_ONLY) {
                tp_own = ggml_map_custom1(ctx0, selected_experts,
                                          tp_mask_mode == LLAMA_TP_MASK_MASKIDLE
                                              ? llama_tp_shard_ones_cb
                                              : llama_tp_shard_inrange_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            }
            ggml_tensor * tp_ids = ggml_map_custom1(ctx0, selected_experts,
                                                    llama_tp_shard_ids_cb, 1, tp_m);
            selected_experts = tp_ids;
            if (tp_own != nullptr) {
                weights = ggml_mul(ctx0, weights, tp_own);
                cb(weights, "ffn_moe_weights_sharded", il);
                ggml_build_forward_expand(gf, weights);
            }
"""


V16_PARSE_OLD = """        if (e != nullptr && e[0] == 'i' && e[1] == 'd' && e[2] == 'l') {
            m = LLAMA_TP_MASK_MASKIDLE;
        }
"""
V16_PARSE_NEW = """        // The first v16 build compared this value as if it were spelled "idle", so
        // `maskidle` fell through to BOTH and the arm measured the control twice
        // (gate: MASK_GATE=0 want=maskidle ran=both, ids identical to the reference).
        if (e != nullptr && e[0] == 'm' && e[1] == 'a' && e[2] == 's') {
            m = LLAMA_TP_MASK_MASKIDLE;
        }
        if (e != nullptr && e[0] == 'i' && e[1] == 'd' && e[2] == 'l') {
            m = LLAMA_TP_MASK_MASKIDLE;
        }
"""


def patch_v16_gc(text: str) -> str:
    """llama-graph.cpp: the v6 mask block becomes selectable by TP_MASK_OPS.

    Stepwise rather than marker-gated: v16.0 shipped with a value compare that spelled
    `maskidle` as "idle", so a tree that already reports v16 still needs the parse
    fixed. Gating the whole patch on the marker would have left that tree measuring
    `both` under a `maskidle` label forever.
    """
    if "llama_tp_mask_mode" not in text:
        if text.count(V16_MODE_ANCHOR) != 1:
            raise SystemExit("llama-graph.cpp: v16 mask-mode anchor matched %d times"
                             % text.count(V16_MODE_ANCHOR))
        text = text.replace(V16_MODE_ANCHOR, V16_MODE_ANCHOR + V16_MODE_ADD, 1)
    elif "'m' && e[1] == 'a'" not in text:
        if text.count(V16_PARSE_OLD) != 1:
            raise SystemExit("llama-graph.cpp: v16 old parse matched %d times"
                             % text.count(V16_PARSE_OLD))
        text = text.replace(V16_PARSE_OLD, V16_PARSE_NEW, 1)
    if V16_BLOCK_NEW not in text:
        if text.count(V16_BLOCK_OLD) != 1:
            raise SystemExit("llama-graph.cpp: v16 mask block matched %d times"
                             % text.count(V16_BLOCK_OLD))
        text = text.replace(V16_BLOCK_OLD, V16_BLOCK_NEW, 1)
    if MARK_V16 not in text:
        text += "\n// " + MARK_V16 + ": TP_MASK_OPS = both | ids | maskidle.\n"
    return text


# ── v17 (round 42): the mask op leaves the graph, two ways and one control ─────
# Round 41 priced the v6 mask as a pair of CPU-hosted custom ops: the pair costs
# 88.37 µs/layer above the single-machine reference, one op costs 22.75, and the
# mask's own arithmetic costs ~0 (replacing its body with `1` moved 4 µs). So the
# only thing left to remove is the op, and there are exactly two ways:
#
#   sentinel  the loader makes every expert tensor one expert wider and leaves that
#             expert exactly zero (the bytes are not in the file: the read still takes
#             the half, and the extra expert is zeroed when the uploads are done). A
#             foreign id is then *pointed at* that expert instead of being multiplied
#             away, so the mask op disappears and the remap — which already had to test
#             the range — costs one extra branch. Resident cost: one expert per sharded
#             tensor (16 layers × 3 matrices), which the ledger prints as bytes.
#   ingraph   the mask stays, computed where the ids already live: cast + sub +
#             clamp(0,1) for the lower bound, sub + clamp(-1,0) + neg for the upper one,
#             mul to combine them. Seven small nodes, no custom op, so the mask never
#             crosses to the host. If the compare were the price this arm would be
#             slower than `both`; if the crossing was, it is ~22.75 µs/layer cheaper.
#
# and one control round 41 asked for but could not run safely:
#
#   idsidle   the remap op stays in the graph, keeps its input and its output, and its
#             body writes a constant 0 — no compare, no subtract, wrong answer on
#             purpose. Round 41's note said "identity: out[i]=in[i]"; identity is an
#             out-of-bounds read into a tensor with n_local experts, i.e. the arm would
#             measure a crash. A constant is in bounds and has the same dependency (the
#             GEMM still waits for this op), which is what splits the remaining
#             65.6 µs/layer: `maskidle` already showed a crossing *off* the critical
#             path costs 22.75, so the extra is what waiting adds.
MARK_V17 = "E3 R42"

V17_ENUM_OLD = """    LLAMA_TP_MASK_MASKIDLE = 2,  // both ops, mask body is `1` -- wrong by design
};
"""
V17_ENUM_NEW = """    LLAMA_TP_MASK_MASKIDLE = 2,  // both ops, mask body is `1` -- wrong by design
    LLAMA_TP_MASK_SENTINEL = 3,  // v17: a zero expert absorbs foreign ids, one op
    LLAMA_TP_MASK_INGRAPH  = 4,  // v17: the mask is ggml arithmetic, no custom op
    LLAMA_TP_MASK_IDSIDLE  = 5,  // v17: the remap body is a constant -- wrong by design
};
"""

V17_PARSE_OLD = """        if (e != nullptr && e[0] == 'i' && e[1] == 'd' && e[2] == 'l') {
            m = LLAMA_TP_MASK_MASKIDLE;
        }
    }
    return m;
}
"""
V17_PARSE_NEW = """        if (e != nullptr && e[0] == 'i' && e[1] == 'd' && e[2] == 'l') {
            m = LLAMA_TP_MASK_MASKIDLE;
        }
        // E3 R42: three names that cannot be told apart by prefix — `idsidle` starts
        // with "ids" exactly like the v16 arm does. Compared whole, and appended after
        // the v16 compares so a tree that already carries v16 keeps its answers and the
        // new names can only ever upgrade them.
        if (e != nullptr) {
            const std::string v(e);
            if (v == "sentinel" || v == "sent") {
                m = LLAMA_TP_MASK_SENTINEL;
            } else if (v == "ingraph" || v == "graph") {
                m = LLAMA_TP_MASK_INGRAPH;
            } else if (v == "idsidle" || v == "idsid") {
                m = LLAMA_TP_MASK_IDSIDLE;
            }
        }
    }
    return m;
}

// E3 R42: the loader's half of the sentinel arm. It has to know, at create_tensor
// time, whether the expert tensors are one expert wider — long before any graph
// exists. The enum stays in this file; the loader only needs the yes/no, and a
// second copy of the enum in a C header would have to be kept in sync by hand.
int llama_tp_shard_sentinel(void) {
    return llama_tp_mask_mode() == LLAMA_TP_MASK_SENTINEL ? 1 : 0;
}
"""

V17_MODE_STATIC_OLD = "static int llama_tp_mask_mode(void) {\n"
V17_MODE_STATIC_NEW = """// E3 R42: no longer static — llama.h exports it so the loader and the runner ask
// the same question the graph answers.
int llama_tp_mask_mode(void) {
"""

V17_IDS_ZERO_ANCHOR = """    int32_t * out = static_cast<int32_t *>(dst->data);
    const int64_t n = dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
    for (int64_t i = 0; i < n; ++i) {
        out[i] = 1;
    }
}
"""
V17_IDS_ZERO_ADD = """
// E3 R42: the control arm's body. The op is still there, still has the ids as its
// input and still produces the tensor the GEMM indexes with — only the arithmetic is
// gone. `out[i] = in[i]` would be the identity round 41's notes asked for and would
// index past a tensor that has n_local experts, so the constant is the safe version of
// the same question: is the price the crossing, or what the crossing computes?
static void llama_tp_shard_ids_zero_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
                                       int ith, int nth, void * ud) {
    (void) a;
    (void) nth;
    (void) ud;
    if (ith != 0) {
        return;
    }
    int32_t * out = static_cast<int32_t *>(dst->data);
    const int64_t n = dst->ne[0] * dst->ne[1] * dst->ne[2] * dst->ne[3];
    for (int64_t i = 0; i < n; ++i) {
        out[i] = 0;
    }
}
"""

V17_NOTE_OLD = """    LLAMA_LOG_WARN("TP_MASK_MODE mode=%s ops=%d first_layer=%d\\n",
                   mode == LLAMA_TP_MASK_IDS_ONLY ? "ids" :
                   (mode == LLAMA_TP_MASK_MASKIDLE ? "maskidle" : "both"),
                   mode == LLAMA_TP_MASK_IDS_ONLY ? 1 : 2, il);
"""
V17_NOTE_NEW = """    // E3 R42: the name has to be the arm that ran, and `gops` has to be non-zero on
    // the in-graph arm — a silent fallback would make an arm measure its neighbour,
    // which is the failure round 41's own gate caught in v16.0.
    const char * tp_name =
        mode == LLAMA_TP_MASK_IDS_ONLY ? "ids" :
        mode == LLAMA_TP_MASK_MASKIDLE ? "maskidle" :
        mode == LLAMA_TP_MASK_SENTINEL ? "sentinel" :
        mode == LLAMA_TP_MASK_INGRAPH  ? "ingraph" :
        mode == LLAMA_TP_MASK_IDSIDLE  ? "idsidle" : "both";
    const int tp_ops  = (mode == LLAMA_TP_MASK_BOTH || mode == LLAMA_TP_MASK_MASKIDLE) ? 2 : 1;
    const int tp_gops = mode == LLAMA_TP_MASK_INGRAPH ? 9 : 0;
    LLAMA_LOG_WARN("TP_MASK_MODE mode=%s ops=%d gops=%d first_layer=%d\\n",
                   tp_name, tp_ops, tp_gops, il);
"""

V17_STRUCT_OLD = """struct llama_tp_shard_mask {
    int32_t base    = 0;
    int32_t n_local = 0;
    int32_t layer   = -1;  // E3 R39: the block this mask belongs to (TP_SHARD_DBG)
};
"""
V17_STRUCT_NEW = """struct llama_tp_shard_mask {
    int32_t base     = 0;
    int32_t n_local  = 0;
    int32_t layer    = -1;  // E3 R39: the block this mask belongs to (TP_SHARD_DBG)
    int32_t sentinel = -1;  // E3 R42: the all-zero expert's index, or -1 on mask arms
};
"""

V17_MAP_OLD = """                    out[i0] = one_hot ? (int32_t) (own ? 1 : 0)
                                      : (int32_t) (own ? in[i0] - m->base : 0);
"""
V17_MAP_NEW = """                    // E3 R42: in the sentinel arm a foreign id is not multiplied away,
                    // it is pointed at the extra expert the loader left all-zero — so the
                    // remap returns that index and no mask op exists at all.
                    out[i0] = one_hot ? (int32_t) (own ? 1 : 0)
                                      : (int32_t) (own ? in[i0] - m->base
                                                      : (m->sentinel >= 0 ? m->sentinel : 0));
"""

V17_SHAPE_OLD = """        if (n_expert == g_tp_shard.n_expert &&
            up_exps->ne[2] == g_tp_shard.n_local &&
            gate_exps->ne[2] == g_tp_shard.n_local &&
            down_exps->ne[2] == g_tp_shard.n_local) {
"""
V17_SHAPE_NEW = """        // E3 R42: the sentinel arm's tensors are one expert wider than the file half.
        const int64_t tp_nexp_local = g_tp_shard.n_local +
            (llama_tp_mask_mode() == LLAMA_TP_MASK_SENTINEL ? 1 : 0);
        if (n_expert == g_tp_shard.n_expert &&
            up_exps->ne[2] == tp_nexp_local &&
            gate_exps->ne[2] == tp_nexp_local &&
            down_exps->ne[2] == tp_nexp_local) {
"""

V17_BLOCK_OLD = """            // E3 R41: TP_MASK_OPS picks which op(s) the graph gets (see the enum at
            // the top of this file). `tp_own` is built from the *original* ids, so
            // the second op reads what v6 read; in the `ids` arm it does not exist
            // at all and the router weights reach the slot sum unmasked.
            const int tp_mask_mode = llama_tp_mask_mode();
            llama_tp_mask_note(tp_mask_mode, il);
            ggml_tensor * tp_own = nullptr;
            if (tp_mask_mode != LLAMA_TP_MASK_IDS_ONLY) {
                tp_own = ggml_map_custom1(ctx0, selected_experts,
                                          tp_mask_mode == LLAMA_TP_MASK_MASKIDLE
                                              ? llama_tp_shard_ones_cb
                                              : llama_tp_shard_inrange_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            }
            ggml_tensor * tp_ids = ggml_map_custom1(ctx0, selected_experts,
                                                    llama_tp_shard_ids_cb, 1, tp_m);
            selected_experts = tp_ids;
            if (tp_own != nullptr) {
                weights = ggml_mul(ctx0, weights, tp_own);
                cb(weights, "ffn_moe_weights_sharded", il);
                ggml_build_forward_expand(gf, weights);
            }
"""
V17_BLOCK_NEW = """            // E3 R42: TP_MASK_OPS picks how a foreign id is cancelled (see the enum at
            // the top of this file). `tp_own` is built from the *original* ids, so the
            // mask reads what v6 read; the arms that need no mask leave it null.
            const int tp_mask_mode = llama_tp_mask_mode();
            llama_tp_mask_note(tp_mask_mode, il);
            tp_m->sentinel = tp_mask_mode == LLAMA_TP_MASK_SENTINEL
                           ? (int32_t) tp_m->n_local : -1;
            ggml_tensor * tp_own = nullptr;
            if (tp_mask_mode == LLAMA_TP_MASK_INGRAPH) {
                // E3 R42 (b): the same 0/1 indicator, computed on whatever backend the
                // ids already live on. The two thresholds cannot be `ggml_new_f32()`
                // constants — llama.cpp builds graphs in a `no_alloc` context and that
                // helper aborts there ("GGML_ASSERT(!ggml_get_no_alloc(ctx)) failed",
                // round 42's first in-graph leg crashed exactly like this), so they are
                // generated by `ggml_arange`, which takes its values as op parameters and
                // materialises them at execution. step(x) is 1 for x > 0, and the ids are
                // integers while both thresholds are half-integers, so `step(id-base+0.5)
                // - step(id-base-n+0.5)` is 1 exactly on [base, base+n) and 0 outside.
                ggml_tensor * tp_idsf = ggml_cast(ctx0, selected_experts, GGML_TYPE_F32);
                ggml_tensor * tp_c1 = ggml_arange(ctx0, (float) tp_m->base - 0.5f,
                                                  (float) tp_m->base + 0.5f, 1.0f);
                ggml_tensor * tp_c2 = ggml_arange(ctx0, (float) (tp_m->base + tp_m->n_local) - 0.5f,
                                                  (float) (tp_m->base + tp_m->n_local) + 0.5f, 1.0f);
                ggml_tensor * tp_lo = ggml_step(ctx0, ggml_sub(ctx0, tp_idsf, tp_c1));
                ggml_tensor * tp_hi = ggml_step(ctx0, ggml_sub(ctx0, tp_idsf, tp_c2));
                tp_own = ggml_sub(ctx0, tp_lo, tp_hi);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            } else if (tp_mask_mode == LLAMA_TP_MASK_MASKIDLE) {
                tp_own = ggml_map_custom1(ctx0, selected_experts, llama_tp_shard_ones_cb,
                                          1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            } else if (tp_mask_mode == LLAMA_TP_MASK_BOTH) {
                tp_own = ggml_map_custom1(ctx0, selected_experts,
                                          llama_tp_shard_inrange_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            }
            ggml_tensor * tp_ids = ggml_map_custom1(
                ctx0, selected_experts,
                tp_mask_mode == LLAMA_TP_MASK_IDSIDLE ? llama_tp_shard_ids_zero_cb
                                                      : llama_tp_shard_ids_cb, 1, tp_m);
            selected_experts = tp_ids;
            if (tp_own != nullptr) {
                weights = ggml_mul(ctx0, weights, tp_own);
                cb(weights, "ffn_moe_weights_sharded", il);
                ggml_build_forward_expand(gf, weights);
            }
"""


def patch_v17_gc(text: str) -> str:
    """llama-graph.cpp: the sentinel and in-graph arms, plus the constant-body control."""
    if MARK_V17 in text:
        return text
    for old, new, what in (
        (V17_ENUM_OLD, V17_ENUM_NEW, "mask enum"),
        (V17_MODE_STATIC_OLD, V17_MODE_STATIC_NEW, "mask mode linkage"),
        (V17_PARSE_OLD, V17_PARSE_NEW, "mask mode parse + sentinel query"),
        (V17_IDS_ZERO_ANCHOR, V17_IDS_ZERO_ANCHOR + V17_IDS_ZERO_ADD, "constant-body cb"),
        (V17_NOTE_OLD, V17_NOTE_NEW, "mask mode line"),
        (V17_STRUCT_OLD, V17_STRUCT_NEW, "mask struct"),
        (V17_MAP_OLD, V17_MAP_NEW, "id remap body"),
        (V17_SHAPE_OLD, V17_SHAPE_NEW, "shard shape check"),
        (V17_BLOCK_OLD, V17_BLOCK_NEW, "mask block"),
    ):
        if text.count(old) != 1:
            raise SystemExit("llama-graph.cpp: v17 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text + "\n// " + MARK_V17 + ": TP_MASK_OPS = both | ids | maskidle | sentinel | " \
                   "ingraph | idsidle.\n"


V17_H_OLD = """    LLAMA_API uint64_t llama_tp_moe_load_layers(void);
"""
V17_H_NEW = """    LLAMA_API uint64_t llama_tp_moe_load_layers(void);
    // E3 R42: which mask arm the graph will build, and whether the loader therefore
    // has to create every expert tensor one expert wider. Exported because the loader
    // decides that at create_tensor time, before any graph exists, and because the
    // runner has to force a load mode it can write into.
    LLAMA_API int llama_tp_mask_mode(void);
    LLAMA_API int llama_tp_shard_sentinel(void);
"""

V17_LH_OLD = """        size_t  row_bytes_src = 0;
        size_t  row_bytes_dst = 0;
    };
"""
V17_LH_NEW = """        size_t  row_bytes_src = 0;
        size_t  row_bytes_dst = 0;
        // E3 R42: axis 0 only. `expert_bytes` is one expert's share of the file tensor
        // (exact: ggml_nbytes divides by ne[2]), and `sentinel` says this tensor was
        // created one expert wider so that a foreign id has somewhere zero to point at.
        size_t  expert_bytes = 0;
        int     sentinel = 0;
    };
"""

V17_LOADER_CREATE_OLD = """                tp_shards.emplace(tn.str(), tp_sh);
                LLAMA_LOG_INFO("%s: TP shard %s: experts [%lld,%lld) of %lld, reading %zu of %zu bytes\\n",
"""
V17_LOADER_CREATE_NEW = """                // E3 R42: the sentinel arm allocates one expert more than the file
                // half. Those bytes are not in the file — the read below still takes
                // exactly the half — and load_all_data() zeroes the extra one after the
                // uploads are synchronized. `expert_bytes` is exact because the expert
                // axis is the outermost one.
                tp_sh.expert_bytes = tp_nbytes / (size_t) tp_nexp;
                if (llama_tp_shard_sentinel() != 0 && tp_sh.expert_bytes > 0) {
                    tp_sh.sentinel = 1;
                    LLAMA_LOG_WARN("%s: TP sentinel %s: %lld real experts + 1 zero "
                                   "(%zu bytes each, %zu from the file)\\n", __func__,
                                   tn.str().c_str(), (long long) tp_sh.n_local,
                                   tp_sh.expert_bytes, tp_sh.expert_bytes * (size_t) tp_sh.n_local);
                }
                tp_shards.emplace(tn.str(), tp_sh);
                LLAMA_LOG_INFO("%s: TP shard %s: experts [%lld,%lld) of %lld, reading %zu of %zu bytes\\n",
"""

V17_LOADER_PLAN_OLD = """                llama_tp_weights_note_plan((uint64_t) tp_nbytes,
                                           (uint64_t) (tp_nbytes / (size_t) tp_w));
"""
V17_LOADER_PLAN_NEW = """                // E3 R42: the plan has to include the zero expert, or `shard_resident`
                // and the observed bytes stop agreeing and the ledger gate says so.
                llama_tp_weights_note_plan((uint64_t) tp_nbytes,
                                           (uint64_t) (tp_nbytes / (size_t) tp_w)
                                             + (uint64_t) (llama_tp_shard_sentinel() != 0
                                                           ? tp_nbytes / (size_t) tp_nexp : 0));
"""

V17_LOADER_META_OLD = """        if (tp_sh->axis == 0) {
            tp_meta.ne[2] = tp_sh->n_local;
"""
V17_LOADER_META_NEW = """        if (tp_sh->axis == 0) {
            tp_meta.ne[2] = tp_sh->n_local + tp_sh->sentinel;  // E3 R42: +1 if sentinel
"""

V17_LOADER_SIZE_OLD = """        size_t n_size = ggml_nbytes(cur);
"""
V17_LOADER_SIZE_NEW = """        size_t n_size = ggml_nbytes(cur);
        // E3 R42: the sentinel expert has no bytes in the file. Read exactly the half
        // that does; the extra expert is zeroed below, once the async uploads are done
        // (writing it here would race the upload path into the same buffer).
        if (const tp_shard * tp_sh = tp_shard_find(ggml_get_name(cur));
            tp_sh != nullptr && tp_sh->sentinel != 0) {
            n_size -= tp_sh->expert_bytes;
        }
"""

V17_LOADER_ZERO_ANCHOR = """    ggml_backend_free(upload_backend);

"""
V17_LOADER_ZERO_ADD = """    ggml_backend_free(upload_backend);

    // E3 R42: the sentinel expert — one per sharded tensor, all-zero weights, no bytes
    // in the file. All-zero *bytes* are exactly zero weights for every k-quant and for
    // q8_0/q4_0 (d = 0 / scale = 0), which is what makes the foreign slot's contribution
    // exactly 0 and the slot sum bit-identical to the masked arm's.
    if (llama_tp_shard_sentinel() != 0) {
        std::vector<uint8_t> tp_zero;
        uint64_t tp_zeroed = 0;
        for (ggml_tensor * tp_t : tensors) {
            const tp_shard * tp_sh = tp_shard_find(ggml_get_name(tp_t));
            if (tp_sh == nullptr || tp_sh->sentinel == 0 || tp_sh->expert_bytes == 0) {
                continue;
            }
            if (tp_t->data == nullptr) {
                throw std::runtime_error(format(
                    "TP sentinel: tensor '%s' has no buffer to zero; this arm needs a "
                    "load mode that allocates (run with --load-mode none)",
                    ggml_get_name(tp_t)));
            }
            if (tp_zero.size() < tp_sh->expert_bytes) {
                tp_zero.assign(tp_sh->expert_bytes, 0);
            }
            ggml_backend_tensor_set(tp_t, tp_zero.data(),
                                    (size_t) tp_sh->n_local * tp_sh->expert_bytes,
                                    tp_sh->expert_bytes);
            ++tp_zeroed;
        }
        LLAMA_LOG_WARN("%s: TP sentinel zeroed %llu expert slot(s), %zu bytes each\\n",
                       __func__, (unsigned long long) tp_zeroed,
                       tp_zero.empty() ? (size_t) 0 : tp_zero.size());
    }

"""

V17_LOADER_RANGE_OLD = """        size_t tp_range_off = tp_sh != nullptr ? tp_sh->byte_off : 0;
        own_ranges.push_back({ weight->offs + tp_range_off,
                               weight->offs + tp_range_off + ggml_nbytes(tensor) });
"""
V17_LOADER_RANGE_NEW = """        size_t tp_range_off = tp_sh != nullptr ? tp_sh->byte_off : 0;
        // E3 R42: the sentinel expert has no bytes in the file, so it must not extend
        // the mapped range either — an mmap that covers one expert too many would fault
        // in the neighbour tensor and could be subtracted as somebody else's data.
        const size_t tp_range_bytes = ggml_nbytes(tensor)
            - (tp_sh != nullptr ? tp_sh->expert_bytes * (size_t) tp_sh->sentinel : 0);
        own_ranges.push_back({ weight->offs + tp_range_off,
                               weight->offs + tp_range_off + tp_range_bytes });
"""


def patch_v17_h(text: str) -> str:
    if "llama_tp_shard_sentinel" in text:
        return text
    if text.count(V17_H_OLD) != 1:
        raise SystemExit("llama.h: v17 declaration anchor matched %d times"
                         % text.count(V17_H_OLD))
    return text.replace(V17_H_OLD, V17_H_NEW, 1)


def patch_v17_loader_h(text: str) -> str:
    if "expert_bytes" in text and "sentinel" in text:
        return text
    if text.count(V17_LH_OLD) != 1:
        raise SystemExit("llama-model-loader.h: v17 tp_shard anchor matched %d times"
                         % text.count(V17_LH_OLD))
    return text.replace(V17_LH_OLD, V17_LH_NEW, 1)


def patch_v17_loader_cpp(text: str) -> str:
    if "TP sentinel" in text:
        return text
    for old, new, what in (
        (V17_LOADER_CREATE_OLD, V17_LOADER_CREATE_NEW, "create_tensor plan"),
        (V17_LOADER_PLAN_OLD, V17_LOADER_PLAN_NEW, "plan ledger"),
        (V17_LOADER_META_OLD, V17_LOADER_META_NEW, "created ne[2]"),
        (V17_LOADER_SIZE_OLD, V17_LOADER_SIZE_NEW, "read size"),
        (V17_LOADER_ZERO_ANCHOR, V17_LOADER_ZERO_ADD, "sentinel zeroing"),
        (V17_LOADER_RANGE_OLD, V17_LOADER_RANGE_NEW, "mapping range"),
    ):
        if text.count(old) != 1:
            raise SystemExit("llama-model-loader.cpp: v17 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


# ── v18 (round 43): both sharded axes at once — experts *and* n_ff ──────────
# Round 42's verdict turned R4's expert-dim shard into a *capacity* mechanism: two
# ranks hold 53.692% of the file, 2439.2 MiB of device each. The obvious next
# question is whether the two shard axes compose, because the capacity sentence is
# only as strong as the fraction it is measured on: mode 2 (n_ff half) and mode 1
# (expert half) already existed, but `--tp-shard-experts 1 --tp-shard-nff 1` ran
# as mode 2 and dropped the expert request on the floor (the runner derived the
# mode as `nff ? 2 : experts`). Nothing refused it; it just wasn't the arm.
#
# Mode 3 = mode 2 *and* the expert axis:
#   * the loader keeps n_expert/world experts, each cut to n_ff/world — so what a
#     rank reads is a strided set of per-expert halves, which is why the assemble
#     loop needs both a start expert (`expert_lo`) and the half-width (unchanged);
#   * the graph needs no new arithmetic: the v6 mask remaps global ids into this
#     rank's run (n_local is already the run length), and the AllReduce after the
#     slot sum adds the ranks' partial FFNs — the same reduce serves both axes,
#     because Σ_ranks Σ_{e∈rank} of a half-width FFN is Σ_e of the whole one;
#   * `tp_pre` (the v8 "the tensors already are the views" branch) has to accept
#     axis 3, and the sentinel expert is priced at `dst_expert_bytes` — one reduced
#     expert, not one full expert, which is the whole point of composing.
# The one thing that is *not* allowed is falling back quietly: a tensor that cannot
# be cut on both axes throws, because a whole tensor plus a local-expert graph would
# double-count on the way back through the AllReduce and still answer plausibly.
MARK_V18 = "E3 R43"

V18_LOADER_H_OLD = """        size_t  expert_bytes = 0;
        int     sentinel = 0;
"""
V18_LOADER_H_NEW = """        size_t  expert_bytes = 0;
        int     sentinel = 0;
        // E3 R43: mode 3. Which expert this rank's run starts at in the file tensor;
        // 0 on the n_ff-only arm, where every expert is present.
        int64_t expert_lo = 0;
"""

V18_MODE_OLD = "            if (llama_tp_shard_mode() == 2) {\n"
V18_MODE_NEW = """            // E3 R43: mode 3 is mode 2 plus the expert axis, so the same branch serves
            // both — the only difference is which experts the loop below walks.
            if (llama_tp_shard_mode() >= 2) {
"""

V18_GUARD_OLD = """                    if (tp_kind >= 0 && tp_nexp > 1 && tp_w > 0 && tp_full_dim % tp_w == 0 &&
                        tp_nloc > 0 && (tp_kind != 2 || tp_nloc % tp_blck == 0) &&
                        tp_r >= 0 && tp_r < tp_w) {
"""
V18_GUARD_NEW = """                    if (tp_kind >= 0 && tp_nexp > 1 && tp_w > 0 && tp_full_dim % tp_w == 0 &&
                        tp_nloc > 0 && (tp_kind != 2 || tp_nloc % tp_blck == 0) &&
                        tp_r >= 0 && tp_r < tp_w &&
                        // E3 R43: mode 3 cuts the expert axis as well, and a ragged
                        // expert count has no meaning — refuse it here, where a message
                        // can still say which tensor and which numbers.
                        (llama_tp_shard_mode() != 3 || tp_nexp % (int64_t) tp_w == 0)) {
"""

V18_PLAN_OLD = """                        // E3 R38: whole tensor's bytes vs the half this rank keeps.
                        llama_tp_weights_note_plan((uint64_t) ggml_nbytes(tp_full),
                                                   (uint64_t) tp_sh.dst_expert_bytes
                                                       * (uint64_t) tp_nexp);
"""
V18_PLAN_NEW = """                        // E3 R43: on the n_ff axis one expert is `dst_expert_bytes`
                        // (the reduced row/column set), so the sentinel expert costs
                        // exactly that — the same one-expert unit as on the expert axis,
                        // smaller by the n_ff factor because that axis is halved too.
                        tp_sh.expert_bytes = tp_sh.dst_expert_bytes;
                        if (llama_tp_shard_mode() == 3 && llama_tp_shard_sentinel() != 0 &&
                            tp_sh.expert_bytes > 0) {
                            tp_sh.sentinel = 1;
                            LLAMA_LOG_WARN("%s: TP sentinel blk %s: %lld real experts + 1 "
                                           "zero (n_ff half, %zu bytes each)\\n", __func__,
                                           tn.str().c_str(), (long long) tp_sh.n_local,
                                           tp_sh.expert_bytes);
                        }
                        // E3 R38/R43: whole tensor's bytes vs what this rank keeps — the
                        // n_local experts of this cut, plus the zero expert if the mask
                        // arm asked for one. `shard_resident` is checked against the
                        // observed bytes, so the plan has to include the sentinel.
                        llama_tp_weights_note_plan((uint64_t) ggml_nbytes(tp_full),
                                                   (uint64_t) tp_sh.dst_expert_bytes
                                                       * (uint64_t) (tp_sh.n_local + tp_sh.sentinel));
"""

V18_LOCAL_OLD = """                        tp_sh.n_local  = tp_nexp;   // every expert, half of each
"""
V18_LOCAL_NEW = """                        tp_sh.n_local  = tp_nexp;   // every expert, half of each
                        // E3 R43: mode 3 keeps one rank's run of experts, each cut on
                        // n_ff. `n_local` is what the graph's mask remaps into, so it
                        // has to be the run length, and `expert_lo` is the file offset
                        // of that run.
                        if (llama_tp_shard_mode() == 3) {
                            tp_sh.n_local   = tp_nexp / (int64_t) tp_w;
                            tp_sh.expert_lo = (int64_t) tp_r * tp_sh.n_local;
                        }
"""

V18_REFUSE_OLD = """                    } else {
                        LLAMA_LOG_WARN("%s: TP nff shard wants %s but cannot (n_ff=%lld world=%d "
                                       "blck=%lld)\\n", __func__, tn.str().c_str(),
                                       (long long) tp_full_dim, tp_w, (long long) tp_blck);
                    }
"""
V18_REFUSE_NEW = """                    } else if (llama_tp_shard_mode() == 3) {
                        // Two axes and one of them does not divide: refuse. Loading this
                        // tensor whole would leave a full expert matrix in a graph that
                        // remaps ids into a local run, and the AllReduce would then add
                        // the two ranks' full contributions — a plausible, wrong answer.
                        throw std::runtime_error(format(
                            "TP two-axis shard: cannot cut '%s' on both axes "
                            "(experts=%lld world=%d n_ff=%lld n_ff/world=%lld blck=%lld)",
                            tn.str().c_str(), (long long) tp_nexp, tp_w,
                            (long long) tp_full_dim, (long long) tp_nloc, (long long) tp_blck));
                    } else {
                        LLAMA_LOG_WARN("%s: TP nff shard wants %s but cannot (n_ff=%lld world=%d "
                                       "blck=%lld)\\n", __func__, tn.str().c_str(),
                                       (long long) tp_full_dim, tp_w, (long long) tp_blck);
                    }
"""

V18_META_OLD = """        if (tp_sh->axis == 0) {
            tp_meta.ne[2] = tp_sh->n_local + tp_sh->sentinel;  // E3 R42: +1 if sentinel
        } else if (tp_sh->axis == 1) {
            tp_meta.ne[1] = tp_sh->n_dim_local;
        } else {
            tp_meta.ne[0] = tp_sh->n_dim_local;
        }
"""
V18_META_NEW = """        if (tp_sh->axis == 0) {
            tp_meta.ne[2] = tp_sh->n_local + tp_sh->sentinel;  // E3 R42: +1 if sentinel
        } else if (tp_sh->axis == 1) {
            tp_meta.ne[1] = tp_sh->n_dim_local;
            tp_meta.ne[2] = tp_sh->n_local + tp_sh->sentinel;  // E3 R43: both axes cut
        } else {
            tp_meta.ne[0] = tp_sh->n_dim_local;
            tp_meta.ne[2] = tp_sh->n_local + tp_sh->sentinel;  // E3 R43: both axes cut
        }
"""

V18_LOOP_OLD = """                for (int64_t tp_e = 0; tp_e < tp_sh->n_expert; ++tp_e) {
                    const size_t tp_base = weight->offs + (size_t) tp_e * tp_sh->src_expert_bytes;
"""
V18_LOOP_NEW = """                // E3 R43: `n_local` is every expert on mode 2 and this rank's run on
                // mode 3, so one loop serves both; only the file side of the offset
                // moves, by `expert_lo`. The destination stays `tp_e`, because the
                // tensor this rank allocated only has its own run in it.
                for (int64_t tp_e = 0; tp_e < tp_sh->n_local; ++tp_e) {
                    const size_t tp_base = weight->offs +
                        (size_t) (tp_sh->expert_lo + tp_e) * tp_sh->src_expert_bytes;
"""

# The graph side is three lines: which axis the mode variable says, what counts as
# "the tensors are already the views" (2 or 3), and the v4 view guard, which must be
# off for both load-time halves.
V18_AXIS_OLD = "    g_tp_shard.axis  = shard_experts == 2 ? 2 : 0;  // E3 R4 v8\n"
V18_AXIS_NEW = ("    g_tp_shard.axis  = shard_experts == 2 ? 2 : (shard_experts == 3 ? 3 : 0);"
                "  // E3 R4 v8 / R43: 3 = both axes\n")

V18_TPPRE_OLD = ("    const bool tp_pre = g_tp_shard.axis == 2 && g_tp.world > 1 && "
                 "g_tp.fn != nullptr;  // E3 R36 tp_pre\n")
V18_TPPRE_NEW = ("    // E3 R43: axis 3 (experts *and* n_ff) is a load-time half as well, so it takes\n"
                 "    // the same branch; the shapes below are checked the same way.\n"
                 "    const bool tp_pre = g_tp_shard.axis >= 2 && g_tp.world > 1 && "
                 "g_tp.fn != nullptr;  // E3 R36 tp_pre\n")

V18_SLICE_OLD = "        g_tp_shard.axis != 2 &&  // E3 R4 v8: never slice a load-time half\n"
V18_SLICE_NEW = "        g_tp_shard.axis == 0 &&  // E3 R43: 2 and 3 are both load-time halves\n"


def patch_v18_loader_h(text: str) -> str:
    if "expert_lo" in text:
        return text
    if text.count(V18_LOADER_H_OLD) != 1:
        raise SystemExit("llama-model-loader.h: v18 tp_shard anchor matched %d times"
                         % text.count(V18_LOADER_H_OLD))
    return text.replace(V18_LOADER_H_OLD, V18_LOADER_H_NEW, 1)


def patch_v18_loader_cpp(text: str) -> str:
    if MARK_V18 in text:
        return text
    for old, new, what in (
        (V18_MODE_OLD,   V18_MODE_NEW,   "n_ff branch test"),
        (V18_GUARD_OLD,  V18_GUARD_NEW,  "n_ff plan condition"),
        (V18_LOCAL_OLD,  V18_LOCAL_NEW,  "expert run"),
        (V18_PLAN_OLD,   V18_PLAN_NEW,   "plan ledger + sentinel"),
        (V18_REFUSE_OLD, V18_REFUSE_NEW, "refusal"),
        (V18_META_OLD,   V18_META_NEW,   "created ne[]"),
        (V18_LOOP_OLD,   V18_LOOP_NEW,   "assemble loop"),
    ):
        if text.count(old) != 1:
            raise SystemExit("llama-model-loader.cpp: v18 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


def patch_v18_gc(text: str) -> str:
    if "E3 R4 v8 / R43" in text:
        return text
    for old, new, what in ((V18_AXIS_OLD,  V18_AXIS_NEW,  "axis from the mode"),
                           (V18_TPPRE_OLD, V18_TPPRE_NEW, "tp_pre"),
                           (V18_SLICE_OLD, V18_SLICE_NEW, "v4 view guard")):
        if text.count(old) != 1:
            raise SystemExit("llama-graph.cpp: v18 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


# ── v19 (round 44): the route check covers every row, and why round 39's gap existed ──
# Round 39 turned the router dump into a join with MOE_TRACE and declared one gap: a
# prompt ubatch of more than one token could not be joined. Row 0 matched, rows 1..4 did
# not, so 75 of 316 rows were covered only by the remap identity (round 41 re-measured
# 348 rows with the same 75 uncovered). Two mechanisms, both found this round:
#
#  (1) The dump named rows by their *index* and the trace by `token_pos`. v19 prints the
#      position itself, i.e. `tok=`, so the join key is the token.
#  (2) The trace read the router ids tensor as if it were contiguous.
#      `ggml_argsort_top_k()` returns a ggml_view_4d of the full argsort result: a
#      token's slots are 4 bytes apart, two tokens are n_expert*4 apart, and
#      `ggml_backend_tensor_get(t, buf, 0, n*4)` copies memory contiguously, ignoring
#      nb[]. Rows >= 1 of a multi-token ubatch were read out of the middle of token 0's
#      argsort row — row 0 was right, which is exactly the signature rounds 39/41
#      recorded as "the row index is not a valid join key". Measured on the first v19
#      leg: prompt rows 0 joined, 1..4 did not, and the last layer's *cropped* row (one
#      output token) joined. So the fix belongs in the trace reader, and the positions
#      have to be per execution.
#
# Round 44's first v19 attempt put the positions on the mask object. That is wrong for a
# reason the deployment makes unavoidable: `llama_context::process_ubatch` reuses the
# previous graph whenever `res->can_reuse(gparams)` (llama-context.cpp), so the mask is
# built once and then executed for many ubatches. Measured: every decode step after the
# prompt printed tok=0, i.e. the *first* ubatch's position. Hence the positions live in
# a process-global filled per execution from llama-context.cpp, next to graph_compute.
#
# Files: llama.h (declaration), llama-graph.cpp (global + setter + dump columns),
# llama-context.cpp (the per-execution call), llama-moe-trace.h (walk nb[] when copying).
# The dump's `sent=` column is new too: without it the checker cannot tell a `both` arm's
# zero from the sentinel arm's 32, and it flagged 347/348 rows as bad remaps on the first
# sentinel leg it ever saw.
MARK_V19 = "E3 R44"

# (a) llama.h — the declaration, next to the other two the loader and runner ask for.
V19_H_OLD = """    LLAMA_API int llama_tp_mask_mode(void);
    LLAMA_API int llama_tp_shard_sentinel(void);
"""
V19_H_NEW = """    LLAMA_API int llama_tp_mask_mode(void);
    LLAMA_API int llama_tp_shard_sentinel(void);
    // E3 R44: the positions of the ubatch being computed, so the router dump can name
    // the token each row belongs to. Per *execution*: a graph is reused for every
    // ubatch of the same shape, so anything captured at build time is stale.
    LLAMA_API void llama_tp_ubatch_pos(const int32_t * pos, const int8_t * output,
                                       int64_t n_tokens, int64_t n_pos);
"""

# (b) llama-graph.cpp — the global, its setter, and the two dump columns.
V19_G_OLD = """static std::vector<std::unique_ptr<llama_tp_shard_mask>> g_tp_masks;
static uint64_t g_tp_esh_layers = 0;
"""
V19_G_NEW = """static std::vector<std::unique_ptr<llama_tp_shard_mask>> g_tp_masks;
static uint64_t g_tp_esh_layers = 0;

// E3 R44: the ubatch that is being computed right now, for the dump's token column.
// Filled per execution from llama-context.cpp next to graph_compute, because a graph is
// *reused* for every ubatch of the same shape (`res->can_reuse(gparams)`): round 44's
// first attempt stored these on the mask object (built once) and every decode step after
// a 5-token prompt printed tok=0. Unconditional — it is n_tokens ints, and gating it on
// TP_SHARD_DBG would make a dump leg print tok=-1 for the wrong reason.
static std::vector<int32_t> g_tp_pos;      // positions of every token in the ubatch
static std::vector<int32_t> g_tp_pos_out;  // ... only those flagged as output rows
static int64_t              g_tp_n_tokens = 0;

void llama_tp_ubatch_pos(const int32_t * pos, const int8_t * output,
                         int64_t n_tokens, int64_t n_pos) {
    const int64_t stride = n_pos > 0 ? n_pos : 1;
    g_tp_n_tokens = n_tokens > 0 ? n_tokens : 0;
    g_tp_pos.clear();
    g_tp_pos_out.clear();
    if (pos == nullptr) {
        return;
    }
    g_tp_pos.reserve((size_t) g_tp_n_tokens);
    g_tp_pos_out.reserve((size_t) g_tp_n_tokens);
    for (int64_t t = 0; t < g_tp_n_tokens; ++t) {
        const int32_t p = (int32_t) pos[t * stride];  // M-RoPE: n_pos per token, take 0
        g_tp_pos.push_back(p);
        if (output == nullptr || output[t] != 0) {
            g_tp_pos_out.push_back(p);
        }
    }
}
"""

V19_HDR_OLD = """    std::string s = format("TP_SHARD_DBG step=%lld layer=%d ne=%lldx%lld base=%d n_local=%d",
                           step, (int) m->layer,
                           (long long) a->ne[0], (long long) a->ne[1],
                           (int) m->base, (int) m->n_local);
"""
V19_HDR_NEW = """    // E3 R44: `sent=` tells the checker what a foreign id was pointed at (0 on the mask
    // arms, n_local on the sentinel arm); without it every foreign slot on a sentinel leg
    // looks like a bad remap. `n_pos=` is the ubatch's token count, not this node's rows:
    // the last layer is cropped to the output rows, and the second vector is that case.
    std::string s = format("TP_SHARD_DBG step=%lld layer=%d ne=%lldx%lld base=%d n_local=%d sent=%d n_pos=%lld n_row=%lld",
                           step, (int) m->layer,
                           (long long) a->ne[0], (long long) a->ne[1],
                           (int) m->base, (int) m->n_local, (int) m->sentinel,
                           (long long) g_tp_pos.size(), (long long) a->ne[1]);
    const std::vector<int32_t> * tp_tokv = nullptr;
    if ((int64_t) g_tp_pos.size() == a->ne[1]) {
        tp_tokv = &g_tp_pos;           // the node kept every token of the ubatch
    } else if ((int64_t) g_tp_pos_out.size() == a->ne[1]) {
        tp_tokv = &g_tp_pos_out;       // cropped to the output rows (last layer)
    }
"""

V19_ROW_OLD = """        s += format(" row=%lld in=", (long long) r);
"""
V19_ROW_NEW = """        // E3 R44: the token this row belongs to. -1 means neither the ubatch's row list
        // nor its output-row list has this many entries, which the checker counts as
        // "not joinable" instead of a match.
        const int32_t tp_tok = tp_tokv != nullptr ? (*tp_tokv)[(size_t) r] : -1;
        s += format(" row=%lld tok=%d in=", (long long) r, (int) tp_tok);
"""

# (c) llama-context.cpp — the per-execution call, immediately before the compute.
V19_CX_OLD = """    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
"""
V19_CX_NEW = """    // E3 R44: hand the router dump the positions of the ubatch *about to be computed*.
    // This is the only per-execution point both a fresh and a reused graph pass through;
    // build_moe_ffn runs once per graph, not per ubatch.
    llama_tp_ubatch_pos(ubatch.pos, ubatch.output, (int64_t) ubatch.n_tokens,
                        (int64_t) ubatch.n_pos);

    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
"""

# (d) llama-moe-trace.h — walk nb[] when copying the router ids/weights.
V19_MT_OLD = """    if (t == r->sel) {
        r->host_sel.resize((size_t) r->n_expert_used * (size_t) r->n_tokens);
        ggml_backend_tensor_get(t, r->host_sel.data(), 0,
                                r->host_sel.size() * sizeof(int32_t));
        r->sel_ready = true;
    } else {
        r->host_w.resize((size_t) r->n_expert_used * (size_t) r->n_tokens);
        ggml_backend_tensor_get(t, r->host_w.data(), 0,
                                r->host_w.size() * sizeof(float));
        r->w_ready = true;
    }
"""
V19_MT_NEW = """    // E3 R44: `t` can be a *view*. ggml_argsort_top_k() returns a ggml_view_4d of the
    // full argsort result: one token's n_expert_used slots are 4 bytes apart, two tokens
    // are n_expert*4 apart, and ggml_backend_tensor_get() copies the tensor's memory
    // contiguously — it has no notion of nb[]. So rows >= 1 of a multi-token ubatch were
    // read out of the middle of token 0's argsort row. Row 0 was correct, and every
    // single-token ubatch was correct, which is why only the prompt rows failed to join
    // (rounds 39/41 recorded that as "the row index is not a valid join key"). Copy row
    // by row at the tensor's own stride instead.
    const size_t tp_row_stride = (size_t) (t->ne[2] > 1 ? t->nb[2] : t->nb[1]);
    if (t == r->sel) {
        r->host_sel.resize((size_t) r->n_expert_used * (size_t) r->n_tokens);
        for (int64_t it = 0; it < r->n_tokens; ++it) {
            ggml_backend_tensor_get(t,
                (char *) r->host_sel.data() + (size_t) it * (size_t) r->n_expert_used * sizeof(int32_t),
                (size_t) it * tp_row_stride, (size_t) r->n_expert_used * sizeof(int32_t));
        }
        r->sel_ready = true;
    } else {
        r->host_w.resize((size_t) r->n_expert_used * (size_t) r->n_tokens);
        for (int64_t it = 0; it < r->n_tokens; ++it) {
            ggml_backend_tensor_get(t,
                (char *) r->host_w.data() + (size_t) it * (size_t) r->n_expert_used * sizeof(float),
                (size_t) it * tp_row_stride, (size_t) r->n_expert_used * sizeof(float));
        }
        r->w_ready = true;
    }
"""


def patch_v19_h(text: str) -> str:
    """llama.h: declare the per-ubatch position hand-off."""
    if "llama_tp_ubatch_pos" in text:
        return text
    if text.count(V19_H_OLD) != 1:
        raise SystemExit("llama.h: v19 anchor matched %d times" % text.count(V19_H_OLD))
    return text.replace(V19_H_OLD, V19_H_NEW, 1)


def patch_v19_gc(text: str) -> str:
    """llama-graph.cpp: the dump carries each row's token position and the sentinel id."""
    if MARK_V19 in text:
        return text
    for old, new, what in ((V19_G_OLD,   V19_G_NEW,   "position global"),
                           (V19_HDR_OLD, V19_HDR_NEW, "dump header"),
                           (V19_ROW_OLD, V19_ROW_NEW, "dump row")):
        n = text.count(old)
        if n != 1:
            raise SystemExit("llama-graph.cpp: v19 %s anchor matched %d times" % (what, n))
        text = text.replace(old, new, 1)
    return text


def patch_v19_cx(text: str) -> str:
    """llama-context.cpp: set the positions per execution, before graph_compute."""
    if "llama_tp_ubatch_pos" in text:
        return text
    if text.count(V19_CX_OLD) != 1:
        raise SystemExit("llama-context.cpp: v19 anchor matched %d times"
                         % text.count(V19_CX_OLD))
    return text.replace(V19_CX_OLD, V19_CX_NEW, 1)


def patch_v19_mt(text: str) -> str:
    """llama-moe-trace.h: copy a strided router-ids/weights view row by row."""
    if "tp_row_stride" in text:
        return text
    if text.count(V19_MT_OLD) != 1:
        raise SystemExit("llama-moe-trace.h: v19 anchor matched %d times"
                         % text.count(V19_MT_OLD))
    return text.replace(V19_MT_OLD, V19_MT_NEW, 1)


MARK_V20 = "E3 R45"

# Round 45 closes round 41's other half. Round 42 showed that *any* arm whose ids change is
# dominated by something else: `idsidle` (every slot at expert 0) ran 1.53 ms/token faster
# than the control because the eight expert GEMMs of a layer then read one weight matrix
# instead of eight. So the price of "the op the GEMM indexes with" (65.6 µs/layer) could not
# be split by changing what that op computes. These three arms change nothing it computes:
#
#   xop / xop3  the remap op *again*, same input, same body, expanded into the graph and
#               read by nothing. ggml executes every node in the graph, so what these cost
#               cannot be a wait — that is the "one crossing" unit price, one and three
#               times, and the slope is a check on the per-op reading.
#   order       the same two ops, same bodies, same answer, with the ids op put in the graph
#               *before* the mask chain. If the rest of the 65.6 were "the GEMM waits for
#               the crossing", dispatch order is the only knob that moves it without touching
#               what the GEMM reads — so this arm is the direct test of that reading.
#
# The extra op calls a body-identical callback *without* the R39 dump, so an instrumented leg
# still prints one dump row per layer and the route check's counts do not move with the arm.
V20_ENUM_OLD = V17_ENUM_NEW
V20_ENUM_NEW = """    LLAMA_TP_MASK_MASKIDLE = 2,  // both ops, mask body is `1` -- wrong by design
    LLAMA_TP_MASK_SENTINEL = 3,  // v17: a zero expert absorbs foreign ids, one op
    LLAMA_TP_MASK_INGRAPH  = 4,  // v17: the mask is ggml arithmetic, no custom op
    LLAMA_TP_MASK_IDSIDLE  = 5,  // v17: the remap body is a constant -- wrong by design
    LLAMA_TP_MASK_XOP1     = 6,  // v20: sentinel + one remap op nothing reads
    LLAMA_TP_MASK_XOP3     = 7,  // v20: sentinel + three remap ops nothing reads
    LLAMA_TP_MASK_ORDER    = 8,  // v20: both ops, the ids op is dispatched first
};

// E3 R45: how many *extra* remap ops an arm adds per layer. The note line and the graph
// block both ask this, so an arm cannot print one number and build another.
static int llama_tp_mask_xops(int mode) {
    return mode == LLAMA_TP_MASK_XOP3 ? 3 : (mode == LLAMA_TP_MASK_XOP1 ? 1 : 0);
}
"""

V20_PARSE_OLD = V17_PARSE_NEW
V20_PARSE_NEW = """        if (e != nullptr && e[0] == 'i' && e[1] == 'd' && e[2] == 'l') {
            m = LLAMA_TP_MASK_MASKIDLE;
        }
        // E3 R42: three names that cannot be told apart by prefix — `idsidle` starts
        // with "ids" exactly like the v16 arm does. Compared whole, and appended after
        // the v16 compares so a tree that already carries v16 keeps its answers and the
        // new names can only ever upgrade them.
        if (e != nullptr) {
            const std::string v(e);
            if (v == "sentinel" || v == "sent") {
                m = LLAMA_TP_MASK_SENTINEL;
            } else if (v == "ingraph" || v == "graph") {
                m = LLAMA_TP_MASK_INGRAPH;
            } else if (v == "idsidle" || v == "idsid") {
                m = LLAMA_TP_MASK_IDSIDLE;
            } else if (v == "xop" || v == "xop1") {
                m = LLAMA_TP_MASK_XOP1;
            } else if (v == "xop3") {
                m = LLAMA_TP_MASK_XOP3;
            } else if (v == "order") {
                m = LLAMA_TP_MASK_ORDER;
            }
        }
    }
    return m;
}

// E3 R42: the loader's half of the sentinel arm. It has to know, at create_tensor
// time, whether the expert tensors are one expert wider — long before any graph
// exists. The enum stays in this file; the loader only needs the yes/no, and a
// second copy of the enum in a C header would have to be kept in sync by hand.
//
// E3 R45: the extra-op arms ride on the same zero expert (a foreign id is pointed at
// it), so they answer yes here too — otherwise they would index one expert past a
// tensor that was never widened, i.e. measure an out-of-bounds read.
int llama_tp_shard_sentinel(void) {
    const int m = llama_tp_mask_mode();
    return (m == LLAMA_TP_MASK_SENTINEL || m == LLAMA_TP_MASK_XOP1 ||
            m == LLAMA_TP_MASK_XOP3) ? 1 : 0;
}
"""

V20_NOTE_OLD = V17_NOTE_NEW
V20_NOTE_NEW = """    // E3 R42: the name has to be the arm that ran, and `gops` has to be non-zero on
    // the in-graph arm — a silent fallback would make an arm measure its neighbour,
    // which is the failure round 41's own gate caught in v16.0.
    const char * tp_name =
        mode == LLAMA_TP_MASK_IDS_ONLY ? "ids" :
        mode == LLAMA_TP_MASK_MASKIDLE ? "maskidle" :
        mode == LLAMA_TP_MASK_SENTINEL ? "sentinel" :
        mode == LLAMA_TP_MASK_INGRAPH  ? "ingraph" :
        mode == LLAMA_TP_MASK_IDSIDLE  ? "idsidle" :
        mode == LLAMA_TP_MASK_XOP1     ? "xop" :
        mode == LLAMA_TP_MASK_XOP3     ? "xop3" :
        mode == LLAMA_TP_MASK_ORDER    ? "order" : "both";
    // E3 R45: `order` has two ops like `both`; the extra-op arms have one op the GEMM
    // reads plus `xops` it does not, and `xops` is what the gate reads back.
    const int tp_ops  = (mode == LLAMA_TP_MASK_BOTH || mode == LLAMA_TP_MASK_MASKIDLE ||
                         mode == LLAMA_TP_MASK_ORDER) ? 2 : 1;
    const int tp_gops = mode == LLAMA_TP_MASK_INGRAPH ? 9 : 0;
    LLAMA_LOG_WARN("TP_MASK_MODE mode=%s ops=%d gops=%d xops=%d first_layer=%d\\n",
                   tp_name, tp_ops, tp_gops, llama_tp_mask_xops(mode), il);
"""

V20_NODUMP_OLD = """static void llama_tp_shard_ids_zero_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
"""
V20_NODUMP_NEW = """// E3 R45: the extra-op arms' body. Byte for byte the remap op's arithmetic, minus the
// R39 dump row: a dump line per extra op would move the route check's counts with the
// arm, and this round's arms must not touch anything the gates count.
static void llama_tp_shard_ids_nodump_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
                                         int ith, int nth, void * ud) {
    (void) nth;
    if (ith != 0) {
        return;
    }
    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    llama_tp_shard_map(a, dst, m, false);
    // Once per process, so a leg's log proves the node was *executed* — an unconsumed
    // node that the scheduler dropped would otherwise read as "one op is free".
    static bool tp_said = false;
    if (!tp_said) {
        tp_said = true;
        LLAMA_LOG_WARN("TP_MASK_XOP ran=1 layer=%d\\n", (int) m->layer);
    }
}

static void llama_tp_shard_ids_zero_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
"""

V20_SHAPE_OLD = """        const int64_t tp_nexp_local = g_tp_shard.n_local +
            (llama_tp_mask_mode() == LLAMA_TP_MASK_SENTINEL ? 1 : 0);
"""
V20_SHAPE_NEW = """        // E3 R45: one source of truth for "was this tensor widened". The extra-op arms
        // ride on the same zero expert, and asking the enum here instead of the loader's
        // own question is what let the first smoke leg build 33-expert tensors while this
        // check expected 32: every MoE layer then fell back to "left whole", the GEMM
        // indexed a 33-wide tensor with global ids 0..63, and both GPUs took a memory
        // fault in quantize_mmq_q8_1 (no mask line, CLI_RC=143, 0.9 s of run then a hang).
        const int64_t tp_nexp_local = g_tp_shard.n_local +
            (llama_tp_shard_sentinel() != 0 ? 1 : 0);
"""

V20_BLOCK_OLD = V17_BLOCK_NEW
V20_BLOCK_NEW = """            // E3 R42/R45: TP_MASK_OPS picks how a foreign id is cancelled (see the enum at
            // the top of this file). `tp_own` is built from the *original* ids, so the
            // mask reads what v6 read; the arms that need no mask leave it null.
            const int tp_mask_mode = llama_tp_mask_mode();
            llama_tp_mask_note(tp_mask_mode, il);
            const int     tp_xops    = llama_tp_mask_xops(tp_mask_mode);
            ggml_tensor * tp_ids_src = selected_experts;   // E3 R45: what v6 read
            // E3 R42: in the sentinel family a foreign id is pointed at the zero expert
            // instead of multiplied away; every other arm masks it.
            if (tp_mask_mode == LLAMA_TP_MASK_SENTINEL || tp_xops > 0) {
                tp_m->sentinel = (int32_t) tp_m->n_local;
            } else {
                tp_m->sentinel = -1;
            }
            // E3 R45: `order` builds the ids op first and puts it in the graph before the
            // mask chain — the same two ops, the same bodies, the same answer, the
            // opposite dispatch order. This is the one knob that can move "the GEMM waits
            // for the crossing" without changing what the GEMM reads.
            ggml_tensor * tp_ids = nullptr;
            int tp_ids_node = -1;
            if (tp_mask_mode == LLAMA_TP_MASK_ORDER) {
                tp_ids = ggml_map_custom1(ctx0, tp_ids_src, llama_tp_shard_ids_cb, 1, tp_m);
                ggml_build_forward_expand(gf, tp_ids);
                tp_ids_node = (int) ggml_graph_n_nodes(gf);
            }
            ggml_tensor * tp_own = nullptr;
            if (tp_mask_mode == LLAMA_TP_MASK_INGRAPH) {
                // E3 R42 (b): the same 0/1 indicator, computed on whatever backend the
                // ids already live on. The two thresholds cannot be `ggml_new_f32()`
                // constants — llama.cpp builds graphs in a `no_alloc` context and that
                // helper aborts there ("GGML_ASSERT(!ggml_get_no_alloc(ctx)) failed",
                // round 42's first in-graph leg crashed exactly like this), so they are
                // generated by `ggml_arange`, which takes its values as op parameters and
                // materialises them at execution. step(x) is 1 for x > 0, and the ids are
                // integers while both thresholds are half-integers, so `step(id-base+0.5)
                // - step(id-base-n+0.5)` is 1 exactly on [base, base+n) and 0 outside.
                ggml_tensor * tp_idsf = ggml_cast(ctx0, tp_ids_src, GGML_TYPE_F32);
                ggml_tensor * tp_c1 = ggml_arange(ctx0, (float) tp_m->base - 0.5f,
                                                  (float) tp_m->base + 0.5f, 1.0f);
                ggml_tensor * tp_c2 = ggml_arange(ctx0, (float) (tp_m->base + tp_m->n_local) - 0.5f,
                                                  (float) (tp_m->base + tp_m->n_local) + 0.5f, 1.0f);
                ggml_tensor * tp_lo = ggml_step(ctx0, ggml_sub(ctx0, tp_idsf, tp_c1));
                ggml_tensor * tp_hi = ggml_step(ctx0, ggml_sub(ctx0, tp_idsf, tp_c2));
                tp_own = ggml_sub(ctx0, tp_lo, tp_hi);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            } else if (tp_mask_mode == LLAMA_TP_MASK_MASKIDLE) {
                tp_own = ggml_map_custom1(ctx0, tp_ids_src, llama_tp_shard_ones_cb,
                                          1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            } else if (tp_mask_mode == LLAMA_TP_MASK_BOTH ||
                       tp_mask_mode == LLAMA_TP_MASK_ORDER) {
                tp_own = ggml_map_custom1(ctx0, tp_ids_src,
                                          llama_tp_shard_inrange_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            }
            if (tp_ids == nullptr) {
                tp_ids = ggml_map_custom1(
                    ctx0, tp_ids_src,
                    tp_mask_mode == LLAMA_TP_MASK_IDSIDLE ? llama_tp_shard_ids_zero_cb
                                                          : llama_tp_shard_ids_cb, 1, tp_m);
            }
            selected_experts = tp_ids;
            // E3 R45: the extra-op arms. The op the GEMM indexes with, once more (or three
            // times), on the same input and into a tensor nothing reads. ggml executes
            // every node in the graph, and `ggml_build_forward_expand` is what puts them
            // there — so this is a price, not a wait.
            for (int tp_i = 0; tp_i < tp_xops; ++tp_i) {
                ggml_tensor * tp_x = ggml_map_custom1(ctx0, tp_ids_src,
                                                      llama_tp_shard_ids_nodump_cb, 1, tp_m);
                cb(tp_x, "ffn_moe_ids_extra", il);
                ggml_build_forward_expand(gf, tp_x);
            }
            if (tp_own != nullptr) {
                weights = ggml_mul(ctx0, weights, tp_own);
                cb(weights, "ffn_moe_weights_sharded", il);
                ggml_build_forward_expand(gf, weights);
                if (tp_mask_mode == LLAMA_TP_MASK_ORDER) {
                    LLAMA_LOG_WARN("TP_MASK_ORDER layer=%d ids_node=%d own_node=%d xops=%d\\n",
                                   il, tp_ids_node, (int) ggml_graph_n_nodes(gf), tp_xops);
                }
            }
"""


def patch_v20_gc(text: str) -> str:
    """llama-graph.cpp: two arms that price the remap op without changing its answer."""
    if MARK_V20 in text:
        return text
    for old, new, what in (
        (V20_ENUM_OLD, V20_ENUM_NEW, "mask enum"),
        (V20_PARSE_OLD, V20_PARSE_NEW, "mask mode parse"),
        (V20_NOTE_OLD, V20_NOTE_NEW, "mask mode line"),
        (V20_NODUMP_OLD, V20_NODUMP_NEW, "extra-op body"),
        (V20_SHAPE_OLD, V20_SHAPE_NEW, "shard shape check"),
        (V20_BLOCK_OLD, V20_BLOCK_NEW, "mask block"),
    ):
        n = text.count(old)
        if n != 1:
            raise SystemExit("llama-graph.cpp: v20 %s anchor matched %d times" % (what, n))
        text = text.replace(old, new, 1)
    return text + "\n// " + MARK_V20 + ": TP_MASK_OPS = xop | xop3 | order (price, not wait).\n"


MARK_V21 = "E3 R46"

# Round 46 closes the one corner rounds 42 and 45 both left open: every previous arm either
# paid the crossing (both/sentinel/xop/xop3/order) or removed it by *also* changing something
# else (ingraph replaced the mask op with nine nodes and added a weights multiply; xop priced
# an op nobody reads). `sgraph` is the sentinel's decision computed on the ids themselves:
#
#   * in range  -> id - base
#   * foreign   -> the zero expert the loader allocated (n_local)
#
# which is exactly `llama_tp_shard_map`'s sentinel branch, expressed with five ggml ops the
# accelerator claims. The point is not the arithmetic, it is the *placement*: a custom op can
# only run on the CPU backend (GGML_OP_MAP_CUSTOM1 is in ggml-cpu.c alone), so the sentinel arm
# makes every MoE layer a graph split — the ids go to the host and come back before the expert
# GEMM can be dispatched. This arm has no custom op on that path at all.
#
# The constants are the trap. `ggml_new_f32()` aborts in a no_alloc graph (round 42's first
# in-graph leg), `ggml_arange` builds a *tensor* (a second backend's node if that tensor is
# wanted where it was made), while `ggml_scale` / `ggml_scale_bias` / `ggml_clamp` take their
# values as op parameters. So the chain uses only those, and integer ids keep the indicator
# exact: p = clamp(x,0,nl), neg = -clamp(x,-1,0) is 1 exactly when x <= -1, and
# p + (nl-p)*neg is nl below, x inside, nl above.
V21_ENUM_OLD = """    LLAMA_TP_MASK_ORDER    = 8,  // v20: both ops, the ids op is dispatched first
};"""
V21_ENUM_NEW = """    LLAMA_TP_MASK_ORDER    = 8,  // v20: both ops, the ids op is dispatched first
    LLAMA_TP_MASK_SGRAPH   = 9,  // v21: the sentinel remap as graph arithmetic, no op
};"""

V21_PARSE_OLD = """            } else if (v == "order") {
                m = LLAMA_TP_MASK_ORDER;
            }"""
V21_PARSE_NEW = """            } else if (v == "order") {
                m = LLAMA_TP_MASK_ORDER;
            } else if (v == "sgraph") {
                m = LLAMA_TP_MASK_SGRAPH;
            }"""

# The loader's question decides whether the expert tensors are one expert wider. `sgraph`
# rides on the same zero expert as `sentinel`/`xop` — ask the loader's own function, never a
# second copy of the enum (round 45's first build did that and faulted both GPUs).
V21_SENT_OLD = """    return (m == LLAMA_TP_MASK_SENTINEL || m == LLAMA_TP_MASK_XOP1 ||
            m == LLAMA_TP_MASK_XOP3) ? 1 : 0;"""
V21_SENT_NEW = """    return (m == LLAMA_TP_MASK_SENTINEL || m == LLAMA_TP_MASK_XOP1 ||
            m == LLAMA_TP_MASK_XOP3 || m == LLAMA_TP_MASK_SGRAPH) ? 1 : 0;"""

V21_NOTE_OLD = """        mode == LLAMA_TP_MASK_ORDER    ? "order" : "both";
    // E3 R45: `order` has two ops like `both`; the extra-op arms have one op the GEMM
    // reads plus `xops` it does not, and `xops` is what the gate reads back.
    const int tp_ops  = (mode == LLAMA_TP_MASK_BOTH || mode == LLAMA_TP_MASK_MASKIDLE ||
                         mode == LLAMA_TP_MASK_ORDER) ? 2 : 1;
    const int tp_gops = mode == LLAMA_TP_MASK_INGRAPH ? 9 : 0;"""
V21_NOTE_NEW = """        mode == LLAMA_TP_MASK_ORDER    ? "order" :
        mode == LLAMA_TP_MASK_SGRAPH   ? "sgraph" : "both";
    // E3 R45: `order` has two ops like `both`; the extra-op arms have one op the GEMM
    // reads plus `xops` it does not, and `xops` is what the gate reads back.
    // E3 R46: `sgraph` has *zero* custom ops — the gate reads `ops=0` back, so an arm that
    // fell back to the callback cannot pass as the one that removed it.
    const int tp_ops  = mode == LLAMA_TP_MASK_SGRAPH ? 0 :
                        ((mode == LLAMA_TP_MASK_BOTH || mode == LLAMA_TP_MASK_MASKIDLE ||
                          mode == LLAMA_TP_MASK_ORDER) ? 2 : 1);
    const int tp_gops = (mode == LLAMA_TP_MASK_INGRAPH ||
                         mode == LLAMA_TP_MASK_SGRAPH) ? 9 : 0;"""

V21_FLAG_OLD = """            if (tp_mask_mode == LLAMA_TP_MASK_SENTINEL || tp_xops > 0) {
                tp_m->sentinel = (int32_t) tp_m->n_local;"""
V21_FLAG_NEW = """            if (tp_mask_mode == LLAMA_TP_MASK_SENTINEL ||
                tp_mask_mode == LLAMA_TP_MASK_SGRAPH || tp_xops > 0) {
                tp_m->sentinel = (int32_t) tp_m->n_local;"""

V21_BLOCK_OLD = """            ggml_tensor * tp_own = nullptr;
            if (tp_mask_mode == LLAMA_TP_MASK_INGRAPH) {"""
V21_BLOCK_NEW = """            // E3 R46: `sgraph` — the sentinel's remap as ggml arithmetic on the ids. Same
            // decision as the callback (in range -> id-base, foreign -> the zero expert),
            // same answer, but no custom op, so no graph split: GGML_OP_MAP_CUSTOM1 is
            // claimed by ggml-cpu alone, which is what puts the sentinel arm's ids on the
            // host once per layer. See the note at the top of this file for the arithmetic.
            if (tp_mask_mode == LLAMA_TP_MASK_SGRAPH) {
                const float tp_nl = (float) tp_m->n_local;
                ggml_tensor * tp_idsf = ggml_cast(ctx0, tp_ids_src, GGML_TYPE_F32);
                ggml_tensor * tp_x    = ggml_scale_bias(ctx0, tp_idsf, 1.0f,
                                                        -(float) tp_m->base);
                ggml_tensor * tp_p    = ggml_clamp(ctx0, tp_x, 0.0f, tp_nl);
                ggml_tensor * tp_neg  = ggml_scale(ctx0, ggml_clamp(ctx0, tp_x, -1.0f, 0.0f),
                                                   -1.0f);
                ggml_tensor * tp_q    = ggml_scale_bias(ctx0, tp_p, -1.0f, tp_nl);
                tp_ids = ggml_cast(ctx0, ggml_add(ctx0, tp_p,
                                                  ggml_mul(ctx0, tp_q, tp_neg)),
                                   GGML_TYPE_I32);
                cb(tp_ids, "ffn_moe_ids_sgraph", il);
            }
            ggml_tensor * tp_own = nullptr;
            if (tp_mask_mode == LLAMA_TP_MASK_INGRAPH) {"""


def patch_v21_gc(text: str) -> str:
    """llama-graph.cpp: the sentinel's remap with no custom op anywhere on the ids path."""
    if MARK_V21 in text:
        return text
    for old, new, what in (
        (V21_ENUM_OLD, V21_ENUM_NEW, "mask enum"),
        (V21_PARSE_OLD, V21_PARSE_NEW, "mask mode parse"),
        (V21_SENT_OLD, V21_SENT_NEW, "loader's sentinel question"),
        (V21_NOTE_OLD, V21_NOTE_NEW, "mask mode line"),
        (V21_FLAG_OLD, V21_FLAG_NEW, "sentinel flag"),
        (V21_BLOCK_OLD, V21_BLOCK_NEW, "sgraph block"),
    ):
        n = text.count(old)
        if n != 1:
            raise SystemExit("llama-graph.cpp: v21 %s anchor matched %d times" % (what, n))
        text = text.replace(old, new, 1)
    return text + "\n// " + MARK_V21 + ": TP_MASK_OPS = sgraph (the remap, in the graph).\n"


MARK_V22 = "E3 R47"

# Round 47 closes the one sentence round 46 had to leave as a name. Round 46 removed the
# crossing outright (`sgraph`) and got +0.84 µs/layer, so the mask's −26.44 could not be
# the crossing; it said the price must be `both`'s second act - the `ggml_mul(weights,
# own)` node that rewrites the tensor the expert GEMM consumes - and left that mechanism
# named, not measured. One arm separates the two candidates:
#
#   nomul   the sentinel answer (foreign id -> the loader's zero expert, so the weights
#           need no mask to be right) PLUS the mask node, expanded into the graph and
#           read by nobody. Same body as `both`'s mask, same input ids, same cast and
#           reshape. The only difference from `both` is that `weights` is not multiplied.
#
# So `both − nomul` is the multiply (including the copy of the mask that has to come back
# to the accelerator for it), and `nomul − sentinel` is the CPU node with no consumer -
# the two halves round 46 could not tell apart. `nomul` answers correctly, which is why
# it needs no widening beyond the sentinel question; the deliberate wrong control stays
# `ids` (weights unmasked, foreign ids pointed at local expert 0).
V22_ENUM_OLD = """    LLAMA_TP_MASK_SGRAPH   = 9,  // v21: the sentinel remap as graph arithmetic, no op
};"""
V22_ENUM_NEW = """    LLAMA_TP_MASK_SGRAPH   = 9,  // v21: the sentinel remap as graph arithmetic, no op
    LLAMA_TP_MASK_NOMUL    = 10, // v22: the mask node runs, the weights multiply does not
};"""

V22_PARSE_OLD = """            } else if (v == "sgraph") {
                m = LLAMA_TP_MASK_SGRAPH;
            }"""
V22_PARSE_NEW = """            } else if (v == "sgraph") {
                m = LLAMA_TP_MASK_SGRAPH;
            } else if (v == "nomul") {
                m = LLAMA_TP_MASK_NOMUL;
            }"""

V22_SENT_OLD = """    return (m == LLAMA_TP_MASK_SENTINEL || m == LLAMA_TP_MASK_XOP1 ||
            m == LLAMA_TP_MASK_XOP3 || m == LLAMA_TP_MASK_SGRAPH) ? 1 : 0;"""
V22_SENT_NEW = """    return (m == LLAMA_TP_MASK_SENTINEL || m == LLAMA_TP_MASK_XOP1 ||
            m == LLAMA_TP_MASK_XOP3 || m == LLAMA_TP_MASK_SGRAPH ||
            m == LLAMA_TP_MASK_NOMUL) ? 1 : 0;"""

V22_NOTE_OLD = """    const char * tp_name =
        mode == LLAMA_TP_MASK_IDS_ONLY ? "ids" :
        mode == LLAMA_TP_MASK_MASKIDLE ? "maskidle" :
        mode == LLAMA_TP_MASK_SENTINEL ? "sentinel" :
        mode == LLAMA_TP_MASK_INGRAPH  ? "ingraph" :
        mode == LLAMA_TP_MASK_IDSIDLE  ? "idsidle" :
        mode == LLAMA_TP_MASK_XOP1     ? "xop" :
        mode == LLAMA_TP_MASK_XOP3     ? "xop3" :
        mode == LLAMA_TP_MASK_ORDER    ? "order" :
        mode == LLAMA_TP_MASK_SGRAPH   ? "sgraph" : "both";
    // E3 R45: `order` has two ops like `both`; the extra-op arms have one op the GEMM
    // reads plus `xops` it does not, and `xops` is what the gate reads back.
    // E3 R46: `sgraph` has *zero* custom ops — the gate reads `ops=0` back, so an arm that
    // fell back to the callback cannot pass as the one that removed it.
    const int tp_ops  = mode == LLAMA_TP_MASK_SGRAPH ? 0 :
                        ((mode == LLAMA_TP_MASK_BOTH || mode == LLAMA_TP_MASK_MASKIDLE ||
                          mode == LLAMA_TP_MASK_ORDER) ? 2 : 1);
    const int tp_gops = (mode == LLAMA_TP_MASK_INGRAPH ||
                         mode == LLAMA_TP_MASK_SGRAPH) ? 9 : 0;
    LLAMA_LOG_WARN("TP_MASK_MODE mode=%s ops=%d gops=%d xops=%d first_layer=%d\\n",
                   tp_name, tp_ops, tp_gops, llama_tp_mask_xops(mode), il);"""
V22_NOTE_NEW = """    const char * tp_name =
        mode == LLAMA_TP_MASK_IDS_ONLY ? "ids" :
        mode == LLAMA_TP_MASK_MASKIDLE ? "maskidle" :
        mode == LLAMA_TP_MASK_SENTINEL ? "sentinel" :
        mode == LLAMA_TP_MASK_INGRAPH  ? "ingraph" :
        mode == LLAMA_TP_MASK_IDSIDLE  ? "idsidle" :
        mode == LLAMA_TP_MASK_XOP1     ? "xop" :
        mode == LLAMA_TP_MASK_XOP3     ? "xop3" :
        mode == LLAMA_TP_MASK_ORDER    ? "order" :
        mode == LLAMA_TP_MASK_NOMUL    ? "nomul" :
        mode == LLAMA_TP_MASK_SGRAPH   ? "sgraph" : "both";
    // E3 R45: `order` has two ops like `both`; the extra-op arms have one op the GEMM
    // reads plus `xops` it does not, and `xops` is what the gate reads back.
    // E3 R46: `sgraph` has *zero* custom ops — the gate reads `ops=0` back, so an arm that
    // fell back to the callback cannot pass as the one that removed it.
    // E3 R47: `mul=` is the arm's own statement about the weights tensor, so the gate can
    // tell "no mask at all" (`sentinel`) from "a mask node that runs and is read by
    // nobody" (`nomul`) from "a mask the GEMM waits for" (`both`) without reading source.
    const int tp_ops  = mode == LLAMA_TP_MASK_SGRAPH ? 0 :
                        ((mode == LLAMA_TP_MASK_BOTH || mode == LLAMA_TP_MASK_MASKIDLE ||
                          mode == LLAMA_TP_MASK_ORDER ||
                          mode == LLAMA_TP_MASK_NOMUL) ? 2 : 1);
    const int tp_gops = (mode == LLAMA_TP_MASK_INGRAPH ||
                         mode == LLAMA_TP_MASK_SGRAPH) ? 9 : 0;
    const int tp_mul  = (mode == LLAMA_TP_MASK_BOTH || mode == LLAMA_TP_MASK_MASKIDLE ||
                         mode == LLAMA_TP_MASK_ORDER) ? 1 : 0;
    LLAMA_LOG_WARN("TP_MASK_MODE mode=%s ops=%d gops=%d xops=%d mul=%d first_layer=%d\\n",
                   tp_name, tp_ops, tp_gops, llama_tp_mask_xops(mode), tp_mul, il);"""

V22_FLAG_OLD = """            if (tp_mask_mode == LLAMA_TP_MASK_SENTINEL ||
                tp_mask_mode == LLAMA_TP_MASK_SGRAPH || tp_xops > 0) {"""
V22_FLAG_NEW = """            if (tp_mask_mode == LLAMA_TP_MASK_SENTINEL ||
                tp_mask_mode == LLAMA_TP_MASK_SGRAPH ||
                tp_mask_mode == LLAMA_TP_MASK_NOMUL || tp_xops > 0) {"""

V22_CB_OLD = """        LLAMA_LOG_WARN("TP_MASK_XOP ran=1 layer=%d\\n", (int) m->layer);
    }
}

static void llama_tp_shard_ids_zero_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
"""
V22_CB_NEW = """        LLAMA_LOG_WARN("TP_MASK_XOP ran=1 layer=%d\\n", (int) m->layer);
    }
}

// E3 R47: `nomul`'s mask body — `both`'s arithmetic, plus the one-shot line that proves the
// node ran. This arm's whole claim is "the node still executes and nothing reads it", so a
// node the scheduler dropped would read as "the CPU node is free" when it was never priced.
static void llama_tp_shard_inrange_nomul_cb(struct ggml_tensor * dst,
                                            const struct ggml_tensor * a,
                                            int ith, int nth, void * ud) {
    llama_tp_shard_inrange_cb(dst, a, ith, nth, ud);
    if (ith != 0) {
        return;
    }
    const auto * m = static_cast<const llama_tp_shard_mask *>(ud);
    static bool tp_said = false;
    if (!tp_said) {
        tp_said = true;
        LLAMA_LOG_WARN("TP_MASK_NOMUL ran=1 layer=%d mul=0\\n", (int) m->layer);
    }
}

static void llama_tp_shard_ids_zero_cb(struct ggml_tensor * dst, const struct ggml_tensor * a,
"""

V22_OWN_OLD = """            } else if (tp_mask_mode == LLAMA_TP_MASK_BOTH ||
                       tp_mask_mode == LLAMA_TP_MASK_ORDER) {
                tp_own = ggml_map_custom1(ctx0, tp_ids_src,
                                          llama_tp_shard_inrange_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            }"""
V22_OWN_NEW = """            } else if (tp_mask_mode == LLAMA_TP_MASK_BOTH ||
                       tp_mask_mode == LLAMA_TP_MASK_ORDER) {
                tp_own = ggml_map_custom1(ctx0, tp_ids_src,
                                          llama_tp_shard_inrange_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            } else if (tp_mask_mode == LLAMA_TP_MASK_NOMUL) {
                // E3 R47: byte for byte the mask `both` builds, from the same ids — only the
                // multiply into `weights` is missing (see the tail of this block).
                tp_own = ggml_map_custom1(ctx0, tp_ids_src,
                                          llama_tp_shard_inrange_nomul_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            }"""

V22_TAIL_OLD = """            if (tp_own != nullptr) {
                weights = ggml_mul(ctx0, weights, tp_own);"""
V22_TAIL_NEW = """            if (tp_own != nullptr && tp_mask_mode == LLAMA_TP_MASK_NOMUL) {
                // E3 R47: the node stays, the multiply goes. Expanded on its own so the
                // scheduler still executes it (round 45 read `TP_MASK_XOP ran=1` back); its
                // output is read by nobody, so nothing of it returns to the accelerator.
                // The answer stays correct because `nomul` is in the sentinel family: a
                // foreign id already points at the loader's all-zero expert.
                cb(tp_own, "ffn_moe_own_nomul", il);
                ggml_build_forward_expand(gf, tp_own);
            } else if (tp_own != nullptr) {
                weights = ggml_mul(ctx0, weights, tp_own);"""


def patch_v22_gc(text: str) -> str:
    """llama-graph.cpp: `nomul` — the mask node without the multiply it feeds."""
    if MARK_V22 in text:
        return text
    for old, new, what in (
        (V22_ENUM_OLD, V22_ENUM_NEW, "mask enum"),
        (V22_PARSE_OLD, V22_PARSE_NEW, "mask mode parse"),
        (V22_SENT_OLD, V22_SENT_NEW, "loader's sentinel question"),
        (V22_NOTE_OLD, V22_NOTE_NEW, "mask mode line"),
        (V22_FLAG_OLD, V22_FLAG_NEW, "sentinel flag"),
        (V22_CB_OLD, V22_CB_NEW, "nomul callback"),
        (V22_OWN_OLD, V22_OWN_NEW, "nomul mask chain"),
        (V22_TAIL_OLD, V22_TAIL_NEW, "nomul tail"),
    ):
        n = text.count(old)
        if n != 1:
            raise SystemExit("llama-graph.cpp: v22 %s anchor matched %d times" % (what, n))
        text = text.replace(old, new, 1)
    return text + "\n// " + MARK_V22 + ": TP_MASK_OPS = nomul (the node, without its mul).\n"


MARK_V23 = "E3 R48"

# The first `nomul` measurement (same night, 6 legs) put the mask's −26 µs/layer on the *node*,
# not on the multiply: `both − nomul` came out at +2.8 µs/layer while `nomul − sentinel` came
# out at +22.8. That is the opposite of what round 46 predicted, and it needs one more degree
# of freedom pinned: round 45 priced an unconsumed custom op at ≤3.06 µs/layer, so what makes
# `nomul`'s node 23 and that one 3 is the difference between the two arms. `xop`'s node is a
# bare custom op whose i32 output nothing reads; `nomul`'s is the same kind of node followed by
# a `ggml_cast` to f32 and a reshape. The cast is claimed by the accelerator too, so the
# scheduler can put it back on the device — i.e. put the mask on the ids path's critical path
# even though the GEMM reads none of it.
#
#   nomulraw   sentinel + the same unconsumed mask op, **no cast, no reshape**: the node in
#              `xop`'s geometry. `nomul − nomulraw` is then the cast (and its return to the
#              accelerator), and `nomulraw − sentinel` the bare node.
V23_ENUM_OLD = """    LLAMA_TP_MASK_NOMUL    = 10, // v22: the mask node runs, the weights multiply does not
};"""
V23_ENUM_NEW = """    LLAMA_TP_MASK_NOMUL    = 10, // v22: the mask node runs, the weights multiply does not
    LLAMA_TP_MASK_NOMULRAW = 11, // v23: that node without the cast/reshape it fed
};"""

V23_PARSE_OLD = """            } else if (v == "nomul") {
                m = LLAMA_TP_MASK_NOMUL;
            }"""
V23_PARSE_NEW = """            } else if (v == "nomul") {
                m = LLAMA_TP_MASK_NOMUL;
            } else if (v == "nomulraw") {
                m = LLAMA_TP_MASK_NOMULRAW;
            }"""

V23_SENT_OLD = """            m == LLAMA_TP_MASK_XOP3 || m == LLAMA_TP_MASK_SGRAPH ||
            m == LLAMA_TP_MASK_NOMUL) ? 1 : 0;"""
V23_SENT_NEW = """            m == LLAMA_TP_MASK_XOP3 || m == LLAMA_TP_MASK_SGRAPH ||
            m == LLAMA_TP_MASK_NOMUL || m == LLAMA_TP_MASK_NOMULRAW) ? 1 : 0;"""

V23_NOTE_OLD = """        mode == LLAMA_TP_MASK_NOMUL    ? "nomul" :"""
V23_NOTE_NEW = """        mode == LLAMA_TP_MASK_NOMULRAW ? "nomulraw" :
        mode == LLAMA_TP_MASK_NOMUL    ? "nomul" :"""

V23_OPS_OLD = """                          mode == LLAMA_TP_MASK_NOMUL) ? 2 : 1);"""
V23_OPS_NEW = """                          mode == LLAMA_TP_MASK_NOMUL ||
                          mode == LLAMA_TP_MASK_NOMULRAW) ? 2 : 1);"""

V23_FLAG_OLD = """                tp_mask_mode == LLAMA_TP_MASK_NOMUL || tp_xops > 0) {"""
V23_FLAG_NEW = """                tp_mask_mode == LLAMA_TP_MASK_NOMUL ||
                tp_mask_mode == LLAMA_TP_MASK_NOMULRAW || tp_xops > 0) {"""

V23_CHAIN_OLD = """                tp_own = ggml_map_custom1(ctx0, tp_ids_src,
                                          llama_tp_shard_inrange_nomul_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            }"""
V23_CHAIN_NEW = """                tp_own = ggml_map_custom1(ctx0, tp_ids_src,
                                          llama_tp_shard_inrange_nomul_cb, 1, tp_m);
                tp_own = ggml_cast(ctx0, tp_own, GGML_TYPE_F32);
                tp_own = ggml_reshape_3d(ctx0, tp_own, 1, n_expert_used, n_tokens);
            } else if (tp_mask_mode == LLAMA_TP_MASK_NOMULRAW) {
                // E3 R47: the same node in `xop`'s geometry — i32 out, nothing after it. The
                // cast in the arm above is what can put this tensor back on the accelerator,
                // so leaving it out prices the cast and not the host work.
                tp_own = ggml_map_custom1(ctx0, tp_ids_src,
                                          llama_tp_shard_inrange_nomul_cb, 1, tp_m);
            }"""

V23_TAIL_OLD = """            if (tp_own != nullptr && tp_mask_mode == LLAMA_TP_MASK_NOMUL) {"""
V23_TAIL_NEW = """            if (tp_own != nullptr && (tp_mask_mode == LLAMA_TP_MASK_NOMUL ||
                                      tp_mask_mode == LLAMA_TP_MASK_NOMULRAW)) {"""


def patch_v23_gc(text: str) -> str:
    """llama-graph.cpp: `nomulraw` — the unconsumed mask node without its cast/reshape."""
    if MARK_V23 in text:
        return text
    for old, new, what in (
        (V23_ENUM_OLD, V23_ENUM_NEW, "mask enum"),
        (V23_PARSE_OLD, V23_PARSE_NEW, "mask mode parse"),
        (V23_SENT_OLD, V23_SENT_NEW, "loader's sentinel question"),
        (V23_NOTE_OLD, V23_NOTE_NEW, "mask mode name"),
        (V23_OPS_OLD, V23_OPS_NEW, "mask ops count"),
        (V23_FLAG_OLD, V23_FLAG_NEW, "sentinel flag"),
        (V23_CHAIN_OLD, V23_CHAIN_NEW, "nomulraw chain"),
        (V23_TAIL_OLD, V23_TAIL_NEW, "nomul tail"),
    ):
        n = text.count(old)
        if n != 1:
            raise SystemExit("llama-graph.cpp: v23 %s anchor matched %d times" % (what, n))
        text = text.replace(old, new, 1)
    return text + "\n// " + MARK_V23 + ": TP_MASK_OPS = nomulraw (the node, no cast).\n"


MARK_V24 = "E3 R49"

# Round 48 measures what rounds 42-47 could only subtract: how many times the scheduler had to
# cut the graph, per execution. A custom op is claimed by ggml-cpu alone
# (`GGML_OP_MAP_CUSTOM1`), so every MoE layer that uses one puts a CPU island in the graph and
# the ids have to cross to the host and come back before the expert GEMM can be dispatched.
# Round 47 priced that return trip at 12.09 µs/layer by subtraction and wrote down that the
# split table was still missing (`GGML_SCHED_DEBUG=2` prints nothing readable). The scheduler
# already exports the count, so this is a probe at the compute site, not a scheduler rebuild:
#
#   TP_SPLIT_PROBE=1  ->  one WARN line per llama_context::graph_compute():
#     TP_SPLITS step=%d nodes=%d cust=%d n_splits=%d n_backends=%d batched=%d
#
# `cust` is the number of custom-op nodes in this graph, so an arm that claims "no host node on
# the ids path" has to read `cust=0` as well as a split count that does not grow per layer, and
# an arm that claims "one op per MoE layer" has to read 16. Nothing off the probe path changes:
# the arithmetic, the ids and every earlier arm are untouched, and the line only prints when
# the env var is set.
V24_CTX_OLD = """    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {"""
# v24.0 wrote the node loop against `gf->n_nodes` and `gf->nodes[i]`, and both ends refused it
# in one second: llama-context.cpp sees `struct ggml_cgraph` only as an incomplete type, so the
# four uses came back as "invalid use of incomplete type 'struct ggml_cgraph'". The graph API in
# this file is the accessor pair (`ggml_graph_n_nodes` / `ggml_graph_node`, used 250 lines below
# for the same purpose), so the probe uses that and nothing else. Fixed stepwise rather than by
# re-running the patch: the marker is already in the deployed tree, and a marker-guarded patch
# would leave the broken loop there forever — exactly the failure v16 had in round 41.
V24_CTX_BROKEN = """        int tp_cust = 0;
        for (int tp_i = 0; tp_i < gf->n_nodes; ++tp_i) {
            if (gf->nodes[tp_i]->op == GGML_OP_MAP_CUSTOM1 ||
                gf->nodes[tp_i]->op == GGML_OP_MAP_CUSTOM2) {
                ++tp_cust;
            }
        }
        LLAMA_LOG_WARN("TP_SPLITS step=%d nodes=%d cust=%d n_splits=%d n_backends=%d batched=%d\\n",
                       tp_split_step++, gf->n_nodes, tp_cust,"""
V24_CTX_FIXED = """        const int tp_gn = ggml_graph_n_nodes(gf);
        int tp_cust = 0;
        for (int tp_i = 0; tp_i < tp_gn; ++tp_i) {
            const struct ggml_tensor * tp_node = ggml_graph_node(gf, tp_i);
            if (tp_node->op == GGML_OP_MAP_CUSTOM1 || tp_node->op == GGML_OP_MAP_CUSTOM2) {
                ++tp_cust;
            }
        }
        LLAMA_LOG_WARN("TP_SPLITS step=%d nodes=%d cust=%d n_splits=%d n_backends=%d batched=%d\\n",
                       tp_split_step++, tp_gn, tp_cust,"""
V24_CTX_NEW = """    // E3 R49: the scheduler's own split count plus the number of custom-op nodes in this
    // graph, printed from the compute site so the number belongs to this execution.
    if (getenv("TP_SPLIT_PROBE") != nullptr) {
        static int tp_split_step = 0;
        const int tp_gn = ggml_graph_n_nodes(gf);
        int tp_cust = 0;
        for (int tp_i = 0; tp_i < tp_gn; ++tp_i) {
            const struct ggml_tensor * tp_node = ggml_graph_node(gf, tp_i);
            if (tp_node->op == GGML_OP_MAP_CUSTOM1 || tp_node->op == GGML_OP_MAP_CUSTOM2) {
                ++tp_cust;
            }
        }
        LLAMA_LOG_WARN("TP_SPLITS step=%d nodes=%d cust=%d n_splits=%d n_backends=%d batched=%d\\n",
                       tp_split_step++, tp_gn, tp_cust,
                       ggml_backend_sched_get_n_splits(sched.get()),
                       ggml_backend_sched_get_n_backends(sched.get()), (int) batched);
    }

    // stop polling while the other backends wrap up
    if (tp != nullptr && pause_fn != nullptr && ggml_backend_sched_get_n_splits(sched.get()) > 1) {"""


def patch_v24_cx(text: str) -> str:
    """llama-context.cpp: print the scheduler's split count and custom-op node count."""
    # Stepwise: a tree patched by v24.0 (the `gf->n_nodes` loop) gets only the loop replaced.
    if V24_CTX_BROKEN in text:
        text = text.replace(V24_CTX_BROKEN, V24_CTX_FIXED, 1)
    if MARK_V24 in text:
        return text
    if text.count(V24_CTX_OLD) != 1:
        raise SystemExit("llama-context.cpp: v24 compute-site anchor matched %d times"
                         % text.count(V24_CTX_OLD))
    # V24_CTX_NEW carries the anchor's own text at its end, so this is a plain replace once.
    text = text.replace(V24_CTX_OLD, V24_CTX_NEW, 1)
    return text + "\n// " + MARK_V24 + ": TP_SPLIT_PROBE prints n_splits/cust per graph compute.\n"


MARK_V25 = "E3 R50"

# Round 49 turns round 48's observation into a check at the place it is printed. Round 48
# recorded the law `n_splits = 2 + 2 x cust` on 54 lines (36 expert-axis, 18 single machine)
# and then read it by hand. A law that only exists in a record cannot fail an arm: an arm
# that quietly picks up one more custom op per layer prints a bigger `cust` and a bigger
# `n_splits`, and both look exactly like the arm working as intended. So the line now
# carries the verdict itself, and a violation prints its own greppable row:
#
#   TP_SPLITS step=… nodes=… cust=… n_splits=… law=<0|1> n_backends=… batched=…
#   TP_SPLITS_LAW_VIOLATION step=… cust=… n_splits=… want=…
#
# `law=1` on every line of a leg is what SPLITS_GATE demands, and `law=0` is a leg-level
# failure even when the numbers around it look plausible. Nothing off the probe path changes:
# the check sits inside the round-48 guard, so a timing leg pays nothing for it.
V25_CTX_OLD = """        LLAMA_LOG_WARN("TP_SPLITS step=%d nodes=%d cust=%d n_splits=%d n_backends=%d batched=%d\\n",
                       tp_split_step++, tp_gn, tp_cust,
                       ggml_backend_sched_get_n_splits(sched.get()),
                       ggml_backend_sched_get_n_backends(sched.get()), (int) batched);"""
V25_CTX_NEW = """        // E3 R50: check the island law where it is printed, so a new arm cannot
        // inherit a plausible-looking island count that breaks it.
        const int tp_nsplit = (int) ggml_backend_sched_get_n_splits(sched.get());
        const int tp_want = 2 + 2 * tp_cust;
        const int tp_law = tp_nsplit == tp_want ? 1 : 0;
        if (tp_law == 0) {
            LLAMA_LOG_WARN("TP_SPLITS_LAW_VIOLATION step=%d cust=%d n_splits=%d want=%d\\n",
                           tp_split_step, tp_cust, tp_nsplit, tp_want);
        }
        LLAMA_LOG_WARN("TP_SPLITS step=%d nodes=%d cust=%d n_splits=%d law=%d n_backends=%d "
                       "batched=%d\\n",
                       tp_split_step++, tp_gn, tp_cust, tp_nsplit, tp_law,
                       ggml_backend_sched_get_n_backends(sched.get()), (int) batched);"""


def patch_v25_cx(text: str) -> str:
    """llama-context.cpp: the island law becomes a checked field, not a recorded one."""
    if MARK_V25 in text:
        return text
    if text.count(V25_CTX_OLD) != 1:
        raise SystemExit("llama-context.cpp: v25 probe print anchor matched %d times"
                         % text.count(V25_CTX_OLD))
    text = text.replace(V25_CTX_OLD, V25_CTX_NEW, 1)
    return text + "\n// " + MARK_V25 + ": TP_SPLITS carries law=, violations print their own line.\n"


MARK_V26 = "E3 R51 v26"

# Round 51: expert parallel, as a merge and not a sum.
#
# v6 put half of the experts on each rank and made the other half contribute exactly
# zero (the router weight is multiplied by 0), then added the two ranks' partial slot
# sums with an AllReduce. That completes the layer, but it is not the single machine's
# arithmetic: the per-slot additions are re-associated across ranks, which is why every
# v6 leg reports "not bit-exact".
#
# v26 does not touch the expert GEMM's shape. Both ranks still produce
# [n_embd, n_expert_used, n_tokens], with the foreign slots holding the v6 placeholder
# (a foreign id is remapped to local expert 0). Between the expert output and the
# epilogue (router-weight multiply, then the per-slot sum) it inserts one op that
# exchanges the two blocks whole and then picks, slot by slot, the value of the rank
# that owns the slot's expert. Nothing is added or multiplied by the merge: the epilogue
# runs on the same values in the same order as on one machine, so the result is
# bit-exact by construction.
#
# The reason it has to be a merge of whole blocks rather than "the peer computes the
# slots I miss and hands them back into the same graph": the graph is static and a
# custom op is a CPU callback, so it cannot run a GPU GEMM for the peer mid-graph. The
# traffic is the whole block, placeholder slots included; sending only the slots the
# peer misses is the obvious next optimisation and is deliberately not in this round.
#
# Two v6 behaviours have to step aside in EP mode, and both keep their non-EP text:
#   * the foreign-slot weight mask (`weights *= tp_own`) — the merge replaces those
#     slots' values, so zeroing their weights would discard the peer's contribution;
#   * the per-layer AllReduce after the slot sum — after the merge both ranks hold the
#     whole layer's expert output, so summing would double it.
V26_H_OLD = """    LLAMA_API void llama_tp_memstat(uint64_t * weights_bytes_loaded, uint64_t * shard_tensors,
                                    uint64_t * n_expert, uint64_t * n_local,
                                    uint64_t * ffn_local, uint64_t * ffn_total, int * axis);
"""
V26_H_NEW = V26_H_OLD + """
    // E3 R51 v26: expert parallel. The graph cannot call the transport (libllama does
    // not link it, ADR-0018 0.5), so the merge is a second hook with its own signature:
    // it needs the expert ids, which the collective's hook does not carry.
    //
    // `on` gates the graph side (the weight mask and the per-layer AllReduce step
    // aside, and the merge is inserted after the expert GEMM). The expert axis must
    // still be sharded (`llama_tp_shard_configure(..., 1)`), because "which rank owns
    // this slot" is `id / n_local` and n_local comes from that shard.
    typedef struct ggml_tensor * (*llama_tp_ep_merge_fn)(
            struct ggml_context * ctx,
            struct ggml_tensor   * experts,
            struct ggml_tensor   * ids,
            void                 * user,
            const char           * tag);
    LLAMA_API void llama_tp_ep_configure(int on, llama_tp_ep_merge_fn fn, void * user);
    LLAMA_API int  llama_tp_ep_active(void);
    // The expert-axis geometry the merge needs: how many experts this rank holds, the
    // first global id it owns, and the global count. Returns 0 when this process holds
    // no shard, so the merge cannot silently pick from a range it does not have.
    LLAMA_API int  llama_tp_shard_local(int * n_local, int * base, int * n_expert);
"""

V26_STRUCT_OLD = """    llama_tp_allreduce_fn fn      = nullptr;
    void                * user    = nullptr;
};
"""
V26_STRUCT_NEW = """    llama_tp_allreduce_fn fn      = nullptr;
    void                * user    = nullptr;
    // E3 R51 v26: expert parallel. `ep` is read by the MoE block — it decides whether
    // the v6 weight mask and the per-layer AllReduce run — and `ep_fn` is the merge
    // itself, installed by the caller through llama_tp_ep_configure().
    int                   ep      = 0;
    llama_tp_ep_merge_fn  ep_fn   = nullptr;
};
"""

V26_API_ANCHOR = """    if (moe_skipped != nullptr) { *moe_skipped = g_tp_moe_skipped; }
}
"""
V26_API = r'''// E3 R51 v26: the expert-parallel switch. Called before the first graph is built:
// `g_tp.ep` is what the MoE block reads, so it has to be set before build_moe_ffn()
// runs, not when the first collective happens.
void llama_tp_ep_configure(int on, llama_tp_ep_merge_fn fn, void * user) {
    g_tp.ep    = on;
    g_tp.ep_fn = fn;
    // The hook's user pointer is the caller's own context; in the runner it is the same
    // ggml_comm the collective hook gets, which is what makes the merge and the
    // collectives account into one table.
    if (fn != nullptr) {
        g_tp.user = user;
    }
    LLAMA_LOG_INFO("%s: EP on=%d hook=%s\n", __func__, on, fn ? "set" : "null");
}

int llama_tp_ep_active(void) {
    return g_tp.ep;
}

// E3 R51 v26: the geometry "owner = id / n_local" needs. Returns 0 when the expert axis
// is not sharded, which is the one case where merging would be a guess.
int llama_tp_shard_local(int * n_local, int * base, int * n_expert) {
    if (g_tp_shard.on == 0 || g_tp_shard.world <= 1 || g_tp_shard.n_local <= 0) {
        return 0;
    }
    if (n_local  != nullptr) { *n_local  = (int) g_tp_shard.n_local; }
    if (base     != nullptr) { *base     = (int) (g_tp_shard.rank * g_tp_shard.n_local); }
    if (n_expert != nullptr) { *n_expert = (int) g_tp_shard.n_expert; }
    return 1;
}

// Same contract as llama_tp_tag_moe, and the `ep.` prefix is load bearing: the runner's
// collective hook refuses these tags outright, because an expert-output merge that fell
// through to a gather would concatenate two half-blocks into a tensor the epilogue then
// sums as if it were whole.
static const char * llama_tp_tag_ep(int il) {
    static std::vector<std::unique_ptr<std::string>> pool;
    if (il < 0) {
        return "ep.blk";
    }
    while ((int) pool.size() <= il) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "ep.blk.%d.merge", (int) pool.size());
        pool.emplace_back(new std::string(buf));
    }
    return pool[(size_t) il]->c_str();
}

// E3 R51 v26: the merge node. libllama does not link the transport, so the name the
// graph calls is a trampoline onto the hook the caller installed. With no hook it is a
// pass-through and says so once: the graph then runs exactly as it did before v26, which
// is what keeps the single-machine reference a run of the same code path.
static struct ggml_tensor * ggml_comm_ep_merge(struct ggml_context * ctx,
                                               struct ggml_tensor * experts,
                                               struct ggml_tensor * ids,
                                               void * user,
                                               const char * tag) {
    if (g_tp.ep_fn == nullptr) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: EP is on but no merge hook was installed; %s left as is\n",
                           __func__, tag);
            warned = true;
        }
        return experts;
    }
    return g_tp.ep_fn(ctx, experts, ids, user, tag);
}

'''

V26_ESH_OLD = """    bool tp_esh = false;
    if (g_tp.world > 1 && g_tp.fn != nullptr && g_tp_shard.on > 0 &&
"""
V26_ESH_NEW = """    bool tp_esh = false;
    // E3 R51 v26: this layer's *global* expert ids. v6 remaps them into local numbering
    // in place (`selected_experts = tp_ids`), so the merge needs a handle taken before
    // that, at function scope, to decide who owns each slot. Null = not sharded here.
    ggml_tensor * tp_ep_ids = nullptr;
    if (g_tp.world > 1 && g_tp.fn != nullptr && g_tp_shard.on > 0 &&
"""

V26_IDSRC_OLD = "            ggml_tensor * tp_ids_src = selected_experts;   // E3 R45: what v6 read\n"
V26_IDSRC_NEW = (V26_IDSRC_OLD +
                 "            tp_ep_ids = tp_ids_src;   // E3 R51 v26: the global ids, for the merge\n")

V26_MASK_OLD = """            } else if (tp_own != nullptr) {
                weights = ggml_mul(ctx0, weights, tp_own);
"""
V26_MASK_NEW = """            } else if (tp_own != nullptr && !g_tp.ep) {
                // E3 R51 v26: EP keeps the true router weights. A foreign slot's value
                // is replaced by the merge below, so multiplying its weight by 0 here
                // would throw the peer's contribution away when the epilogue runs.
                weights = ggml_mul(ctx0, weights, tp_own);
"""

V26_DOWN_OLD = ("        ggml_tensor * experts = build_lora_mm_id(tp_moe ? tp_down_w : down_exps,"
                " cur, ids, mm_ids, cached); // [n_embd, n_expert_used, n_tokens]  E3 R4 v4\n"
                "        cb(experts, \"ffn_moe_down\", il);\n")
V26_DOWN_NEW = """        ggml_tensor * experts = build_lora_mm_id(tp_moe ? tp_down_w : down_exps, cur, ids, mm_ids, cached); // [n_embd, n_expert_used, n_tokens]  E3 R4 v4
        if (g_tp.ep && tp_ep_ids != nullptr) {
            // E3 R51 v26: the expert output, before the epilogue touches it. Both ranks
            // hold a full block: their own slots are right, the foreign ones are the v6
            // placeholder. Swap the blocks and keep each slot's owner's value -- no
            // arithmetic, so the weight multiply and the slot sum that follow run on the
            // single machine's numbers in the single machine's order.
            experts = ggml_comm_ep_merge(ctx0, experts, tp_ep_ids, g_tp.user, llama_tp_tag_ep(il)); // E3 R51 v26
        }
        cb(experts, "ffn_moe_down", il);
"""

V26_MOEOUT_OLD = "    if (tp_moe || tp_esh) {  // E3 R4 v6\n"
V26_MOEOUT_NEW = ("    if ((tp_moe || tp_esh) && !g_tp.ep) {"
                  "  // E3 R4 v6 / E3 R51 v26: EP merged already, summing would double it\n")


def patch_v26_h(text: str) -> str:
    """llama.h: the EP switch, the merge hook type and the shard geometry query."""
    if MARK_V26 in text:
        return text
    if text.count(V26_H_OLD) != 1:
        raise SystemExit("llama.h: v26 declaration anchor matched %d times"
                         % text.count(V26_H_OLD))
    return text.replace(V26_H_OLD, V26_H_NEW, 1)


def patch_v26_gc(text: str) -> str:
    """llama-graph.cpp: the EP switch, the merge node and the two v6 gates."""
    if MARK_V26 in text:
        return text
    for old, new, what in ((V26_STRUCT_OLD, V26_STRUCT_NEW, "tp state struct"),
                           (V26_API_ANCHOR, V26_API_ANCHOR + V26_API, "stats tail"),
                           (V26_ESH_OLD, V26_ESH_NEW, "expert-shard block head"),
                           (V26_IDSRC_OLD, V26_IDSRC_NEW, "global ids source"),
                           (V26_MASK_OLD, V26_MASK_NEW, "weight mask"),
                           (V26_DOWN_OLD, V26_DOWN_NEW, "expert down GEMM"),
                           (V26_MOEOUT_OLD, V26_MOEOUT_NEW, "moe_out collective")):
        if text.count(old) != 1:
            raise SystemExit("llama-graph.cpp: v26 %s anchor matched %d times"
                             % (what, text.count(old)))
        text = text.replace(old, new, 1)
    return text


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
    lh = os.path.join(root, "src", "llama-model-loader.h")
    lc = os.path.join(root, "src", "llama-model-loader.cpp")
    cx = os.path.join(root, "src", "llama-context.cpp")
    md = os.path.join(root, "src", "llama-model.cpp")
    # v6 touches the loader too: that is where "only this rank's half is read" is
    # decided, and no graph-side patch can make a byte unresident.
    ih = os.path.join(root, "src", "llama-impl.h")  # v13: E3_STAGE lives here
    # E3 R44: the trace reader is a fork file of its own (llama-moe-trace.h), and the
    # router ids it copies can be a view — the fix has to live where the copy happens.
    mt = os.path.join(root, "src", "llama-moe-trace.h")
    files = (("llama.h", hp), ("llama-graph.h", gh), ("llama-graph.cpp", gc),
             ("llama-model-loader.h", lh), ("llama-model-loader.cpp", lc),
             ("llama-context.cpp", cx), ("llama-model.cpp", md), ("llama-impl.h", ih),
             ("llama-moe-trace.h", mt))
    for _, p in files:
        if not os.path.isfile(p):
            raise SystemExit("missing %s" % p)

    if a.mode == "check":
        h, g, c = read(hp), read(gh), read(gc)
        lht, lct = read(lh), read(lc)
        cxt = read(cx)
        mdt = read(md)
        iht = read(ih)
        mtt = read(mt)
        print("include/llama.h     : hook=%s stride_arg=%s moe_arg=%s stats4=%s shard=%s"
              % (MARK_HDR in h, MARK_STRIDE in h, MARK_MOE_ARG in h,
                 "uint64_t * moe_sliced" in h, "llama_tp_shard_configure" in h))
        print("src/llama-graph.h   : decl=%s" % (MARK_GRAPH in g))
        print("src/llama-graph.cpp : hook=%s impl=%s v3=%s v4=%s v5=%s v6=%s v7=%s sites=%d/%d "
              "moe_views=%d probe=%d shard_masks=%d nbwalk=%d"
              % (MARK_GRAPH in c, "struct llama_tp_state" in c,
                 MARK_V3 in c and "g_tp.stride" in c,
                 MARK_V4 in c and "g_tp.moe" in c and "llama_tp_tag_moe" in c,
                 MARK_V5 in c and "llama_tp_probe_kind" in c and "TP_MOE_DIFF" in c,
                 MARK_V6 in c and "g_tp_shard" in c,
                 MARK_V7 in c and "llama_tp_shard_map" in c,
                 len(SITE_RE.findall(c)), SITES_EXPECTED,
                 c.count("tp_moe ? tp_"), c.count("TP_MOE_DIFF"),
                 c.count("llama_tp_shard_ids_cb"), c.count("i1*a->nb[1]")))
        print("src/llama-model-loader.h   : shard=%s nff=%s" % ("tp_shard_find" in lht,
                                                                "n_dim_local" in lht))
        print("src/llama-model-loader.cpp : shard=%s reads=%d note=%s nff=%s"
              % ("tp_is_expert_weight" in lct, lct.count("tp_off"),
                 "llama_tp_shard_note" in lct, "tp_expert_weight_kind" in lct))
        print("src/llama-context.cpp    : v9=%s stages=%d"
              % (MARK_V9 in cxt, cxt.count("CTXSTAGE ")))
        print("src/llama-model.cpp      : v10=%s marks=%d moe=%d"
              % (MARK_V10 in mdt, mdt.count("CTXSTAGE2 "), c.count("CTXSTAGE2 moe_ffn")))
        print("v11/v12                  : v11=%s v12=%s bytes_counter=%s weights_all=%s"
              % (MARK_V11 in c, MARK_V12 in c,
                 lct.count("llama_tp_weights_count"), "llama_tp_weights_all" in h))
        print("v13                      : stage_gate=%s sites=%d/%d/%d plan_ledger=%s "
              "plan_calls=%d h=%s"
              % ("E3_STAGE(" in iht, cxt.count('E3_STAGE("CTXSTAGE'),
                 mdt.count('E3_STAGE("CTXSTAGE'), c.count('E3_STAGE("CTXSTAGE'),
                 "llama_tp_weights_note_plan" in lct, lct.count("llama_tp_weights_note_plan"),
                 "llama_tp_weights_shard_file" in h))
        print("v14                      : dump_after_map=%s layer=%s step=%s dbg_all=%s "
              "load_counter=%s h=%s"
              % ("llama_tp_shard_map(a, dst, m, false);\n    llama_tp_shard_dump" in c,
                 "tp_m->layer   = il" in c,
                 "llama_moe_trace::ubatch_seq()" in c,
                 'e[0] == \'a\'' in c,
                 "g_tp_moe_load" in c and "llama_tp_moe_load_layers" in c,
                 "llama_tp_moe_load_layers" in h))
        print("v16                      : mask_ops=%s enum=%s note=%s ones_cb=%s ids_arm=%s"
              % (MARK_V16 in c,
                 "LLAMA_TP_MASK_MASKIDLE" in c,
                 "TP_MASK_MODE mode=" in c,
                 "llama_tp_shard_ones_cb" in c,
                 "tp_mask_mode != LLAMA_TP_MASK_IDS_ONLY" in c))
        print("v17                      : sentinel=%s ingraph=%s idsidle=%s sentinel_q=%s "
              "loader_expert_bytes=%s loader_zero=%s h=%s"
              % ("LLAMA_TP_MASK_SENTINEL" in c,
                 "LLAMA_TP_MASK_INGRAPH" in c,
                 "llama_tp_shard_ids_zero_cb" in c,
                 "int llama_tp_shard_sentinel(void)" in c,
                 "expert_bytes" in lct,
                 "TP sentinel zeroed" in lct,
                 "llama_tp_shard_sentinel" in h))
        print("v18                      : mark=%s expert_lo=%s loop_local=%s refuse=%s "
              "axis3=%s tppre_ge2=%s"
              % (MARK_V18 in lct,
                 "expert_lo" in lht and lct.count("expert_lo") >= 3,
                 "tp_e < tp_sh->n_local" in lct,
                 "TP two-axis shard" in lct,
                 "shard_experts == 3 ? 3 : 0" in c,
                 "g_tp_shard.axis >= 2 && g_tp.world > 1" in c))
        print("v19                      : mark=%s setter=%s sent_col=%s tok_row=%s "
              "ctx_call=%s trace_stride=%s h=%s"
              % (MARK_V19 in c,
                 "void llama_tp_ubatch_pos(" in c,
                 "sent=%d" in c,
                 "row=%lld tok=%d in=" in c,
                 "llama_tp_ubatch_pos(ubatch.pos" in cxt,
                 "tp_row_stride" in mtt,
                 "llama_tp_ubatch_pos" in h))
        print("v20                      : mark=%s xops=%s order=%s nodump_cb=%s "
              "order_line=%s sentinel_covers_xop=%s parsed=%s"
              % (MARK_V20 in c,
                 "llama_tp_mask_xops" in c,
                 "LLAMA_TP_MASK_ORDER" in c,
                 "llama_tp_shard_ids_nodump_cb" in c,
                 "TP_MASK_ORDER layer=%d ids_node=%d own_node=%d xops=%d" in c,
                 "m == LLAMA_TP_MASK_XOP1" in c,
                 all(x in c for x in ('"xop"', '"xop3"', '"order"'))))
        print("v21                      : mark=%s sgraph=%s chain=%s zero_ops=%s loader_q=%s "
              "gops=%s"
              % (MARK_V21 in c,
                 "LLAMA_TP_MASK_SGRAPH" in c,
                 c.count("ffn_moe_ids_sgraph"),
                 "LLAMA_TP_MASK_SGRAPH ? 0 :" in c,
                 "LLAMA_TP_MASK_XOP3 || m == LLAMA_TP_MASK_SGRAPH" in c,
                 "mode == LLAMA_TP_MASK_INGRAPH ||" in c and
                 "mode == LLAMA_TP_MASK_SGRAPH) ? 9 : 0" in c))
        print("v22                      : mark=%s nomul=%s cb=%s own=%s tail=%s mul_note=%s "
              "loader_q=%s"
              % (MARK_V22 in c,
                 "LLAMA_TP_MASK_NOMUL" in c,
                 "llama_tp_shard_inrange_nomul_cb" in c,
                 c.count("ffn_moe_own_nomul"),
                 "tp_own != nullptr && tp_mask_mode == LLAMA_TP_MASK_NOMUL" in c,
                 "mul=%d first_layer=%d" in c,
                 "m == LLAMA_TP_MASK_SGRAPH ||" in c and
                 "m == LLAMA_TP_MASK_NOMUL) ? 1 : 0" in c))
        print("v23                      : mark=%s raw=%s note=%s ops=%s tail=%s sent_q=%s"
              % (MARK_V23 in c,
                 "LLAMA_TP_MASK_NOMULRAW" in c,
                 '? "nomulraw" :' in c,
                 "mode == LLAMA_TP_MASK_NOMULRAW) ? 2 : 1);" in c,
                 "tp_mask_mode == LLAMA_TP_MASK_NOMULRAW)) {" in c,
                 "m == LLAMA_TP_MASK_NOMULRAW) ? 1 : 0" in c))
        print("v24                      : mark=%s probe=%s cust_loop=%s get_n_splits=%s "
              "compute_site=%s graph_api=%s broken_loop=%s"
              % (MARK_V24 in cxt,
                 'getenv("TP_SPLIT_PROBE")' in cxt,
                 "GGML_OP_MAP_CUSTOM1 ||" in cxt,
                 "ggml_backend_sched_get_n_splits(sched.get())" in cxt,
                 "TP_SPLITS step=%d nodes=%d cust=%d" in cxt,
                 "const int tp_gn = ggml_graph_n_nodes(gf);" in cxt,
                 V24_CTX_BROKEN in cxt))
        print("v25                      : mark=%s law_field=%s violation_line=%s nsplit_var=%s"
              % (MARK_V25 in cxt,
                 "law=%d n_backends=%d" in cxt,
                 "TP_SPLITS_LAW_VIOLATION step=%d" in cxt,
                 "const int tp_nsplit = (int) ggml_backend_sched_get_n_splits" in cxt))
        print("v26                      : mark=%s ep_field=%s ep_hook=%s ep_ids=%s mask_gate=%s "
              "merge=%d moeout_gate=%s h=%s"
              % (MARK_V26 in c,
                 "int                   ep      = 0;" in c,
                 "llama_tp_ep_merge_fn  ep_fn   = nullptr;" in c,
                 "tp_ep_ids = tp_ids_src;" in c,
                 "tp_own != nullptr && !g_tp.ep" in c,
                 c.count("ggml_comm_ep_merge(ctx0, experts, tp_ep_ids"),
                 "(tp_moe || tp_esh) && !g_tp.ep" in c,
                 "llama_tp_ep_configure" in h and "llama_tp_shard_local" in h))
        return 0

    os.makedirs(a.backup, exist_ok=True)

    if a.mode == "revert":
        for dst, _ in files:
            bak = os.path.join(a.backup, dst + ".e3bak")
            if not os.path.isfile(bak):
                if dst.startswith("llama-model-loader"):
                    continue  # a tree patched by v5 only has no loader backup
                if dst in ("llama-context.cpp", "llama-model.cpp", "llama-impl.h", "llama-moe-trace.h"):
                    continue  # pre-v9/v10 tree: no stage patch to undo, no E3_STAGE
                raise SystemExit("no backup %s" % bak)
        for dst, p in files:
            bak = os.path.join(a.backup, dst + ".e3bak")
            if os.path.isfile(bak):
                shutil.copyfile(bak, p)
        print("reverted from %s" % a.backup)
        return 0

    h0, g0, c0 = read(hp), read(gh), read(gc)
    lh0, lc0 = read(lh), read(lc)
    cx0, md0, ih0 = read(cx), read(md), read(ih)
    mt0 = read(mt)
    # ── which entry point the tree needs ────────────────────────────────────
    # A pristine (or pre-v17) tree gets the whole chain, which is how every round up
    # to 42 built it. A tree that is *already* v17 — the one round 42 shipped — gets
    # only v18, because v14's per-step anchors are written against the mask struct
    # that v17 rewrote: replaying the chain there aborts on an anchor that is gone by
    # design, and that abort is the signal, not something to paper over. Which path
    # ran is printed, so a build log cannot be read as the other one.
    if MARK_V17 in c0:
        # Each patch is marker-guarded, so the same branch serves every deployed tree:
        # a v17 tree gets v18 + v19, a v18 tree gets v19 alone (which touches four files
        # now, not one — the trace reader and the context are part of the answer). Which
        # one ran is printed — round 43 added this because a build log that says nothing
        # can be read as the other chain.
        print("chain: tree is already %s -> applying %s"
              % ("v23" if MARK_V23 in c0 else
                 ("v22" if MARK_V22 in c0 else
                  ("v21" if MARK_V21 in c0 else
                   ("v20" if MARK_V20 in c0 else
                    ("v19" if MARK_V19 in c0 else ("v18" if MARK_V18 in c0 else "v17"))))),
                 "nothing" if MARK_V23 in c0 else
                 ("v23 only" if MARK_V22 in c0 else
                  ("v22..v23" if MARK_V21 in c0 else
                   ("v21..v23" if MARK_V20 in c0 else
                    ("v20..v23" if MARK_V19 in c0 else
                     ("v19..v23" if MARK_V18 in c0 else "v18..v23")))))))
        h1, g1, c1 = h0, g0, patch_v18_gc(c0)
        lh1, lc1 = patch_v18_loader_h(lh0), patch_v18_loader_cpp(lc0)
        cx1, md1, ih1 = cx0, md0, ih0
    else:
        print("chain: applying v6..v19 from scratch")
        h1, g1, c1 = patch_h(h0), patch_gh(g0), patch_gc(c0)
        c1 = patch_v6_gc(c1)
        c1 = patch_v7_gc(c1)
        c1 = patch_v8_gc(c1)
        h1 = patch_v8_h(h1)
        lh1, lc1 = patch_v6_loader_h(lh0), patch_v6_loader_cpp(lc0)
        lh1, lc1 = patch_v8_loader_h(lh1), patch_v8_loader_cpp(lc1)
        cx1 = patch_v9_stages(cx0)
        c1 = patch_v10_gc(c1)
        c1 = patch_v11_gc(c1)
        md1 = patch_v10_model(md0)
        c1 = patch_v12_gc(c1)
        h1 = patch_v12_h(h1)
        lc1 = patch_v12_loader_cpp(lc1)
        # v13 (round 38): the plan-side ledger, then the milestone gate.
        ih1 = patch_v13_stage_impl(ih0)
        cx1 = patch_v13_stage_sites(cx1, "llama-context.cpp", 8)
        md1 = patch_v13_stage_sites(md1, "llama-model.cpp", 4)
        c1 = patch_v13_stage_sites(c1, "llama-graph.cpp", 1)
        c1 = patch_v13_gc(c1)
        h1 = patch_v13_h(h1)
        lc1 = patch_v13_loader_cpp(lc1)
        # v14 (round 39): the router dump becomes a join with MOE_TRACE, and the two
        # expert-FFN split mechanisms stop sharing one counter.
        c1 = patch_v14_gc(c1)
        h1 = patch_v14_h(h1)
        # v16 (round 41): TP_MASK_OPS splits the v6 mask's price into two ops' worth of
        # another. Graph-side only: nothing in the loader or the header moves.
        c1 = patch_v16_gc(c1)
        # v17 (round 42): the mask op leaves the graph two ways (a zero sentinel expert
        # the loader allocates, or the mask computed with ggml ops), and one control arm
        # whose remap body is a constant. This is the first patch since v8 that touches
        # the loader, because the sentinel expert is a *load-time* decision.
        c1 = patch_v17_gc(c1)
        h1 = patch_v17_h(h1)
        lh1 = patch_v17_loader_h(lh1)
        lc1 = patch_v17_loader_cpp(lc1)
    # v18 (round 43): the two shard axes compose. Loader (expert run inside the n_ff
    # assemble loop, and the sentinel priced at one *reduced* expert), graph (axis 3
    # takes the v8 pre-loaded branch; the v4 view stays off), nothing in llama.h.
    c1 = patch_v18_gc(c1)
    lh1 = patch_v18_loader_h(lh1)
    lc1 = patch_v18_loader_cpp(lc1)
    # v19 (round 44): the router dump names the token each row belongs to — and the
    # trace reader stops copying a strided view as if it were contiguous, which is what
    # actually stopped the prompt rows from joining. Four files: llama.h (declaration),
    # llama-graph.cpp (the dump), llama-context.cpp (the per-execution call),
    # llama-moe-trace.h (the row-by-row copy). No arithmetic changes anywhere.
    h1 = patch_v19_h(h1)
    c1 = patch_v19_gc(c1)
    cx1 = patch_v19_cx(cx1)
    mt1 = patch_v19_mt(mt0)
    # v20 (round 45): three arms that price the remap op without changing a single id it
    # computes — the op expanded twice/three times and read by nothing, and the same two
    # ops in the opposite dispatch order. Graph-side only, one file.
    c1 = patch_v20_gc(c1)
    # v21 (round 46): `sgraph` — the sentinel's remap written as graph arithmetic, which is
    # the first arm in this line with no custom op on the ids path at all. Graph-side only:
    # the loader already answers the widening question through llama_tp_shard_sentinel().
    c1 = patch_v21_gc(c1)
    # v22 (round 47): `nomul` — the sentinel answer plus the mask node that runs and is read
    # by nobody, without the multiply into `weights`. Graph-side only, same as v21: it prices
    # the one mechanism round 46 could only name.
    c1 = patch_v22_gc(c1)
    # v23 (round 47, same round): `nomulraw` — the same unconsumed mask node without the cast
    # and reshape, i.e. in `xop`'s geometry, so the node and the cast are priced separately.
    c1 = patch_v23_gc(c1)
    # v24 (round 48): a probe at the compute site, not an arm — the scheduler's split count and
    # the number of custom-op nodes in the graph, so "a host node puts an island in the graph"
    # stops being an inference from the backend claim table. llama-context.cpp only.
    cx1 = patch_v24_cx(cx1)
    # v25 (round 49): the round-48 probe now checks its own law where it prints it, so a
    # later arm's island count is a gate (SPLITS_GATE reads `law=`) instead of a reading.
    # llama-context.cpp only, inside the existing probe guard.
    cx1 = patch_v25_cx(cx1)
    # v26 (round 51): expert parallel as a merge instead of a sum. Two files: llama.h
    # (the switch, the merge hook type, the shard geometry) and llama-graph.cpp (the
    # gate on v6's weight mask, the merge node after the expert down GEMM, and the gate
    # on the per-layer AllReduce). Both entry paths above share these two calls, which
    # is why they sit here and not inside the if/else.
    h1 = patch_v26_h(h1)
    c1 = patch_v26_gc(c1)

    pairs = (("include/llama.h", h0, h1),
             ("src/llama-graph.h", g0, g1),
             ("src/llama-graph.cpp", c0, c1),
             ("src/llama-model-loader.h", lh0, lh1),
             ("src/llama-model-loader.cpp", lc0, lc1),
             ("src/llama-context.cpp", cx0, cx1),
             ("src/llama-model.cpp", md0, md1),
             ("src/llama-impl.h", ih0, ih1),
             ("src/llama-moe-trace.h", mt0, mt1))

    if a.mode in ("diff", "apply"):
        for name, x, y in pairs:
            sys.stdout.writelines(difflib.unified_diff(
                x.splitlines(True), y.splitlines(True), "a/" + name, "b/" + name, n=3))
    if a.mode == "diff":
        return 0

    if all(x == y for _, x, y in pairs):
        print("already patched, nothing to do")
        return 0

    for (dst, _), (_, x, y) in zip(files, pairs):
        if x == y:
            continue
        bak = os.path.join(a.backup, dst + ".e3bak")
        write(bak, x)
        print("backup %s (sha %s)" % (bak, sha(x)))
    for (dst, p), (_, x, y) in zip(files, pairs):
        if x != y:
            write(p, y)
    print("patched: " + ", ".join("%s +%d" % (d, len(y) - len(x))
                                  for (d, _), (_, x, y) in zip(files, pairs) if x != y))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
