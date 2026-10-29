# strix-hybrid Roadmap

**Goal:** a Strix Halo-native inference engine with NPU + GPU, a single `.sx` model format, and one load.

**Role split:**

```text
NPU   prefill GEMM; target: second prefill pool
GPU   decode: GEMM, attention, KV
CPU   scheduling, tokenization, data movement, fallback
KV    shared arena between NPU and GPU
```

CPU attention is a prototype fallback, not the target. The second prefill pool requires its own request queue and complete KV export; it is not implemented yet.

**Rule:** each phase ends with a concrete artifact and a measurable gate. Constraints from P0 are inputs, not stop signs.

## P0 — constraints and toolchain — COMPLETE

**Artifacts:**

- XRT + IRON/MLIR-AIE on 395-B;
- Ryzen AI 1.8 with `Actually running on NPU`;
- INT8 GEMM microbenchmarks;
- shared host-memory import test.

**Findings:**

- NPU GEMM peak 7.72 TFLOPS vs GPU 46.18;
- NPU single-core MAC peak 1.106 TFLOPS, GEMM with DMA 0.431;
- NPU official LLM prefill 2125 tok/s vs GPU 7327;
- HIP mapped host memory can be imported by XRT `host_only` userptr;
- XRT 2.25 / IRON 1.3.4 kernel path is blocked.

These numbers define where NPU is useful and where it is not. They do not cancel the engine.

## P1 — `.sx` format and loader — COMPLETE

**Result:** v1 container, mmap loader, CRC validator, synthetic packer and dual-view test are in the repo. The same pinned arena is exposed to the GPU (`hipHostGetDevicePointer`) and imported by the NPU (`xrt::bo` with `host_only` userptr). GPU readback matches the file.

Deliverables:

- `.sx` header, metadata, tensor table, quant spec;
- weights in INT8 symmetric per-channel, one copy;
- GPU and NPU artifact sections;
- reference loader that maps the file and produces both backend views;
- validator for offsets, shapes, scales.

Gate:

- one mmap, no dequant/repack at load;
- GPU and NPU read the same tensor offsets;
- checksum and shape validation pass.

## P2 — one layer, both backends — IN PROGRESS

**Goal:** Qwen3-1.7B layer 0 prefill on NPU, decode step on GPU, KV handoff.

**P2a complete:** Qwen3-1.7B converted to `.sx` (311 tensors, 2.04 GB). GPU layer-0 RMSNorm + QKV runs from the pinned arena with `max_abs=2.15e-06` against a CPU reference. See `docs/bench/p2-qwen3-1.7b-layer0.md`.

**P2b in progress:** NPU backend baseline passes with `xrt::run`. `sx-npu-layer0` reads `.sx` directly and runs layer-0 RMSNorm + QKV on the NPU. `sx-npu-prefill` fills all 512 rows. The layer-0 attention block now runs QKV + CPU GQA attention + `o_proj` + residual on 512 tokens: `npu_ms=96.759`, **5291.5 tok/s** for the NPU GEMM path, `o_proj mean_abs=4.7e-4`, KV cache 4 MiB. The MLP block now also runs standalone on 512 tokens: 144 GEMMs, `npu_ms=275.395`, `mean_abs=5.38e-3`. The full layer-0 is now chained: **512 tokens, 192 GEMMs, `npu_ms=373.319`, `1371.5 tok/s`, `mean_abs=6.4e-3`**. Layer 1 now consumes layer-0's actual output and runs the same full layer: `mean_abs=0.0498`, `1398.7 tok/s`. Per-block breakdown puts the error in `down_proj` (`mean=0.0497`), not QKV/attention (`~1e-3`). `down_proj` attribution: int8 weights are exact (`down_ref≈0`); per-token activation quantization gives `4.97e-2`; per-512-tile activation scale gives `2.74e-2` (~45% better). Per-tile scaling is now implemented in `down_proj` and gate/up: layer-1 error drops to `mean_abs=2.302e-2`, `max_abs=0.1269`, `1394.6 tok/s`. QKV/o_proj per-tile gives only a marginal change; layer-1 stays at `2.300e-2`. Layer-2 is **not stable**: `mean_abs=0.234`, `max=30.87`. SwiGLU activations reach `1758-2713`; int8 step is ~20. int16 simulation: `down` error `0.234 -> 0.0588`. The i16 xclbin builds but fails with `status 8`. HF golden exposed a missing qk_norm and an interleaved-vs-half RoPE bug. After the fix and QKV/o multi-limb, the 28-layer chain reaches `mean=1.875` / `5.84%` relative against the HF layer-27 output (`corr=0.9991`), and NPU tracks the CPU reference to 0.16% per layer. The remaining bottleneck is `.sx` int8 weight quantization, not NPU compute. Next: per-group weight scales or GPTQ/AWQ, then calibration/residual correction.

Stage B (`EXEC_CMD` without `xrt::run`) stays under `bench/npu/` as a research branch. It is not on the critical path.

Decision: [0001](docs/decisions/0001-npu-runtime-path.md) — keep XRT `xrt::run` as the first NPU backend; Stage B is a research branch for a future direct-DRM backend.

Deliverables:

- NPU kernels for QKV, RoPE, attention, softmax, FFN, RMSNorm;
- GPU decode kernel reading the same KV layout;
- numerical comparison against a GPU-only reference;
- one-layer benchmark.

Gate:

- NPU layer output matches GPU within tolerance;
- KV handoff uses the shared arena;
- no silent fallback.

## Deferred — NPU kernel throughput (2026-10-26)

NPU prefill is frozen at **20.5 s / 512 tokens (25 tok/s)** with the N=512, 4-column, BO-reuse, double-buffered path. N=1024 was verified correct but slower (22.4 s), so it is not on the main path.

Deferred work:

- larger K tiles, QKV fusion, or a kernel shape that actually beats 512×512×512;
- moving host accumulation to GPU;
- revisiting limb pruning with a per-layer error budget.

Do not spend more time on N-tile changes until the engine is complete.

Status 2026-10-29: the line is unfrozen and the measurement is closed. Fixed
non-kernel overhead is 29% of `npu_ms` (not >50%), so widening was the main
lever. 4c→8c (ids changed): `npu_ms` 3833→3010 ms, wall 5.20→4.34 s, md5 28/28.
Moving `down_proj` from serial `run()` to the same two-slot pipeline as the
other projections: −680 ms (4c) / −630 ms (8c), md5 28/28. Removing the
redundant host `memset(C)` (the device-side zero kernel already covers it, and
the C→device sync stays because it pins the DMA pages): md5 28/28. Stacking the
three activation limbs on M (M=1536, one call per tile instead of three, calls
16128→5376): md5 28/28. Final A+B+down+memset removal: 28 layers wall
3.312–3.325 s, `npu_ms` 1983.8–2000.7 ms, external 3.42 s, engine n=3 e2e
4.62 s, n=32 decode 1.52 s, selftest 52/52. K-fold and N-merge are negative
(K-fold is also lossy under per-kt activation scales); a 2-limb gate/up variant
passes the quality gate but is only −40 ms on top of the exact combo, so it is
not landed. Build recipe: `docs/npu/xclbin-build.md`. Details:
`docs/devlog/2026-10-29-npu-unfreeze.md`.

## Engine status (2026-10-28)

Done:

- first token from NPU layer-27 hidden, final norm + lm_head from the `.sx`
  weights on `host-b` (no GPU prefill, no Arc subprocess);
- request path fully local to `host-b`: tokenize + embed + NPU prefill + state
  build + final norm/lm_head + GPU decode; `host-as` is out of the path;
- persistent request entry (`tools/sx-engine.py`);
- bounded FIFO queue;
- PD-separated prefill/decode workers; two requests 14.7 s (7.4 s/req) vs
  15.9 s serial, overlap saves ~0.6 s/req (bounded by one 0.9 s decode);
- scheduler telemetry, cooperative cancel, per-request cleanup, flock, SIGTERM
  drain;
- short prompt: first=444, tokens `64721 11 323`, e2e **4.20–4.24 s** (medians;
  was 6.29–6.86 s before the decode load-path fix, 7.04–7.24 s before the
  host-loop vectorisation, 7.07–7.49 s before the pack fix, 7.96 s before the
  scratch fix, 21.40 s before the CRC fix, and 33.7 s before the Arc scaffold
  removal); 16/16 greedy tokens match the GPU prefill reference;
- the decode fixed segment is measured and reduced: 0.79 s fan-out was
  exec+dynamic link 90 ms + backend init 29–35 ms + GGUF load 513–520 ms +
  ctx/KV 42 ms + state 2.4 ms + first decode 48 ms + teardown 53 ms +
  exit/spawn 45–51 ms. Load-path fix (strix.cpp `040b9d2`: `load_mode=MMAP` +
  state zero-copy mmap, logits bit-identical) gives n=1/3/32 decode means
  0.6517 / 0.7113 / 1.3543 s, e2e 4.244 / 4.205 / 4.886 s, fit
  `0.6363 + 0.02245 n` (was `0.7669 + 0.02272 n`); the GGUF load remains the
  largest item and is per-request mandatory;
- `.sx` CRC is table-driven (slice-by-8, same zlib polynomial) with a
  verification stamp keyed on path+size+mtime+inode+head-256 B: a full 2.045 GB
  pass is 0.58-0.75 s (was 13.1-13.4 s) and a repeat validation is 0.02 ms;
  `sx-info --verify` / `SX_VERIFY=1` still force the full pass, and a corrupted
  tensor still fails with `crc mismatch`;
- `sx-npu-all` timing is itemised: 512 tokens / 28 layers = **5.18–5.26 s wall**
  after the host-loop vectorisation (code `02c89a2`: `quant_ms` 123.7–129.2,
  `acc_ms` 264.6–278.0; before it 5.86–5.95 s / 594.1–595.1 / 652.4–673.9;
  `npu_ms` 3836–3870 is the only bucket that rose), with `host_other` split into
  `host_io / host_residual / host_alloc / host_misc` and a printed gap, and its
  `total` line carrying `load_ms / validate_ms / crc_full / open_ms`,
  `outside_loop_ms` and `pack_mapped / pack_misses / pack_map_ms`, so the
  startup intercept and cache behaviour are never implicit again. The
  per-request scratch is sized once before the layer loop and reused:
  `host_alloc` is 0.09 ms in the loop (was 672 ms) plus a one-time 13–16 ms
  sizing pass. The packed weights are mmapped read-only instead of copied:
  `pack_ms` 277–295 → 1.01–1.07 ms for the 196 cache files (1.344 GiB), no
  cache write on a hit; the page-fault cost of the first touch lands in
  `npu_ms` (the GEMM BO copy), not in `pack_ms`. AVX2 is the shipped kernel;
  AVX-512 is opt-in (`-DSX_VEC_WANT_AVX512`) because it is slower end to end
  (isa6 wall 5.403–5.447 vs AVX2 clean 5.184–5.246 s) even though its quant
  kernel is ~2x faster (65.9–68.8 vs 126.3–163.9 ms). The `npu` stage in the
  engine is now 28 layers 5.18–5.26 s + startup 0.1–0.3 s (+0.6–0.75 s only when
  the full CRC is forced). If the NPU has autosuspended (runtime PM, 5 s) before
  a run, the cold XRT open adds 130–148 ms to both binaries before the layer
  loop.
- NPU kernel line unfrozen on 2026-10-29: the final kernel path is the
  M=1536-stacked, 8-column `wa1536_K512_N512_8c` xclbin plus the pipelined
  `down_proj` and the memset-free backend; 28 layers are **3.31–3.33 s wall /
  1984–2001 ms `npu_ms`** with 28/28 md5, e2e n=3 **4.62 s**, n=32 decode
  **1.52 s**, selftest 52/52. The engine/selftest default to the committed
  artifacts under `bench/npu/xclbin/`.
- Resident decode worker (2026-10-30, strix.cpp `451d41d` + strix-hybrid
  `583d953`): `tools/state-decode-server.cpp` loads the GGUF once (mmap) and
  creates the llama context once; the engine starts it at startup, supervises it
  (dead server -> in-flight request terminal error, next request restarts) and
  stops it on exit; the server sets PR_SET_PDEATHSIG. `SX_DECODE_MODE=server`
  default, `=proc` keeps the per-request path with identical tokens. `decode_s`
  n=1/3/32 (fresh engine) **0.061 / 0.116 / 0.733 s**, fit
  `0.0453 + 0.02151 n` (was `0.636 + 0.0224 n`); short-prompt n=3 e2e **3.361 s**
  mean, 512-token prompt e2e 3.470 s (proc 4.073), selftest 52/52 in both modes.
- selftest HF reference is now a pinned golden snapshot (`0280547`):
  `bench/golden/first-token.json` stores the layer27 hidden sha256 (89eef936…,
  only the hash), the HF first/top5 values from the one-time torch-XPU run and
  the current `sx-first-token` values. Default `tools/sx-engine-selftest.py` is
  offline: hidden sha mismatch fails ("golden 不适用（hidden 已变）"), top5/top3
  set + argmax vs golden HF, sx logits vs golden sx <=1e-3. `SX_LIVE_REF=1`
  keeps the live host-as checks (live 58/58, offline 54/54 + 4 explicit
  skips, unreachable host-as 53/53 + 5 explicit skips — item count is
  never reduced).
- The engine is wrapped as a long-running HTTP service (`928247c`):
  `tools/sx-server.py` (stdlib) drives one `sx-engine.py` subprocess over JSON
  lines and exposes `POST /v1/completions`, `POST /v1/chat/completions`,
  `GET /healthz`, `GET /metrics`. Responses are OpenAI-shaped plus the
  non-standard `sx{tokens,first_token,prefill_s,decode_s}` field; temperature is
  greedy-only (400 "greedy only"); `max_tokens` is the engine's post-first `n`.
  Admission is capped by `SX_MAX_QUEUE` (503 "queue full"), client disconnect
  cancels the engine request, `--timeout` returns 504. Default
  `127.0.0.1:8088`; server + engine flocks reject a second instance;
  `tools/sx-serverctl.sh start|stop|status|logs` manages it with nohup/pid file
  (no systemctl); `contrib/systemd/sx-server.service` is a delivered template
  only. Limits unchanged and documented: greedy, single sequence, 512-token
  context.
- NPU prefill kernel tile changed to 64×64×64 (2026-10-30, `b5ed7c4`):
  `wa1536_K512_N512_t64_4r` (4 rows × 8 cols = the full 32 compute cores;
  `6x8` topology counts 2 non-compute rows, so there is no 48-core variant and
  the earlier "2/3 array" reading was corrected). 32×64×128 is unusable on the
  engine's N=512 call shape; 32×64×64 and 64×64×64 were measured, 64×64×64
  wins (callbench: M=1536 249.5 µs/3.228 TFLOPS vs 360.9/2.231 before; M=512
  111.9/2.399 vs 143.9/1.865; all element-exact). 28 layers: `npu_ms`
  1991 → ≈1420 ms (−28.7%), wall 3.16 → 2.49–2.61 s, md5 28/28 identical
  (layer27 be1edcc7), engine n=3 e2e 3.32 → 2.78 s, n=32 decode ≈0.735 s,
  selftest 58 items green. Old `_8c` artifacts kept for rollback via
  SX_XCLBIN/SX_INSTS. Best 3.228 TFLOPS is still only 9.7% of the 33.3 TFLOPS
  design peak; the ≥4 TFLOPS target was not reached (32 cores + current
  dataflow; further gains need a different kernel, not another tile flag).
- NPU ceiling measured (2026-10-30, docs only, no kernel change): the device
  is 6×8 = 48 AIE2P cores but the whole_array design hardcodes 4 rows, so it
  instantiates 32 cores (2/3 of the array); per core 512 int8 MAC/cycle,
  implied clock ≈1.0 GHz, design peak ≈33.3 TFLOPS (full chip 50). Measured
  1.85–2.29 TFLOPS = 6.2–6.9% of the design peak; shape scan (M/K/N) is
  linear-in-work plus ~37–42 µs fixed and saturates near 2.3–2.4 TFLOPS; 4c→8c
  only 1.37× for 2× cores (data-movement bound). The same mlir-aie generator
  with tile 32×64×128 on 2048×2048×6144 reaches 6.95 TFLOPS (3.04× our best),
  so 2.06 is a shape/implementation ceiling, not architecture; closing the
  remaining gap needs a new GEMM kernel (6 rows, larger tiles, deeper
  pipeline), expected landing 14–25 TFLOPS per P0c — a separate authorized
  effort, not a flag change.
- Service hardening (2026-10-30, strix.cpp `ac09236` + strix-hybrid
  `8212d3d`): one token-accounting convention (completion == engine post-first
  tokens; `text == decode(sx.tokens)`, `usage.completion_tokens ==
  len(sx.tokens)`, `sx.first_token` separate); SSE streaming (`stream:true`,
  per-token decode events -> engine -> `text/event-stream`, first chunk after
  the first token, final usage/sx + `[DONE]`, disconnect cancels the in-flight
  prefill); `SX_DECODE_MODE=proc` keeps a reconciled single-delta fallback.
  Measured NPU concurrency: two 512-token/28-layer prefills serial 6.58 s vs
  concurrent 29.7-29.9 s (two full engine requests 6.72 s vs 28.85 s), so
  parallel prefill is negative value (0.069 vs 0.297 req/s) and the fixed
  `/tmp/layer*_out.bin` chain is intentionally NOT refactored; serial prefill
  ~0.30 req/s is the practical ceiling.
- HIP attention was measured, then made exact-tiled (2026-10-30, `02e14b6`):
  the old 459 ms was K/V re-read traffic, not launch or compute (1 launch/layer
  already, causal already implemented; kernel 10.70 ms/layer at 201 GB/s =
  94.7% of the measured 212.8 GB/s D2D ceiling, 100.5 GFLOPS). The tiled kernel
  (kv head x 4 tokens x 2 q heads per 1024-thread block, identical per-unit
  arithmetic) is bit-exact (28/28 layer md5), `attn_ms` 444.5 -> 186.9 ms,
  28-layer wall **3.09 s**, engine n=3 e2e mean **4.04 s**, n=32 4.63 s,
  decode unchanged; selftest 52/52.

Blocked:

- multi-sequence decode: `llama_state_seq_set_data` requires `n_stream` to match `n_seq_max`; SKV1 is single-stream. A two-stream state would duplicate cells and K/V.

Next: optional decode-server heartbeat/timeout; attention's remaining exact item
-- the 1.79 ms/layer pageable H2D (pinned/mapped staging, measured but not
changed yet); engine measurements for a full 512-token prompt; then revisit
multi-sequence decode.

## P3 — full Qwen3-1.7B prefill/decode split

**Goal:** full model, NPU prefill, GPU decode.

Deliverables:

- full `.sx` model;
- NPU prefill graph with KV outputs;
- GPU decode graph with KV inputs;
- request-level benchmark.

Gate:

- single-request latency measured honestly (expected slower than GPU-only);
- concurrent goodput measured at 4–8 requests;
- KV overhead below 5% of step time.

## P4 — scheduler

**Goal:** assign requests by phase and SLO.

Deliverables:

- NPU prefill pool, GPU decode pool, GPU prefill pool;
- PD ratio from measured throughput;
- fallback to GPU on NPU failure;
- queue depth and utilization metrics.

Gate:

- GPU decode throughput at least 90% of GPU-only;
- NPU utilization at least 60%;
- system goodput +20% at concurrency 4–8.

## P5 — performance and productization

**Goal:** stable serving, not a benchmark.

Deliverables:

- power/thermal measurements;
- `.sx` compiler and validator;
- packaging and install;
- reproducibility docs.

Gate:

- results reproduce on a clean machine;
- no regression after reboot;
- documented limits and fallback.


## Revised execution order (2026-10-25)

```text
Step 0  freeze baseline: per-channel .sx + HF golden + 5.24%
Step 1  weight quantization: GPTQ/AWQ or fixed group path
Step 2  per-layer calibration
Step 3  move ops to NPU: research only until QDS completion is fixed
```

The NPU compute path is at 0.16% vs the CPU reference. The remaining single-layer error is `.sx` int8 weight quantization. Calibration contributes ~10%; softmax/eltwise are blocked by QDS wait/completion.
