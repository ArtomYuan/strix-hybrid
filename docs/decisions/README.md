# Decision log

Every fork that changes the engine's architecture or the NPU execution path gets one record here.

Format:

```text
ID
Date
Status: proposed | accepted | superseded
Context
Options
Decision
Evidence
Consequences
Revisit trigger
```

| ID | Decision | Status |
|:--|:--|:--|
| [0001](0001-npu-runtime-path.md) | Bootstrap with XRT hwctx + own `EXEC_CMD`; replace with direct DRM later | accepted; NPU work parked by 0009 |
| [0002](0002-scope-and-p0-gate.md) | Treat P0 as a go/no-go gate and archive the project on failure | superseded by 0004 |
| [0003](0003-production-path-strix-cpp-plus-ryzenai.md) | Keep production on `strix.cpp` + Ryzen AI sidecar | accepted |
| [0004](0004-restore-active-engine.md) | Restore `strix-hybrid` as the active Strix Halo engine | accepted; scope narrowed by 0009 |
| [0005](0005-sx-format.md) | Define a custom `.sx` container instead of GGUF/ONNX | accepted; v1 loads GGUF (0010), `.sx` stays as lab artifact |
| [0006](0006-pinned-shared-arena.md) | One load, one pinned arena, GPU/NPU views | accepted |
| [0007](0007-npu-prefill-pool.md) | NPU is a second prefill pool, not a single-request accelerator | accepted; parked by 0009 |
| [0008](0008-xrt-version-rejections.md) | Reject XRT 2.25 full ELF, XRT 2.27 upstream and XRT 2.21 downgrade | accepted |
| [0009](0009-npu-off-v1-critical-path.md) | NPU stays off the v1 critical path (GPU prefill measured 18x faster) | accepted |
| [0010](0010-gsq-rco-as-scheduling-signal.md) | GSQ-RCO per-tensor quant type and size are scheduling inputs, not loader trivia | accepted |
| [0011](0011-drop-rocmfpx.md) | Drop ROCmFPX; the engine reads standard GGUF | accepted |
| [0012](0012-two-box-ep-zero-comm-sharding.md) | Two-machine EP begins as zero-communication sharding with local-first routing | accepted |
| [0013](0013-not-on-strata.md) | Do not bolt multi-machine support onto Strata; own the scheduler, delegate kernels | accepted |
| [0014](0014-repo-governance-experiment-split.md) | Split the experiment record into a private archive; rewrite and redact history in one pass | accepted |
| [0015](0015-e3min-backend-trace.md) | E3-min backend = llama.cpp child process + own trace patch; JSONL router-trace protocol v0 | accepted |
| [0016](0016-base-and-quant-lines.md) | Base stays the llama.cpp fork + GGUF quant lines; SGLang and AWQ are not adopted | accepted |
| [0017](0017-udiq-gsqrco-contract.md) | UD_IQ/GSQ-RCO contract: per-tensor bytes as the only unit, shard completeness by `split.*` arithmetic | accepted |
| [0018](0018-multirail-roce-transport.md) | Two independent RoCE v2 rails + a self-built multirail transport; no bandwidth-aggregation claim | accepted |
| [0019](0019-performance-line.md) | Performance line on one box: per-token bytes first, KV quantisation (P1) before expert dedup (P2) and CPU parallelism (P3) | accepted; P1 criteria pre-registered, results in the evidence section |
| [0020](0020-e1b-output-identity.md) | E1b output identity: moving expert weights off the device buffer changes the sampled token sequence, and the build cannot separate the tier from the compute path | accepted |
| [0021](0021-e5-dynamic-balancing-break-even.md) | E5-1 dynamic balancing: the break-even computed from recorded E2/E3/E4 numbers leaves no lever | accepted |
| [0022](0022-serving-router-kvdisk.md) | S1 serving layer: two-replica router with document affinity and a document-keyed KV cache on disk (long-context retest appended 2026-12-08: 2.011x, 256K cache saves in 2.62 s) | accepted |
| [0023](0023-s2-config-sweep.md) | S2 config sweep: batch, load mode and FA measured at 8k and 128k; FA is faster but changes ids | accepted |
| [0024](0024-serving-slots-and-256k.md) | S3 slots: two 256K slots per box work, 512K does not start, slots buy capacity rather than throughput | accepted |
| [0025](0025-crossbox-fastlane-and-512k.md) | S4: cross-box fast lane (0.060 s vs 43.3 s), 512K starts with FA, and slot pools sized to the request (finished in code 2026-12-08: one request, one slot) | accepted |
| [0026](0026-q-line-quality.md) | Q line: the five-level retrieval verdict for `-fa on` and KV q8_0 on one build, with a same-build baseline | accepted |
| [0027](0027-four-slots-at-256k.md) | C line: four 256K slots fit only with FA on (f16 without it dies allocating the pp compute buffer), so the tier sits behind `--slots 4 --allow-output-change` | accepted |
| [0028](0028-plan-driven-deployment.md) | Deployment config carries the planner's plan, and the backend is asked to confirm it (`/props`) before the router serves | accepted |
| [0029](0029-streaming-and-runtime-boundary.md) | Streaming: SSE over one thread per connection, 5 s beats, and cancel that actually reaches the backend — plus admission control (bounded wait, 503 with `Retry-After`) and the runtime boundary (when this layer would stop being Python) | accepted |

**Reading order for the first version of the engine:** 0009 → 0010 → 0011 → 0012 → 0013, then 0014 for why
the history looks the way it does; 0015–0017 are the E3-era records (trace protocol, base/quant re-review,
quant-checkpoint contract); 0018 closes the two-machine transport, 0019 opens the single-box performance
line that the L stage left open, 0020 closes E1b's open question with a negative result, and 0021 closes
E5-1 the same way (break-even from recorded numbers, no new legs). 0001-0008 are lab-era records kept
because their measurements and rejections still bind what we may re-litigate.





