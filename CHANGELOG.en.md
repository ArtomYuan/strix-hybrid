[简体中文](CHANGELOG.md) | [English](CHANGELOG.en.md)

# Change Log

## [Unreleased]

- **Erratum (2026-12-10): Strata is not only a tiering engine -- it carries a full lower layer, and on the same
  box its prefill is 4.75x faster.** ADR-0013 characterised Strata as "the tiered single-machine engine"; checking
  the installation showed that describes only its middle layer. Its build tree holds its own `libstrata_prefill`
  and `libstrata_kernels`, with `strata-dequant`/`strata-device` targets, and llama.cpp is a vendored dependency
  rather than the engine. Kernel symbols include block-sparse scoring (`block_scores_multi_kernel`,
  `qsa_gate_apply_f32_kernel`) and int8 KV decode (`decode_attn_i8_split_kernel`); its log reports hipBLASLt tuned
  over 90 shapes and `norm + rope in one pass`. Same box, same weights, same prompts -- prefill 32K **524.7 vs
  1130.8 t/s**, 128K **303.5 vs 1192.6**, 235K (the L6 corpus) **206.1 vs 979-1067**. Fitting our cumulative curve
  as `1/rate = a + b*position` (a = 1.41 ms/token, b = 2.9e-5) puts 79% of the 235K per-token time in the position
  term, while Strata stays flat. Both components (a 1.66x floor and roughly 2.8x at long context) live in that
  lower layer. The knobs on our side are exhausted: 4x larger `-ub` +3.7%, int8 KV -0.6%,
  `FORCE_CUBLAS=ON` -41%, and llama.cpp already uses 256B WMMA here. ADR-0013 gains an addendum narrowing "the
  value is in scheduling" to "while the lower layer keeps up". Evidence in `e3/strata/`.
  **Stage 0 microbenchmark (same day):** rocBLAS fp16 GEMM on the model's real shapes reaches **32.02 TFLOPS**
  in aggregate, which works out to **0.205 ms/token, a 4,870 t/s ceiling**; Strata sits at about 1,200 (24%)
  and we sit at 707 (**14.5%**). So the lower layer does have headroom, and it is in the GEMM -- not from
  "using matrix cores" (llama.cpp already uses 256B WMMA here) but from **packing the 4-bit weights into a
  GEMM-friendly layout before multiplying**.

- **Mixed load (2026-12-10): the second box buys queue time, not compute, and the default 30 s timeout starves long
  requests.** 24 requests in three length bands (2-235K tokens, 621K total), all sent at once, all streamed: dual-box
  wall clock **1388.4 s** against single-box **2042.0 s**, **1.471x** (each arm run with a cold cache). **Prefill rate is
  identical across the two arms** (short 618/612, medium 531/530, long 230/233 t/s) -- a single 235K request needs
  **1134 s** of prefill and cannot be split, so the wall-clock floor is set by the longest request; what the second box
  removes is queueing (235K: 907.1 -> 230.1 s, medium: 225.5 -> 101.7 s). Pushing to 40 concurrent: **30 got 503, all of
  them `rejected_timeout`**, `queue_max` never fired, and the 235K request itself was one of the 30 -- `queue_timeout_s`
  should be sized by the longest prefill, not by short-request patience. One figure corrected: `short_chars` is 32,000
  **characters**, about 6.5K tokens, so the earlier "~8K tokens" overstates the short lane by one band; true short
  requests (<=4K tokens) see TTFT p95 of 29.6 s on two boxes and 68.8 s on one. ADR-0029 gains an addendum,
  `engine/README` gains a "real load" section, and the `short_chars` comment in `router.py` is corrected. Evidence in
  `e3/loadmix/`.

- **Erratum (a 2026-12-01 conclusion, recorded here on 2026-12-09): GSQ-RCO's sixth shard was never missing, it is a
  naming mismatch.** Older entries in this file, ADR-0016/0017/0018 and `engine/README.md` all recorded "neither machine
  has that shard", "the three manifests list only five entries" and "the arithmetic does not close (1042 against a declared
  1043)". None of the three holds: the shard ships as the engram table (the file itself declares `split.no=5`,
  `split.count=6`, `split.tensors.count=1043`, `n_tensors=1`), `SHA256SUMS`/`sizes.expected`/`verify.log` **each list seven
  entries and include it** (sha256 `3dac4c54…`, 110,595,290,816 B, `OK`), and once it carries the `-00006-of-00006` suffix
  the set is **6/6 on disk with 1043 tensors == the declared 1043**, and llama.cpp loads it with `vocab_only`
  (`size=265,815,340,768`, `params=748,494,643,824`). The only reason it was skipped is that **its filename carries no shard
  suffix**, so pattern-based discovery passed over it. What still holds: the whole set is 265.8 GB (247.57 GiB) and does not
  fit one 124 GiB box, so G12's blocker moves from "no shard source" to "does not fit a single machine". Published sections
  are not rewritten; the correction lives in dated addenda at the end of ADR-0016/0017/0018, and the GSQ-RCO row and
  footnote ② in `engine/README.md` are corrected in place. The conclusion was written on 2026-12-01 but only ever existed on
  a closed branch (`fix/gsqrco-shard6-errata`, PR #18) and never reached the main line.

- **The streaming measurements, and the status board closed out (2026-12-09): one criterion failed first, and the
  cause was a beat that skipped a cycle.** Through the router, a 235K request: TTFT **1148.5 s** against the
  backend's own `prompt_ms` of 1,148,422 = **1.0001** (the TTFT *is* the prefill time; a client cannot receive an
  earlier byte). 2/4/8 concurrent streams against a direct connection: **0.9954 / 1.0002 / 1.0093**, N/N complete
  every time. A hang-up mid-prefill brings the slot back in **8.2 s**. The largest gap between frames during the
  prefill was first measured at **9.884 s** against a <=6 s criterion -- not jitter: the beat thread woke, found
  itself a few milliseconds early and `continue`d, which dropped a whole tick and made the next one wait a full
  interval. At a 15 s setting that is 30 s of silence, which is exactly where a client that counts to 30 gives up.
  Waiting for "the moment `_last + every`" instead re-measured at **5.0 s**; the old number is kept in the findings
  rather than overwritten. Two more things recorded: the backend pings on its own every 30 s with a bare `:`
  comment, so the 5 s beat *tightens* the deadline rather than filling a gap; and `-t` (CPU threads) is a
  **negative** at 31,933 tokens (default 16 / `-t 8` / `-t 32` prefill 511.83 / 506.03 / 505.00 t/s, GTT identical
  byte for byte), the same class as "batching is not a lever". ROADMAP gains three rows and its "next safe action"
  moves from "two things remain" to "three things that all need a criterion first"; `engine/README` gains
  "streaming and overload" and "`-t` is not a lever", and its "next steps" section is rewritten. Evidence in
  `e3/stream/`, `e3/stream2/`, `e3/cputhreads/`.

- **Overload now has a definite answer (2026-12-09): the queue has a limit, the wait has a timeout, and
  a request that cannot be served gets 503 with `Retry-After`.** `SlotPool.acquire` had **no timeout**: the
  N+1-th request simply queued, the client's own timeout fired first, and the server kept holding a
  connection and a thread while looking dead. `limits` in `serve.json` now carries `queue_max` (default 32)
  and `queue_timeout_s` (default 30 s); a full queue answers **immediately** and a timeout answers too, both
  with `Retry-After`, and the body reports `waiting` and `retry_after_s`. The structural detail that matters:
  **admission must finish before any response byte is written**, and a generator body does not run until the
  first `next()` -- so `open_stream()` is split into `_prepare()` (takes the slot, may raise) and the frame
  iterator. Without that split a streamed request's queue timeout could only show up as a 200 that stops
  mid-body, which the client cannot read as overload. The non-streaming path goes through the same
  `_prepare`, so it no longer waits forever either. `/stats.counters` gains `rejected_full` and
  `rejected_timeout`. The known gap is in the ADR: `queue_max` is per backend, so two saturated boxes allow
  twice the queue. ADR-0029 is now accepted, with an "overload" section appended.

- **Streaming (2026-12-09): a client can finally see a TTFT, gets a frame every 5 s during a long
  prefill, and a hang-up actually stops the backend.** ADR-0029. Until now the router read the whole
  response and then returned one JSON: a 235K request meant 19.2 minutes of silence, and a desktop webview
  has already declared such a request dead at 60 s -- **the backend produced a perfect answer for a client
  that had left**. A `stream: true` request is now passed through as SSE, byte for byte, with the `data:`
  lines parsed on the side only for accounting; the response carries no `Content-Length`, uses no chunked
  framing and ends with `Connection: close`; during a prefill a `: beat` comment goes out every 5 s. The
  probe (`e3/stream/probe-findings.md`) corrected two assumptions first: this build's `/completion` **does
  not send `data: [DONE]`** -- its last frame is `{"stop": true, ..., "timings": {...}}` -- and `timings`
  is available. Cancelling is where this change actually got hard, and it was wrong three times: closing
  the downstream connection **does not** stop the backend (measured directly: after `resp.close()` it keeps
  prefilling; `shutdown(2)` stops it in 3.3 s); during silence there is nothing to write, so only the beat
  can hit the dead connection, which makes "the beat failed" an action rather than a log line; and the
  exceptions after an abort came in several shapes (`BrokenPipeError` / `ConnectionAbortedError`, then
  `AttributeError`), so accounting now reads `stream.aborted` in a `finally` and no longer depends on which
  exception arrives first. Measured: short request TTFT 0.173 s; 31,933 tokens TTFT 62.08 s with 13 beats
  meanwhile; a hang-up releases the slot and stops the backend in 10.05 s (beat 5 s x 2 + 3.3 s for the
  backend to react). Incidentally, the backend pings on its own every 30 s with a bare `:` comment -- the
  5 s beat *tightens* the 60 s client deadline rather than filling a gap in the backend. One JSON line per
  request goes to stderr and `/stats` gains `counters`. Evidence in `e3/stream/`; ADR-0029 also records the
  runtime boundary -- when this layer would stop being Python, judged by connection count and routing
  overhead, neither of which has arrived.

- **The plan now writes the deployment config (2026-12-08): `plan_run --serve-config`, and transcription
  errors have nothing left to transcribe.** ADR-0028 lets the router *verify* a plan at startup, but the
  plan still had to be copied into `serve.json` by hand -- verification caught a typo, it did not remove the
  typing. `plan_run --ctx 262144 --slots 4 --allow-output-change --base serve.json --serve-config out.json`
  now writes the tier into every upstream's `plan: {slots, ctx_per_slot, fa}`, drops the bare `slots` (one
  source, not two), and the result is exactly what `serve.py` checks at startup. `--base` and
  `--serve-config` come as a pair; the base is required because the fingerprint (model sha, build id, ctx,
  KV type) is deployment data. Two refusals: **a RoPE plan is never written** (serve.json cannot carry
  `--rope-scale`, and `check_plans` only looks at `total_slots` and `n_ctx`, so it would wave an un-RoPE'd
  backend through -- what the verifier cannot see, the generator must refuse itself), and nothing is
  written when `planner.problems()` is non-empty. Appendix added to ADR-0028; code and docs only, no new
  measurements.

- **Documentation debt paid (2026-12-08): three ADRs turn accepted, and the deployment guidance gains the
  "how many slots per box" paragraph.** ADR-0021 (E5-1 negative result), ADR-0022 (S1: six criteria all
  passed, plus the appended long-context and cache accounting) and ADR-0028 (plan-driven deployment,
  merged as PR #45) still carried `proposed` in their status line, which no longer matched the repo --
  the rule is that the flip happens in the next PR, so this is that PR; the three rows in
  `docs/decisions/README.md` follow. The deployment section also gains the line it was missing:
  **one 256K slot per box buys throughput** (8 concurrent 31,933-token requests: single box 523.88 s,
  two boxes **2.011x**), while **four 256K slots per box buys capacity** (FA required, ADR-0027 and R4) --
  the two are different purchases, since more slots do not buy throughput (`np=2` decodes each stream at
  0.77x, `np=4` totals 1.26x, ADR-0024). Documentation only, no new measurements; evidence remains in
  `e3/dual2/` and `e3/router4/`.

- **Dual-replica serving at long context (2026-12-08) -- the last unmeasured cell of ADR-0022.**
  Both boxes now hold IQ4_XS (four shards, byte-identical), so three legs went out through
  `engine/cli/serve.py`: (1) one 256K slot per box, 8 concurrent 31,933-token requests, single box
  **523.88 s** vs two boxes **260.51 s = 2.011x** (four requests each; 517 of 518 samples had both
  boxes busy at once), per-request p50 **163.76 s** against **293.29 s** -- almost exactly the 1.995x
  ADR-0022 measured on olMoE at 4,096 context, because each box has its own bus and length does not
  change that. (2) Two 235,885-token requests issued together through the router landed on different
  boxes: **1147.1 / 1137.9 s**, GTT 73.73 GB each (request wall clock, excluding the 150-180 s load;
  adding it back gives 1323 s, still inside the criterion). (3) Document-level caching at 256K **is
  economic**: the slot file is **7.61 GB**, saving it takes **2.62 s** (about 2.9 GB/s), and re-asking
  the same `X-Doc-Id` returns in **2.4 s** with `prompt_n` 235,886 -> **4** (1/482) and byte-identical
  output -- far better than ADR-0022's 2.4x at 3.6K, and the longer the context the better the trade.
  Appendix added to ADR-0022, evidence in `e3/dual2/` and `e3/kvcache256/`.

- **A remote node no longer forgets a file it cannot delete (2026-12-08).** One 256K slot file is
  7.61 GB, so a 64 GiB budget holds eight documents and ADR-0022's known gap -- "eviction on a remote
  node is not done" -- starts to bite at once: on a `local: false` node `evict()` could not delete
  anything, yet the old code dropped the index entry, leaving the disk growing behind a ledger that
  had forgotten the file. A remote node now **refuses a save past its budget**
  (`engine_cache.save_refused` says why), `evict()` returns nothing there instead of orphaning files,
  and `/stats` reports `over_budget`. Local (`local: true`) behaviour is unchanged.

- **Deployment config can carry the planner's plan (2026-12-08), and the backend is asked to confirm it
  at startup.** `planner` emits a plan (how many slots, how much context each, whether FA is on) while
  `router` read one integer `slots` out of `serve.json`; nothing tied the two together. That drift has
  already happened once -- ADR-0022 states "one in-flight request per backend" while the `serve.json`
  example carries `"slots": 2` -- and the cost is asymmetric: writing too many sends `id_slot` past the
  slots the backend actually has. An upstream block may now carry `"plan": {slots, ctx_per_slot, fa}`
  (which overrides a bare `slots`), and the router reads the backend's own `/props` at startup, comparing
  `total_slots` and each slot's `n_ctx`. A disagreement **refuses to start** and names the upstream, what
  the plan said and what the backend reported; a backend that is merely unreachable is a **warning**, not
  a refusal, because the router is built to route around a dead box (S4 A4). `fa` is recorded but not
  verified -- `/props` does not report it. `plan_run --json` gains an `fa` field, so its
  `{slots, ctx_per_slot, fa}` can be pasted straight into `serve.json`, and `router.stats()` reports the
  plan per upstream. [ADR-0028](docs/decisions/0028-plan-driven-deployment.md); four slots behind the
  router were measured to work (`e3/router4/`).

- **Slot pools follow the request (2026-12-08) -- ADR-0025 section 3, finished in code; one request
  now gets one slot by default.** The rule was decided, but `slot_plan` implemented "as concurrent as
  possible": the tier table was walked in ascending `ctx_per_slot` and the slot count fell out of it
  rather than being chosen. The instance is in S4's own data -- a 58,928-token request used to get
  `4 x 65_536` (pool 262,144), which is exactly the pool that killed both boxes, while the leg that
  passed (`-c 65536`) is `1 x 65_536` (pool 65,536) in tier form. `slot_plan` now sizes the pool to the
  single request unless `--slots N` asks for concurrency, and the table gains the measured single-slot
  tiers `1x64K` / `1x128K` / `1x256K` (`2x64K` and `2x128K` were never measured, so they are not
  listed). A 235,885-token request therefore drops from a **524,288** pool (2.22x the request) to
  **262,144** (1.11x); `--allow-output-change` and `--slots` are now separate knobs, and the `4 x 256K`
  tier needs both. **A smaller pool does not make 235K fit**: B-line's B0-1 ran `-np 1 -c 262144 -fa off`
  and was OOM-killed, so 235K fails because `-fa off` does not fit -- the long-context constraint is the
  ~13.5 GiB pp compute buffer (the same number C1 hit). Section appended to
  [ADR-0025](docs/decisions/0025-crossbox-fastlane-and-512k.md), evidence in `e3/s-line/s4/`, `e3/b-line/`.

- **B line: the 235K dual-box retest (2026-12-08) -- S4's downgraded criterion is met.** One 235,885-token
  request on each box, sent at the same time: host-a **1286.8 s = 1.020x** and host-b **1224.4 s = 0.971x**
  against a same-instrument single-box baseline (1261.3 s), with GTT peaking at **73.73 GB** on all three
  legs (ceiling 128.85 GB) => the "each box <= 1.15x" criterion **passes**, and the two boxes do not slow
  each other down. One precondition has to travel with the result: **`-fa on` is required** -- with `-fa off`
  three attempts were all killed by the kernel's global OOM killer (`llama-server` finished the prefill and
  died producing the first token, peak 108.92 GB; `llama-cli` was killed at 571.9 s, peak 111.05 GB) against
  122.9 GB of managed memory and `Swap: 0`, while the same `-fa on` leg needs only 73.73 GB.
  [ADR-0025](docs/decisions/0025-crossbox-fastlane-and-512k.md) gains an appended section, evidence in
  `e3/b-line/`; ADR-0027's status flips to accepted in the same change.

- **C-line capacity (2026-12-08): four 256K slots fit only with FA on.** Three fit legs on host-a
  (`-np 4 --kv-unified-per-slot 262144`, a 1,048,576-token KV pool against a 128.85 GB ceiling):
  f16 + `-fa off` **does not start** -- the KV pool allocates, then at 2 min 18 s the 13,817.34 MiB pp
  compute buffer fails with `cudaMalloc failed`; f16 + `-fa on` **starts** and serves four concurrent
  6,413-token requests with a GTT peak of **98.96 GB**; KV q8_0 + `-fa on` also runs at 86.05 GB but is
  **not adopted** (13 GB saved for 37% less decode, and f16+FA already fits). The planner gains a
  `4 x 256K` tier (with `-fa on`) -- now behind both `--slots 4` and `--allow-output-change`, see the
  entry above. [ADR-0027](docs/decisions/0027-four-slots-at-256k.md), evidence in `e3/c-line/`; ADR-0026
  status flipped to accepted in the same change.
- **Q-line quality criterion (2026-12-08): neither `-fa on` nor KV q8_0 loses a level at 262k.**
  The criterion reuses the L6/ADR-0019 five-level retrieval set (235.9k-token corpus, byte-identical sha per
  level) and adds two arms on one build (`b1-79c69f4`): Q0 f16+`-fa off` as the baseline, Q1 f16+`-fa on`,
  Q2 KV q8_0+`-fa on`; all 15 legs exited 0. All three arms are **H1/H2/H4/H5 PASS, H3 FAIL**, and even the
  H3 failure has the same shape (`A1: NONE`) => **both arms pass**, and the planner is untouched this round.
  Timing measured alongside: at 235.9k FA is **1.94x** on prefill and **7.6x** on generation (1.7 -> 12.9 t/s);
  q8_0 leaves prefill alone and drops generation to **0.63x** -- it buys memory, not speed. Correction to an
  older record: L6's "f16 baseline" was in fact taken with FA in effect (12.9 against 1.7 t/s), so speed
  numbers must not be mixed across those two builds. "Twice the capacity" still does not hold; it needs a
  separate fit measurement. [ADR-0026](docs/decisions/0026-q-line-quality.md), evidence in `e3/q-line/`.

- **S4 cross-box fast lane / 512K / slot-pool sizing (2026-12-07)**: a short request behind a long prefill
  takes **43.3 s** on the same box and **0.060 s** across boxes; 512K **starts** with `-fa on` (GTT 81.65 GB,
  ids differ from 256K, still behind `--allow-output-change`); two boxes prefilling 58,928 tokens in parallel
  sustain 330 / 318 t/s with a wall of **187.7 s against 182.0 s single-box = 1.03x**; and **the slot pool must
  be sized to the request** -- a 58,928-token prefill killed both boxes at a 262,144 pool and passed with
  `-c 65536`, so the planner tiers are now 4x64K / 4x128K / 2x256K / 1x512K. The 235K dual run never finished
  (three attempts), so what shipped is the 59K result -- a downgraded criterion, not a met one.
  [ADR-0025](docs/decisions/0025-crossbox-fastlane-and-512k.md), evidence in `e3/s-line/s4/`.

- **S3 slots and 256K/512K (2026-12-07): two 256K slots work, 512K does not start.** One box, one
  2-slot backend (`-np 2 --kv-unified-per-slot 262144`): two concurrent requests completed, GTT peak
  95.27 GB; four 128K slots also started. Concurrency costs per-stream speed: at `np=2` each stream
  decodes at **0.77x** the single-slot rate while the aggregate is only **1.064x** (at `np=4` per-stream
  is 0.3-0.6x) -- **slots buy capacity, not throughput**. 512K was **OOM-killed** after RoPE was accepted;
  ngram self-speculation was 0.92x with identical ids; and **a free slot on the same box is not
  isolation** (a short request took 43.3 s behind a long prefill), so the fast lane became cross-box.
  The router now accounts per slot (`SlotPool`, `id_slot` passthrough, prefix affinity measured at
  `prompt_n 2175 -> 11`), and the planner refuses 512K with the measured reason.
  [ADR-0024](docs/decisions/0024-serving-slots-and-256k.md), evidence in `e3/s-line/s3/`.

- **S2 config sweep (2026-12-07): what batch, load mode and FA are worth -- NOT MET.** One model, only the knobs
  changed, swept at 7,300 and 117,914 tokens: `-b 512` against `-b 2048` was -1.4% / +1.5%, so **batch is not the
  lever** (the P3-vs-L4 gap is a different model); `-ub 2048` and `-lm none` both **abort with ROCm OOM** at 128k,
  and those two are now refusal rules in `engine/serve/planner.py`; `-fa on` is **1.579x** at 128k (198.2 -> 313.0
  t/s, confirmed through the CLI) but the sampled ids diverge from token **9** (token 10 at 8k), so it stays an
  explicit throughput-only option. New `engine/cli/plan_run.py` plus 10 unit tests.
  [ADR-0023](docs/decisions/0023-s2-config-sweep.md), evidence in `e3/s-line/s2/`.

- **S1 serving layer (2026-12-07): two-replica routing 1.995x, and a repeated document question prefills 1/46 as much.**
  The engine now has a component on the real execution path: `engine/serve/` (router + document-keyed KV cache on
  disk) and `engine/cli/serve.py`, with 12 unit tests. One `llama-server -np 1` per box, 8 concurrent requests x
  256 tokens: aggregate **140.066 vs 70.195 t/s = 1.995x**, split 1024/1024 tokens across host-a and host-b. A second
  request for the same document: `prompt_n` **3,635 -> 8**, `prompt_ms` **1,250.5 -> 27.1** (1/46), and the cached path
  produces **16/16 identical ids** against a cold recompute; p50 under load **9.14 s** against 16.41 s on one box.
  The cache key carries a model/build/ctx/KV-type fingerprint, so a rebuild invalidates it. **Not measured**: two
  replicas at long context -- both boxes only have olMoE (`n_ctx_train` 4,096) and IQ4_XS exists on host-a alone.
  New [ADR-0022](docs/decisions/0022-serving-router-kvdisk.md), evidence in `e3/s-line/s1/`.


- **E5-1 dynamic balancing (2026-12-07): the break-even is computed from recorded measurements, no project.**
  ADR-0012 deferred dynamic rebalancing to E5 and left a trigger (local hit rate below the point where
  All-to-All costs less than the eviction it avoids) -- that is a *comparison*, not a new experiment, so it is
  computed from the E2/E3/E4 numbers already in the tree (`e3/p-line/e5/break_even.py`): full dynamic EP moves
  **487.5 MB per token** (**70.2 ms** over both rails, **14.1x** the 4.975 ms single-box step, 28.2x over one
  rail), while E4-b's measured traffic is **39.5 KB per token** (**12,356x** apart); the two ranks already take
  **48.77 / 51.23** of the local work (1.23 percentage points of headroom to balance) against a two-box deficit
  of **+19.7%...+34.4%**; the hit rate at 0.125 GiB is **80.24% / 95.34%**, so the trigger does not fire; and on
  capacity, 247.57 GiB of weights into 248 GiB of two boxes leaves 0.43 GiB while KV+compute at 262k measures
  39.1 GiB. New [ADR-0021](docs/decisions/0021-e5-dynamic-balancing-break-even.md); ROADMAP's E5 section and
  status board are rewritten with it, and E4's "247.57 GiB > 248 GiB" inequality is corrected to "0.43 GiB short
  of headroom, not enough for KV+compute" (the conclusion is unchanged). E5-2 (finer EP) and E5-3 (a different
  backend) still have no consumer and no criterion, so neither gets a project.
- **E1b output-identity measured (2026-12-06): moving expert weights to the host tier changes the sampled token
  sequence -- a negative result.** P1's KV arms become placement arms: same `llama-server` `/completion` +
  `return_tokens` channel (this build's only ids outlet), 4,096 context, one 3,625-token deterministic prompt,
  256 greedy tokens, only the placement flags changed. `-ncmoe 8` diverges from A0 at token **75**
  (**175/256** positions differ) and `-ncmoe 16` at token **44** (**197/256**); both arms repeat byte-for-byte
  across their two legs and every leg returns `n_ids = 256`. The arms are not no-ops: every two layers move
  GTT -460 MB and host RSS +480 MB, the same coefficient P3 measured (8 layers -1.93 GB / +1.91 GB,
  16 layers -3.88 / +3.81 GB). A same-device arm was added to answer "placement alone": a 3-line fork patch
  makes the device host buffer type (`ROCm_Host`) selectable by `-ot`, and that arm matches `-ncmoe 8` on
  **buffer accounting, graph splits (26/18), ids and generation rate** -- so this build has no reachable
  "weights on host, compute on device" configuration (CPU peak 110% -> 1090%, graph 2 -> 26 splits) and the
  tier cannot be separated from the compute path. E1a's "all 3072 expert units share a sha256" therefore does
  **not** upgrade to "output unchanged token-for-token"; new
  [ADR-0020](docs/decisions/0020-e1b-output-identity.md), with ROADMAP's E1b row and engine/README's gap
  section rewritten. Not claimed: one model, one build, one prompt, 256 greedy tokens, ids only (no logits).
- **Follow-up measurement (2026-12-05): concurrency buys no throughput at long context.** With 32k slots and
  128 greedy tokens: np=1 gives 21.56 t/s on the single stream, np=2 totals 19.51 and np=8 totals **19.64**
  (per-stream squeezed to 1.0-7.3). The 2.7x at 4,096 slots only holds at short context, where decode is not
  KV-bandwidth bound. Serving conclusion: use np=1 for long context.
- **Correction (2026-12-05): the P3-B capacity claim was wrong.** The previous entry said 262k at np=8 needs
  139 GB; the measurement is **38.94 GB** (8 slots x 32k, 257,416 prompt tokens), a threefold margin. Two
  mistakes: `-c` is **split across slots** (`n_ctx_slot = c/np`), so total KV is `c x 30,976 B ~ 8.1 GB`
  regardless of np; and the baseline should not have been llama-cli's 73.7 GB (the server shows 39.2 GB for the
  same context). The knob still does not get a project, but for a different reason: this tier is not short of
  memory. Also corrected: concurrency does **not** raise aggregate prefill (np=1 1,676 t/s vs np=8 1,740 t/s);
  what it costs is per-slot context length.
- **P3-A / P3-B measured (2026-12-05): both NOT MET.** Line A added an env switch to the fork that forces small
  `MUL_MAT_ID` batches onto the expert-grouped MMQ path (each expert read once): at `-np 8` the median is
  **422.38** against the 424.29 t/s baseline (**-0.45%**), with identical text sha256 across six runs, so expert
  weight traffic is not the bottleneck at this shape and no new kernel is written. Line B hit a precondition: this
  build's `llama-server` caps the slot context at `n_ctx_train` (4,096 for OLMoE), so `-c 262144` is ignored; using
  the L-line KV figure of 30,976 B/token, 262k at np=8 needs about 139 GB against 128.8 GB, while `-ncmoe 16`
  frees only 3.84 GB -- the knob is too small. Side finding: `-np` parallelism is real, 424 t/s aggregate at np=8
  against 155.7 at np=1 (2.7x) with 4,096-token slots.
- The P line closes here: P1 / P2 / P3 / P3-A / P3-B, **five attempts with no lever**, all logged in ADR-0019.
- **P3 measured (2026-12-04): NOT MET.** A 20-point `-ncmoe` 0..16 sweep at prompt lengths 7,300 and 29,400
  shows **both** pp and tg falling monotonically (7.3k: pp 4004.6 -> 2993.3 t/s, tg 204.1 -> 108.5 at 16 layers;
  29.4k: 2079.2 -> 1780.1, 204.4 -> 111.8). No point beats N=0, let alone the +20% criterion. The tg dip at
  `-ncmoe 2` in the single-repetition pass (76 t/s) is 183.8 with three repetitions, so it was noise, not a peak.
  Memory moves house rather than shrinking: every two layers drop the GTT peak by ~460 MB while host RSS rises by
  the same amount, leaving the sum unchanged. The verdict therefore lands on the P3 row's "monotone decline ->
  the dispatch order has to change" branch; the pre-run instrument change and the non-claims are recorded in
  ADR-0019.
- P2 closure (2026-12-04, signed by the maintainer): **P2 is closed and the budget moves to P3.** The dedup rate is measurable (B=8: **78.44%** on the number-word prompt, **55.76%** on prose; real 8-token ubatches via `-ub 8` give 79.07% / 55.88%, within 0.03 / 0.01 percentage points of regrouping consecutive positions), so "dedup rate <5% -> drop it" does not fire. **There is no dispatch-side gain, though**: per the HIP sources, the 1,778-token prefill takes the MMQ path where `mm_ids_helper` already sorts ids into a per-expert compact tensor (each expert's weights read once), while a batch of `ne2 <= 8` takes the MMVQ per-slot kernel and this HIP build compiles `ggml_cuda_should_use_mmq_few` down to a stub returning false. The shapes this line runs are prefill 1,778 and decode 1, where dedup buys nothing. Criteria and pre-registration: the 2026-12-04 addendum of ADR-0019.
- **E2's conclusion is rewritten on valid data**: at 0.125 GiB the q4_k_m byte hit rate is **80.24%** on prose and **95.34%** on the number-word prompt (the old table said **0.85%**), and at 0.25 GiB 95.13% / 95.49%; the routing profile is top-1 **7.6%-12.5%** with 90% of visits needing **33-50 of 64** experts. "Near-uniform routing" is withdrawn and "the expert cache is only worth byte accounting" becomes "a small budget already captures most accesses". ADR-0019's Context and ROADMAP's E4 paragraph are corrected with it (the E4 verdict itself rests on the capacity arithmetic).
- P3 started (2026-12-04): a `-ncmoe` 0..16 sweep at contexts 8,192 and 32,768, pre-registered at the end of ADR-0019. The mechanism to accept before the first leg: `-ncmoe` is an entry in `params.tensor_buft_overrides` (`common/arg.cpp:2738`), so on a UMA box it changes who computes rather than where the bytes live; every point therefore records the GTT peak and the host RSS peak together.

- Trace semantic gate (2026-12-04): **a semantic gate on top of the shape checks**. Added `routing_sanity()` in `engine/backend/trace.py`, `engine/cli/trace_check` (`--strict` exits 1 unless the verdict is ok), `engine/tests/test_e3_trace_sanity.py` (8 cases), a one-line WARN from `trace_stats` when the verdict is not ok, and `.gz` support in `read_trace`. Three signals: block-partition rate (does one group cover every expert), the zero-repeat share against the value independent-uniform routing would give (scaled by group size, so it loses power on models with many experts), and the pooled distinct ratio against independent uniform; grouping follows `step` when the dump has it (the real ubatch) and only falls back to `top_k` runs when it does not. **The reason is a real defect**: `ggml_argsort_top_k()` returns a view of the full argsort (`ne[0]=k` but `nb[1]` is still `n_expert×4`) and the capture read it back as one contiguous copy, so inside a multi-token ubatch every block of 8 rows is one token's whole 64-entry argsort — no repeat inside a block, per-layer counts of exactly 222/223. The **prefill region of `olmoe-1b-7b-q4km.clean.jsonl.gz` (26,671 rows = 58.2%) is therefore not router output**; strict validation, three byte-identical reruns and `build_hotness` reporting zero unknown layers all passed it. After the fix (read row by row at `t->nb[1]`, fork-side, kept out of git) one recapture on the same machine, prompt and `-b 2048` gives `trace_check=ok` (block partition 0/3458, distinct ratio 0.339) and **1008/1008 generation rows byte-identical** to the old file, so only the multi-token read changed. The old file is marked pre-fix and its prefill region must not be used for any routing statistic; cause and gap are in the 2026-12-04 addendum of ADR-0015.
- P-line P2 entry measurement (2026-12-04, valid recapture): the within-ubatch expert-id dedup rate (`1 − Σdistinct/Σslots`, pooled) is **78.44% at B=8** (prefill **79.04%**, generation **62.57%**; B=2 35.61%, B=4 62.52%, B=16 87.74%, with the generation figure moving between 60.68% and 62.68% depending on where the block phase starts) against a geometric floor of **34.4%** for independent uniform routing, so the pre-registered "dedup rate <5% ⇒ drop it" rule **does not fire**. Methodology: the number-word prompt is degenerate and routing collapses on it (the hottest expert takes 12.4% of layer 0's prefill slots where uniform is 1.56%). A second valid capture on English prose (same machine, same capture args, `trace_check=ok`) gives **55.76% at B=8** (prefill 55.89%, generation 51.38%), top-1 7.6%-12.1% and 90% of visits needing 33-50 of 64 experts, so the dedup rate does not depend on that degenerate prompt. The "8 consecutive positions" convention was checked against real batches too: the same prompt captured with `-ub 8` splits the prefill into 223 genuine 8-token ubatches and gives **55.88% at B=8**, against 55.89% from regrouping consecutive positions in the large-batch run (0.01 percentage point apart), The number-word prompt was checked the same way: 79.07% on real 8-token batches against 79.04% from regrouping. In both pairs only 70% of individual token decisions are identical between captures -- the batch shape moves single decisions, not the pooled ratio. **There is no dispatch-side gain, though** (checked against the HIP sources): a large batch (the 1,778-token prefill) takes the MMQ mul-mat-id path, where `mm_ids_helper` turns ids into a compact tensor sorted by expert so each distinct expert's weights are read once; a small batch (`ne2 <= 8`) takes `mul_mat_vec_q_moe`, which looks the expert up per (slot, token) and does not merge duplicates across tokens, and this HIP build compiles `ggml_cuda_should_use_mmq_few` down to a stub returning false, so a batch of 8 or less never reaches the grouped path. The shapes this line runs are prefill 1,778 (already grouped) and decode 1 (no duplicates), so dedup buys no bytes there; a 1,778-token ubatch has a dedup ceiling of 1 - 64/14,224 = 99.55% whatever the router does, and a batch of 8 would need 8-way parallel decode plus work inside the MMVQ kernel. Recommendation: close P2 as "measurable, but nothing to win" and move the budget to P3 — that is a criteria change and waits for a signature on the ADR-0019 addendum. E2's "both models route near-uniformly" is downgraded with it: that negative result came from the defective rows and does not reproduce on valid data (prose gives top-1 7.6%-12.1% and 90% of visits needing 33-50 of 64 experts). The hit-rate table was recomputed on valid traces too: at 0.125 GiB the q4_k_m byte hit rate is **80.24%** on prose and **95.34%** on the number-word prompt, against the old table's **0.85%**, so "no small hot set, the cache is only worth byte accounting" needs rewriting — that belongs to the P2 closure section.

- P1, KV quantisation (2026-12-03): `-ctk/-ctv` at q8_0/q4_0 buys **no speed**. At 262,144 the generation p50 against the same-context f16 control is **0.667× for q8_0 and 0.934× for q4_0** (gate ≥1.4×), and the GTT peak drops by **3.20 GB** and **5.22 GB** respectively (gate ≥4 GB, only q4_0 clears it), and **the token ids diverge too** — on `llama-server` sampler ids q8_0 departs from f16 at token 43 (147 of 256 positions), q4_0 emits EOS as its first sample, and on the CLI path all three arms' generation text differs from f16 at every context (earliest at byte 85); short and mid contexts gain nothing (0.97–1.00 at 8k/32k), and q8_0 gets worse as context grows (−16% at 128k, −33% at 262k). Quality was measured on q4_0 only: all five H1–H5 probes **pass** at 262k (H1/H2/H5 byte-identical to f16; H4 right answer with the cited row indices shifted by one; H3 two-hop now passes where f16 failed — the f16 + `-fa on` control still fails with a generation byte-identical to `-fa off`, so the flip is attributable to KV quantisation; still a single observation). The line stops at P1 by its own criteria and the budget moves to P2. Criteria and pre-registration live in `docs/decisions/0019-performance-line.md`; per-leg tables and methodology in the KV quantisation section of `engine/README.md`. Engine side: `kv.py`/`kv_budget.py` now account for K and V cache types separately with block quantisation (q8_0 34 B per 32 elements, q4_0 18 per 32) and reproduce the loader's 8192-cell allocation byte for byte (251,658,240 / 133,693,440 / 70,778,880 B).

- KV placement model (2026-12-03): added `engine/core/placement/kv.py` (per-layer KV accounting: how many layers keep K/V, the K-only indexer cache, the context-fixed recurrent state) and `engine/cli/kv_budget.py` (context sweep → bytes and "does it fit"). The reason is that the scalar formula is off by **3.2×** on a hybrid-attention model: from the same GGUF metadata, `n_layer × 2 × n_head_kv × head_dim × dtype` gives **96.00 KiB/token**, the per-layer path gives **30.00 KiB/token**, and the measurement gives **30.25 KiB/token** (GTT peak difference between `-c 16384` and `-c 32768`, divided by 16384 — 0.83% from the per-layer prediction).
- L line, single-machine long context (2026-12-03): the declared context of **262,144** is also the reachable ceiling on one box (nine points, all `rc=0`, no OOM; GTT peak 73,736,691,712 B, **51.3 GiB** spare); generation p50 **24.269 / 22.539 / 20.574 / 16.952 t/s** at 8k/32k/64k/128k; two runs of the same prompt are **byte-identical**; synthetic-haystack retrieval is **24/24** on the easy variant and **4 PASS / 1 FAIL** on five harder ones — **the two-hop case fails, answering `NONE`**, so 262k retrieval is not lossless and the break is in indirect reference rather than distance; `-nkvo` saves 7.50 GiB of GTT at **5.8×** slower generation (13.093 → 2.255 t/s) with unchanged output. Methodology and what is not claimed: the KV section of `engine/README.md`.
- Status board (2026-12-03): the stale E4 row is fixed — E4-a (PR #16) and E4-b (PR #17) are **merged**, `merge_bytes` 20,709,376 → **10,100,736 / 10,608,640 B**, p50 **7.193 → 6.687 ms/token**, device 4314.3 → **2454.3 MiB**. The local-first premise (near-uniform routing) does not hold, and the capacity arithmetic rules out the two-box form as well (265.8 GB against 124 GiB per box and 248 GiB for both). A new L stage and its gate are added.
- `docs/setup/` folded into `docs/npu/`: the bring-up document now lives at `docs/npu/npu-bringup.md`
  and the `docs/setup/` directory is gone (it held that one file).
- Closure (2026-12-01): E3 (TP=2 across two machines) **stops its speed line** by its own criterion — eight separate binaries, and the best of them is still **+19.72%** slower than one box (p50 5.956 vs 4.975 ms/token). Per-call instrumentation splits the gap and puts only **11%** of it inside the collective (**+8.8 µs/layer**); the other **72 µs/layer sits outside the callback and is unlocated**. The two-machine value is therefore restated as **capacity**: an expert shard holds **53.692%** (2,261,379,072 B) per rank and **2,439.2 MiB** of device, against **4,299.2 MiB** on one box. This round changes documentation and the status board only; no new experiments, no re-run of the performance line.
- Visibility: restored to **public** by owner instruction on 2026-11-29; before the change an identifier scan (106 working-tree files plus full history: 312 blobs / 117 commits / commit messages, 0 hits) and a stale-object probe (`ba68a44`, `320e462`, `1f4c81b` all 422) were run. A `protect-master` ruleset went live the same day: pull request required, 0 approvals, squash only, no force-push, no branch deletion, linear history, empty `bypass_actors` — **direct pushes to `master` are closed**.
- Closure (2026-12-01): E3-min is recorded as **COMPLETE**; E1b/E2's **measured half is recorded as complete**, while E1b's "output unchanged token-for-token" is **explicitly recorded as unverified** (this repository has no forward path; the evidence stops at expert-slab bytes). E3 (TP=2 across two machines) is measured on the `feat/roce-transport` branch and **stops its speed line** by its own criterion — eight separate binaries, the best still **+19.72%** slower, only **11%** of the gap inside the collective and **72 µs/layer outside the callback and unlocated**. Its value is restated as **capacity** (an expert shard holds 53.692% per rank and 2,439.2 MiB of device against 4,299.2 MiB on one box). This round changes documentation and the status board only; no new experiments, no re-run of the performance line.
- Visibility: by owner instruction (`PATCH private`, 2026-11-13), strix-hybrid moved from public to **private**; anonymous homepage/raw/codeload measured 404 and anonymous clone 401, while owner refs and tags are intact. Publication discipline is unchanged; becoming public again requires a separate explicit instruction.

- Added `tools/build/` (`toolchain.mk`, `lib-hash.sh`, `lib-check.sh`) and `docs/build.md`, pinning
  `--gcc-install-dir` for the HIP build. Box 395-B carries both gcc-15 and gcc-16 headers, so clang resolved
  `c++/16` there and the two `libggml-hip` builds differed by 248 bytes (host `.text`/`.eh_frame`/`.got.plt`
  only; the GPU fatbin segment was identical, `0ff7160f`). Every two-machine number before the twelfth round
  ran on a non-equivalent pair of libraries. `make lib-hash` and `make lib-check A_HOST=... B_HOST=...` now
  compare both ends and fail when they differ; the rule "a cross-machine GPU result is comparable only when
  lib-check passes" is written down in `docs/build.md`.
- Removed `tools/roce/rpc-multirail/` (215 KB): the RPC multirail patch set (a 1,601-line `transport.cpp`
  copy, a 1,405-line diff, three block logs, four appliers) is superseded by the self-built runner in
  `tools/runner/`, and RPC is no longer a route here. Historical entries describing it stay as a record; the
  paths they mention were deleted in this change.
- E4-a (first expert-parallel version, 2026-12-01): new `--ep 1` and `ggml_comm_ep_merge`. Both ranks still run the
  expert GEMMs at the full slot shape `[n_embd, n_expert_used, n_tokens]` (remote slots hold a remapped
  placeholder); right after the expert output and before the epilogue, each rank **exchanges the whole block and
  picks slot by slot** — its own slot keeps its value, a remote slot takes the peer's — with no floating-point
  arithmetic at all, so the weight multiply and the slot sum run in exactly the single-machine order. Measured on
  two boxes with olMoE: `--logits-out` is **byte-identical** to the single-box reference (`cmp` reports no
  difference; ids match too), `EP mode=1 merge_calls=256 merge_bytes=20709376 ndiff=0`, local hit rate 0.4877 /
  0.5123 (the two ranks' own counts sum to the 2528 slots), device occupancy 4314.3 -> **2454.3 MiB**. Negative
  control: an EP client with no server exits rc=1 and writes no ids. This version saves memory, not arithmetic
  (remote slots are still computed as placeholders); p50 4.976 -> 7.193 ms/token is the communication cost, not a
  regression.
- `tools/roce`: new `alltoallv_bytes`, a variable-length all-to-all counted in **bytes**. `alltoallv_i64` counts in
  int64 elements, so moving f32 payloads either drops tail bytes or forces padding; the new function copies its
  semantics minus that scaling and keeps the control-plane consistency check. Three configurations (multiple of 8,
  an odd 37 bytes, and a zero-length segment) compare equal with `memcmp` on the peer, ASan/UBSan clean on 395-B.
- E4-b (2026-12-01): the EP merge now sends **only the slots this rank owns**. Ownership splits the slots into two
  disjoint halves, so what a rank sends is exactly what the peer is missing; both ranks pack in the same
  enumeration order (t outer, s inner), so no index list has to cross the wire. Chunks carry the real remaining
  length instead of rounding a 32 KiB half up to a 64 KiB window (the first version did that, and `pad_bytes` is
  what exposed it). One 8-byte AllReduce per layer is gone: the two lengths are `n_own*elem` and
  `(total-n_own)*elem`, so a disagreement about ownership now fails the transport's control-plane check instead of
  a count check. Measured on two boxes with olMoE: `merge_bytes` 20,709,376 -> **10.10 / 10.61 MB** (the two ends
  sum to the old total), `pad_bytes=0`, p50 7.193 -> **6.687 ms/token**, and ids/logits stay **byte-identical** on
  the existing gate leg (5-token prompt, 16 decode steps). New `--ep-no-comm` timing control: that leg is p50
  5.162 with 4 us inside the node, so the gap is mostly wire (~1.5 ms/step), not the extra islands (~0.19 ms/step).
- Known limit found in E4-b: at a 320-token prompt the EP and single-machine logits differ systematically (all four
  rows, mean 0.07, max 1.02) while each side is deterministic across runs, so it is not noise; up to 160 tokens and
  on decode steps they are still byte-identical. The boundary is measured, the cause is not: it is not located yet
  (suspected to be graph splitting / kernel selection changing with batch size).
- Record-boundary pass (agent-ready-repo-spec 3.3.0's `documents/environment-independent`, tag v3.3.0 published):
  content that only held
  for one machine left the repository.
  - `docs/setup/395-b-npu.md` (host name, local source layout, local Python paths) became the
    machine-independent `docs/setup/npu-bringup.md`: the two reproducible traps stay (IOMMU off by default;
    an 8 MB memlock makes XRT fail its 64 MB mmap) written as premise + fact + how to verify, with
    `<mlir-aie-src>` / `<xrt-src>` / `<venv>` placeholders; the host-specific details moved to the local log.
  - `.tasks/TASK-001.md` (a status card with local evidence paths) left the repository: its status and evidence
    moved to the local log, and its contract field (`done_when`) no longer lives as a separate status file
    (guide/06 §3.4: do not create standalone status files).
  - `engine/README.md`'s model directory, `docs/npu/xclbin-build.md`'s cache and source paths,
    `docs/LESSONS.md`'s "本机路径", and `SECURITY.md`'s "本机工具链" are now environment-independent;
    the rule slug in `ROADMAP.md` and `xclbin-build.md` is corrected from `documents/machine-independent`
    to `documents/environment-independent`.
  - Kept and explained: the historical `CHANGELOG` entries, `ARCHIVE.md`'s archive pointers, and the
    experiment-premise paths in ADR-0015/0016/0018 (published record; and "the same path on both ends" is part
    of what those measurements were). `AGENTS.md` §5 and the issue template's placeholder namespace are rules,
    not environment.
- docs(adoption): the adoption record is re-signed at specVersion 3.3.1 (both new `should` items — `governance/commit-identity` and `documents/environment-independent` — are met; no criteria were tightened; the tier stays L2; the review date moves to 2026-03-02).
- docs(adoption): fix the compliance statement so unmet `should` items and not-applicable ones are stated separately (`governance/owner` added to the unmet list; `R061`/`R024`/`R026` moved into a new not-applicable section).
- docs(adoption): the adoption record is re-signed at specVersion 3.3.2 (no criteria changed).
- docs(adoption): re-signed at specVersion 5.0.0; re-audited against the 4.0.0/5.0.0 criterion sentences — the PR template gains an impact section and the CHANGELOG version sections gain bump rationales; still three unmet items (R005 / R060 required checks / R044), and the ruleset readback corrects the stale approval count from 0 to 1.
### Added
- **`libggml-hip` is one file on both ends, and the clean-tree entry point had been broken for fourteen rounds (round 50, new code: the `apply_tp.py` v11 entry repair plus the build scripts)**: since round 32 every GPU number has carried the same caveat — each end builds `libggml-hip.so.1.0.0` from the same sources and the two files differ. Round 32/34 used object files (148 of 150 byte-identical), ELF sections (11 of 31 identical, including `.hip_fatbin`), `.comment` (identical character for character) and the backend-claim table to conclude "one implementation, compiled twice", and Addendum 31 closed it at the section level. That was a judgement, not an identity: those trees had patches stacked on patches, each end ran its own `git archive`, and no round after 32 ever proved the **inputs** were byte-identical. This round removes the caveat by construction. **Three findings, and only one of them is the answer.** (1) **The compiler's C++ headers were different, and the fix is one flag**: measured with the toolchain's own driver rather than inferred from objects — `hipcc -E -x c++ -v /dev/null` resolves `/usr/include/c++/15` on A and **`c++/16` on B** (B carries two GCC installations), so the same `.cu`, at the same absolute path, with a byte-identical command line, included a **different libstdc++**; adding `-DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15` makes both ends resolve `c++/15`. That is the "different toolchain" class, and it is **not** incremental residue, a CMake cache, the build time, an embedded path or compilation-unit order — the other four were ruled out by construction (fresh tree, fresh build directory, `SOURCE_DATE_EPOCH=1764547200`, the same absolute path `~/src/e3-eq` on both ends, one `-j32` build). (2) **The TP applier's from-scratch entry point had been broken since v11 (round 36), for fourteen rounds**: replaying the chain on a pristine tree aborts with `llama-graph.cpp: v11 tp_pre anchor matched 0 times`, because v11 rewrites the *unguarded* `const bool tp_pre = g_tp_shard.axis == 2;` while `V8_MOE` has emitted the guarded form ever since (v8 was written after v11), and nobody replayed the chain from the start afterwards — rounds 33-49 each applied one more patch to an already-patched tree, the only path ever exercised. The repair is one marker in `patch_v11_gc`: when the anchor is absent but v8's guarded line is present, normalise that line to the marker v11 would have written (`// E3 R36 tp_pre`, which is also what v18 anchors on). **No graph statement changes.** (3) **Both ends carried a stale base MOE_TRACE header**: the `~/e3/patch` copy was a 11:50 file predating round 23's `step` key, so the from-scratch build died in `llama-graph.cpp:308: 'ubatch_seq' is not a member of 'llama_moe_trace'` (v14's dump needs the counter the deployed tree's header has); pushing the workspace copy (`2b6a488e`, the one the deployed tree was built from) to both ends makes the freshly patched header come out **`393e11aa` = the deployed tree's own header hash**. **Inputs and results**: one tarball (`git archive HEAD` of the fork on A, `79c69f4b`, `ea71b345…`, 38,864,570 B, shipped over rail0 and **sha256-verified on B before extraction**); one absolute path `~/src/e3-eq`; the same applier (`67cfb5c4`) applying `apply_moe_trace.py` then `apply_tp.py` (v6..v25 from scratch), `TPPATCH_RC=0`, with **the six patched source files byte-identical on both ends**; one cmake command line (recorded verbatim in the build log), `LC_ALL=C LANG=C TZ=UTC`, clang 24.0.0 / gcc 15 / `libstdc++ 5bb0d213` / `libamdhip64 3eb7b537` / cmake 4.2.3 / binutils 2.46 on both, `BUILD_RC=0` errors 0 warnings 13 on both (123 s / 122 s). **The full library table: five libraries identical, 150 object files identical** — `libggml-hip` is **`7d3242a150366052`, 83,676,552 B on both ends** (rounds 32-49: A `85b76cd2` 83,676,544 / B `14f26248` 83,676,296); `libllama 65e848f7` (6,093,104), `libggml 47cd9d9d` (59,552), `libggml-base 7e168925` (1,002,776) and `libggml-cpu 49d00932` (1,707,856) likewise, `LIB_SAME=5 LIB_DIFF=0`, `OBJ_SAME=150 OBJ_DIFF=0 OBJ_ONE_SIDED=0`; the two executables are one file each as well (`runner50 a83e467d`, 177,120 B, `comm_pair50 51674325`, 171,736 B, both from the same `g++ -std=c++17 -O2 -march=native` line with 0 warnings). The unified file is **neither end's old file** (+8 B over A's old one, +256 B over B's old one): it is the first build of this tree in which the `.rodata`/`.text` dead-block difference and the `std::` algorithm instantiations both come from one set of headers. The escape hatch prepared for this round (`readelf -S` tables, `objcopy` per-section hashes, `.comment`, `strings` for embedded paths) **was not needed — there is nothing to diff**; that is the honest status of the hatch: written, deployed, not triggered. **Then the GPU proof, because a byte-identical library is not a computation**: `runner50 a83e467d` (177,120 B) built on both ends against the fresh tree, both resolving `libggml-hip 7d3242a1` through the binary's own RUNPATH (`ldd` and `readelf -d` agree); three legs per machine (greedy — the runner has no sampling options), `--ngl 99`, 16 threads, the runner's own 5-token prompt, two at `-n 8` plus one at `-n 16` for continuity with every round since 32. **Within a machine**: the two `-n 8` legs are byte-identical in ids and logits (`SELF_IDS_AGREE=1`, `SELF_LOGITS_BITWISE=1`) — a machine that cannot reproduce itself cannot be compared with another. **Across machines, `-n 8`**: ids `7785,15,187,187,510,5347,273,253`, ids-file sha `e6f218c7`, logits-file sha `ba12c9e4` (1,609,728 B), equal on both ends, and measured rather than asserted: `n=402432` floats, `ndiff=0`, `max_abs=0.000000e+00`, scale 18.686060, **`rel_max=0.000000e+00`** against the 1e-6 threshold, per-element ratio `0.000000e+00`, `bytes_equal=1`. **Across machines, `-n 16`**: ids fnv `48ed5e045be53d2f`, text fnv `db7f535faf5883ab`, logits sha `c957eca747f7c90d` (3,219,456 B), equal on both ends, `n=804864`, `ndiff=0`, scale 21.122356, `rel_max=0.000000e+00`. **Continuity**: `48ed5e045be53d2f` is the ids reference every round since 32 has printed and `c957eca747f7c90d` is round 40's recorded single-machine reference logits hash ⇒ the unified build computes **the same numbers as the binary those rounds measured**, and the operational claim is stronger than the one asked for: not "within 1e-6" but "the same bytes", twice per machine, across machines, at two generation lengths. **What this does to the earlier GPU numbers**: the old pair was numerically identical too (round 32 ran one runner against each machine's own library and got the same ids and the same logits hash), so **no published number is invalidated**; what changes is the kind of claim — "two builds agreed once, in one run" becomes "two builds are one file". The real gap was sample size and the tail: a rounding constant off by one ulp cannot show up in ids at all, and a 248-byte code difference is not something a leg matrix can bound. That gap is now closed at its source. **Explicitly not done**: (1) this is a **pin**, not a machine change — B still has `c++/16` installed, so any build that omits the flag silently gets other headers; the pin lives in the build scripts and a hand-run `cmake` inherits the risk (installing one GCC on both ends would be the durable fix, not attempted); (2) **the deployed tree was not rebuilt** — `~/src/tp-r32` still holds A `85b76cd2`/B `14f26248`, so the two 395s' live libraries are unchanged and promoting `e3-eq`'s build is a separate act needing its own leg matrix; (3) the fresh tree is **code-identical to the deployed one but not source-identical** — `llama-graph.cpp` comes out `f2d27d7f` against the deployed `a1d78d34` and the difference is **entirely comments** (rounds 38-49 edited comment placement in the deployed tree, which the from-scratch chain never carried; every code line matches), written down so a future tree-hash comparison is not read as a change; (4) scope of the proof: one model (olMoE q4_k_m), one prompt (the runner's built-in 5-token one), one pair of machines, `-n 8` and `-n 16`, `--ngl 99` — the mixed-`ngl` ladder, the TP legs and the speed line were not re-run (the speed line is excluded by this round's objective, and the TP numbers do not depend on which of the two libraries ran, because that pair's numeric equality was already shown by identical ids/logits). ADR-0018 Addendum 47, `e3/state/r50-libs-fold.txt`, `r50-gpu-{A,B}.txt`, `r50-build-{A,B}.txt`, `r50-tree-{A,B}.txt`, `r50-tar-ship.txt`.
- **The money inside the collective is measured, and it is a ninth of the residual (round 49, new code: `apply_tp.py` v25 plus two runner-side changes)**: Addendum 45 stopped at one unmeasured sentence - "the same bytes contain the other rank's progress". This round asks the transport directly, **per call**: `roce::allreduce` gains the `ExchPhases*` the allgather already had, and both comm callbacks write `step seq tag bytes us post_us wait1_us wait2_us move_us first entry_us` for every collective when `TP_CALL_LOG=<path>` is open, with `TP_CALL_SUM calls=… first_send=… first_recv=… post/wait1/wait2/move_us_mean=…` as the summary (`first=s` = the local SEND completed first, `first=r` = the peer's message arrived first). **The prediction was written so it could fail**: `sentinel` and `nff` carry the same 8192 B and the same 288 calls, so filling the staging buffer and copying out must not move - they do not (Δ -0.00 / +0.00 µs); of the `+26.78 µs/call` difference `+27.75` is the two completions, **+22.17 (83%) of it the peer's message arriving late**, and our own SEND completing costs +4.66. **Then the correction to the previous round**: on clean legs `TP_BUDGET coll_us_per_graph` reads 665.2 (`sentinel`) against 524.8 (`nff`), **+140.4 µs/token = 8.8 µs/layer**, while the p50 gap is **+1.299 ms/token = 81.19 µs/layer** ⇒ only about **11% of the 70-75 µs/layer Addendum 45 assigned to "the GEMM waits for it" is inside the collective at all**; the other **72 µs/layer happens outside every callback**, where this instrument cannot see who waits. The direction survives (the peer-arrival half dominates); the magnitude does not. **v25 also turns the island law into a gate**: the `TP_SPLITS` line now carries `law=` (`n_splits == 2 + 2×cust`) and a violation prints `TP_SPLITS_LAW_VIOLATION`; five probe legs (`ref` 937/0/2, `nff` 953/16/34, `sentinel`/`ids` 969/32/66, `both` 1033/48/98) read `law=1` on all 18-36 lines with zero violation rows, `LAW_GATE=5/5`. **20 legs, 5 arms, one binary pair** (3 clean legs per arm; `-call`/`-split` legs recorded only and never in a median): p50 medians `ref` **4.975** [4.967..4.979], `sentinel` **5.956** [5.873..5.959], `both` **6.373**, `nff` **4.657**, the deliberately wrong `ids` 5.911; accounts `sentinel-ref` **+61.31 µs/layer**, `both-ref` **+87.38**, `both-sentinel` **+26.06**, `nff-ref` **-19.87**, `nff-sentinel` **-81.19**. **Verdict**: best correct arm **+19.72%** (the eighth binary, after +21.64/+20.98/+22.13/+20.07/+19.74/+19.96/+20.14) ⇒ `V14_VERDICT=STOP_SPEED_LINE` stands, parity would need another **-45.77 µs/layer**; **the pair's value is restated as capacity with this round's own ledger** - `both`/`nff` hold 2,261,379,072 B = **53.692%**, **2,439.2 MiB** of device and VmRSS 413,340-414,924 kB each, the sentinel family **55.140%** / 2,497.2 MiB, one machine 100.000% / 4,299.2 MiB ⇒ about 7.3 GB against 4.3 GB: **not faster, holds a bigger model**, with `nff` the axis to default to. **Two recorder failures kept**: (1) the gate exported the client's `TP_CALL_LOG` under the hostname (`$OUT-$H.calls`) while `CALL_GATE` looked for `$OUT-cli.calls`, so the smoke leg read `cli_rows=0/288` on a file that existed; (2) the first version exported it before `$OUT` was defined and the smoke leg died in `OUT: unbound variable`, never reaching the model load. **Statistical honesty**: with three legs per arm the exact permutation test bottoms out at **p=0.10** (2 of 20 relabellings), and every comparison above reads 0.1000 - that is the floor, not a result. **Identity**: `runner 449db25e` (177,120 B) **changed** - `comm_op.*` and `tools/roce/ops.*` are compiled into it, while `runner.cpp ac11df6c` is unchanged; `libllama abdcd189` (6,093,104 B) identical on both ends, `llama-context.cpp 87491f95` (+586 B), graph `a1d78d34`/loader `0561fab9`/`llama.h b94f5023` unchanged, `libggml-hip` A `85b76cd2`/B `14f26248` and `libggml-cpu` `bcabc6d9` unchanged by the build on each end, both ends `BUILD_RC=0` with 0 errors and 0 warnings; gates `LEDGER` 20/20, `MASK` 20/20, `MOE` 16/16, `SENTINEL` 4/4, `SPLITS` 5/5, `LAW` 5/5, `CALL` 4/4, `ARM` 15/15, ids `48ed5e045be53d2f` on every correct leg (the wrong arm `01b9441f457b407a`, 4 legs), 0 nonzero rc, 0 error lines. ADR-0018 Addendum 46, `e3/artifacts/r49-gates.md`, `e3/state/r49-timing.txt`.
- **Every custom op costs two graph islands, and the 66 µs/layer that is left sits in the collective's placement (round 48, new code: `apply_tp.py` v24)**: rounds 39-47 all priced by subtraction, each by changing the graph; `sentinel - ref`'s 66 µs/layer was never measured head-on. This round changes no answer — it adds one probe and one deliberately wrong arm. **`TP_SPLIT_PROBE=1`** prints, from `llama_context::graph_compute()`, `TP_SPLITS step=… nodes=… cust=… n_splits=… n_backends=…`, where `cust` counts custom-op nodes and `n_splits` is `ggml_backend_sched_get_n_splits()` (the per-graph split table round 47 could not get: this tree already exports the call). **The island law `n_splits = 2 + 2×cust`** holds on every line of every probe leg: `ref` 0→**2**, `sgraph`/`nff`/`negcomm` 16→**34**, `sentinel` 32→**66**, `both` 48→**98**. Two readings: **islands are not the price** — `sgraph` halves the islands (66→34) and buys **+3.44 µs/layer (p=0.4667)**; **placement is** — `moeshard`+`sentinel` with `--tp-no-comm` (wrong by design, ids `2813e27beca83e6a`) runs **4.824** against `sentinel`'s **6.029**, **+75.28 µs/layer (p=0.0048)**, while `nff` and `sentinel` carry **identical communication** (`calls=288 bytes=2,850,816`) and are **85.47 µs/layer apart (p=0.0022)**: on the n_ff axis both ranks are symmetric and the call itself measures 356-493 µs/token, on the expert axis the ids and hidden states must arrive before any remote expert can compute, so the same wire bytes contain the other rank's progress (610-814 µs/token) — that is Addendum 39's "the GEMM waits for it", worth 70-75 µs/layer, while the remap op it blamed is worth +3.44. p50: `ref` **4.972**, `both` **6.349**, `sentinel` **6.029**, `sgraph` **5.973**, **`nff` 4.661**, `negcomm` 4.824. **Verdict**: best `moeshard` arm **+20.14%** (seventh binary) ⇒ `V14_VERDICT=STOP_SPEED_LINE` stands, parity would need another -47.06 µs/layer; `nff` **-6.26% (p=0.0357, p99 +0.213 ms)** is the axis to default to for capacity and does **not** lift the stop for `moeshard`. **Three recorder failures kept**: the `nff` arm was passed as a mask value and ran `both` five times (its gate said `want=nff got=both`); `SPLITS_GATE` first called `nff`/`sgraph` "no host node" although both keep the per-layer collective, which *is* a custom op; and the `nff` legs inherited the expert axis's `EXPECT_LOAD=0`. **Identity**: `runner 7bcee8fc` unchanged, `libllama 34089c3a` identical on both ends, `llama-context.cpp 05512b8b` (+909 B), graph/loader/llama.h and `libggml-hip`/`-cpu` untouched, both ends `BUILD_RC=0`, 0 errors, 0 warnings. ADR-0018 Addendum 45, `e3/artifacts/r48-gates.md`, `e3/state/r48-timing.txt`.
- **The mask costs its return trip, not the multiply on the weights - round 46's name is measured and overturned (round 47, new code `apply_tp.py` v22+v23)**: Addendum 43 left one mechanism named and unmeasured - "what the mask op costs is not that it crosses, it is the `ggml_mul(weights, own)` node that rewrites the tensor the expert GEMM consumes." Two arms settle it. **`nomul` (v22)** is the sentinel answer (a foreign id is pointed at the loader's all-zero expert, so the weights need no mask to stay correct) **plus** the mask node `both` builds: same ids, same body, same `cast`/`reshape`, expanded into the graph and read by nobody; the only difference from `both` is that it is not multiplied into `weights`. **`nomulraw` (v23)** is that node **without the cast and reshape**, i.e. in the geometry round 45 priced for an unconsumed op (<=3.06 µs/layer); it exists because the first matrix put the money on the node rather than the multiply, and the node differs from `xop`'s by exactly that cast. The arm line now carries `mul=` (`both` 1, `sentinel`/`nomul`/`nomulraw` 0) and the dead node prints `TP_MASK_NOMUL ran=1` from inside its body, so "the node ran and nothing read it" is read back rather than assumed; both arms answer correctly and **bitwise identically to `sentinel`** (18/18 legs), which is the structural proof that a dead node changes no result. **30 legs, 6 arms, one binary pair** (`ref` 3; `both`/`sentinel`/`nomul`/`nomulraw` 6 each; the deliberately wrong `ids` 3; no instrumented leg in any median): p50 medians `ref` **4.971**, `both` **6.353**, `sentinel` **5.963**, `nomul` **6.256**, `nomulraw` **6.062**, `ids` 6.001 (wrong by design). **The split (exact permutation, n=6/6)**: `both-nomul` **+6.03 µs/layer (p=0.2316, not separable)** = the multiply on the weights; `nomul-nomulraw` **+12.09 (p=0.0022, separable)** = the cast and reshape; `nomulraw-sentinel` **+6.22 (p=0.5606, not separable)** = the bare host node; `sentinel-both` **-24.34 (p=0.0022)**. A same-night replication on v22 (24 legs) gave multiply +2.81 and node +22.84 - both matrices leave the multiply in the noise and put the node at 18-23, so **the -24.34 is not the multiply**: the only component that separates on its own is the `cast` (+12.09), the node that puts the mask tensor back on the accelerator; the bare node is free (+6.22, n.s., exactly round 45's <=3.06) and the multiply consumes a tensor that has already returned to the device, so it adds little on top. The three components close the account exactly: 6.03+12.09+6.22=24.34. **Verdict unchanged, sixth binary on the same line**: best correct arm `sentinel` 5.963 vs `ref` 4.971 = **+19.96%** (after +21.64/+20.98/+22.13/+20.07/+19.74); parity needs another **-46.47 µs/layer**, and this round shows that is not one more node but the shard's op+shape overhead as a whole => `V14_VERDICT=STOP_SPEED_LINE`. The capacity sentence stands, now per rank: the mask arms hold 2,322,327,552 B = **55.140%**, 2,497.2 MiB of device, VmRSS 413.1-413.6 MB; `both`/`ids` 53.692% and 2,439.2 MiB; a single machine 100.000% and 4,299.2 MiB => about 7.3 GB per rank, 1.7x a single machine: **the dual machine is not faster, it is bigger**. **Gates**: `LEDGER_GATE` 30/30, `MASK_GATE` 30/30 (`mul=` read back per arm), `MOE_GATE` 27/27, `SENTINEL_GATE` 12/12 (`forced_by` = the arm's env value), **`NOMUL_GATE` 12/12** (`mode=nomul|nomulraw ops=2 mul=0 gops=0 xops=0`, body's `ran=1` present), `RANKS_AGREE`/`RANK_LOGITS_BITWISE` 27/27, ids `48ed5e045be53d2f` on all 27 correct legs (3 wrong ones `01b9441f457b407a`), 30 legs rc 0, 0 error lines, `LOGITS_VS_SENTINEL` **18/18 bitwise identical** on `both`+`nomul`+`nomulraw`. **Identity**: `runner 7bcee8fc` (172,888 B) **byte-identical to round 46** - no runner source was edited, and the rebuild came out the same binary; `libllama 7060369f` (6,092,952 B) identical on both ends, `llama-graph.cpp a1d78d34` (+3,848 B over v21), `llama-model-loader.cpp 0561fab9` and `include/llama.h b94f5023` **unchanged**, `libggml-hip`/`libggml-cpu` unchanged by the build on each end (A `85b76cd2`/B `14f26248`, `bcabc6d9`), both ends `BUILD_RC=0` errors 0 warnings 0; local dry-run against the v21 bytes the two 395s were running (`f6879a60`): v22 8/8 anchors, v23 8/8 anchors, both idempotent, +2,862/+984 B, no dump/position/shape-check/xop/order/sgraph line touched. **Not done, stated**: why the cast costs 12 and not more or less (that it returns to the device is inferred from which arm separates plus the backend claim table - `GGML_SCHED_DEBUG=2` still prints nothing readable); the multiply's +6.03 is not separable at n=6 (needs a larger n or a device-constant arm); the `nff` axis was not re-measured (the speed line is stopped, parity is not this round's question); the four-rank 2x2, the mode-3 byte-level proof, the mixed `ngl` ladder and capacity-arm long generation remain. ADR-0018 Addendum 44, `e3/artifacts/r47-gates.md`, `e3/state/r47-timing.txt`.
- **The last host crossing is worth 0.84 µs/layer, and what is left of the 61 is the accelerator's price, not the shard's (round 46, new code `apply_tp.py` v21)**: rounds 41/42 turned both candidates into arms and round 45 priced an op nobody reads at ≤3.06 µs/layer, but **every arm so far either paid the crossing or removed it while moving something else** (`ingraph` was nine nodes *plus* an extra multiply on the weights tensor). `ggml_map_custom1` is claimed by `ggml-cpu.c` alone, so each `sentinel` layer routes the router ids down to the host and back before the expert GEMM can be dispatched. **v21's arm `sgraph`** makes the *same decision* with nine ops the accelerator does claim (in range → `id−base`, foreign → the loader's zero expert): `x=scale_bias(cast(ids,f32),1,−base)`, `p=clamp(x,0,nl)`, `neg=−clamp(x,−1,0)`, `ids'=cast(p+(nl−p)·neg,i32)`. The constants are the trap and are avoided: `ggml_new_f32` aborts in a `no_alloc` graph and `ggml_arange` builds a *tensor* that has to be materialised somewhere, while `scale_bias`/`clamp` keep their values in op parameters. Backend claims were read before the arm was written — `GGML_OP_CPY` (what `ggml_cast` builds; there is no `GGML_OP_CAST` here), `SCALE`, `CLAMP`, `SUB`, `MUL`, `ADD` are all in `ggml-cuda.cu`, `MAP_CUSTOM1` is not. **44 legs, 8 arms, one binary pair, two backends** (HIP `--ngl 99` and CPU `--ngl 0`): median p50 `ref` **4.970**, `both` **6.374**, `sentinel` **5.951**, `sgraph` **5.965**, `ids` 5.915 (wrong by design); on the CPU `refcpu` **7.662**, `sentinel@cpu` **7.163**, `sgraph@cpu` **7.354**. `sgraph−sentinel` = **+0.84 µs/layer, p=0.4177 (n=6/6) — not separable from zero**: removing the last crossing outright buys nothing. Three readings now agree — an unread op ≤3.06, a read op on the ids path +0.84, and removing the mask op **together with its multiply on the weights** −26.44 (p=0.0022; records −23.28/−22.75/−19.81) ⇒ **the mask op's price is not that it crosses, it is that it rewrites the weights tensor the GEMM consumes directly**; that mechanism is named here and **not** measured. **The second conclusion needs legs, not code**: the same shard, same wire, same 16 layers is **−31.19 µs/layer on the CPU (p=0.0022, the shard is 6.51% faster)** and **+61.31 on the GPU the same night** — a 92.50 µs/layer spread across backends ⇒ that 61 is neither the shard's wire nor its arithmetic but **what the accelerator path pays for the shard's shape** (33-wide expert tensors of which eight are used, halved GEMMs, the extra nodes a foreign id needs). A CPU wins by halving the work; a 395's GPU is not compute-bound, so the shape change is pure loss. That is why five rounds of removing ops could not approach parity: the money is in the GEMM shape, not in the plumbing above it. **Gates 44/44**: `LEDGER_GATE` and `MASK_GATE` 44/44 each, `MOE_GATE` 35/35, `SENTINEL_GATE` 26/26 (`forced_by` = the arm's own env value), **`SGRAPH_GATE` 13/13** (`custom_ops=0`, `gops=9`, `xop_ran=0`, and `ids_cb_lines=0` on the instrumented leg), `RANKS_AGREE`/`RANK_LOGITS_BITWISE` 35/35 each; ids `48ed5e045be53d2f` on all correct legs (`01b9441f457b407a` on the 3 wrong ones), 0 nonzero rc, 0 error lines on all 44. `sgraph` holds **exactly** the sentinel's bytes (2,322,327,552 B / 55.140% / 2497.2 MiB). **Identity**: `runner 7bcee8fc` (172,888 B) **byte-identical to round 45** — no runner source was touched and the rebuild came out the same binary, which is itself the evidence of the edit's scope; `libllama 52f15743` (6,092,696 B) identical on both ends, `llama-graph.cpp f6879a60`, `llama-model-loader.cpp 0561fab9` and `include/llama.h b94f5023` **unchanged**, `libggml-hip`/`libggml-cpu` unchanged by the build on each end (A `85b76cd2`/B `14f26248`, `bcabc6d9`), `BUILD_RC=0` errors 0 warnings 0. **Verdict unchanged — the fifth measurement of the same line**: best correct arm `sentinel` 5.951 vs `ref` 4.970 = **+19.74%** (`sgraph` +20.01%, tied within 0.84), parity needs another **−45.78 µs/layer** ⇒ `V14_VERDICT=STOP_SPEED_LINE`; the capacity sentence stands, and this round gives it a column with resolution on the CPU backend (VmRSS 2,636,900 kB across two ranks against one machine's 4,477,068 kB, −41.1% / −1.84 GB). **Not done, kept**: the weights-path mechanism is named but unmeasured; `GGML_SCHED_DEBUG=2` produced no readable per-graph split table, so "no host node" rests on `ops=0`, the absent dump row and the backend-claim table. ADR-0018 addendum 43, `e3/artifacts/r46-gates.md`, `e3/state/r46-timing.txt`.
- **An op nothing reads is free, so the 65.6 µs/layer was never the crossing (round 45, new code `apply_tp.py` v20)**: addendum 39 priced the mask pair at +88.37 µs/layer and left one question open - of the 65.6 µs/layer that follows "the op the GEMM indexes with", how much is one op crossing the host boundary and how much is the GEMM waiting for it. Addendum 40's `idsidle` arm killed the obvious way to ask (any arm that changes the ids is dominated by the distinct-expert working set: -95.8 µs/layer of aliasing), so v20 prices the op **without changing what it computes** - the answer stays `48ed5e045be53d2f`. Three new arms: `xop`/`xop3` = the remap op *again*, same input, same body, expanded into the graph with `ggml_build_forward_expand` and read by nothing (once, three times); `order` = the same two ops with the ids op put in the graph **before** the mask chain (`TP_MASK_ORDER ids_node=41 own_node=45` on all 48 layer-builds of every leg). The extra op calls a body-identical callback *without* the R39 dump row, so an instrumented leg's route-check counts cannot move with the arm, and it reports `TP_MASK_XOP ran=1` so "the node ran and cost nothing" cannot be confused with "the scheduler dropped it". **39 legs, 8 arms, one binary pair** (`runner 7bcee8fc`/`libllama ebd6ad7e` byte-identical on both ends; `llama-model-loader.cpp 0561fab9` and `include/llama.h b94f5023` unchanged; `libggml-hip`/`libggml-cpu` unchanged by the build on each end, `85b76cd2`/`14f26248` and `bcabc6d9`). Client p50 medians: `ref` **4.973**, `both` **6.344**, `sentinel` **5.971**, `xop` **6.020**, `xop3` **6.011**, `order` **6.216**, `ingraph` 6.452, `ids` 5.899 (wrong by design). Exact permutation on the mean: `sentinel-both` **-23.28 µs/layer, p=0.0022**; `order-both` **-8.00 µs/layer, p=0.0476**; `xop-sentinel` **+3.06 µs/layer, p=0.43** and `xop3-sentinel` **+2.53, p=0.44** - i.e. **an op nothing waits for is free within resolution**, and the three-op slope (+0.84 µs/layer per op) agrees with it. So of the 62.38 µs/layer measured for `sentinel-ref` (round 41's 65.6) at most ~5% is one crossing and ~95% is the shard itself, not op count; what does cost is being on the *consumed* path (-23.28 for removing the mask op, of which -8.00 is dispatch order alone). Two readings die deliberately: "the 65.6 is the host crossing" (the in-graph arm that removes the crossing is +6.78 - its nine nodes cost more than the crossing they remove), and "an identity-ids arm could have measured it" (addendum 40's aliasing). **One failure kept**: the first v20 asked the enum in the MoE shape check while the loader asked `llama_tp_shard_sentinel()`, so tensors were 33 experts wide and the check expected 32 - every MoE layer fell back to "left whole", the GEMMs indexed a 33-wide tensor with global ids, and both GPUs died in `quantize_mmq_q8_1 ... HSA_STATUS_ERROR_MEMORY_FAULT` (`CLI_RC=143`); the loader's question is now the single source of truth, both trees were reverted to v19 (`b73d7288`) and re-patched, and the hung processes were killed by PID. **Verdict unchanged, fourth measurement**: best correct arm **+20.07%** over the single machine (addenda 39/40/41: +21.64 / +20.98 / +22.13), parity would need another -46.83 µs/layer ⇒ `V14_VERDICT=STOP_SPEED_LINE`, and the value stays a capacity one - two ranks hold 53.692-55.140% of the file each, ~7.3 GB per rank against 4.3 GB on one, 1.7x. ADR-0018 addendum 42, `e3/artifacts/r45-gates.md`, `e3/state/r45-timing.txt`.
- **The route check covers every row because two mechanisms were each half wrong - 348/348, prompt rows included (round 44, new code in 4 files)**: round 39 turned "the router was read correctly" into a scripted check and declared one gap - a prompt ubatch of more than one token could not be joined to `MOE_TRACE` (row 0 matched, 1-4 did not, 75 of 316 rows covered only by the remap identity); round 41 still had the same 75 on 348 rows. This round closes it, and the gap turned out to be **two** things. (1) The documented half: `TP_SHARD_DBG` named a row by its index inside the ubatch while the trace is keyed by `token_pos`. (2) The other half: the ids tensor the trace reads back is `ggml_argsort_top_k()`'s **view** (one token's eight slots are 4 B apart, two tokens are `n_expert*4` apart) and the read-back was one `ggml_backend_tensor_get(t, buf, 0, n*4)` call - a **contiguous copy that ignores `nb[]`** - so rows >= 1 of a multi-token ubatch came out of the middle of token 0's argsort row; row 0 was always right and every single-token ubatch was always right, which is exactly the signature rounds 39/41 recorded as "the row index is not a valid join key". What separated the two: the first v19 leg printed `tok=` and the prompt's row 0 joined, rows 1-4 did not, **and the last layer - cropped to one output row by `inp_out_ids` - joined**. A wrong `tok` column cannot produce that pattern; a contiguous read of a strided view can. **v19 (4 files, zero arithmetic)**: `include/llama.h` declares `llama_tp_ubatch_pos()`; `llama-graph.cpp` keeps the per-execution positions and the dump gains `sent=` / `n_pos=` / `n_row=` plus a per-row `tok=`; `llama-context.cpp` calls the setter immediately before `graph_compute()`; `llama-moe-trace.h` copies row by row at the tensor's own stride (`ne[2] > 1 ? nb[2] : nb[1]`). `sent=` is not cosmetic: without it the checker cannot tell a `both` arm's zero from the sentinel arm's `n_local` and it reported 347 of 348 rows as bad remaps on the first sentinel leg it saw. **The positions have to be per execution, not per graph build - this round's first kept failure**: the first v19 put them on the mask object, which `build_moe_ffn` creates once per graph, and `llama_context::process_ubatch` reuses the previous graph whenever `res->can_reuse(gparams)`, so the mask outlives its ubatch. Measured on that build: the two warm-up decode steps joined 16/16 layers, the prompt 15/76, and **every decode step after the prompt 0/16**, all printing `tok=0` - the first ubatch's position. **Result**: two instrumented legs (one binary, `MOE_TRACE` + `TP_SHARD_DBG=all`) read `ROUTE_CHECK ... JOIN=pos tp_dump_rows=348 joined=348 ROUTE_READ_OK=348 ROUTE_READ_BAD=0 REMAP_OK=348 REMAP_BAD=0 uncovered_rows=0 own_slots=1352 foreign_slots=1432 verdict=1`, identical digit for digit; coverage is 348/348 (addenda 36/38: 241/316 and 273/348) and the 75 prompt rows are joined rather than merely remap-checked; the `nff` control leg (every expert present, no mask, nothing to dump) reports `tp_dump_rows=0 verdict=0` with `POS_GATE=0 reason=no_dump_lines` - a check with nothing to join is not a pass and cannot pass by accident. **Identity**: `runner 4cfee5bf` (172,888 B, **unchanged**, v19 does not touch the runner), `libllama b35aec74` (6,088,328 B) byte-identical on both ends, `llama-graph.cpp b73d7288`, `include/llama.h b94f5023`, `llama-model-loader.cpp` still `0561fab9`, `libggml-hip` untouched by the build on each end (A `85b76cd2` / B `14f26248`) - addendum 31's verdict undisturbed. **9 legs (6 timing legs; all 3 instrumented legs excluded from every median)**, p50 ms/token medians: `ref` **4.975** [4.969..4.976] (p99 5.488, 198.60 tok/s), `moeshard`+`sentinel` **6.076** [5.989..6.118] (p99 6.816, 161.46 tok/s), the instrumented legs 6.581/6.531 and `nff`+dump 5.434 recorded only; steady state (steps 2..14) 5.00 vs 5.90-6.10 ms/step; the ledger is unchanged on every leg (`moeshard` 2,322,327,552 B / 55.140% / 2497.2 MiB, `nff` 2,261,379,072 / 53.692% / 2439.2 MiB, single machine 100.000% / 4299.2 MiB, VmRSS 409.1-414.9 MB), ids `48ed5e045be53d2f` everywhere, both ranks bit-identical. **Verdict**: `moeshard - ref` = **+1.101 ms/token = +68.81 µs/layer (+22.13%)**, above the >10% threshold, so **the speed line stays stopped** - the third measurement of this line (+21.64%, +20.98%, +22.13% on three binaries, one conclusion); nothing here re-opens it, and the capacity sentence is still addendum 40's: two ranks hold 53.692-55.140% each, ~7.3 GB per rank, 1.7x a single machine, with `nff` the axis to prefer. **One corpus correction, written down**: every `MOE_TRACE` record produced before v19 from a ubatch with more than one token has rows >= 1 read from the wrong offsets (the format itself is unchanged); no published gate depends on those rows (correctness gates are ids/logits, and G3-G6 ran decode steps), but a prompt-row comparison between a pre-v19 and a post-v19 trace will differ. ADR-0018 addendum 41, `e3/artifacts/r44-gates.md`, `e3/state/r44-timing.txt`, `e3/state/r44-route-t2.json`.
- **The two shard axes do not compose on two ranks, so 53.692% is a floor rather than a choice (round 43, new code in 4 files)**: round 42 rewrote the expert-dim shard's value as capacity (53.692% of the file and 2439.2 MiB of device per rank), and this round asked the question that rewrite invites — do the two **load-time** shard axes compose? `--tp-shard-experts 1 --tp-shard-nff 1` used to **run mode 2 and drop the expert request** (the runner derived the mode as `nff ? 2 : experts`), so the pair was never an arm, only a command line that looked like one. v18 makes it **mode 3**: each rank keeps its own run of experts, each cut to `n_ff/2`, with `TP_SHARD mode=3` printed on every leg and read back by the gate (a silent fallback to mode 2 is the failure being removed). In the tree: `llama-model-loader.{h,cpp}` gain `expert_lo`, an n_ff assembler that walks `n_local` experts from `expert_lo`, `ne[2]` reduced on the n_ff metadata path too, the zero expert priced at one **reduced** expert, and a `throw` when one of the two axes cannot be cut (loading it whole would feed a local-expert graph a full matrix and the AllReduce would then add both ranks' full contributions — a plausible wrong answer); `llama-graph.cpp` gets three lines (global axis 3, `tp_pre` accepts `axis >= 2`, the v4 view is off for both load-time halves); `runner.cpp` gets the mode expression, the mode line and a help-text note. **v18 is also the first patch applied to an already-patched tree**, so the applier gained an entry point (it detects the v17 marker and runs v18 alone — v14's per-step anchors are written against the struct v17 rewrote), and the build log prints which chain ran. One binary pair: `runner 4cfee5bf` / `libllama 6be6316c` byte-identical on both ends, `llama.h` **unchanged**, `libggml-hip` untouched by the build on each end (A `85b76cd2` / B `14f26248`) ⇒ Addendum 31's verdict not disturbed. **18 legs, three per arm**, p50 medians: `ref` **4.976**, `nff` **4.637**, `moeshard`+`sentinel` **6.020**, `twoaxis` 4.804 (**unsound**), `twoaxneg` 4.071, `nffneg` 3.919 (the last two wrong by design). **Round 42's missing same-round comparison comes with it**: `nff` is **1.383 ms/token faster** than `moeshard` while holding **less** (53.692% vs 55.140%, because every expert is present, so no id is foreign and no sentinel or mask is needed), and `moeshard` at **+20.98%** against the single machine re-confirms round 42's +21.64% across a round and a build. **Mode 3 cannot be correct on two ranks, and that is arithmetic, not a bug**: with n_ff halved an expert's FFN needs **both** halves summed, while expert sharding puts expert `e`'s whole n_ff on one rank — cut both and that rank holds only `(e, half 0)` and nobody holds `(e, half 1)` (the peer's slot for `e` is a foreign id, i.e. the zero sentinel), so one half of every *local* expert's FFN is missing; having each rank hold a quarter would require every expert's two halves on different ranks, i.e. both ranks holding *all* experts — that is mode 2, not a composition. **Four ranks (2 experts × 2 n_ff) make it work; that is a machine-count question, not a knob in this code.** The measurements agree: logits `rel` against the reference is 1.871e-02 (`nff`) and 2.263e-02 (`moeshard`) — the re-association class every correct TP arm has — versus 9.870e-01 (`nffneg`, one half of every expert, unsummed), **1.070e+00 (`twoaxis`)** and 1.126e+00 (`twoaxneg`), so the "drop one n_ff half" defect class lands at `rel ≈ 1.0` in two independent arms and mode 3 sits in it; both ranks of the mode-3 arm agree **bit for bit** (`RANKS_AGREE=1` / `RANK_LOGITS_BITWISE=1`, all three legs), i.e. the collective and the remap work and what is missing is a tensor nobody holds. **Not discriminated**: an offset bug in the `expert_lo` path (exercised only by mode 3) would produce a similar signature; the cheap closure, if a later round needs the arm proved rather than reasoned, is a byte-level compare of one assembled tensor against its file ranges (not done this round). **Capacity (this round's deliverable)**: `ref` 4,211,730,432 B / 100.000% / 4299.2 MiB, `nff` 2,261,379,072 / 53.692% / 2439.2 MiB, `moeshard`+`sentinel` 2,322,327,552 / 55.140% / 2497.2 MiB, `twoaxis` 1,316,677,632 / 31.262% / 1539.2 MiB (VmRSS 399.8–405.2 MB); the sentinel's zero expert is still 60,948,480 B and 58.0 MiB, and with both axes cut one **reduced** expert is exactly 30,474,240 B — half that unit, which is what the composed shard should cost. Extrapolating each arm's measured MiB-per-held-GB to the single-machine 4299.2 MiB per rank (arithmetic, not a measurement): `nff` **7.42 GB (1.76×)**, `moeshard` 7.25 GB, `twoaxis` 11.76 GB (unusable). **So the honest capacity sentence for this pair is: two ranks hold 53.692–55.140% each, which at today's per-rank device budget means a ~7.3 GB file — 1.7× what one machine holds**; the 31.262% footprint is real and measured but belongs to an arm that cannot compute the model, which is exactly why 53.692% is a **floor**: going past it needs four ranks, and until the pair grows the ceiling stays there (55.140% with the zero sentinel), with `nff` the axis to prefer — it holds less and is faster. 18/18 gate files: `LEDGER_GATE=1` everywhere, `MASK_GATE=1` 18/18 (**the single-machine legs no longer print 0**, so round 42's tail fix is confirmed on a real matrix), `MOE_GATE=1` 12/12, `SENTINEL_GATE=1` 9/9, `TWOAXIS_GATE=1` 6/6, `ARM_GATE=1` 15/15, `RANKS_AGREE`/`RANK_LOGITS_BITWISE` 9/9 and 0 on the six no-collective controls (by design), zero error lines in all 36 logs. ADR-0018 addendum 40, `e3/artifacts/r43-gates.md`, `e3/state/r43-timing.txt`.
- **The mask op is gone both ways it can be built: one candidate works, one does not, and the verdict rule stops the speed line (round 42, new code in 5 files)**: `TP_MASK_OPS` grows to six values. `sentinel` — at load time every expert tensor is created **one expert wider** and that expert is zeroed (the bytes are not in the file: the read still takes exactly the half, and the extra expert is zeroed after the async uploads are synchronized), so a foreign id is *pointed at* it instead of multiplied away and only the remap custom op is left; an mmap'd tensor is the file itself and cannot hold the zero expert, so `runner` upgrades `--load-mode auto` to `none` on this arm and prints it. `ingraph` — the same 0/1 indicator as ggml nodes on the backend the ids already live on (`cast` + two `arange` thresholds + `sub` + `step` + `sub`, nine nodes, no custom op). `idsidle` — the remap with a constant body, wrong on purpose. **The first `ingraph` build died in llama.cpp's `no_alloc` graph context** (`ggml-cpu.c:769: GGML_ASSERT(!ggml_get_no_alloc(ctx)) failed`, both ranks, 0.9 s in); `ggml_arange` (values are op parameters, materialised at execution) fixed it — **rule: constants in a graph come from `arange`, not from `ggml_new_f32`**. **3 legs per arm, one binary** (`runner 2a943184` / `libllama e03da564` byte-identical on both ends, `libggml-hip` unchanged by the build on each end: A `85b76cd2` / B `14f26248`), p50 ms/token medians: `ref` **4.968**, `both` **6.360**, `sentinel` **6.043**, `ingraph` **6.436**, `idsidle` 4.827 (wrong by design). **The two accounts close**: `both−ref` **+87.00 µs/layer** (round 41: 88.37, 1.5% apart), `sentinel−both` **−19.81 µs/layer** (a correct arm returns 87% of the 22.75, ranges disjoint), `sentinel−ref` **+67.19** ⇒ 22.75 + 64.25 = 87.00. **Two negative results**: `ingraph−both` **+4.75 µs/layer** (nine small GPU nodes cost about what one op's crossing cost, so "no host round trip" is not the same as "free"); `idsidle` is 1.53 ms/token faster than `both` and faster than the single machine, because with every slot pointing at expert 0 a layer's eight expert GEMMs read *one* weight matrix instead of eight and at batch 1 those GEMMs are memory-bound — **−95.8 µs/layer is the price of the distinct expert set**, any wrong-id arm is dominated by that aliasing, and therefore round 41's proposed split of the remaining 65.6 **is unsound** (identity ids is additionally an out-of-bounds read). **Verdict**: best correct arm 6.043 vs `ref` 4.968 = **+21.64%**, above the 10% threshold ⇒ **the speed line for R4's expert-dim shard stops**; the capacity side is recorded as measured (`both` 53.692% / 2439.2 MiB, `sentinel` 55.140% / 2497.2 MiB, VmRSS 413 MB, single machine 100.000% / 4299.2 MiB). ADR-0018 addendum 39 (which also rewrites this axis' value from "faster" to "holds a bigger model"), `e3/artifacts/r42-gates.md`, `e3/state/r42-timing.txt`.
- **Landing those two candidates also fixed two traps (round 42, measured)**: (1) constants in a graph cannot use `ggml_new_f32` (see above); (2) the applier is marker-gated per version, so after changing `ingraph` the tree has to be **reverted** from `/tmp/e3tp-v17` before re-patching — otherwise it keeps the version that crashes; both builds are kept as evidence (`r42-build-A.txt` vs `r42-build2-A.txt`). The patch dry-runs 27/27 anchors and is idempotent; 15/15 gates: `LEDGER_GATE=1`, `MOE_GATE=1` 12/12, `MASK_GATE=1` 12/12 TP legs (the single-machine legs print 0 because `grep -c` exits 1 on zero matches and the wrapper then yields `0\n0` — the same wart as round 41, still read as "no mask line on the single machine"), `SENTINEL_GATE=1` 3/3 (`widened=48 forced=1 zeroed_lines=1`), `INGRAPH_GATE=1` 3/3 (`gops=9`), `ARM_GATE=1` 15/15, `RANKS_AGREE=1` / `RANK_LOGITS_BITWISE=1` 12/12, zero error lines in all 30 logs.- **The mask's price is a crossing, not a byte (round 41, new code in `apply_tp.py` v16 + deliberately-wrong control arms)**: rounds 39/40 priced the R4 v6 mask twice (87.5 and 90.4 µs/layer, 3% apart) and both stopped at "two D2H/H2D = hypothesis". v16 makes the pair of CPU-hosted custom ops selectable: `TP_MASK_OPS=both` (default, = round 40's arm) / `ids` (remap only — a foreign slot keeps its router weight and reads local expert 0, **wrong on purpose**, and safe by construction because the remap is what keeps every id inside `[0, n_local)`) / `maskidle` (both ops present, the mask body just writes `1`, equally wrong). Each leg prints one `TP_MASK_MODE mode= ops= first_layer=` line and `MASK_GATE` reads it back — a silent fallback to the default would turn three arms into one arm measured three times. **3 legs per arm, one binary** (`runner 987b57d1` unchanged, `libllama 496ff351` identical on both ends, `libggml-hip` unchanged by the build on each end: A `85b76cd2` / B `14f26248`), p50 ms/token medians: `ref` **4.976**, `both` **6.390**, `ids` **6.026**, `maskidle` **6.326**. Differentials: `both−ref` **+88.37 µs/layer**, `ids−both` **−22.75 µs/layer**, `maskidle−both` **−4.0 µs/layer** (that arm's own 3-leg spread is 124 µs) ⇒ **≥95% of the price is not the mask's arithmetic**; removing one op buys 22.75, and the other 65.6 sits with the op whose output feeds the expert GEMM; two independent routes to "masking removed" give the **same ids** (`01b9441f457b407a`), so the knob does what it claims. **Negative results / not done, kept**: the fix itself (an all-zero sentinel expert, or an in-graph mask) was not attempted and is worth 22.75 µs/layer (~6% on this arm); the remaining 65.6 is localised but unexplained; the route-check's 75 prompt rows are still unjoined. ADR-0018 addendum 38, `e3/artifacts/r41-gates.md`.
- **The patch's own bug, caught by the gate written with it (round 41, measured)**: v16.0 compared the `maskidle` value as if it were spelled `idle`, so `TP_MASK_OPS=maskidle` fell through to `both` — `MASK_GATE=0 want=maskidle got=both`, `IDS_VS_REF=same (expect_wrong=1)`, `ARM_GATE=0 reason=no_change`, three readings of one fact: the arm ran the control. The fix is not a new marker but a **stepwise, upgradable parse** (a tree that already reports v16 still gets fixed in place: +376 B, `marker`/`ones_ternary`/`ids_guard` unchanged, `e3/state/r41-dryrun2.txt`); both ends rebuilt in 5 s with 0 warnings and the **whole matrix re-run**, with the broken round kept as evidence (`r41-legs-run.txt`) beside the one that is quoted (`r41-legs-run2.txt`).
- **`p99` was decode step 0 all along: the two-step start-up transient gets its own knob (round 40, new code in `runner.cpp` v15 + a negative result)**: round 39 kept "`nff`'s p99 did not improve" as an open item; it was an artefact of the sample count — `-n 16` yields 15 decode samples, so `p99` *is* the largest of fifteen, and the largest is always decode step 0. `runner.cpp` has printed `DECODE_MS` since round 32; the round-39 gate filter dropped that line, so the samples sat in the host's `/tmp` for a round (recovered this round from round 39's own raw logs): `ref` w0 `6.7 10.3 5.0 5.0 …`, `nff` w0 `9.7 8.4 4.6 …`, `moeshard` `12.9 10.9 6.1 …`, CPU `8.3 8.1 7.7 …` — **steps 0 and 1 are the transient, steps 2–14 are flat to ±0.1 ms**. The new `--warm-decode N` runs N real decode-shaped graphs before the prompt (pos 0, seq 0, `llama_synchronize()` after each) and then drops that cell with `llama_memory_seq_rm(mem,0,0,1)`, so the prompt rewrites `[0,n_p)` unchanged; default off, prints `WARM_DECODE want= done= first_ms= total_ms= token= seq_rm=`. **Transparency is a comparison, not a claim**: `ref` w0 and w2 logits are byte-identical (`c957eca747f7c90d`) and equal to round 39's single-machine reference file; 11 positive legs all give ids `48ed5e045be53d2f` and text `db7f535faf5883ab`; the negative control still diverges (`800dd82cc4188b83`/`cab95a059f730597`, `RANKS_AGREE=0`); `seq_rm=1` everywhere; ledger and the 2439.2 MiB device footprint are unchanged. **Measured, 3 legs per arm on one binary (`runner 987b57d1`)**: `ref` p99 9.916→**5.469**, tok/s 184.246→**198.81**; `nff` p99 9.898→**5.693**, tok/s 185.752→**205.14**; on that footing `nff` versus the single machine is **p50 −0.277 ms (−5.6%), p99 +0.224 ms, tok/s +3.2%** — the tail shrank but did not disappear. **Negative result kept**: it does not shorten the run, it moves work out of the timed window (`nff` end to end 165.5 → 177.8 ms, +7.4%); the fixed overhead is ≈ +20 ms against ≈ 0.65 ms saved per step, so it pays off from about `-n 32`; one pass is not enough (`ref` wd=1 still has step 1 at 9.709 ms, because the prompt evicts the cached decode graph — three builds).
- **Two instrument facts (round 40, measured)**: (1) `moe_load_split` counts *graph builds*: 2 shapes = 32 MoE-layer decisions normally, **48** with `--warm-decode` (decode built for the warm pass, prompt, decode again). The first matrix expected 32 and printed `MOE_GATE=0` on an arm whose split was correct (`0 + 48 == 48` held); re-run with 48 gives 1/1/1. (2) `bash -s` over SSH loses the rest of the script: the gate's collect phase runs `ssh user@host-b "..."` without redirecting stdin, the inner ssh ate the outer script's remaining bytes, and the first matrix ended silently after the first two-rank leg (exit 0). The harness now uploads the script and runs `bash <file> </dev/null`.
- **The router dump becomes a scripted check, and the v6 mask gets a price (round 39, new code in `apply_tp.py` v14 + a negative result)**: (1) v7's `TP_SHARD_DBG` printed the destination tensor **before** `llama_tp_shard_map()` ran, so every `out=` column since round 33 was allocator leftovers; v14 swaps the order (map → dump) and puts `(step, layer, row)` on the line — `step` comes from `llama_moe_trace::ubatch_seq()`, the counter `MOE_TRACE` stamps, so "the router was read correctly" is now checked by `e3/scripts/r39_route_check.py`. One `moeshard` leg, measured: **241/241 single-row (decode) dumps carry exactly the router's ids and 316/316 rows satisfy `out[i]=in[i]-base` for own experts, else 0** (1,232 own slots / 1,296 foreign), `verdict=1`. **One non-finding kept**: for the 5-token prompt ubatch the dump's rows 1–4 do not match the trace's `token_pos` 1–4 (row 0 does), so the row index is not a valid join key across multi-token ubatches; those 75 rows are covered by the remap identity only, and printing the ubatch position in the dump is the next step. Reaching that needed a prerequisite: the build tree's `llama-moe-trace.h` was the pre-round-23 copy (no `step`/`ubatch_seq`); both ends now carry the committed header (`2b6a488e`, observation-only, no-op unless enabled). (2) **Two counters**: `moe_sliced` is the graph slice, `moe_load_split` the v8 load-time half, `moe_layers` their sum — round 38's `moe=0 moe_sliced=32` reading is impossible now, and the new `MOE_GATE` passes 15/15. (3) **The redundant combination is an error**: `--tp-moe 1 --tp-shard-nff 1` exits 2 at parse time (0.084 s measured, no transport, no load), because round 38 proved it is `nff` with one extra field. (4) `WEIGHTS.shard_pct` is renamed `shard_share_of_held` (86.246 = the cut's share of what is held) next to `held_pct_of_file` (53.692 = the model's share one rank holds); the two can no longer be swapped by a reader. ADR-0018 addendum 36.
- **Why `moeshard` is 1.72 ms slower than `nff`: the mask costs ~90 µs per layer (round 39, measured + arithmetic)**: same ledger (2,261,379,072 B, 48 sharded tensors), same device footprint (2439.2 MiB), 3 legs per arm: `nff` **4.663** ms/token → `moeshard` **6.383** (+1.72), while the single machine is **4.979** → `moeshard` **+1.40 ms**, i.e. it is slower than one box while doing that box's own arithmetic; `moe` (graph n_ff view, whole weights) sits at **4.936**, 0.04 ms off the reference. So `(6.383 − 4.936) / 16 = 90.4 µs` per MoE layer is what the two `ggml_map_custom1` ops on `[8, n_tokens]` ints cost — against 40.6 µs for one graph-side collective (addendum 24). The reading is "two extra D2H/H2D round trips per layer": a number attached to a hypothesis, not a proved mechanism; the experiment that separates it is a `TP_NO_MASK` arm that passes the ids through and accepts wrong results. ADR-0018 addendum 36 §5.
- **The instrumentation has a price (round 39, measured)**: the same `nff` arm is p50 **4.663** clean vs **5.471** with `MOE_TRACE` + `TP_SHARD_DBG=1`, and `moeshard` 6.414 vs 6.828 with the full dump ⇒ the route leg is a measurement leg, never a timing leg (+0.81 / +0.41 ms is what 256–316 log lines cost). ADR-0018 addendum 36 §6.
- **The ledger gets its planned half: `shard_file` / `shard_resident` / `held_pct_of_file` (round 38, new code in `apply_tp.py` v13)**:
  v12's denominator answered "how much did this process load" but not R4's sentence — how much is a half, how much
  is duplicated on both ends. v13 calls `llama_tp_weights_note_plan(file, resident)` **once per sharded tensor** where
  the plan is registered in `create_tensor()` (whole tensor vs the reduced `ne[]`), exported by
  `llama_tp_weights_shard_file()` / `_shard_resident()`; v12's `bytes_all` stays the **observed** side and both are
  printed, so "the plan and the read loop agree" is a run-time fact. Measured over 30 legs: `ref` **4,211,730,432**
  (held 100%); `nff`/`moeshard`/`combo` **2,261,379,072 = 311,027,712 (unsharded) + 1,950,351,360 (half of
  3,900,702,720)**, `held_pct_of_file=53.692`, `saved=1,950,351,360`, 48 sharded tensors; the 1,781,344 B gap to the
  GGUF file is metadata and alignment. **The two cuts have byte-identical ledgers and different logits**
  (`ab41e8bfe6a00d00` vs `38243a139cefdbb5`) ⇒ bytes cannot describe a cut and a hash cannot describe memory. New
  `LEDGER_GATE` (plan vs observed, `all == unsharded + half`, `saved == file - half`, `EXPECT_ALL` stable across legs),
  30/30 legs. ADR-0018 addendum 35 §1.
- **The v9/v10 milestones go behind `E3_STAGE`, and their cost measures zero (round 38, new code + negative result)**:
  `llama-impl.h` gains `E3_STAGE(...)` (silent unless `E3_CTXSTAGE` is set); the 13 sites (`llama-context.cpp` 8,
  `llama-model.cpp` 4, `llama-graph.cpp` 1) move from `LLAMA_LOG_WARN` to it, off by default. Same binary, same arm,
  A/B: 209 lines/leg → 0, p50 **4.973** vs **4.979** (−0.006 ms, −0.12%), p99 9.623 vs 9.803 — inside the leg spread
  and in the "faster with logging" direction ⇒ this instrumentation has **no measurable time cost**; the gate stays
  for log noise (round 37's "288+418 lines per leg" was never a cost estimate). ADR-0018 addendum 35 §2.
- **Eight legs per arm: the 0.3 ms holds and the tok/s advantage separates for the first time; `--tp-moe 1 --tp-shard-nff 1` is redundant (round 38)**:
  one binary `runner 02f0131c1ff07b02` (172,704 B), `libllama 722c6c110d729918` (6,075,384 B), byte-identical on both
  ends, `libggml-hip` still A `85b76cd2…` / B `14f26248…` (unchanged before/after the rebuild). p50 ms/token median
  [min..max]: single machine **4.979 [4.976..4.983]** (p99 9.803, 184.293 tok/s, 409,564 kB, 4299.2 MiB), **`nff`
  4.646 [4.639..4.657]** (p99 10.553, **187.873 [185.039..191.322]**, 417,374 kB, **2439.2 MiB**) ⇒ **−0.332 ms
  (−6.67%) and +1.94% tok/s both with disjoint ranges**; p99 overlaps, so it is "median wins, tail does not".
  `combo`'s two legs have logits **byte-identical to `nff`**, the same ledger and p50 4.643 ≈ 4.646 ⇒ the combination is
  redundant and the CLI should reject it next round. Mixed ladder (1 leg per cell): host saving −1.444 GiB at `--ngl 4`
  (−41.6%), −1.006 GiB at 8, −0.568 GiB at 12, **+7,810 kB (+1.9%) at 99**; device gap −1920.5/−1920.0/−1696.9/−1860.0
  MiB ⇒ the host saving disappears at full offload (weights are VRAM), the mixed tier is where both memories move.
  6/6 logits hashes identical to round 37 ⇒ v13 is numerically transparent. ADR-0018 addendum 35 §3–§6.

- **The loader now has a denominator: `weights_bytes_all` (round 37, new code in `apply_tp.py` v12)**:
  `weights_bytes_loaded` is bumped where a *sharded* tensor is read, so it answers "what did the shard save" and
  nothing else — `moeshard` (32 of 64 experts) and `nff` (half of every expert's intermediate dimension) both
  reported 1,950,351,360 B, while `moe` and the single machine reported 0. v12 adds `llama_tp_weights_count()`,
  called once per file-backed tensor inside `load_all_data()`'s per-tensor loop (mapped or copied, sharded or not
  — it counts the tensor, not the copy), exported as `llama_tp_weights_all()`. The runner prints it on a `WEIGHTS`
  line of its own so the single-machine reference carries it too (`TP_MOESTAT` only exists when world > 1, and the
  denominator has to exist on the reference). Measured: ref/refcpu/`moe` **4,211,730,432 B**,
  `moeshard`/`nff`/`nff mix8` **2,261,379,072 B**, `bytes_sharded` 1,950,351,360 (`shard_pct` 86.246) — the
  difference is **exactly** the old counter's value, so "each end holds 53.7%, 1,859.9 MiB less" is now proved by
  two counters instead of inferred from VmRSS. The counter is defined on tensors, not file size: the file is
  4,213,511,776 B and the 1.78 MB gap is GGUF metadata and alignment. New `WEIGHTS_GATE` line: 1 on all 18 legs.
  ADR-0018 addendum 34 §1.
- **A mixed tier that moves both memories at once (round 37)**: `--ngl 8` (8 of 16 layers on the device), same
  prompt and binary: `ref` mixed p50 6.248 / 140.2 tok/s / device **3462.2 MiB** / VmRSS after_load
  **2,664,504 kB**; `nff` mixed (2 legs) p50 5.430/6.230 / 164.1/144.3 tok/s / device **1542.2 MiB** / VmRSS
  **1,609,188 / 1,609,096 kB** ⇒ host **−1,055,316 kB (−1.006 GiB, −39.6%)**, device **−1920.0 MiB** on the same
  leg, and not slower than its reference in this sample (2 legs: a direction, not a number). Addendum 34 §2.
- **`nff` keeps both of R4's axes on the GPU backend (round 37, 3 legs per arm, `runner 0f039453c408a9bb` /
  `libllama c4dce9ed9ad19596`, byte-identical on both ends)**: p50 ms/token (median) single machine **4.972**
  (184.180 tok/s, 4299.2 MiB), `moe` **4.937** (176.417, 4299.2), `moeshard` **6.368** (140.861, 2439.2),
  **`nff` 4.698** (184.599, 2439.2), CPU reference 7.656 (130.185). So: −0.274 ms (−5.5%) on p50 against the
  single machine but only +0.2% tok/s (overlapping ranges); −0.239 ms (−4.8%)/+4.6% against `moe`; −1.670 ms
  (−26.2%)/+30.9% against `moeshard`. ids `48ed5e045be53d2f` on all 13 correct legs (equal to both
  single-machine references), `RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`; the `--tp-no-comm` control still gives
  `800dd82cc4188b83`/`cab95a059f730597` with `calls=0`.
- **The two shard cuts produce byte-identical logits (round 37)**: `moe` (whole tensors resident, half brought into
  the graph as a view) and `nff` (the loader read only that half) both produce `ab41e8bfe6a00d00`, on both ranks,
  on both arms, and equal to round 36's legs of the same arms ⇒ the load-time half costs nothing numerically
  relative to the graph-side view. `moeshard` differs (`38243a139cefdbb5`): zeroing foreign experts
  re-associates the slot sum.
- **One arm now holds both of R4's axes: `--tp-shard-nff` runs on the GPU backend (round 36, 3 legs per arm)**:
  the load-time half of the intermediate dimension (v8) completes for the first time. Same
  `runner d98b02a836c132e1` (172,552 B) and `libllama 767f729aef96db4a` (6,075,072 B) on both ends,
  byte-identical; `libggml-hip` is still the pair Addendum 31 judged (this round does not touch
  `ggml-hip/` and does not relink it). p50 ms/token (p99 / tok/s / VRAM after_load): single machine
  **4.980/4.979/4.973** (10.157/10.268/9.664, 183.6/183.2/184.8, 4299.2 MiB); `moe` (v4 graph view)
  **4.931/4.934/4.947** (11.032/11.449/10.632, 177.4/178.3/177.9, 4299.2); `moeshard` (v6 expert axis)
  **6.295/6.280/6.307** (12.514/12.936/12.471, 141.7/142.0/142.2, 2439.2); **`nff` (v8 n_ff axis)
  4.629/4.675/4.624** (11.601/10.985/10.232, 184.9/187.1/189.1, **2439.2**). Against `moe`: p50 −0.30 ms
  (−6.2%), tok/s +4.2…6.4%, **−1860.0 MiB per rank**; against the single machine: p50 −0.35 ms, tok/s
  +1.5…2.9%; against `moeshard`: p50 −1.65 ms (−26%), tok/s +30…33%, same residency. All 13 correct legs
  print ids `48ed5e045be53d2f` (= the single-machine GPU and CPU references), `RANKS_AGREE=1`,
  `RANK_LOGITS_BITWISE=1`, 0 error lines; `rel=2.949e-02` is the v4/v8 re-association, not a failure.
  Negative control, 2 legs (`--tp-shard-nff 1 --tp-no-comm`): cli `800dd82cc4188b83` /
  srv `cab95a059f730597`, `RANKS_AGREE=0`, `calls=0`, p50 3.93.
- **RSS accounting at five points, including a negative result**: `MEMSTAT` gained an `after_model_load`
  sample; every point reads `/proc/self/status`. On the GPU backend `after_load` is 409,520 (`ref`) /
  416,168 (`moe`) / 415,916 (`moeshard`) / 417,392 kB (`nff`) — **all four within 8 MB, so VmRSS cannot see
  the 1860 MiB difference** (the weights are in device memory); `nff` is 4 MB higher at `after_model_load`
  because `--load-mode none` assembles its halves through host buffers, and that gap is gone by
  `after_load`. On the CPU backend the same question has a clean answer: `nff` reaches **2,580,432 kB per
  rank** against **4,477,068 kB** for the single machine, i.e. **−1,896,636 kB (−1.81 GiB, −42.4%) per
  rank**, ids unchanged — and the CPU-backend TP arm is a positive result for the first time
  (6.042 vs 7.631 ms/token, 159.6 vs 130.6 tok/s).
- **Fault-localisation instrumentation (round 36)**: `runner` installs a `SA_SIGINFO` handler that prints
  the interrupted context's `si_addr`/`RIP`/`dladdr` result and scans the interrupted stack (a
  `backtrace()` from inside a signal handler yields two frames — the handler and the libc trampoline —
  which is written into the comment so nobody tries it again); `STAGE` marks the load and the context
  creation; `apply_tp.py` **v9** adds eight `CTXSTAGE` milestones to `llama-context.cpp` and **v10** adds
  four to `llama-model.cpp` plus the three expert tensors' `ne[]` at the head of `build_moe_ffn`. Together
  they move the fault from "somewhere during the load" to "the first statement of `build_moe_ffn`".
- **`apply_tp.py` v8: the n_ff half moved into the load (wired, verified on the bytes, dies at the end of
  the load)**: the new `--tp-shard-nff 1` makes the loader read only this rank's half of the intermediate
  dimension — `ffn_up_exps`/`ffn_gate_exps` cut dim 1 (one contiguous run per expert, one `seek`+`read_raw`),
  `ffn_down_exps` cuts dim 0, which is the quantised contraction axis (256-element blocks), so each expert's
  half is assembled row by row: read the whole expert, copy the first half of each of 2048 rows, one
  `ggml_backend_tensor_set()` per expert. The graph grew a "the half is already in memory" branch: with
  `axis == 2` the v4 view block is **skipped** (slicing a half-size tensor again would quarter it and still
  look plausible) and the three expert GEMMs take the half-size tensors unchanged, the AllReduce after the
  slot sum still completing the layer. Verified on the bytes: `blk.3.down` 1,179,648 -> 589,824 B per expert
  (576 -> 288 B per row, q4_K), `blk.0.down` 1,720,320 -> 860,160 (840 -> 420 B per row, **q6_K** — the same
  model carries two quant types for `down`), `blk.15.up` 1,179,648 -> 589,824 (1152 B per row x 512 rows);
  all 48 shard tensors assembled, the last at file offset 4,201,256,544 of 4,213,511,776. **Then `rc=139`**:
  `strace` ends in `SIGSEGV si_addr=NULL` (a null dereference), the same place with `--ngl 0` and `--ngl 99`
  (after `load_all_data()`, before the first post-load sample), while the same binary runs `moeshard` with and
  without `--load-mode none` to completion. The three candidates and the one-command repro are in ADR-0018
  addendum 32 and `e3/artifacts/r35-gates.md` section 3.
- **`--load-mode` and the wider `TP_MOESTAT`**: `runner` gained `--load-mode auto|none|mmap|mlock|direct`
  (`auto` plus `--tp-shard-nff` forces `NONE` and prints `LOAD_MODE none (forced by --tp-shard-nff)`; an
  explicit value is obeyed and the loader **throws** instead of writing into a mapped tensor).
  `llama_tp_memstat()` gained `ffn_local`/`ffn_total`/`axis` out-params, plus
  `llama_tp_shard_mode()`/`llama_tp_shard_note_ffn()`; `TP_MOESTAT` now prints
  `shard_axis nff_shard ffn_local ffn_total`, reported by the loader rather than inferred from the model.
  Default behaviour is unchanged: `moe` legs show `sharded_tensors=0`, v6 legs `shard_axis=0`.
- **Three arms x 3 legs on the new binary: every gate passes, the two axes are still disjoint**:
  `runner a50ca0c5…` and `libllama d3720456…` identical on both ends, `libggml-hip` still the pair judged in
  ADR-0018 addendum 31. p50 ms/token: single-machine GPU **4.976/4.971/4.977** (p99 9.858/9.893/9.701,
  184.6/184.6/184.8 tok/s, VRAM 4299.2 MiB), `moe` **5.126/4.929/4.948** (170.9/174.9/174.9, VRAM 4299.2),
  `moeshard` **6.303/6.321/6.352** (142.6/140.9/141.2, VRAM **2439.2**, `weights_bytes_loaded=1,950,351,360`),
  `moeshard --load-mode none` 6.272 (same 2439.2), CPU reference 8.456. All 11 completed legs: ids
  `48ed5e045be53d2f` (= single-machine GPU reference = CPU reference), `RANKS_AGREE=1`,
  `RANK_LOGITS_BITWISE=1`, zero errors. **Negative results kept**: `moe` has a lower p50 than the single
  machine and 5-7% lower tok/s (reproduced across two binaries, so it is a property of the arm), and
  `moeshard` sits 0.05-0.11 ms below round 34's 6.415, which three legs cannot separate from noise, so it is
  recorded as a range.
- **The two `libggml-hip` builds settled at the ELF-section level: one implementation, and the GPU backend
  is unlocked.** Nothing was rebuilt; the two shipped libraries were read in place (A `85b76cd2…`/83,676,544 B,
  B `14f26248…`/83,676,296 B). Of the 31 sections, 11 can be extracted with `objcopy` and are byte-identical —
  `.hip_fatbin` (the device code), `.hipFatBinSegment`, `.data.rel.ro`, `.got`, `.plt`, the init/fini arrays;
  `.shstrtab` and `.symtab` cannot be extracted but carry the same size, and `.strtab` is 126 B larger, which is
  the renamed symbols below; `.comment` is byte-identical (`AMD clang 24.0.0git` and `AMD LLD 24.0.0`, same commit);
  RUNPATH/NEEDED/SONAME are identical; all 301 embedded absolute path strings form the same set; neither file
  contains debug sections or a build-id. The 13 sections that differ have exactly two causes: (a) seven `std::`
  algorithm instantiations whose comparator type was renamed (one build spells it `__gnu_cxx::__ops::_Iter_less_iter`,
  the other `std::less<void>` — a libstdc++ 16 change), which projects onto `.dynstr`/`.strtab` (+126 B)/
  `.dynsym`/`.gnu.hash`/`.rela.*` and eight sections in total, with zero size difference on any shared symbol
  name; (b) three string literals that exist in only one build (`"Device %d: %s"`, the missing-tensor-cores
  warning, the Pascal hint), all inside `ggml_cuda_init()`'s `turing_devices_without_mma` block — and that
  vector is only ever filled under `#if !defined(GGML_USE_HIP)`, so the block can never execute in a HIP build;
  one compiler proved it dead and dropped the block with its literals (`.rodata` −256 B, `.text` −112 B). The
  verdict, and the three standing conditions for quoting GPU results (record the hash pair per leg; the unlock
  is per build, not permanent; check the pair before suspecting the source), are in ADR-0018 addendum 31.
- **Device-memory instrument `VRAMSTAT`, and the first VRAM number for R4's memory half.** `runner` now prints,
  at `before_load`/`after_load`/`after_prompt`/`before_exit`, each device's free/total/used from
  `ggml_backend_dev_memory()` (which is `hipMemGetInfo()` on the ROCm backend) plus name/type from
  `ggml_backend_dev_get_props()`. With `--ngl 99`, same model and prompt: `before_load` 4.0 MiB → single machine
  with all experts **4299.2 MiB**, TP with all experts 4299.2 MiB, half the experts per rank **2439.2 MiB**,
  i.e. **−1860.0 MiB per rank**, against the program's own `weights_bytes_loaded=1,950,351,360` B (=1860.0 MiB):
  the two agree to under 1 MiB, on all three legs. `VmRSS` sits in 409–416 MB for all three arms, which is why
  the instrument was needed. p50 medians over three legs per arm on one binary (ms/token): single machine
  **4.979** (184.2 tok/s), TP all-experts **4.929** (176–180), expert-sharded **6.415** (138–142, p99 12.3–13.5),
  CPU reference 7.644; the sharded ids are `48ed5e045be53d2f` on all three legs (equal to both references),
  `RANKS_AGREE=1`, and the negative control disagrees (`800dd82c…` vs `cab95a05…`). The speed result stays
  negative: +28.8%, because this axis removes no arithmetic.
- **`apply_tp.py` v7: R4's expert-dim routing mask is fixed and the ids gate now passes on both backends**:
  `ggml_argsort_top_k()` returns a `ggml_view_4d()` (`nb[1] = n_expert*4 = 256` B, one token's 8 slots 4 B
  apart) while v6 walked it with `ggml_nelements()` and a linear index — in a 5-token prompt row `r` read
  token 0's sorted slots `[8r, 8r+8)`. Only the read was broken: `ggml_map_custom1()`'s output is a packed
  `ggml_dup_tensor()`. v7's `llama_tp_shard_map()` addresses both sides through `nb[]` (`llama-graph.cpp`
  +69/−13) and `TP_SHARD_DBG=1` dumps the first two calls (`ne=8x5 nb_in=[4,256] nb_out=[4,32]`, the two
  ranks' masks bitwise complementary). Measured: `moeshard` ids **`48ed5e045be53d2f`** on three GPU legs and
  three CPU legs — equal to the single-machine GPU reference and to the single-machine CPU reference;
  `rel` 2.263e-02 (GPU) / 4.201e-02 (CPU), `RANK_LOGITS_BITWISE=1`; the negative control still disagrees
  between ranks. The memory half is unchanged (`weights_bytes_loaded=1,950,351,360` B/rank, CPU-backend
  `VmRSS` 4,476,896 → 2,578,768 kB, −42.4%). **The speed half is a negative result**: same binary, GPU
  single machine 4.976, v4 intermediate-dim slice 4.947, v7 expert-dim load 6.352 ms/token (+27.7% over
  single machine, +28.4% over v4, p99 12.6–13.1) — this axis removes no arithmetic (all 8 slots are still computed, half of them multiplied
  by zero). ADR-0018 addendum 30, `e3/artifacts/r33-gates.md`.
- **`libggml-hip` settled: one source tree, two libstdc++ versions — the GPU backend is unblocked**: one
  tarball (`git archive HEAD`, sha256 `ea71b345…`, 38,864,570 B) was shipped and **verified before extraction**,
  both ends extracted it to the same path `~/src/tp-r32`, configured with the same `cmake` line, built with
  `LC_ALL=C -j32` (121/122 s, 0 errors). The four CPU-side libraries are byte-identical; `libggml-hip` is
  `85b76cd2…` 83,676,544 B on A and `14f26248…` 83,676,296 B on B. **148 of 150 object files are
  byte-identical**; the two that differ (`ggml-cuda.cu.o`, `mmq.cu.o`) were compiled with a **byte-identical
  command line**. `.rodata` and `.hip_fatbin` (65,172,576 B) are identical; only three symbols change size, all
  of them libstdc++ inlining sites (`ggml_cuda_init`, `ggml_cuda_device_description`, one
  `std::rotate<ggml_tensor**>`), and mmq's entire 30-byte difference sits in `ggml_cuda_mmq_get_prec_env()`.
  Cause: the same clang binary, but A resolves `include/c++/15` and B resolves `include/c++/16` (B has gcc-16
  installed). One runner binary on both ends with each end's own library produces ids `48ed5e045be53d2f` and
  logits `c957eca747f7c90d` on both — functionally equivalent. ADR-0018 addendum 28.
- **First TP measurement on `--ngl 99`, plus a timing-instrument fix**: `llama_context::decode()` ends with its
  `synchronize()` commented out, so on the GPU backend `PIPE` was measuring submission time (the first leg
  reported 1435 tok/s). `runner` now calls `llama_synchronize` inside the timed window and prints
  `TIMING_SYNC on=1 ngl=N`; it also gained `MEMSTAT` (VmRSS/VmHWM/VmSize/VmSwap from `/proc/self/status`),
  `--tp-shard-experts`, and new `TP_MOESTAT` fields (`sharded_tensors`/`weights_bytes_loaded`/
  `experts_total`/`experts_local`).
- **`apply_tp.py` v6: R4's first memory step (expert-dim sharding)**: the loader registers the three expert
  matrices by name suffix, `create_tensor()` builds them with `ne[2]/world`, all four read paths in
  `load_all_data()` add `tp_off`, and `get_mapping_ranges()` follows the half. `build_moe_ffn()` maps global ids
  into local numbering and multiplies foreign experts' weights by zero with two CPU-side custom ops. Measured
  `weights_bytes_loaded` = 1,950,351,360 B per rank over 48 tensors, and CPU-backend `VmRSS` falls from
  4,476,948 kB to 2,578,784 kB (−42.4%). **The correctness gate does not pass** yet — see
  `e3/artifacts/r32-gates.md` §3.3 for the three isolating experiments.
- **The preposted receive ring is now the default, because the slot is sized by the payload
  (`ROCE_RX_DEPTH` default 1 -> 2)**: `tools/roce`'s `RailSet::open(netdevs, blen, max_msg = 0)`
  derives the slot from `max_msg` (`align4096(max_msg)`) and **grows** the staging buffer to
  `2 * max(blen/2, depth * slot)`. Until now the slot was computed backwards from the buffer
  (`(buf_len/2)/depth`), so 1 MiB of staging at depth 2 meant 256 KiB slots and any bigger exchange
  threw in `exchange2()`; that is why R4's only positive result (round 29: 8.374 -> 6.772 ms/token)
  sat behind a non-default knob. `max_msg = 0` keeps the old rule for callers whose biggest message
  is not a constant (a TP node moves `tokens x hidden x elem`, and the prompt graph's token count is
  unknown at `open()` time). The same fact had to reach the collectives: `allreduce`/`allgather`/
  `alltoallv` and `test.cpp`'s bulk stream chunked by `buf_len/2`, which after the growth rule can
  exceed a slot, so a 512 KiB allreduce on a 1 MiB buffer would have thrown *after* the fix; they
  now chunk by the new `RailSet::msg_cap()` (the smaller of the staging half and an armed slot).
  `comm_pair` hands its largest configured payload down as `max_msg`. Measured
  (`comm_pair --mode bench --bench-kib 512 --staging-mib 1`, 524,288 B per direction, 50
  allreduces): at the default depth 2 the buffer grows 1 MiB -> 2 MiB with `slot_bytes=524288`,
  `OP_AVG_MS 0.215`, p99 1,918/319 us, rc=0; the `ROCE_RX_DEPTH=1` control keeps the 1 MiB buffer
  and measures 0.259 ms, and `=4` passes with a 4 MiB buffer. R2's gates re-run once under the new
  default: the four staged digests `c851900768bcad79` / `77fb377c9e8705e2` / `ff600f28960f4e6a` /
  `c47bda5e783771ba`, `graph 1fcce799edeede7a`, `MAX_REL_ERR 1.09441352e-07…2.35320418e-07` and
  alltoallv PASS are byte-identical to rounds 16-24, i.e. **the default flip changed no delivered
  byte**. End to end with no environment variable at all (olMoE `q4_k_m`, `--ngl 0`, `-n 16`, 16
  threads): ids `48ed5e045be53d2f`, `RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`, `rel=2.440e-02`,
  `TP_MOESTAT moe_sliced=32 moe_skipped=0`; the negative control still disagrees between the ranks
  (`7628d622…` vs `cab95a05…`, `rel=8.51e-01`, `calls=0`). Same session, same binary, 3 legs per arm
  (median p50 ms/token): reference **7.673**, default ring **7.283** (p99 7.737, 137.21 tok/s),
  `ROCE_RX_DEPTH=1` **9.722** (p99 12.008, 111.66 tok/s), i.e. -0.390 ms/token (-5.1%) and +5.6%
  tok/s for the default configuration; this **does not replace** round 29's 8-legs-per-arm 1.07 ms
  (three legs per arm, a reference spanning 0.86 ms, and one sanity leg carrying a 15.8 ms p99
  outlier). `runner c463db63d819d526`, `comm_pair 67279111745431ed`, `roce-test 993263c9f005edd2`,
  `roce-bench f7675725f2179fa2` and `libllama 2ec7cbc302d9a8e0` are byte-identical on both ends;
  **`libggml-hip` is still two binaries** (`2bcee880…` 83,676,560 B / `38fad2dd…` 83,676,304 B) and
  every number is a CPU-backend measurement (`--ngl 0`). Expert **sharding** untouched (each rank
  still holds all weights).
- **The expert split's in-layer error measured for the first time: 1e-8 … 2.2e-7, and the end-to-end
  2.44e-02 is router amplification**: `apply_tp.py` **v5** gives `build_moe_ffn()` the same in-layer probe the
  attention axis has had since v2 (`TP_DEBUG=1` recomputes the same layer with the **full** expert matrices —
  flipping `tp_moe` to `false` is enough because the existing `build_experts` lambda reads it, so no second copy
  of the GEMM code — with the same router weights and slot sum, and compares at execution time:
  `TP_MOE_DIFF blk=N ndiff= max_abs= scale= rel=`). The probe op already existed, so it grew a `kind` label
  instead of a twin implementation. Measured (olMoE `q4_k_m`, `--ngl 0`, `-n 8` greedy, 16 threads):
  **per-layer relative error 1.33e-08 … 2.24e-07**, flat from layer 0 to layer 15 (layer 2 carries the largest
  absolute difference, `7.63e-06`, on the largest scale, `41.6`; layer 5 has `1.49e-08` against `0.086`), and
  all 128 lines identical on both ranks. `ndiff` is about 88% of elements — the differences are in the last
  bits, not a wrong answer. Hence `2.440e-02 / 2.24e-07 = 1.1e5` (about 2.1x per layer), the same order as the
  router-gain drift round 23 measured on the attention axis, so **the layer is numerically clean and the
  end-to-end drift is the router amplifying it**; the gate stays "ids + relative gap", not byte equality.
  Control on the same binary: the attention axis prints 64 `TP_DIFF` lines, all `ndiff=0 / rel=0`. Timing
  (this round's legs, medians in ms/token): reference 8.026, default ring 7.531, `ROCE_RX_DEPTH=2` **7.266**
  (p99 7.824, 137.90 tok/s), compute-only 6.353; the ordering matches round 29 but the margin is smaller, so
  **no new speed claim is made this round** (the reference legs alone span 7.645-8.621 and one ring leg carried
  a 10.1 ms collective outlier). Seven `moe` legs all produce `48ed5e045be53d2f` with `TP_MOESTAT
  moe_sliced=32 moe_skipped=0`; the negative control still disagrees between the ranks (`7628d622…` vs
  `cab95a05…`, `rel=8.51e-01`, `calls=0`). After the rebuild `libllama 2ec7cbc302d9a8e0` and `runner
  1ec93cfc5c09065e` are identical on both ends with `LLAMA_ERRORS=0/WARN=0`; **`libggml-hip` is still two
  binaries** (`2bcee880…` 83,676,560 B / `38fad2dd…` 83,676,304 B) and every number here is a CPU-backend
  measurement (`--ngl 0`)
- **R4's first step: splitting the expert FFN's intermediate dimension makes the two-machine run faster than one
  machine for the first time**: `apply_tp.py` **v4** adds `moe` to `llama_tp_configure()`, and `build_moe_ffn()`
  cuts `up_exps`/`gate_exps` on their second axis and `down_exps` on its first, so each rank computes
  `n_ff/world` intermediate channels (byte offset via `ggml_row_size(type, lo)` — `lo * element_size` is wrong
  for every K-quant), and inserts **one AllReduce(SUM)** after the per-token slot sum. `llama_tp_stats()` grows
  `moe_sliced`/`moe_skipped`; `runner --tp-moe 0|1` drives it and `TP_MOESTAT` reports it. Merged `gate_up`,
  expert biases, the host MoE cache, `moe_random_routing` and the amax rescale path leave the **whole layer
  unsplit** (counted as `moe_skipped`) — a silently wrong answer is worse than an unsplit layer. Both ends
  repatched and rebuilt: **`libllama 8d45a7a076a23b60` on both ends**, `runner 1ec93cfc5c09065e` (163,144 B)
  byte-identical, `LLAMA_ERRORS=0 / LLAMA_WARN=0`; **`libggml-hip` is still two binaries** (`2bcee880…`
  83,676,560 B / `38fad2dd…` 83,676,304 B). Measured (olMoE q4_k_m, `--ngl 0`, `-n 16` greedy, 16 threads,
  `ROCE_MIN_RNR=1`; 8 reference legs, 8 ring-enabled R4 legs, 4 for the others; median across legs, ms/token):
  reference **7.841** (p99 8.533, 126.47 tok/s), **R4 + `ROCE_RX_DEPTH=2` 6.772** (p99 7.701, **142.95 tok/s**),
  R4 with the default `ROCE_RX_DEPTH=1` 8.374, `--tp-no-comm` (compute only) 6.374, R3's attention split with
  the ring 8.258. Three subtractions open the books: `7.841 - 6.374 = 1.467 ms` is what halving the FFN buys
  (18.7%, and that arm has `calls=0`, so it is not transport), `6.772 - 6.374 = 0.398 ms / 16 = 24.9 µs` is one
  collective, and the net is **-1.069 ms/token (-13.6%) with +13.0% tok/s**. Ids are `48ed5e045be53d2f` on all
  fourteen legs with `RANKS_AGREE=1` and `RANK_LOGITS_BITWISE=1`; logits sit at `rel=2.440e-02` against the
  reference (R3's regression on the same binary is still `REF_VS_CLI_BITWISE=1`), and **the in-layer gap was not
  measured this round — stated in `r29-gates.md` §4 rather than implied**. The negative control gives ids
  `7628d6229d89f73f`, `RANKS_AGREE=0`, `rel=8.51e-01`, `calls=0`. **The default receive ring turns R4 into a
  loss**: same slice, only `ROCE_RX_DEPTH` changed, 8.374 -> 6.772 ms/token; the paired logs give the mechanism —
  at depth 1 every layer costs **161/207 µs** (uniform over the sixteen layers, one-sided in 238 of 240 pairs,
  15 µs floor), at depth 2 **20/22 µs** (direction gone, 5 µs floor)
- **A two-round-old broken instrument fixed**: `ggml_comm_set_step()` decided "did this step call anything?" from
  `comm->seq`, which only advances inside the `--tp-wait-log` branch, so runs without a wait log closed no step
  and the per-graph budget stayed empty (`decode_graphs=0 / prompt_graph_us=-1`) while `TP_BUDGET calls=256` on
  the same line was right. A new `step_calls`, incremented unconditionally, restores `decode_graphs=15` on the
  R4 legs
- **`--tp-stride`: the count of per-token synchronisations becomes an input axis, and the price of one graph-side
  collective is measured**: `apply_tp.py` v3 adds `stride` to `llama_tp_configure()`, and
  `build_attn_out_tp()` decides *before* splitting (a layer with `il % stride != 0`, or any layer when
  `stride < 1`, runs the plain `build_lora_mm()` on both ranks — the single-machine projection **bit for bit** —
  and the graph contains no collective node for it); a new `llama_tp_stats()` exports the **build-time**
  `sliced` / `skipped` counters, driven by `runner --tp-stride K` and reported on `TP_GRAPHSTAT`. The counters
  also showed that this context **builds one graph per shape and re-executes it**
  (`sliced+skipped = 2 shapes x 16 layers = 32`, while `calls = 16 executions x 16 nodes = 256`); the first
  version of the line tried to read the difference as "the one warm-up call" and printed `warm_calls=224`, which
  was wrong and was removed before any timing leg ran. Both ends repatched (`revert` to the pre-patch trio, then
  `apply` v3) and rebuilt: **`libllama d11fa4318d43a79e` on both ends**, `runner 196563b9c3c5a0e2` (163,104 B)
  byte-identical; `libggml-hip` was not rebuilt and is **still two binaries** (`2bcee880…` 83,676,560 B /
  `38fad2dd…` 83,676,304 B). Measured (olMoE q4_k_m, `--ngl 0`, `-n 16` greedy, 16 threads, `ROCE_RX_DEPTH=2`;
  5 reference legs, 10 legs per arm; median over legs of each leg's p50, ms/token): reference **7.671**,
  stride 0 **7.671**, stride 1 **8.321**, stride 2 8.229, stride 4 7.721; p99 medians
  8.304 / 9.047 / 10.064 / 9.214 / 8.909; tok/s medians 129.25 / 125.11 / 120.15 / 122.33 / 123.88.
  So **one graph-side collective costs ~40 µs on the critical path** (stride 1 - stride 0 =
  **+0.649 ms over 16 collectives**; quartile to quartile only 13 µs, hence the 13–41 µs bracket), and
  **stride 0 is indistinguishable from the single machine with byte-identical logits** — so R3's entire
  wall-clock cost is the collectives themselves and the slice-plus-mask construction costs nothing. Pairing the
  two ranks' wait logs (3–4 legs per stride, node cost = max of the two) gives per-graph decode sums with
  medians of 650 / 290 / 192 µs per token, the same order as the +0.649 ms: **the waiting is not hidden by
  compute**. Forty legs reproduce ids `48ed5e045be53d2f` with `RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`,
  `REF_VS_CLI_BITWISE=1`; the negative control (`--tp-no-comm`) still has to be wrong and is: rank 0 all `616`
  (`0488b09024c2de03`) against `d0b79eb00cfab0b2`, `RANKS_AGREE=0`, `calls=0`. **One self-falsification kept on
  record**: the first stride-2 wait leg measured 90 µs per node and a 728 µs per-graph sum (half the nodes, the
  same total), which reads as "the wait is conserved, so removing collectives buys nothing"; two repeats
  (22 / 25 µs, 178 / 187 µs) did not reproduce it and that reading is withdrawn. R4's budget follows: one extra
  collective per layer costs ~40 µs, while halving the MoE across two ranks is worth ~150 µs per layer
  (arithmetic: 7,671 µs / 16 layers ~ 480 µs per layer) — enough margin, unlike R3, whose 6.2%-of-MAC `wo` slice
  can never repay 16 x 40 µs
- **A preposted receive ring (`ROCE_RX_DEPTH`, default 1 = old behaviour) and a floor probe (`--tp-probe`)**:
  `tools/roce` now posts `depth` RECVs per live rail after `handshake()`/`recover()` (slots at
  `buf_len/2 + slot*slot_bytes`); `exchange2()` consumes one slot, copies it to the caller's `off_recv`, and
  re-posts it before returning, so a RECV stays outstanding while the peer is behind. Two guards: a payload that
  does not fit a slot **throws** instead of silently mixing the two receive schemes (mixing leaves an unconsumed
  RECV ahead of the fresh one, so the payload would land in a slot nobody reads), and the completion's `wr_id`
  must equal the expected slot, so a diverged exchange sequence fails where it diverged.
  Same round: `ExchPhases` (post / first completion / second completion / copy-out, **recording whether the first
  completion was the SEND or the RECV**) and `runner --tp-probe N --tp-probe-bytes --tp-probe-delays`, which calls
  **the same `roce::allgather()` the graph node calls**, with no graph, no model and no thread pool; `delays`
  makes rank 1 busy-wait L µs before each call. Measured, 200 exchanges, both ranks on the same command line
  (µs p50/p99): the synchronised floor is **18 / 1296** (phases: post 0, first completion 16, second 1, copy 0;
  the first completion was the RECV in 177 of 200), so **16–18 µs is the wire**; a peer that is 5 µs late gives
  21 / **2112** and 10 µs late gives **2093** (no RECV posted yet -> RNR NAK -> the retry pushes the completion
  past the 200 µs spin window -> `sleep_us(50)` with its ~2 ms timer slack); with `ROCE_RX_DEPTH=2` the same two
  points are 20 / **22** and **26 / 31**, and the minimum drops from 17 to 3 µs.
  On the real graph (olMoE q4_k_m, `--ngl 0`, `-n 16`, 16 threads, three legs per arm) the collective time summed
  over both ranks and 16 graphs goes 43,158 / 86,149 / 26,653 -> **18,543 / 19,211 / 19,349 µs**, the per-node
  maximum over paired nodes goes 3136 -> 427 µs, and the 2 ms-class outliers disappear — but p50/token is 8.075 vs
  8.374 ms and tok/s 112.6 vs 115.8 in **opposite directions, so nothing is claimed for the median** (one leg
  cannot resolve it). Paired per-node cost averages 139 -> 135 µs against a 16 µs floor, i.e. **the 8x gap is the
  graph-side arrival difference**. Six legs reproduce ids `48ed5e045be53d2f` with logits byte-identical to the
  reference; the negative control still gives all-`616` on rank 0 against `d0b79eb0…` on rank 1. The default stays
  1: `comm_pair`/`bench` carry 512 KiB payloads, which leave only 256 KiB slots in a 1 MiB staging buffer, and the
  sizing rule has to be settled first
- **The arrival side of the collective (`entry_us` + `TP_STEPBUDGET`)**: the `--tp-wait-log` line goes from 5
  columns to 6 (`step seq tag bytes us entry_us`), where `entry_us` is microseconds from **this rank's own step
  origin** to the call's entry (the origin is stamped in `ggml_comm_set_step()`, i.e. before the graph is built).
  With it, the unknown start difference in `u_a - u_b = (S_b - S_a) + (e_b - e_a)` cancels in the difference
  between consecutive nodes: `delta(u_a-u_b) = cadence_b - cadence_a`, the two ranks' inter-collective compute,
  **with no clock alignment needed**. Adds `ggml_comm_step_budget()` and a closing **`TP_STEPBUDGET`** line (one
  sample per graph, prompt graph kept apart), which closes round 25's measurement-basis gap where
  `coll_us_per_graph` had the prompt graph inside it, plus a `set_step(-1)` so the last graph is closed too
  (otherwise the per-graph table is one sample short). Measured, 16 threads, `-n 16`, 240 pairs per leg:
  `CADENCE_DIFF` median **0 / 1 µs** with p10/p90 of -7..-12 / +9..+11 µs, so **the two ranks' per-layer compute
  is the same**; the signed skew's direction flips between legs (share of pairs with rank 0 waiting 16% / 59% /
  77%, slow pairs `a_late:b_late` 14:13 -> 12:92 -> 84:7), so **there is no stable rank bias**; by node index the
  **first collective of every graph** costs 150 / 84 µs against 20–21 µs for the other 15, with both ends'
  `ENTRY0` within 6 µs of each other (symmetric). **Withdrawn accordingly**: round 25's proposed asymmetric 45/55
  `wo` split — there is no bias to compensate, and its ceiling is ~1.7 µs/layer (`wo` is 6.2% of a layer's
  multiplies and one head is 6.25% of that) against skew medians of 4–8 µs. The cost model closes: reference
  131.5 tok/s (p50 7.582 ms) against TP 118.6 (8.020 ms) = **+438 µs/token**, while the median decode graph's
  collective total is 479/583 µs and `150 + 15x21 = 465 µs`. Four legs reproduce ids `48ed5e045be53d2f`,
  `RANKS_AGREE=1`, `RANK_LOGITS_BITWISE=1`, `REF_VS_CLI_BITWISE=1`; `--tp-no-comm` still gives all-`616` on
  rank 0 against `d0b79eb0…` on rank 1 with `RANKS_AGREE=0`. Fork untouched (`libllama d9aa537649f19ccc`).
- **Call-by-call pairing of the collective (`--tp-wait-log`)**: `tools/runner/comm_op.{h,cpp}` now write one line
  per collective (`step seq tag bytes us`, with `step` set before each graph and `seq` counting calls inside it);
  `runner` gains `--tp-wait-log FILE` and a closing **`TP_BUDGET`** line, and
  `ggml_comm_set_step()` / `ggml_comm_total_us()` / `ggml_comm_sum_us()` let the run compute its own budget.
  Both ranks build the same graph, so `(step, seq)` names the same node on either side — which a per-end p50/p99
  cannot do. Measured, 256 pairs per leg: fast leg floor 21 µs, skew median **3 µs**, 20/256 slow pairs;
  slow leg floor 31 µs, skew median **13 µs**, **114/256 slow pairs of which 113 are rank 0 waiting for rank 1**;
  four threads, skew median 84 µs (72 vs 17, same direction). `ROCE_LAT_HIST=1` puts the 200 µs on the CQE wait
  side (`exch_pre` is 256/257 calls at 0–2 µs, so posting is not the cost). Round 24's arithmetic is therefore
  corrected to `per token = sum over 16 layers [RTT + |rank0 arrival - rank1 arrival|]`, RTT ~ 21 µs with a
  3–84 µs **variable** skew term. All 8 legs (including the 1- and 4-thread ones) reproduce ids
  `48ed5e045be53d2f` and the reference logits byte for byte, so the instrumentation changed no arithmetic.
  See `e3/artifacts/r25-gates.md`.
- **A real AllGather replaces the "masked AllReduce"**: `tools/runner/comm_op.{h,cpp}` gain
  `ggml_comm_allgather_tagged()` — this rank's own block (`nbytes/world`) goes on the wire, the peer's block comes
  back, and the result is the rank-ordered concatenation: the same tensor the masked sum produced, for half the
  bytes. `--tp-comm auto|allreduce|allgather` selects it (`auto` follows the split axis, so `--tp-split output`
  now means "output channels + gather"); `--tp-warmup N` (default 1) and `--tp-warmup-poll-ms N` (default 500) are
  new. **The fork did not change**: both ends still link `libllama d9aa537649f19ccc`, so every difference below is
  runner-side. Same binary, same graph, measured: `COMM_OPS` goes from 256 calls / **2,621,440 B** to 256 calls /
  **1,310,720 B**, collective p50 21–25 µs, ids `48ed5e045be53d2f`, the 3,219,456 B logit dump **byte-identical**
  to the single-machine reference, and all 256 `TP_DEBUG` rows still `ndiff=0`.
- **A warm-up collective before the graph**: round 23's 3-of-15 aborts (first collective 17–93 ms against a 100 ms
  dead-rail deadline) are now paid *outside* the graph — one real 4 KiB collective, with the deadline widened to
  500 ms for that call only and restored to 100 ms immediately (the bad-rail criterion is unchanged). Eleven two-rank
  runs with it: in-graph `COMM_ALL max_us` all below 100 ms (412/454/470/503/4,535 …), the warm-up itself 36–675 µs on
  rank 0 and 7,434–54,355 µs on rank 1. Seven runs without it: the first in-graph call was 10,767–46,342 µs in six of
  them (719 / 1,024 in the seventh). Neither set aborted, but at a 20% baseline seven runs is expected to miss about
  half the time — what the seven show is that the first-call cost still exists and is merely out of the dead-rail
  window, not that the abort rate is zero.
- **The criterion is pinned**: R3's acceptance moves from "ids within fp16 tolerance (9/16 counting as 10/16)" to
  three hard terms — the `--logits-out` dump byte-identical to the single-machine reference, every `TP_DEBUG` row
  `ndiff=0`, and both negative controls behaving (`--tp-no-comm` differing from the reference *and* from the other
  rank, `--tp-no-slice` reproducing the reference byte for byte). ADR-0018 addendum 20.
- **The cost is "round trips x tail", not bytes**: per call `COMM_STAT` p50 is 21–30 µs but **p99 250–430 µs**. Priced
  at p50, the 16 collectives of a token cost 0.34–0.40 ms; summing `avg_us x calls` over the 16 layer tags (divided by
  15 decode steps) gives **1.3–2.2 ms/token** (`e3/state/r24-comm-budget.txt`), the same order as the 1.1–2.5 ms/token
  the step actually lost. That is also why halving the bytes bought no wall clock: six allgather runs at 104.3–119.4
  tok/s against three masked-AllReduce runs at 101.2–114.9, overlapping. So the next lever is not "slice more" but
  "stop paying one serial round trip per layer".
- **Why the step is still not faster (arithmetic + distribution)**: `e3/scripts/r24_gguf_meta.py` reads olMoE's own
  metadata (`block_count=16`, `embedding_length=2048`, `head_count=16`, `head_count_kv=16`, `expert_count=64`,
  `expert_used_count=8`, `feed_forward_length=1024`) and the per-token-per-layer MAC budget follows: QKV 12.58M
  (18.7%), `wo` 4.19M (**6.2%**), attention scores 0.09M, router 0.13M, 8 of 64 experts 50.33M (**74.8%**) — the
  attention block is **24.9%** and MoE **75.0%**. Slicing `wo` caps out at 3.1% (0.24 ms/token), against 1.3–2.2 ms
  of collective cost. Nine two-rank runs land at 101.2–119.4 tok/s (p50 7.99–10.80 ms) against four single-machine
  runs at 126.0–129.8 (p50 7.620–7.677): **the best TP run is below the worst reference run**, i.e. 5–21% slower, and
  "at best level with the single machine" is retired. Three quarters of the speed question lives in the MoE and
  belongs to R4.
- **A negative result of our own**: the first AllGather treated a rank's block as "one contiguous half of the
  buffer" when it is in fact **a column range of every row**. Result: ids `513bf76d4d283260`, a logit dump
  differing from the reference at byte 1, and `RANKS_AGREE=1` / `RANK_LOGITS_BITWISE=1` — two ranks agreeing bit
  for bit on a wrong answer, appendix 8's trap reproduced in new code. Only the comparison against the
  single-machine reference catches it. `e3/artifacts/r24-gates.md`
- **The slice axis decides whether the ids survive**: `llama_tp_configure()` gained `mode`, because `wo` has two
  head-shaped axes and they are **not numerically interchangeable**. Mode 1 (`--tp-split output`) splits the
  output *channels* (heads of the hidden dimension): every channel is computed by one rank from all n inputs with
  the same weights and the same kernel, so **no dot product is re-associated**. The collective expresses AllGather
  as a *masked* AllReduce — each rank fills its own block and zeros elsewhere, so the sum over ranks is the gather
  (`x + 0 == x`, exact) — reusing an operator that already had a gate instead of adding a protocol. New
  `--tp-no-slice`: transport connected, graph untouched (`world=1` to the hook), which separates "the pipe" from
  "the split" into two runs.
- **The criterion passes, and stronger than fp16**: both ends byte-identical (`runner` `1c299093…`,
  `libllama` `d9aa5376…`), olMoE, `--ngl 0`, `-n 16` greedy, `ROCE_MIN_RNR=1`. Mode 1: all **256 `TP_DEBUG` rows
  report `ndiff=0`, rel=0**, the logit dump is **byte-identical** to the single-machine reference (3,219,456 B),
  ids `48ed5e045be53d2f` are **16/16 the reference**, router decisions 188/188 identical. Mode 0, same round, same
  binary: rel up to 4.798e-07, logits differ from byte 1, ids 9/16. **Negative controls**: mode 1 with the
  collective off gives two different wrong answers (`0488b09024c2de03` / `d0b79eb00cfab0b2`,
  `COMM_OPS calls=0`); `--tp-no-slice` on two ranks reproduces the reference ids *and* logits byte for byte.
- **Round 22's mechanism story is refuted**: `MOE_TRACE` now also emits `step` (ubatch index), so decisions are
  keyed `(step, layer, token_pos)`. Re-done (`-n 8`, 188 comparable decisions): only **5 differ in expert set**,
  the first at `(step 5, layer 15, pos 9)`; 30 differ only in top-k order (first at `(step 0, layer 15, pos 4)`,
  experts 45/7 swapping at weights 0.045170 / 0.044314). **Layer 0 routing does not change at all.** Gate-weight
  drift grows monotonically by layer — 1.0e-06 at l0–l1, 7.2e-05 at l2, 6.1e-04 at l3, 2e-03…6e-03 at l4–l15 —
  and ends at 2e-02 relative in the logits. That is continuous amplification, not "one argmax at layer 0 flipped by
  1e-7"; the old "132 of 316 differ" was the old key mixing different steps.
- **One rail timeout is a deadline meeting the first-collective warm-up**: 3 of 15 two-rank runs this round aborted
  (`completion timeout on rail enp101s0d1`). The runs that completed show `COMM_ALL max_us=93,089` on the run's
  **first** collective (`blk.0.attn_tp`; also 39,273 and 17,446 µs) against `poll_slice_ns` = 100,000 µs;
  `--tp-poll-ms 500` passes the identical command (125.6 tok/s, p50/p99 7.900/8.761 ms, ids and logits still the
  reference). `allreduce_cb()` now prints `COMM_FAIL tag=… bytes=… polls_us=…` first, so the next occurrence names
  its layer. The default stays 100 ms — that is the dead-rail detector round 12 asked for.
- **The cost, stated as a cost**: mode 1 issues 16 collectives per token at 8,192 B each (twice mode 0's payload for
  the same layer, because the masked gather ships the whole tensor). `COMM_ALL` p50 is 22–25 µs, ~4–5% of a 7.9 ms
  step; the step itself is **not** faster: samples for one binary were 91.3 / 110.0 / 125.6 tok/s for mode 1
  against 127.1 for the reference and 88.8 for mode 0 — "level with the single machine in the best sample, slower in
  two of three", with run-to-run variance of the CPU pipeline on the same order as the effect. QKV and the whole
  attention/MoE stack are still computed on both ranks; that is the known price of slicing only `wo`.
  `e3/artifacts/r23-gates.md`, ADR-0018 addendum 19.- **R3 lands on the graph side**: `build_attn_out_tp()` replaces the attention **output projection** in all
  seven `build_attn` variants — rank `r` takes rows `[r·n/w, (r+1)·n/w)` of `wo` (on olMoE that is 1024 rows =
  8 heads), multiplies, and the **AllReduce(SUM)** after the attention output is the projection. libllama does
  not depend on `tools/roce`: `llama_tp_configure(world, rank, no_comm, fn, user)` hands the collective to the
  caller, and with `world <= 1` or no hook the function is **literally** `build_lora_mm()`, so the
  single-machine reference and the TP run are one binary on one code path. Patch tool:
  `tools/runner/tp-r3/apply_tp.py` (anchored, idempotent, `check/revert/diff`).
- `tools/runner/runner.cpp`: `--tp-world/--tp-rank/--tp-role/--tp-peer/--tp-port/--tp-devs/
  --tp-staging-mib/--tp-poll-ms/--tp-no-comm` bring up the RailSet, install the hook, then decode as usual;
  both ranks sample their own logits because the AllReduce result is bit-identical on both, so no token
  broadcast is needed. Also `--logits-out` (n_vocab f32 per step) and `--timing` (per-step
  `top1/top2/margin` plus a `PIPE` line), both off by default so R1's stdout is unchanged. `TP_DEBUG=1` builds
  the **unsliced** projection into the same graph and compares it during execution, printing `TP_DIFF`.
- **Measured (same `runner` `e9e939c9…` and same `libllama` `6ee9a205…` on both ends, olMoE `q4_k_m`,
  `--ngl 0`, `ROCE_MIN_RNR=1`, `-n 16` greedy)**: single machine `48ed5e045be53d2f`, 125.4 tok/s,
  p50/p99 7.640/9.349 ms; TP=2 `81adc6af9ac83e56`, 118.2 tok/s, 8.122/10.464 ms, **256 collectives /
  2,621,440 B** (= 16 layers × (40,960 B for the 5-token prompt + 15 × 8,192 B), exact); both ranks report the
  same ids and the same `TEXT_FNV64`. **Negative control** (`--tp-no-comm`) gives `d6cb76aa…` on rank 0 and
  `612f4095…` on rank 1 — different from the reference and from each other. **The criterion does not pass**:
  ids agree for the first 9 of 16 and flip on a 0.0654 near tie.
- **The per-layer numbers are sound**: across the 256 `TP_DEBUG` rows (16 layers × 16 graph executions) the
  split+AllReduce differs from the unsliced projection by **4.4e-09 – 4.8e-07** relative, three orders of
  magnitude below the fp16 tolerance (4.9e-04), while the end-to-end logits differ by a **median of 3.9e-02**
  at step 0 (49,645 of 50,304 logits above 1e-3). Both can only hold if some **discrete** step is flipped by a
  1e-7 perturbation (MoE router argmax is the obvious candidate), but that inference is **not proven**: the
  `MOE_TRACE` comparison (132 of 316 shared decisions differ, first at layer 0 / token_pos 14 with a 0.0189
  weight gap) is **inadmissible**, because `token_pos` restarts every graph execution and the
  `(layer, token_pos)` key collides across steps. Round 23's first job is to key it by step (`-n 1`, one
  decode). `e3/artifacts/r22-gates.md`, ADR-0018 Addendum 18.
- **Phase 0 closed in one round**: both ends rebuilt `git archive HEAD` (`79c69f4b…`) into
  `~/src/tp-clean` + the moe-trace patch at the same absolute path with the same flags, and `libllama`
  (`922da328…`), `libggml` (`10188c27…`), `libggml-base` (`9cfc6845…`), `libggml-cpu` (`4e3c2ed7…`),
  `libggml-rpc` (`125eb046…`) and `llama-completion` (`f9b1ed32…`) are **byte-identical across the two ends**;
  `libggml-hip` still differs by **256 B** (83,676,560 vs 83,676,304) and `llama-cli` by 179,616 B.
  **New evidence**: rebuilding twice on one machine (touch a `.cu` and recompile / relink twice) is
  **byte-stable**, and the clean builds reproduce round 21's deployed sizes (1,362,584 / 1,542,200) — so the
  residual delta is **machine-bound**, not build history. Its distribution is
  `.dynstr −126 / .rodata −240 / .text −112 / .gcc_except_table −16 / .eh_frame −8`, with `.hip_fatbin` the
  same size, the same 20644 symbols, the same `.comment`, and no hostname string; cause still not located. One
  patch-kit gap recorded: `apply_moe_trace.py` does not install the `src/llama-moe-trace.h` it `#include`s, so
  the first clean build died with `fatal error: llama-moe-trace.h: No such file or directory`.
  `e3/state/r22-phase0-hashes.txt`.
- ADR-0018 **Addendum 17** turns R3's start line from five scattered sentences into a checkable list, and in
  the process measures the ground it stands on: **the CPU side of the two boxes is one build, the accelerator
  side is not**. `libllama` / `libggml` / `libggml-base` / `libggml-cpu` and R1's oracle `llama-completion`
  (`19a02531…`) are byte-identical across the two ends, while `libggml-hip.so.1.0.0` differs by **408 bytes**
  (85,997,472 vs 85,997,064; `0be4f673…` vs `2d57b80f…`) and `llama-cli` by 180 KB, with the same compiler
  string and the same sampled CMake keys (cause not investigated). So "both ends run the same binary" holds
  for `comm_pair` (`e550f11f…`), `runner` (`f99c9513…`) and the CPU libraries, and fails for the HIP backend;
  a TP=2 speedup is therefore measured between two slightly different accelerators, and an accel-vs-accel
  digest match still cannot stand in for a correctness gate. The addendum also writes the six precondition
  families as command-plus-expected-output: tree baseline, per-layer instrumentation, accounting bans (never
  sum stage p50s), correctness (single-machine CPU reference, negative control must invert the exit code),
  engineering constraints (`poll_slice` 100 ms, 395-A's non-root 8 MiB memlock, `min_rnr_timer` 12 at compile
  time with `ROCE_MIN_RNR=1` at run time), and the known-open items (rank 0's 15-23 ms first call per layer,
  slow-peak share not comparable across legs). Evidence in `e3/artifacts/r21-gates.md`.
- `e3/scripts/r21_offcheck.py` and `e3/state/r21-*`: the mechanical default-off check over this round's 12
  logs (zero `COMM_SLOW` rows, five `COMM_STAT` field-list comparisons against round 20, `RESULT PASS`), the
  ninth run of R1 (round 10 first, then 13/14/15/16/17/18/20; round 19 skipped) — `eee3ff50…4b85`, 120 B, run 1 == run 2, 32/32 token ids, CLI two newlines
  longer), the four-shape R2 staged gate at 20/20 checks (all eight digest/error cells byte-identical to
  rounds 16-20), `graph` at `1fcce799edeede7a`, `alltoallv` passing on asymmetric counts, five D2H sizes
  (1 MiB 35 us / 29.96 GB/s, 16 MiB 587 us / 28.58 GB/s), the read-only tree re-check (on 395-B, 13 of the 14
  changed tracked files match and `transport.cpp` is the only DIFF; 395-A reads 13 of 15 because of its deleted
  `build-xcframework.sh`, so "13/14 SAME" is a per-box statement), the eleventh read-only SSD inventory (still not attached; nothing
  mounted or formatted) and the closeout (no listening ports, no leftover processes, all four rails up).
- `tools/runner/comm_op.{h,cpp}`: the slow-peak census is **split into two bands, and each tag's first call
  gets its own column** (`COMM_SLOW_OUT_US=<us>`, default 3000; still only printed when `COMM_SLOW_US` is
  set). Per tag: `first_calls` / `first_us`, and the peak is filed as `peak` (`threshold <= us < out`) or
  `out` (`us >= out`) with the edge clamped strictly above the threshold, so `peak + out == slow` always
  holds; `COMM_SLOW_ALL` gains `first_slow_tags`. `slow_calls` keeps its meaning — it still includes the
  first call, so round 19's 45 stays comparable — and the number to report is
  `slow_ex_first = slow - (first_us >= threshold)`. Off by default, with the `COMM_STAT` field list
  unchanged, and that is checked mechanically rather than asserted (10 logs with zero census rows, three
  field-list comparisons against round 19's artifacts). **Measured** (staged 512x16384x256, 65,536 B/rank,
  101 calls, threshold 500 µs): default timer 12 -> `slow` 62 and 51 on two legs; `first_us` is
  **22667 / 15129 / 1487 / 16904 µs on rank 0** but only 814 / 1176 / 472 / 145 µs on rank 1, and after
  removing the first call the two ranks agree (61 = 61, 50 = 50); `ROCE_MIN_RNR=1` -> rank 0's single slow
  call **is** that 16904 µs first call, 0/0 after removing it; moving `COMM_SLOW_OUT_US` to 1000 re-files the
  same calls from `peak` to `out` (61·1 -> 0·62). **Negative result**: same shape, same binary, same day, `slow` reads
  45 (round 19) / 51 / 62, so the percentage is not comparable across legs; what is evidence is "both ranks
  report the same number within one run" and "switching the timer rung drops it to 0-1". See
  `e3/artifacts/r20-gates.md` section 4 and ADR-0018 Addendum 16.
- `e3/scripts/r20_build.sh`, `r20_offcheck.py`, `r20_c1.cmd`, `r20_c12out.cmd` and `e3/state/r20-*`: the
  two-end build (`BUILD_RC=0`, zero errors and warnings, binary `e550f11f…`, 152,816 B, byte-identical on
  both ends), the mechanical default-off check, the two census legs, the tenth read-only SSD inventory
  (still not attached) and the closeout checks.
- `tools/runner/comm_op.{h,cpp}`: a **slow-peak census** for collectives (`COMM_SLOW_US=<us>`, off by
  default). Each tag also counts `slow_calls` / `slow_total_us` (counters, so the per-tag sample cap cannot
  drop them), and `ggml_comm_report()` prints one `COMM_SLOW` row per tag plus one `COMM_SLOW_ALL` row
  (`calls` / `slow` / `slow_pct` / `slow_total_us` / `threshold_us`) only when the knob is on; with it off the
  `COMM_STAT` line is character-identical and no new row appears. This closes the gap round 17/18 left:
  p50/p99 can say the distribution is bimodal but not how much of a layer landed in the peak, which is what
  R3's per-layer budget needs. **Measured** (staged 512x16384x256, 65,536 B/rank, `--iters 100`, threshold
  500 µs, both ends under the same environment): default `min_rnr_timer=12` (0.64 ms) -> **both ranks report
  45/101 = 44.6%** (the same calls are slow on both ends — the counting form of round 18's "the peak is
  waiting for the peer's message"), comm p50 50 µs / p99 2346·2344 / mean 1015·848 µs; `ROCE_MIN_RNR=1` ->
  **0/101 and 1/101**, p99 286·462, mean 123·191; adding `ROCE_SPIN_US=500`/`1000` -> 2·1 / 1·0. At the
  default tier the slow calls are essentially all of the time: 45 slow calls sum to 100,123 / 83,357 µs out
  of 102,525 / 85,688 µs of total call time (**97.7% / 97.3%**). **The R3 profile is therefore half-adopted**:
  `ROCE_MIN_RNR=1` with the shipping 200 µs spin. The 1 MiB hot loop's `ROCE_SPIN_US` gain (1.246 -> 2.423
  GB/s) **does not transfer** to the pipeline — on the staged shape 500/1000 µs give mean 282·137 / 199·117 µs,
  inside the single-point noise with no directional effect, at the cost of spinning. The compiled defaults are
  left alone (`min_rnr_timer` stays 12): the 0.01 ms rung is only safe because this deployment has
  `rnr_retry=7` (IBTA: retry indefinitely), so another deployment must re-verify. See
  `e3/artifacts/r19-gates.md` sections 2-4 and ADR-0018 Addendum 15.
- `e3/scripts/r19_{ssd,build,close,rs_srv,rs_cli,rs_stop}.sh` and `e3/state/r19-*`: the ninth read-only
  inventory of the removable SSD (still not attached: zero non-NVMe block devices, `/mnt/e3-ssd` never
  created, nothing mounted or formatted), the deployment and closeout checks, and the role-swapped leg pair
  (B as client, A as server, both started and stopped by PID).
- `tools/roce/lat.{h,cpp}`: **paired timestamps** for the collective (`ROCE_LAT_HIST=1`, off by default;
  every call records `exch_pre` / `exch_send` / `exch_recv` / `exch_all` and prints a histogram, the
  call-order sequence and the opcode order of the two completions), `ROCE_MIN_RNR` (default 12 = the previous
  constant) and `ROCE_RNR_RETRY` (default 7) in `verbs.cpp`, `e3/scripts/r18_build.sh` / `r18_counters.py`,
  and `e3/artifacts/r18-gates.md`. Result: round 17's ~2 ms slow peak is an **RNR retry** — `exch_pre`
  (entry into the collective until SEND is on the QP) is p50 **0.1 us**, max 3.4 us, and all of the delay
  sits in waiting for the peer's message (both ends report the same event at ~2.2 ms). On one binary, in one
  minute, changing only the receiver-side `min_rnr_timer` moves the peak proportionally: **1.4-2.4 ms
  (12 = 0.64 ms) -> 0.45-0.78 ms (9 = 0.24 ms) -> gone, leaving <=0.45 ms (1 = 0.01 ms)**, with the
  `COMM_STAT` mean falling from 876-1471 us to 119-734 us while `Z_FNV64`, `ZREF_FNV64` and the fp16 check
  are unchanged (each rung run twice). Also recorded as a negative result: across one leg only the traffic
  counters of the 42 mlx4 port counters move and every error counter stays at zero, so RNR retries are not
  observable in sysfs; "the peer's NIC has not fetched the RECV WQE yet" and "the two ranks enter the
  collective offset by milliseconds" cannot be separated by this round's instrumentation (that needs
  synchronised clocks across the boxes, which was not built). The same conclusion holds in a hot loop at
  1 MiB: `bench` (200 back-to-back calls) barely moves at p50 (439 -> 427 us) while the mean goes
  848 -> 443 us and p99 2679 -> 479 us, taking `GB/s` (payload over mean wall clock) from **1.246 to 2.423**
  with two knobs — `ROCE_MIN_RNR=1` removes the 0.64 ms step, `ROCE_SPIN_US=2000` removes the 1-2 ms step of
  the 50 us `nanosleep` inside `poll_one`. The second knob costs up to 2 ms of spinning per wait, so R3 should
  pick its value after measuring the per-layer host time. `--mode survive` (20000 calls with a real rail pull)
  re-ran on `ROCE_MIN_RNR=1` and passed: `retries=1`, `checked=401 fails=0`, `max_ms=102.433` (the
  `poll_slice`), `rails_up=1`.
- Four diagnostic switches in `tools/runner/comm_pair.cpp` (`--cpu-threads` / `--pre-d2h-us` /
  `--first-probe` / `--double-comm`), `ROCE_SPIN_US` in `tools/roce/rail.cpp` (default 200 us = the previous
  constant, clamped to [0, 2 s]), three drivers (`e3/scripts/r17_matrix.py` / `r17_spin.py` / `r17_double.py`)
  and `--wrap` / `--env` / `--expect-fail` in `r2_gate.py` — same binary, different process environment, so a
  leg never means "a different build". `e3/artifacts/r17-gates.md` holds all 20 legs with their conventions,
  and it **revises round 16**: the 64 KiB collective is bimodal (fast peak 35-50 us, slow peak
  2048-2470 us), the slow-call fraction swings between 5 % and 50 %, and p50 read 34 us in one leg and
  1663 us in another inside the same hour on the same binary (49x). The slow peak is **not the GPU**
  (`--skip-compute`, and a probe run before the process ever launched GPU work, both have it), **not the
  yield path** (`ROCE_SPIN_US=20000` makes the `sleep_us(50)` branch unreachable and the slow peak stays),
  and not core count / `HSA_ENABLE_INTERRUPT` / `GPU_MAX_HW_QUEUES` / the CPU pool. It does track how long
  the process spends outside the transport loop (200 back-to-back calls: p99 51 us; the same op after ~300 us
  of host work: 2.1 ms), and `--double-comm` pins it to the first re-entry after host work — the immediate
  repeat is 34 us. Also here: the R3 precondition re-check on the `llama-k1` tree (13 of 14 tracked files
  byte-identical to the round-12 backup; only the deliberately replaced `transport.cpp` differs, plus a
  ` D build-xcframework.sh` on one box that is in no build target) and a fresh diff backup `.pre-r3b`
  (`git apply --check --reverse` rc=0 on both, 9 untracked entries round-tripped with 0 mismatches).
- `docs/decisions/0018-multirail-roce-transport.md` addendum 13: the falsification list, the
  "time outside the transport loop" correlation, the `--double-comm` localisation, and the constraints that
  now bind R3 (report the collective as {fast peak, slow peak, slow fraction, mean, p99} — a single p50 is
  inadmissible; the criterion stays the single-machine CPU reference).
- `e3/scripts/r15_deploy.sh` / `r15_matrix.py` / `r15_aggregate.py` / `r15_recon.sh`: the two-end
  deployment of the new default (verify the staged sha, never overwrite an existing backup, install,
  rebuild, print the before/after shas), a byte gate that restarts the server per leg (30 default legs,
  5 legs with `GGML_RPC_NO_STRIPE=1`, 3 legs with a rail physically pulled, each with HCA counter deltas
  and both ends' digests), the multiplicity aggregation that compares across builds, and a read-only
  inventory (`lsblk`/`blkid`/`lsusb`/mounts/processes/ports).
- `e3/artifacts/r15-gates.md`: every number and its convention this round — the stripe-by-default
  deployment and its 38-leg byte gate, the cross-build digest equality, the counter comparison that
  shows the default is actually on, R1 (`eee3ff50…4b85`) and R2 (`Z_FNV64 1fcce799edeede7a`,
  `1.09441352e-07`, `PASS`) re-verified for the fourth time, 1 MiB D2H 35 µs, the fifth read-only
  removable-disk inventory, G12 still short a shard, and the entry conditions for R3/R4.
- `e3/scripts/r14_put.py` / `r14_g10_verify.sh`: a transfer tool that moves the sharded model and
  **reconciles it on arrival** (SFTP, writes `.incoming-<name>` then renames atomically, skips a remote
  file that is already complete). It closes G10's missing **UD-IQ3_XXS**: 4 shards, 83,626,438,426 B,
  every shard's sha256 equal to the source-side downloader manifest (`.done`), per-shard E0 gate
  **4/4 PASS**, and a tensor ledger of 1210+13+1 = **1224 = `split.tensors.count`** (`qwen4exp`,
  `file_type=23`, `split.count=4`). Byte arithmetic cross-check: the source directory with its four
  71-byte `.done` files is 83,626,438,710 B, the four arrived shards are 83,626,438,426 B, exactly 284 B
  apart. Measured 125.2–126.8 MB/s (≈1 Gb/s, and **not** a rail: the rails only join the two 395 boxes,
  the Windows side is not on them).
- `e3/scripts/r14_rpc_base.sh` / `r14_rpc_probe_build.sh` / `r14_rpc_bw.cpp`: G7's protocol-layer
  baseline. A scratch tree from `git archive HEAD` (no worktree entry, deployed tree untouched) builds
  only `ggml-rpc-server`, and a small probe linking the same tree times one synchronous
  `tensor_set`/`tensor_get` per size. First measurement of **the RPC protocol itself**: 1 MiB RDMA
  SET/GET 341/375 µs (3.07/2.80 GB/s = 24.6/22.4 Gb/s, about **9 %** above round 10's raw 26.89 Gb/s),
  TCP GET 1 MiB 734 µs (1.43 GB/s), `data_ok=1` at every size up to 8 MiB. Two reading rules that must
  travel with the numbers: **a "clean" build is not a TCP build** (HEAD's transport already
  auto-negotiates RDMA; TCP needs `GGML_RPC_NO_RDMA=1` and the server then logs
  `peer does not support RDMA, continuing with TCP`), and **a TCP `SET` is not a bandwidth number**
  (1 MiB in 53 µs = 19.8 GB/s is above the 40 GbE port's limit, so the call returns once the bytes are
  in the socket buffer); only the TCP `GET` column is an honest round trip.
- `e3/artifacts/r14-gates.md`: every number and its measuring convention this round — R1
  (`eee3ff50…4b85`, byte-identical to rounds 10 and 13), R2 graph (`Z_FNV64 1fcce799edeede7a`,
  relative error `1.09441352e-07`, `PASS`), five-size D2H/H2D (1 MiB 35 µs / 29.96 GB/s), the G10
  transfer and four-shard gate, the G7 protocol-layer table, the fourth removable-disk inventory, the
  full Windows-side `.gguf` list showing G12's missing shard, and the entry conditions for R3/R4.
- `e3/scripts/r13_memlock.c`: a probe for the locked-memory budget in three shapes (`mlock`, back-to-back
  `ibv_reg_mr`, and one buffer per rail), with raw logs in `e3/state/r13-memlock-*.txt`. It closes
  `STATE.md` precondition 5: **the cap is cumulative `RLIMIT_MEMLOCK`**, which is 8 MiB for non-root on
  395-A (`mlock` of 8 MiB succeeds and 9 MiB returns `ENOMEM`; the 8th 1 MiB MR fails; two rails of 4 MiB
  each just fit and 5 MiB each fails on the second). Root and `setcap cap_ipc_lock+ep` both bypass it
  (measured: 32 MiB `mlock`, 64 MiB of MRs). Two traps: `/tmp` is a `nosuid` mount, so file capabilities
  are ignored there; and `tools/roce/mem.cpp` rounds every buffer up to 2 MiB, so `--staging-mib 3` locks
  4 MiB per rail. The two boxes differ (on 395-B non-root is unlimited), so a larger window degrades
  silently and only on 395-A, as "second rail `ENOMEM`" (ADR-0018 addendum 9). The deployed binary hits
  the same wall: the same `comm_pair --staging-mib 8 --mode idle` fails on 395-A as non-root with
  `transport setup failed: ibv_reg_mr: Cannot allocate memory` (rc=1, no `INFO` line), and succeeds as
  root with `rails_up=2`, `MODE idle OK`, rc=0.
- `e3/scripts/r13_ssd_scan.sh`: a read-only removable-disk inventory (`lsblk -S`, `blkid`, `lsusb -t`,
  `dmesg`, mount points) that makes the "the models on that disk skip the 78 GB transfer" shortcut
  checkable instead of remembered. Third measurement: the disk is still not attached.
- `e3/artifacts/r13-gates.md`: R1/R2 re-verification numbers on the currently deployed binaries (R1 text
  sha256 `eee3ff50…`, byte-identical to round 10; R2 `Z_FNV64 1fcce799edeede7a`, rel `1.09441352e-07`,
  `A2AV_VERIFY PASS`), a five-size D2H/H2D re-measurement, the disk inventory, the locked-memory write-up
  and the next round's entry conditions.
- `tools/roce/`: the data-plane completion deadline is no longer hard-coded. `RailSet::poll_slice_ns` is set from
  `ROCE_POLL_SLICE_US` (clamped to 50 µs–60 s) or `comm_pair --poll-ms`, `exchange2()`/`write_to()` use it instead
  of the old fixed 2 s, and the live value is printed as `INFO ... poll_slice_us=`. That number **is** the cost of
  losing a rail: on the same 20 000-call allreduce gate, the worst single call at 2 s / 200 ms / 50 ms was
  2002.4 / 202.2 / 52.0 ms (slope 1, intercept ≈2 ms), all three passing 401/401 payload checks with `retries=1`
  and rc=0. The control with no link toggle ran 20 000 calls with `retries=0`, worst call 3.2 ms and p99 2.7 ms,
  so 50 ms keeps a 15× margin; R3's suggested default is 50–100 ms and 2 s stays in hand-run gates only
  (ADR-0018 addendum 8).
- `tools/runner/`: `comm_op` now keeps **per-call latency samples** (128 Ki per tag, overflow counted in
  `samples_dropped`); `ggml_comm_report()` prints `p50_us`/`p99_us` beside avg/max and adds a `COMM_ALL` row
  (all tags pooled, plus `worst_tag`). Fields were only added, so existing `COMM_STAT tag=… avg_us=` matches still
  work. Its first use closed round 11's open question: the 1 MiB collective has avg 0.73 ms but p50 0.485 ms and
  p99 2.9 ms (bimodal, ~1/1500 calls at 2.0–2.9 ms), so "three run averages of 0.749/1.004/1.238 ms" was a
  difference in outlier rate, not a slowdown — after the pull p50/p99 are unchanged (485/2879 → 484/2822 µs) and
  only max moves, to the timeout value.
- `tools/runner/`: `comm_pair --mode sched` gained `--pin-accel` (pin the `mul_mat` after the collective back to
  the accelerator with `ggml_backend_sched_set_tensor_backend()` before `alloc_graph`), `SCHED_BUF` (which buffer
  actually holds the collective's output) and `Y_FNV64`/`YREF_FNV64`/`Y_MAX_REL_ERR` (the collective's **own**
  output against the single-machine `(W0+W1)·x`, which separates "the collective computed wrong" from "the value
  did not reach the consumer"). Measured negative result under `### Changed`.
- `e3/scripts/r12_noflap.py`: control driver for the rail-pull gate — same setup, same loop, same 20 000 calls,
  only without touching the link, to show a small deadline is not triggered by natural jitter (`retries=0` is the
  pass condition).
- `tools/runner/`: per-tag accounting for the collective operators, plus one gate for each of R2's two
  remaining gaps. `ggml_comm_allreduce_tagged()` / `ggml_comm_report()` give every graph node a tag and record
  calls/bytes/avg_us/max_us inside the callback, printed as `COMM_STAT` lines; `comm_pair --mode sched` hands the
  same graph to `ggml_backend_sched(ROCm0, CPU)` and reads back the layout, split and copy counts, while
  `--mode survive` executes one allreduce node over and over and checks every result; `e3/scripts/r2_gate.py`
  gained `sched` and `survive` actions plus `--swap-rails` and `--tag-suffix`, and
  `e3/scripts/r11_op_failover.sh` runs the client while pulling `enp101s0` (everything closed by PID, never by
  process name).
- Measured (R2 gap 1, two machines): the scheduler places the `mul_mat` before the collective on ROCm0 and the
  collective *and the `mul_mat` after it* on the CPU (`n_splits=2, copies=1`), matching the single-machine
  reference to `1.09e-7` (1 KiB payload) / `1.16e-7` (8 KiB); the D2H+H2D round trip is 18 µs (0.5% of the graph)
  / 21 µs (0.8%); the same graph costs 2.5–3.5 ms under the scheduler against 7 µs (1 KiB) / 1.4 ms (8 KiB) on the
  CPU alone and 56–297 µs with the whole graph on the accelerator — roughly 1 ms of size-independent scheduling
  overhead. The scheduler does not move work back to the accelerator after a CPU-only node.
- Measured (R2 gap 2, two machines): one allreduce node executed 20000 times while `enp101s0` was physically
  pulled (control plane stayed on `enp101s0d1`) — `retries=1 rails_up=1`, 401 full-payload checks with zero
  mismatches, rc=0, and the single worst op took **2002–2003 ms**, which is exactly `kPollSlice` (the 2 s
  completion timeout in `rail.cpp`); no further stall followed. A control run that left the link down for the rest
  of the test passed identically. The same operator averaged 0.749/1.004/1.238 ms overall across three runs with
  individual samples at 0.43–0.52 ms; the accounting only keeps avg/max, so **no claim is made that a pulled rail
  slows things down** — that needs a p50/p99 histogram.
- `tools/runner/`: the first two slices of M2 (R1 single-machine equivalence, R2 collectives as graph nodes).
  `runner.cpp` links `libllama`/`libggml` and builds the batch itself (`llama_batch_ext_*` + `llama_process`, the
  same new API the fork's own CLI uses, not the deprecated `llama_decode`); `comm_op.{h,cpp}` turns allreduce and
  alltoallv into graph operators via `ggml_map_custom1/2` whose CPU-backend callback calls `tools/roce`;
  `comm_pair.cpp` is the two-rank gate driver. New root targets `make runner` / `make runner-comm`.
- Measured (R1, 395-B, olMoE q4_k_m): same prompt, greedy `-n 32` — the runner's generated text is byte-identical
  to the fork's non-interactive completion CLI (120 B, sha256 `eee3ff50…`, the CLI only adds two trailing
  newlines), the two self-comparison runs agree on both token ids and text, and the runner's 32 token ids equal the
  ids obtained by re-tokenising the CLI text. Counter-example kept on purpose: this fork's `llama-cli` is a
  conversation TUI (it prints a command banner and blocks even with stdin closed) and `-st` wraps the prompt in a
  ChatML turn, so the oracle is `llama-completion -no-cnv` from the same source tree.
- Measured (R2, two machines): the graph `matmul → allreduce → matmul` matches the single-machine reference to a
  maximum relative error of `1.09e-7` (gate 1e-3, the fp16 tolerance), and the FNV-1a of `z` is identical on both
  ranks; variable-length alltoallv with mismatched counts (8/5) verified value by value; one 1 MiB allreduce op
  costs 1.006 ms (1.04 GB/s) and 4 MiB costs 2.02 ms (2.08 GB/s); on the APU a 1 MiB D2H copy is 35 µs, 4 MiB
  140 µs, 16 MiB 604 µs — i.e. 3.5% of a 1 MiB collective. Calibre: single op, single rail, no striping, no
  instrumentation in the loop.
- `tools/roce/rpc-multirail/apply_rpc_tensorhash2.py` + `ggml-rpc-tensorhash2.diff`: extends the end-to-end hash
  gate to the **response** direction — the client hashes the buffer a GET/GET2D response landed in, inside the
  dispatcher, so one insertion covers both the synchronous callback and `get_tensor_async`, and the server hashes
  the `response` vector it is about to put on the wire. Every line gained `dir=set|get|get2d` (plus
  `via=sync|async` on the client's SET lines) and the comparison tool groups by direction first. Measured: 17 GET
  responses / 3,420,672 B per run, identical on both ends; two 3-run matrices (striping on and off) produce the
  same digests in both directions; the rail-pull runs too, including a 3-run block that pulls a rail on every run (3/3 clean, both digests unchanged).
- `tools/roce/rpc-multirail/`: `GET_TENSOR` was always running — the counter simply cannot see it. llama.cpp
  fetches logits with `ggml_backend_tensor_get_async`, which goes through `send_async`, while
  `g_rpc_send_n[...]` is only incremented inside `rpc_dispatcher::send()`. The same blind spot explains
  `GET2D=0`, where the zero is real because `llama-context` only uses the 1-D call.
- `tools/roce/rpc-multirail/apply_rpc_tensorhash.py` + `ggml-rpc-tensorhash.diff`: an end-to-end hash gate for
  `SET_TENSOR` payloads — both ends print an FNV-1a hash of the same payload (the server continues the hash
  across its own 16 MiB receive chunks, which equals hashing the payload in one go), so comparing the two logs
  *is* a byte comparison. Observation only; it must use `fprintf(stderr, …)` rather than `LOG_INFO`, because the
  multi-threaded log glues the tail of one line onto the next and makes identical payload sets look different.
- `tools/roce/rpc-multirail/`: `transport.cpp` reads `timeout` / `retry_cnt` back with `ibv_query_qp` after the QP
  reaches RTS and prints them — `ibv_modify_qp` returning 0 does not mean the value took effect (measured: both
  10 and 12 are reported as 16 by this driver). Logging only.
- `tools/roce/rpc-multirail/`: plugs the dual-rail transport into `--rpc` (the `Transport` seam of `ggml-rpc`)
  — the probe walks every port, the second rail borrows the first rail's context/PD/completion channel, the
  multirail capability rides in the unused high byte of the 24-byte caps blob (`psn` is 24 bits) so the wire
  format is unchanged and an older peer keeps the single-QP byte stream, plus `GGML_RPC_NO_RAIL2` /
  `GGML_RPC_STRIPE` knobs.
  Measured: closes the gap where the fork's hard-coded `ib_port = 1` silently demoted any connection arriving
  through the second rail's address to TCP — before the patch that endpoint moved 0 counter units on both
  rails; after it the payload runs entirely on port 2 (1.10e9 units) with port 1 untouched. **The striped data
  path still has a reproducible bug, so striping stays opt-in**; calibers, the repeat matrix and the open item
  are in `e3/artifacts/rpc-multirail.md` (intranet notes tree, not in this repo).
- `tools/roce/`: a self-built dual-rail RoCE v2 transport and collective layer (M1/T1+T2) — the
  `verbs`/`mem`/`rail`/`ops` modules, a `test.cpp` correctness gate and a `bench.cpp` latency/bandwidth/TCP
  comparison leg, with its own `Makefile` and `CMakeLists.txt`; the repository root gains
  `make roce-test` / `make roce-bench`, which forward to `tools/roce`. Gates measured: 10 GiB per direction
  byte-verified chunk by chunk, allreduce still completes after a rail is physically pulled and reconnects
  afterwards, ASAN clean; calibers and the gate that is *not* met (1 MiB is only 1.77x TCP) live in
  `e3/artifacts/roce-lib.md` (intranet notes tree, not in this repo).
- ADR-0018: dual-rail RoCE v2 + multirail transport trade-offs — two independent /31 links, TCP control
  plane on rail1, RDMA data plane, GID chosen by address, single-rail failover; **no bandwidth-aggregation
  claim** (measured 27.58 Gb/s dual vs 27.76 single).
- `docs/adoption.md`: adoption record for `agent-ready-repo-spec` **3.0.0** — target level L2, a landing point for every decision, non-adopted items with reasons, scheduled gaps, a platform-settings table (including "who can change"), and a review date. Covers `adoption/record` (formerly `R063`) and puts written reasons on the record for deviating from R005/R043/R061.
- E3-min offline pieces: `engine/backend/trace.py` (JSONL routing-trace protocol v0: validation/profile/hotness sidecar, ADR-0015 Annex A), `engine/backend/adapter.py` (runner contract: command composition only, never claims execution), `engine/cli/trace_stats.py`.
- `.tasks/TASK-001.md`: E3A real-trace capture task card (done_when/evidence/subcards 001a-c; status=blocked pending owner go).
- 7 more tests added: strict protocol validation, measured→unit-uid mapping, measured hotness flowing through plan/cache, adapter boundary discipline (read the count from `make engine-test`).
- `engine/cli/run_sim.py`: new `--trace-jsonl` — replaces the synthetic generator with a **measured
  router trace** (protocol v0): the trace is read once, replayed as (layer, expert) pairs and expanded
  through each file's own unit uids, so a quantisation A/B still varies only bytes-per-expert. Every row
  reports `trace_source=measured:<file>(decisions=…,expert_hits=…)`; without the flag the behaviour is unchanged.
- 2 more tests (count follows the `make engine-test` output): measured labelling plus "the same sequence
  drives every file", and a trace layer that does not exist in the checkpoint is rejected (rc=2, no silent no-op).
- 4 more tests (31 total): strict protocol validation, measured→unit-uid mapping, measured hotness flowing through plan/cache, adapter boundary discipline.
### Measured
- A real router trace for olMoE-1B-7B q4_k_m (45,855 decisions, 16 layers, ≥1,200 token positions per layer)
  passes strict `engine.backend.trace` validation and the `build_hotness` mapping (3,072 expert-unit weights,
  0 unknown layers/ids). Capture method, the three read-back traps and the open gaps live in
  `e3/artifacts/moe-trace.md` (intranet notes tree, not in the repo).
- Measured A/B on one trace, six budgets: at equal byte budget q2_k hits more (1 GiB 92.89% vs 79.20%);
  at equal resident byte share the two quantisations nearly coincide (0.25 GiB 57.11% vs 57.00%) — bit width
  does not change routing.
- Routing is close to uniform: top-1 share 3.4-5.8% and 54 of 64 experts are needed for 90% of accesses,
  so the "a few hot experts" assumption does not hold on olMoE.
- UD-IQ4_XS (`qwen4exp`) built from source on host-a and ran: 4 shards totalling **93,672,359,738 B** loaded,
  and two runs with identical args produced **byte-identical** text (sha256 `5f2c61ee…`); prompt 97.1 / 98.7 t/s
  and generation 25.1 / 25.2 t/s (`-n 16`, 512 context, single short run — **not** a steady-state number).
  Method and gaps (no golden reference) live in the intranet `e3/artifacts/udiq-runtime.md`.
- GSQ-RCO shard 6: absent on both machines and the model directory carries no provenance, while
  `SHA256SUMS` / `sizes.expected` / `verify.log` each contain only 5 entries — i.e. "self-check all OK" on an
  incomplete model. The split arithmetic (1042 vs 1043 declared tensors) does not close, so the runtime check
  was **not** started (missing data, not missing code).
### Added
- `engine/backend/trace.py::resolve_shards()` and shard-aware `build_hotness`: the first shard of a split
  checkpoint carries metadata only (0 tensors), so the single-file scan used to fail on a real model with
  `checkpoint ... has no expert units`. It now resolves every shard from `split.*`, checks that the shard
  tensor counts add up to `split.tensors.count` (ADR-0017 C2) and reports a missing shard as a missing shard.
  `--model` also accepts an explicit comma-separated shard list. Format trap recorded along the way:
  **file names are 1-based (`-00001-of-00004`) while `split.no` is 0-based**.
- 5 more tests (`SplitCheckpointHotness`: all shards resolved, explicit list, missing shard, tensor arithmetic
  mismatch, single-file checkpoint unchanged); **41 tests OK (skipped=4)** in total.
### Measured
- A second model's real trace: UD-IQ4_XS (`qwen4exp`, 48 layers x 512 experts) — **21,277 decisions over 48/48
  layers** (452 positions in layers 0-46, 33 in layer 47), 0 rows with a `top_k` mismatch, `build_hotness`
  produced **73,728** unit weights with no unknown layers and no out-of-range expert ids, and the split tensor
  arithmetic closed (1224 == declared 1224). Per-layer top-1 share **0.4%-0.9%**, 90% coverage needs
  **439-444 of 512** experts — same direction as olMoE ("a few hot experts" does not hold).
  Capture parameters and gaps (no repeat-run determinism, no quant A/B for this model) are in the intranet
  `e3/artifacts/moe-trace.md` section 9.
### Changed
- The `ROADMAP.md` status board is rewritten from measurements: E1b/E2's **measured half is recorded as complete** (a real router trace drives the A/B and every budget row carries `trace_source=measured:<file>`), E1b's "output unchanged token-for-token" is **explicitly recorded as unverified** (the evidence stops at expert-slab bytes: 3072 units, sha256 all equal), **E3-min gains its own section and is COMPLETE** (two real traces: 45,855 rows / 16 layers and 21,277 rows / 48 layers, strictly validated, three runs byte-identical), and E3 is recorded as a **negative result** with the eight-round versus-single-machine table (+21.64 / +20.98 / +22.13 / +20.07 / +19.74 / +19.96 / +20.14 / +19.72 %), the "only 11% of the gap is inside the collective" correction and the capacity table (53.692% / 2,439.2 MiB against 100% / 4,299.2 MiB). E3's machine side (`tools/runner/`, `tools/roce/`, ADR-0018) lives on the `feat/roce-transport` branch; this branch carries the trace/engine side only.
- `engine/README.md` gains measured tables, each with its methodology and source: two real router traces (both labelled with `trace_source`), the **measured A/B over six budgets** (1 GiB 79.20% → 92.89%, 2 GiB 98.42% → 98.99%, 4 GiB both 99.73% with zero evictions; at equal resident share 0.25 GiB 57.00% vs 57.11%), the quantization-line loader matrix (UD-IQ4_XS 4/4, UD-IQ3_XXS 4/4, GSQ-RCO 5/5 with the completeness arithmetic not closing), the runtime re-verification (UD-IQ4_XS loads **93,672,359,738 B** with two byte-identical runs; the GSQ-RCO negative control fails at rc=1 in 0.17 s; 247.57 GiB against a 124 GiB UMA), plus the "routing is near-uniform" negative result (olMoE top-1 3.4–5.8%, 90% coverage needs 54/64; qwen4exp 0.4–0.9%, 439–444/512). The quoted test count now defers to `make engine-test` (measured on this branch: **41 tests**, `skipped=4`).
- `engine/README.md`'s checkpoint section no longer points at an intranet path: it carries **fetch, verify and run instructions** (both olMoE checkpoints from `allenai/OLMoE-1B-7B-0924-GGUF`, Apache-2.0 — compare the size and then the sha256 before trusting a file; weights stay out of git). `README.md`/`README.en.md` get minimal edits only: stale entries now point at the measured tables, the ADR range reads 0001–0017, the two checkpoint env variables and the repro pointer are added, section structure untouched, both languages in sync.
### Fixed
- ADRs aligned with their measured/negative sections: ADR-0015 gains the second model (qwen4exp, 21,277 rows / 48 layers), the measured-A/B swap-in and the "routing is near-uniform" negative result; ADR-0016 gains the runtime measurement (UD-IQ4_XS 93,672,359,738 B, two byte-identical runs) and states the **GSQ-RCO has no runtime evidence** negative result (missing shard 6, and 247.57 GiB does not fit a 124 GiB UMA), which retires the phrase "all three quant lines run"; ADR-0017 gains the contract's two runtime checks (a missing shard is refused in 0.17 s, the executable form of C2; the gate itself was restated as the two-machine `-n 64` form).
- Stale pointers in `README.md`/`README.en.md`: the `engine/` line no longer says "E3-min offline pieces are in place / 27 unit tests" but records E3-min as **complete** and points at the measured tables; "the real runner lives in `.tasks/TASK-001.md` (blocked on owner instruction)" and "ADR 0001-0014" are brought up to date (TASK-001 closed, ADRs through 0017). Both languages in sync, section structure untouched.
- Line-by-line reconciliation (round 2): two tables in `engine/README.md` are marked **evidence missing** — the nine-row E0 table and the synthetic-trace E1 table, since `e3/` holds no log that produced them — and E1's stale pointer (the synthetic `sim-ab.md`, since replaced by the measured version) now names the file that actually records those figures; no number was deleted or invented. `ROADMAP.md`'s E0 `Evidence table` line says the same.
### Changed
- ADR-0015 (backend selection and trace extraction) drafted into the repo (status=proposed; finalized when TASK-001 starts); it moved to accepted the same day when TASK-001 closed, see the next entry and the 2026-12-01 addition under Fixed.
- ADR-0015 moved to **accepted**: Annex A is validated by 45,855 measured trace lines, plus two implementation
  constraints that are now part of the protocol (read back via the scheduler eval callback; `token_pos` must be
  mapped through `ubatch.output`).
- Added **ADR-0016** (base and quant lines: keep the llama.cpp fork + GGUF single stack; SGLang and AWQ not
  adopted) and **ADR-0017** (UD_IQ/GSQ-RCO contract C1-C7: per-tensor type/size is the only accounting unit,
  shard completeness is decided by `split.*` arithmetic, manifests cannot prove completeness); decision index
  updated.
### Added
- `AGENTS.md`: shared working rules for humans and agents (startup/close-out order, edit boundaries, irreversible-operation approval list, identity and attribution, security baseline, definition of done, handoff contract, gate location, meta-rules).
- Collaboration entry points: `.github/CODEOWNERS`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/{bug,feature}.yml` plus `config.yml`, `SECURITY.md`, `CONTRIBUTING.md` (R011 / R012 / R013 / R020 / R010); two entries added to the governance section of `docs/index.md`. The PR template carries the agent-participation line and a rollback section (R048 / R049).
- Root files: `.editorconfig` (utf-8 / LF / final newline / no trailing-whitespace trim in Markdown) and `.gitattributes` (`* text=auto eol=lf` plus binary detection), covering `R015` / `R016`. Blobs were already LF (114 files), so this declares the state without renormalising history.
- `NOTICE`: the Apache-2.0 copyright attribution (`Copyright (c) 2026 ArtomYuan`) — the LICENSE body is the license text and does not name the holder (`R027`); the licence pointers in both READMEs now point at it.
- `docs/HANDOFF.template.md`: field template for handoff snapshots (instances live in the intranet docs tree, never in the public repo).
- `tools/security/scan_identifiers.py` + `make security-scan`: hard pre-push gate (identifier and credential scan, placeholder namespace whitelisted, masked output).
- `tools/runner/comm_pair --mode staged` (plus `--bench-kib` and `--skip-compute`) and
  `e3/scripts/r2_gate.py staged`: the R3 foundation as a gate — accel matmul → explicit D2H straight into
  the CPU tensor the collective reads → the collective as a CPU graph node → explicit H2D straight out of
  that node's output → accel matmul, compared against **both** a single-machine CPU reference (the criterion)
  and a single-machine accel reference (which separates the iGPU's reduction order from the handoff), with
  p50/p99 per stage. Two-machine PASS on four shapes, worst relative error `2.35e-07` (criterion `1e-3`).
  `--bench-kib` adds the sub-MiB part of the single-op size curve (4 KiB–1 MiB, no cliff, 1 MiB = 429 µs =
  2.44 GB/s = 70 % of single-rail line rate).
- `e3/artifacts/r16-gates.md`: every number and its convention this round — the four-shape R3 foundation gate
  and its per-stage budget, the single-op size curve, **"one accel matmul per iteration makes the next
  collective 35 µs → 1.6 ms"** (skipping the matmul restores 35 µs; the mechanism is not separated and the
  three one-minute experiments that decide it are written down), the `--skip-compute` negative control
  (both ranks agree while the answer is wrong), R1/R2 re-verified for the fifth time, the same-day
  `calls=1` `COMM_STAT` spread of 349→105,954 µs (303×), the sixth read-only removable-disk inventory, and
  the new G12 evidence: the source-side `SHA256SUMS`/`sizes.expected` list **only five shards**, so the
  missing shard does not exist in the publisher's manifest at all.

### Fixed
- ADR status now matches their measured/negative sections: ADR-0015 moves from **proposed to accepted** (appendix A's protocol is exercised by 45,855 real trace rows) and gains the second model (qwen4exp, 21,277 rows / 48 layers), the measured-A/B swap-in and the "routing is near-uniform" negative result; ADR-0018 gains a closure section (status, what was measured, what came out negative) and states the **build-unification root cause and its fix**: the two `libggml-hip` files differed not because of the sources but because of the **C++ headers the compiler resolved** (one box had only `c++/15`, the other had 15 and 16 installed and clang picked `c++/16`), pinned by one flag, `-DCMAKE_HIP_FLAGS=--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15`. With it pinned, five libraries and 150 object files are byte-identical (`libggml-hip` is `7d3242a150366052`, 83,676,552 B on both ends) and the cross-machine GPU ids and logits are byte-identical too (`rel_max=0.000000e+00`).
- Stale pointers in `README.md`/`README.en.md`: the `engine/` line no longer says "E3-min offline pieces are in place" but records E3-min as **complete** and points at the measured tables; "the real runner lives in `.tasks/TASK-001.md` (blocked on owner instruction)" now points at `tools/runner/` (R1/R2 pass their gates, E3's two-machine speed gate did not) and keeps `engine/parallel/{tp,ep}` marked as absent. Both languages in sync, section structure untouched.
- **Round 36's `rel=2.949e-02` column was measured against the wrong reference (corrected in round 37)**: it
  was written up as "the v4/v8 re-association", but it is the comparison against the **CPU** reference. The gate
  script resolved `REF=/tmp/r36-ref-ngl$NGL.logits` before the `refcpu` branch forced `NGL=0`, so the CPU leg
  overwrote the GPU reference's file (that file holds `d808a816dde28f5f` today — round 37's CPU reference; the TP
  logits themselves are byte-identical across the two rounds, `ab41e8bf…`, so no computation changed, only the
  file it was compared against). Re-derived on one leg: `2.949e-02` vs the CPU reference (reproduced),
  **`1.871e-02`** vs the GPU reference, and `3.087e-02` between the two references with no TP involved at all —
  i.e. the TP construction costs less than the two backends differ. `e3/scripts/r37_tp_gate.sh` now resolves the
  reference path after the `MODE` case block and names the CPU reference `/tmp/r37-refcpu.logits`, so they can no
  longer overwrite each other. ADR-0018 addendum 34 §3.
- **v8's null pointer was the collective hook (round 36, fixed by one line in v11)**: all three
  candidates round 35 listed (a stale `nb[]` on `ggml_dup_tensor()`, the k1 fork's post-load hooks,
  the `size_data/size_done` bookkeeping) are **wrong**. What it was: the interrupted context's
  `rip=(nil)`, i.e. a **jump to address 0**, not a null data read; `STAGE model_load_ok` plus
  `MEMSTAT after_model_load` (VmRSS 372,496 kB) show the **model loaded fine** and the fault is inside
  `llama_init_from_model()` → `resolve_fused_ops()` → `graph_reserve(1,1,1,…)` →
  `model.build_graph()` → `build_moe_ffn` of **layer 0**. Cause: v8's
  `const bool tp_pre = g_tp_shard.axis == 2;` **dropped `g_tp.fn != nullptr`**, and the shard is
  configured before the load while the collective hook is only installed after
  `llama_init_from_model()` returns — so the reserve graph took the "half tensors are in place"
  branch and then executed `g_tp.fn(...)` on a null pointer (v4's condition always carried that
  check; v8's copy lost it). Fix: `axis == 2 && g_tp.world > 1 && g_tp.fn != nullptr`. A reserve
  graph only sizes buffers and never runs, and a load-time half satisfies
  `up->ne[1] == down->ne[0]`, so the whole-arithmetic path there is correct as well as safe.
  **Rule**: a load-time half may arm the graph's arithmetic, never the graph's transport. Two
  applier bugs were fixed on the way: `patch_v8_h()` left no marker in `llama.h` (a second `apply`
  died with "v8 memstat declaration matched 0 times"), and `auto * gf = model.build_graph(gparams);`
  occurs twice in `llama-context.cpp` (the milestone anchor now carries the two preceding
  statements). ADR-0018 addendum 33, `e3/artifacts/r36-gates.md` section 1.
- **R4 v6's routing mask read a strided view as a packed tensor** (round 32's `rel=1.052`,
  ids `b3bc34ea…`): `selected_experts` is a `ggml_view_4d()` whose rows are 256 B apart while it holds only 8
  ids per token, so v6's linear walk read another token's ids whenever `n_tokens > 1`; the prompt graph is the
  pass that fills the KV cache, which is why the whole generation was poisoned (both ranks wrong in the same
  way, each backend wrong in its own). Fix and evidence: `e3/artifacts/r33-gates.md` §4.
- Erratum on a round-19 reading: the census `slow_pct` is **not a comparable ratio**. Same shape, same
  binary, same day, the default tier measured **50.5% and 61.4%** against round 19's 44.6%; the difference is
  not code or parameters but how long the process spends away from the transport loop (round 17 measured
  5%-50%). R3 must therefore quote the test instant with every per-layer budget and may only compare the two
  ranks *within one run*. Round 19's 45 also contained one warm-up call (measured this round at 15-23 ms,
  exactly each leg's `max_us`); minus it the count is 44. See `e3/artifacts/r20-gates.md` sections 4 and 10
  and ADR-0018 Addendum 16 sections 2 and 4.
- `e3/scripts/r2_gate.py --expect-fail`: the negative-control switch inverted the numerics check but not the
  exit-code check, so a leg that failed on purpose reported `OVERALL FAIL` (`comm_pair` exits 1 when its
  numerics fail, while the gate still looked for `RUN_RC 0`). The negative branch now requires `RUN_RC 1` and
  real gates still require `RUN_RC 0`; re-verified with `--staged-extra=--skip-compute --expect-fail`:
  `EQUAL_WITHIN_FP16 FAIL` + `RUN_RC 1` + both ranks reporting `Z_FNV64 c8a6259ce7a13383` + `MAX_REL_ERR 1`
  -> `OVERALL PASS` (the third reproduction of ADR-0018 Addendum 8's trap).
- `tools/roce/rpc-multirail/`: striping is now **lossless on evidence**, not just "exit code 0" — 30 runs over
  390 connections, every run exit code 0 with 13/13 connections on both rails and zero error lines, and in every
  run the payload set handed to the transport is **byte-identical** to what the server received (1,480 payloads /
  20,770,907,980 B, digests equal on both ends); the run that really pulled a rail mid-payload also ends with exit
  code 0 and the same byte-identical set (296 payloads / 4,154,181,596 B). Striping stays opt-in — making it the
  default is a behaviour change for the owner.
- `tools/roce/rpc-multirail/`: the `timeout` 12 -> 10 A/B is a **negative result** — the time to notice a pulled
  rail was 4,138 / 4,190 / 4,246 / 4,362 ms regardless of the requested value, and reading the attribute back
  shows this driver reports 16 for both 10 and 12, so the retransmission budget does not come from it. Reverted to
  12 rather than keep a behaviour change with no gain; the read-back line stays as evidence.
- `tools/roce/rpc-multirail/`: **striping (`GGML_RPC_STRIPE`) works now** — the cause was a reorder window
  one frame too small: the old give-up bound was `rx_parked_n >= RDMA_RX_DEPTH - 1` (= 7), while one 80.60 MiB
  push (322 alternating chunks) needs exactly 8 (single-variable A/B: capacity 7 → 3/3 runs fail, 8 → 3/3
  pass; the round-6 line `seq=28, expected 13, 7 parked (giving up)` was a capacity limit, not a desync).
  Early frames are now copied into a heap staging block and the receive slot is posted back immediately
  (capacity 16 = 2× the measured requirement, costs heap instead of `RLIMIT_MEMLOCK`), completion errors on a
  non-primary rail only take that rail down (a real mid-push link drop used to abort with rc=134 after the
  sender had already failed over; now the run completes rc=0), and `ibv_get_async_event` is finally drained
  (it was never read, so a fatal QP event was invisible). Measured: striped 3/3 and unstriped 3/3, all runs
  13/13 dual rail with zero error lines; a rail dropped mid-push still exits 0 (wall 6.90 s vs 2.5 s normal,
  ~3.9 s of it spent discovering the dead rail). **Striping stays opt-in**, and "exits 0" is not "lossless":
  no byte-for-byte check was done.
- `tools/roce/rpc-multirail/`: **the second rail had never come up on the server side** — one rail registers
  6.55 MB, two need 13.1 MB, which exceeds the default 8 MiB `RLIMIT_MEMLOCK`, so the second `ibv_reg_mr`
  returned ENOMEM and `continue` swallowed the failure (leaving "no second rail found", which reads like the
  hardware has no second port). Recv slots drop from 24 to 8 (4.72 MB for both rails), and every resource
  failure now logs its errno and the process limit. Measured: 13/13 connections report `RDMA(2 rails)` on both
  ends afterwards.
- `tools/roce/rpc-multirail/`: the 24-byte rail-2 descriptor now travels over the TCP control socket instead of
  the freshly activated rail 0. Under RC a message that arrives before the peer's QP reaches RTS is dropped and
  only recovered by the ack-timeout retransmission (67 ms, doubling), costing 250–450 ms per connection.
  Measured: wall clock 7.4–10.0 s → 2.28–2.67 s, per-connection setup ~540 ms → ~20 ms.
- `tools/roce/rpc-multirail/`: the receiver reassembles by frame `seq` and holds early frames' slots as
  back-pressure. Two rails are two completion queues scanned in a fixed order, so arrival order is not send
  order; consuming in arrival order interleaves payloads (measured: an 8-byte response size read as
  128693673984).

### Changed
- `docs/index.md`: added a "how this repository is managed" section pointing at `AGENTS.md`, `docs/adoption.md`, `ARCHIVE.md` and `ROADMAP.md` — governance docs previously had no entry in the index.
- The test count in this `[Unreleased]` section is no longer hard-coded: E3-min added **7 tests**; read the total from `make engine-test` output (`release/no-stale-numbers`, formerly `R066`).
- The `ROADMAP.md` status board is rewritten from measurements: E1b/E2's **measured half is recorded as complete** (a real router trace drives the A/B, and every budget row carries `trace_source=measured:<file>`), while E1b's "output unchanged token-for-token" is **explicitly recorded as unverified** — this repository has no forward path of its own and the evidence stops at expert-slab bytes (3072 units, sha256 all equal); E3-min is **COMPLETE** (two real traces: 45,855 rows / 16 layers and 21,277 rows / 48 layers, strictly validated, three runs byte-identical); E3 is recorded as a **negative result** with the eight-round versus-single-machine table (+21.64 / +20.98 / +22.13 / +20.07 / +19.74 / +19.96 / +20.14 / +19.72 %); the E3 section gains the capacity table (53.692% / 2,439.2 MiB versus 100% / 4,299.2 MiB) and the arithmetic behind "53.692% is a floor" (composing the two load-time shard axes needs four ranks).
- `engine/README.md` gains measured tables, each with its methodology and source: two real router traces (olMoE 45,855 rows / 16 layers; qwen4exp 21,277 rows / 48 layers, both labelled with `trace_source`), the **measured A/B over six budgets** (1 GiB 79.20% → 92.89%, 2 GiB 98.42% → 98.99%, 4 GiB both 99.73% with zero evictions; at equal resident share 0.25 GiB 57.00% vs 57.11%), the quantization-line loader matrix (UD-IQ4_XS 4/4, UD-IQ3_XXS 4/4, GSQ-RCO 5/5 with the completeness arithmetic not closing), the runtime re-verification (UD-IQ4_XS loads **93,672,359,738 B** with two byte-identical runs; the GSQ-RCO negative control fails at rc=1 in 0.17 s; 247.57 GiB against a 124 GiB UMA), plus the "routing is near-uniform" negative result (olMoE top-1 3.4–5.8%, 90% coverage needs 54/64; qwen4exp 0.4–0.9%, 439–444/512). The quoted test count now defers to `make engine-test` (measured here: 34 tests, `skipped=4`; the old "27 tests" was stale).
- `engine/README.md`'s checkpoint section no longer points at an intranet path: it carries **fetch, verify and run instructions** (both olMoE checkpoints from `allenai/OLMoE-1B-7B-0924-GGUF`, Apache-2.0 — compare the size and then the sha256 before trusting a file; weights stay out of git). `README.md`/`README.en.md` get minimal edits only: stale entries now point at the measured tables, the two checkpoint env variables and the repro pointer are added, section structure untouched, both languages in sync.
- Stripe-by-default is **deployed**, not just changed in the source: both boxes replaced
  `ggml/src/ggml-rpc/transport.cpp` (`fd81e34c…` → `c70a62b2…`; the only difference is the `stripe`
  switch, 1 hunk, 5 lines out and 19 in) and rebuilt `libggml-rpc`, which comes out byte-identical on
  both (`03280c61…`). The byte gate then re-ran **on those binaries with no stripe variable set** (both
  boxes' `env | grep -E '^(GGML_RPC_|ROCE_)'` empty — checked, not assumed): 30 default legs + 5 legs
  with `GGML_RPC_NO_STRIPE=1` + 3 legs with a rail pulled mid-payload (`DETECT_MS` 4203/4261/4355) =
  **38/38 rc=0**, each leg 296 `SET_TENSOR` / 4,154,181,596 B + 17 `GET_TENSOR` / 3,420,672 B, both ends
  equal on every leg, and all 38 legs share one digest per direction (`e433d20f…` / `9a2b656b…`).
  Aggregating the first three legs by multiplicity reproduces round 9's published `9887db88…` /
  `53577457…` character for character, so the default build ships the same bytes the opt-in build did.
  That the default is really on is measured, not read: on one leg the HCA receive counters differ by
  551,098,206 / 550,992,972 (ratio 1.00), and with `NO_STRIPE=1` by 1,102,090,089 / 1,089 — the **totals
  are identical** (connection counts do not discriminate: both modes log `RDMA(2 rails)` thirteen times).
  Rollback is `GGML_RPC_NO_STRIPE=1` at runtime, or restoring the `transport.cpp.r8fd81` + `*.r8` backups
  and rebuilding. ADR-0018 Addendum 11.
- `e3/scripts/r2_gate.py` gained `--tag-prefix`: artifact names carry the prefix (a re-run no longer
  overwrites earlier evidence) while the `/tmp` pid/log tag keeps the plain name (no stale pid file left
  behind). That is exactly what this round needed: re-running the R1/R2 gates rewrites files like
  `graph-*.txt`, and overwriting them would drop the raw output a previous conclusion was checked against.
- Erratum (round 5/6 conclusion): "non-root on 395-A cannot register even 3 MiB per rail" should read
  "the **cumulative** locked-memory budget of 8 MiB can be eaten by rails × slots". It does not reproduce
  with plain MRs (two rails of 3 MiB, and even of 4 MiB, both succeed); what matches 8 MiB is round 6's
  24-slot case (13.1 MB), and only if that process was non-root (as root, 64 MiB of MRs succeeds here).
  Why that 3 MiB run failed is still unknown and recorded as such.
- `comm_pair`'s completion deadline default drops from 2 s to **100 ms** (`--poll-ms 2000` reproduces the old
  behaviour exactly, so historical data stays comparable); the `tools/roce` library keeps 2 s because it also
  serves one-off bench and bring-up paths where a slow peer is not a dead rail. Basis: the linear
  2 s/200 ms/50 ms → 2002/202/52 ms relation on the rail-pull gate, plus a no-toggle control at 20 000 calls with
  `retries=0` and p99 2.7 ms (100 ms keeps a 37× margin). At the new default `graph`
  (`Z_FNV64 1fcce799edeede7a`, rel `1.09441352e-07`), `alltoall` (`A2AV_VERIFY PASS`) and `survive`
  (`max_ms=103.046/103.089`, `retries=1`) all PASS. In that survive run `avg_ms` climbed monotonically from
  0.622 to 1.134 while `p50_us=480` and `p99_us=2873` did not move — the outlier rate rose, not the typical
  call, which is exactly why p50/p99 were added.
- The collective accounting's units are now stated and enlarged: every `COMM_STAT` is **in-callback wall clock**
  (includes the local copy, excludes graph scheduling); with a symmetric exchange, when the two ranks disagree the
  slow rank is **waiting**, so a per-layer volume has to be read from both ends. With p50/p99 and `COMM_ALL` in
  place, "is it slower after a rail was pulled" is answered by quantiles, not by a run average.
- ADR-0018 gains an eighth addendum (2026-11-30, round 12): (1) the three measured settings of `poll_slice_ns`
  (2 s / 200 ms / 50 ms → 2002 / 202 / 52 ms, slope 1, intercept ≈2 ms) and why shrinking it is not free (the
  failover path assumes both ranks fail together, so the lower bound has to be measured); (2) p50/p99 closes
  addendum 7's open question; (3) the **negative result** on `sched --pin-accel`: the layout is right
  (`n_splits=3`, `z=ROCm0`) and the values are wrong (the collective's own output `Y` is off by 1.0e7 relative;
  the graph's `Z` by 2.776e9 absolute), **both ranks wrong bit-identically** — cross-rank digest equality would
  have passed this, only the single-machine CPU reference catches it — and it is **22% faster** than the control,
  so R3 will not be built on `set_tensor_backend()` and goes the "explicit D2H/H2D + CPU graph" way instead.
- `GGML_RPC_STRIPE` semantics inverted: striping is now the **default**, turned off with
  `GGML_RPC_NO_STRIPE=1` (or `GGML_RPC_STRIPE=0`); `GGML_RPC_STRIPE=1` is still accepted and is a no-op. Basis is
  the two byte gates in addenda 4 and 5 (ADR-0018 addendum 6). **This changes the source, not the boxes**: both
  395s still run the previous default, and re-deploying means rebuilding both ends and re-running the byte gate.
- `tools/roce` has no striping switch and will not grow one: its collectives use a single rail because two rails
  measurably do not add bandwidth here (27.58 vs 27.76 Gb/s), so "striping on by default" is a no-op on that side —
  stated in ADR-0018 addendum 6 so nobody goes looking for a flag that does not exist.
- Transport criterion: `1 MB ≥ 2× TCP` replaced by **≥1.5× TCP and ≥85% of line rate**. The old one was out of
  reach: the HCA sits on a PCIe 3.0 x4 link (`LnkSta x4 (downgraded)`), measured 27.70–27.82 Gb/s is 88% of that
  slot's rate, and 1 MiB against TCP was 1.77×. Both halves must be reported together, otherwise a slow TCP leg can
  pass a slow RDMA leg.
- ADR-0018 gains a third addendum (2026-11-30, round 7): it retracts both "striping is broken" and "the RNR
  budget is the cause", records the real capacity bound (7 → 8), the per-rail degrade rule, the async-event
  drain and the link-drop measurement; `timeout` 14 → 12 and `min_rnr_timer` 1 → 14 are marked as safety
  margins, not as the fix.
- ADR-0018 gains a second addendum (2026-11-30, round 6): the memlock root cause, the TCP control plane, the
  `seq` reassembly, and a correction to the previous addendum's "both rails active on 9/9 connections on both
  machines" — that held for the client only. Striping is still marked unusable.
- ADR-0018 gains an "RPC wiring" addendum (2026-11-30): the `ib_port = 1` gap, the negotiated second rail that
  does not change the wire format, and "over three repeats RDMA wins only on `avg_sync`, 0.49 to 0.43 ms, with
  throughput equal to TCP" — a 3x difference seen in a single run earlier was retracted.
- `docs/INDEX.md`: added a "how this repository is managed" section pointing at `AGENTS.md`, `docs/adoption.md`, `ARCHIVE.md` and `ROADMAP.md` — governance docs previously had no entry in the index.
- The stale count in this very `[Unreleased]` section is corrected: E3-min added **7 tests (34 total)**, higher than previously recorded; the count now defers to `make engine-test` output (`release/no-stale-numbers`, formerly `R066`).
- `README.md` / `README.en.md`: three volatile counts now point at a **single source of truth** — the test count at `make engine-test` output, the ADR range at the `docs/decisions/README.md` index. Per `release/no-stale-numbers` (formerly `R066`): such counts stop being true after the next PR, so hard-coding them in outward-facing docs rots.
- ADR-0015 (backend selection and trace extraction) drafted into the repo (status=proposed; finalized when TASK-001 starts).
- `.gitignore`: 9 personal agent-configuration patterns appended (`.claude/settings.local*.json`, `CLAUDE.local.md`, `*.local.md`, `.dsh/*.local.*`, `.env`, `.env.*`, `.venv/`), per `layout/ignore-agent-personal` (formerly `R036`, must) — see PR #1.
- Notice: the rules mother repository moved to `ArtomYuan/agent-governance` (private); this repository's `AGENTS.md` is a derived instance, and mother changes propagate through its §9.
- CHANGELOG discipline takes effect: new entries go only into `[Unreleased]`; published sections are frozen (this entry is the first demonstration; v0.2.0-v0.4.0 sections were written directly under the old practice and are frozen from today).
- Commit identity rule: author = owner, committer = agent identity, agent participation recorded via an `Assisted-by:` trailer (not `Co-authored-by`).
- `AGENTS.md`: five sections added per `agent-ready-repo-spec` 3.1.0 — language conventions (§10), commands (§11), commit conventions (§12), protected boundaries (§13), untrusted inputs (§14), covering `R042` / `R031` / `R041` / `R032` / `R045`; the stale `docs/decisions/0014` reference in §3.4 is fixed (`R037`). Sections are appended only; existing numbering (§3.2 / §5.1 / §5.3 / §9) stays valid.
- Documentation ledger fixes: `docs/INDEX.md` → `docs/index.md` (case, `R022`); `[Unreleased]` no longer hard-codes the test count (`R066`); the `tools/` line in both READMEs now describes the directory instead of counting it (the old "39" included `security/scan_identifiers.py`); `docs/decisions/README.md` gains the 0015 row and `ARCHIVE.md` marks `v0.1-lab` as Superseded (`R068`).
- Commit identity switched to `KujiraAgent[bot] <357582985+KujiraAgent[bot]@users.noreply.github.com>`, with human attribution moved to a body trailer `Co-authored-by: ArtomYuan <8846758+ArtomYuan@users.noreply.github.com>`; `AGENTS.md` gains §15 and §4/§12 now point at it. The four 2026-11-12/13 commits made under a local identity are recorded as a deviation, not rewritten.
- `docs/adoption.md`: the adoption record is bumped to `specVersion` **3.1.0** (3.0.0 → 3.1.0 changed no rules; re-signed); every unmet `should` is now a written deviation (R005 / R060 / R044), the empty "scheduled gaps" table is replaced by a "landed this round" table, and the settings table gains the release row plus the "0 approvals = not enforced by the platform" note. The `docs/index.md` entry follows; **target level L2 is confirmed by @ArtomYuan on 2026-11-29**, with the L1/L3 trade-offs recorded in decision row 1. The **conformance statement** now sits at the top (3.1.0 / L2, pointing at the two deviations in "not adopted", void on any `specVersion` bump).
## [v0.4.0](https://github.com/ArtomYuan/strix-hybrid/compare/v0.3.0...v0.4.0) (2026-11-12)

`v0.3.0 → v0.4.0`: adds the expert cache, mmap slab reads and the A/B budget scan — new capability, backward compatible → **minor**.

### Added
- `engine/core/placement/cache.py`: LRU byte-budget expert cache with hit/miss/eviction/promotion counters and budget sweep (E1).
- `engine/loader/slabs.py`: mmap slab reader + placement-invariance assertion (E1a: identical sha256 for all 3072 expert units under tight and loose plans).
- `engine/cli/run_sim.py`: A/B budget sweeps between quantisations of the same model; every report row carries `trace_source` explicitly.
- 11 E1 tests (27 total); real olMoE branches via `ENGINE_GGUF_MOE` / `ENGINE_GGUF_MOE_ALT`.

### Measured
- Non-uniform experts inside a single real checkpoint: olMoE q4_k_m = Q4_K x2560 + Q6_K x512 (spread 1.458); q2_k = Q2_K x2048 + Q3_K x1024 (spread 1.310); E0 gate PASS on both files.
- At fixed budget, smaller expert bytes raise hit rate (synthetic traces, methodology labelled per row): zipf@0.25 GiB 57.04% -> 64.70% (resident units 195 -> 345); uniform@2 GiB 48.00% -> 64.46%; hotset@0.25 GiB 26.27% -> 42.75%. A working-set plateau appears at 2 GiB x zipf (79.87%).

### Changed
- ROADMAP: E1 split into E1a (COMPLETE) and E1b (token-for-token output invariance, delivered with the E3 backend gate); engine/README gaps rewritten (the GSQ-RCO recipe file is still absent; the phenomenon itself is now measured on real files).

## [v0.3.0](https://github.com/ArtomYuan/strix-hybrid/compare/v0.2.0...v0.3.0) (2026-11-10)

`v0.2.0 → v0.3.0`: adds the loader, placement planner and CLI (the E0 gate), backward compatible → **minor**.

### Added
- `engine/`: GGUF / GSQ-RCO per-tensor loading (`engine/loader/`), the placement planner (`engine/core/placement/`) and a CLI (`engine/cli/scan_gguf.py`).
- The E0 gate `gate()`: tensor count matches the header, offsets honour `general.alignment`, spans neither overlap nor run past the file, the file ends inside the alignment slack, and `Σ model bytes == Σ observed spans`; on the placement side `Σ assigned == Σ tensors`.
- 16 unit tests on a synthetic checkpoint: 6 quant types, two expert groups with different types and sizes (688 128 B vs 1 114 112 B per expert), including an assertion that at a fixed budget the smaller experts are cached first (the mechanism of ADR 0010 + 0012).
- `make engine-test / engine-gate / engine-plan`.

### Changed
- ROADMAP: E0 marked COMPLETE with the real-file gate results and the honest gap (no GSQ-RCO checkpoint on the intranet yet).

### Fixed
- Tensor-less GGUF files (llama.cpp's `ggml-vocab-*.gguf`) are no longer reported as truncated: such a file has no data section and is not padded.

### Measured
- Unit tests OK on py3.12 and py3.14 (two machines); 6 real GGUF files all GATE PASS; a ROCmFPX checkpoint (custom tensor type id 101) is refused with an ADR 0011 pointer, as designed.

## [v0.2.0](https://github.com/ArtomYuan/strix-hybrid/compare/engine-base-2026-11...v0.2.0) (2026-11-10)

`engine-base-2026-11 → v0.2.0`: first public release (repo repositioned as a standalone scheduling engine); no prior version to compare against → baseline **minor**.

### Added
- `ARCHIVE.md`: where the experiment record went, the anchor cross-reference table, what the rewrite and the redaction did, and the notice that stale clones must be re-cloned.
- ADR 0009-0014: NPU off the v1 critical path, GSQ-RCO as a scheduling signal, dropping ROCmFPX, zero-communication EP sharding across two machines, not bolting multi-machine onto Strata, and the repository governance itself.
- `README.en.md` and `CHANGELOG.en.md` (public repositories carry both language versions).

### Changed
- Repository repositioned from lab record library to standalone scheduling engine over a replaceable compute backend; README and ROADMAP rewritten around that.
- Experiment data removed from **all history**: commits 174 → 106, tracked files 358 → 68, pack 2.51 MiB → 444 KiB.
- Every blob and commit message in history redacted (internal addresses, host names, account and home directory), in the same `git filter-repo` pass as the split.

### Removed
- `bench/` (279 files: 210 evidence, 43 npu, golden, scripts), `docs/devlog/` (25), `docs/bench/` (9), the redaction mapping table `docs/REDACTION.md`, and the root ELF artifact `sx-info` — all moved to the private archive `ArtomYuan/strix-hybrid-experiments`.
- Tag `v0.1-lab` (the old lab anchor) deleted from this repository; the archive repository keeps it intact.

### Breaking Changes
- **History was rewritten.** Delete every old clone and re-clone; do not `git pull` (a pull would merge the unredacted old history back).
- Old anchors `v0.1-lab → 320e462` and final commit `ba68a44` are no longer reachable here; see `ARCHIVE.md` for the mapping and how to fetch them.
- New anchors: `engine-base-2026-11` (head of the rewritten history) and `v0.2.0` (this repositioning).

## v0.1.0-lab (2026-10-30)

- Closing state of the 2026-10 experiment: 2.80 s end to end, first token 444, byte-identical 28-layer md5, 58 offline selftests.
- The as-was snapshot and the round-by-round process live on the archive branch `snapshot-2026-10` (174 commits, unredacted) and tag `v0.1-lab`.
- This version lost its in-repository SHA during the v0.2.0 history rewrite; retrieval path is documented in `ARCHIVE.md`.
