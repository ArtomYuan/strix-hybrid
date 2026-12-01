[简体中文](README.md) | [English](README.en.md)

# strix-hybrid — a standalone scheduling engine over a swappable compute backend

**Positioning (since 2026-11-10)**: a standalone **inference engine repository**. We write the scheduling,
the communication and the quantization-aware loading ourselves; the compute backend is replaceable
(the first version reuses ggml / llama.cpp kernels and backends). We are not writing kernels from scratch,
and we are not patching one existing codebase into shape.

Until 2026-11-10 this repository was a lab record of the 2026-10 experiment (a hand-written NPU+GPU
heterogeneous engine on AMD Strix Halo / Ryzen AI MAX+ 395). Every experiment document, raw log and
measurement script has been moved out to a private archive repository; what stays here is the engine
and the reasoning behind its design: see **[ARCHIVE.md](ARCHIVE.md)**.

## The three core modules

| Module | Responsibility |
|:--|:--|
| **Placement Engine** | Decides VRAM / RAM / SSD residency per expert and per tensor, driven by quantization type, byte size and hotness |
| **Hybrid Parallel Scheduler** | MLA/attention runs TP=2 across machines with AllReduce; MoE experts run EP, checking the local expert cache first and only then going All-to-All |
| **GSQ-RCO-Aware Loader** | Parses the GGUF quantization type tensor by tensor and feeds type plus size into the Placement Engine |

## Boundaries — measured, not preferred

- **The NPU stays off the v1 critical path.** Same machine, GPU prefill is 18x faster than the NPU path (3646 vs 198 tok/s). [ADR 0009](docs/decisions/0009-npu-off-v1-critical-path.md).
- **GSQ-RCO's non-uniform quantization is a scheduling input**, not a format the loader merely has to tolerate. [ADR 0010](docs/decisions/0010-gsq-rco-as-scheduling-signal.md).
- **ROCmFPX is dropped.** A two-machine setup multiplies format lock-in and maintenance risk; GSQ-RCO-GGUF is standard GGUF and compatible by construction. [ADR 0011](docs/decisions/0011-drop-rocmfpx.md).
- **EP across two boxes starts as zero-communication expert sharding with local-first routing**, not fully dynamic fine-grained EP. [ADR 0012](docs/decisions/0012-two-box-ep-zero-comm-sharding.md).
- **No multi-machine support bolted onto Strata.** Its design centre is intra-machine tiering; cross-machine work is a non-goal. [ADR 0013](docs/decisions/0013-not-on-strata.md).

Headline measurements, with their methodology attached, live in the table in [ARCHIVE.md](ARCHIVE.md);
the raw logs and the round-by-round process live in the archive repository.

## What is in the tree today

```text
src/ include/         engine skeleton left over from the 2026-10 lab (.sx container loader, KV cache, NPU backend interface)
tools/                lab-era tools (engine subprocess, selftest, pack/convert scripts) plus `security/scan_identifiers.py` (pre-push identifier scan), built for the 395 (HIP gfx1151 + XRT)
Makefile              builds the skeleton above; the general GPU path comes from the ggml adapter layer, not from here
engine/               E0+E1+E2+E3-min landed and measured: loading, placement, LRU cache metering, byte invariance, real router traces (45,855 rows / 16 layers and 21,277 rows / 48 layers) + CLIs + unit tests (read the count from `make engine-test`); measured tables in engine/README.md
docs/decisions/       ADRs: architecture decisions and the evidence behind them (index in docs/decisions/README.md; 0009-0014 are the v1 readings)
docs/LESSONS.md       lab conclusions, measurement methodology, and the routes that were disproven
ARCHIVE.md            where the experiment record went, the anchor cross-reference table, what the rewrite and redaction did
ROADMAP.md            engine phases E0-E4, each ending in a measurable gate
```

`engine/loader`, `engine/core/placement` (plan+cache), `engine/cli`, `engine/tests` and `engine/backend/{trace,adapter}` (the consumer side of [ADR 0015](docs/decisions/0015-e3min-backend-trace.md)) **are landed**;
`engine/parallel/{tp,ep}` do not exist yet and the machine side of TP/EP lives in `tools/runner/` (R1/R2 pass their gates; E3's two-machine speed gate did not) — phases and gates are in
[ROADMAP.md](ROADMAP.md).

```bash
make engine-test                             # standard library only; read the pass count from the output
python3 -m engine.cli.scan_gguf model.gguf --vram 24 --ram 96 --json plan.json
# the A/B sweep and the real-trace path need two checkpoints:
#   ENGINE_GGUF_MOE=q4_k_m ENGINE_GGUF_MOE_ALT=q2_k
#   weights stay out of git; the fetch-and-verify commands are in engine/README.md (section "真件资产")
```

## One thing to do before you push

Per this group's conventions, credentials, internal network topology and local docs/skills never enter any
GitHub repository (private ones included). A local pre-push hook runs an incremental gitleaks scan
(`gitleaks-check.sh -full` covers the whole history). The history here has already been redacted once,
but **redaction protects history only** — new commits still get scanned, and internal addresses must not
find their way back in.

Release history is in [CHANGELOG.md](CHANGELOG.md). Licence in [LICENSE](LICENSE) (Apache-2.0); the copyright holder is named in [NOTICE](NOTICE).

**Working rules**: [AGENTS.md](AGENTS.md) at the repository root (shared boundaries for humans and agents; includes the irreversible-operation approval list and the `make security-scan` hard gate). The handoff snapshot template is in [docs/HANDOFF.template.md](docs/HANDOFF.template.md).
