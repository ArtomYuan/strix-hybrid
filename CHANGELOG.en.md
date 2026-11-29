[简体中文](CHANGELOG.md) | [English](CHANGELOG.en.md)

# Change Log

## [Unreleased]
- Visibility: restored to **public** by owner instruction on 2026-11-29; before the change an identifier scan (106 working-tree files plus full history: 312 blobs / 117 commits / commit messages, 0 hits) and a stale-object probe (`ba68a44`, `320e462`, `1f4c81b` all 422) were run. A `protect-master` ruleset went live the same day: pull request required, 0 approvals, squash only, no force-push, no branch deletion, linear history, empty `bypass_actors` — **direct pushes to `master` are closed**.
- Visibility: by owner instruction (`PATCH private`, 2026-11-13), strix-hybrid moved from public to **private**; anonymous homepage/raw/codeload measured 404 and anonymous clone 401, while owner refs and tags are intact. Publication discipline is unchanged; becoming public again requires a separate explicit instruction.

### Added
- `docs/adoption.md`: adoption record for `agent-ready-repo-spec` **3.0.0** — target level L2, a landing point for every decision, non-adopted items with reasons, scheduled gaps, a platform-settings table (including "who can change"), and a review date. Covers `adoption/record` (formerly `R063`) and puts written reasons on the record for deviating from R005/R043/R061.
- E3-min offline pieces: `engine/backend/trace.py` (JSONL routing-trace protocol v0: validation/profile/hotness sidecar, ADR-0015 Annex A), `engine/backend/adapter.py` (runner contract: command composition only, never claims execution), `engine/cli/trace_stats.py`.
- `.tasks/TASK-001.md`: E3A real-trace capture task card (done_when/evidence/subcards 001a-c; status=blocked pending owner go).
- 7 more tests added: strict protocol validation, measured→unit-uid mapping, measured hotness flowing through plan/cache, adapter boundary discipline (read the count from `make engine-test`).
- `AGENTS.md`: shared working rules for humans and agents (startup/close-out order, edit boundaries, irreversible-operation approval list, identity and attribution, security baseline, definition of done, handoff contract, gate location, meta-rules).
- Collaboration entry points: `.github/CODEOWNERS`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/ISSUE_TEMPLATE/{bug,feature}.yml` plus `config.yml`, `SECURITY.md`, `CONTRIBUTING.md` (R011 / R012 / R013 / R020 / R010); two entries added to the governance section of `docs/index.md`. The PR template carries the agent-participation line and a rollback section (R048 / R049).
- Root files: `.editorconfig` (utf-8 / LF / final newline / no trailing-whitespace trim in Markdown) and `.gitattributes` (`* text=auto eol=lf` plus binary detection), covering `R015` / `R016`. Blobs were already LF (114 files), so this declares the state without renormalising history.
- `NOTICE`: the Apache-2.0 copyright attribution (`Copyright (c) 2026 ArtomYuan`) — the LICENSE body is the license text and does not name the holder (`R027`); the licence pointers in both READMEs now point at it.
- `docs/HANDOFF.template.md`: field template for handoff snapshots (instances live in the intranet docs tree, never in the public repo).
- `tools/security/scan_identifiers.py` + `make security-scan`: hard pre-push gate (identifier and credential scan, placeholder namespace whitelisted, masked output).

### Changed
- `docs/index.md`: added a "how this repository is managed" section pointing at `AGENTS.md`, `docs/adoption.md`, `ARCHIVE.md` and `ROADMAP.md` — governance docs previously had no entry in the index.
- The test count in this `[Unreleased]` section is no longer hard-coded: E3-min added **7 tests**; read the total from `make engine-test` output (`release/no-stale-numbers`, formerly `R066`).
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
