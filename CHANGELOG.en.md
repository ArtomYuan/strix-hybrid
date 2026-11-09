[简体中文](CHANGELOG.md) | [English](CHANGELOG.en.md)

# Change Log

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
