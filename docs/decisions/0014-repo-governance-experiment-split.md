# 0014 — Experiment record split out; history rewritten and redacted

**Date:** 2026-11-10
**Status:** accepted

## Context

Until 2026-11-10 this repository was a **public** lab record: 174 commits, 358 tracked files, of which 288
were experiment material (`bench/evidence` 210 files / 3.50 MB of raw logs, `bench/npu` 43 including xclbin
and MLIR artifacts, `docs/devlog` 25, `docs/bench` 9). An inventory of history found internal-environment
identifiers in plain text: LAN addresses of three lab machines in 162 places across 14 files, two internal
host names in 958 places across 72 files, a home-directory path and an SSH user name in 338 places across
61 files, plus 13 561 path occurrences inside three `runs.tar.gz` archives that nobody had inspected. A
redaction plan had been written into `docs/REDACTION.md` and marked **not executed**. Credential scanning
found no token, key or password anywhere in history.

## Options

1. `git rm` the experiment directories in a new commit.
2. Move the experiment material to a branch and leave history alone.
3. Rewrite history once: split the experiment material into a separate private repository and redact every
   remaining blob, message and path in the same pass.

## Decision

**Option 3.** A single `git filter-repo` pass produced two derived repositories:

```text
public  strix-hybrid                106 commits, 68 files, 444 KiB pack, redacted everywhere
private strix-hybrid-experiments    master  = experiment paths only, rewritten history (155 commits, 290 files)
                                    snapshot-2026-10 = the 174-commit as-was history, untouched and unredacted
                                    tags v0.1-lab (as-was anchor) and experiment-2026-10 (full snapshot)
```

Redaction and path removal happened in the **same** rewrite, so only one set of new SHAs exists. The
redaction mapping table itself (`docs/REDACTION.md`) was removed from the public repository — publishing it
would decrypt the redaction. A root-level ELF build artifact (`sx-info`) was dropped from the public tree
and kept in the archive.

Before any of it: `git bundle --all` taken from the mirror, verified, and copied to a second physical
machine, so the pre-rewrite state is recoverable independently of GitHub.

## Evidence

- Post-rewrite scan of all 237 blobs, 106 commit messages and all path names in the public repository:
  **0** hits for the internal addresses, host names, home path and user name; credential patterns still 0.
- `git rm` (option 1) leaves the objects in history: a fresh clone still downloads them.
- A branch (option 2) is not an archive policy: default clones skip it but the objects stay in the network,
  and refs that point at unredacted history keep those commits reachable through the web UI.
- Deleting the old `v0.1-lab` tag from the public repository was mandatory for the same reason: without it,
  no ref here reaches the old chain any more.

## Consequences

- Every clone made before 2026-11-10 must be deleted and re-cloned; `git pull` would merge the unredacted
  history straight back into a public repository. This is the operational rule with the highest chance of
  being broken by accident.
- Anchors moved: the old `v0.1-lab → 320e462` and `ba68a44` exist only in the archive repository and in the
  bundle copies. `ARCHIVE.md` carries the cross-reference table.
- GitHub keeps recently-unreachable commits readable by SHA for a while after a force-push. That window is
  documented in `ARCHIVE.md`; immediate removal would need a GitHub Support request listing the old SHAs.
- Future experiment material goes to the archive repository or to local `docs/` on the intranet, never into
  this repository — this matches the standing rule that credentials and internal documents do not enter any
  GitHub repository, private ones included, and it is an explicit recorded exception that **unredacted
  evidence** lives in a private GitHub repository rather than only on the intranet.
- New commits still get the local pre-push gitleaks scan; redaction protects history, not tomorrow's commits.

## Revisit trigger

Any need to make the archive repository public (then its history must be redacted in its own right, with
the mapping table applied in reverse and verified), or a decision that even private GitHub must not hold
unredacted evidence (then the archive moves to intranet storage and the GitHub archive becomes pointers plus
release assets only).
