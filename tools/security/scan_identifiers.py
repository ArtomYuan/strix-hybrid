#!/usr/bin/env python3
"""scan_identifiers — the hard hygiene gate for this repository (AGENTS.md §5.1/§5.3).

Scans every tracked text file (plus untracked-but-added files, so it works as a
pre-push gate) for content that must never enter a public repository:

  credentials          tokens, keys, password literals
  internal-network     lab LAN addresses (192.168/10.x private-of-interest, 172.16-31)
  internal-hostnames   machine names used in the lab record
  internal-paths       home directories of the internal account, ssh user@ prefixes
  personal-identity    account name outside the redacted placeholder space

The approved REDACTED placeholder space (AGENTS.md §5.2) is whitelisted:
10.0.0.*, host-a/host-b/host-as, /home/user, user@.

Output is masked: matches are reported as pattern/line/short-mask only — the
scanner itself never echoes a secret fragment.

Usage:
  python3 tools/security/scan_identifiers.py            # tracked tree
  python3 tools/security/scan_identifiers.py --staged   # tracked + staged-new
Exit code: 0 clean, 1 hits (push must stop), 2 usage/environment error.

Self-exclusion: this file contains pattern literals; it is excluded by default.
Per-line opt-out: a line ending with `# scan-allow: <pattern>` is skipped for
that pattern name (use sparingly; e.g. tests asserting pattern behaviour).
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys

GIT = os.environ.get("GIT", "git")
SELF = "tools/security/scan_identifiers.py"  # git prints slash paths; keep slashes on Windows too

PATTERNS = [
    ("credential", re.compile(
        rb"ghp_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,}|hf_[A-Za-z0-9]{30,}"
        rb"|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{30,}"
        rb"|glpat-[A-Za-z0-9_-]{20}|xox[baprs]-[A-Za-z0-9-]{10,}"
        rb"|BEGIN [A-Z ]*PRIVATE KEY|ssh-ed25519 AAAA[A-Za-z0-9/+=]{20,}"
        rb"|ssh-rsa AAAA[A-Za-z0-9/+=]{40,}")),
    ("password-literal", re.compile(
        rb"(?i)(password|passwd|pwd|secret)\s*[:=]\s*[^\s,;\"']{6,}")),
    ("url-credentials", re.compile(rb"(?i)[a-z]+://[^/\s:@]+:[^/\s:@]{4,}@")),
    ("internal-lan", re.compile(
        rb"\b192\.168\.\d{1,3}\.\d{1,3}\b|\b172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}\b")),
    # 10.0.0.* is deliberately NOT flagged: it is this repository's approved
    # redaction placeholder space (AGENTS.md §5.2). 192.168.* and 172.16-31.*
    # were the real lab space.
    ("internal-hostname", re.compile(rb"\b(?:am395[a-z0-9-]*|agent-server)\b")),
    ("internal-path", re.compile(rb"/home/(?!user\b)[a-z0-9_.-]+|/root/")),
    # the internal unix account name (distinct from the public pen name ArtomYuan
    # and from the author email artom_yuan@hotmail.com, both intentionally public).
    ("internal-user", re.compile(rb"(?<![\w-])artom(?![_\w])")),
]

ALLOW = re.compile(r"# scan-allow: ([a-z-]+)")


def tracked_files(staged: bool):
    out = subprocess.run([GIT, "ls-files", "-z"], capture_output=True, check=True).stdout
    files = [f.decode("utf-8", "surrogateescape") for f in out.split(b"\0") if f]
    if staged:
        try:
            out2 = subprocess.run([GIT, "diff", "--cached", "--name-only", "-z", "--diff-filter=A"],
                                  capture_output=True, check=True).stdout
            for f in out2.split(b"\0"):
                if f:
                    p = f.decode("utf-8", "surrogateescape")
                    if p not in files:
                        files.append(p)
        except subprocess.CalledProcessError:
            pass
    return files


def looks_binary(b: bytes) -> bool:
    head = b[:8192]
    return b"\0" in head


def mask(m: bytes) -> str:
    s = m.decode("utf-8", "replace")
    if len(s) <= 8:
        return s[:3] + "…"
    return s[:4] + "…" + s[-2:]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="scan_identifiers")
    ap.add_argument("--staged", action="store_true", help="also scan newly staged files")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args(argv)
    try:
        files = tracked_files(a.staged)
    except (subprocess.CalledProcessError, FileNotFoundError):
        print("scan_identifiers: git not available in this environment", file=sys.stderr)
        return 2

    hits = 0
    for path in files:
        if path == SELF:
            continue
        try:
            raw = open(path, "rb").read()
        except OSError:
            continue
        if looks_binary(raw):
            continue
        for line_no, line in enumerate(raw.splitlines(), 1):
            allows = set(ALLOW.findall(line.decode("utf-8", "replace")))
            for name, pat in PATTERNS:
                if name in allows:
                    continue
                m = pat.search(line)
                if not m:
                    continue
                g = m.group()
                if name == "internal-path" and g == b"/home/user":
                    continue
                hits += 1
                print("HIT %-16s %s:%d  %s" % (name, path, line_no, mask(g)))
    if hits:
        print("scan_identifiers: %d hit(s) — push blocked (AGENTS.md §5.3)" % hits, file=sys.stderr)
        return 1
    if not a.quiet:
        print("scan_identifiers: PASS (%d files scanned)" % len(files))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
