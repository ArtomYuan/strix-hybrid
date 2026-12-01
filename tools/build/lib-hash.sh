#!/usr/bin/env bash
# Print sha256 + size of every artifact that must match across machines.
#
# Usage: lib-hash.sh [LIBDIR]        (default: $HOME/src/llama-k1/build-k1/bin)
# Output is stable and machine-diffable on purpose: `make lib-check` compares it.
set -u
LIBDIR=${1:-${LLAMA_LIBDIR:-$HOME/src/llama-k1/build-k1/bin}}
fail=0
for base in libggml-hip libggml-cpu libggml-base libggml libllama; do
    f=$(ls -1 "$LIBDIR/$base".so* 2>/dev/null | head -1)
    if [ -z "${f:-}" ]; then printf "%-14s MISSING\n" "$base"; fail=1; continue; fi
    printf "%-14s %-16s %10d\n" "$base" "$(sha256sum "$f" | cut -c1-16)" "$(stat -c%s "$f")"
done
for exe in runner comm_pair; do
    f=$(ls -1 "${2:-$HOME/e3/roce-work/tools/runner}/$exe" 2>/dev/null | head -1)
    if [ -n "${f:-}" ]; then printf "%-14s %-16s %10d\n" "$exe" "$(sha256sum "$f" | cut -c1-16)" "$(stat -c%s "$f")"; fi
done
exit $fail
