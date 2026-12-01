#!/usr/bin/env bash
# Verify that both machines run byte-identical accelerator-side artifacts.
#
# Usage: lib-check.sh HOST_A HOST_B [LIBDIR]
#   LIB_CHECK_SSH  ssh command prefix (default: ssh; use key auth, never inline a password)
#   LIB_CHECK_USER remote user (default: current local user)
#
# Exit 0 only when the two listings are identical.  A cross-machine GPU number is only
# comparable when this passes: see docs/build.md.
set -u
A=${1:?usage: lib-check.sh HOST_A HOST_B [LIBDIR]}
B=${2:?usage: lib-check.sh HOST_A HOST_B [LIBDIR]}
LIBDIR=${3:-$HOME/src/llama-k1/build-k1/bin}
SSH=${LIB_CHECK_SSH:-ssh}
RUSER=${LIB_CHECK_USER:-$(id -un)}
SELF=$(cd "$(dirname "$0")" && pwd)/lib-hash.sh

ha=$($SSH "$RUSER@$A" bash -s -- "$LIBDIR" < "$SELF")
hb=$($SSH "$RUSER@$B" bash -s -- "$LIBDIR" < "$SELF")
if [ "$ha" = "$hb" ]; then
    echo "LIB_CHECK PASS"
    echo "$ha"
    exit 0
fi
echo "LIB_CHECK FAIL"
diff <(echo "$ha") <(echo "$hb") || true
exit 1
