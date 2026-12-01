# Building the accelerator base (and why the two ends must match)

This engine delegates kernels to a local llama.cpp fork; every two-machine number in this
repository was measured against the artifacts described here.

## The pin

```bash
cmake -S "$HOME/src/llama-k1" -B "$HOME/src/llama-k1/build-k1" \
      -DGGML_HIP=ON -DGGML_RPC=ON -DAMDGPU_TARGETS=gfx1151 \
      -DCMAKE_HIP_FLAGS="--gcc-install-dir=/usr/lib/gcc/x86_64-linux-gnu/15" \
      -DCMAKE_BUILD_TYPE=Release
cmake --build "$HOME/src/llama-k1/build-k1" -j32
```

`tools/build/toolchain.mk` holds the same values for Makefile use.  The single flag is not
cosmetic: `clang` resolves the C++ standard-library headers from the first GCC installation
it finds, and a machine that also carries gcc-16 will pick `c++/16`.

## What went wrong without it

Two 395 boxes built the same source, the same clang (`AMD clang 24.0.0git bdc35841`), the
same flags -- yet `libggml-hip.so` differed by 248 bytes:

| section | box A | box B | note |
|:--|--:|--:|:--|
| `.text` | 13,156,196 | 13,156,084 | host-side C++ inlining |
| `.eh_frame` | 728,220 | 728,212 | follows the code |
| `.gcc_except_table` | 130,440 | 130,424 | follows the code |
| `.got.plt`, `.dynamic` | -- | -- | shifted addresses |
| **`.hipFatBinSegment`** | 3,384 | 3,384 | **identical: `0ff7160f`** |

So the GPU kernels were the same file all along; only host wrappers and unwind tables (and
therefore relocations) differed.  Plugging the flag in made the two builds byte-identical
(`libggml-hip 7d3242a1`, 150/150 objects equal), and a cross-machine greedy run then
produced identical ids, text and logits (`rel_max = 0`).

## Verifying a pairing

```bash
make lib-hash                          # one machine
make lib-check A_HOST=<host-a> B_HOST=<host-b>   # both, exit 0 = identical
```

`lib-check` needs password-less ssh (`LIB_CHECK_SSH`, `LIB_CHECK_USER`); it never embeds a
credential.  **Rule: a cross-machine GPU result is only comparable when `lib-check` passes**,
and every report should say which tree the artifacts came from.
