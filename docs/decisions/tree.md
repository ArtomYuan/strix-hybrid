# Decision tree — stateful branch map

This is the current state of every fork. ADRs explain **why**; this file records **where each branch stands now**.

## State legend

| State | Meaning |
|:--|:--|
| `passed` | The branch produced the required evidence |
| `failed` | The branch was tested and cannot proceed |
| `blocked` | The branch is reachable but currently stuck on a concrete error |
| `untested` | The branch is selected but no evidence yet |
| `rejected` | Deliberately not pursued |
| `superseded` | Replaced by another decision |

## Tree

```text
G0  Strix Halo-native engine: own format, one load, NPU + GPU
│
├─ D1  One request: NPU prefill + GPU decode?
│      state: superseded
│      reason: NPU prefill ~29% of GPU; single-request latency worse
│      replaced by: D2 (NPU as second prefill pool)
│
├─ D2  NPU as second prefill pool?
│      state: passed (design)
│      evidence: P0 GEMM; Llama-1B NPU/GPU; PD ratio reasoning
│      next: implement scheduler after G2
│
├─ D3  XRT 2.25.37 + IRON xclbin?
│      state: failed
│      evidence: kernel status 8
│
├─ D4  XRT 2.25.37 + IRON full ELF?
│      state: failed
│      evidence: xrt::ext::kernel(ctx, "main") segfaults
│
├─ D5  XRT 2.27.0 upstream?
│      state: failed
│      evidence: 0 devices; AMD amdxdna plugin is not upstream
│
├─ D6  XRT 2.21.75 userspace + current kernel?
│      state: failed
│      evidence: 0 devices; userspace/driver ABI mismatch
│
├─ D7  Direct amdxdna DRM: GET_INFO + CREATE_BO?
│      state: passed
│      evidence: firmware 1.1.2 build 65; BO handle/xdna address
│
├─ D8  Direct amdxdna DRM: CREATE_HWCTX?
│      state: blocked
│      evidence: aie2_map_host_buf -> firmware status 0x4000003
│      next test: heap DMA/UVA state vs XRT first-open heap
│
├─ D9  XRT hwctx/BO + own EXEC_CMD (Stage B)
│      state: untested
│      entry: XRT 2.25.37
│      gate: G1 one AIE kernel executes
│
├─ D10 Direct DRM only (Stage A)
│      state: pending
│      entry: D9 G1 passes
│      gate: G3 no libxrt_coreutil
│
├─ D11 Vitis AI / ONNX as engine backend
│      state: rejected
│      reason: operator coverage not controllable; reference only
│
└─ D12 Pin XRT 2.21 + old kernel
       state: rejected
       reason: system-wide kernel downgrade; conflicts with GPU stack
```

## Branch table

| ID | Question | State | Evidence | Next / exit |
|:--|:--|:--|:--|:--|
| G0 | Build a Strix Halo engine with own format and one load? | active | `.sx` v1; Qwen3-1.7B 2.04 GB; GPU layer-0 pass | G1 |
| D1 | Route every request through NPU prefill? | superseded | NPU 2125 vs GPU 7327 tok/s | replaced by D2 |
| D2 | NPU as second prefill pool? | passed (design) | P0 GEMM; PD analysis | scheduler after G2 |
| D3 | XRT 2.25 + xclbin? | failed | `status 8` | close |
| D4 | XRT 2.25 + full ELF? | failed | segfault in `ext::kernel` | close |
| D5 | XRT 2.27 upstream? | failed | 0 devices | close |
| D6 | XRT 2.21 userspace? | failed | 0 devices | close |
| D7 | Direct DRM query + BO? | passed | firmware 1.1.2; BO OK | feeds D8/D10 |
| D8 | Direct DRM hwctx? | blocked | `Map host buffer` 0x4000003 | heap DMA/UVA test |
| D9 | XRT hwctx + own EXEC? | untested | — | G1: one AIE kernel |
| D10 | Direct DRM only? | pending | — | G3 |
| D11 | Vitis AI backend? | rejected | operator coverage | reference only |
| D12 | Old XRT stack? | rejected | kernel downgrade | close |

## Current frontier

```text
D9 — Stage B
  XRT 2.25.37 creates hwctx + BO
  engine builds and submits EXEC_CMD
  success = one AIE kernel output matches reference
```

If D9 fails:

```text
fallback 1: D8 — finish direct hwctx (heap DMA/UVA)
fallback 2: D11 — Vitis AI only for a reference layer
```

If D9 passes:

```text
D9.G1 -> D9.G2 (Qwen3-1.7B NPU layer) -> D10.G3 (remove XRT)
```

## Re-open rules

| Event | Branch to re-open |
|:--|:--|
| AMD XRT fixes full-ELF `xrt::ext::kernel` | D4 |
| AMD ships XRT with upstream-compatible NPU plugin | D5 |
| Direct DRM `CREATE_HWCTX` passes | D8 → D10 |
| NPU prefill beats GPU per request | D1 |
| XRT 2.25 hwctx breaks after driver update | D8 |

## Relationship to ADRs

| ADR | Tree nodes |
|:--|:--|
| 0001 | D9, D10 |
| 0002 | D3–D6, archived state |
| 0003 | D2, production split |
| 0004 | G0 active |
| 0005 | G0 format |
| 0006 | G0 load path |
| 0007 | D1, D2 |
| 0008 | D3–D6 |
