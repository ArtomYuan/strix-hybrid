# 0001 — NPU runtime: bootstrap with XRT hwctx, then replace with direct DRM

- Date: 2026-10-23
- Status: accepted
- Owner: 赛希

## Context

The engine needs to execute AIE kernels on the Ryzen AI MAX+ 395 NPU without depending on `xrt::kernel` or the full-ELF path, because both are broken in the available XRT stack.

Observed state:

| Path | Result |
|:--|:--|
| XRT 2.25.37 + IRON xclbin | kernel `status 8` |
| XRT 2.25.37 + IRON full ELF | `xrt::ext::kernel(ctx, "main")` segfaults |
| XRT 2.27.0 upstream + AMD 2.25 plugin | `0 devices` |
| XRT 2.21.75 userspace + current kernel | `0 devices` |
| Direct DRM `GET_INFO` | works: firmware `1.1.2 build 65` |
| Direct DRM `CREATE_BO` | works |
| Direct DRM `CREATE_HWCTX` | `Map host buffer failed`, firmware `0x4000003` |

`amd/xdna-driver/src/shim` is the reference implementation. Its KMQ path uses:

- a 64 MiB `AMDXDNA_BO_DEV_HEAP` heap, expandable to 512 MiB;
- `qos` with `user_start_col = 0xFF`;
- `umq_bo = 0xFFFFFFFF`, `log_buf_bo = 0xFFFFFFFF`;
- `max_opc = ops_per_cycle`;
- `num_tiles = n_cols * core_rows`;
- PDI BOs + `CONFIG_HWCTX` for CU configuration.

The direct-DRM probe still fails at `aie2_map_host_buf`, so the heap DMA/UVA contract is not fully understood yet.

## Options

### A. Continue pure XRT-free first

Implement heap lifecycle, DMA/PASID mapping, `CREATE_HWCTX`, `CONFIG_HWCTX`, BO management, `EXEC_CMD`, completion and reset from the kernel + SHIM source.

- Pro: no XRT dependency, clean final architecture.
- Con: unbounded time; currently blocked at `Map host buffer`; no AIE kernel has executed end to end.

### B. XRT hwctx + own command submission

Use XRT only for `xrt::device`, `xrt::hw_context` and `xrt::bo`; submit `EXEC_CMD`, control packets, kernel arguments and completion handling ourselves.

- Pro: uses a tested hwctx/BO path; avoids `xrt::kernel` and full ELF; fastest route to a running NPU kernel.
- Con: temporary XRT dependency; still pinned to the AMD XRT 2.25 bundle.

### C. Pin XRT 2.21 + matching kernel/driver

- Pro: IRON xclbin path known to work historically.
- Con: system-wide kernel downgrade; conflicts with the current 7.0 kernel and the production GPU stack. Rejected.

### D. Vitis AI / ONNX Runtime

- Pro: no IRON, no XRT kernel API.
- Con: operator coverage is not controllable for Qwen3; cannot serve as the engine backend. Rejected as the main path.

### E. Wait for an AMD fix

- Pro: least work.
- Con: no timeline; blocks P2b indefinitely. Rejected as the active path.

## Decision

Adopt **B first, then A**:

1. **Stage B (bootstrap):** XRT creates the hwctx and BOs. The engine submits its own `EXEC_CMD` and owns control packets, arguments and completion.
2. **Stage A (final):** replace the XRT hwctx/BO layer with direct `amdxdna` DRM ioctls. Keep the command-submission layer unchanged.

`xrt::kernel` and the full-ELF API are explicitly out of scope in both stages.

## Decision tree

```text
Can XRT 2.25 run the IRON xclbin?
  no  -> Can XRT 2.25 run the IRON full ELF?
          no  -> Can upstream XRT 2.27 see the NPU?
                  no  -> Can direct DRM query the device and create BOs?
                          yes -> Can direct DRM create hwctx?
                                  no  -> Stage B: XRT hwctx/BO + own EXEC
                                          -> once EXEC works, replace hwctx/BO
                                  yes -> Stage A directly
```

## Gates

### G1 — one AIE kernel executes

- XRT hwctx is created from the xclbin.
- Engine-built `EXEC_CMD` runs one AIE kernel.
- Output buffer matches a CPU/reference result.
- No `xrt::kernel`, no full ELF.

### G2 — one Qwen3-1.7B layer, NPU prefill

- NPU computes the layer's GEMM path.
- KV or intermediate output is readable by the GPU path.
- Numerical tolerance is recorded.

### G3 — XRT removed

- `CREATE_HWCTX`, `CONFIG_HWCTX` and BO management move to direct DRM.
- The same command-submission code runs unchanged.
- Binary no longer links `libxrt_coreutil`.

## Consequences

- Temporary dependency on the AMD XRT 2.25 bundle; pin it in the build environment.
- `xrt::kernel` and full-ELF are never used; the XRT version's kernel bugs do not block progress.
- The command-submission layer is designed once and reused in Stage A.
- Direct-DRM probes remain in the repo as the Stage A reference.

## Revisit triggers

Reopen this decision if any of the following happens:

1. AMD releases an XRT bundle where full-ELF `xrt::ext::kernel` works; then evaluate whether Stage B is still worth keeping.
2. Direct DRM `CREATE_HWCTX` starts working; move G3 earlier.
3. XRT 2.25 hwctx creation breaks after a driver/firmware update; fall back to Stage A investigation.
4. The engine must ship without any XRT-linked binary; Stage A becomes mandatory before release.
