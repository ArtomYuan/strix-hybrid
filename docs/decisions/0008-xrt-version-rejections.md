# 0008 — Reject XRT 2.25 full ELF, XRT 2.27 upstream and XRT 2.21 downgrade

- Date: 2026-10-23
- Status: accepted
- Owner: 赛希

## Context

The engine needs to execute AIE kernels on the NPU. Three XRT routes were tried.

## Evidence

### XRT 2.25.37 + IRON xclbin

```text
Kernel did not complete. Returned status: 8
```

### XRT 2.25.37 + IRON full ELF

The ELF contains kernel `main`. The correct full-ELF API is:

```cpp
xrt::elf elf(path);
xrt::hw_context ctx(device, elf);
xrt::ext::kernel kernel(ctx, "main");
```

The kernel is found, then XRT segfaults during creation.

### XRT 2.27.0 upstream

Builds successfully, but:

```text
Device(s) Present
  0 devices found
```

Upstream XRT does not include AMD's `amdxdna` userspace plugin. The 2.25 plugin is ABI-incompatible with the 2.27 core.

### XRT 2.21.75 userspace + current kernel

```text
xrt-smi examine -> 0 devices found
xrt::device(0) -> No such device with index '0'
```

The 2.21 userspace does not bind to the current 7.0 kernel's `amdxdna` uAPI.

## Options

### A. Keep trying XRT combinations

- Pro: no new runtime.
- Con: every combination is exhausted or blocked by a version/ABI issue.

### B. Pin XRT 2.21 with an older kernel

- Pro: IRON xclbin path known to work historically.
- Con: system-wide kernel downgrade; conflicts with the production GPU stack.

### C. Wait for AMD

- Pro: no work.
- Con: no timeline; blocks the engine.

### D. Bypass XRT

- Pro: direct `amdxdna` DRM UAPI works for query and BO.
- Con: must own the runtime path.

## Decision

Reject **A**, **B** and **C** as active paths.

Adopt **D**, with the staged plan in 0001:

- Stage B: XRT hwctx/BO + own `EXEC_CMD`;
- Stage A: direct DRM only.

## Consequences

- `xrt::kernel` and full-ELF are excluded from the engine.
- XRT 2.25 is pinned only for the bootstrap stage.
- Direct-DRM probes remain the reference for Stage A.

## Revisit trigger

Reopen if AMD ships an XRT bundle where full-ELF `xrt::ext::kernel` works, or if direct DRM `CREATE_HWCTX` starts passing.
