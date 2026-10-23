# 0006 — One load, one pinned arena, two backend views

- Date: 2026-10-23
- Status: accepted
- Owner: 赛希

## Context

The goal is to load a model once and let both GPU and NPU read the same weight bytes.

Directly mapping the `.sx` file works for the GPU, but XRT rejects file-backed pages:

```text
DRM_IOCTL_AMDXDNA_CREATE_BO ... Bad address
```

## Options

### A. Map the file twice

- GPU maps the file; NPU copies its own copy.
- Pro: simple.
- Con: two weight copies; violates one-load intent.

### B. One pinned arena

- `mmap` the `.sx` file once;
- copy weights once into a pinned arena (`hipHostMallocMapped`);
- GPU gets `hipHostGetDevicePointer`;
- NPU imports the same arena as `xrt::bo(host_only, userptr)`.

### C. Direct file-backed NPU import

Rejected: XRT returns `Bad address`.

## Decision

Adopt **B**.

## Evidence

```text
weights: host=0x7f84f5154000 size=64
gpu:     host=0x7f84f5154000 device=0x7f84f5154000 registered=1
npu:     host=0x7f84f5154000 bo=... imported=1
gpu readback: OK
```

## Consequences

- One file, one load, one weight copy.
- No dequantization or repacking at load.
- The pinned copy is the DMA-able handoff point.
- Memory footprint is one arena, not two model copies.

## Revisit trigger

If XRT starts accepting file-backed pages directly, remove the pinned copy.
