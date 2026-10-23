# Decision log

Every fork that changes the engine's architecture or the NPU execution path gets one record here.

Format:

```text
ID
Date
Status: proposed | accepted | superseded
Context
Options
Decision
Evidence
Consequences
Revisit trigger
```

| ID | Decision | Status |
|:--|:--|:--|
| [Tree](tree.md) / [YAML](tree.yaml) | Stateful branch map with current status per node | live |
| [0001](0001-npu-runtime-path.md) | Bootstrap with XRT hwctx + own `EXEC_CMD`; replace with direct DRM later | accepted |
| [0002](0002-scope-and-p0-gate.md) | Treat P0 as a go/no-go gate and archive the project on failure | superseded by 0004 |
| [0003](0003-production-path-strix-cpp-plus-ryzenai.md) | Keep production on `strix.cpp` + Ryzen AI sidecar | accepted |
| [0004](0004-restore-active-engine.md) | Restore `strix-hybrid` as the active Strix Halo engine | accepted; supersedes 0002 |
| [0005](0005-sx-format.md) | Define a custom `.sx` container instead of GGUF/ONNX | accepted |
| [0006](0006-pinned-shared-arena.md) | One load, one pinned arena, GPU/NPU views | accepted |
| [0007](0007-npu-prefill-pool.md) | NPU is a second prefill pool, not a single-request accelerator | accepted |
| [0008](0008-xrt-version-rejections.md) | Reject XRT 2.25 full ELF, XRT 2.27 upstream and XRT 2.21 downgrade | accepted |
