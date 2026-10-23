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
| [0001](0001-npu-runtime-path.md) | Bootstrap with XRT hwctx + own `EXEC_CMD`; replace with direct DRM later | accepted |
