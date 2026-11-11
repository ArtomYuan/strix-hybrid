"""Backend layer (E3-min): runtime boundary + expert-routing trace protocol.

Two responsibilities, deliberately separated:

- `adapter`  — how a checkpoint is RUN (this phase: llama.cpp(-rocm fork) subprocess;
               a replaceable backend per ADR 0013; nothing here is imported unless a
               real runner is configured).
- `trace`    — the JSONL routing-trace protocol (ADR 0015 附件 A): schema, validation,
               statistics, and conversion into the exact hotness sidecar format that
               `engine.loader.gsq_rco.load_stats` already accepts.

The trace is the join between a real forward pass and the E1 cache machinery:
`trace_stats.build_hotness()` output feeds `units_of(..., stats=...)` and every
`trace_source` label downstream becomes a MEASURED source instead of `synthetic:*`.
"""
