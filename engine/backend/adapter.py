"""Runner adapter boundary (E3-min). Deliberately thin: a contract, not a claim.

`LlamaCppAdapter` describes how a checkpoint is executed by an external llama.cpp
(build on host-a is the family llama.cpp-rocm fusion repo; per ADR 0015 the MoE
routing trace is captured by a trace switch in our own fork, dumped as JSONL
protocol v0 and consumed by `engine.backend.trace`).

Nothing in this module fabricates a forward pass: `describe_run()` only composes
the command line, `trace_sidecar_path()` names where the fork must dump, and the
actual execution belongs to the intranet runner task (TASK-E3A). Until that task
runs, E1b/E2 keep their `synthetic:*` labels — honesty rule (AGENTS.md §6).
"""
from __future__ import annotations

import os
import shlex
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class LlamaCppAdapter:
    model_path: str                       # GGUF on the intranet runner machine
    llama_bin: str = "llama-cli"          # fork build on host-a (llama.cpp-rocm)
    n_predict: int = 256
    prompt_tokens: str = "placeholder prompt for routing trace warm-up"
    extra_args: List[str] = field(default_factory=list)
    trace_env: str = "MOE_TRACE"          # fork-side dump switch (TASK-E3A lands it)

    def describe_run(self, trace_out: Optional[str] = None) -> Dict[str, object]:
        cmd = [self.llama_bin, "-m", self.model_path,
               "-p", self.prompt_tokens, "-n", str(self.n_predict)] + list(self.extra_args)
        env = {}
        if trace_out:
            env[self.trace_env] = trace_out
        return {"argv": cmd, "argv_sh": " ".join(shlex.quote(x) for x in cmd),
                "env": env,
                "note": "command composition only; execution happens on the runner "
                        "machine via TASK-E3A, never asserted from here"}

    def trace_sidecar_path(self, out_dir: str) -> str:
        stem = os.path.splitext(os.path.basename(self.model_path))[0]
        return os.path.join(out_dir, "trace_%s.jsonl" % stem)

    def integration_checklist(self) -> List[str]:
        return [
            "fork patch: dump one JSONL line per layer per token (protocol v0, ADR-0015 附件 A)",
            "run olMoE q4_k_m on host-a; capture >=1000 token_pos x 16 layers routing",
            "engine.backend.trace.read_trace validates the file (strict)",
            "build_hotness -> units_of(..., stats=hot) -> plan + cache.run_trace",
            "report rows carry trace_source=measured:<file>; E1b/E2 synthetic labels retire",
        ]
