"""engine-cli: scan a GGUF file, run the E0 gate, print a placement plan.

    python3 -m engine.cli.scan_gguf FILE [--vram 24] [--ram 96] [--stats s.json]
                              [--json report.json] [--md report.md] [--gate-only]
                              [--top 20]

Exit codes: 0 = gate passed, 1 = gate failed (byte accounting mismatch),
2 = usage / unreadable file. The gate is the ROADMAP E0 definition: predicted
per-tensor byte totals match the file exactly, no rounding fudge.
"""
from __future__ import annotations

import argparse
import json
import sys

from engine.core.placement.plan import Budget, plan, report
from engine.loader import gguf
from engine.loader.gsq_rco import (GGUFFile, load_stats, non_uniformity, units_of)
from engine.loader.quanttypes import UnknownQuantTypeError


def _fmt_bytes(n: int) -> str:
    return "%d B (%.3f GiB)" % (n, n / float(1 << 30))


def _md(f: gguf.GGUFFile, smry, nu, pl, top: int) -> str:
    L = ["# GGUF scan — %s" % f.path, ""]
    L += ["| 项 | 值 |", "|:--|:--|"]
    for k in ("version", "tensors", "kv_pairs", "alignment", "file_size",
              "metadata_bytes", "padding_bytes", "tensor_bytes", "elements",
              "distinct_quant_types"):
        L.append("| %s | %s |" % (k, smry[k]))
    L += ["", "## 逐类型字节（调度输入，ADR 0010）", "",
          "| quant type | bytes | 张量数 |", "|:--|--:|--:|"]
    cnt = {}
    for t in f.tensors:
        cnt[t.type] = cnt.get(t.type, 0) + 1
    for ty, b in sorted(smry["bytes_by_type"].items(), key=lambda x: -x[1]):
        L.append("| %s | %s | %d |" % (ty, _fmt_bytes(b), cnt[ty]))
    L += ["", "## 专家非均匀性", "```text"]
    for k, v in nu.items():
        L.append("%s: %s" % (k, v))
    L += ["```", "", "## Placement 计划", ""]
    t = pl["tiers"]
    L += ["| tier | bytes | 单元数 |", "|:--|--:|--:|"]
    for k in ("VRAM", "RAM", "SSD"):
        n = sum(v for kk, v in pl["counts_by_kind_tier"].items() if kk.endswith("/" + k))
        L.append("| %s | %s | %d |" % (k, _fmt_bytes(t[k]), n))
    L += ["", "合计 %s，与张量总字节 %s → 记账精确: %s" % (
        _fmt_bytes(pl["sum_assigned"]), _fmt_bytes(pl["expected_bytes"]),
        pl["accounting_exact"]), ""]
    L += ["```text"] + ["experts: %s" % json.dumps(pl["experts"], ensure_ascii=False)] + ["```", ""]
    if pl["warnings"]:
        L += ["**警告**", ""] + ["- %s" % w for w in pl["warnings"]] + [""]
    L += ["## 前 %d 个单元（按 benefit/byte）" % top, "",
          "| unit | kind | type | bytes | tier |", "|:--|:--|:--|--:|:--|"]
    for r in pl["_plan"].rows[:top]:
        L.append("| `%s` | %s | %s | %d | %s |" %
                 (r.unit.uid, r.unit.kind, r.unit.type, r.unit.bytes, r.tier))
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="engine.cli.scan_gguf")
    ap.add_argument("path")
    ap.add_argument("--vram", type=float, default=24.0, help="GiB")
    ap.add_argument("--ram", type=float, default=96.0, help="GiB")
    ap.add_argument("--ssd", type=float, default=None, help="GiB, default unlimited")
    ap.add_argument("--stats", default=None, help="hotness sidecar json")
    ap.add_argument("--json", dest="json_out", default=None)
    ap.add_argument("--md", dest="md_out", default=None)
    ap.add_argument("--top", type=int, default=20)
    ap.add_argument("--gate-only", action="store_true")
    a = ap.parse_args(argv)

    try:
        f = gguf.scan(a.path)
    except FileNotFoundError:
        print("GATE FAIL: 文件不存在: %s" % a.path, file=sys.stderr)
        return 2
    except (gguf.GGUFError, UnknownQuantTypeError) as e:
        print("GATE FAIL: %s" % e, file=sys.stderr)
        return 2

    fails = gguf.gate(f)
    units = units_of(f, load_stats(a.stats))
    smry = gguf.summary(f)
    nu = non_uniformity(units)
    pl_obj = plan(units, Budget(vram=Budget.gib(a.vram), ram=Budget.gib(a.ram),
                                ssd=(Budget.gib(a.ssd) if a.ssd else None)))
    rep = report(pl_obj, f.tensor_bytes)
    if not pl_obj.accounting_exact(f.tensor_bytes):
        fails.append("placement accounting mismatch: assigned %d != tensors %d"
                     % (sum(r.unit.bytes for r in pl_obj.rows), f.tensor_bytes))

    ok = not fails
    print("GATE %s  %s" % ("PASS" if ok else "FAIL", a.path))
    for k in ("tensors", "tensor_bytes", "metadata_bytes", "padding_bytes",
              "file_size", "alignment", "distinct_quant_types"):
        print("  %-18s %s" % (k, smry[k]))
    print("  类型分布: %s" % json.dumps(smry["bytes_by_type"], sort_keys=True))
    print("  专家: %s" % json.dumps(nu, sort_keys=True))
    print("  分层: %s" % json.dumps({k: _fmt_bytes(v) for k, v in rep["tiers"].items()}))
    print("  记账: assigned=%s expected=%s exact=%s" %
          (rep["sum_assigned"], rep["expected_bytes"], rep["accounting_exact"]))
    print("  常驻专家(prior): %s / %s  命中上限(prior) count=%.3f bytes=%.3f" % (
        rep["experts"].get("resident_experts_prior", 0), rep["experts"].get("experts", 0),
        rep["experts"].get("hit_rate_prior_by_count", 0.0),
        rep["experts"].get("hit_rate_prior_by_bytes", 0.0)))
    for w in rep["warnings"]:
        print("  ! %s" % w)
    if not a.gate_only:
        print("  前 %d 单元:" % a.top)
        for r in pl_obj.rows[:a.top]:
            print("    %-64s %-9s %-8s %12d %s" %
                  (r.unit.uid[:64], r.unit.kind, r.unit.type, r.unit.bytes, r.tier))
    for m in fails:
        print("GATE FAIL: %s" % m, file=sys.stderr)

    if a.json_out:
        with open(a.json_out, "w", encoding="utf-8") as fh:
            json.dump({"gate": ok, "failures": fails, "summary": smry,
                       "non_uniformity": nu, "plan": rep,
                       "units": [{"uid": r.unit.uid, "kind": r.unit.kind,
                                  "type": r.unit.type, "bytes": r.unit.bytes,
                                  "offset": r.unit.offset, "expert": r.unit.expert_index,
                                  "aligned": r.unit.aligned, "tier": r.tier}
                                 for r in pl_obj.rows]}, fh, ensure_ascii=False, indent=1)
        print("json -> %s" % a.json_out)
    if a.md_out:
        rep["_plan"] = pl_obj
        with open(a.md_out, "w", encoding="utf-8") as fh:
            fh.write(_md(f, smry, nu, rep, a.top))
        print("md   -> %s" % a.md_out)
        del rep["_plan"]
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
