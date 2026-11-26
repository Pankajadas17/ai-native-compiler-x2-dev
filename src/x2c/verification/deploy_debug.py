"""
A3 in the model-level simulation flow (G23): when `x2c deploy` finds a step whose X2 result is not the golden model's,
this module builds the evidence A3 reads and asks A3 for the root cause. Nothing is changed or re-run here.

Evidence, for the FIRST step that is not exact (later steps only inherit its error):
  an X2 layer    run it again on the GOLDEN input of that layer (so earlier errors cannot leak in) and compare
                 (a) the exact accumulators (X2 sums after the zero-point correction) with NumPy's, and
                 (b) the INT8 output after the epilogue (bias, shift, clamp) with the golden output.
                 Accumulators wrong -> the X2 path (packing, adapter, simulator, mapping); accumulators right but the
                 output wrong -> the epilogue (requantisation).
  a host step    (add, pool, diff) its output vs the golden output.
The result is written in the report format A3's tools already read (reports/deploy_debug_report.json): each entry has
expected / actual matrices (channels x positions, at most MAX_POSITIONS columns), so the same failure classifier
names the pattern (sign inverted, constant offset, scaled, transposed, only some channels, ...).
Evidence level: Python behavioral X2 model vs the NumPy golden model (NOT RTL, NOT silicon).
"""
import json
from pathlib import Path

import numpy as np

from x2c.compiler import int8_net as N

REPORT_NAME = "deploy_debug_report.json"           # inside the reports/ folder A3's tools may read (report_paths)
MAX_POSITIONS = 256
LEVEL = "python_behavioral_X2_model_vs_numpy_golden (deploy; NOT RTL, NOT silicon)"


def _as2d(a):
    a = np.asarray(a)
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 1:
        return a.reshape(-1, 1)
    return a.reshape(a.shape[0], -1)[:, :MAX_POSITIONS]


def first_bad(rows):
    return next((r for r in rows if not r["exact"]), None)


def layer_check(net, gold, s, matmul):
    """Re-run X2 layer s on its golden input: accumulators and output, actual vs expected."""
    src = N._src(gold, s)
    K = s.attrs["K"]
    want_acc = N._matmul_ref(src - s.model_zp, s)
    P, hw = N.im2col(src, s)
    y_u = np.asarray(matmul(s, P), dtype=np.int64)                         # the X2's own sums (positions, K)
    corr = (s.in_zp + s.model_zp) * s.W.reshape(K, -1).sum(axis=1)
    y_want = (want_acc.reshape(K, -1) + corr[:, None]).T                    # what the X2 should have returned
    acc = (y_u - corr).T
    acc = acc.reshape(-1) if hw is None else acc.reshape(-1, *hw)
    got_out = N.epilogue(acc, s)
    return {"x2_expected": y_want.T, "x2_actual": y_u.T if y_u.shape == y_want.shape else y_u,
            "out_expected": gold[s.out], "out_actual": got_out,
            "acc_equal": bool(y_u.shape == y_want.shape and np.array_equal(y_u, y_want)),
            "out_equal": bool(np.array_equal(got_out, gold[s.out]))}


def _default_path():
    from x2c.verification.report_paths import REPORTS_DIR
    return REPORTS_DIR / REPORT_NAME


def build_report(net, gold, t, rows, matmul, path=None):
    """Write A3's report for the first failing step. Returns the report dict (None if every step is exact)."""
    bad = first_bad(rows)
    if bad is None:
        return None
    step = next(s for s in net.steps if (s.name if isinstance(s, N.Layer) else s[1]) == bad["step"])
    results, facts = [], {"first_failing_step": bad["step"], "kind": bad["kind"],
                          "failing_steps": [r["step"] for r in rows if not r["exact"]]}
    # an X2 error can be hidden by requantisation (rounding, clamping) in earlier layers: find the first layer whose
    # X2 sums are wrong on its golden input, up to the first step whose output is wrong
    c = None
    for s in net.steps:
        if isinstance(s, N.Layer):
            cs = layer_check(net, gold, s, matmul)
            if not cs["acc_equal"]:
                if s is not step:
                    facts["hidden_earlier"] = (f"{s.name}: X2 sums already wrong, but its INT8 output was still exact "
                                               f"(requantisation hid it); the first wrong output is {bad['step']}")
                step, c = s, cs
                facts["first_failing_step"], facts["kind"] = s.name, "x2_layer"
                break
        if (s.name if isinstance(s, N.Layer) else s[1]) == bad["step"]:
            break
    if isinstance(step, N.Layer):
        c = c or layer_check(net, gold, step, matmul)
        facts.update(acc_equal=c["acc_equal"], out_equal=c["out_equal"],
                     where=("the X2 path (accumulators differ)" if not c["acc_equal"] else
                            "the epilogue (accumulators exact, INT8 output differs)" if not c["out_equal"] else
                            "not reproduced on the golden input (the error comes from an earlier step)"))
        results.append({"test": f"{step.name} X2 sums (channels x positions)", "passed": c["acc_equal"],
                        "shape": list(np.shape(c["x2_expected"])), "expected": _as2d(c["x2_expected"]).tolist(),
                        "actual": _as2d(c["x2_actual"]).tolist(), "first_failing_layer": step.name})
        results.append({"test": f"{step.name} int8 output", "passed": c["out_equal"], "shape": list(np.shape(c["out_expected"])),
                        "expected": _as2d(c["out_expected"]).tolist(), "actual": _as2d(c["out_actual"]).tolist(),
                        "first_failing_layer": step.name})
    else:
        e, a = gold[step[1]], t[step[1]]
        results.append({"test": f"{step[1]} ({step[0]})", "passed": False, "shape": list(np.shape(e)),
                        "expected": _as2d(e).tolist(), "actual": _as2d(a).tolist(), "first_failing_layer": step[1]})
    rep = {"total": len(results), "passed": sum(r["passed"] for r in results), "level": LEVEL, "facts": facts,
           "results": results}
    path = Path(path or _default_path())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rep, default=int), encoding="utf-8")
    return rep


def diagnose(net, gold, t, rows, matmul, llm=None, path=None):
    """Build the evidence and ask A3 (llm=None: the rule stand-in, free). Returns A3's result plus the facts."""
    path = Path(path or _default_path())
    rep = build_report(net, gold, t, rows, matmul, path)
    if rep is None:
        return None
    from x2c.agents.debug_agent import run_debug_agent
    from x2c.agents.llm_client import MockDebugLLM
    d = run_debug_agent(llm or MockDebugLLM(), str(path), log_path=str(path.parent / "deploy_debug_log.jsonl"))
    return {"facts": rep["facts"], "final_cause": d["final_cause"], "final_cause_source": d["final_cause_source"],
            "known_fix": d.get("known_fix_for_cause") or _fix(d["final_cause"]),
            "observed_failure_categories": d["observed_failure_categories"], "rule_based_baseline": d["rule_based_baseline"],
            "report": str(path), "model": d.get("model"), "cost_usd": d.get("cost_usd")}


def _fix(cause):
    from x2c.verification.knowledge_base import CAUSES
    return (CAUSES.get(cause) or {}).get("fix")
