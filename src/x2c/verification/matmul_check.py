"""The first experiment (2x2 matmul on the BMsemi X2 simulator): golden result, comparison, test cases, report.

Used by the A4 verification agent and the BMsemi workloads.
"""
import json
import time
from pathlib import Path

import numpy as np


def golden_matmul(A, B):
    """Float reference A @ B."""
    return np.asarray(A, dtype=float) @ np.asarray(B, dtype=float)


def compare(expected, actual, atol=0.0):
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    if e.shape != a.shape:
        return {"passed": False, "reason": f"shape {e.shape} != {a.shape}", "max_abs_err": None}
    err = float(np.max(np.abs(e - a))) if e.size else 0.0
    return {"passed": bool(err <= atol), "reason": "ok" if err <= atol else "mismatch", "max_abs_err": err}


def make_cases(seed=0, n_random=20):
    rng = np.random.default_rng(seed)
    cases = [("fixed_2x2", np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])),
             ("zeros", np.zeros((3, 3)), np.ones((3, 3))),
             ("identity", np.eye(4), np.arange(16).reshape(4, 4)),
             ("negatives", np.array([[-1, 2], [3, -4]]), np.array([[5, -6], [-7, 8]])),
             ("non_square", np.arange(6).reshape(2, 3), np.arange(12).reshape(3, 4))]
    for i in range(n_random):
        m, k, n = rng.integers(1, 9, 3)
        cases.append((f"random_{i}", rng.integers(-8, 9, (m, k)), rng.integers(-8, 9, (k, n))))
    return cases


def write_report(results, path="reports/report.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    summary = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "level": "python_behavioral_simulation (NOT RTL, NOT silicon)",
               "total": len(results), "passed": sum(r["passed"] for r in results),
               "results": results}
    Path(path).write_text(json.dumps(summary, indent=2))
    return summary


def run_one(name, A, B, x2_fn=None):
    """One case: golden (NumPy) vs the X2 (default: BMsemi's simulator through x2c.bmsemi.x2_adapter); x2_fn is
    injectable so tests can plug in a deliberately broken X2 (fault injection)."""
    if x2_fn is None:
        from x2c.bmsemi.x2_adapter import x2_matmul_report as x2_fn
    exp = golden_matmul(A, B)
    base = {"test": name, "shape": list(exp.shape), "expected": exp.tolist()}
    try:
        x2 = x2_fn(A, B)
    except Exception as e:  # interface problems become structured failures, not crashes
        return {**base, "actual": None, "passed": False, "reason": "exception",
                "error": f"{type(e).__name__}: {e}", "max_abs_err": None}
    return {**base, "actual": x2["output"].tolist(),
            "total_cycles": x2["total_cycles"],
            "energy_configured_subtotal_J": x2["energy_configured_subtotal_J"],
            "energy_status": x2["energy_status"], "simulator_status": x2["final_status"],
            "backend": x2["backend"], "physical_hardware": x2["physical_hardware"],
            "source_commit": x2["source_commit"], **compare(exp, x2["output"])}


def run_all(x2_fn=None, seed=0, n_random=20, report_path="reports/report.json"):
    """The 25 fixed matmul cases (make_cases) through run_one, written to report_path."""
    results = [run_one(n, A, B, x2_fn) for n, A, B in make_cases(seed=seed, n_random=n_random)]
    return write_report(results, path=report_path)
