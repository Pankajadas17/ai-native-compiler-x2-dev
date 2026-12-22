"""Experiments: how A3 proves a cause that the rule menu does not have (G97).

An experiment is a precise claim about the X2 output: "if the bug is X with these settings, every output equals
f(expected)". Code checks the claim on EVERY test in the failing report (passing tests included), so a cause is
accepted only when:
  1. it explains every failing test exactly,
  2. it contradicts no passing test (there it must change nothing, or equal the passing output), and
  3. it changes at least one result (a claim that changes nothing proves nothing), and
  4. exactly one experiment family fits (two different explanations = not proven; answer unknown).

The model may propose one (tool run_experiment, answer "proven:<name>" with its params); code re-checks it. Without a
model, search() tries every experiment with settings read from the data. Either way the verdict is code's.
Evidence level: the report's numbers from the Python X2 model; NOT RTL, NOT silicon.
"""
import itertools
import json
from pathlib import Path

import numpy as np


def _clip(e, lo, hi):
    return np.clip(e, lo, hi)


def _wrap(e, bits):
    m = 2 ** int(bits)
    return ((e + m // 2) % m) - m // 2


def _swap_cols(e, i, j):
    i, j = int(i), int(j)
    if e.ndim != 2 or max(i, j) >= e.shape[1]:
        return e
    idx = list(range(e.shape[1]))
    idx[i], idx[j] = idx[j], idx[i]
    return e[:, idx]


def _swap_rows(e, i, j):
    i, j = int(i), int(j)
    if e.ndim != 2 or max(i, j) >= e.shape[0]:
        return e
    idx = list(range(e.shape[0]))
    idx[i], idx[j] = idx[j], idx[i]
    return e[idx]


def _zero_row(e, row):
    row = int(row)
    if e.ndim != 2 or e.shape[0] < 2 or not -e.shape[0] <= row < e.shape[0]:
        return e
    out = e.copy()
    out[row] = 0
    return out


def _zero_col(e, col):
    col = int(col)
    if e.ndim != 2 or e.shape[1] < 2 or not -e.shape[1] <= col < e.shape[1]:
        return e
    out = e.copy()
    out[:, col] = 0
    return out


def _running_sum(e, axis):
    return np.cumsum(e, axis=int(axis)) if e.ndim == 2 else e


def _rows_late(e, by=1):
    by = int(by)
    if e.ndim != 2 or by < 1:
        return e
    return np.vstack([np.zeros((min(by, e.shape[0]), e.shape[1])), e[:-by]]) if e.shape[0] > by else np.zeros_like(e)


# name -> (function, parameter names, what it means)
EXPERIMENTS = {
    "clipped":         (_clip,        ("lo", "hi"),  "outputs saturate: clipped to [lo, hi]"),
    "wrapped":         (_wrap,        ("bits",),     "outputs wrap around in a 'bits'-bit signed register"),
    "swapped_columns": (_swap_cols,   ("i", "j"),    "output columns i and j are swapped"),
    "swapped_rows":    (_swap_rows,   ("i", "j"),    "output rows i and j are swapped"),
    "zeroed_row":      (_zero_row,    ("row",),      "one output row is always 0 (row may be negative: -1 = last)"),
    "zeroed_column":   (_zero_col,    ("col",),      "one output column is always 0 (col may be negative: -1 = last)"),
    "running_sum":     (_running_sum, ("axis",),     "each row/column also carries the previous ones (stale accumulator)"),
    "rows_late":       (_rows_late,   ("by",),       "results arrive 'by' rows late (a pipeline register too many)"),
}
CAUSE_PREFIX = "proven:"
PROVEN_IDS = tuple(CAUSE_PREFIX + n for n in EXPERIMENTS)


def _rows(report):
    rows = []
    for r in report.get("results", []):
        if r.get("expected") is None or r.get("actual") is None:
            continue
        e, a = np.asarray(r["expected"], float), np.asarray(r["actual"], float)
        rows.append((r["test"], bool(r.get("passed")), e, a))
    return rows


def check(report, name, params):
    """Code's verdict on one experiment over the whole report. report: a dict or a path to the report JSON."""
    if isinstance(report, (str, Path)):
        report = json.loads(Path(report).read_text())
    if name not in EXPERIMENTS:
        return {"error": f"unknown experiment '{name}'", "experiments": describe()}
    fn, names, _ = EXPERIMENTS[name]
    params = dict(params or {})
    if set(params) != set(names):
        return {"error": f"{name} needs exactly the parameters {list(names)}, got {sorted(params)}"}
    try:
        params = {k: float(v) if k in ("lo", "hi") else int(v) for k, v in params.items()}
    except (TypeError, ValueError):
        return {"error": f"{name}: parameters must be numbers, got {params}"}
    rows = _rows(report)
    failing = [t for t, ok, *_ in rows if not ok]
    explained, contradicted, changed = [], [], 0
    for test, ok, e, a in rows:
        p = fn(e, **params)
        if p.shape != e.shape:
            p = np.asarray(p)
        same = p.shape == a.shape and bool(np.allclose(p, a))
        if not np.array_equal(p, e):
            changed += 1
        if same and not ok:
            explained.append(test)
        if not same:
            contradicted.append(test)
    holds = bool(failing) and not contradicted and changed > 0
    return {"experiment": name, "params": params, "holds": holds, "means": EXPERIMENTS[name][2],
            "explains_failures": f"{len(explained)}/{len(failing)}", "contradicted_by": contradicted[:5],
            "tests_checked": len(rows)}


def _candidates(report):
    """Settings worth trying, read from the data (no model)."""
    rows = _rows(report)
    if not rows:
        return
    acts = np.concatenate([a.ravel() for *_, a in rows])
    big = max((max(e.shape) for _, _, e, _ in rows if e.ndim == 2), default=1)
    yield "clipped", {"lo": float(acts.min()), "hi": float(acts.max())}
    for b in range(4, 33):
        yield "wrapped", {"bits": b}
    for i, j in itertools.combinations(range(min(big, 8)), 2):
        yield "swapped_columns", {"i": i, "j": j}
        yield "swapped_rows", {"i": i, "j": j}
    for k in (0, 1, -1, -2):
        yield "zeroed_row", {"row": k}
        yield "zeroed_column", {"col": k}
    for ax in (0, 1):
        yield "running_sum", {"axis": ax}
    for by in (1, 2):
        yield "rows_late", {"by": by}


def search(report):
    """Every experiment that holds. proven = the one fitting family, or None when none or several families fit."""
    if isinstance(report, (str, Path)):
        report = json.loads(Path(report).read_text())
    hits = [r for name, p in _candidates(report) if (r := check(report, name, p)).get("holds")]
    families = sorted({h["experiment"] for h in hits})
    return {"hits": hits[:10], "families": families, "proven": hits[0] if len(families) == 1 else None}


def describe():
    return {n: {"params": list(v[1]), "means": v[2]} for n, v in EXPERIMENTS.items()}
