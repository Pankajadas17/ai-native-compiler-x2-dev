"""
All four agents in one go, with one model, then one summary table with the total cost.

    x2c eval agents                          # no model (the stand-ins): free, checks that everything runs
    x2c eval agents --llm openrouter         # the real model (OPENROUTER_API_KEY): costs money, see below
    x2c eval agents --llm openrouter --model deepseek/deepseek-v3.2
    x2c eval agents --skip a3                # leave out agents (a1, a2, a3, a4)

What runs, in order (each is also its own command):
  A1  x2c agent a1                         partition + X2 schedule; the validator decides
  A2  x2c agent a2                         Verilog for every fabric operator; Yosys vs NumPy decides (saved in
                                           reports/agents/operators/, so hardware/operators/ is never changed)
  A3  x2c eval a3 --unseen --holdout       names the cause of 12 injected bugs; evidence rules decide
  A4  x2c eval a4                          generated tests against 13 planted bugs; the Python oracle decides
One agent failing does not stop the others. Each prints its own progress; the table at the end collects the results.
Cost: every model task has its own cap (BM_LLM_MAX_USD, default $1); the total is an estimate, the exact amount is
on openrouter.ai/activity. Report: reports/agents/REPORT.md and reports/agents/summary.json.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPORTS = Path("reports")
OUT = REPORTS / "agents"
KEYS = {"openrouter": "OPENROUTER_API_KEY", "groq": "GROQ_API_KEY"}


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_a1():
    out = _load(REPORTS / "mapping_plan.json")
    if out is None:
        return None, None
    verdict = "legal plan" if out.get("llm_plan_legal") else "LLM plan rejected"
    return f"{verdict}; final plan: {out.get('final_source')}", out.get("cost_usd")


def read_a2():
    rows = _load(REPORTS / "rtl_agent_report.json")
    if not rows:
        return None, None
    ok = sum(bool(r.get("verified")) for r in rows)
    tries = sum(int(r.get("attempts") or 0) for r in rows)
    return f"{ok}/{len(rows)} operators verified ({tries} submissions)", sum(r.get("cost_usd") or 0 for r in rows)


def read_a3():
    s = _load(REPORTS / "eval_a3_summary.json")
    if s is None:
        return None, None
    if s.get("setup_error"):
        return f"not run: {str(s['setup_error'])[:90]}", s.get("cost_usd")
    return (f"system {s['system_correct']}/{s['bugs']} correct; LLM {s['raw_correct']}/{s['answered']}, "
            f"{s['wrong_specific']} wrong specific cause(s)"), s.get("cost_usd")


def read_a4():
    s = _load(REPORTS / "eval_a4_summary.json")
    if s is None:
        return None, None
    if s.get("setup_error"):
        return f"not run: {s['setup_error']}", s.get("cost_usd")
    return (f"{s['either_detected']}/{s['bugs']} bugs caught; {len(s['only_generated'])} only by generated tests "
            f"({s['specs']} specs)"), s.get("cost_usd")


STEPS = [  # (name, task, x2c command, reader, report files it writes)
    ("A1", "partition + X2 schedule", ["agent", "a1"], read_a1, ["mapping_plan.json"]),
    ("A2", "Verilog for the fabric operators", ["agent", "a2", "--out-dir", str(OUT / "operators")], read_a2,
     ["rtl_agent_report.json"]),
    ("A3", "causes of 12 injected bugs", ["eval", "a3", "--unseen", "--holdout"], read_a3, ["eval_a3_summary.json"]),
    ("A4", "generated tests vs 13 planted bugs", ["eval", "a4"], read_a4, ["eval_a4_summary.json"]),
]


def run_step(args):
    """One agent command in its own process (its progress goes straight to the screen); returns the exit code."""
    return subprocess.run([sys.executable, "-m", "x2c.cli", *args]).returncode


def money(v):
    return f"${v:.3f}" if v else "-"


def table(rows):
    lines = [f"{'agent':5}  {'task':34}  {'result':58}  {'time':>6}  {'cost':>7}"]
    for r in rows:
        lines.append(f"{r['agent']:5}  {r['task']:34}  {r['result'][:58]:58}  {r['seconds']:>5}s  {money(r['cost_usd']):>7}")
    total_s, total_c = sum(r["seconds"] for r in rows), sum(r["cost_usd"] or 0 for r in rows)
    lines.append(f"{'TOTAL':5}  {'':34}  {'':58}  {total_s:>5}s  {money(total_c):>7}")
    return lines, total_c


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None, help="model name on OpenRouter, e.g. deepseek/deepseek-v3.2")
    ap.add_argument("--skip", default="", help="comma-separated agents to leave out, e.g. a3,a4")
    a = ap.parse_args(argv)
    if a.llm in KEYS and not os.environ.get(KEYS[a.llm]):
        sys.exit(f"{KEYS[a.llm]} is not set in this terminal. Load it first (. ~/.config/x2c/keys.env), or use --llm mock.")
    skip = {s.strip().upper() for s in a.skip.split(",") if s.strip()}
    steps = [s for s in STEPS if s[0] not in skip]
    if a.llm == "mock":
        print("model: none (the no-model stand-ins): free, the same answers every run")
    else:
        cap = os.environ.get("BM_LLM_MAX_USD", "1.00")
        print(f"model: {a.model or os.environ.get('BM_LLM_MODEL') or 'the default'} via {a.llm} | this USES YOUR API KEY | "
              f"cap ${cap} per model task (BM_LLM_MAX_USD)")
    extra = ["--llm", a.llm] + (["--model", a.model] if a.model else [])
    rows = []
    for name, task, cmd, reader, files in steps:
        for f in files:                                     # never report an older run's numbers
            (REPORTS / f).unlink(missing_ok=True)
        print(f"\n===== {name}: x2c {' '.join(cmd + extra)}", flush=True)
        t0 = time.time()
        code = run_step(cmd + extra)
        result, cost = reader()
        if result is None:
            result = f"FAILED (exit code {code}; see its output above)"
        elif code not in (0, None):
            result += f" [exit code {code}]"
        rows.append({"agent": name, "task": task, "command": "x2c " + " ".join(cmd + extra), "result": result,
                     "exit_code": code, "seconds": round(time.time() - t0), "cost_usd": cost})
    lines, total = table(rows)
    print("\n" + "\n".join(lines))
    if a.llm != "mock":
        print(f"estimated total ${total:.3f}; the exact amount is on openrouter.ai/activity")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps({"llm": a.llm, "model": a.model, "rows": rows, "total_cost_usd": total},
                                                 indent=2), encoding="utf-8")
    (OUT / "REPORT.md").write_text(
        f"# Agents run: {a.llm}" + (f" ({a.model})" if a.model else "") + f", {time.strftime('%Y-%m-%d %H:%M')}\n\n"
        "```text\n" + "\n".join(lines) + "\n```\n\nCode decides every result (validator, Yosys vs NumPy, evidence rules, "
        "Python oracle); the model only proposes. Costs are estimates; the exact amounts are on openrouter.ai/activity.\n",
        encoding="utf-8")
    print(f"report: {OUT / 'REPORT.md'}")
    return 0 if all(r["exit_code"] in (0, None) for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
