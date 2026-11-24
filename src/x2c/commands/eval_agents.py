"""
All four agents in one go, with one model, then one summary table with the total cost.

    x2c eval agents                          # no model (the stand-ins): free, checks that everything runs
    x2c eval agents --llm openrouter         # the real model (OPENROUTER_API_KEY): costs money, see below
    x2c eval agents --llm openrouter --model deepseek/deepseek-v3.2
    x2c eval agents --skip a3                # leave out agents (a1, a2, a2b, a3, a4)
    x2c eval agents --llm openrouter --repeat 3   # everything 3 times: each agent's scores, total, rate and range

What runs, in order (each is also its own command):
  A1  x2c agent a1                         partition + X2 schedule; the validator decides
  A2  x2c agent a2                         Verilog for every fabric operator; Yosys vs NumPy decides (saved in
                                           reports/agents/operators/, so hardware/operators/ is never changed)
  A2B x2c agent a2 --suite bench           Verilog for an ALU, a multiply-accumulate and a FIFO (clocked); the Yosys
                                           gate netlist is simulated cycle by cycle against a golden model
  A3  x2c eval a3 --unseen --holdout       names the cause of 12 injected bugs; evidence rules decide
  A4  x2c eval a4                          generated tests against 13 planted bugs; the Python oracle decides
One agent failing does not stop the others. Each prints its own progress; the table at the end collects the results.
Cost: every model task has its own cap (BM_LLM_MAX_USD, default $1); the total is an estimate, the exact amount is
on openrouter.ai/activity. Report: reports/agents/REPORT.md and reports/agents/summary.json (the latest run), and a
copy of every report in reports/agents/history/ (never overwritten).
--repeat N: a model can answer differently each run, so one run is weak evidence. N runs give each agent's score per
run, the total, the rate and the range (the cost is N times one run). Tasks cut off by a service outage (the model was
busy or unreachable) are left out of the score and counted separately: an outage is not a wrong answer.
"""
import argparse
import json
import os
import subprocess
import sys
import re
import time
from pathlib import Path

REPORTS = Path("reports")
OUT = REPORTS / "agents"
KEYS = {"openrouter": "OPENROUTER_API_KEY", "groq": "GROQ_API_KEY"}
MAX_REPEAT = 10
# Every reader returns (result text, cost, score). score = (got, out_of) for the number that depends on the model:
#   A1 legal plan (1/1)  A2 operators verified  A2B bench designs verified  A3 the model's own correct causes  A4 bugs caught by the generated tests
# A task the model never got to finish because the SERVICE was down (busy, unreachable, no model left) is left out of
# out_of: an outage is not a wrong answer. score = DOWN when the model answered nothing at all; None when the agent
# itself failed (no report).
DOWN = "down"


def _load(path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_a1():
    out = _load(REPORTS / "mapping_plan.json")
    if out is None:
        return None, None, None
    verdict = "legal plan" if out.get("llm_plan_legal") else "LLM plan rejected"
    down = bool(out.get("llm_error")) and not out.get("llm_plan_legal")
    if down:
        verdict = "model not reachable (service down)"
    return (f"{verdict}; final plan: {out.get('final_source')}", out.get("cost_usd"),
            DOWN if down else (int(bool(out.get("llm_plan_legal"))), 1))


def read_a2(rows=None):
    rows = rows if rows is not None else _load(REPORTS / "rtl_agent_report.json")
    if not rows:
        return None, None, None
    ok = sum(bool(r.get("verified")) for r in rows)
    tries = sum(int(r.get("attempts") or 0) for r in rows)
    cut = sum(1 for r in rows if not r.get("verified") and r.get("stopped") == "llm_unavailable")
    finished = len(rows) - cut
    what = "designs" if rows and rows[0].get("suite") == "bench" else "operators"
    text = f"{ok}/{len(rows)} {what} verified ({tries} submissions)" + (f"; {cut} service down" if cut else "")
    return text, sum(r.get("cost_usd") or 0 for r in rows), (ok, finished) if finished else DOWN


def read_a2b():
    rows = _load(REPORTS / "rtl_bench_report.json")
    if not rows:
        return None, None, None
    return read_a2(rows)


def read_a3():
    s = _load(REPORTS / "eval_a3_summary.json")
    if s is None:
        return None, None, None
    if s.get("setup_error"):
        return f"not run: {str(s['setup_error'])[:90]}", s.get("cost_usd"), None
    text = (f"system {s['system_correct']}/{s['bugs']} correct; LLM {s['raw_correct']}/{s['answered']}, "
            f"{s['wrong_specific']} wrong specific cause(s)")
    if s.get("llm_down"):
        text += f"; {s['llm_down']} service down"
    return text, s.get("cost_usd"), (s["raw_correct"], s["answered"]) if s["answered"] else DOWN


def read_a4():
    s = _load(REPORTS / "eval_a4_summary.json")
    if s is None:
        return None, None, None
    if s.get("setup_error"):
        if s.get("llm_error"):
            return f"model not reachable (service down): {s['setup_error']}", s.get("cost_usd"), DOWN
        return f"not run: {s['setup_error']}", s.get("cost_usd"), None
    return (f"{s['either_detected']}/{s['bugs']} bugs caught; {len(s['only_generated'])} only by generated tests "
            f"({s['specs']} specs)"), s.get("cost_usd"), (s.get("generated_detected", s["either_detected"]), s["bugs"])


STEPS = [  # (name, task, x2c command, reader, report files it writes)
    ("A1", "partition + X2 schedule", ["agent", "a1"], read_a1, ["mapping_plan.json"]),
    ("A2", "Verilog for the fabric operators", ["agent", "a2", "--out-dir", str(OUT / "operators")], read_a2,
     ["rtl_agent_report.json"]),
    ("A2B", "Verilog: ALU, MAC, FIFO (bench)",
     ["agent", "a2", "--suite", "bench", "--out-dir", str(OUT / "bench")], read_a2b, ["rtl_bench_report.json"]),
    ("A3", "causes of 12 injected bugs", ["eval", "a3", "--unseen", "--holdout"], read_a3, ["eval_a3_summary.json"]),
    ("A4", "generated tests vs 13 planted bugs", ["eval", "a4"], read_a4, ["eval_a4_summary.json"]),
]


def run_step(args):
    """One agent command in its own process (its progress goes straight to the screen); returns the exit code."""
    return subprocess.run([sys.executable, "-m", "x2c.cli", *args]).returncode


def money(v):
    return f"${v:.3f}" if v else "-"


def table(rows):
    lines = [f"{'agent':5}  {'task':34}  {'result':72}  {'time':>6}  {'cost':>7}"]
    for r in rows:
        lines.append(f"{r['agent']:5}  {r['task']:34}  {r['result'][:72]:72}  {r['seconds']:>5}s  {money(r['cost_usd']):>7}")
    total_s, total_c = sum(r["seconds"] for r in rows), sum(r["cost_usd"] or 0 for r in rows)
    lines.append(f"{'TOTAL':5}  {'':34}  {'':72}  {total_s:>5}s  {money(total_c):>7}")
    return lines, total_c


SCORE_NAME = {"A1": "legal plan", "A2": "operators verified", "A2B": "bench designs verified", "A3": "model's own correct causes",
              "A4": "bugs caught by generated tests"}


def repeat_table(runs):
    """One line per agent over all runs: every run's score, the total, the rate and the range. Tasks the model never
    finished because the service was down are left out (shown as 'down' when a whole run had no answer); a run where the
    agent itself failed shows '-'. Both are counted, never hidden."""
    lines = [f"{'agent':5}  {'score':30}  {'each run':26}  {'total':>9}  {'rate':>5}  {'range':>9}  {'down':>4}  {'cost':>7}"]
    stats = []
    for name in [r["agent"] for r in runs[0]]:
        rows = [next(r for r in run if r["agent"] == name) for run in runs]
        scores = [r["score"] for r in rows]
        ok = [sc for sc in scores if isinstance(sc, tuple) and sc[1]]
        got, out_of = sum(sc[0] for sc in ok), sum(sc[1] for sc in ok)
        rates = [sc[0] / sc[1] for sc in ok]
        each = " ".join(f"{sc[0]}/{sc[1]}" if isinstance(sc, tuple) else (DOWN if sc == DOWN else "-") for sc in scores)
        outages = sum(1 for r in rows if r["score"] == DOWN or "service down" in r["result"])
        cost = sum(r["cost_usd"] or 0 for r in rows)
        rate = got / out_of if out_of else None
        lines.append(f"{name:5}  {SCORE_NAME.get(name, ''):30}  {each[:26]:26}  "
                     f"{(f'{got}/{out_of}' if out_of else '-'):>9}  {(f'{rate:.0%}' if rate is not None else '-'):>5}  "
                     f"{(f'{min(rates):.0%}-{max(rates):.0%}' if rates else '-'):>9}  {outages:>4}  {money(cost):>7}")
        stats.append({"agent": name, "score": SCORE_NAME.get(name),
                      "each_run": [list(sc) if isinstance(sc, tuple) else sc for sc in scores],
                      "total": [got, out_of], "rate": rate, "min_rate": min(rates) if rates else None,
                      "max_rate": max(rates) if rates else None, "runs_hit_by_outage": outages,
                      "failed_runs": sum(sc is None for sc in scores), "cost_usd": cost})
    total = sum(st["cost_usd"] for st in stats)
    lines.append(f"{'TOTAL':5}  {'':30}  {'':26}  {'':>9}  {'':>5}  {'':>9}  {'':>4}  {money(total):>7}")
    lines.append("down = runs hit by a service outage (busy / unreachable): those tasks are left out of total and rate")
    return lines, stats, total


def model_label(llm, model):
    """The model a run really uses, for the report and the history file name (not just 'the default')."""
    if llm == "mock":
        return "mock"
    if model:
        return model
    if llm == "openrouter":
        from x2c.agents.harness import DEFAULT_MODEL
        return os.environ.get("BM_LLM_MODEL") or DEFAULT_MODEL
    return os.environ.get("BM_GROQ_MODEL") or llm


def run_once(steps, extra):
    rows = []
    for name, task, cmd, reader, files in steps:
        for f in files:                                     # never report an older run's numbers
            (REPORTS / f).unlink(missing_ok=True)
        print(f"\n===== {name}: x2c {' '.join(cmd + extra)}", flush=True)
        t0 = time.time()
        code = run_step(cmd + extra)
        result, cost, score = reader()
        if result is None:
            result = f"FAILED (exit code {code}; see its output above)"
        elif code not in (0, None):
            result += f" [exit code {code}]"
        rows.append({"agent": name, "task": task, "command": "x2c " + " ".join(cmd + extra), "result": result,
                     "exit_code": code, "seconds": round(time.time() - t0), "cost_usd": cost, "score": score})
    return rows


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None, help="model name on OpenRouter, e.g. deepseek/deepseek-v3.2")
    ap.add_argument("--skip", default="", help="comma-separated agents to leave out, e.g. a3,a4")
    ap.add_argument("--repeat", type=int, default=1, help=f"run everything N times (1-{MAX_REPEAT}): scores per run, total, "
                                                           "rate and range; costs N times one run")
    a = ap.parse_args(argv)
    if not 1 <= a.repeat <= MAX_REPEAT:
        sys.exit(f"--repeat must be between 1 and {MAX_REPEAT}")
    if a.llm in KEYS and not os.environ.get(KEYS[a.llm]):
        sys.exit(f"{KEYS[a.llm]} is not set in this terminal. Load it first (. ~/.config/x2c/keys.env), or use --llm mock.")
    skip = {s.strip().upper() for s in a.skip.split(",") if s.strip()}
    steps = [s for s in STEPS if s[0] not in skip]
    label = model_label(a.llm, a.model)
    if a.llm == "mock":
        print("model: none (the no-model stand-ins): free, the same answers every run")
    else:
        cap = os.environ.get("BM_LLM_MAX_USD", "1.00")
        print(f"model: {label} via {a.llm} | this USES YOUR API KEY | "
              f"cap ${cap} per model task (BM_LLM_MAX_USD)"
              + (f" | {a.repeat} runs, so about {a.repeat}x the cost of one" if a.repeat > 1 else ""))
    extra = ["--llm", a.llm] + (["--model", a.model] if a.model else [])
    runs, blocks = [], []
    for i in range(a.repeat):
        if a.repeat > 1:
            print(f"\n########## run {i + 1}/{a.repeat} ##########", flush=True)
        rows = run_once(steps, extra)
        lines, _ = table(rows)
        print("\n" + "\n".join(lines))
        runs.append(rows)
        blocks.append((f"Run {i + 1}/{a.repeat}\n\n" if a.repeat > 1 else "") + "```text\n" + "\n".join(lines) + "\n```\n")
    stats = None
    if a.repeat > 1:
        rlines, stats, total = repeat_table(runs)
        print(f"\n===== across {a.repeat} runs (the score that depends on the model)\n" + "\n".join(rlines))
        blocks.append(f"Across {a.repeat} runs\n\n```text\n" + "\n".join(rlines) + "\n```\n")
    else:
        total = sum(r["cost_usd"] or 0 for r in runs[0])
    if a.llm != "mock":
        print(f"estimated total ${total:.3f}; the exact amount is on openrouter.ai/activity")
    OUT.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    summary = {"llm": a.llm, "model": label, "repeat": a.repeat, "rows": runs[-1], "runs": runs, "across_runs": stats,
               "total_cost_usd": total}
    report = (f"# Agents run: {a.llm}" + (f" ({label})" if a.llm != "mock" else "") + f", {stamp}"
              + (f", {a.repeat} runs" if a.repeat > 1 else "") + "\n\n" + "\n".join(blocks) +
              "\nCode decides every result (validator, Yosys vs NumPy, evidence rules, Python oracle); the model only "
              "proposes. Costs are estimates; the exact amounts are on openrouter.ai/activity.\n")
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT / "REPORT.md").write_text(report, encoding="utf-8")
    hist = OUT / "history"                                  # every run kept: a later run never overwrites these
    hist.mkdir(exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + "_" + re.sub(r"[^A-Za-z0-9.-]+", "-", label)
    n, k = name, 1
    while (hist / f"{n}.md").exists():
        k += 1
        n = f"{name}_{k}"
    (hist / f"{n}.md").write_text(report, encoding="utf-8")
    (hist / f"{n}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"report: {OUT / 'REPORT.md'} (a copy: {hist / (n + '.md')})")
    return 0 if all(r["exit_code"] in (0, None) for run in runs for r in run) else 1


if __name__ == "__main__":
    sys.exit(main())
