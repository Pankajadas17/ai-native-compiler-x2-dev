"""
A4 on bugs nobody picked: mutants of the X2 simulator CODE.   x2c eval a4-mutants [--llm mock|openrouter|groq]

The 13 bugs of `x2c eval a4` were written by us. Here every small change a rule can make to the simulator's Python
source (loaded in memory, the files are never touched) is run against the fixed suite and A4's generated tests (planned once against the healthy code). An independent battery
of 160 matrices decides which mutants really change outputs. Report: which suite catches which real bug, and the bugs
BOTH miss. Free with --llm mock (the baseline planner); a real model only writes the test plan (one task, capped).
Which code is mutated (--module), always called through BMsemi's pe.simulate (--entry):
  x2c eval a4-mutants --module compute   the X2 chip model, where the arithmetic is
                                         (BMsemi_Model.bm_models.vendor.neuromorphic_x1.neuromorphic_x2)
  x2c eval a4-mutants                    pe.py itself (input checks, timing, energy, the call into the chip)
Each mutant runs in its own process, one per CPU core at a time (--jobs), and is stopped after --timeout seconds
(default: 4x the healthy run, at least 10 s); a mutant that hangs is counted as caught (a hang fails every test).
Report: reports/a4_mutation_report.json and .md
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

from x2c.verification import pymutation as pm


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock", help="who writes A4's test plan")
    ap.add_argument("--model", default=None)
    ap.add_argument("--max", type=int, default=150, help="at most this many mutants, spread evenly (0 = all)")
    ap.add_argument("--module", default=None, help="the module to mutate ('compute' = the X2 chip model); "
                                                  "default: the entry's own module")
    ap.add_argument("--entry", default=pm.ENTRY, help="module:function the X2 adapter calls")
    ap.add_argument("--jobs", type=int, default=None, help="mutants at a time (default: one per CPU core)")
    ap.add_argument("--timeout", type=float, default=None,
                    help="stop a mutant after this many seconds (default: 4x the healthy run, at least 10)")
    a = ap.parse_args(argv)
    keys = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    if a.llm in keys and not os.environ.get(keys[a.llm]):
        from x2c.agents.llm_client import key_missing
        sys.exit(key_missing(keys[a.llm]))
    from x2c.agents.harness import OpenRouter
    from x2c.agents.llm_client import GroqLLM, MockPlannerLLM
    from x2c.agents.test_agent import plan_tests
    llm = {"mock": MockPlannerLLM, "openrouter": lambda: OpenRouter(model=a.model),
           "groq": lambda: GroqLLM(model=a.model)}[a.llm]()
    t0 = time.time()
    plan = plan_tests(llm)
    if not plan["specs"]:
        sys.exit(f"A4 produced no valid test specs ({plan.get('llm_error') or 'see the log'})")
    print(f"A4 plan from [{a.llm}]: {plan['num_specs']} specs" + (f" | cost ${plan['cost_usd']:.3f}" if plan.get("cost_usd") else ""))

    def progress(i, n, row):
        stop = f"  [{row['stopped']}]" if row.get("stopped") else ""
        print(f"  [{i}/{n}] {row['cls']:26} {row['rule']:20} line {row['line']:<4} {row['code'][:60]}{stop}", flush=True)
    module = pm.COMPUTE if a.module == "compute" else a.module
    res = pm.run(plan["specs"], module=module, entry=a.entry, max_mutants=a.max, progress=progress,
                 jobs=a.jobs, timeout_s=a.timeout, log=print)
    s = pm.summarize(res["rows"])
    real = s["real_bugs"]
    pct = (lambda k: f"{k}/{real} ({k / real:.0%})" if real else "-")
    lines = [f"mutants of {res['module']} (called through {res['entry']}): {res['mutants_run']} run of "
             f"{res['mutants_total']}",
             f"  invalid {s['invalid']} | no output change {s['no_change']} (left out) | real bugs {real}",
             f"  caught by the fixed suite      {pct(s['fixed_caught'])}",
             f"  caught by A4's generated tests {pct(s['generated_caught'])}",
             f"  caught by either               {pct(s['either_caught'])}",
             f"  only the generated tests: {s['only_generated']} | only the fixed suite: {s['only_fixed']} | "
             f"missed by both: {len(s['missed_by_both'])}",
             f"  stopped: {s['hangs']} hung (after {res['timeout_seconds']:.0f}s), {s['crashes']} crashed "
             f"(both counted as caught: they fail every test) | {res['jobs']} at a time, "
             f"healthy run {res['healthy_seconds']:.1f}s"]
    print("\n" + "\n".join(lines))
    for r in s["missed_by_both"]:
        ex = r["example"]
        print(f"  MISSED: line {r['line']} {r['rule']}: {r['code'][:80]}\n          differs on battery case "
              f"{r['battery_case']}: A {len(ex['A'])}x{len(ex['A'][0])}, B {len(ex['B'])}x{len(ex['B'][0])}")
    print(f"[evidence level: {pm.EVIDENCE_LEVEL}] {time.time() - t0:.0f}s")
    out = Path("reports")
    out.mkdir(exist_ok=True)
    (out / "a4_mutation_report.json").write_text(json.dumps({**res, "summary": {k: v for k, v in s.items()
                                                             if k != "missed_by_both"}, "llm": a.llm,
                                                             "model": plan.get("model"), "specs": plan["specs"]},
                                                            indent=2, default=str), encoding="utf-8")
    (out / "a4_mutation_report.md").write_text("# A4 on mutants of the X2 simulator\n\n```text\n" + "\n".join(lines)
                                               + "\n```\n\nEvidence level: " + pm.EVIDENCE_LEVEL + "\n", encoding="utf-8")
    print("report: reports/a4_mutation_report.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
