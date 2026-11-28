"""
RTL agent (A2): an LLM writes Verilog for an eFPGA-side operator; Yosys + a NumPy golden model decide if it is right.

    x2c agent a2                       # mock LLM, all ops
    x2c agent a2 --llm openrouter --op relu8   # OpenRouter model on OpenAI's Agents SDK, with the end-of-turn check
    x2c agent a2 --llm groq --op relu8     # a real LLM through the plain loop (GROQ_API_KEY must be set)
    x2c agent a2 --list
    x2c agent a2 --suite bench         # the benchmark designs (ALU, multiply-accumulate, FIFO), clocked ones included

Suites: fabric (default) = the compiler's 4 eFPGA operators (verification/rtl_check.py); bench = bigger real-world
style blocks, some clocked (verification/rtl_bench.py, checked by simulating the Yosys gate netlist); all = both.

Verilog is saved to hardware/operators/<op>.v ONLY after the checker passes. Op conventions are ASSUMED (see verification/rtl_check.py).
Evidence level: Yosys RTL evaluation vs NumPy golden (NOT nextpnr, NOT bitstream, NOT silicon).
"""
import argparse
import json
import os
import sys

from x2c.agents.harness import OpenRouter
from x2c.agents.llm_client import GroqLLM
from x2c.agents.rtl_agent import MockRTLLLM, run_rtl_agent
from x2c.verification.rtl_bench import BENCH_OPS
from x2c.verification.rtl_check import OPS

SUITES = {"fabric": list(OPS), "bench": list(BENCH_OPS), "all": list(OPS) + list(BENCH_OPS)}
REPORTS = {"fabric": "reports/rtl_agent_report.json", "bench": "reports/rtl_bench_report.json",
           "all": "reports/rtl_agent_report.json"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--op", default="all", help="one op/design, or all (all of the chosen suite)")
    ap.add_argument("--suite", choices=sorted(SUITES), default="fabric")
    ap.add_argument("--report", default=None, help="where the JSON report goes (default depends on --suite)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out-dir", default="hardware/operators", help="where verified Verilog is saved")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(f"{o:16} {'fabric' if o in OPS else 'bench'}" for o in SUITES["all"])); return 0
    ops = SUITES[a.suite] if a.op == "all" else [a.op]
    if any(o not in SUITES["all"] for o in ops):
        sys.exit(f"unknown op '{a.op}'. Available: {', '.join(SUITES['all'])}")
    report = a.report or REPORTS[a.suite]
    keys = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    if a.llm in keys and not os.environ.get(keys[a.llm]):
        from x2c.agents.llm_client import key_missing
        sys.exit(key_missing(keys[a.llm]))
    results = []
    for op in ops:
        llm = {"mock": lambda: MockRTLLLM(op), "openrouter": lambda: OpenRouter(model=a.model), "groq": lambda: GroqLLM(model=a.model)}[a.llm]()
        r = run_rtl_agent(llm, op, out_dir=a.out_dir)
        results.append(r)
        tag = "VERIFIED" if r["verified"] else "NOT VERIFIED"
        print(f"{op:16} {tag:13} attempts={r['attempts']} draft_tests={r.get('draft_tests', 0)} vectors={r['vectors']} stopped={r['stopped']}"
              + (f" | last: {r['last_stage']}: {r['last_errors'][0]}" if not r["verified"] and r["last_errors"] else "")
              + (f" | sent back {r['end_of_turn_sendbacks']}x" if r.get("end_of_turn_sendbacks") else "")
              + (f" | model: {r['model']}" if r.get("model") else "")
              + (f" | cost ${r['cost_usd']:.3f}" if r.get("cost_usd") else "")
              + (f" | LLM problem: {r['llm_error']}" if r["llm_error"] else "")
              + (f" | last attempt kept in {r['failed_attempt_path']}" if r.get("failed_attempt_path") else ""))
    os.makedirs("reports", exist_ok=True)
    with open(report, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    n = sum(r["verified"] for r in results)
    cost = sum(r.get("cost_usd") or 0 for r in results)
    what = "designs" if a.suite == "bench" else "operators"
    print(f"{n}/{len(results)} {what} verified | LLM: {a.llm}" + (f" | total cost ${cost:.3f}" if cost else "")
          + f" | report: {report}")
    print(f"[{results[0]['evidence_level']}]" if results else "")
    return 0 if n == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
