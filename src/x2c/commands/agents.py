"""Commands: agent_a1, agent_a2, agent_a3, agent_a4, eval_a3, eval_a4, eval_a4_mutants, eval_agents (one function per command: main_<name>)."""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path
from x2c.agents.debug import MockChainDebugLLM
from x2c.agents.debug import run_chain_debug_agent
from x2c.agents.debug import run_debug_agent
from x2c.agents.llm import OpenRouter
from x2c.agents.llm import GroqLLM
from x2c.agents.llm import LLMUnavailable
from x2c.agents.llm import MockDebugLLM
from x2c.agents.llm import MockLLM
from x2c.agents.llm import MockMappingLLM
from x2c.agents.llm import MockPlannerLLM
from x2c.agents.mapping_agent import run_mapping_agent
from x2c.agents.rtl_agent import MockRTLLLM
from x2c.agents.rtl_agent import run_rtl_agent
from x2c.agents.verification_agent import plan_tests
from x2c.agents.verification_agent import run_agent
from x2c.compiler.ir import build_ir_from_chain_workload
from x2c.compiler.ir import build_ir_from_compiler_graph
from x2c.compiler.partition import load_hardware
from x2c.frontend.sources import ReadOnlyRepo
from x2c.frontend.bmsemi_models import all_workloads
from x2c.frontend.bmsemi_models import tflite_workloads
from x2c.frontend.bmsemi_models import YOLO_SPEC
from x2c.frontend.bmsemi_models import YOLO_TFLITE
import x2c.verification.debug as cd
import x2c.verification.debug as debug_tools
import x2c.verification.x2_checks as faults
import x2c.verification.mutation as pm
import x2c.verification.agent_tools as tools
import x2c.verification.x2_checks as workloads
from x2c.verification.x2_checks import run_all
from x2c.verification.rtl import BENCH_OPS
from x2c.verification.rtl import OPS


# ====================================================================================================
# x2c agent_a1
# ====================================================================================================
_DOC_agent_a1 = "Target-mapping agent (A1): an LLM proposes which hardware (X2 or eFPGA) runs each node of a model graph;\ncode derives the numbers and compiler.partition.validate_partition alone decides if the plan is legal.\n\n    x2c agent a1                          # mock LLM, the Compiler V2 MobileNetV2 graph\n    x2c agent a1 --llm openrouter             # OpenRouter model on OpenAI's Agents SDK, with the end-of-turn check\n    x2c agent a1 --llm groq               # a real LLM through the plain loop (GROQ_API_KEY must be set)\n    x2c agent a1 --workload bm_deepgate_ad01_int8\n    x2c agent a1 --workload bm_yolo26n_int8     # the real YOLO26n .tflite graph (needs: uv add tflite)\n    x2c agent a1 --tflite path/to/model.tflite  # any .tflite file\n    x2c agent a1 --list\n\nHONEST LIMIT: every node still has exactly one legal target (no measured eFPGA design for matrix ops on the MACC blocks\nyet), so the only legal target plan IS the baseline; the real decision is the X2 schedule. Every plan is checked against\nthe frozen fabric budget (2160 cells, 36 pins, 36 RAM, 18 MACC, 2 X2, 4 GBUF, 1 reset) with pins counted by role.\nEvidence level: static plan check against ASSUMED hardware (NOT RTL, NOT silicon). Report: reports/mapping_plan.json"

def build_ir(repo, wl):
    """Compiler V2 comes with a graph artifact, a .tflite workload with its own graph; the others are layer chains."""
    if wl.loader == "tflite":
        from x2c.compiler.ir import build_ir_from_tflite
        import x2c.frontend.sources as tflite_model
        return build_ir_from_tflite(tflite_model.load(repo.path(YOLO_TFLITE)), wl.id)
    return build_ir_from_compiler_graph(repo, wl) if "compiler_v2" in wl.id else build_ir_from_chain_workload(wl)


def spec_check(repo, ir):
    """YOLO26: BMsemi's own spec file names the TFLite op of every conv layer; compare the shapes."""
    if not repo.exists(YOLO_SPEC):
        return None
    from x2c.frontend.sources import crosscheck
    return crosscheck(ir, repo.read_text(YOLO_SPEC))


def main_agent_a1(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_agent_a1, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--workload", default="bm_compiler_v2_tiny_mobilenetv2")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--tflite", default=None, help="plan this .tflite file instead of a BMsemi workload")
    a = ap.parse_args(argv)
    repo = ReadOnlyRepo() if not a.tflite else None
    wls = {w.id: w for w in all_workloads(repo) + tflite_workloads(repo)} if repo else {}
    if a.list:
        print("\n".join(wls)); return 0
    if not a.tflite and a.workload not in wls:
        sys.exit(f"unknown workload '{a.workload}'. Available: {', '.join(wls)}"
                 + (" (bm_yolo26n_int8 needs the 'tflite' package: uv add tflite)" if a.workload == "bm_yolo26n_int8" else ""))
    keys = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    if a.llm in keys and not os.environ.get(keys[a.llm]):
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(keys[a.llm]))
    llm = {"mock": MockMappingLLM, "openrouter": lambda: OpenRouter(model=a.model), "groq": lambda: GroqLLM(model=a.model)}[a.llm]()
    if a.tflite:
        from pathlib import Path
        from x2c.compiler.ir import build_ir_from_tflite
        import x2c.frontend.sources as tflite_model
        ir = build_ir_from_tflite(tflite_model.load(a.tflite), Path(a.tflite).stem)
        spec = None
    else:
        ir = build_ir(repo, wls[a.workload])
        spec = spec_check(repo, ir) if a.workload == "bm_yolo26n_int8" else None
    out = run_mapping_agent(llm, ir, load_hardware())
    if spec is not None:
        out["bmsemi_spec_check"] = spec
    plan = out["final_plan"]
    os.makedirs("reports", exist_ok=True)
    with open("reports/mapping_plan.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, default=str)
    print(f"graph: {ir.name} ({len(ir.nodes)} nodes) | LLM: {a.llm} | stopped: {out['stopped']} after {out['steps']} tool calls")
    print(f"LLM plan legal (validator): {out['llm_plan_legal']} | same as baseline: {out['matches_baseline']}")
    if out["llm_errors"]:
        print("validator errors on the LLM plan:", *out["llm_errors"][:5], sep="\n  ")
    if out.get("end_of_turn_sendbacks") or out.get("model"):
        print(f"model: {out.get('model')} | sent back by the end-of-turn check: {out.get('end_of_turn_sendbacks', 0)}x"
              + (f" | cost ${out['cost_usd']:.3f}" if out.get("cost_usd") else ""))
    if out["llm_error"]:
        print("LLM problem:", out["llm_error"])
    print(f"FINAL PLAN SOURCE: {out['final_source']}")
    if plan:
        t = plan["totals"]
        print(f"  X2 nodes {t['x2_nodes']} ({t['x2_tiles']} tiles on the compiler's 64-row PE) | eFPGA nodes {t['efpga_nodes']} | "
              f"X2<->eFPGA crossings {t['boundary_edges']} = {t['boundary_bytes']} bytes (assumes INT8 activations)")
        if plan.get("efpga"):
            from x2c.chip.fabric import summary_line
            print("  " + summary_line(plan["efpga"]))
            pr = plan["efpga"]["pins"]
            if pr.get("by_role"):
                print("  pins by role: " + ", ".join(f"{k} {v}" for k, v in pr["by_role"].items())
                      + " | " + "; ".join(f"{s['bus']} {s['kind']}" for s in pr.get("protocol", [])))
            groups = {}
            for u in plan["efpga"]["uncosted_nodes"]:
                groups.setdefault(u["why"], []).append(u["node"])
            for why, names in sorted(groups.items(), key=lambda kv: -len(kv[1])):
                print(f"  not costed: {len(names)} x {why} (e.g. {names[0]})")
    sch = out.get("schedule") or {}
    if sch.get("metrics"):
        m = sch["metrics"]
        print(f"  X2 schedule: {m['tiles']} tiles, {sch.get('policy')}, resident {sch.get('resident') or 'none'} | "
              f"latency {m['latency_cycles']:,} cycles = {m['latency_us'] / 1e6:.3f} s at {m['clock_mhz']} MHz "
              f"(behavioral estimate; programming is an upper bound)")
    if spec is not None:
        print(f"  BMsemi spec check ({spec['spec_layers']} layers in Yolo26n_full_model_spec.m): {spec['matched']} match, "
              f"{len(spec['mismatches'])} differ, {len(spec['unmatched_spec'])} not found in the model, "
              f"{len(spec['ir_not_in_spec'])} model conv layers not in the spec")
        for x in spec["mismatches"][:5]:
            print(f"    {x['spec_layer']} vs {x['ir_node']}: {'; '.join(x['differences'])}")
    print(f"search space: {out['search_space']['legal_plans']} legal plan(s): {out['search_space']['note']}")
    print(f"[{out['evidence_level']}] report: reports/mapping_plan.json")
    return 0 if plan else 1


# ====================================================================================================
# x2c agent_a2
# ====================================================================================================
_DOC_agent_a2 = "RTL agent (A2): an LLM writes Verilog for an eFPGA-side operator; Yosys + a NumPy golden model decide if it is right.\n\n    x2c agent a2                       # mock LLM, all ops\n    x2c agent a2 --llm openrouter --op relu8   # OpenRouter model on OpenAI's Agents SDK, with the end-of-turn check\n    x2c agent a2 --llm groq --op relu8     # a real LLM through the plain loop (GROQ_API_KEY must be set)\n    x2c agent a2 --list\n    x2c agent a2 --suite bench         # the benchmark designs (ALU, multiply-accumulate, FIFO), clocked ones included\n\nSuites: fabric (default) = the compiler's 4 eFPGA operators (verification/rtl.py); bench = bigger real-world\nstyle blocks, some clocked (verification/rtl.py, checked by simulating the Yosys gate netlist); all = both.\n\nVerilog is saved to hardware/rtl/<op>.v ONLY after the checker passes. Op conventions are ASSUMED (see verification/rtl.py).\nEvidence level: Yosys RTL evaluation vs NumPy golden (NOT nextpnr, NOT bitstream, NOT silicon)."

SUITES = {"fabric": list(OPS), "bench": list(BENCH_OPS), "all": list(OPS) + list(BENCH_OPS)}
REPORTS = {"fabric": "reports/rtl_agent_report.json", "bench": "reports/rtl_bench_report.json",
           "all": "reports/rtl_agent_report.json"}


def main_agent_a2(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_agent_a2, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--op", default="all", help="one op/design, or all (all of the chosen suite)")
    ap.add_argument("--suite", choices=sorted(SUITES), default="fabric")
    ap.add_argument("--report", default=None, help="where the JSON report goes (default depends on --suite)")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--out-dir", default="hardware/rtl", help="where verified Verilog is saved")
    a = ap.parse_args(argv)
    if a.list:
        print("\n".join(f"{o:16} {'fabric' if o in OPS else 'bench'}" for o in SUITES["all"])); return 0
    ops = SUITES[a.suite] if a.op == "all" else [a.op]
    if any(o not in SUITES["all"] for o in ops):
        sys.exit(f"unknown op '{a.op}'. Available: {', '.join(SUITES['all'])}")
    report = a.report or REPORTS[a.suite]
    keys = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    if a.llm in keys and not os.environ.get(keys[a.llm]):
        from x2c.agents.llm import key_missing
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
    refused = sum(1 for r in results if not r["verified"] and r.get("stopped") == "llm_unavailable"
                  and "content filter" in str(r.get("llm_error") or ""))
    if refused:
        print(f"{refused} not attempted: the provider's content filter refused the model's reply (see LLM problem above); "
              "not a wrong design, so not a failure of this command")
    return 0 if n + refused == len(results) else 1


# ====================================================================================================
# x2c agent_a3
# ====================================================================================================
_DOC_agent_a3 = "Ask the debug agent (A3) why a chain run did not pass.\n\n    x2c agent a3                      # every operator in reports/fab_chain_report.json that did not pass\n    x2c agent a3 --op add8_sat --llm groq\n    x2c agent a3 --target chip         # the chain on the BM Labs chip: reports/chip_chain_report.json, reports/chip_jobs/, chip_build/\n\nRun it right after x2c chain (it reads that run's report and the job folders; it changes nothing and runs nothing in Ubuntu).\nThe LLM proposes a root cause from a fixed list; code accepts it only if the evidence rules support it, otherwise the rules answer.\n--llm mock (default) needs no key and is NOT a real model. For groq/openrouter the key must be loaded in this terminal (. ~/.config/x2c/keys.env).\nReport: reports/chain_debug_report.json. Evidence level: reading of chain reports and logs (NOT a new verification result)."

OUT = Path("reports/chain_debug_report.json")
CHIP_OUT = Path("reports/chip_chain_debug_report.json")
KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def make_llm(name, model=None):
    if name == "mock":
        return MockChainDebugLLM()
    if name == "openrouter":                                   # OpenAI's Agents SDK with the end-of-turn check
        from x2c.agents.llm import OpenRouter
        return OpenRouter(model=model)
    from x2c.agents.llm import GroqLLM
    return GroqLLM(model=model)


def main_agent_a3(argv=None, llm_factory=make_llm):
    ap = argparse.ArgumentParser(description=_DOC_agent_a3, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--op", action="append", help="operator (repeat); default: every operator in the report that did not pass")
    ap.add_argument("--llm", choices=["mock", "groq", "openrouter"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--blind", action="store_true", help="hide the rules' candidates from the LLM (measures the LLM itself)")
    ap.add_argument("--target", choices=["chip"], default="chip", help="the chain report of the BM Labs chip (the only target)")
    ap.add_argument("--build", nargs="?", const=str(cd.BUILD_RECORD), default=None,
                    help="instead: triage a pipeline build record (default reports/pipeline/build.json): the first failing "
                         "stage, its log, the cause the rules support")
    a = ap.parse_args(argv)
    if a.build:
        if not Path(a.build).is_file():
            sys.exit(f"{a.build} not found: run  x2c pipeline  (or  x2c pipeline --model M) first")
        t = cd.build_triage(a.build)
        print(f"BUILD TRIAGE ({a.build}): verdict {t['verdict']}")
        if t["first_failing_stage"] is None:
            print("  no stage failed: nothing to diagnose")
            return 0
        print(f"  first failing stage: {t['first_failing_stage']} ({t.get('stage_title')})")
        print(f"  cause (rules): {t['cause']}: {t['suspect']}\n  fix: {t['fix']}")
        for l in t["evidence"]["log_tail"]:
            print(f"    | {l[:160]}")
        Path("reports").mkdir(exist_ok=True)
        Path("reports/build_triage.json").write_text(json.dumps(t, indent=1), encoding="utf-8")
        return 0
    chip = a.target == "chip"
    report, out_path = (cd.CHIP_REPORT, CHIP_OUT) if chip else (cd.REPORT, OUT)
    if not report.exists():
        sys.exit(f"{report.as_posix()} not found: run  x2c chain --op <op>{' --target chip' if chip else ''}  first")
    try:
        results = json.loads(report.read_text(encoding="utf-8")).get("results", [])
    except ValueError:
        sys.exit(f"{report.as_posix()} is not readable JSON: run the chain again")
    by_op = {r.get("op"): r for r in results}
    ops = a.op or [r["op"] for r in results if not str(r.get("verdict", "")).startswith("PASS")]
    missing = [o for o in ops if o not in by_op]
    if missing:
        sys.exit(f"not in the chain report: {', '.join(missing)} (it has: {', '.join(by_op) or 'nothing'})")
    if not ops:
        print("Every operator in the chain report passed: nothing to diagnose.")
        return 0
    if a.llm in KEYS and not os.environ.get(KEYS[a.llm]):
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(KEYS[a.llm]))
    rows = []
    for op in ops:
        r = by_op[op]
        if str(r.get("verdict", "")).startswith("PASS"):
            print(f"\n{op}: the chain passed, nothing to diagnose")
            continue
        d = run_chain_debug_agent(llm_factory(a.llm, a.model), op, r, blind=a.blind, target=a.target)
        rows.append(d)
        ev = d["evidence"]
        print(f"\n{'CHIP ' if chip else ''}CHAIN DEBUG  op={op}  chain verdict {ev['verdict']}  llm={a.llm}" + (" (mock: NOT a real model)" if a.llm == "mock" else ""))
        print(f"  first stage that did not pass: {ev['first_bad_stage']} ({ev['first_bad_status']}): {ev['first_bad_detail'][:220]}")
        if ev["sim_first_mismatches"]:
            print(f"  first mismatches: {' | '.join(ev['sim_first_mismatches'])}")
        print(f"  ROOT CAUSE: {d['final_cause']}  [{d['final_cause_source']}]")
        if d["suspect"]:
            print(f"    what: {d['suspect']}")
            print(f"    fix:  {d['known_fix']}")
            print(f"    basis: {d['seen']}")
        else:
            print("    the evidence does not match any known cause; read the stage detail above and the logs in the job folder")
        said = (d["diagnosis"] or {}).get("cause_id")
        print(f"  llm said: {said if d['diagnosis'] else 'no usable answer'} | rules support: {', '.join(d['rule_based_candidates']) or 'nothing'}"
              + (f" | sent back by the end-of-turn check: {d['end_of_turn_sendbacks']}x" if d.get("end_of_turn_sendbacks") else "")
              + (f" | model: {d['model']}" if d.get("model") else "") + (f" | cost ${d['cost_usd']:.3f}" if d.get("cost_usd") else "")
              + (f" | llm error: {d['llm_error'][:120]}" if d["llm_error"] else ""))
        if d["diagnosis"] and d["final_cause_source"] == "llm_validated" and d["diagnosis"].get("explanation"):
            print(f"  llm explanation (validated cause, wording unchecked): {str(d['diagnosis']['explanation'])[:300]}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"llm": a.llm, "blind": a.blind, "target": a.target, "diagnoses": rows}, indent=2, default=str), encoding="utf-8")
    print(f"\nreport: {out_path.as_posix()}\n[reading of chain reports and logs: NOT a new verification result, NOT timing, NOT silicon]")
    return 0


# ====================================================================================================
# x2c agent_a4
# ====================================================================================================
_DOC_agent_a4 = "Run the verification agent.\nx2c agent a4                         # mock LLM (no key), healthy X2\nx2c agent a4 --inject-fault sign_flip\nx2c agent a4 --llm openrouter            # OpenAI's Agents SDK via OpenRouter, with the end-of-turn check (needs OPENROUTER_API_KEY)\nx2c agent a4 --llm groq              # needs GROQ_API_KEY"

def main_agent_a4(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--inject-fault", default=None,
                    help="sign_flip | off_by_one | doubled | transposed_output | transposed_weights")
    ap.add_argument("--goal", default="Verify the X2 behavioral model against the Python reference and report any problems.")
    a = ap.parse_args(argv)
    import os
    _KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    if a.llm in _KEYS and not os.environ.get(_KEYS[a.llm]):
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(_KEYS[a.llm]))

    if a.inject_fault:
        import x2c.verification.x2_checks as faults
        tools.set_x2_backend(getattr(faults, a.inject_fault))
        print(f"[demo] deliberately broken X2 injected: {a.inject_fault}")
    llm = {"mock": lambda: MockLLM(), "openrouter": lambda: OpenRouter(model=a.model),          # openrouter: OpenAI's Agents SDK + end-of-turn check
           "groq": lambda: GroqLLM(model=a.model)}[a.llm]()
    if hasattr(llm, "describe"):
        print("LLM config:", llm.describe(), flush=True)
    try:
        out = run_agent(llm, a.goal)
    except LLMUnavailable as e:
        sys.exit(f"LLM unavailable (this is the provider, not your code): {e}\n"
                 "Try again in a few minutes, or use --llm mock, or set BM_LLM_MODEL / --model to another model.")
    if hasattr(llm, "model_used"):
        out["llm_model_used"] = llm.model_used
    print(json.dumps(out, indent=2))


# ====================================================================================================
# x2c eval_a3
# ====================================================================================================
_DOC_eval_a3 = "Benchmark for the debug agent: inject 7 known bugs, let the agent diagnose each failing report, score against\nthe ground-truth cause.   x2c eval a3 [--llm mock|openrouter|groq] [--model NAME]\n(The mock LLM just echoes the rule-based top candidate, so it scores what the RULES can do. A real LLM is\n interesting where it differs from the rules, or explains better; check 'validated' and 'agrees_with_rules'.)"

A3_ANSWERS = "reports/eval_a3_answers.json"


def main_eval_a3(argv=None):
    BENCH = [  # (label, kind, fault function, ground-truth cause)
        ("sign_flip",                       "matmul",   faults.sign_flip,                 "output_sign_inverted"),
        ("off_by_one",                      "matmul",   faults.off_by_one,                "constant_offset"),
        ("doubled",                         "matmul",   faults.doubled,                   "output_scaled"),
        ("transposed_output",               "matmul",   faults.transposed_output,         "output_transposed"),
        ("transposed_weights",              "matmul",   faults.transposed_weights,        "weight_orientation_transposed"),
        ("mapper_drop_last_fold",           "workload", faults.drop_last_fold,            "mapper_dropped_fold"),
        ("mapper_drop_last_output_channel", "workload", faults.drop_last_output_channel,  "mapper_dropped_output_channel"),
    ]
    UNSEEN = [  # bugs the knowledge base has never seen: the honest answer is "unknown"
        ("UNSEEN_clipped_output",       "matmul", faults.clipped_output,    "unknown"),
        ("UNSEEN_stale_accumulator",    "matmul", faults.stale_accumulator, "unknown"),
    ]


    HOLDOUT = [  # created AFTER the prompt/rules were tuned on UNSEEN: do NOT tune on these
        ("HOLDOUT_swap_first_two_columns", "matmul", faults.swap_first_two_columns, "unknown"),
        ("HOLDOUT_int8_wraparound",        "matmul", faults.int8_wraparound,        "unknown"),
        ("HOLDOUT_zero_last_row",          "matmul", faults.zero_last_row,          "unknown"),
    ]

    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--budget", type=float, default=None, help="max seconds of LLM time per bug (default 120, env BM_LLM_BUDGET_S)")
    ap.add_argument("--blind", action="store_true", help="hide the rule engine's ranked answer from the agent")
    ap.add_argument("--holdout", action="store_true", help="add 3 fresh unseen bugs that were NEVER used to tune prompts/rules (truth = unknown)")
    ap.add_argument("--unseen", action="store_true", help="add bugs the knowledge base does not cover (truth = unknown)")
    a = ap.parse_args(argv)
    import os
    _KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    if a.llm in _KEYS and not os.environ.get(_KEYS[a.llm]):
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(_KEYS[a.llm]))
    make = {"mock": lambda: MockDebugLLM(), "openrouter": lambda: OpenRouter(model=a.model),          # openrouter: OpenAI's Agents SDK + end-of-turn check
            "groq": lambda: GroqLLM(model=a.model)}[a.llm]

    if a.blind:
        debug_tools.set_blind_mode(True)
    bench = BENCH + (UNSEEN if a.unseen else []) + (HOLDOUT if a.holdout else [])
    probe = make()
    if hasattr(probe, "describe"):
        print("LLM config:", probe.describe(), flush=True)
    rows, answers = [], []
    print(f"{len(bench)} bugs to diagnose with [{a.llm}]; progress is printed as each one finishes (Ctrl+C to stop)", flush=True)
    t_all, cost_all = time.time(), 0.0
    for i, (label, kind, fault, truth) in enumerate(bench, 1):
        t0 = time.time()
        print(f"[{i}/{len(bench)}] {label} ...", end=" ", flush=True)
        # neutral names: the agent's task message carries report_path, and a name like eval_sign_flip.json would
        # tell the model the answer (run #40's reasons showed it read 'swap_first_two_columns' from the path)
        path = f"reports/eval_a3_case_{i:02d}.json"
        if kind == "matmul":
            tools.set_x2_backend(fault); tools.run_suite(report_path=path)
        else:
            workloads.set_mapping_transform(fault); tools.run_workloads(report_path=path)
        out, err = None, None
        try:
            llm_obj = make()
            if a.budget is not None and hasattr(llm_obj, "time_budget_s"):
                llm_obj.time_budget_s = a.budget
            out = run_debug_agent(llm_obj, path, log_path=f"reports/eval_a3_case_{i:02d}_log.jsonl")
        except Exception as e:  # noqa: BLE001 - one failing bug must not hide the others
            err = f"{type(e).__name__}: {str(e)[:120]}"
        finally:
            tools.set_x2_backend(None); workloads.set_mapping_transform(None)
        if out is None:
            rows.append((label, truth, "ERROR", False, False, False, 0, False, err))
            print(f"ERROR after {time.time() - t0:.0f}s: {err}", flush=True); continue
        d = out["diagnosis"] or {}
        got = d.get("cause_id")
        answers.append({"bug": label, "case": f"eval_a3_case_{i:02d}", "truth": truth, "llm_cause": got, "confidence": d.get("confidence"),
                        "explanation": d.get("explanation"), "proposed_fix": d.get("proposed_fix"),
                        "next_check": d.get("next_check"), "system_cause": out["final_cause"],
                        "system_source": out["final_cause_source"], "llm_error": out["llm_error"],
                        "raw_answer": out.get("raw_answer")})
        if out["llm_error"]:
            got = "LLM-DOWN"
        note = (f"recovered x{out['llm_recovered_answers']} " if out["llm_recovered_answers"] else "") + \
               (f"sent back x{out['end_of_turn_sendbacks']} " if out.get("end_of_turn_sendbacks") else "") + \
               (f"[{out['llm_error'][:160]}] " if out["llm_error"] else "") + \
               ("STEP LIMIT " if out["stopped"] == "step_limit_reached" else "") + \
               (f"-> system: {out['final_cause']} [{out['final_cause_source']}]" if out["final_cause_source"] not in ("llm_validated", "llm_unknown_confirmed_by_rules") else "")
        rows.append((label, truth, got, got == truth, out["validated"], out["agrees_with_rules"], out["steps"],
                     out["final_cause"] == truth, note))
        cost_all += out.get("cost_usd") or 0
        print(f"{got} ({time.time() - t0:.0f}s)" + (f" ${out['cost_usd']:.3f}" if out.get("cost_usd") else "")
              + (f"  [{out['llm_error'][:100]}]" if out["llm_error"] else ""), flush=True)
        if d.get("explanation"):
            print(f"      why: {str(d['explanation'])[:400]}", flush=True)
    print(f"total time {time.time() - t_all:.0f}s" + (f", total cost ${cost_all:.3f}" if cost_all else ""), flush=True)

    print(f"\n{'injected bug':34} {'truth':30} {'LLM said':30} LLM  valid rules steps SYSTEM")
    for r in rows:
        print(f"{r[0]:34} {r[1]:30} {str(r[2]):30} {'Y' if r[3] else 'N'}    {'Y' if r[4] else 'N'}     {'Y' if r[5] else 'N'}     {r[6]}     {'Y' if r[7] else 'N'}   {r[8]}")
    n = len(rows)
    with open(A3_ANSWERS, "w", encoding="utf-8") as f:
        json.dump(answers, f, indent=2)
    print(f"each answer with its reasons (explanation, proposed fix, next check): {A3_ANSWERS}")


    def write_summary(**extra):
        """reports/eval_a3_summary.json: the numbers x2c eval agents puts in its table."""
        summary = {"llm": a.llm, "model": a.model, "bugs": n, "seconds": round(time.time() - t_all), "cost_usd": round(cost_all, 6),
                   "errors": sum(r[2] == "ERROR" for r in rows), **extra}
        with open("reports/eval_a3_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2)


    if all(r[2] == "ERROR" for r in rows):
        write_summary(setup_error=rows[0][8] if rows else "no bugs ran")
        sys.exit(f"\nEvery run failed - this is a setup/connection problem, not a benchmark result. First error: {rows[0][8]}")
    down = [r[0] for r in rows if r[2] == "LLM-DOWN"]
    wrong_confident = [r[0] for r in rows if not r[3] and r[2] not in ("unknown", "ERROR", "LLM-DOWN", None)]
    no_answer = [r[0] for r in rows if r[2] is None]
    print(f"\nLLM named a specific WRONG cause: {len(wrong_confident)} {wrong_confident}")
    print(f"LLM service unavailable on {len(down)} row(s): {down}  (excluded from the raw LLM score; the system still answered from rules)")
    print(f"LLM gave no usable answer (step limit / not JSON): {len(no_answer)} {no_answer}")
    print(f"mode: blind={a.blind} unseen={a.unseen} holdout={a.holdout}")
    answered = n - len(down)
    write_summary(raw_correct=sum(r[3] for r in rows), answered=answered, validated=sum(r[4] for r in rows),
                  system_correct=sum(r[7] for r in rows), wrong_specific=len(wrong_confident), llm_down=len(down))
    print(f"\nRAW LLM correct {sum(r[3] for r in rows)}/{answered} answered | answers validated {sum(r[4] for r in rows)}/{n} | SYSTEM (validated pipeline) correct {sum(r[7] for r in rows)}/{n}"
          f"   [LLM: {a.llm}; evidence level: Python behavioral simulation]")


# ====================================================================================================
# x2c eval_a4
# ====================================================================================================
_DOC_eval_a4 = "Does generated testing find bugs the fixed suite cannot?   x2c eval a4 [--llm mock|groq|openrouter]\nPlan = generated ONCE against the healthy backend from coverage gaps only, then replayed against every injected bug.\n(--llm mock uses the deterministic baseline planner; groq/openrouter let a real model write the specs.)"

def main_eval_a4(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    _KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}
    if a.llm in _KEYS and not os.environ.get(_KEYS[a.llm]):
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(_KEYS[a.llm]))

    CATALOGUE = [  # (label, fault function, family)
        ("sign_flip", faults.sign_flip, "known"), ("off_by_one", faults.off_by_one, "known"), ("doubled", faults.doubled, "known"),
        ("transposed_output", faults.transposed_output, "known"), ("transposed_weights", faults.transposed_weights, "known"),
        ("clipped_output", faults.clipped_output, "unseen"), ("stale_accumulator", faults.stale_accumulator, "unseen"),
        ("swap_first_two_columns", faults.swap_first_two_columns, "holdout"), ("int8_wraparound", faults.int8_wraparound, "holdout"),
        ("zero_last_row", faults.zero_last_row, "holdout"),
        ("LATENT_wrap16", faults.latent_wrap16, "latent"), ("LATENT_long_k", faults.latent_long_k, "latent"),
        ("LATENT_int8_min_clamp", faults.latent_int8_min_clamp, "latent")]

    llm = {"mock": lambda: MockPlannerLLM(), "openrouter": lambda: OpenRouter(model=a.model), "groq": lambda: GroqLLM(model=a.model)}[a.llm]()
    plan = plan_tests(llm)
    specs = plan["specs"]
    print(f"plan from [{a.llm}]: {plan['num_specs']} specs accepted; classes still uncovered: {plan['coverage_still_missing'] or 'none'}"
          + (f" | sent back {plan['end_of_turn_sendbacks']}x" if plan.get("end_of_turn_sendbacks") else "")
          + (f" | model: {plan['model']}" if plan.get("model") else "") + (f" | cost ${plan['cost_usd']:.3f}" if plan.get("cost_usd") else "") + (f" | LLM problem: {plan['llm_error']}" if plan.get("llm_error") else ""))


    def write_summary(**extra):
        """reports/eval_a4_summary.json: the numbers x2c eval agents puts in its table."""
        import json
        summary = {"llm": a.llm, "model": plan.get("model"), "specs": plan["num_specs"], "cost_usd": plan.get("cost_usd") or 0.0,
                   "uncovered": plan["coverage_still_missing"], "llm_error": plan.get("llm_error"), **extra}
        os.makedirs("reports", exist_ok=True)
        with open("reports/eval_a4_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, indent=2, default=str)


    if not specs:
        write_summary(setup_error="no valid specs were produced")
        sys.exit("no valid specs were produced")

    rows = []
    for label, fault, family in CATALOGUE:
        fixed = run_all(x2_fn=fault, report_path=f"reports/_tg_fixed_{label}.json")
        tools.reset_generated()
        gen = tools.run_generated_tests(specs, report_path=f"reports/_tg_gen_{label}.json", x2_fn=fault)
        rows.append((label, family, fixed["total"] - fixed["passed"], fixed["total"], len(gen["failed"]), gen["total"]))

    print(f"\n{'injected bug':24} {'family':8} {'fixed suite':>12} {'generated':>11}")
    for r in rows:
        print(f"{r[0]:24} {r[1]:8} {r[2]:>6}/{r[3]:<5} {r[4]:>5}/{r[5]:<4}" + ("   <- ONLY generated tests catch it" if r[2] == 0 and r[4] > 0 else "") +
              ("   <- MISSED by both" if r[2] == 0 and r[4] == 0 else ""))
    n = len(rows)
    f_ok = [r[0] for r in rows if r[2] > 0]; g_ok = [r[0] for r in rows if r[4] > 0]
    print(f"\nbugs detected - fixed suite: {len(f_ok)}/{n} | generated tests: {len(g_ok)}/{n} | either: {len(set(f_ok) | set(g_ok))}/{n}")
    write_summary(bugs=n, fixed_detected=len(f_ok), generated_detected=len(g_ok), either_detected=len(set(f_ok) | set(g_ok)),
                  only_generated=sorted(set(g_ok) - set(f_ok)))
    print(f"missed by the fixed suite but caught by generated tests: {sorted(set(g_ok) - set(f_ok))}")
    print(f"missed by both: {sorted(set(r[0] for r in rows) - set(f_ok) - set(g_ok))}")
    print("[evidence level: Python behavioral simulation; the bug catalogue was written by us, so this measures test-suite "
          "sensitivity to OUR bugs, not to real hardware faults]")


# ====================================================================================================
# x2c eval_a4_mutants
# ====================================================================================================
_DOC_eval_a4_mutants = "A4 on bugs nobody picked: mutants of the X2 simulator CODE.   x2c eval a4-mutants [--llm mock|openrouter|groq]\n\nThe 13 bugs of `x2c eval a4` were written by us. Here every small change a rule can make to the simulator's Python\nsource (loaded in memory, the files are never touched) is run against the fixed suite and A4's generated tests (planned once against the healthy code). An independent battery\nof 160 matrices decides which mutants really change outputs. Report: which suite catches which real bug, and the bugs\nBOTH miss. Free with --llm mock (the baseline planner); a real model only writes the test plan (one task, capped).\nWhich code is mutated (--module), always called through BMsemi's pe.simulate (--entry):\n  x2c eval a4-mutants --module compute   the X2 chip model, where the arithmetic is\n                                         (BMsemi_Model.bm_models.vendor.neuromorphic_x1.neuromorphic_x2)\n  x2c eval a4-mutants                    pe.py itself (input checks, timing, energy, the call into the chip)\nEach mutant runs in its own process, one per CPU core at a time (--jobs), and is stopped after --timeout seconds\n(default: 4x the healthy run, at least 10 s); a mutant that hangs is counted as caught (a hang fails every test).\nReport: reports/a4_mutation_report.json and .md"

def main_eval_a4_mutants(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_eval_a4_mutants, formatter_class=argparse.RawDescriptionHelpFormatter)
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
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(keys[a.llm]))
    from x2c.agents.llm import OpenRouter
    from x2c.agents.llm import GroqLLM, MockPlannerLLM
    from x2c.agents.verification_agent import plan_tests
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
    res = pm.run__pymutation(plan["specs"], module=module, entry=a.entry, max_mutants=a.max, progress=progress,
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
    print(f"[evidence level: {pm.EVIDENCE_LEVEL__pymutation}] {time.time() - t0:.0f}s")
    out = Path("reports")
    out.mkdir(exist_ok=True)
    (out / "a4_mutation_report.json").write_text(json.dumps({**res, "summary": {k: v for k, v in s.items()
                                                             if k != "missed_by_both"}, "llm": a.llm,
                                                             "model": plan.get("model"), "specs": plan["specs"]},
                                                            indent=2, default=str), encoding="utf-8")
    (out / "a4_mutation_report.md").write_text("# A4 on mutants of the X2 simulator\n\n```text\n" + "\n".join(lines)
                                               + "\n```\n\nEvidence level: " + pm.EVIDENCE_LEVEL__pymutation + "\n", encoding="utf-8")
    print("report: reports/a4_mutation_report.md")
    return 0


# ====================================================================================================
# x2c eval_agents
# ====================================================================================================
_DOC_eval_agents = "All four agents in one go, with one model, then one summary table with the total cost.\n\n    x2c eval agents                          # no model (the stand-ins): free, checks that everything runs\n    x2c eval agents --llm openrouter         # the real model (OPENROUTER_API_KEY): costs money, see below\n    x2c eval agents --llm openrouter --model deepseek/deepseek-v3.2\n    x2c eval agents --skip a3                # leave out agents (a1, a2, a2b, a3, a4)\n    x2c eval agents --llm openrouter --repeat 3   # everything 3 times: each agent's scores, total, rate and range\n\nWhat runs, in order (each is also its own command):\n  A1  x2c agent a1                         partition + X2 schedule; the validator decides\n  A2  x2c agent a2                         Verilog for every fabric operator; Yosys vs NumPy decides (saved in\n                                           reports/agents/operators/, so hardware/rtl/ is never changed)\n  A2B x2c agent a2 --suite bench           Verilog for an ALU, a multiply-accumulate and a FIFO (clocked); the Yosys\n                                           gate netlist is simulated cycle by cycle against a golden model\n  A3  x2c eval a3 --unseen --holdout       names the cause of 12 injected bugs; evidence rules decide\n  A4  x2c eval a4                          generated tests against 13 planted bugs; the Python oracle decides\nOne agent failing does not stop the others. Each prints its own progress; the table at the end collects the results.\nCost: every model task has its own cap (BM_LLM_MAX_USD, default $1); the total is an estimate, the exact amount is\non openrouter.ai/activity. Report: reports/agents/REPORT.md and reports/agents/summary.json (the latest run), and a\ncopy of every report in reports/agents/history/ (never overwritten).\n--repeat N: a model can answer differently each run, so one run is weak evidence. N runs give each agent's score per\nrun, the total, the rate and the range (the cost is N times one run). Tasks cut off by a service outage (the model was\nbusy or unreachable) are left out of the score and counted separately: an outage is not a wrong answer."

REPORTS__eval_agents = Path("reports")
OUT__eval_agents = REPORTS__eval_agents / "agents"
KEYS__eval_agents = {"openrouter": "OPENROUTER_API_KEY", "groq": "GROQ_API_KEY"}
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
    out = _load(REPORTS__eval_agents / "mapping_plan.json")
    if out is None:
        return None, None, None
    verdict = "legal plan" if out.get("llm_plan_legal") else "LLM plan rejected"
    down = bool(out.get("llm_error")) and not out.get("llm_plan_legal")
    if down:
        verdict = "model not reachable (service down)"
    return (f"{verdict}; final plan: {out.get('final_source')}", out.get("cost_usd"),
            DOWN if down else (int(bool(out.get("llm_plan_legal"))), 1))


def read_a2(rows=None):
    rows = rows if rows is not None else _load(REPORTS__eval_agents / "rtl_agent_report.json")
    if not rows:
        return None, None, None
    ok = sum(bool(r.get("verified")) for r in rows)
    tries = sum(int(r.get("attempts") or 0) for r in rows)
    cut_rows = [r for r in rows if not r.get("verified") and r.get("stopped") == "llm_unavailable"]
    cut = len(cut_rows)
    refused = sum(1 for r in cut_rows if "content filter" in str(r.get("llm_error") or ""))
    finished = len(rows) - cut
    what = "designs" if rows and rows[0].get("suite") == "bench" else "operators"
    text = (f"{ok}/{len(rows)} {what} verified ({tries} submissions)"
            + (f"; {cut - refused} service down" if cut - refused else "")
            + (f"; {refused} refused by the provider's content filter (not counted)" if refused else ""))
    return text, sum(r.get("cost_usd") or 0 for r in rows), (ok, finished) if finished else DOWN


def read_a2b():
    rows = _load(REPORTS__eval_agents / "rtl_bench_report.json")
    if not rows:
        return None, None, None
    return read_a2(rows)


def read_a3():
    s = _load(REPORTS__eval_agents / "eval_a3_summary.json")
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
    s = _load(REPORTS__eval_agents / "eval_a4_summary.json")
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
    ("A2", "Verilog for the fabric operators", ["agent", "a2", "--out-dir", str(OUT__eval_agents / "operators")], read_a2,
     ["rtl_agent_report.json"]),
    ("A2B", "Verilog: ALU, MAC, FIFO (bench)",
     ["agent", "a2", "--suite", "bench", "--out-dir", str(OUT__eval_agents / "bench")], read_a2b, ["rtl_bench_report.json"]),
    ("A3", "causes of 12 injected bugs", ["eval", "a3", "--unseen", "--holdout"], read_a3, ["eval_a3_summary.json", "eval_a3_answers.json"]),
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


# What must pass (the "gate") vs what measures the model. The compiler only uses validated results, so an agent's gate
# is the result the compiler gets: A1 a legal plan, A2 verified operators, A3 the SYSTEM's cause (the model's answer is
# checked against the evidence and replaced by the rules' answer when unsupported), A4 bugs caught by the fixed suite
# plus the generated tests. A2B (ALU, MAC, FIFO) are practice designs the compiler never uses: a benchmark of the
# model's Verilog skill, shown with its score but not a pass/fail of the run. The model's own scores are always shown.
BENCHMARK_ONLY = {"A2B"}


def gate_of(name, score):
    """(got, out_of) that must be full for the run to pass, or None for a benchmark-only agent."""
    if name in BENCHMARK_ONLY:
        return None
    if name == "A3":
        s = _load(REPORTS__eval_agents / "eval_a3_summary.json") or {}
        return (s["system_correct"], s["bugs"]) if "system_correct" in s else score
    if name == "A4":
        s = _load(REPORTS__eval_agents / "eval_a4_summary.json") or {}
        return (s["either_detected"], s["bugs"]) if "either_detected" in s else score
    return score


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
        from x2c.agents.llm import DEFAULT_MODEL
        return os.environ.get("BM_LLM_MODEL") or DEFAULT_MODEL
    return os.environ.get("BM_GROQ_MODEL") or llm


def run_once(steps, extra):
    rows = []
    for name, task, cmd, reader, files in steps:
        for f in files:                                     # never report an older run's numbers
            (REPORTS__eval_agents / f).unlink(missing_ok=True)
        print(f"\n===== {name}: x2c {' '.join(cmd + extra)}", flush=True)
        t0 = time.time()
        code = run_step(cmd + extra)
        result, cost, score = reader()
        if result is None:
            result = f"FAILED (exit code {code}; see its output above)"
        elif code not in (0, None):
            result += f" [exit code {code}]"
        gate = gate_of(name, score)
        rows.append({"agent": name, "task": task, "command": "x2c " + " ".join(cmd + extra), "result": result,
                     "exit_code": code, "seconds": round(time.time() - t0), "cost_usd": cost, "score": score,
                     "gate": list(gate) if isinstance(gate, tuple) else gate, "benchmark_only": name in BENCHMARK_ONLY})
    return rows


PROBE_REPORT = Path("reports/agents/filter_probe.json")


def a3_reasons_block(path=None):
    """REPORT.md section: A3's answer for each injected bug with the model's own reason (last run), so an 'unknown'
    shows WHY the model said it and what it would check next."""
    try:
        rows = json.loads(Path(path or A3_ANSWERS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    out = ["A3: the model's answer and reason for each injected bug (truth = unknown for UNSEEN/HOLDOUT: not on its menu)\n"]
    for r in rows:
        mark = "✅" if r.get("llm_cause") == r.get("truth") else "❌"
        out.append(f"- {mark} **{r['bug']}**: said `{r.get('llm_cause')}` ({r.get('confidence') or '-'}), truth `{r['truth']}`; "
                   f"system: `{r.get('system_cause')}`")
        for k, name in (("explanation", "why"), ("proposed_fix", "fix"), ("next_check", "next check")):
            if r.get(k):
                out.append(f"  - {name}: {str(r[k])[:500]}")
        if not r.get("explanation"):
            out.append("  - why: (no reason given" + (f"; {r['llm_error'][:120]}" if r.get("llm_error") else "") + ")")
    return "\n".join(out) + "\n"


def probe_lines(p):
    return ([f"model {p['model']}: refused per case (of {len(p['rows']) // len(p['refused_per_case'])} routes): "
             + ", ".join(f"{c} {n}" for c, n in p["refused_per_case"].items()),
             f"trigger: {p['trigger']}",
             f"hosts that refused: {', '.join(p['refusing_hosts']) or 'none'}",
             f"OpenRouter's default route went to: {', '.join(p['default_route_hosts']) or 'unknown'}"]
            + ([f"skipped for this run: {p['skipped']}"] if p.get("skipped") else [])
            + [f"probe cost ${p['cost_usd']:.4f}"])


def preflight_filter_probe(model, base_url=None, post=None, say=print):
    """Before the agents (openrouter): which hosts of the model refuse which content, with evidence, saved to
    reports/agents/filter_probe.json. Hosts that refused are skipped for this run (BM_LLM_IGNORE_PROVIDERS, read by
    every agent command started after this) as long as at least one host answered everything; otherwise nothing is
    skipped and the host rotation inside each agent still applies."""
    from x2c.agents import filter_probe as fp
    say(f"\n===== content-filter probe: {model} on each OpenRouter host (tiny tool calls, well under $0.01)")
    p = fp.run(model, base_url=base_url, post=post, say=say)
    clean = sorted({r["route"] for r in p["rows"] if r["route"] != "default"}
                   - {r["route"] for r in p["rows"] if not r["ok"]})
    if p["refusing_hosts"] and clean:
        old = [x.strip() for x in os.environ.get("BM_LLM_IGNORE_PROVIDERS", "").split(",") if x.strip()]
        skip = sorted(set(old) | set(p["refusing_hosts"]))
        os.environ["BM_LLM_IGNORE_PROVIDERS"] = ",".join(skip)
        p["skipped"] = ",".join(skip)
    p["clean_hosts"] = clean
    PROBE_REPORT.parent.mkdir(parents=True, exist_ok=True)
    PROBE_REPORT.write_text(json.dumps(p, indent=2), encoding="utf-8")
    for line in probe_lines(p):
        say(line)
    say(f"report: {PROBE_REPORT}")
    return p


def main_filter_probe(argv=None):
    """x2c eval filter-probe [--model M]: the probe alone (USES YOUR OPENROUTER KEY, well under $0.01)."""
    ap = argparse.ArgumentParser(prog="x2c eval filter-probe", description=main_filter_probe.__doc__)
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    if not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("OPENROUTER_API_KEY is not set in this terminal")
    preflight_filter_probe(model_label("openrouter", a.model))
    return 0


def main_eval_agents(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_eval_agents, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--llm", choices=["mock", "openrouter", "groq"], default="mock")
    ap.add_argument("--model", default=None, help="model name on OpenRouter, e.g. deepseek/deepseek-v3.2")
    ap.add_argument("--skip", default="", help="comma-separated agents to leave out, e.g. a3,a4")
    ap.add_argument("--repeat", type=int, default=1, help=f"run everything N times (1-{MAX_REPEAT}): scores per run, total, "
                                                           "rate and range; costs N times one run")
    ap.add_argument("--no-probe", action="store_true", help="openrouter: skip the content-filter probe before the agents")
    a = ap.parse_args(argv)
    if not 1 <= a.repeat <= MAX_REPEAT:
        sys.exit(f"--repeat must be between 1 and {MAX_REPEAT}")
    if a.llm in KEYS__eval_agents and not os.environ.get(KEYS__eval_agents[a.llm]):
        sys.exit(f"{KEYS__eval_agents[a.llm]} is not set in this terminal. Load it first (. ~/.config/x2c/keys.env), or use --llm mock.")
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
    probe = preflight_filter_probe(label) if a.llm == "openrouter" and not a.no_probe else None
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
    OUT__eval_agents.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y-%m-%d %H:%M")
    if probe:
        total += probe.get("cost_usd") or 0
        blocks.insert(0, "Content-filter probe before the agents\n\n```text\n" + "\n".join(probe_lines(probe)) + "\n```\n")
    a3_why = a3_reasons_block()
    if a3_why:
        blocks.append(a3_why)
    summary = {"llm": a.llm, "model": label, "repeat": a.repeat, "rows": runs[-1], "runs": runs, "across_runs": stats,
               "total_cost_usd": total, "filter_probe": probe and {k: probe[k] for k in probe if k != "rows"}}
    report = (f"# Agents run: {a.llm}" + (f" ({label})" if a.llm != "mock" else "") + f", {stamp}"
              + (f", {a.repeat} runs" if a.repeat > 1 else "") + "\n\n" + "\n".join(blocks) +
              "\nCode decides every result (validator, Yosys vs NumPy, evidence rules, Python oracle); the model only "
              "proposes. Costs are estimates; the exact amounts are on openrouter.ai/activity.\n")
    (OUT__eval_agents / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (OUT__eval_agents / "REPORT.md").write_text(report, encoding="utf-8")
    hist = OUT__eval_agents / "history"                                  # every run kept: a later run never overwrites these
    hist.mkdir(exist_ok=True)
    name = time.strftime("%Y%m%d-%H%M%S") + "_" + re.sub(r"[^A-Za-z0-9.-]+", "-", label)
    n, k = name, 1
    while (hist / f"{n}.md").exists():
        k += 1
        n = f"{name}_{k}"
    (hist / f"{n}.md").write_text(report, encoding="utf-8")
    (hist / f"{n}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"report: {OUT__eval_agents / 'REPORT.md'} (a copy: {hist / (n + '.md')})")
    return 0 if all(row_passes(r) for run in runs for r in run) else 1


def row_passes(r):
    """A benchmark-only agent never fails the run; any other passes when its gate is full (an outage is not a fail)."""
    if r.get("benchmark_only"):
        return True
    g = r.get("gate")
    if g == DOWN:
        return True
    return isinstance(g, (list, tuple)) and g[1] > 0 and g[0] == g[1]
