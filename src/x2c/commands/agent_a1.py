"""
Target-mapping agent (A1): an LLM proposes which hardware (X2 or eFPGA) runs each node of a model graph;
code derives the numbers and compiler.partition.validate_partition alone decides if the plan is legal.

    x2c agent a1                          # mock LLM, the Compiler V2 MobileNetV2 graph
    x2c agent a1 --llm openrouter             # OpenRouter model on OpenAI's Agents SDK, with the end-of-turn check
    x2c agent a1 --llm groq               # a real LLM through the plain loop (GROQ_API_KEY must be set)
    x2c agent a1 --workload bm_deepgate_ad01_int8
    x2c agent a1 --workload bm_yolo26n_int8     # the real YOLO26n .tflite graph (needs: uv add tflite)
    x2c agent a1 --tflite path/to/model.tflite  # any .tflite file
    x2c agent a1 --list

HONEST LIMIT: every node still has exactly one legal target (no measured eFPGA design for matrix ops on the MACC blocks
yet), so the only legal target plan IS the baseline; the real decision is the X2 schedule. Every plan is checked against
the frozen fabric budget (2160 cells, 36 pins, 36 RAM, 18 MACC, 2 X2, 4 GBUF, 1 reset) with pins counted by role.
Evidence level: static plan check against ASSUMED hardware (NOT RTL, NOT silicon). Report: reports/mapping_plan.json
"""
import argparse
import json
import os
import sys

from x2c.agents.harness import OpenRouter
from x2c.agents.llm_client import GroqLLM, MockMappingLLM
from x2c.agents.mapping_agent import run_mapping_agent
from x2c.compiler.ir_builder import build_ir_from_chain_workload, build_ir_from_compiler_graph
from x2c.compiler.partition import load_hardware
from x2c.inputs.bmsemi_source import ReadOnlyRepo
from x2c.inputs.normalize import YOLO_SPEC, YOLO_TFLITE, all_workloads, tflite_workloads


def build_ir(repo, wl):
    """Compiler V2 comes with a graph artifact, a .tflite workload with its own graph; the others are layer chains."""
    if wl.loader == "tflite":
        from x2c.compiler.ir_from_tflite import build_ir_from_tflite
        from x2c.inputs import tflite_model
        return build_ir_from_tflite(tflite_model.load(repo.path(YOLO_TFLITE)), wl.id)
    return build_ir_from_compiler_graph(repo, wl) if "compiler_v2" in wl.id else build_ir_from_chain_workload(wl)


def spec_check(repo, ir):
    """YOLO26: BMsemi's own spec file names the TFLite op of every conv layer; compare the shapes."""
    if not repo.exists(YOLO_SPEC):
        return None
    from x2c.inputs.maestro_spec import crosscheck
    return crosscheck(ir, repo.read_text(YOLO_SPEC))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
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
        from x2c.agents.llm_client import key_missing
        sys.exit(key_missing(keys[a.llm]))
    llm = {"mock": MockMappingLLM, "openrouter": lambda: OpenRouter(model=a.model), "groq": lambda: GroqLLM(model=a.model)}[a.llm]()
    if a.tflite:
        from pathlib import Path
        from x2c.compiler.ir_from_tflite import build_ir_from_tflite
        from x2c.inputs import tflite_model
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
            from x2c.chip.fabric_budget import summary_line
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


if __name__ == "__main__":
    sys.exit(main())
