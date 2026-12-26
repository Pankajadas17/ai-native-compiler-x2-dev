"""Commands: deploy, deploy_tflite, package, replay, run, fix (one function per command: main_<name>)."""
import argparse
import copy
import hashlib
import json
import numpy as np
import os
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from x2c import paths
import x2c.agents.repair as fa
import x2c.compiler.program as cp
import x2c.compiler.x2 as xp
from x2c.compiler import int8_net as N
from x2c.frontend.bmsemi_models import TEAM_TFLITE, deepgate, deepgate_data, mnist, mobilenet, team_tflite
from x2c.compiler.ir import IRGraph
from x2c.compiler.partition import load_hardware
import x2c.verification.tflite as E
import x2c.verification.tflite as T


# ====================================================================================================
# x2c deploy
# ====================================================================================================
_DOC_deploy = "Deploy an AI model onto the BM Labs chip (sky130-reram-fpga: X2 crossbars + FABulous eFPGA) and verify the deployment.\n\n    x2c deploy --workload mobilenetv2                 # VS Code terminal: plan + 4-bit X2 path + bundle\n    x2c deploy --workload deepgate                    #   (real INT8 weights and requantization from BMsemi_Model)\n    x2c deploy --workload mnist\n    x2c deploy --workload mobilenetv2 --sim          # Ubuntu terminal: also every layer on the 1-bit two-block engine\n    x2c deploy --workload mobilenetv2 --ir reports/ir_mobilenetv2.json --synthetic   # without BMsemi_Model\n    x2c deploy --tflite model.tflite                  # ANY fully INT8 .tflite (YOLO26n...): commands/deploy.py\n\nWhat it does (the agents' roles in brackets):\n  1. IR of the model (BMsemi compiler graph / chain workload, or --ir JSON)\n  2. [A1] partition (matrix ops -> X2, the rest -> eFPGA/host) + the X2 tile schedule over the crossbars (hw x2.blocks)\n  3. INT8 network: module kinds inferred, BN folded, ReLU6 -> clamp, residual adds, pool (compiler/int8_net.py)\n  4. run on the X2 path, every tensor compared with an independent golden model:\n       4-bit cells (the project's setting) in Python, ASSUMED cell rule sum(pwm*level);  --sim: 1-bit on the two-block\n       engine in Icarus (the chip repo's X2 model), cycles measured\n  5. [A4] chip status: the engine bitstream (x2_engine2, 1-bit cells: 35/36 pins, both X2, audited) and what is still missing\n  6. bundle deploy/<workload>/: plan.json, host_program.json, x2_program.npz (cell levels per tile), expected.npz,\n     report.json, and the engine bitstream when it has been built (Ubuntu: x2c build --example x2_engine2)\nThe engine bitstream is the same for every model; a model is deployed by programming the X2 cells and running the host program.\nEvidence: Python X2 model (4-bit) + RTL simulation with the BM behavioral X2 (1-bit); NOT the configured fabric, NOT silicon."

ROOT = paths.ROOT


WORKLOADS = ("mobilenetv2", "deepgate", "mnist")
BUNDLE_FORMAT = 2                   # 2: the bundle records the arguments that made it (deploy_args), for repairs
ENGINE = "x2_engine2"          # the deployment engine: 1-bit cells (the cells the chip programs)
EVIDENCE_4BIT = "Python X2 model, 4-bit cells (ASSUMED cell rule sum(pwm*level): x2_facts cell_compute_4bit is missing)"
EVIDENCE_RTL = "RTL simulation of the two-block engine with the chip repo's behavioral X2 (1-bit cells)"


# ---------------------------------------------------------------- 1. IR
def load_ir(workload, path=None):
    if path:
        return IRGraph.from_dict(json.loads(Path(path).read_text()))
    from x2c.compiler.ir import build_ir_from_chain_workload, build_ir_from_compiler_graph
    from x2c.frontend.sources import ReadOnlyRepo
    from x2c.frontend.bmsemi_models import compiler_v2_workload, deepgate_workload, mnist_workload
    r = ReadOnlyRepo()
    if workload == "mobilenetv2":
        return build_ir_from_compiler_graph(r, compiler_v2_workload(r))
    return build_ir_from_chain_workload(deepgate_workload(r) if workload == "deepgate" else mnist_workload(r))


# ---------------------------------------------------------------- 2. A1
class _NoLLM:
    """No model: A1 falls back to its validated baseline and code's own schedule (stated in the report)."""
    def start(self, *a, **k):
        from x2c.agents.llm import Action
        return Action("final", text="no llm")


def plan(g, hw, llm_name, log):
    from x2c.agents.mapping_agent import run_mapping_agent
    if llm_name == "none":
        llm = _NoLLM()
    elif llm_name == "mock":
        from x2c.agents.llm import MockMappingLLM
        llm = MockMappingLLM()
    elif llm_name == "openrouter":                         # OpenAI's Agents SDK with the end-of-turn check
        from x2c.agents.llm import OpenRouter
        llm = OpenRouter(agent="A1")
    else:
        from x2c.agents.llm import GroqLLM
        llm = GroqLLM()
    return run_mapping_agent(llm, g, hw, log_path=str(log))


def latency_1bit(g, hw1, a1):
    """A1's final plan scheduled with 1-bit cells (16 cells per weight instead of 4): code's best schedule over the X2 crossbars.
    The chip's X2 stores 1 bit, so this is the latency of the hardware; the 4-bit figure is the software setting."""
    try:
        from x2c.compiler.partition import chip_view
        chip1 = chip_view(g, hw1, a1["final_plan"]["assignments"], [])
        _, m, _ = xp.best_schedule(g, chip1, hw1)
        if not m:
            return {"error": "no legal 1-bit schedule"}
        return {"latency_us": m["latency_us"], "latency_cycles": m["latency_cycles"], "clock_mhz": m.get("clock_mhz"),
                "tiles": chip1["totals"].get("tiles") if isinstance(chip1.get("totals"), dict) else None,
                "note": "A1's plan with 1-bit cells, code's best schedule; programming = SET/RESET commands (no verify loop)"}
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


# ---------------------------------------------------------------- 3. the INT8 network and its input
def default_weights(a):
    """--weights as given; for mobilenetv2 read from BMsemi_Model (no --ir, not --synthetic): the team's checkpoint."""
    if a.weights or a.workload != "mobilenetv2":
        return a.weights
    return None if (a.ir or a.synthetic) else "team"


def build(workload, g, synthetic, weights=None):
    """The team model as our INT8 network, its test input and notes (frontend/bmsemi_models.py does the reading)."""
    if weights and workload != "mobilenetv2":
        raise SystemExit(f"--weights is for mobilenetv2; {workload} uses the real weights from BMsemi_Model")
    if workload == "mobilenetv2":
        return mobilenet(g, weights)
    if workload == "deepgate":
        return deepgate(synthetic, g)
    return mnist(synthetic)


# ---------------------------------------------------------------- 4. X2 executors
def x2_4bit(hw4, programs):
    def mm(L, P):
        pkg = xp.pack_layer(L.name, {k: L.attrs[k] for k in ("K", "C", "R", "S", "groups")}, L.W, hw4)
        programs[L.name] = pkg
        y, _ = xp.run_layer(pkg, P)
        return y
    return mm


def x2_1bit_rtl(hw1, out, cycles, max_tiles, fallback):
    import x2c.commands.sim as e2
    import x2c.commands.sim as ec
    import x2c.commands.sim as le
    from x2c.chip.flow import ChipRepo
    from x2c.chip.x2 import X2Config
    repo = ChipRepo()
    out.mkdir(parents=True, exist_ok=True)

    def mm(L, P):
        pkg = xp.pack_layer(L.name, {k: L.attrs[k] for k in ("K", "C", "R", "S", "groups")}, L.W, hw1)
        if pkg.tiles > max_tiles:                 # too slow for Icarus: this layer stays on the 4-bit Python path
            cycles[L.name] = {"skipped": f"{pkg.tiles} one-bit tiles > --max-tiles {max_tiles}", "tiles": pkg.tiles}
            return fallback(L, P)
        text, entries, costs, nacc = le.run_sim(pkg, P, X2Config(tdc_time_out=pkg.required_tdc_time_out), "alternate", out, L.name, repo)
        got, done = e2.parse__engine2(text, nacc)
        order = ec.read_order(pkg, P)
        accs = [got.get(o) for o in order]
        if done is None or None in accs:
            raise RuntimeError(f"{L.name}: the engine simulation did not finish (see {out})")
        cycles[L.name] = {"measured": int(done[2]), "predicted": e2.predicted(entries, costs), "tiles": pkg.tiles}
        return ec.host_rebuild(pkg, P, order, accs, ec.engine_layout(pkg))
    return mm


# ---------------------------------------------------------------- 6. bundle
def write_bundle(folder, net, x, gold, programs, a1, chip, rows, extra):
    folder.mkdir(parents=True, exist_ok=True)
    host = []
    for s in net.steps:
        if isinstance(s, N.Layer):
            pkg = programs.get(s.name)
            host.append({"step": "x2_layer", "name": s.name, "reads": s.src, "writes": s.out, "attrs": s.attrs,
                         "x2_input_offset": s.in_zp, "model_zero_point": s.model_zp,
                         "epilogue": {"requant": s.requant_spec or {"kind": "unserialized"}} if s.requant is not None else
                         {"bias": s.bias.tolist(), "shift": s.shift, "clamp": [s.lo, s.hi]},
                         "x2_tiles": pkg.tiles if pkg else None,
                         "x2": None if pkg is None else {
                             "cell_bits": pkg.hw["x2"]["cell_bits"], "rows": pkg.hw["x2"]["rows"], "cols": pkg.hw["x2"]["cols"],
                             "input_bits": pkg.hw["x2"]["input_bits"], "magnitude_bits": pkg.hw["weights"]["magnitude_bits"],
                             "input_split_bits": pkg.input_split_bits, "tdc_time_out": pkg.required_tdc_time_out}})
        else:
            host.append({"step": s[0], "writes": s[1], "reads": list(s[2:])})
    (folder / "host_program.json").write_text(json.dumps({"model": net.name, "input_shape": list(net.input_shape),
                                                          "output": net.output, "steps": host, "notes": net.notes}, indent=1, default=str))
    arrays = {}
    for name, pkg in programs.items():
        for ti, cells in enumerate(pkg.cells):
            arrays[f"{name}__tile{ti}__levels"] = np.asarray(cells, dtype=np.uint8)
        arrays[f"{name}__placement"] = np.asarray(json.dumps(pkg.placement))
    np.savez_compressed(folder / "x2_program.npz", **arrays)
    np.savez_compressed(folder / "expected.npz", **{k: np.asarray(v) for k, v in gold.items()})        # includes "input"
    plan_out = {k: a1[k] for k in ("final_source", "search_space", "hardware_profile", "schedule", "fabric_estimate") if k in a1}
    plan_out["partition_totals"] = (a1.get("final_plan") or {}).get("totals")
    (folder / "plan.json").write_text(json.dumps(plan_out, indent=1, default=str))
    # the engine (same for every model): bitstream, its pin map (design.pcf: which IOBUF carries clock/reset/data) and audit
    bit, eng = None, ROOT / "chip_build" / ENGINE
    for fn in (f"{ENGINE}.bit", "design.pcf", "bitstream_audit.json", "flow_report.json"):
        if (eng / fn).is_file():
            (folder / "engine").mkdir(exist_ok=True)
            shutil.copy(eng / fn, folder / "engine" / fn)
            bit = f"engine/{fn}" if fn.endswith(".bit") else bit
    return bit


def run_a3(net, gold, t, rows, matmul, llm_name="mock", model=None):
    """A3 on the first step that is not exact; never breaks the deploy (a diagnosis is a hint)."""
    import x2c.verification.debug as deploy_debug
    try:
        llm = None
        if llm_name == "openrouter":
            from x2c.agents.llm import OpenRouter
            llm = OpenRouter(model=model, agent="A3")
        elif llm_name == "groq":
            from x2c.agents.llm import GroqLLM
            llm = GroqLLM(model=model)
        return deploy_debug.diagnose(net, gold, t, rows, matmul, llm)
    except Exception as e:  # noqa: BLE001
        return {"facts": {"first_failing_step": "?", "kind": "?"}, "final_cause": "unknown",
                "final_cause_source": f"A3 could not run: {type(e).__name__}: {e}", "known_fix": None,
                "observed_failure_categories": [], "report": "-"}


# the team's models by name (read live from BMsemi_Model at the commit in config/external_repos.json)
TEAM_MODELS = (*WORKLOADS, *TEAM_TFLITE, "tcam")
UNSAFE = (".pt", ".pth", ".pkl", ".pickle", ".bin")


def resolve_model(model, rest):
    """x2c deploy MODEL: a team model name, a fully INT8 .tflite, or an ONNX / Keras / TensorFlow model (converted to
    INT8 first). Returns (route, argv for that route)."""
    m = str(model)
    if m in WORKLOADS:
        return "workload", ["--workload", m, *rest]
    if m in TEAM_TFLITE:
        return "tflite", ["--tflite", str(team_tflite(m)), *([] if "--name" in rest else ["--name", m]), *rest]
    if m == "tcam":
        return "tcam", list(rest)
    p = Path(m)
    if p.suffix.lower() in UNSAFE:
        raise SystemExit(f"{p.name}: a pickled PyTorch file can run any code when it is loaded, so x2c does not open it. "
                         "Export the model to ONNX (torch.onnx.export(model, example_input, 'model.onnx')) and give that file")
    if p.suffix.lower() == ".tflite":
        return "tflite", ["--tflite", m, *rest]
    from x2c.commands.convert import convertible
    if convertible(p):
        return "convert", [m, *rest]
    raise SystemExit(f"{m}: not a model x2c knows. Give a team model ({', '.join(TEAM_MODELS)}), a fully INT8 .tflite, "
                     "or an .onnx / .keras / .h5 file or a SavedModel folder (converted to INT8 first)")


def main_deploy(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and not argv[0].startswith("-"):                               # x2c deploy MODEL [options]
        route, args = resolve_model(argv[0], argv[1:])
        if route == "workload":
            return main_deploy(args)
        if route == "tcam":
            from x2c.commands.tcam import main_tcam
            return main_tcam(args)
        if route == "convert":
            from x2c.commands.convert import convert
            cp = argparse.ArgumentParser(add_help=False)
            cp.add_argument("--calib")
            cp.add_argument("--pixels", default="0,1")
            cp.add_argument("--samples", type=int, default=64)
            cp.add_argument("--name")
            c, rest = cp.parse_known_args(args[1:])
            out, rep = convert(args[0], None, c.calib, c.pixels, c.samples, c.name)
            if not rep["ok"]:
                return 1
            args = ["--tflite", str(out), "--name", c.name or out.parent.name, *rest]
        return main_tflite(args)
    if any(x == "--tflite" or x.startswith("--tflite=") for x in argv):      # any INT8 .tflite: its own deploy path
        return main_tflite(argv)
    ap = argparse.ArgumentParser(description=_DOC_deploy, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=WORKLOADS, required=True)
    ap.add_argument("--ir", help="IR JSON instead of reading BMsemi_Model")
    ap.add_argument("--synthetic", action="store_true", help="DeepGate/MNIST stand-in data (no BMsemi_Model)")
    ap.add_argument("--weights", help="mobilenetv2: team (default without --ir: the team's trained checkpoint), seeded, a .pt state_dict, "
                                      "or an .npz of INT8 weights per layer name (see frontend/bmsemi_models.mobilenet)")
    ap.add_argument("--llm", choices=["none", "mock", "groq", "openrouter"], default="none", help="A1's model (none: baseline + code schedule)")
    ap.add_argument("--sim", action="store_true", help="also run every layer on the 1-bit two-block engine (Ubuntu, Icarus)")
    ap.add_argument("--max-tiles", type=int, default=64)
    ap.add_argument("--out", default=None)
    ap.add_argument("--a3-llm", choices=["mock", "groq", "openrouter"], default="mock",
                    help="if a step is not exact, who answers for A3 (mock = the evidence rules: free)")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out or f"deploy/{a.workload}")
    out.mkdir(parents=True, exist_ok=True)
    hw4 = load_hardware()
    hw1 = copy.deepcopy(hw4); hw1["x2"]["cell_bits"] = 1
    g = load_ir(a.workload, a.ir)
    a1 = plan(g, hw4, a.llm, out / "a1_log.jsonl")
    net, x, info = build(a.workload, g, a.synthetic, default_weights(a))
    if a.workload == "mobilenetv2":
        if not info.get("calibrated"):                           # a checkpoint sets its own shifts (scales tracked)
            N.calibrate(net, x)
        info["module_kinds_inferred"] = dict(Counter(N.infer_kinds(g).values()))
    gold = N.golden(net, x)
    checks = {}
    if "repo_chain_final" in info:
        checks["golden_equals_repo_deepgate_chain"] = bool(np.array_equal(gold[net.output], info["repo_chain_final"]))
    if "repo_map" in info:
        checks["golden_equals_repo_edge_map"] = bool(np.array_equal(gold[net.output], info["repo_map"]))
    if "checkpoint_check" in info:                                # the weights were read right: the team's own result
        checks["team_float_model_reproduced"] = bool(info["checkpoint_check"]["float_matches_team_log"])
    programs = {}
    t4, rows4 = N.run(net, x, x2_4bit(hw4, programs), gold)
    checks["x2_4bit_all_steps_exact"] = all(r["exact"] for r in rows4)
    a3 = None
    if not checks["x2_4bit_all_steps_exact"]:                    # A3 in the simulation flow: name the cause (G23)
        a3 = run_a3(net, gold, t4, rows4, x2_4bit(hw4, {}), a.a3_llm, a.model if hasattr(a, "model") else None)
    sim = None
    if a.sim:
        cycles = {}
        for tool in ("iverilog", "vvp"):
            if not shutil.which(tool):
                raise SystemExit(f"--sim: {tool} not on PATH (Ubuntu terminal, chip toolchain)")
        t1, rows1 = N.run(net, x, x2_1bit_rtl(hw1, out / "sim", cycles, a.max_tiles, x2_4bit(hw4, {})), gold)
        done = {k: v for k, v in cycles.items() if "measured" in v}
        checks["x2_1bit_engine_rtl_all_steps_exact"] = all(r["exact"] for r in rows1) and bool(done)
        sim = {"layers": cycles, "layers_simulated": len(done), "layers_skipped": len(cycles) - len(done),
               "total_cycles_measured": sum(v["measured"] for v in done.values()),
               "total_cycles_predicted": sum(v["predicted"] for v in done.values()),
               "note": "per simulated layer, tiles alternating over both X2 blocks; skipped layers (--max-tiles) use the 4-bit "
                       "Python path; host steps (im2col, adds, pool) not counted"}
    try:
        from x2c.verification.agent_tools import chip_status__chip_tools as chip_status
        chip = chip_status()
    except Exception as e:  # noqa: BLE001
        chip = {"error": f"{type(e).__name__}: {e}"}
    try:
        import x2c.chip.fabric as fcost
        need, host_only = fcost.blocks_for(net)
        fabric = {"engine_only": fcost.estimate(["x2_engine"]), "host_steps_on_fabric": fcost.estimate(need),
                  "host_only_steps": host_only,
                  "note": "today the epilogue (bias/shift/clamp, adds) runs on the host; this estimates moving it onto the fabric"}
    except Exception as e:  # noqa: BLE001
        fabric = {"error": f"{type(e).__name__}: {e}"}
    a1["fabric_estimate"] = fabric
    a1["latency_1bit"] = latency_1bit(g, hw1, a1)
    bit = write_bundle(out, net, x, gold, programs, a1, chip, rows4, info)
    try:
        rep = replay(out)
        checks["bundle_replays_exactly"] = rep["exact"]
        replay_info = {k: rep[k] for k in ("exact", "steps", "first_mismatch", "uses")}
    except Exception as e:  # noqa: BLE001
        checks["bundle_replays_exactly"] = False
        replay_info = {"error": f"{type(e).__name__}: {e}"}
    sched = a1.get("schedule") or {}
    from x2c.chip.x2 import programming_accuracy
    cb = next((pkg.hw["x2"]["cell_bits"] for pkg in programs.values()), None)
    prog_acc = programming_accuracy([c for pkg in programs.values() for c in pkg.cells], cb)
    evidence = " + ".join([EVIDENCE_4BIT] + ([EVIDENCE_RTL] if sim else [])) + "; NOT the configured fabric, NOT silicon"
    report = {"workload": a.workload, "model": net.name, "ok": all(checks.values()), "checks": checks,
              "bundle_format": BUNDLE_FORMAT, "deploy_args": ["deploy", *argv],
              "steps": len(rows4), "x2_layers": sum(1 for s in net.steps if isinstance(s, N.Layer)),
              "output": np.asarray(gold[net.output]).tolist() if np.asarray(gold[net.output]).size <= 64 else "see expected.npz",
              "a1": {"final_source": a1.get("final_source"), "schedule_source": sched.get("source"),
                     "latency_us": (sched.get("metrics") or {}).get("latency_us"),
                     "latency_reduction_vs_today_percent": sched.get("latency_reduction_vs_today_percent"),
                     "silicon_estimate": (sched.get("metrics") or {}).get("silicon_estimate")},
              "latency_1bit": a1.get("latency_1bit"),
              "programming_accuracy": prog_acc,
              "engine_bitstream": {"design": ENGINE, "file_in_bundle": bit,
                                   "build": None if bit else "Ubuntu: x2c build --example x2_engine2, then deploy again",
                                   "status": (chip.get("designs") or {}).get(ENGINE)},
              "x2_facts_missing": chip.get("x2_facts_missing"), "fabric": fabric, "weights": info.get("weights"), "checkpoint_check": info.get("checkpoint_check"), "bundle_replay": replay_info, "simulation_1bit": sim, "notes": net.notes,
              "input": info.get("input"), "module_kinds_inferred": info.get("module_kinds_inferred"), "a3": a3,
              "seconds": round(time.time() - t0, 1), "evidence_level": evidence}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"DEPLOY {a.workload} ({net.name}): {report['x2_layers']} X2 layers, {len(rows4)} steps")
    for k, v in checks.items():
        print(f"  {k}: {v}")
    if sched:
        print(f"  A1: {a1.get('final_source')} | schedule {sched.get('source')} | {sched.get('metrics', {}).get('latency_us')} us "
              f"({sched.get('latency_reduction_vs_today_percent')} % below today's)")
        l1 = a1.get("latency_1bit") or {}
        if l1.get("latency_us") is not None:
            print(f"      1-bit cells (the chip's X2): {l1['latency_us']} us")
        si = (sched.get("metrics") or {}).get("silicon_estimate")
        if si:
            print(f"      silicon ESTIMATE (x{si['verify_pulses_per_cell']} verify pulses per cell): {si['latency_us']} us")
    if prog_acc:
        print(f"  programming accuracy (team's INT4 study): {prog_acc['cells']} cells, {prog_acc['cells_code14']} at code 14, "
              f"{prog_acc['cells_code15']} at code 15; at least {prog_acc['expected_wrong_percent_at_least']} % expected on a wrong level")
        if prog_acc["warning"]:
            print(f"      WARNING: {prog_acc['warning']}")
    if sim:
        print(f"  1-bit engine RTL: {sim['layers_simulated']} layers simulated ({sim['layers_skipped']} skipped, --max-tiles), "
              f"{sim['total_cycles_measured']} cycles measured, {sim['total_cycles_predicted']} predicted")
    print(f"  engine bitstream: {bit or 'not built yet (' + report['engine_bitstream']['build'] + ')'}")
    hs = fabric.get("host_steps_on_fabric") or {}
    if hs.get("used"):
        print(f"  eFPGA if the host steps moved onto it (ESTIMATE): {hs['used'].get('logic_cells')}/{hs['budget'].get('logic_cells')} cells, "
              f"{hs['used'].get('macc')}/{hs['budget'].get('macc')} MACC -> fits={hs['fits']}"
              + (f" (host-only: {', '.join(fabric['host_only_steps'])})" if fabric.get("host_only_steps") else ""))
    print(f"  bundle: {out.as_posix()}/  (plan.json, host_program.json, x2_program.npz, expected.npz, report.json)")
    if a3:
        f = a3["facts"]
        print(f"  A3: first step not exact: {f['first_failing_step']} ({f['kind']}), in {f.get('where', 'a host step')}")
        if f.get("hidden_earlier"):
            print(f"      note: {f['hidden_earlier']}")
        print(f"      ROOT CAUSE: {a3['final_cause']}  [{a3['final_cause_source']}] | patterns seen: "
              f"{', '.join(a3['observed_failure_categories']) or 'none'}")
        print(f"      fix: {a3['known_fix'] or 'no known fix: read ' + a3['report']}")
        print(f"      (a code bug: the evidence is in {a3['report']}; nothing was changed or re-run)")
    print(f"DEPLOYMENT {'VERIFIED' if report['ok'] else 'FAILED'}   [{evidence}]")
    return 0 if report["ok"] else 1


# ====================================================================================================
# x2c deploy_tflite
# ====================================================================================================
_DOC_tflite = "x2c deploy --tflite FILE: deploy ANY fully INT8 .tflite model onto the chip (X2 crossbars + host), verified.\n\n    uv run --with ai-edge-litert==2.4.1 x2c deploy --tflite BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite\n    uv run --with ai-edge-litert==2.4.1 x2c deploy --tflite model.tflite --name mynet --random 3\n\nWhat it does:\n  1. reads the file (read in place: the bundle stores its path and SHA-256, never a copy) and checks that every op is\n     a fully INT8 model: CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED / TRANSPOSE_CONV go to the X2, the other ops to\n     the host (verification/tflite.py, written as TFLite's reference kernels); an op with no kernel there runs TFLite's\n     own kernel on the host and is named in the report; a float model stops with how to quantize it\n  2. [A1] partition + X2 schedule of the graph (latency at the chip clock)\n  3. packs every conv into X2 tiles (1-bit cells: what the chip's commands can program) -> cells.npz\n  4. verifies on a test input (--random SEED, --input .npy, default seed 0) against TFLite's interpreter (reference\n     kernels): every conv WHOLE on the fast engine model (compiler/x2_fast) inside the chained model, the float ops\n     (SOFTMAX) anchored to TFLite's values -> every tensor must be equal; each conv's fast model == the exact chip\n     bytes at sampled positions; the fully-our-own chain is reported\n  5. writes deploy/<name>/: manifest.json, cells.npz, expected.npz (input, output), report.json\nThen:  x2c run deploy/<name> --random 5   (a new input; the bytes are made per input, layer by layer)\nEvidence: TFLite reference kernels + Python X2 models (fast model == chip bytes on samples); NOT the fabric, NOT silicon."



KIND = "tflite_int8"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unsupported(g):
    """{op type: count} of the ops the host runs with TFLite's own kernel (no kernel of ours for that op or dtype)."""
    return E.by_tflite(g)


def not_int8(g):
    """Matrix ops whose weights are not INT8 (a float or dynamic-range model): the X2 needs integer weights."""
    return sorted({op.type for op in g.ops if op.type in T.CONV_OPS and g.tensors[op.inputs[1]].dtype != "int8"})


def conv_attrs(g, op):
    return T.matrix_attrs(g, op)


def conv_weights(g, op):
    """(K, C/groups, R, S) int64, the IR's layout (as tflite_int8.conv_layer)."""
    return T.matrix_weights(g, op)


def pack_all(g, cell_bits=1):
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = cell_bits
    pkgs = {}
    for op in g.ops:
        if op.type in T.CONV_OPS:
            pkgs[op.index] = xp.pack_layer(f"op{op.index}", conv_attrs(g, op), conv_weights(g, op), hw)
    return pkgs, hw


def size_per_image(g, pkgs):
    """X2 work per input: MVMs, compute beats, the host bytes the chip program needs (1-bit), cells programmed."""
    mvms = beats = prog = 0
    for op in g.ops:
        if op.index not in pkgs:
            continue
        pkg = pkgs[op.index]
        P = T.positions(g, op)
        n_sl = -(-8 // pkg.input_split_bits)
        for ti, tile in enumerate(pkg.placement):
            rows = sum(e[5] for e in tile)
            mvms += P * n_sl
            beats += P * n_sl * rows
        prog += sum(int(np.count_nonzero(c)) for c in pkg.cells)
    return {"mvms": mvms, "compute_beats": beats, "program_commands_upper": prog,
            "host_bytes": 4 * (beats + prog + 3 * mvms)}


def save_cells(path, pkgs):
    arrays = {}
    for i, pkg in pkgs.items():
        for ti, c in enumerate(pkg.cells):
            arrays[f"op{i}__tile{ti}"] = np.asarray(c, dtype=np.uint8)
        arrays[f"op{i}__placement"] = np.asarray(json.dumps(pkg.placement))
    np.savez_compressed(path, **arrays)


def load_cells(path, g, hw, meta):
    arrays = np.load(path)
    pkgs = {}
    for i, m in meta.items():
        placement = [[tuple(e) for e in tile] for tile in json.loads(str(arrays[f"op{i}__placement"]))]
        cells = [np.asarray(arrays[f"op{i}__tile{t}"], dtype=np.int64) for t in range(len(placement))]
        pkgs[int(i)] = xp.LayerPackage(f"op{i}", m["attrs"], hw, m["input_split_bits"], placement, cells, None,
                                       m["required_tdc_time_out"], 0)
    return pkgs


def x2_conv(pkgs, measured_w_sum=None):
    """A conv executor for tflite_exec.run: the accumulators from the fast engine model over the programmed cells.
    The offset correction uses sum(w) MEASURED on the same cells (an all-ones input), not read from the weights."""
    cache = {} if measured_w_sum is None else measured_w_sum

    def conv(g, op, ins):
        L = T.conv_layer(g, op, T.layer_x(op, ins[0]), compute=False)   # patches, bias, requantization (host side)
        pkg = pkgs[op.index]
        y_u = xp.layer_sums(pkg, L["u"])
        if op.index not in cache:
            gg, taps, _ = xp.layer_shape(pkg.attrs)
            cache[op.index] = xp.layer_sums(pkg, np.ones((1, gg, taps), dtype=np.int64))[0]
        corr = -(128 + L["zp_in"]) * cache[op.index] + L["bias"]
        return [T.requantize(L, y_u + corr).astype(np.int8)]
    return conv


def verify(g, path, x, pkgs, hw, samples=2, seed=0, say=print):
    it = T.run_model(T.interpreter(path), x)
    o = g.outputs[0]
    conv = x2_conv(pkgs)
    t0 = time.time()
    used = []
    out, rows, _ = E.run(g, x, it, anchor=E.FLOAT_OPS, conv=conv, fallback=it, used=used)
    chained = not any(r["mismatches"] for r in rows)
    say(f"  chained on the X2 model (all {len(pkgs)} matrix ops whole, float ops anchored): "
        f"{sum(not r['mismatches'] for r in rows)}/{len(rows)} ops exact ({time.time() - t0:.0f} s)"
        + (f"; {len(used)} host op(s) by TFLite's kernel: {dict(Counter(used))}" if used else ""))
    say(f"  compared with: {getattr(it, 'x2c_kernels', 'TFLite')}")
    rng = np.random.default_rng(seed)
    bytes_ok, it_ops = 0, {op.index: op for op in g.ops}
    for i, pkg in pkgs.items():
        if hw["x2"]["cell_bits"] != 1:
            break
        L = T.conv_layer(g, it_ops[i], T.layer_x(it_ops[i], it.get_tensor(T.data_in(it_ops[i]))), compute=False)
        pos = np.sort(rng.choice(L["u"].shape[0], size=min(samples, L["u"].shape[0]), replace=False))
        bytes_ok += xp.check_against_bytes(pkg, L["u"], pos)
    say(f"  fast engine model == the exact chip bytes: {bytes_ok}/{len(pkgs)} conv layers ({samples} positions each)")
    fout, frows, _ = E.run(g, x, it, conv=conv, fallback=it)
    diff = int((fout[o] != it.get_tensor(o)).sum())
    say(f"  fully our own (our float ops too{', TFLite kernels only where we have none' if used else ''}): "
        f"{diff}/{fout[o].size} output values differ")
    return {"chained_exact": chained, "ops": len(rows), "bytes_match_layers": bytes_ok, "layers": len(pkgs),
            "free_output_values_different": diff, "output_values": int(fout[o].size),
            "host_ops_by_tflite_kernel": dict(Counter(used)), "compared_with": getattr(it, "x2c_kernels", None),
            "ok": chained and (hw["x2"]["cell_bits"] != 1 or bytes_ok == len(pkgs))}, it.get_tensor(o)


def main_tflite(argv=None):
    import x2c.frontend.sources as tflite_model
    ap = argparse.ArgumentParser(description=_DOC_tflite, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--name", help="bundle name (default: the file name)")
    g_in = ap.add_mutually_exclusive_group()
    g_in.add_argument("--random", type=int, default=0, metavar="SEED", help="test input: random INT8 (default seed 0)")
    g_in.add_argument("--input", help="test input: .npy with the model's input shape (INT8)")
    ap.add_argument("--samples", type=int, default=2, help="positions per conv checked with the exact chip bytes")
    ap.add_argument("--llm", choices=["none", "mock", "groq", "openrouter"], default="none")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    path = Path(a.tflite)
    if not path.is_file():
        sys.exit(f"no such file: {path}")
    name = a.name or re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem)
    out = Path(a.out or f"deploy/{name}")
    out.mkdir(parents=True, exist_ok=True)
    g = tflite_model.load(path)
    print(f"DEPLOY {path.name}: {len(g.ops)} ops")
    flt = not_int8(g)
    if flt:
        print(f"  NOT INT8: the weights of {', '.join(flt)} are not INT8. The X2 needs a fully INT8 model: convert it with "
              "TFLite's full-integer quantization (TFLiteConverter, optimizations=[DEFAULT], a representative_dataset, "
              "supported_ops=[TFLITE_BUILTINS_INT8], int8 input and output), then deploy that file")
        return 1
    it0 = T.interpreter(path)
    x = np.load(a.input).astype(np.int8) if a.input else T.model_input(it0, seed=a.random)
    changed = T.runtime_shapes(g, T.run_model(it0, x))           # dynamic shapes as TFLite computes them for this input
    if changed:
        print(f"  {changed} tensor shapes taken from TFLite's run (the file stores placeholders for them)")
    convs = [op for op in g.ops if op.type in T.CONV_OPS]
    split = {"x2": dict(Counter(op.type for op in convs)), "host": dict(Counter(op.type for op in g.ops if op not in convs))}
    tfk = unsupported(g)
    split["host_by_tflite_kernel"] = tfk
    print(f"  X2: {len(convs)} matrix ops ({', '.join(f'{k} {v}' for k, v in split['x2'].items())}) | host: "
          f"{len(g.ops) - len(convs)} ops ({len(split['host'])} types)")
    if tfk:
        print(f"  host ops with no kernel here, run by TFLite's own kernel on the host: {tfk}")
    from x2c.compiler.ir import build_ir_from_tflite
    from x2c.compiler.maestro import team_plan
    team = team_plan(name, g)                       # G87: a model with a team mapping file (YOLO26n) is mapped by that file
    if team is not None:
        (out / "plan.json").write_text(json.dumps(team, indent=1, default=str), encoding="utf-8")
        t = team["totals"]
        print(f"  mapping: the team's file {team['file']} ({'LEGAL' if team['legal'] else 'NOT LEGAL'}, "
              f"{'matches the model layer by layer' if team.get('matches_model') else 'does NOT match the model'}): "
              f"{t['max_pes_one_layer']} of {t['crossbars']} crossbars in the busiest layer, {t['active_pes']} over all layers, "
              f"{t['cost_cycles']:,} cycles (its cost model); x2c's own A1 plan is not used")
        a1 = {"final_source": "team mapping file", "schedule": None}
    else:
        a1 = plan(build_ir_from_tflite(g, name), load_hardware(), a.llm, out / "a1_log.jsonl")
    sched = (a1.get("schedule") or {}).get("metrics") or {}
    pkgs, hw = pack_all(g, 1)
    save_cells(out / "cells.npz", pkgs)
    size = size_per_image(g, pkgs)
    print(f"  packed: {sum(p.tiles for p in pkgs.values())} X2 tiles (1-bit cells); per input: {size['mvms']:,} MVMs, "
          f"{size['compute_beats']:,} beats, about {size['host_bytes'] / 1e9:.2f} GB of host bytes")
    lat = sched.get("latency_us")
    print(f"  A1 schedule (4-bit plan, {load_hardware()['x2']['blocks']} X2 crossbars): {lat / 1e6:.1f} s per input at {sched.get('clock_mhz')} MHz"
          if lat else "  A1 schedule: not used (the team's mapping file)" if team is not None else "  A1 schedule: none")
    res, y_tfl = verify(g, path, x, pkgs, hw, a.samples, a.random, say=lambda s: print(s, flush=True))
    meta = {str(i): {"attrs": p.attrs, "input_split_bits": p.input_split_bits,
                     "required_tdc_time_out": p.required_tdc_time_out, "tiles": p.tiles} for i, p in pkgs.items()}
    inp, outp = g.tensors[g.inputs[0]], g.tensors[g.outputs[0]]
    manifest = {"kind": KIND, "name": name, "bundle_format": BUNDLE_FORMAT,
                "deploy_args": ["deploy", *(sys.argv[1:] if argv is None else argv)],
                "model": {"path": str(path), "sha256": sha256(path), "ops": len(g.ops)},
                "input": {"shape": list(inp.shape), "dtype": inp.dtype, "scale": inp.scale, "zero_point": inp.zero_point},
                "output": {"shape": list(outp.shape), "dtype": outp.dtype, "scale": outp.scale, "zero_point": outp.zero_point},
                "split": split, "engine": {"design": "x2_engine2", "cell_bits": 1},
                "hw": {"x2": {k: hw["x2"][k] for k in ("rows", "cols", "cell_bits", "input_bits")}, "weights": hw["weights"]},
                "convs": meta, "per_input": size,
                "a1": {"final_source": a1.get("final_source"), "latency_us": sched.get("latency_us"),
                       "clock_mhz": sched.get("clock_mhz")},
                **({"mapping": {k: team.get(k) for k in ("source", "file", "legal", "matches_model", "totals", "findings")}}
                   if team is not None else {})}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    np.savez_compressed(out / "expected.npz", input=x, output=y_tfl)
    report = {"ok": res["ok"], "checks": res, "seconds": round(time.time() - t0, 1),
              "evidence_level": "TFLite reference kernels + Python X2 models (fast model == chip bytes on samples); "
                                "NOT the configured fabric, NOT silicon"}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"  bundle: {out.as_posix()}/  (manifest.json, cells.npz, expected.npz, report.json)   {report['seconds']} s")
    print(f"DEPLOYMENT {'VERIFIED' if res['ok'] else 'FAILED'}   [{report['evidence_level']}]")
    return 0 if res["ok"] else 1




# ---------------------------------------------------------------- x2c run for a .tflite bundle
def run_bundle(folder, x, check_bytes=1, seed=0, say=print):
    """Run a deploy/<name> bundle on input x: per conv, the X2 (fast engine model over the bundle's cells, bytes made
    per input for sampled positions and checked); the host ops from the model file. Compared with TFLite if installed."""
    import x2c.frontend.sources as tflite_model
    folder = Path(folder)
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    path = Path(man["model"]["path"])
    if not path.is_file():
        raise FileNotFoundError(f"the model file {path} is needed for the host ops (its constants): not found")
    if sha256(path) != man["model"]["sha256"]:
        raise ValueError(f"{path} changed since the deploy (SHA-256 differs): deploy it again")
    g = tflite_model.load(path)
    hw = man["hw"]
    pkgs = load_cells(folder / "cells.npz", g, hw, man["convs"])
    conv = x2_conv(pkgs)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    sampled = {"layers": 0, "exact": 0}

    def on_op(op, outs):
        if op.index in pkgs and check_bytes and hw["x2"]["cell_bits"] == 1:
            L = T.conv_layer(g, op, T.layer_x(op, tensors[T.data_in(op)]), compute=False)
            pos = np.sort(rng.choice(L["u"].shape[0], size=min(check_bytes, L["u"].shape[0]), replace=False))
            sampled["layers"] += 1
            sampled["exact"] += xp.check_against_bytes(pkgs[op.index], L["u"], pos)
    tensors = {}

    def track(op, outs):
        for y, o in zip(outs, op.outputs):
            tensors[o] = np.asarray(y)
        on_op(op, outs)
    tensors[g.inputs[0]] = np.asarray(x)
    fb, used = None, []
    if E.by_tflite(g):                     # host ops with no kernel here: the host runs TFLite's kernel for them
        try:
            fb = T.run_model(T.interpreter(path), x)
        except RuntimeError as e:
            raise RuntimeError(f"this model has host ops only TFLite runs ({E.by_tflite(g)}): {e}") from e
    out, _, _ = E.run(g, x, None, on_op=track, conv=conv, fallback=fb, used=used)
    y = out[g.outputs[0]]
    res = {"seconds": round(time.time() - t0, 1), "bytes_checked_layers": sampled, "output": y,
           "host_ops_by_tflite_kernel": dict(Counter(used))}
    say(f"  ran {len(g.ops)} ops: {len(pkgs)} matrix ops on the X2 model, {len(g.ops) - len(pkgs)} on the host "
        f"({res['seconds']} s); chip bytes made for {check_bytes} position(s) per conv: "
        f"{sampled['exact']}/{sampled['layers']} layers equal the X2 model")
    try:
        it = T.run_model(T.interpreter(path), x)
    except RuntimeError:
        res["tflite"] = None
        say("  TFLite not installed: no comparison (uv run --with ai-edge-litert==2.4.1 ...)")
        return res
    ref = it.get_tensor(g.outputs[0])
    _, arows, _ = E.run(g, x, it, anchor=E.FLOAT_OPS, conv=conv, fallback=it)
    res["tflite"] = {"output_values_different": int((y != ref).sum()), "output_values": int(y.size),
                     "anchored_chain_exact": not any(r["mismatches"] for r in arows)}
    say(f"  vs TFLite: {res['tflite']['output_values_different']}/{y.size} output values differ; chained with float ops "
        f"anchored: {'EXACT' if res['tflite']['anchored_chain_exact'] else 'NOT exact'}")
    return res


# ====================================================================================================
# x2c package
# ====================================================================================================
_DOC_package = "x2c package: the deployment package of a model, the exact bytes a host sends to the chip's X2 engine.\n\n    x2c package --workload mnist                     # any terminal: bytes + Python check of the bytes\n    x2c package --workload deepgate --synthetic\n    x2c package --workload mnist --sim               # Ubuntu terminal: also replay the bytes on the engine RTL (Icarus)\n    x2c package --workload mobilenetv2 --ir reports/ir_mobilenetv2.json --positions 4\n\nWrites deploy/<workload>/chip_program/:\n  manifest.json        the op format, how the host drives each pin, the engine design and its X2 settings, and per layer:\n                       file, size, tiles and their X2 block, command counts, estimated cycles, check results\n  <n>_<layer>.bin      the layer's program: 32-bit little-endian ops (compiler/program.py), END last\n  check.npz            per layer: the input patches used, every READ's expected int32, where each read goes in the output\n  cells.npz            per layer and tile: the 1-bit cells and the placement. They do not depend on the input: with\n                       host_program.json they are all `x2c run` needs to make the bytes for ANY input\nPer layer, for the deploy's test input (the golden model's tensors): the bytes are run on a Python model of the engine\nand two X2 blocks; every READ must equal the packer's model, and the host's rebuild must equal NumPy exactly. With --sim\nthe same bytes run on hardware/rtl/x2_engine2.v + the chip repo's behavioral X2 (layers up to --max-sim-ops ops).\n1-bit cells: the only cells the chip's commands can program (see compiler/program.py).\nHost steps (epilogue, adds, pool) are not in the bytes: they are host_program.json of the deploy bundle (x2c deploy).\nEvidence: Python model of the bytes + RTL replay with the BM behavioral X2; NOT the configured fabric, NOT silicon."



ENGINE_V = ROOT / "hardware" / "rtl" / "x2_engine2.v"
SOURCES = [ROOT / "hardware" / "verify" / "RERAM_CIM_32x32_sim.v", ENGINE_V, ROOT / "hardware" / "verify" / "x2_engine2_replay_tb.v"]
EVIDENCE = ("Python model of the bytes (engine rules + X2 golden){}; NOT the configured fabric, NOT silicon")
X2_PARAMS = ("TARGET_SET1", "TARGET_SET2", "TARGET_RESET1", "TARGET_RESET2", "NO_OF_CLK_CYCLES", "COUNTER_VALUE",
             "TDC_TIME_OUT", "TDC_DEAD_TIME")


def engine_x2_config(path=ENGINE_V):
    """The X2 settings the engine bitstream holds: the parameter defaults of x2_engine2.v."""
    from x2c.chip.x2 import X2Config
    text = path.read_text(encoding="utf-8")
    vals = {}
    for name in X2_PARAMS:
        m = re.search(rf"\b{name}\s*=\s*(\d+)'([hd])([0-9A-Fa-f]+)", text)
        if not m:
            raise ValueError(f"{path.name}: no default for {name}")
        vals[name.lower()] = int(m.group(3), 16 if m.group(2) == "h" else 10)
    return X2Config(**vals)


def layer_inputs(net, x, gold):
    """[(layer, patches)] of every X2 layer for this input, in order (the run itself is checked against the golden)."""
    seen = []

    def mm(L, P):
        seen.append((L, np.asarray(P, dtype=np.int64)))
        return xp.reference(L.W, P, L.attrs)
    _, rows = N.run(net, x, mm, gold)
    if not all(r["exact"] for r in rows):
        raise SystemExit("the exact NumPy path does not reproduce the golden model: fix the model first (x2c deploy)")
    return seen


class Replay:
    """The engine RTL + the chip repo's behavioral X2, compiled once, replaying one program file per run."""

    def __init__(self, out, cfg, engine="rtl", say=print, fabric_sources=None, listen=False, wishbone=False, unit=None):
        """unit: the Verilog files of x2_engine3 (compiler/efpga.sources): that design instead of the engine alone."""
        from x2c.chip.flow import INPUT_FILES, ChipRepo
        for tool in ("iverilog", "vvp"):
            if not shutil.which(tool):
                raise SystemExit(f"--sim: {tool} not on PATH (Ubuntu terminal, chip toolchain)")
        self.out = out
        self.engine = engine
        self.vvp = out / "replay.vvp"
        params = [f"-Px2_engine2_replay_tb.{n}={v}" for n, v in zip(X2_PARAMS, cfg.as_list())]
        if engine == "fabric":          # the engine's real bitstream on the chip's real fabric RTL
            from x2c.verification import fabric_sim
            from x2c.compiler.efpga import DESIGN
            design = fabric_sources or fabric_sim.prepare(DESIGN if unit else cp.ENGINE_DESIGN, say=say)
            sources = [*design, SOURCES[-1]]
        else:
            sources = [SOURCES[0], *unit, SOURCES[-1]] if unit else SOURCES
        if unit:
            params = ["-DUNIT", "-Px2_engine2_replay_tb.READ_REG=1", *params]
        self.listen = listen = listen or wishbone
        if wishbone:                   # op 6 of the program: weights written through the crossbars' own Wishbone port
            from x2c.verification.fabric_sim import wishbone_host
            (out / "wishbone.v").write_text(wishbone_host(engine, bool(unit)), encoding="utf-8")
            sources = [*sources, out / "wishbone.v"]
            params = ["-DWISHBONE", *params]
        if listen:                     # also record every value that moves: host <-> engine <-> crossbars (verification/dataflow)
            from x2c.verification.dataflow import listener
            (out / "listener.v").write_text(listener(engine, bool(unit)), encoding="utf-8")
            sources = [*sources, out / "listener.v"]
        r = subprocess.run(["iverilog", "-g2012", "-o", str(self.vvp), *params,
                            str(ChipRepo().path(INPUT_FILES["x2_behavioral"])), *map(str, sources)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("iverilog failed:\n" + r.stderr[-2000:])
        self.settings_ok = None

    def run(self, tag, ops, timeout=7200, max_cycles=None):
        """(reads, clocks used or None, "BADOP ..." / "NOANSWER ..." or None). max_cycles: give up after so many clocks of
        the chip (not after some seconds of this computer: a slow simulation is not a wrong one)."""
        hexf, log = self.out / f"{tag}.hex", self.out / f"{tag}.log"
        hexf.write_text(cp.to_hex(ops))
        log.unlink(missing_ok=True)
        more = [f"+TRACE={self.out / f'{tag}_trace.txt'}", f"+WAVE={self.out / f'{tag}.vcd'}"] if self.listen else []
        more += [f"+MAXCYC={int(max_cycles)}"] if max_cycles else []
        r = subprocess.run(["vvp", "-n", str(self.vvp), f"+OPS={hexf}", f"+LOG={log}", *more], capture_output=True, text=True,
                           timeout=timeout)
        if "FABRIC_X2_SETTINGS_OK" in r.stdout:
            self.settings_ok = True
        elif "FABRIC_X2_SETTINGS_MISMATCH" in r.stdout:
            self.settings_ok = False
        text = log.read_text() if log.is_file() else ""
        vals = [int(l.split()[2]) for l in text.splitlines() if l.startswith("R ")]
        done = next((l.split()[1:] for l in text.splitlines() if l.startswith("DONE ")), None)
        bad = next((l for l in text.splitlines() if l.startswith(("BADOP", "NOANSWER"))), None)
        return vals, (int(done[2]) if done else None), bad


def _say(s):
    print(s, flush=True)


def package(net, x, gold, out, positions=None, sim=False, max_sim_ops=300_000, say=_say, engine="rtl"):
    hw1 = copy.deepcopy(load_hardware())
    hw1["x2"]["cell_bits"] = 1
    cfg = engine_x2_config()
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.bin"):
        old.unlink()
    sim_dir = out / ("sim" if engine == "rtl" else "sim_fabric")
    replay = (Replay(sim_dir, cfg, engine=engine, say=say)
              if sim and sim_dir.mkdir(parents=True, exist_ok=True) is None else None)
    arrays, cells, layers = {}, {}, []
    for i, (L, P) in enumerate(layer_inputs(net, x, gold)):
        X = P if positions is None else P[:positions]
        attrs = {k: L.attrs[k] for k in ("K", "C", "R", "S", "groups")}
        row = {"name": L.name, "positions": int(X.shape[0]), "positions_in_layer": int(P.shape[0])}
        layers.append(row)
        try:
            pkg = xp.pack_layer(L.name, attrs, L.W, hw1)
        except ValueError as e:
            row.update(ok=False, error=str(e))
            say(f"  {L.name:24s} NOT PACKED: {e}")
            continue
        if pkg.required_tdc_time_out > cfg.tdc_time_out:
            row.update(ok=False, error=f"needs TDC_TIME_OUT >= {pkg.required_tdc_time_out}, the engine has {cfg.tdc_time_out}")
            say(f"  {L.name:24s} {row['error']}")
            continue
        prog = cp.layer_program(pkg, X)
        fname = f"{i:02d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', L.name)}.bin"
        (out / fname).write_bytes(cp.to_bytes(prog.ops))
        got = cp.execute(cp.from_bytes((out / fname).read_bytes()), hw1, cfg)            # the bytes as written
        exp = cp.expected(pkg, X, prog)
        y_ok = bool(np.array_equal(cp.rebuild(pkg, X, prog, got), xp.reference(L.W, X, L.attrs)))
        for ti, c in enumerate(pkg.cells):
            cells[f"{L.name}__tile{ti}__cells"] = np.asarray(c, dtype=np.uint8)
        cells[f"{L.name}__placement"] = np.asarray(json.dumps(pkg.placement))
        row.update(file=fname, tiles=pkg.tiles, tile_blocks=prog.tile_blocks, counts=prog.counts, attrs=attrs,
                   input_split_bits=pkg.input_split_bits, required_tdc_time_out=pkg.required_tdc_time_out,
                   python={"reads_match_model": got == exp, "rebuild_equals_numpy": y_ok})
        rmap = cp.read_map(pkg, prog)
        arrays[f"{L.name}__patches"] = X.astype(np.uint8)
        arrays[f"{L.name}__expected_reads"] = np.asarray(exp, dtype=np.int64)
        arrays[f"{L.name}__read_to_output"] = np.asarray([m if m else [-1, -1] for m in rmap], dtype=np.int64)
        rtl = None
        if replay is not None:
            # the built engine drives 2 crossbars: a program over more is replayed as the same cells on those 2 (G88)
            built = prog.counts["selects"] == 0 and max(prog.tile_blocks) < cp.BUILT_ENGINE_BLOCKS
            rprog = prog if built else cp.layer_program(pkg, X, blocks=cp.BUILT_ENGINE_BLOCKS)
            rexp = exp if built else cp.expected(pkg, X, rprog)
            if len(rprog.ops) > max_sim_ops:
                rtl = {"skipped": f"{len(rprog.ops)} ops > --max-sim-ops {max_sim_ops}"}
            else:
                vals, cyc, bad = replay.run(f"{i:02d}", rprog.ops)
                rtl = {"reads_match": vals == rexp, "reads": len(vals), "cycles": cyc,
                       "estimated_cycles": rprog.counts["estimated_cycles"], **({"bad_op": bad} if bad else {}),
                       **({} if built else {"layout": f"the same cells on the built {cp.BUILT_ENGINE_BLOCKS}-crossbar engine"})}
        row["rtl"] = rtl
        row["ok"] = row["python"]["reads_match_model"] and y_ok and (rtl is None or "skipped" in rtl or rtl["reads_match"])
        r = rtl or {}
        say(f"  {L.name:24s} {pkg.tiles:4d} tiles {prog.counts['bytes']:9d} bytes  python {'exact' if got == exp and y_ok else 'WRONG'}"
            + (f"  rtl {'exact' if r.get('reads_match') else 'WRONG'} {r.get('cycles')} cycles (est. {r.get('estimated_cycles')})"
               if "reads_match" in r else f"  rtl {r['skipped']}" if r else ""))
    np.savez_compressed(out / "check.npz", **arrays)
    np.savez_compressed(out / "cells.npz", **cells)
    bit = ROOT / "chip_build" / cp.ENGINE_DESIGN / f"{cp.ENGINE_DESIGN}.bit"
    manifest = {
        "model": net.name, "input": "the deploy's test input (expected.npz of x2c deploy)",
        "positions": "all" if positions is None else f"the first {positions} output positions of each layer",
        "engine": {"design": cp.ENGINE_DESIGN, "verilog": "hardware/rtl/x2_engine2.v", "cell_bits": 1, "read_reg": 0,
                   "bitstream": str(bit.relative_to(ROOT)) if bit.is_file() else None,
                   "build": None if bit.is_file() else "Ubuntu: x2c build --example x2_engine2",
                   "x2_config": {n.lower(): v for n, v in zip(X2_PARAMS, cfg.as_list())}},
        "hw": {"x2": {**{k: hw1["x2"][k] for k in ("rows", "cols", "cell_bits", "input_bits")},
                      "blocks": hw1["x2"].get("blocks", cp.BUILT_ENGINE_BLOCKS)}, "weights": hw1["weights"]},
        "crossbars": {"hardware": hw1["x2"].get("blocks", cp.BUILT_ENGINE_BLOCKS), "built_engine": cp.BUILT_ENGINE_BLOCKS,
                      "used": len({b for r in layers if r.get("tile_blocks") for b in r["tile_blocks"]}),
                      "note": "tile i of a layer on crossbar i % hardware; the built engine x2_engine2.v drives crossbars "
                              "0 and 1 (a program there has no SELECT); SELECT is for the hardware team's interface"},
        "op_format": {"word": "32-bit little-endian", "bits_31_28": cp.OP_NAMES,
                      "CMD": "bit 27 block (within the selected pair), bit 26 input slice, bits 21..0 X2 command word",
                      "SELECT": "bits 26..0 crossbar pair: the next ops address crossbars 2*pair + bit 27 (sent only when the pair changes)",
                      "CLEAR": "bit 27 bank", "READ": "bit 27 bank, bits 26..24 accumulator",
                      "x2_command_word": "bits 1..0 mode, 6..2 row, 11..7 column, 19..12 pwm, 20 last, 21 all columns"},
        "host_protocol": cp.HOST_PROTOCOL,
        "host_steps": "not in the bytes: host_program.json of the deploy bundle (epilogue, adds, pool)",
        "layers": layers, "ok": bool(layers) and all(l["ok"] for l in layers),
        "engine_sim": engine if sim else None,
        "fabric_x2_settings_from_bitstream": None if replay is None or engine != "fabric" else replay.settings_ok,
        "evidence_level": (EVIDENCE.format(" + RTL replay with the BM behavioral X2") if sim and engine == "rtl" else
                           "Python model of the bytes + replay on the CONFIGURED FABRIC: the engine's real bitstream in "
                           "the chip's fabric RTL with the BM behavioral X2; not timing-annotated, not silicon"
                           if sim else EVIDENCE.format(""))}
    if replay is not None and engine == "fabric" and replay.settings_ok is False:
        manifest["ok"] = False
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def main_package(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_package, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=WORKLOADS, required=True)
    ap.add_argument("--ir", help="IR JSON instead of reading BMsemi_Model")
    ap.add_argument("--synthetic", action="store_true", help="DeepGate/MNIST stand-in data (no BMsemi_Model)")
    ap.add_argument("--weights", help="mobilenetv2: team / seeded / .pt / .npz (as x2c deploy)")
    ap.add_argument("--positions", type=int, help="only the first N output positions of each layer (default: all)")
    ap.add_argument("--sim", action="store_true", help="also replay the bytes on the engine RTL (Ubuntu, Icarus)")
    ap.add_argument("--max-sim-ops", type=int, default=300_000)
    ap.add_argument("--engine", choices=["rtl", "fabric"], default="rtl",
                    help="with --sim: replay on the engine's Verilog (rtl), or on the chip's fabric RTL configured with "
                         "the engine's real bitstream (fabric: needs FABulous once, see verification/fabric_sim.py)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out or f"deploy/{a.workload}/chip_program")
    g = load_ir(a.workload, a.ir)
    net, x, info = build(a.workload, g, a.synthetic, default_weights(a))
    if a.workload == "mobilenetv2" and not info.get("calibrated"):
        N.calibrate(net, x)
    gold = N.golden(net, x)
    print(f"CHIP PROGRAM {a.workload} ({net.name}): engine {cp.ENGINE_DESIGN}, 1-bit cells")
    m = package(net, x, gold, out, a.positions, a.sim, a.max_sim_ops, engine=a.engine)
    m["package_args"] = ["package", *(sys.argv[1:] if argv is None else argv)]           # for repairs (agents/bundle_repair)
    (out / "manifest.json").write_text(json.dumps(m, indent=1, default=str))
    total = sum(l.get("counts", {}).get("bytes", 0) for l in m["layers"])
    rtl = [l for l in m["layers"] if (l.get("rtl") or {}).get("reads_match") is not None]
    print(f"  {len(m['layers'])} X2 layers, {total} bytes; RTL replay: "
          + (f"{sum(1 for l in rtl if l['rtl']['reads_match'])}/{len(rtl)} layers exact" if a.sim else "not run (--sim)"))
    print(f"  engine bitstream: {m['engine']['bitstream'] or 'not built yet (' + m['engine']['build'] + ')'}")
    print(f"  package: {out.as_posix()}/  (manifest.json, one .bin per layer, check.npz)   {round(time.time() - t0, 1)} s")
    print(f"CHIP PROGRAM {'VERIFIED' if m['ok'] else 'FAILED'}   [{m['evidence_level']}]")
    return 0 if m["ok"] else 1


# ====================================================================================================
# x2c replay
# ====================================================================================================
_DOC_replay = "x2c replay: replay a deployment bundle from its FILES ALONE and check it reproduces every expected tensor.\n\n    x2c replay deploy/mobilenetv2          # either terminal   (also: x2c replay deploy/mnist)\n\nWhat it reads (nothing else about the model):\n  host_program.json   the ordered steps: X2 layers (attrs, input offset, zero point, epilogue as data), adds, pool ...\n  x2_program.npz      per layer and tile: the 32x32 cell levels and the placement = what gets programmed into the X2\n  expected.npz        the input and every tensor the deployment must produce\nWhat it does per X2 layer: im2col with the stored offset/padding -> the X2 model executes the PROGRAMMED CELLS tile by\ntile -> recombine -> offset correction, whose weight sums are read back from the cells (an all-ones input), not from\nthe model -> the stored epilogue (bias/shift/clamp, or the requantization formula) -> compared with expected.npz.\nIt does not use the IR, BMsemi_Model, the weights or the golden model (except for a DeepGate bundle whose requantization\nmatched no integer formula: then the repo's fwd is imported and the report says so).\nEvidence: Python X2 model (4-bit, ASSUMED cell rule), not the chip."




def _package(step, arrays):
    meta, name = step["x2"], step["name"]
    hw = {"x2": {k: meta[k] for k in ("cell_bits", "rows", "cols", "input_bits")},
          "weights": {"magnitude_bits": meta["magnitude_bits"]}}
    placement = [[tuple(e) for e in tile] for tile in json.loads(str(arrays[f"{name}__placement"]))]
    cells = [np.asarray(arrays[f"{name}__tile{i}__levels"], dtype=np.int64) for i in range(len(placement))]
    return xp.LayerPackage(name, dict(step["attrs"]), hw, meta["input_split_bits"], placement, cells, None,
                           meta["tdc_time_out"], 0)


def _requant(spec, notes):
    f = N.requant_from_spec(spec)
    if f is not None:
        return f
    if spec.get("kind") == "bmsemi_deepgate_fwd":
        try:
            fwd = deepgate_data()[0]                                  # only when no integer formula matched
        except ImportError as e:
            raise RuntimeError("this bundle's requantization needs BMsemi_Model's deepgate fwd (no integer formula "
                               "matched it at deploy time), and BMsemi_Model is not importable here") from e
        n = "requantization: BMsemi_Model's deepgate fwd (no integer formula matched it)"
        if n not in notes:
            notes.append(n)
        return lambda acc: np.asarray(fwd(np.asarray(acc, dtype=np.int64), np.eye(len(spec["bias"]), dtype=np.int8), np.asarray(spec["bias"]),
                                          np.asarray(spec["mult"]), np.asarray(spec["shift"]), spec["out_zp"], np.int8), dtype=np.int64)
    raise ValueError(f"the bundle's requantization is not replayable: {spec}")


def _layer(step, notes):
    ep = step["epilogue"]
    a = step["attrs"]
    L = N.Layer(step["name"], a, None, np.zeros(a["K"], dtype=np.int64), step["reads"], int(step["x2_input_offset"]),
                model_zp=int(step["model_zero_point"]), out=step["writes"])
    if "requant" in ep:
        L.requant = _requant(ep["requant"], notes)
    else:
        L.bias, L.shift, (L.lo, L.hi) = np.asarray(ep["bias"], dtype=np.int64), int(ep["shift"]), ep["clamp"]
    return L


def replay(folder, x=None):
    """x: another input instead of the bundle's test input (then nothing is compared: see `tensors`)."""
    folder = Path(folder)
    prog = json.loads((folder / "host_program.json").read_text(encoding="utf-8"))
    arrays = np.load(folder / "x2_program.npz")
    expected = np.load(folder / "expected.npz")
    old = [s["name"] for s in prog["steps"] if s["step"] == "x2_layer" and (not isinstance(s.get("x2"), dict)
                                                                          or not isinstance(s.get("epilogue"), dict))]
    if old:
        raise ValueError(f"bundle written by an older x2c deploy (no replay data for {old[0]}); deploy it again: "
                         f"x2c deploy --workload <model>")
    t = {"input": np.asarray(expected["input"] if x is None else x, dtype=np.int64)}
    rows, notes, stats = [], [], {"program_commands": 0, "compute_beats": 0}
    for step in prog["steps"]:
        if step["step"] == "x2_layer":
            L = _layer(step, notes)
            pkg = _package(step, arrays)
            P, hwd = N.im2col(N._src(t, L), L)
            y_u, st = xp.run_layer(pkg, P)
            g, taps, _ = xp.layer_shape(L.attrs)
            w_sum, _ = xp.run_layer(pkg, np.ones((1, g, taps), dtype=np.int64))     # sum of weights per output, from the cells
            acc = (y_u - (L.in_zp + L.model_zp) * w_sum[0]).T
            acc = acc.reshape(-1) if hwd is None else acc.reshape(-1, *hwd)
            t[L.out] = N.epilogue(acc, L)
            stats["program_commands"] += st["program_commands"]
            stats["compute_beats"] += st["compute_beats"]
            name, kind = L.out, "x2_layer"
        else:
            t[step["writes"]] = N._host_step((step["step"], step["writes"], *step["reads"]), t)
            name, kind = step["writes"], step["step"]
        exact = x is None and name in expected.files and np.array_equal(t[name], expected[name])
        rows.append({"step": name, "kind": kind, "exact": bool(exact)})
    bad = next((r["step"] for r in rows if not r["exact"]), None)
    return {"bundle": folder.as_posix(), "model": prog.get("model"), "exact": bad is None, "steps": len(rows),
            "first_mismatch": bad, "rows": rows, "x2_stats": stats, "notes": notes,
            "uses": "bundle files only (host_program.json, x2_program.npz, expected.npz) + the 4-bit Python X2 model",
            "output": prog.get("output"), "tensors": t}


def main_replay(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(_DOC_replay)
        return 0 if argv else 2
    rc = 0
    for f in argv:
        try:
            r = replay(f)
        except (OSError, KeyError, ValueError, TypeError, RuntimeError) as e:
            print(f"CANNOT REPLAY {f}: {type(e).__name__}: {e}")
            rc = 1
            continue
        r.pop("tensors")
        (Path(f) / "replay_report.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
        print(f"REPLAY {r['bundle']} ({r['model']}): {sum(x['exact'] for x in r['rows'])}/{r['steps']} steps exact, "
              f"{r['x2_stats']['program_commands']} cell writes, {r['x2_stats']['compute_beats']} compute beats")
        for n in r["notes"]:
            print(f"  note: {n}")
        print(f"  {'BUNDLE REPLAYS EXACTLY' if r['exact'] else 'MISMATCH at ' + str(r['first_mismatch'])}   [{r['uses']}]")
        rc |= 0 if r["exact"] else 1
    return rc


# ====================================================================================================
# x2c run
# ====================================================================================================
_DOC_run = "x2c run: run a deployed model on ANY input. The host's side: per X2 layer it makes the bytes for THIS input at run\ntime, sends them to the engine, reads the results back and finishes the layer; host steps run on the host.\n\n    x2c run deploy/mnist                          # the bundle's test input, Python model of the engine\n    x2c run deploy/mobilenetv2 --random 5         # a new random input (in the test input's value range)\n    x2c run deploy/mnist --input image.npy        # your own input (same shape as the test input)\n    x2c run deploy/mnist --engine rtl             # Ubuntu terminal: the engine RTL + the chip repo's X2 (Icarus)\n\nNeeds (files only, nothing about the model itself):\n  <bundle>/host_program.json            the steps: X2 layers (offsets, epilogue as data), adds, pool  (x2c deploy)\n  <bundle>/chip_program/cells.npz       the 1-bit cells and placement of every tile                    (x2c package)\n  <bundle>/chip_program/manifest.json   the engine design, its X2 settings and the chip's X2 size       (x2c package)\nPer X2 layer: im2col (host) -> the bytes for this input (compiler/chip_program.layer_program) -> the engine\n(--engine python: the bytes on a Python model of the engine and two X2 blocks; rtl: on x2_engine2.v in Icarus) ->\nthe READ values -> the layer sums (row folds added) -> offset correction, whose weight sums are MEASURED on the\nengine with an all-ones input (the host never sees the weights) -> the stored epilogue.\nChecked: the bundle's test input against expected.npz; any other input against a second, independent route, the\n4-bit Python replay of the bundle (x2c replay: other cells, other packing, other executor).\nWrites <bundle>/run/: output.npy, run_report.json.\nEvidence: the engine backend named in the report; NOT the configured fabric, NOT silicon."




class PythonEngine:
    name = "python"
    evidence = "Python model of the engine (x2_engine2.v rules) + two X2 golden blocks"

    def __init__(self, hw, cfg, **_):
        self.hw, self.cfg = hw, cfg

    def run(self, tag, ops, timeout=7200):
        return cp.execute(ops, self.hw, self.cfg)


class RTLEngine:
    name = "rtl"
    evidence = "engine RTL (hardware/rtl/x2_engine2.v) + the chip repo's behavioral X2, in Icarus"

    def __init__(self, hw, cfg, out=None, **_):
        (out / "sim").mkdir(parents=True, exist_ok=True)
        self.sim = Replay(out / "sim", cfg)

    def run(self, tag, ops, timeout=7200):
        vals, cycles, bad = self.sim.run(tag, ops)
        if bad or cycles is None:
            raise RuntimeError(f"{tag}: the engine simulation did not finish ({bad or 'no DONE line'})")
        return vals


ENGINES = {"python": PythonEngine, "rtl": RTLEngine}


def load_layers(folder):
    """{layer name: LayerPackage with the 1-bit cells} from chip_program/ + the manifest."""
    cpd = Path(folder) / "chip_program"
    if not (cpd / "cells.npz").is_file():
        raise FileNotFoundError(f"{cpd / 'cells.npz'} not found: run x2c package for this model first")
    man = json.loads((cpd / "manifest.json").read_text(encoding="utf-8"))
    arrays = np.load(cpd / "cells.npz")
    hw = man["hw"]
    out = {}
    for row in man["layers"]:
        if not row.get("ok"):
            raise ValueError(f"layer {row['name']} has no checked chip program: {row.get('error', 'see manifest')}")
        name = row["name"]
        placement = [[tuple(e) for e in tile] for tile in json.loads(str(arrays[f"{name}__placement"]))]
        cells = [np.asarray(arrays[f"{name}__tile{i}__cells"], dtype=np.int64) for i in range(len(placement))]
        out[name] = xp.LayerPackage(name, dict(row["attrs"]), hw, row["input_split_bits"], placement, cells, None,
                                    row["required_tdc_time_out"], 0)
    return out, man


def run(folder, x, engine="python", out=None, say=lambda s: None):
    from x2c.chip.x2 import X2Config
    folder = Path(folder)
    out = Path(out or folder / "run")
    out.mkdir(parents=True, exist_ok=True)
    prog = json.loads((folder / "host_program.json").read_text(encoding="utf-8"))
    pkgs, man = load_layers(folder)
    eng = ENGINES[engine](man["hw"], X2Config(**man["engine"]["x2_config"]), out=out)
    t, notes, rows = {"input": np.asarray(x, dtype=np.int64)}, [], []
    totals = {"bytes": 0, "reads": 0}
    for step in prog["steps"]:
        t0 = time.time()
        if step["step"] != "x2_layer":
            t[step["writes"]] = N._host_step((step["step"], step["writes"], *step["reads"]), t)
            rows.append({"step": step["writes"], "kind": step["step"], "where": "host"})
            continue
        L = _layer(step, notes)
        pkg = pkgs[L.name]
        P, hwd = N.im2col(N._src(t, L), L)
        if P.min() < 0 or P.max() > 255:
            raise ValueError(f"{L.name}: X2 inputs outside uint8 ({P.min()}..{P.max()}): this input is out of range")
        nb = cp.BUILT_ENGINE_BLOCKS if engine == "rtl" else None                     # the RTL engine drives 2 crossbars
        lp = cp.layer_program(pkg, P, blocks=nb)                                    # the bytes for THIS input
        y_u = cp.rebuild(pkg, P, lp, eng.run(L.name, cp.from_bytes(cp.to_bytes(lp.ops))))
        g, taps, _ = xp.layer_shape(L.attrs)
        ones = np.ones((1, g, taps), dtype=np.int64)
        lw = cp.layer_program(pkg, ones, blocks=nb)
        w_sum = cp.rebuild(pkg, ones, lw, eng.run(L.name + "__weight_sums", lw.ops))[0]   # measured, not read from a file
        acc = (y_u - (L.in_zp + L.model_zp) * w_sum).T
        acc = acc.reshape(-1) if hwd is None else acc.reshape(-1, *hwd)
        t[L.out] = N.epilogue(acc, L)
        totals["bytes"] += 4 * (len(lp.ops) + len(lw.ops))
        totals["reads"] += lp.counts["reads"] + lw.counts["reads"]
        rows.append({"step": L.out, "kind": "x2_layer", "where": f"engine ({eng.name})", "positions": int(P.shape[0]),
                     "bytes": 4 * len(lp.ops), "seconds": round(time.time() - t0, 2)})
        say(f"  {L.name:24s} {P.shape[0]:6d} positions  {4 * len(lp.ops):9d} bytes  {rows[-1]['seconds']} s")
    return {"tensors": t, "rows": rows, "notes": notes, "totals": totals, "output": prog["output"],
            "engine": eng.name, "evidence": eng.evidence}


def check(folder, x, r, is_test_input):
    """The test input: every tensor against expected.npz. Another input: every tensor against the 4-bit replay."""
    if is_test_input:
        ref = dict(np.load(Path(folder) / "expected.npz"))
        against = "expected.npz (the golden model)"
    else:
        ref = replay(folder, x)["tensors"]
        against = "the 4-bit Python replay of the bundle (x2c replay: other cells, packing and executor)"
    for row in r["rows"]:
        row["exact"] = row["step"] in ref and bool(np.array_equal(r["tensors"][row["step"]], ref[row["step"]]))
    return against


def main_run(argv=None):
    """x2c run with self-repair (--repair N, default 2; 0 = off): a failed run is diagnosed from its evidence and a
    mechanical cause fixed (agents/repair.py), then the run is repeated."""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("bundle", nargs="?")
    ap.add_argument("--repair", type=int, default=2)
    known, rest = ap.parse_known_args(argv)
    if known.bundle is None or "-h" in rest or "--help" in rest:
        return _main(argv)
    import x2c.agents.repair as bundle_repair
    folder = Path(known.bundle)
    report = folder / "run" / "run_report.json"

    def once():
        report.unlink(missing_ok=True)
        rc = _main([known.bundle, *rest])
        try:
            rep = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rep = None
        return rc, rep
    rc, record = bundle_repair.repair_run(folder, once, known.repair)
    if record["attempts"]:
        print(f"  self-repair: {record['status']} after {len(record['attempts'])} attempt(s)")
        if report.is_file():
            rep = json.loads(report.read_text(encoding="utf-8"))
            rep["repair"] = record
            report.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rc


def _main(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_run, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", help="a deploy bundle, e.g. deploy/mnist (with chip_program/ from x2c package)")
    ap.add_argument("--repair", type=int, default=2, metavar="N",
                    help="self-repair: up to N mechanical repairs of a failed run (agents/repair.py); 0 = off")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--input", help=".npy input, the same shape as the test input")
    g.add_argument("--random", type=int, metavar="SEED", help="a random input in the test input's value range")
    g.add_argument("--image", help="a picture (PNG/JPG, or BMsemi's *_R_channel_*.txt): needs  uv run --with pillow")
    ap.add_argument("--engine", choices=sorted(ENGINES), default="python")
    ap.add_argument("--wav", action="store_true", help="also write the output as run/output.wav (an audio model)")
    ap.add_argument("--sample-rate", type=int, default=16000, metavar="HZ", help="for --wav (default 16000)")
    ap.add_argument("--check-bytes", type=int, default=1, metavar="N",
                    help=".tflite bundles: positions per conv whose exact chip bytes are made and checked (default 1)")
    a = ap.parse_args(argv)
    folder = Path(a.bundle)
    man = folder / "manifest.json"
    if man.is_file() and json.loads(man.read_text(encoding="utf-8")).get("kind") == "tflite_int8":
        return run_tflite_bundle(folder, a)
    test_x = np.load(folder / "expected.npz")["input"]
    if a.input:
        x = np.load(a.input)
        if x.shape != test_x.shape:
            raise SystemExit(f"--input has shape {x.shape}, the model takes {test_x.shape}")
        source = a.input
    elif a.random is not None:
        x = np.random.default_rng(a.random).integers(int(test_x.min()), int(test_x.max()) + 1, size=test_x.shape)
        source = f"random, seed {a.random}, values {int(test_x.min())}..{int(test_x.max())}"
    elif a.image:
        x, source = image_input(a.image, test_x), a.image
    else:
        x, source = test_x, "the bundle's test input"
    is_test = bool(np.array_equal(x, test_x))
    t0 = time.time()
    print(f"RUN {folder.as_posix()} on {source}, engine: {a.engine}")
    r = run(folder, x, a.engine, say=lambda s: print(s, flush=True))
    against = check(folder, x, r, is_test)
    ok = all(row["exact"] for row in r["rows"])
    y = r["tensors"][r["output"]]
    out = folder / "run"
    np.save(out / "output.npy", y)
    files = write_outputs(np.asarray(y), out) if a.image else []
    if a.wav:
        files.append(wav_output(np.asarray(y), out, a.sample_rate))
    rep = {"bundle": folder.as_posix(), "input": source, "engine": r["engine"], "ok": ok, "checked_against": against,
           "steps": r["rows"], "totals": r["totals"], "notes": r["notes"], "seconds": round(time.time() - t0, 1),
           "output_shape": list(np.shape(y)), "evidence_level": r["evidence"] + "; NOT the configured fabric, NOT silicon"}
    (out / "run_report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    bad = next((row["step"] for row in r["rows"] if not row["exact"]), None)
    print(f"  {sum(row['exact'] for row in r['rows'])}/{len(r['rows'])} steps exact against {against}")
    print(f"  {r['totals']['bytes']} bytes sent, {r['totals']['reads']} reads; output {list(np.shape(y))} -> {(out / 'output.npy').as_posix()}")
    for f in files:
        print(f"  wrote {f.as_posix()}")
    print(f"RUN {'EXACT' if ok else 'MISMATCH at ' + str(bad)}   [{rep['evidence_level']}]   {rep['seconds']} s")
    return 0 if ok else 1


def image_input(path, test_x):
    """A picture -> the input of a classic bundle, by its shape: (1, 28, 28) binary (MNIST edge filter), or
    (3, H, W) scaled into the test input's value range (a classifier)."""
    from x2c import media
    img = media.load_image(path)
    if test_x.shape == (1, 28, 28):
        return media.mnist_input(img)
    if test_x.shape == (1, 8, 8):                                   # the team's MobileNetV2: an 8 x 8 digit
        from PIL import Image
        from x2c.frontend.bmsemi_models import digit_input
        return digit_input(np.asarray(Image.fromarray(img).convert("L")))
    if test_x.ndim == 3 and test_x.shape[0] == 3:
        from PIL import Image
        im = np.asarray(Image.fromarray(img).resize((test_x.shape[2], test_x.shape[1]), Image.BILINEAR), dtype=np.int64)
        lo, hi = int(test_x.min()), int(test_x.max())
        return (lo + im.transpose(2, 0, 1) * (hi - lo) // 255).astype(np.int64)
    raise SystemExit(f"no picture adapter for the input shape {test_x.shape}")


def picture_input(img, shape):
    """A picture -> an NHWC INT8 input: resized to the model's size, gray if it has 1 channel, pixel - 128 (0..255
    onto -128..127: the usual INT8 input whose calibration covered the pixel range)."""
    from PIL import Image
    _, H, W, C = shape
    im = Image.fromarray(img).resize((W, H), Image.BILINEAR)
    a = np.asarray(im.convert("L"))[..., None] if C == 1 else np.asarray(im.convert("RGB"))
    return (a.astype(np.int64) - 128).astype(np.int8)[None]


def model_outputs(y, q, out):
    """Any model's output as files people can open: a class vector -> top5.json (with the dequantized scores),
    an image-shaped output (N, H, W, 1 or 3) -> output.png; always output.npy (written by the caller)."""
    from x2c import media
    s, z = (q.get("scale") or [None])[0], (q.get("zero_point") or [0])[0]
    v = np.asarray(y)
    if v.ndim == 2 and v.shape[0] == 1 or v.ndim == 1:
        v = v.reshape(-1)
        deq = (v.astype(np.float64) - z) * s if s else v.astype(np.float64)
        top = [{"class": int(i), "value": int(v[i]), "score": round(float(deq[i]), 6)} for i in np.argsort(-deq, kind="stable")[:5]]
        return [media.save_json(top, out / "top5.json")]
    if v.ndim == 4 and v.shape[0] == 1 and v.shape[3] in (1, 3) and min(v.shape[1:3]) >= 8:
        from PIL import Image
        a = ((v[0].astype(np.int64) - v.min()) * 255 // max(int(v.max()) - int(v.min()), 1)).astype(np.uint8)
        Image.fromarray(a[..., 0] if a.shape[2] == 1 else a).save(out / "output.png")
        return [out / "output.png"]
    return []


def write_outputs(y, out):
    """The output as a file people can open: a 2-D map -> PNG, a vector -> the top-5 classes as JSON."""
    from x2c import media
    if y.ndim == 2:
        return [media.save_gray(y, out / "edge_map.png")]
    if y.ndim == 1:
        top = [{"class": int(i), "score": int(y[i])} for i in np.argsort(-y, kind="stable")[:5]]
        return [media.save_json(top, out / "top5.json")]
    return []


def wav_output(y, out, rate, q=None):
    """--wav: the output as run/output.wav; q = the output tensor's quantization (scale, zero point lists) if known."""
    from x2c import media
    try:
        return media.save_wav(y, out / "output.wav", rate, scale=q["scale"][0] if q else None,
                              zero_point=q["zero_point"][0] if q else 0)
    except ValueError as e:
        raise SystemExit(f"--wav: the output is {e}") from e


def run_tflite_bundle(folder, a):
    """x2c run on a bundle of x2c deploy --tflite (any INT8 .tflite model)."""
    test_x = np.load(folder / "expected.npz")["input"]
    if a.input:
        x = np.load(a.input).astype(np.int8)
        if x.shape != test_x.shape:
            raise SystemExit(f"--input has shape {x.shape}, the model takes {test_x.shape}")
        source = a.input
    elif a.random is not None:
        x, source = np.random.default_rng(a.random).integers(-128, 128, size=test_x.shape).astype(np.int8), f"random INT8, seed {a.random}"
    elif a.image:
        from x2c import media
        img = media.load_image(a.image)
        if test_x.ndim != 4 or test_x.shape[3] not in (1, 3):
            raise SystemExit(f"no picture adapter for the input shape {test_x.shape} (an NHWC image with 1 or 3 channels is)")
        letter = None
        out_shape = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["output"]["shape"]
        detector = len(out_shape) == 3 and out_shape[2] == 6                 # (1, N, 6) boxes: YOLO's letterbox input
        if detector and test_x.shape[3] == 3 and test_x.shape[1] == test_x.shape[2]:
            boxed, letter = media.letterbox(img, test_x.shape[1])
            x, source = media.yolo_input(boxed), f"{a.image} ({img.shape[1]} x {img.shape[0]}, letterboxed to {test_x.shape[1]})"
        else:
            x = picture_input(img, test_x.shape)
            source = f"{a.image} ({img.shape[1]} x {img.shape[0]}, resized to {test_x.shape[2]} x {test_x.shape[1]})"
    else:
        x, source = test_x, "the bundle's test input"
    print(f"RUN {folder.as_posix()} on {source} (fast engine model over the bundle's X2 cells)")
    r = run_bundle(folder, x, a.check_bytes, say=lambda s: print(s, flush=True))
    out = folder / "run"
    out.mkdir(parents=True, exist_ok=True)
    y = r.pop("output")
    np.save(out / "output.npy", y)
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if a.image and y.ndim == 3 and y.shape[2] == 6:                       # (1, N, 6): boxes, score, class
        from x2c import media
        q = man["output"]
        dets = media.yolo_detections(y, q["scale"][0], q["zero_point"][0], letter, test_x.shape[1])
        r["detections"] = dets
        media.save_json(dets, out / "detections.json")
        media.draw_detections(img, dets, out / "result.png")
        print(f"  {len(dets)} detections (score >= 0.25): "
              + ", ".join(f"{d['name']} {d['score']}" for d in dets[:8]) + (" ..." if len(dets) > 8 else ""))
        print(f"  wrote {(out / 'result.png').as_posix()} and detections.json")
    elif not (a.image and y.ndim == 3 and y.shape[2] == 6):
        for f in model_outputs(y, man["output"], out):
            print(f"  wrote {f.as_posix()}")
    if a.wav:
        print(f"  wrote {wav_output(y, out, a.sample_rate, man['output']).as_posix()} ({a.sample_rate} Hz)")
    t = r.get("tflite")
    ok = r["bytes_checked_layers"]["exact"] == r["bytes_checked_layers"]["layers"] and (t is None or t["anchored_chain_exact"])
    rep = {"bundle": folder.as_posix(), "input": source, "ok": ok, **r,
           "evidence_level": "fast engine model over the X2 cells (== chip bytes on samples) + TFLite reference "
                             "kernels; NOT the configured fabric, NOT silicon"}
    (out / "run_report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(f"RUN {'EXACT' if ok else 'MISMATCH'}   [{rep['evidence_level']}]   -> {(out / 'output.npy').as_posix()}")
    return 0 if ok else 1


# ====================================================================================================
# x2c fix
# ====================================================================================================
_DOC_fix = "The fix agent: when a deploy is not exact, change the X2-path code until it is, on a new branch you review and merge.\n\n    x2c fix --workload deepgate --llm openrouter         # real model: it writes the fix (PAID, capped per task)\n    x2c fix --workload deepgate --demo-bug sign          # free: put a known bug in a throw-away workspace and watch\n                                                         #       the stand-in find and undo it (never pushed)\n    x2c fix --workload deepgate --demo-bug sign --llm openrouter   # the same demo with the real model (PAID)\n\nSteps (agents/repair.py): a git worktree of HEAD on branch fix/<workload>-<time> in .x2c_fix/ -> the deploy runs\nthere -> A3 names the cause -> the agent reads the code and edits ONLY the X2 path (compiler/x2.py,\nverification/x2_checks.py) -> code checks: only allowed files changed, the deploy is VERIFIED again, the X2-path tests pass ->\ncommit + push the branch (--no-push keeps it local) -> you open the pull request and merge it. Nothing reaches main\nby itself, and a fix that does not pass every check is thrown away.\nReport: reports/fix_report.json"

KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def main_fix(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_fix, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=["deepgate", "mnist", "mobilenetv2"], required=True)
    ap.add_argument("--llm", choices=["mock", "groq", "openrouter"], default="mock",
                    help="who writes the fix (mock = a stand-in that knows only the demo bugs: free)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--demo-bug", choices=sorted(fa.DEMO_BUGS), default=None,
                    help="put this known bug into the workspace first (demo; never pushed)")
    ap.add_argument("--no-push", action="store_true", help="commit the fix on its branch but do not push it")
    ap.add_argument("--keep", action="store_true", help="keep the workspace folder (.x2c_fix/...) afterwards")
    ap.add_argument("--max-checks", type=int, default=3, help="how often the agent may run the checks")
    ap.add_argument("--ir", default=None, help="deploy with this IR file (no BMsemi_Model)")
    ap.add_argument("--synthetic", action="store_true", help="deploy with stand-in data (no BMsemi_Model)")
    a = ap.parse_args(argv)
    if a.llm in KEYS and not os.environ.get(KEYS[a.llm]):
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(KEYS[a.llm]))
    if a.llm == "mock" and not a.demo_bug:
        print("note: --llm mock knows only the demo bugs; for a real bug use --llm openrouter (paid)")
    if a.llm == "openrouter":
        from x2c.agents.llm import OpenRouter
        llm = OpenRouter(model=a.model, agent="A3")
    elif a.llm == "groq":
        from x2c.agents.llm import GroqLLM
        llm = GroqLLM(model=a.model)
    else:
        llm = fa.MockFixLLM()
    extra = (["--ir", str(Path(a.ir).resolve())] if a.ir else []) + (["--synthetic"] if a.synthetic else [])
    print(f"FIX AGENT  workload={a.workload}  llm={a.llm}" + (" (stand-in: NOT a real model)" if a.llm == "mock" else "")
          + (f"  demo bug={a.demo_bug}" if a.demo_bug else ""))
    if a.demo_bug:                                   # a planted bug: never a real case in the casebook (G85)
        os.environ["X2C_PLANTED_BUG"] = a.demo_bug
    rec = fa.fix(a.workload, llm, demo_bug=a.demo_bug, deploy_extra=extra, push=not a.no_push,
                 max_checks=a.max_checks, keep=a.keep)
    ag = rec.get("agent") or {}
    if ag:
        print(f"  agent: {ag.get('stopped')} after {ag.get('steps')} tool calls, {rec.get('checks_used')} check run(s)"
              + (f" | model {ag['model']}" if ag.get("model") else "") + (f" | cost ${ag['cost_usd']:.3f}" if ag.get("cost_usd") else "")
              + (f" | llm error: {ag['llm_error'][:120]}" if ag.get("llm_error") else ""))
        if (ag.get("answer") or {}).get("summary"):
            print(f"  agent says (checked by code above, wording unchecked): {ag['answer']['summary'][:300]}")
    for e in rec.get("edits", []):
        print(f"  edit {e['path']}:\n    - {e['old'].strip()[:160]}\n    + {e['new'].strip()[:160]}")
    print(f"RESULT: {rec.get('status')}")
    out = paths.ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "fix_report.json").write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print("report: reports/fix_report.json")
    return 0 if rec.get("status") in ("fixed_pushed", "fixed_local", "fixed_demo", "nothing_to_fix") else 1
