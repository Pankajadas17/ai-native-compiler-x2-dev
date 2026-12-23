"""Collect one run's results into results/: the files, grouped by area, and summary.md + summary.json.

    python3 tools/collect_results.py --run demo --out results       # in the workflows (after every step)

Only files that this run really wrote are collected; nothing is assumed. For the chosen run, the outputs it must
produce are "mandatory": one that is missing is listed (and the workflow shows a warning); every other output is
optional and reported only when present. With $GITHUB_STEP_SUMMARY set, summary.md is also written to the run's page.
Standard library only, so it works even when the Python environment step failed.
"""
import argparse
import json
import os
import shutil
import subprocess
import time
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 25_000_000          # a file larger than this is listed, not copied (artifact size)

# area -> (what it is, source globs relative to the project folder)
AREAS = {
    "pipeline": ("x2c pipeline: stage table, logs, chip status", ["reports/pipeline/**/*"]),
    "coverage": ("x2c coverage: where every op of a model runs, and what could move to the eFPGA", ["reports/coverage/**/*"]),
    "tests": ("pytest: JUnit XML and the console log", ["reports/tests/*"]),
    "models": ("deployment bundles: plan, host program, cells, expected outputs, chip program, runs, simulations",
               ["deploy/**/*"]),
    "x2": ("X2 CIM: X2 checks, engine simulations, layer runs on the engine RTL, YOLO26n INT8 checks",
           ["chip_build/x2_check/**/*", "chip_build/x2_engine2_sim/**/*", "reports/chip_layer_e2e/**/*", "reports/yolo_int8/**/*"]),
    "efpga": ("FABulous eFPGA on the chip: synthesis, place and route, bitstreams, V0 audits, operator chain and netlist simulation",
              ["chip_build/**/*", "reports/chip_chain_report.json", "reports/chip_jobs/**/*"]),
    "formal": ("formal proofs (Yosys SAT, SymbiYosys) and Verilator lint", ["reports/formal/**/*", "chip_build/formal/**/*"]),
    "fabric": ("the engine's bitstream on the configured fabric RTL: results, corrupted-bitstream checks, the baked netlist",
               ["reports/fabric_sim.json", "chip_build/fabric_sim/x2_engine2/configured_fabric.v",
                "chip_build/fabric_sim/x2_engine2/x2_engine2_on_fabric.v", "chip_build/fabric_sim/x2_engine2/bake_stat.txt",
                "chip_build/fabric_sim/*/manifest.json"]),
    "agents": ("agents: A1-A4 runs, debugging, evaluations, the fix agent, mutation testing",
               ["reports/agents/**/*", "reports/*agent*", "reports/rtl_agent_logs/**/*", "reports/a2_failed/**/*", "reports/*chain_debug*", "reports/deploy_debug*", "reports/fix_report.json",
                "reports/eval_a3_summary.json", "reports/eval_a3_answers.json", "reports/eval_a4_summary.json", "reports/mapping_plan.json",
                "reports/eval_a1_summary.json", "reports/eval_a1_logs/*", "reports/a3_inbox/*", "reports/agents/compare.md", "reports/a4_mutation_report.*",
                "reports/code_mutants/**/*"]),
    "logs": ("the workflow's own step logs", ["demo_logs/*"]),
}
EXCLUDE_FROM_EFPGA = ("chip_build/x2_check/", "chip_build/x2_engine2_sim/", "chip_build/fabric_sim/")  # in x2 / fabric

# what each run choice must produce (relative to the project folder)
MANDATORY = {
    "tests": ["reports/tests/junit.xml"],
    "pipeline": ["reports/pipeline/report.json", "reports/pipeline/REPORT.md", "reports/formal/report.json",
                 "reports/chip_chain_report.json", "deploy/mobilenetv2/report.json", "deploy/mnist/report.json",
                 "deploy/deepgate/report.json", "reports/fabric_sim.json", "reports/pipeline/build.json"],
    "proof": ["reports/agents/summary.json", "reports/fix_report.json"],     # planted bugs: only in this run (G84)
    "mapped": [],                                                            # the workflow passes the model's report (G90)
    "compare": [],                                                           # the workflow passes the compare report (G91)
}
MANDATORY["demo"] = MANDATORY["pipeline"] + ["deploy/yolo26n/report.json", "deploy/yolo26n/run/result.png",
                                             "deploy/mnist/run/edge_map.png",
                                             "deploy/tcam/report.json", "deploy/tcam/results.json",
                                             "deploy/keras_mobilenet_v2/report.json", "deploy/keras_mobilenet_v2/run/top5.json"]
MANDATORY["full"] = MANDATORY["demo"]           # the tests are their own job of a full check, and so is the planted-bug proof
NOT_IN_PROJECT = {"fp4llm": "FP4LLM (Qwen), the team's language-model research track"}


def _json(p):
    try:
        return json.loads((ROOT / p).read_text())
    except (OSError, ValueError):
        return None


def collect(out):
    copied, skipped, seen = {}, [], set()
    for area, (_, globs) in AREAS.items():
        files = []
        for g in globs:
            for p in sorted(ROOT.glob(g)):
                rel = p.relative_to(ROOT).as_posix()
                if not p.is_file() or "__pycache__" in rel or rel in seen:
                    continue
                if area == "efpga" and rel.startswith(EXCLUDE_FROM_EFPGA + ("chip_build/formal/",)):
                    continue
                seen.add(rel)
                if p.stat().st_size > MAX_BYTES:
                    skipped.append(f"{rel} ({p.stat().st_size // 1_000_000} MB, over the {MAX_BYTES // 1_000_000} MB limit)")
                    continue
                dst = out / area / rel
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, dst)
                files.append(rel)
        copied[area] = files
    return copied, skipped


def tests_summary():
    try:
        root = ET.parse(ROOT / "reports/tests/junit.xml").getroot()
    except (OSError, ET.ParseError):
        return None
    s = root if root.tag == "testsuite" else root.find("testsuite")
    a = {k: int(float(s.get(k, 0))) for k in ("tests", "failures", "errors", "skipped")}
    a["passed"] = a["tests"] - a["failures"] - a["errors"] - a["skipped"]
    a["seconds"] = round(float(s.get("time", 0)), 1)
    a["failed_tests"] = [f"{c.get('classname')}::{c.get('name')}" for c in s.iter("testcase")
                         if c.find("failure") is not None or c.find("error") is not None][:30]
    return a


def models_summary():
    out = {}
    for rep in sorted(ROOT.glob("deploy/*/report.json")):
        d, name = rep.parent, rep.parent.name
        r = _json(rep.relative_to(ROOT)) or {}
        m = {"deployed_ok": r.get("ok"), "checks": r.get("checks"), "x2_layers": r.get("x2_layers"),
             "evidence": r.get("evidence_level")}
        rp = _json(f"deploy/{name}/replay_report.json")
        if rp:
            m["replay_exact"] = rp.get("exact")
        mf = _json(f"deploy/{name}/chip_program/manifest.json")
        if mf:
            m["chip_program_ok"], m["chip_program_layers"] = mf.get("ok"), len(mf.get("layers") or [])
        run = _json(f"deploy/{name}/run/run_report.json")
        if run:
            m["run_ok"], m["run_input"] = run.get("ok"), run.get("input")
            if "detections" in run:
                m["detections"] = len(run["detections"])
            if run.get("tflite"):
                t = run["tflite"]
                m["tflite_values_different"] = f"{t.get('output_values_different')}/{t.get('output_values')}"
        if r.get("searches") is not None:                                     # x2c tcam
            m["searches"], m["hits"] = r["searches"], r.get("hits")
            m["verilog_x2"] = (r.get("simulation_verilog") or {}).get("pass")
        pa = r.get("programming_accuracy") or {}
        if pa:
            m["weak_cells_percent"], m["wrong_cells_percent_at_least"] = pa.get("weak_share_percent"), pa.get("expected_wrong_percent_at_least")
        l1 = r.get("latency_1bit") or {}
        if l1.get("latency_us") is not None:
            m["latency_us_1bit"] = l1["latency_us"]
        si = (r.get("a1") or {}).get("silicon_estimate") or {}
        if si:
            m["latency_us"], m["latency_us_silicon_estimate"] = (r.get("a1") or {}).get("latency_us"), si.get("latency_us")
        man = _json(f"deploy/{name}/manifest.json") or {}
        if r.get("searches") is not None:
            m["kind"], m["x2_ops"], m["reference"] = "TCAM search", "2 blocks", "the team's TCAM search"
            m["run_ok"] = r.get("ok")                                         # the searches are its run
        elif man:
            m["kind"] = "converted to INT8 .tflite" if (d / "convert_report.json").is_file() else "INT8 .tflite"
            m["x2_ops"] = sum((man.get("split") or {}).get("x2", {}).values())
            m["host_by_tflite"] = sum(((man.get("split") or {}).get("host_by_tflite_kernel") or {}).values())
            m["reference"] = "TFLite" + (" (every tensor)" if (r.get("checks") or {}).get("chained_exact") else "")
            m["latency_us"] = (man.get("a1") or {}).get("latency_us")
            mp = man.get("mapping") or {}
            if mp:                                                    # G87: mapped by the team's file (YOLO26n)
                t = mp.get("totals") or {}
                m["mapping"] = (f"team file: {t.get('max_pes_one_layer')}/{t.get('crossbars')} crossbars busiest layer, "
                                f"{t.get('cost_cycles', 0):,} cycles")
        else:
            m["kind"], m["x2_ops"] = "team model", r.get("x2_layers")
            m["reference"] = "the team's own code"
        cr = _json(f"deploy/{name}/convert_report.json")
        if cr:
            m["convert_error_percent"] = (cr.get("check_vs_original") or {}).get("max_error_percent_of_range")
        m["outputs"] = sorted(p.name for p in (d / "run").iterdir() if p.suffix in (".png", ".json", ".wav")
                              and p.name != "run_report.json") if (d / "run").is_dir() else []
        if (d / "results.txt").is_file():
            m["outputs"] = ["results.json", "results.txt"]
        if not m["outputs"] and (d / "run" / "output.npy").is_file():
            m["outputs"] = ["output.npy"]
        m["pictures"] = sorted(p.name for p in (d / "run").glob("*.png")) if (d / "run").is_dir() else []
        out[name] = m
    return out


def efpga_summary():
    st = _json("reports/pipeline/chip_status.json") or {}
    designs = {k: v for k, v in (st.get("designs") or {}).items() if v.get("status") != "not run"}
    chain = _json("reports/chip_chain_report.json") or {}
    return {"designs": designs, "operator_chain": {r["op"]: r.get("verdict") for r in chain.get("results", [])} or None,
            "two_block_engine": st.get("two_block_engine"), "layers_simulated": st.get("layers_simulated")}


def formal_summary():
    f = _json("reports/formal/report.json")
    if not f:
        return None
    rows = f.get("rows", [])
    return {"ok": f.get("ok"), "passed": sum(1 for r in rows if r.get("ok")), "total": len(rows),
            "failed": [r.get("check") for r in rows if not r.get("ok")], "chip_repo_unchanged": f.get("chip_repo_unchanged")}


def agents_summary():
    out = {}
    s = _json("reports/agents/summary.json")
    if s is not None:
        out["eval_agents"] = s
    fx = _json("reports/fix_report.json")
    if fx:
        out["fix_agent"] = {"workload": fx.get("workload"), "demo_bug": fx.get("demo_bug"), "status": fx.get("status"),
                            "a3_cause": ((fx.get("deploy_before") or {}).get("a3") or {}).get("final_cause"),
                            "final_check": (fx.get("final_check") or {}).get("why")}
    for name in ("chain_debug_report.json", "chip_chain_debug_report.json", "deploy_debug_report.json", "rtl_agent_report.json",
                 "eval_a3_summary.json", "eval_a4_summary.json"):
        d = _json(f"reports/{name}")
        if d is not None:
            if isinstance(d, dict):
                out[name.removesuffix(".json")] = {k: d[k] for k in list(d)[:12] if isinstance(d[k], (str, int, float, bool))} or "present"
            else:
                out[name.removesuffix(".json")] = f"{type(d).__name__} of {len(d)}" if hasattr(d, "__len__") else "present"
    return out


def fabric_summary():
    f = _json("reports/fabric_sim.json")
    if not f:
        return None
    cb = f.get("correct_bitstream") or {}
    controls = f.get("controls") or []
    return {"ok": f.get("ok"), "settings": cb.get("x2_settings_from_bitstream"),
            "reads": sum(l.get("reads") or 0 for l in cb.get("layers", [])),
            "controls": f"{sum(1 for c in controls if c.get('failed_as_it_must'))}/{len(controls)}"}


def tools_summary():
    b = _json("reports/pipeline/build.json")
    return (b or {}).get("tools")


def pipeline_summary():
    p = _json("reports/pipeline/report.json")
    if not p:
        return None
    return {"verdict": p.get("verdict"), "stages_passed": p.get("stages_passed"), "seconds": p.get("seconds"),
            "stages": [{"stage": s.get("title"), "status": {True: "PASS", False: "FAIL"}.get(s.get("ok"), s.get("status")),
                        "summary": (s.get("summary") or "")[:160]}
                       for s in p.get("stages", [])], "not_proven": p.get("not_proven")}


def safe(fn):
    """One part's summary; a file it cannot read costs that part, never the whole collection."""
    try:
        return fn()
    except Exception as e:  # noqa: BLE001
        return {"error": f"{type(e).__name__}: {e}"}


def _commit():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    except OSError:
        return None


def _bmsemi():
    """Which BMsemi_Model commit this run used, and whether it is the pinned one."""
    try:
        used = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT / "BMsemi_Model", capture_output=True, text=True).stdout.strip()
        pinned = json.loads((ROOT / "config" / "external_repos.json").read_text())["BMsemi_Model"]["commit"]
    except (OSError, ValueError, KeyError):
        return None
    return {"commit": used or None, "pinned": pinned, "is_pinned": used == pinned} if used else {"commit": None, "pinned": pinned}


OK, BAD, NA = "✅", "❌", "—"


def _gate(r):
    """An agent row's must-pass score (older runs have no 'gate': their score is used)."""
    g = r.get("gate", r.get("score"))
    return g if isinstance(g, (list, tuple)) else None


def _mark(v):
    return OK if v is True else BAD if v is False else NA


def _us(v):
    if not v:
        return NA
    return f"{v / 1e6:.2f} s" if v >= 1e6 else f"{v / 1e3:.1f} ms" if v >= 1e3 else f"{v:.0f} µs"


def verdict(s):
    """(passed, [what failed]) for the whole run."""
    bad = [f"missing output `{m}`" for m in s["missing_mandatory"]]
    p, t, f = s.get("pipeline"), s.get("tests"), s.get("formal")
    if p and p.get("verdict") == "FAIL":
        bad += [f"pipeline stage **{x['stage']}**: {x['summary']}" for x in p["stages"] if x["status"] == "FAIL"] or ["pipeline failed"]
    if t and t["failures"] + t["errors"]:
        bad += [f"test `{x}`" for x in t["failed_tests"]] or [f"{t['failures'] + t['errors']} tests failed"]
    for n, m in (s.get("models") or {}).items():
        if m.get("deployed_ok") is False or m.get("run_ok") is False:
            bad.append(f"model **{n}**: {'deploy' if m.get('deployed_ok') is False else 'run on a new input'} not exact")
    if f and f.get("failed"):
        bad.append("formal/lint: " + ", ".join(f["failed"]))
    fx = (s.get("agents") or {}).get("fix_agent")
    if fx and fx.get("status") not in ("fixed_demo", "fixed", None):
        bad.append(f"fix agent: {fx.get('status')}")
    return not bad, bad


def markdown(s):
    for k in ("pipeline", "tests", "models", "efpga", "formal", "agents"):
        if isinstance(s.get(k), dict) and set(s[k]) == {"error"}:
            s = {**s, k: None, "errors": s.get("errors", []) + [f"{k}: {s[k]['error']}"]}
    s["efpga"] = s.get("efpga") or {"designs": {}, "operator_chain": None}
    passed, bad = verdict(s)
    env = os.environ
    run_url = (f"{env['GITHUB_SERVER_URL']}/{env['GITHUB_REPOSITORY']}/actions/runs/{env['GITHUB_RUN_ID']}"
               if env.get("GITHUB_RUN_ID") else None)
    num = env.get("GITHUB_RUN_NUMBER")
    b = s.get("bmsemi") or {}
    team = (f"`{b['commit'][:7]}` ({'pinned' if b.get('is_pinned') else 'latest, NOT the pinned ' + b['pinned'][:7]})"
            if b.get("commit") else "not used")
    L = [f"# {OK if passed else BAD} x2c · `{s['run']}` run{' #' + num if num else ''} · {'PASSED' if passed else 'FAILED'}", "",
         f"**Code** `{s['commit']}` · **Team models (BMsemi_Model)** {team} · **When** {s['generated']}", "",
         "> Evidence: exact simulation (Python models, RTL with the chip's X2 model, and the engine's real bitstream on the "
         "configured fabric RTL when the pipeline ran) and the real FABulous chip flow. Not timing-annotated, not silicon.", ""]
    if bad:
        L += ["## " + BAD + " What failed", ""] + [f"- {x}" for x in bad] + [""]
    ly = s.get("layers")
    if isinstance(ly, list) and ly:                       # G90: x2c mapped
        L += ["## Models on the X2 crossbars, as their mapping files say (x2c mapped)", "",
              "| Model | Input | Layers | Exact vs TFLite | Values | Busiest layer | On the fabricated crossbars | C waves | More rows per PE than the file counts | Files |",
              "|---|---|--:|---|--:|---|---|--:|---|---|"]
        for r in ly:
            vs = (f"{OK} {r['exact_layers']}/{r['layers_run']}" if r.get("all_exact")
                  else f"{BAD} {r['exact_layers']}/{r['layers_run']} ({r['differs_from_tflite']} values differ)")
            more = ", ".join(map(str, r.get("layers_more_crossbars_than_file") or [])) or "-"
            L.append(f"| {r['model']} | {r['input']} | {r['layers_run']} of {r['layers_in_file']} | {vs} | {r['output_values']:,} | "
                     + (f"{r['max_pes_at_once']} PEs at once (of {r['pes_planned']} planned) | " if r.get("max_pes_at_once") is not None
                        else f"{r['max_crossbars_one_layer']} of {r['crossbars_hardware']} crossbars | ")
                     + (f"{r['rounds_on_fabricated_chip_total']:,} rounds on {r['fabricated_crossbars']} (up to {r['max_rounds_on_fabricated_chip']:,} per layer) | "
                        if r.get("rounds_on_fabricated_chip_total") is not None else "- | ")
                     + f"{r['layers_with_c_waves']} | "
                     f"{('layers ' + more) if more != '-' else '-'} | `{r['folder']}` |")
        L += ["", "A PE is a job of the mapping file (512 planned), not silicon: the fabricated chip has 2 crossbars, so the "
              "jobs take turns on them (rounds counted in x2c's 32 x 32 units; the fabricated size is to be confirmed). "
              "Evidence: x2c's X2 model per each model's mapping file, checked against TFLite; NOT silicon.", ""]
    cp = s.get("compare")
    if isinstance(cp, list) and cp:                       # G91: x2c compare
        L += ["## Layers on the X2 vs the team's float embedding values (x2c compare)", "",
              "| Model | Layer | Reference | Input | Activation | Correlation | Mean diff | Max diff | Verdict |",
              "|---|---|---|---|---|--:|--:|--:|---|"]
        for r in cp:
            vs = f"{OK} match (within INT8 rounding)" if r.get("match") else f"{BAD} different: check model file, input, resize, layer"
            L.append(f"| {r['model']} | {r['layer']} {r['name']} | `{Path(str(r['embedding'])).name}` | {r['input']}, {r['resize']} | "
                     f"{r['activation_applied']} | {r['corr']} | {r['mean_diff']} | {r['max_diff']} ({r['max_diff_in_int8_steps']} INT8 steps) | {vs} |")
        L += ["", "The X2 result is INT8 (exact against TFLite); the reference keeps decimals, so about one INT8 step of "
              "difference is expected. Evidence: x2c's X2 model and TFLite; NOT silicon.", ""]
    if s["run"] != "proof":                               # G84: real failures only; planted bugs live in the proof run
        rf = s.get("real_failures") or []
        L += ["## Real failures", ""]
        if isinstance(rf, dict):
            L += [f"Could not read: {rf.get('error')}", ""]
        elif not rf:
            L += ["None: no stage failed, so no debugging was triggered (A3 runs only on a real failure).", ""]
        else:
            L += ["| Where | What | A3's cause | Repair |", "|---|---|---|---|"]
            L += [f"| {x['where']} | {x['what']} | {x.get('a3') or '-'} | {x.get('repair') or '-'} |" for x in rf]
            L += [""] + [f"- {x['case']}" for x in rf if x.get("case")] + [""]
    else:
        L += ["> Proof run: every bug below was planted on purpose to measure the agents; none is a real failure.", ""]

    # ---- at a glance
    rows = []
    req = len(MANDATORY.get(s["run"], []))
    if req:
        rows.append(("Required outputs", _mark(not s["missing_mandatory"]), f"{req - len(s['missing_mandatory'])}/{req} present"))
    p = s.get("pipeline")
    if p:
        rows.append(("Pipeline", _mark(p["verdict"] != "FAIL"), f"{p['stages_passed']} stages in {p['seconds'] / 60:.1f} min"))
    t = s.get("tests")
    if t:
        rows.append(("Tests", _mark(not (t["failures"] + t["errors"])),
                     f"{t['passed']} passed · {t['failures'] + t['errors']} failed · {t['skipped']} skipped ({t['seconds'] / 60:.1f} min)"))
    ms = s.get("models") or {}
    if ms:
        good = sum(1 for m in ms.values() if m.get("deployed_ok") and m.get("run_ok") is not False)
        rows.append(("Models on the chip path", _mark(good == len(ms)), f"{good}/{len(ms)} verified: {', '.join(ms)}"))
    fab = s.get("fabric")
    if fab:
        rows.append(("Engine on the configured fabric", _mark(fab.get("ok")),
                     f"MNIST chip program {'exact' if fab.get('ok') else 'NOT exact'} ({fab.get('reads')} reads); "
                     f"X2 settings from the bitstream {'ok' if fab.get('settings') else 'WRONG'}; "
                     f"wrong bitstreams rejected {fab.get('controls')}"))
    designs = s["efpga"]["designs"] or {}
    eng = designs.get("x2_engine2")
    if eng:
        rows.append(("Deployment engine (eFPGA, 1-bit cells)", _mark(eng.get("status") == "ok" and eng.get("meets_project_clock") is not False),
                     f"`x2_engine2`: {eng.get('logic_cells')}/2160 logic cells · {eng.get('pins')}/36 pins · {eng.get('fmax_mhz')} MHz · "
                     f"bitstream audit {eng.get('v0_audit')}"))
    run = (_json("reports/pipeline/report.json") or {})
    st_run = next((x for x in run.get("stages", []) if x.get("key") == "run" and x.get("status") == "ran"), None)
    if st_run and isinstance(st_run.get("facts"), dict):
        fr = {k: v for k, v in st_run["facts"].items() if isinstance(v, dict) and "steps_exact" in v}
        if fr:
            rows.append(("1-bit chip program = 4-bit model", _mark(all(v.get("ok") for v in fr.values())),
                         "new random input, every tensor: " + ", ".join(f"{k} {v['steps_exact']}" for k, v in fr.items())))
    f = s.get("formal")
    if f:
        rows.append(("Formal proofs + lint", _mark(not f["failed"]), f"{f['passed']}/{f['total']}"))
    ag = s.get("agents") or {}
    if ag.get("fix_agent"):
        fx = ag["fix_agent"]
        rows.append(("Fix agent (A3 + repair)", _mark(fx["status"] in ("fixed_demo", "fixed")), f"planted bug → A3 named `{fx['a3_cause']}` → {fx['status']}"))
    ev = ag.get("eval_agents")
    if isinstance(ev, dict) and ev.get("rows"):
        req = [r for r in ev["rows"] if not r.get("benchmark_only")]
        gates = [_gate(r) for r in req]
        unfinished = [r.get("agent") for r, g in zip(req, gates) if not g]
        gs = [g for g in gates if g]
        bench = [r for r in ev["rows"] if r.get("benchmark_only") and isinstance(r.get("score"), (list, tuple))]
        model_own = [r for r in ev["rows"] if isinstance(r.get("score"), (list, tuple))]
        rows.append(("Agents A1–A4", _mark(all(a == b for a, b in gs) and not unfinished),
                     f"{sum(a for a, _ in gs)}/{sum(b for _, b in gs)} results the compiler uses "
                     f"(model `{ev.get('model')}`{', free stand-in' if ev.get('llm') == 'mock' else ''})"
                     + (f"; did not finish: {', '.join(unfinished)}" if unfinished else "")
                     + (f" · model's own answers {sum(r['score'][0] for r in model_own)}/"
                        f"{sum(r['score'][1] for r in model_own)}" if model_own else "")
                     + "".join(f" · practice designs ({r['agent']}) {r['score'][0]}/{r['score'][1]}" for r in bench)))
    if rows:
        L += ["## At a glance", "", "| | | |", "|---|:-:|---|"] + [f"| **{a}** | {m} | {d} |" for a, m, d in rows] + [""]

    # ---- models
    if ms:
        L += ["## Models", "", "| Model | Verified | Ran on a new input | Kind | On the X2 | Checked against | Latency on the chip* | Outputs |",
              "|---|:-:|:-:|---|---|---|---|---|"]
        for n, m in ms.items():
            note = []
            if m.get("tflite_values_different"):
                note.append(f"{m['tflite_values_different']} values differ")
            if m.get("detections") is not None:
                note.append(f"{m['detections']} detections")
            if "searches" in m:
                note.append(f"{m['searches']} searches, {m['hits']} hits" + (", Verilog X2 equal" if m.get("verilog_x2") else ""))
            run = _mark(m.get("run_ok")) + (f" {'; '.join(note)}" if note else "")
            lat = ((f"{_us(m['latency_us_1bit'])} · 4-bit {_us(m.get('latency_us'))}" if m.get("latency_us_1bit") is not None
                    else _us(m.get("latency_us")))
                   + (f" · {_us(m['latency_us_silicon_estimate'])} 4-bit est." if m.get("latency_us_silicon_estimate") else ""))
            if m.get("mapping") and m.get("latency_us") is None:
                lat = m["mapping"]
            x2 = (f"{m['x2_ops']} matrix op{'s' if m['x2_ops'] != 1 else ''}" if isinstance(m.get("x2_ops"), int)
                  else (m.get("x2_ops") or NA))
            if m.get("host_by_tflite"):
                x2 += f" ({m['host_by_tflite']} host ops by TFLite's kernel)"
            kind = m.get("kind", NA) + (f" (±{m['convert_error_percent']} % vs original)" if m.get("convert_error_percent") is not None else "")
            outs = ", ".join(f"`{o}`" for o in m.get("outputs") or []) or NA
            L.append(f"| **{n}** | {_mark(m.get('deployed_ok'))} | {run} | {kind} | {x2} | {m.get('reference', NA)} | {lat} | {outs} |")
        weak = [f"{n} {m['weak_cells_percent']} %" for n, m in ms.items() if m.get("weak_cells_percent")]
        L += ["", "\\* A1's schedule at the chip clock with 1-bit cells (the chip's X2), then the 4-bit software setting; "
              "*est.* = 4-bit programming × 2.665 verify pulses per cell (team's INT4 study)."
              + (f" Cells on the unreliable levels 14/15: {', '.join(weak)}." if weak else "")]
        if s.get("not_in_project"):
            L += ["Not deployed by x2c: " + "; ".join(s["not_in_project"].values()) + "."]
        L += [""]

    # ---- chip
    e = s["efpga"]
    if e["designs"] or e["operator_chain"]:
        L += ["## Chip: FABulous eFPGA + X2 (the built engine drives the fabric's 2 X2; the compiler plans the hardware's crossbars)", "", "| Design | Status | Logic cells | Pins | Fmax | Bitstream audit |",
              "|---|:-:|--:|--:|--:|--:|"]
        L += [f"| {n} | {_mark(d.get('status') == 'ok')} | {d.get('logic_cells', NA)} | {d.get('pins', NA)} | "
              f"{str(d.get('fmax_mhz')) + ' MHz' if d.get('fmax_mhz') else NA} | {d.get('v0_audit', NA)} |" for n, d in e["designs"].items()]
        if e["operator_chain"]:
            L += ["", "A2's operators built and simulated on the chip: " + " · ".join(f"`{k}` {_mark(v == 'PASS')}" for k, v in e["operator_chain"].items())]
        L += [""]

    # ---- tests, agents, pipeline stages (details)
    if t and t["failed_tests"]:
        L += ["## Failed tests", ""] + [f"- `{x}`" for x in t["failed_tests"]] + [""]
    if isinstance(ev, dict) and ev.get("rows"):
        L += ["## Agents", "", f"Model: `{ev.get('model')}`" + (" — a free stand-in: these scores check the agents' code and "
              "checks, not a real model's skill." if ev.get("llm") == "mock" else ""), "",
              "✅/❌ = the result the compiler gets (only validated answers are used). \"Model alone\" = how often the "
              "model itself was right; it changes from run to run. A2B = practice designs the compiler never uses "
              "(🟡 when not all pass: a measure of the model, not a failure of the run).", "",
              "| Agent | Task | Compiler gets | Model alone | Result | Cost |", "|---|---|:-:|:-:|---|--:|"]
        for r in ev["rows"]:
            sc, g = r.get("score"), _gate(r)
            cost = r.get("cost_usd")
            own = f"{sc[0]}/{sc[1]}" if isinstance(sc, (list, tuple)) else ("service down" if sc == "down" else NA)
            if r.get("benchmark_only"):
                gets = "practice" if not isinstance(sc, (list, tuple)) else ("✅" if sc[0] == sc[1] else "🟡") + " practice"
            else:
                gets = f"{_mark(g[0] == g[1])} {g[0]}/{g[1]}" if g else f"{_mark(False)} did not finish"
            L.append(f"| {r.get('agent')} | {r.get('task')} | {gets} | {own} | {r.get('result')} | "
                     f"{'$%.2f' % cost if isinstance(cost, (int, float)) else NA} |")
        fp = ev.get("filter_probe")
        if isinstance(fp, dict):
            L += ["", f"Content-filter probe (before the agents): trigger: {fp.get('trigger')}; hosts that refused: "
                  f"{', '.join(fp.get('refusing_hosts') or []) or 'none'}; default route went to: "
                  f"{', '.join(fp.get('default_route_hosts') or []) or 'unknown'}"
                  + (f"; skipped for this run: {fp['skipped']}" if fp.get("skipped") else "")
                  + " (details: `agents/reports/agents/filter_probe.json`)"]
        L += [""]
    if p:
        L += ["<details><summary><b>Pipeline stages</b> (" + p["stages_passed"] + ")</summary>", "",
              "| Stage | | What it found |", "|---|:-:|---|"]
        L += [f"| {x['stage']} | {_mark({'PASS': True, 'FAIL': False}.get(x['status']))} | {x['summary'].replace('|', '/')} |"
              for x in p["stages"]]
        L += ["", "</details>", ""]
    if isinstance(s.get("tools"), list):
        L += ["<details><summary><b>Tools used</b> (probed in this run; a missing tool is a failure)</summary>", "",
              "| Tool | Command | Version | Exit |", "|---|---|---|:-:|"]
        L += [f"| {t.get('tool')} | `{t.get('command')}` | {str(t.get('version')).replace('|', '/')} | {t.get('exit_code')} |"
              for t in s["tools"]]
        L += ["", "</details>", ""]
    if s.get("errors"):
        L += ["## Could not be summarised", ""] + [f"- {x}" for x in s["errors"]] + [""]

    # ---- the download
    name = f"results-{s['run']}-{num}" if num else f"results-{s['run']}"
    where = f"[the Artifacts section of this run]({run_url}#artifacts)" if run_url else "this run's Artifacts"
    L += ["## All files", "", f"Everything above, plus every report, log, picture and bitstream, is in the **`{name}`** download "
          f"({where}): `summary.md`, `summary.json` and one folder per area.", "",
          "<details><summary>What each folder holds</summary>", "", "| Folder | Files | Contents |", "|---|--:|---|"]
    L += [f"| `{a}/` | {n} | {AREAS[a][0]} |" for a, n in s["files"].items() if n]
    if s["not_copied"]:
        L += ["", "Listed but not copied (over 25 MB): " + "; ".join(s["not_copied"])]
    L += ["", "</details>"]
    return "\n".join(L) + "\n"




def proof_log():
    """G86: results/PROOF.md for run = proof: every planted bug, what it broke, what each agent said and how it ended.
    Reads only the reports the proof run writes; a part that did not run is said to be missing, never invented."""
    L = ["# Proof run: planted bugs, what the agents said, how each one ended", "",
         "Every bug here was planted on purpose, in memory only, to measure the agents. None is a real failure.", ""]
    fx = _json("reports/fix_report.json")
    L += ["## 1. Fix agent: plant a bug in the code, find it, repair it", ""]
    if not isinstance(fx, dict):
        L += ["Not run (no reports/fix_report.json).", ""]
    else:
        before = (fx.get("deploy_before") or {})
        a3 = before.get("a3") or {}
        facts = a3.get("facts") or {}
        L += [f"- **Planted:** demo bug `{fx.get('demo_bug')}` in a throw-away copy of the code (branch `{fx.get('branch')}`)."]
        L += [f"- **Effect:** the {fx.get('workload')} deploy was {'VERIFIED' if before.get('verified') else 'NOT exact'}; "
              f"first wrong layer `{facts.get('first_failing_step')}`, wrong layers {facts.get('failing_steps')}; {facts.get('where') or ''}",
              f"- **A3 said:** `{a3.get('final_cause')}` (rules alone: {a3.get('rule_based_baseline')}; source: {a3.get('final_cause_source')}); "
              f"known fix: {a3.get('known_fix')}"]
        for e in fx.get("edits") or []:
            L += [f"- **Repair** in `{e.get('path')}`:", "", "```diff", f"- {e.get('old')}", f"+ {e.get('new')}", "```", ""]
        fc = fx.get("final_check") or {}
        L += [f"- **Checked after the repair:** {'PASS' if fc.get('ok') else 'FAIL'}: {fc.get('why')}",
              f"- **Result:** `{fx.get('status')}` (the throw-away copy is deleted; nothing reaches main)", ""]
    ans = _json("reports/eval_a3_answers.json")
    L += ["## 2. A3: name the cause of each planted bug", ""]
    if not isinstance(ans, list):
        L += ["Not run (no reports/eval_a3_answers.json).", ""]
    else:
        L += ["A bug outside the rule menu is answered \"proven:<experiment>\" when one experiment, checked by code on every "
              "test, explains it (G97); \"unknown\" when nothing does. A specific wrong cause is a failure.", "",
              "| Bug | What was planted | Right answer | Rules alone | Model said | Final answer | |", "|---|---|---|---|---|---|:-:|"]
        for r in ans:
            ok = r.get("system_cause") == r.get("truth")
            L.append(f"| `{r.get('bug')}` | {r.get('planted') or '-'} | `{r.get('truth')}` | `{r.get('rules_alone')}` | "
                     f"`{r.get('llm_cause')}` | `{r.get('system_cause')}` | {OK if ok else BAD} |")
        L += ["", "Each answer's explanation, proposed fix and next check: `agents/reports/eval_a3_answers.json`.", ""]
    a4 = _json("reports/eval_a4_summary.json")
    L += ["## 3. A4: catch each planted bug with tests", ""]
    rows = (a4 or {}).get("rows") if isinstance(a4, dict) else None
    if not rows:
        L += ["Not run, or run before G86 (no per-bug rows in reports/eval_a4_summary.json).", ""]
    else:
        L += ["A bug is caught when at least one test fails on it. \"Fixed suite\" = our hand-written tests; "
              "\"A4's tests\" = the tests A4 generated.", "",
              "| Bug | Kind | What was planted | Fixed suite failed | A4's tests failed | Caught | First tests that caught it |",
              "|---|---|---|--:|--:|:-:|---|"]
        for r in rows:
            f, g = r["fixed_suite_failed"], r["generated_failed"]
            who = ("A4 only" if f[0] == 0 and g[0] else "both" if f[0] and g[0] else "fixed only" if f[0] else "MISSED")
            L.append(f"| `{r['bug']}` | {r['family']} | {r['planted']} | {f[0]}/{f[1]} | {g[0]}/{g[1]} | "
                     f"{OK if f[0] or g[0] else BAD} {who} | {', '.join(f'`{c}`' for c in r.get('caught_by_generated') or []) or '-'} |")
        L.append("")
    return "\n".join(L) + "\n"



def layer_summary():
    """G90: x2c mapped runs (deploy/<model>/mapped/report.json): one row per model."""
    out = []
    for f in sorted((ROOT / "deploy").glob("*/mapped/report.json")):
        r = _json(str(f.relative_to(ROOT))) or {}
        row = {k: r.get(k) for k in ("model", "input", "layers_run", "layers_in_file", "exact_layers", "all_exact",
                                     "output_values", "differs_from_tflite", "max_crossbars_one_layer", "crossbars_hardware",
                                     "layers_with_c_waves", "layers_more_crossbars_than_file", "pes_planned", "max_pes_at_once",
                                     "pe_jobs_total", "fabricated_crossbars", "max_rounds_on_fabricated_chip",
                                     "rounds_on_fabricated_chip_total")}
        row["folder"] = str(f.parent.parent.relative_to(ROOT))
        out.append(row)
    return out


def compare_summary():
    """G91: x2c compare runs (deploy/<model>/compare/layer<N>.json): a layer on the X2 vs a reference's embedding."""
    out = []
    for f in sorted((ROOT / "deploy").glob("*/compare/layer*.json")):
        r = _json(str(f.relative_to(ROOT))) or {}
        out.append({k: r.get(k) for k in ("model", "layer", "name", "embedding", "input", "resize", "activation_applied",
                                          "x2_exact_vs_tflite", "corr", "mean_diff", "max_diff", "max_diff_in_int8_steps",
                                          "match")} | {"file": str(f.relative_to(ROOT))})
    return out


def real_failures():
    """G84: every place a REAL stage failed in this run and what A3 said (no planted bugs here: those are the proof run).
    Sources: the pipeline's first failing stage, chip-chain operators that did not pass (A3's rule candidates, repairs),
    and deploy mismatches A3 diagnosed (reports/a3_inbox, the casebook's unconfirmed cases)."""
    out = []
    b = _json("reports/pipeline/build.json") or {}
    if b.get("first_failing_stage"):
        st = next((x for x in b.get("stages", []) if x.get("key") == b["first_failing_stage"]), {})
        out.append({"where": f"pipeline stage `{b['first_failing_stage']}`", "what": str(st.get("first_error") or "")[:200],
                    "a3": None, "repair": None})
    for r in (_json("reports/chip_chain_report.json") or {}).get("results", []):
        if r.get("verdict") != "PASS" or r.get("repair"):
            cands = (r.get("diagnosis") or {}).get("rule_based_candidates")
            out.append({"where": f"chip chain `{r.get('op')}`", "what": f"verdict {r.get('verdict')}",
                        "a3": cands[0] if isinstance(cands, list) and cands else cands,
                        "repair": (r.get("repair") or {}).get("status")})
    inbox = ROOT / "reports" / "a3_inbox"
    for f in sorted(inbox.glob("*.json")) if inbox.is_dir() else []:
        c = _json(str(f.relative_to(ROOT))) or {}
        out.append({"where": str(c.get("source") or "deploy"), "what": "X2 result differs from the reference",
                    "a3": c.get("a3_suggested") or c.get("rules_alone"), "repair": None,
                    "case": f"casebook {c.get('id')} (confirm with: x2c casebook confirm {c.get('id')} <cause>)"})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the workflow's choice: full, tests, pipeline, demo, model, proof, mapped or compare")
    ap.add_argument("--out", default="results")
    ap.add_argument("--expect", default="", help="more mandatory outputs, comma separated (the workflow's model run)")
    a = ap.parse_args(argv)
    MANDATORY[a.run] = MANDATORY.get(a.run, []) + [e for e in a.expect.split(",") if e.strip()]
    out = (ROOT / a.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    copied, skipped = collect(out)
    s = {"run": a.run, "commit": _commit(), "bmsemi": _bmsemi(), "generated": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
         "missing_mandatory": [m for m in MANDATORY.get(a.run, []) if not (ROOT / m).is_file()],
         "pipeline": safe(pipeline_summary), "fabric": safe(fabric_summary), "tools": safe(tools_summary), "tests": safe(tests_summary), "models": safe(models_summary),
         "efpga": safe(efpga_summary), "formal": safe(formal_summary), "agents": safe(agents_summary), "real_failures": safe(real_failures), "layers": safe(layer_summary), "compare": safe(compare_summary), "not_in_project": NOT_IN_PROJECT,
         "files": {k: len(v) for k, v in copied.items()}, "not_copied": skipped}
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=str) + "\n")
    md = markdown(s)
    if a.run == "proof":                                  # G86: the proof run's log, bug by bug
        (out / "PROOF.md").write_text(proof_log())
        md += "\n**Bug by bug** (what was planted, what each agent said, how it ended): `PROOF.md` in this download.\n"
    (out / "summary.md").write_text(md)
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(md)
    for m in s["missing_mandatory"]:
        print(f"::warning::missing output for '{a.run}': {m}")
    print(f"results in {out}: " + ", ".join(f"{k} {v}" for k, v in s["files"].items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
