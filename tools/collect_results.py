"""Collect one run's results into results/: the files, grouped by area, and summary.md + summary.json.

    python3 tools/collect_results.py --run demo --out results       # in the team workflow (after every step)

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
    "tests": ("pytest: JUnit XML and the console log", ["reports/tests/*"]),
    "models": ("deployment bundles: plan, host program, cells, expected outputs, chip program, runs, simulations",
               ["deploy/**/*"]),
    "x2": ("X2 CIM: X2 checks, engine simulations, layer runs on the engine RTL, YOLO26n INT8 checks",
           ["chip_build/x2_check/**/*", "chip_build/x2_engine2_sim/**/*", "reports/chip_layer_e2e/**/*", "reports/yolo_int8/**/*"]),
    "efpga": ("FABulous eFPGA on the chip: synthesis, place and route, bitstreams, V0 audits, operator chain and netlist simulation",
              ["chip_build/**/*", "reports/chip_chain_report.json", "reports/chip_jobs/**/*"]),
    "formal": ("formal proofs (Yosys SAT, SymbiYosys) and Verilator lint", ["reports/formal/**/*", "chip_build/formal/**/*"]),
    "agents": ("agents: A1-A4 runs, debugging, evaluations, the fix agent, mutation testing",
               ["reports/agents/**/*", "reports/*agent*", "reports/*chain_debug*", "reports/deploy_debug*", "reports/fix_report.json",
                "reports/eval_a3_summary.json", "reports/eval_a4_summary.json", "reports/mapping_plan.json", "reports/a4_mutation_report.*",
                "reports/code_mutants/**/*"]),
    "logs": ("the workflow's own step logs", ["demo_logs/*"]),
}
EXCLUDE_FROM_EFPGA = ("chip_build/x2_check/", "chip_build/x2_engine2_sim/")    # these belong to x2

# what each run choice must produce (relative to the project folder)
MANDATORY = {
    "tests": ["reports/tests/junit.xml"],
    "pipeline": ["reports/pipeline/report.json", "reports/pipeline/REPORT.md", "reports/formal/report.json",
                 "reports/chip_chain_report.json", "deploy/mobilenetv2/report.json", "deploy/mnist/report.json",
                 "deploy/deepgate/report.json"],
    "agents": ["reports/agents/summary.json"],
}
MANDATORY["demo"] = MANDATORY["pipeline"] + ["deploy/yolo/report.json", "deploy/yolo/run/result.png",
                                             "deploy/mnist/run/edge_map.png", "reports/fix_report.json",
                                             "deploy/tcam/report.json", "deploy/tcam/results.json",
                                             "deploy/mobilenet_v2/report.json", "deploy/mobilenet_v2/run/top5.json"]
NOT_IN_PROJECT = {"fp4llm": "FP4LLM (Qwen): in BMsemi_Model, not deployed by x2c"}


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
        si = (r.get("a1") or {}).get("silicon_estimate") or {}
        if si:
            m["latency_us"], m["latency_us_silicon_estimate"] = (r.get("a1") or {}).get("latency_us"), si.get("latency_us")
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
        pinned = json.loads((ROOT / "specifications" / "external_repos.json").read_text())["BMsemi_Model"]["commit"]
    except (OSError, ValueError, KeyError):
        return None
    return {"commit": used or None, "pinned": pinned, "is_pinned": used == pinned} if used else {"commit": None, "pinned": pinned}


def markdown(s):
    for k in ("pipeline", "tests", "models", "efpga", "formal", "agents"):
        if isinstance(s.get(k), dict) and set(s[k]) == {"error"}:
            s = {**s, k: None, "errors": s.get("errors", []) + [f"{k}: {s[k]['error']}"]}
    s["efpga"] = s.get("efpga") or {"designs": {}, "operator_chain": None}
    yes = lambda v: "PASS" if v is True else "FAIL" if v is False else "-"
    L = [f"# Run results: `{s['run']}`", "", f"Commit `{s['commit']}`, collected {s['generated']}. "
         f"Only outputs this run wrote are listed. Evidence: simulation and the chip flow, NOT silicon.", ""]
    b = s.get("bmsemi") or {}
    if b.get("commit"):
        L += [f"BMsemi_Model (the team's models) at commit `{b['commit'][:12]}`: "
              + ("the pinned commit." if b.get("is_pinned") else f"NOT the pinned one (`{b['pinned'][:12]}`): the team's newest weights."), ""]
    if s["missing_mandatory"]:
        L += ["**Missing outputs this run should have made:**", ""] + [f"- `{m}`" for m in s["missing_mandatory"]] + [""]
    else:
        L += [f"All {len(MANDATORY.get(s['run'], []))} mandatory outputs for `{s['run']}` are present.", ""]
    if s["pipeline"]:
        p = s["pipeline"]
        L += [f"## Pipeline: {p['verdict']} ({p['stages_passed']} stages, {p['seconds']} s)", "", "| stage | result | found |", "|---|---|---|"]
        L += [f"| {x['stage']} | {x['status']} | {x['summary'].replace('|', '/')} |" for x in p["stages"]] + [""]
    if s["tests"]:
        t = s["tests"]
        L += [f"## Tests: {t['passed']} passed, {t['failures'] + t['errors']} failed, {t['skipped']} skipped ({t['seconds']} s)", ""]
        L += [f"- failed: `{x}`" for x in t["failed_tests"]] + ([""] if t["failed_tests"] else [])
    if s["models"]:
        L += ["## Models", "", "| model | deployed | replay | chip program | run | details |", "|---|---|---|---|---|---|"]
        for n, m in s["models"].items():
            det = []
            if "detections" in m:
                det.append(f"{m['detections']} detections")
            if "tflite_values_different" in m:
                det.append(f"vs TFLite: {m['tflite_values_different']} values differ")
            if m.get("chip_program_layers"):
                det.append(f"{m['chip_program_layers']} X2 layers in bytes")
            if "searches" in m:
                det.append(f"{m['searches']} searches, {m['hits']} hits, same as the team's search"
                           + (", Verilog X2 equal" if m.get("verilog_x2") else ""))
            if m.get("latency_us_silicon_estimate"):
                det.append(f"{m['latency_us']} us (silicon estimate {m['latency_us_silicon_estimate']} us)")
            if m.get("weak_cells_percent") is not None:
                det.append(f"{m['weak_cells_percent']} % cells on weak levels 14/15")
            if m.get("pictures"):
                det.append("pictures: " + ", ".join(m["pictures"]))
            L.append(f"| {n} | {yes(m.get('deployed_ok'))} | {yes(m.get('replay_exact'))} | {yes(m.get('chip_program_ok'))} | "
                     f"{yes(m.get('run_ok'))} | {'; '.join(det)} |")
        L += [""] + [f"- {v}" for v in s["not_in_project"].values()] + [""]
    e = s["efpga"]
    if e["designs"] or e["operator_chain"]:
        L += ["## FABulous eFPGA on the chip", "", "| design | status | logic cells | pins | Fmax (MHz) | V0 audit |", "|---|---|---|---|---|---|"]
        L += [f"| {n} | {d.get('status')} | {d.get('logic_cells', '-')} | {d.get('pins', '-')} | {d.get('fmax_mhz', '-')} | {d.get('v0_audit', '-')} |"
              for n, d in e["designs"].items()]
        if e["operator_chain"]:
            L += ["", "A2's operators through the chip flow: " + ", ".join(f"{k} {v}" for k, v in e["operator_chain"].items())]
        L += [""]
    if s["formal"]:
        f = s["formal"]
        L += [f"## Formal proofs and lint: {f['passed']}/{f['total']}" + (f" (failed: {', '.join(f['failed'])})" if f["failed"] else ""), ""]
    if s["agents"]:
        L += ["## Agents", ""]
        fx = s["agents"].get("fix_agent")
        if fx:
            L.append(f"- fix agent on DeepGate, planted bug `{fx['demo_bug']}`: A3 named `{fx['a3_cause']}`, result **{fx['status']}** ({fx['final_check']})")
        ev = s["agents"].get("eval_agents")
        if isinstance(ev, dict) and ev.get("rows"):
            L += ["", f"Agent evaluation (model: `{ev.get('model')}`"
                  + (", a free stand-in: it checks the agents' code and checks, not a real model's skill" if ev.get("llm") == "mock" else "")
                  + ")", "", "| agent | task | score | result | cost (US$) |", "|---|---|---|---|---|"]
            for r in ev["rows"]:
                sc = r.get("score") or [None, None]
                L.append(f"| {r.get('agent')} | {r.get('task')} | {sc[0]}/{sc[1]} | {r.get('result')} | {r.get('cost_usd')} |")
            L.append("")
        for k in s["agents"]:
            if k not in ("fix_agent", "eval_agents"):
                L.append(f"- `{k}`: see `agents/` in the download")
        L += [""]
    if s.get("errors"):
        L += ["## Could not be summarised", ""] + [f"- {x}" for x in s["errors"]] + [""]
    L += ["## Files in the download", "", "| area | files | what |", "|---|---|---|"]
    L += [f"| `{a}/` | {n} | {AREAS[a][0]} |" for a, n in s["files"].items()]
    if s["not_copied"]:
        L += ["", "Listed but not copied (too large): " + "; ".join(s["not_copied"])]
    return "\n".join(L) + "\n"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="the workflow's choice: tests, pipeline, demo or agents")
    ap.add_argument("--out", default="results")
    ap.add_argument("--expect", default="", help="more mandatory outputs, comma separated (the workflow's model run)")
    a = ap.parse_args(argv)
    MANDATORY[a.run] = MANDATORY.get(a.run, []) + [e for e in a.expect.split(",") if e.strip()]
    out = (ROOT / a.out).resolve()
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    copied, skipped = collect(out)
    s = {"run": a.run, "commit": _commit(), "bmsemi": _bmsemi(), "generated": time.strftime("%Y-%m-%d %H:%M %Z"),
         "missing_mandatory": [m for m in MANDATORY.get(a.run, []) if not (ROOT / m).is_file()],
         "pipeline": safe(pipeline_summary), "tests": safe(tests_summary), "models": safe(models_summary),
         "efpga": safe(efpga_summary), "formal": safe(formal_summary), "agents": safe(agents_summary), "not_in_project": NOT_IN_PROJECT,
         "files": {k: len(v) for k, v in copied.items()}, "not_copied": skipped}
    (out / "summary.json").write_text(json.dumps(s, indent=1, default=str) + "\n")
    md = markdown(s)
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
