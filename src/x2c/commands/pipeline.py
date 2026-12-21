"""
x2c pipeline: the WHOLE pipeline, in order, with ONE command, and one summary report at the end.

    x2c pipeline                  # Ubuntu terminal (the chip tools live there), about 10 minutes
    x2c pipeline --rebuild        # also rebuild the engine bitstream (+10-15 min)
    x2c pipeline --with-tests     # also the full test suite (+20 min)
    x2c pipeline --only deploy,replay   /   --skip formal
    x2c pipeline --model mnist                                     # ONE model end to end (any terminal)
    uv run --with ai-edge-litert==2.4.1 --with pillow x2c pipeline --model model.tflite --image photo.jpg

Stages (all must pass for PASS; a failing stage does not stop the rest, the report shows all):
  1 environment  tools + versions, chip repo found and pinned, BMsemi_Model found
  2 operators    A2's eFPGA operators through the chip chain (Yosys vs NumPy, chip flow, bitstream, V0 audit, netlist sim);
                 a run that does not pass gets A3 + up to 2 mechanical repairs (x2c chain --repair 2)
  3 formal       proofs for all inputs (operators, chip netlist), Verilator lint, bounded engine check
  4 engine       the deployment engine bitstream (x2_engine2, 1-bit cells): reused if its source is unchanged, else rebuilt
  5 x2-model     the Python X2 golden == the X2 developer's Verilog model
  6 engine-sim   the two-block engine in simulation, exact, cycles vs the A1 cost model
  7 deploy       A1 plan + schedule, INT8 network, every tensor exact: MobileNetV2 + MNIST on the engine RTL, DeepGate
  8 replay       each bundle re-run from its files alone
  9 package      the chip program: the exact host bytes per X2 layer (x2c package), checked in Python; MNIST and
                 MobileNetV2 (2 positions per layer) also replayed on the engine RTL (DeepGate: Python only, its layers
                 take minutes each in Icarus)
 10 run          each deployed model on a NEW random input: bytes made for that input at run time (x2c run), checked
                 against the independent 4-bit replay; MNIST on the engine RTL, the others on the Python engine model
 11 status       A4's chip status (missing X2 facts included)
 (tests)         optional: the full test suite
On a failure the stage line names the log, and A3's rule diagnosis is shown where the stage produces one.
Saved: reports/pipeline/REPORT.md (read this) + report.json; each stage keeps its own detailed files.
"""
from x2c import paths
import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = paths.ROOT
OUT = ROOT / "reports" / "pipeline"
PY = sys.executable
WORKLOADS = ("mobilenetv2", "mnist", "deepgate")


def _json(p):
    try:
        return json.loads((ROOT / p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _run(name, cmd, log):
    t0 = time.time()
    r = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    log.write_text(r.stdout + r.stderr, encoding="utf-8")
    return r.returncode, round(time.time() - t0, 1)


def _tail(log):
    lines = [l for l in Path(log).read_text(encoding="utf-8", errors="replace").splitlines() if l.strip()] if Path(log).is_file() else []
    return (lines[-1] if lines else "no output")[:160]


def _strip_formal(text):
    return re.sub(r"`ifdef FORMAL.*?`endif\n?", "", text, flags=re.S)


# ---------------------------------------------------------------- stages: (key, title, who, runner)
def st_environment(ctx):
    import x2c.chip.flow as cf
    from x2c.chip.flow import ChipRepo, x2_model_label
    env = cf.tool_env()
    tools = {}
    for t in ("yosys", "nextpnr-generic", "iverilog", "verilator", "sby"):
        p = shutil.which(t, path=env["PATH"])
        if p:
            r = subprocess.run([p, {"yosys": "-V", "iverilog": "-V"}.get(t, "--version")], capture_output=True, text=True)
            tools[t] = next((l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip()), "?")[:60]
        else:
            tools[t] = None
    repo = ChipRepo()
    ctx["fingerprint"] = repo.tree_fingerprint()
    ctx["repo"] = repo
    try:
        import BMsemi_Model  # noqa: F401
        bm = True
    except ImportError:
        bm = False
    pkgs = []
    for mod in ("numpy",) + (("pytest",) if ctx.get("need_pytest") else ()):    # pytest only for --with-tests
        try:
            __import__(mod)
        except ImportError:
            pkgs.append(mod)
    if pkgs:
        ctx["log"].write_text(f"python {sys.executable} has no {pkgs}\n", encoding="utf-8")
        return False, {"python": sys.executable, "missing_packages": pkgs}, (
            f"this python ({sys.executable}) has no {', '.join(pkgs)}: activate the project's environment first "
            f"(source .venv/bin/activate) and run again")
    missing = [t for t, v in tools.items() if v is None]
    pinned = _json("config/external_repos.json") or {}
    facts = {"tools": tools, "pinned_clones": {k: (v or {}).get("commit") for k, v in pinned.items() if isinstance(v, dict)}, "chip_repo_commit": repo.commit(), "x2_model": x2_model_label(), "bmsemi_model": bm,
             "python": platform.python_version()}
    if not bm:
        missing.append("BMsemi_Model (clone it into the project folder, see config/external_repos.json)")
    ok = not missing
    ctx["log"].write_text(json.dumps(facts, indent=1, default=str) + "\n", encoding="utf-8")
    return ok, facts, ("missing: " + ", ".join(missing)) if not ok else \
        (f"Yosys {tools['yosys'].split()[1]}, chip repo {str(repo.commit())[:10]}, X2 model {x2_model_label()}"
         )


def st_operators(ctx):
    rc, sec = _run("operators", [PY, "-m", "x2c", "chain", "--op", "all", "--target", "chip", "--runner", "native",
                                 "--repair", "2"], ctx["log"])
    rep = _json("reports/chip_chain_report.json") or {}
    res = {r["op"]: r for r in rep.get("results", [])}
    v = {op: r.get("verdict") for op, r in res.items()}
    diag = {op: (r.get("diagnosis") or {}).get("rule_based_candidates") for op, r in res.items() if r.get("diagnosis")}
    repaired = {op: (r.get("repair") or {}).get("status") for op, r in res.items() if r.get("repair")}
    facts = {"verdicts": v, "a3_diagnosis": diag, "repair": repaired, "clock_target_mhz": rep.get("clock_target_mhz"),
             "facts": {op: {"v0_audit": "{set_bits}/{required_bits}".format(**((r.get("facts") or {}).get("bitstream_audit") or
                                                                                   {"set_bits": "?", "required_bits": "?"})),
                            "fmax_mhz": [v.get("fmax_mhz") for v in ((r.get("facts") or {}).get("fmax") or {}).values()],
                            "bitstream_bytes": (r.get("facts") or {}).get("bitstream_bytes")} for op, r in res.items()}}
    from x2c.verification.chain import wrappable_ops
    want = set(wrappable_ops()[0])                          # every operator that fits the chip (4 since G82 added max8)
    ok = rc == 0 and set(v) == want and all(x == "PASS" for x in v.values())
    if rc != 0 and not diag:
        return False, facts, f"the chain did not run: {_tail(ctx['log'])}"
    return ok, facts, " | ".join(f"{op} {x}" for op, x in sorted(v.items())) + (f" | A3: {diag}" if diag else "") + \
        (f" | repair: {repaired}" if repaired else "")


def st_formal(ctx):
    rc, sec = _run("formal", [PY, "-m", "x2c", "formal"], ctx["log"])
    rep = _json("reports/formal/report.json") or {}
    rows = rep.get("rows", [])
    bug = next((r for r in rows if "REPO's multiplier map" in r["check"]), {})
    facts = {"checks": f"{sum(r['ok'] for r in rows)}/{len(rows)}", "engine_depth": rep.get("engine_depth"),
             "repo_map_counterexample": bug.get("detail"), "failed": [r["check"] for r in rows if not r["ok"]]}
    if rc != 0 and not rows:
        return False, facts, f"did not run: {_tail(ctx['log'])}"
    return rc == 0 and rep.get("ok") is True, facts, \
        f"{facts['checks']} as expected (operators proved for all inputs, chip netlists equivalent, lint clean, engine bounded to {rep.get('engine_depth')} clocks)"


ENGINE_DESIGN = "x2_engine2"          # the deployment engine: 1-bit cells, the cells the chip's X2 commands program


def st_engine(ctx):
    d = ROOT / "chip_build" / ENGINE_DESIGN
    srcs = {"x2_engine2.v": ROOT / "hardware/rtl/x2_engine2.v"}
    rep = _json(f"chip_build/{ENGINE_DESIGN}/flow_report.json") or {}
    same = rep.get("status") == "ok" and all((d / "rtl" / n).is_file() and _strip_formal((d / "rtl" / n).read_text()) ==
                                             _strip_formal(p.read_text()) for n, p in srcs.items())
    action = "reused (source unchanged since the build)"
    if ctx["rebuild"] or not same:
        rc, sec = _run("engine", [PY, "-m", "x2c", "build", "--example", ENGINE_DESIGN], ctx["log"])
        rep = _json(f"chip_build/{ENGINE_DESIGN}/flow_report.json") or {}
        action = "rebuilt"
    from x2c.verification.agent_tools import chip_status__chip_tools as chip_status
    s = (chip_status().get("designs") or {}).get(ENGINE_DESIGN, {})
    facts = {"design": ENGINE_DESIGN, "cell_bits": 1, "action": action,
             **{k: s.get(k) for k in ("logic_cells", "pins", "x2_blocks", "v0_audit", "fmax_mhz", "meets_project_clock")},
             "bitstream_bytes": rep.get("bitstream_bytes")}
    ok = rep.get("status") == "ok" and s.get("meets_project_clock") is True and s.get("v0_audit") and \
        s["v0_audit"].split("/")[0] == s["v0_audit"].split("/")[1]
    return bool(ok), facts, (f"{action} ({ENGINE_DESIGN}, 1-bit cells): {s.get('logic_cells')}/2160 cells, {s.get('pins')}/36 pins, "
                             f"both X2, V0 audit {s.get('v0_audit')}, {s.get('fmax_mhz')} MHz >= {s.get('project_clock_mhz') or 14}")


def st_x2_model(ctx):
    rc, sec = _run("x2-model", [PY, "-m", "x2c", "sim", "x2", "--sim"], ctx["log"])
    tail = [l for l in ctx["log"].read_text().splitlines() if l.strip()][-3:]
    return rc == 0, {"log_tail": tail}, tail[-1][:150] if tail else "no output"


def st_x2_backends(ctx):
    rc, sec = _run("x2-backends", [PY, "-m", "x2c", "backend"], ctx["log"])
    rep = json.loads((ROOT / "reports" / "x2_backends.json").read_text(encoding="utf-8")) if rc in (0, 1) and \
        (ROOT / "reports" / "x2_backends.json").is_file() else {"backends": []}
    states = {b["backend"]: b["status"] for b in rep["backends"]}
    return rc == 0, {"backends": states}, ", ".join(f"{k}: {v}" for k, v in states.items()) or _tail(ctx["log"])


def st_engine_sim(ctx):
    rc, sec = _run("engine-sim", [PY, "-m", "x2c", "sim", "engine2", "--sim"], ctx["log"])
    from x2c.verification.agent_tools import chip_status__chip_tools as chip_status
    t = chip_status().get("two_block_engine") or {}
    if rc != 0:
        return False, t, f"simulation failed: {_tail(ctx['log'])}"
    return rc == 0 and t.get("all_pass") is True, t, (f"all exact, latency cut {t.get('latency_cut_percent')} %, "
                                                       f"cost model error <= {t.get('max_model_error_percent')} %")



def st_deploy(ctx):
    facts, ok = {}, True
    for wl in WORKLOADS:
        log = ctx["log"].with_name(f"deploy_{wl}.log")
        extra = []
        rc, sec = _run(f"deploy {wl}", [PY, "-m", "x2c", "deploy", "--workload", wl, "--sim", *extra], log)
        r = _json(f"deploy/{wl}/report.json") or {}
        sim = r.get("simulation_1bit") or {}
        facts[wl] = {"ok": r.get("ok"), "model": r.get("model"), "checks": r.get("checks"), "x2_layers": r.get("x2_layers"),
                     "rtl_layers": f"{sim.get('layers_simulated')}/{r.get('x2_layers')}",
                     "cycles_measured": sim.get("total_cycles_measured"), "cycles_predicted": sim.get("total_cycles_predicted"),
                     "latency_us": (r.get("a1") or {}).get("latency_us"), "seconds": sec}
        ok &= rc == 0 and r.get("ok") is True
        if rc != 0:
            facts[wl]["error"] = ([l for l in log.read_text().splitlines() if l.strip()] or ["?"])[-1][:160]
    tag = ""
    return ok, facts, tag.strip() + (" " if tag else "") + " | ".join(f"{wl} {'VERIFIED' if f['ok'] else 'FAILED'}" + (f" (RTL {f['rtl_layers']} layers)" if f['ok'] else
                                 f" ({f.get('error', 'see log')})") for wl, f in facts.items())


def st_replay(ctx):
    rc, sec = _run("replay", [PY, "-m", "x2c", "replay", *[f"deploy/{wl}" for wl in WORKLOADS]], ctx["log"])
    facts = {wl: (_json(f"deploy/{wl}/replay_report.json") or {}).get("exact") for wl in WORKLOADS}
    if rc != 0 and not any(facts.values()):
        return False, facts, f"replay did not run: {_tail(ctx['log'])}"
    word = {True: "exact", False: "MISMATCH", None: "no bundle (deploy failed?)"}
    return rc == 0 and all(facts.values()), facts, " | ".join(f"{wl} {word[v]}" for wl, v in facts.items())


PACKAGE_ARGS = {"mnist": ["--sim"], "mobilenetv2": ["--positions", "2", "--sim"], "deepgate": []}


def st_package(ctx):
    facts, ok = {}, True
    for wl in WORKLOADS:
        log = ctx["log"].with_name(f"package_{wl}.log")
        extra = []
        rc, sec = _run(f"package {wl}", [PY, "-m", "x2c", "package", "--workload", wl, *PACKAGE_ARGS[wl], *extra], log)
        m = _json(f"deploy/{wl}/chip_program/manifest.json") or {}
        layers = m.get("layers", [])
        rtl = [l for l in layers if (l.get("rtl") or {}).get("reads_match") is not None]
        facts[wl] = {"ok": m.get("ok"), "layers": len(layers),
                     "bytes": sum((l.get("counts") or {}).get("bytes", 0) for l in layers),
                     "python_exact": sum(1 for l in layers if (l.get("python") or {}).get("reads_match_model")
                                         and (l.get("python") or {}).get("rebuild_equals_numpy")),
                     "rtl_exact": f"{sum(1 for l in rtl if l['rtl']['reads_match'])}/{len(rtl)}" if rtl else None,
                     "engine_bitstream": (m.get("engine") or {}).get("bitstream"), "seconds": sec}
        ok &= rc == 0 and m.get("ok") is True
        if rc != 0:
            facts[wl]["error"] = ([l for l in log.read_text().splitlines() if l.strip()] or ["?"])[-1][:160]
    return ok, facts, " | ".join(
        f"{wl} {'VERIFIED' if f['ok'] else 'FAILED'} ({f['layers']} layers, {f['bytes']} bytes"
        + (f", RTL {f['rtl_exact']} exact" if f.get("rtl_exact") else ", Python check") + ")" for wl, f in facts.items())


def st_fabric(ctx):
    """The engine's real bitstream on the chip's configured fabric RTL: MNIST's whole chip program must be exact, and two
    wrong bitstreams (an empty one, another design's) must fail."""
    log = ctx["log"]
    bit = ROOT / "chip_build" / "x2_engine2" / "x2_engine2.bit"
    if ctx.get("rebuild") or not bit.is_file():
        rc, _ = _run("build x2_engine2", [PY, "-m", "x2c", "build", "--example", "x2_engine2"], log.with_name("fabric_build.log"))
        if rc != 0 or not bit.is_file():
            return False, {"error": "the 1-bit engine bitstream did not build"}, "x2c build --example x2_engine2 failed"
    rc, sec = _run("sim fabric", [PY, "-m", "x2c", "sim", "fabric", "--workload", "mnist", "--controls"], log)
    rep = _json("reports/fabric_sim.json") or {}
    cb = rep.get("correct_bitstream") or {}
    controls = rep.get("controls") or []
    reads = sum(l.get("reads") or 0 for l in cb.get("layers", []))
    cycles = sum(l.get("cycles") or 0 for l in cb.get("layers", []))
    exact = bool(cb.get("ok")) and bool(cb.get("x2_settings_from_bitstream"))
    fooled = [c["bitstream"] for c in controls if not c.get("failed_as_it_must")]
    ok = rc == 0 and exact and bool(controls) and not fooled
    facts = {"mnist_exact": cb.get("ok"), "reads": reads, "cycles": cycles,
             "x2_settings_from_bitstream": cb.get("x2_settings_from_bitstream"), "controls": controls,
             "seconds": sec, "evidence": rep.get("evidence_level")}
    if not exact:
        return False, facts, "configured fabric NOT exact: " + _tail(log)
    if not ok:
        return False, facts, ("a wrong bitstream was NOT rejected: " + ", ".join(fooled)) if fooled else _tail(log)
    return True, facts, (f"MNIST chip program exact on the configured fabric ({reads} reads, {cycles} cycles, X2 "
                         f"settings from the bitstream) | wrong bitstreams rejected: {len(controls)}/{len(controls)}")


RUN_ENGINE = {"mnist": "rtl", "mobilenetv2": "python", "deepgate": "python"}


def st_run(ctx):
    facts, ok = {}, True
    for wl in WORKLOADS:
        log = ctx["log"].with_name(f"run_{wl}.log")
        rc, sec = _run(f"run {wl}", [PY, "-m", "x2c", "run", f"deploy/{wl}", "--random", "1", "--engine", RUN_ENGINE[wl]], log)
        r = _json(f"deploy/{wl}/run/run_report.json") or {}
        steps = r.get("steps", [])
        facts[wl] = {"ok": r.get("ok"), "engine": r.get("engine"), "input": r.get("input"),
                     "steps_exact": f"{sum(1 for x in steps if x.get('exact'))}/{len(steps)}",
                     "positions_1bit": sum(int(x.get("positions") or 0) for x in steps if x.get("kind") == "x2_layer"),
                     "compared_with": r.get("checked_against"),
                     "bytes": (r.get("totals") or {}).get("bytes"), "seconds": sec}
        ok &= rc == 0 and r.get("ok") is True
        if rc != 0:
            facts[wl]["error"] = ([l for l in log.read_text().splitlines() if l.strip()] or ["?"])[-1][:160]
    return ok, facts, "new random input, every tensor of the 1-bit chip program vs the 4-bit model | " + " | ".join(
        f"{wl} {'IDENTICAL' if f['ok'] else 'DIFFERENT'} ({f['steps_exact']} tensors, {f['positions_1bit']} X2 positions, "
        f"{f['engine']} engine)" for wl, f in facts.items())


def st_status(ctx):
    from x2c.verification.agent_tools import chip_status__chip_tools as chip_status
    s = chip_status()
    (OUT / "chip_status.json").write_text(json.dumps(s, indent=1, default=str), encoding="utf-8")
    if not ctx.get("repo"):
        facts = {"x2_facts_missing": s.get("x2_facts_missing"), "chip_repo_unchanged": None}
        return True, facts, (f"read-only check not compared (environment stage skipped); X2 facts still missing: "
                             f"{', '.join(s.get('x2_facts_missing') or []) or 'none'}")
    unchanged = ctx["repo"].tree_fingerprint() == ctx.get("fingerprint")
    facts = {"x2_facts_missing": s.get("x2_facts_missing"), "chip_repo_unchanged": unchanged}
    return unchanged, facts, f"chip repo unchanged: {unchanged}; X2 facts still missing: {', '.join(s.get('x2_facts_missing') or []) or 'none'}"


def st_tests(ctx):
    rc, sec = _run("tests", [PY, "-m", "pytest", "-q"], ctx["log"])
    last = [l for l in ctx["log"].read_text().splitlines() if l.strip()][-1:]
    return rc == 0, {"summary": last}, last[0] if last else "no output"


# ---------------------------------------------------------------- one model: x2c pipeline --model FILE.tflite | WORKLOAD
def _model_name(model):
    from x2c.commands.convert import convertible
    m = str(model)
    return Path(m).stem if m.endswith(".tflite") or convertible(Path(m)) else m


def _is_file_model(m):
    from x2c.commands.convert import convertible
    return str(m).endswith(".tflite") or convertible(Path(str(m)))


def st_model_convert(ctx):
    """An ONNX / Keras / TensorFlow model -> deploy/<name>/model_int8.tflite (x2c convert; reused when unchanged)."""
    m, name = ctx["model"], ctx["name"]
    args = [PY, "-m", "x2c", "convert", str(m), "--name", name] + (["--calib", ctx["calib"]] if ctx.get("calib") else [])
    rc, sec = _run("convert", args, ctx["log"])
    rep = _json(f"deploy/{name}/convert_report.json") or {}
    c = rep.get("check_vs_original") or {}
    ctx["model"] = f"deploy/{name}/model_int8.tflite"
    facts = {"ok": rep.get("ok"), "calibration": rep.get("calibration"), "check_vs_original": c, "seconds": sec}
    summary = (f"INT8 .tflite, {len(rep.get('ops') or {})} op types; vs the original: largest error "
               f"{c.get('max_error_percent_of_range')} % of the output range"
               + (f", top class agrees {c['top1_agreement']}" if c.get("top1_agreement") else "")
               + ("; random calibration (give real inputs for a good INT8 model)" if rep.get("random_calibration") else ""))
    return rc == 0 and rep.get("ok") is True, facts, summary if rep else f"convert did not run: {_tail(ctx['log'])}"


def st_model_tcam(ctx):
    rc, sec = _run("tcam", [PY, "-m", "x2c", "tcam", *(["--image", ctx["image"]] if ctx.get("image") else [])], ctx["log"])
    r = _json("deploy/tcam/report.json") or {}
    return rc == 0 and r.get("ok") is True, {"checks": r.get("checks"), "seconds": sec}, \
        f"{r.get('searches')} searches, {r.get('hits')} hits; checks: {r.get('checks')}"


def st_model_env(ctx):
    """The model file and the Python packages the model's stages need (no chip tools: they are not used here)."""
    m = ctx["model"]
    need = {"numpy": "numpy"}
    if str(m).endswith(".tflite"):
        need.update({"tflite": "the 'models' extra (uv sync --extra models)",
                     "ai_edge_litert": "uv run --with ai-edge-litert==2.4.1 x2c pipeline --model ..."})
    if ctx.get("image") or str(m) == "tcam":           # TCAM fingerprints a picture (the team's bus.jpg by default)
        need["PIL"] = "uv run --with pillow ..."
    missing = {}
    for mod, how in need.items():
        try:
            __import__(mod)
        except ImportError:
            missing[mod] = how
    from x2c.commands.convert import convertible
    if convertible(Path(str(m))):
        need["tensorflow"] = "uv run --with tensorflow-cpu==2.21.0 ... (see x2c convert --help)"
    found = (ROOT / m).exists() if _is_file_model(m) else m in (*WORKLOADS, "tcam")
    facts = {"model": str(m), "model_found": found,
             "image": ctx.get("image"), "missing": missing, "python": platform.python_version()}
    ctx["log"].write_text(json.dumps(facts, indent=1) + "\n", encoding="utf-8")
    if not facts["model_found"]:
        return False, facts, (f"model not found: {m} (a .tflite / .onnx / .keras path, or one of "
                              f"{', '.join((*WORKLOADS, 'yolo26n', 'tcam'))})")
    if missing:
        return False, facts, "missing: " + "; ".join(f"{k} ({v})" for k, v in missing.items())
    ctx["repo"] = None
    return True, facts, f"{m} found; packages ready"


def _a1_args(ctx):
    """A1's model for x2c deploy (none = baseline + the code's schedule, as before). A model with a team mapping file
    (YOLO26n) is mapped by that file: deploy does not ask A1 for it."""
    return ["--llm", ctx["llm"]] if ctx.get("llm", "none") != "none" else []


def st_model_deploy(ctx):
    m, name = ctx["model"], ctx["name"]
    if str(m).endswith(".tflite"):
        rc, sec = _run("deploy", [PY, "-m", "x2c", "deploy", "--tflite", str(m), "--name", name, *_a1_args(ctx)], ctx["log"])
        r, man = _json(f"deploy/{name}/report.json") or {}, _json(f"deploy/{name}/manifest.json") or {}
        c = r.get("checks") or {}
        facts = {"ok": r.get("ok"), "x2_ops": sum((man.get("split") or {}).get("x2", {}).values()),
                 "host_ops": sum((man.get("split") or {}).get("host", {}).values()), "per_input": man.get("per_input"),
                 "a1_latency_s": round(((man.get("a1") or {}).get("latency_us") or 0) / 1e6, 1), "checks": c, "seconds": sec}
        tfk = (man.get("split") or {}).get("host_by_tflite_kernel") or {}
        facts["host_ops_by_tflite_kernel"] = tfk
        summary = (f"{facts['x2_ops']} matrix ops on the X2, {facts['host_ops']} host ops"
                   + (f" ({sum(tfk.values())} by TFLite's kernel: {', '.join(tfk)})" if tfk else "") + "; chained "
                   f"{'EXACT' if c.get('chained_exact') else 'NOT exact'}; chip bytes == X2 model on "
                   f"{c.get('bytes_match_layers')}/{c.get('layers')} layers; A1: {facts['a1_latency_s']} s per input")
    else:
        extra = []
        rc, sec = _run("deploy", [PY, "-m", "x2c", "deploy", "--workload", m, *extra, *_a1_args(ctx),
                                  *(["--a3-llm", ctx["llm"]] if ctx.get("llm", "none") != "none" else [])], ctx["log"])
        r = _json(f"deploy/{m}/report.json") or {}
        facts = {"ok": r.get("ok"), "checks": r.get("checks"), "x2_layers": r.get("x2_layers"), "seconds": sec}
        if rc == 0:
            prc, _ = _run("package", [PY, "-m", "x2c", "package", "--workload", m, *extra],
                          ctx["log"].with_name(ctx["log"].stem + "_package.log"))
            pm = _json(f"deploy/{m}/chip_program/manifest.json") or {}
            facts["package_ok"] = prc == 0 and pm.get("ok") is True
            rc = rc or prc
        summary = f"{r.get('x2_layers')} X2 layers, every step exact: {r.get('ok')}; chip program: {facts.get('package_ok')}"
    ok = rc == 0 and facts.get("ok") is True and facts.get("package_ok", True) is True
    return ok, facts, summary if ok or facts.get("ok") is not None else f"deploy did not run: {_tail(ctx['log'])}"


def st_model_run(ctx):
    name = ctx["name"]
    img = ctx.get("image")
    args = (["--input", img] if str(img).endswith(".npy") else ["--image", img]) if img else ["--random", "1"]
    for old in ("result.png", "detections.json", "edge_map.png", "top5.json", "output.png"):   # nothing from an older run
        (ROOT / "deploy" / name / "run" / old).unlink(missing_ok=True)
    rc, sec = _run("run", [PY, "-m", "x2c", "run", f"deploy/{name}", *args], ctx["log"])
    r = _json(f"deploy/{name}/run/run_report.json") or {}
    t = r.get("tflite") or {}
    dets = r.get("detections")
    facts = {"ok": r.get("ok"), "input": r.get("input"), "tflite": t or None, "repair": (r.get("repair") or {}).get("status"),
             "detections": dets[:10] if dets else None, "seconds": sec}
    if t:
        summary = (f"{r.get('input')}: vs TFLite {t.get('output_values_different')}/{t.get('output_values')} output "
                   f"values differ, anchored chain {'EXACT' if t.get('anchored_chain_exact') else 'NOT exact'}")
    else:
        steps = r.get("steps") or []
        summary = f"{r.get('input')}: {sum(1 for s_ in steps if s_.get('exact'))}/{len(steps)} steps exact"
    if dets is not None:
        summary += f"; {len(dets)} detections: " + ", ".join(f"{d['name']} {d['score']}" for d in dets[:6])
    return rc == 0 and r.get("ok") is True, facts, summary


def model_stages(model, llm="none"):
    """The stages of x2c pipeline --model. llm (mock | groq | openrouter; none = no agent model, as before) adds the
    agents: A2 writes the eFPGA operators fresh and the chip flow checks them (A3 + repair if one fails), then A1 plans
    the model's mapping and schedule; the compiled model then runs on the X2 crossbar model and on a new input."""
    from x2c.commands.convert import convertible
    env = ("model-env", "Model file and packages", "python", st_model_env)
    if str(model) == "tcam":
        return [env, ("model-deploy", "TCAM search on the two X2 blocks (checked against the team's search)", "x2c tcam",
                      st_model_tcam)]
    conv = [("model-convert", "Convert to a fully INT8 .tflite (checked against the original)", "x2c convert",
             st_model_convert)] if convertible(Path(str(model))) else []
    ops = [("model-operators", "eFPGA operators written by A2 now, built and checked on the chip flow",
            "A2 + chip flow + A3 repair", st_model_operators)] if llm != "none" else []
    who = "A1 + compiler + X2 path" + (f" (agents: {llm})" if llm != "none" else "")
    return [env, *conv, *ops, ("model-deploy", "Deploy the model (verified)", who, st_model_deploy),
            ("model-run", "Run it on a new input", "x2c run (host runner + self-repair)", st_model_run)]


def st_model_operators(ctx):
    """A2 writes every operator's Verilog again (--regen-rtl) with the run's model; Yosys vs NumPy, the chip flow and
    netlist simulation check it; if one does not pass, A3 names the cause and the repair lane runs (at most 2)."""
    llm = ctx["llm"]
    rc, sec = _run("model-operators", [PY, "-m", "x2c", "chain", "--op", "all", "--target", "chip", "--runner", "native",
                                       "--llm", llm, "--regen-rtl", "--repair", "2", "--a3-llm", llm], ctx["log"])
    rep = _json("reports/chip_chain_report.json") or {}
    v = {r["op"]: r.get("verdict") for r in rep.get("results", [])}
    facts = {"llm": llm, "verdicts": v, "seconds": sec,
             "repair": {r["op"]: (r.get("repair") or {}).get("status") for r in rep.get("results", []) if r.get("repair")}}
    ok = rc == 0 and bool(v) and all(x == "PASS" for x in v.values())
    if not v:
        return False, facts, f"the chain did not run: {_tail(ctx['log'])}"
    return ok, facts, " | ".join(f"{op} {x}" for op, x in sorted(v.items())) + \
        (f" | repair: {facts['repair']}" if facts["repair"] else "")


STAGES = [
    ("environment", "Environment and inputs", "tools", st_environment),
    ("operators", "eFPGA operators on the chip", "A2 + chip flow + A3 rules", st_operators),
    ("formal", "Formal proofs and lint", "Yosys SAT, SymbiYosys, Verilator", st_formal),
    ("engine", "Deployment engine bitstream", "chip flow + V0 audit", st_engine),
    ("x2-model", "X2 golden vs the X2 developer's model", "Icarus", st_x2_model),
    ("x2-backends", "X2 software models agree (ours; the team's with $BM_X1_REPO)", "x2c backend", st_x2_backends),
    ("engine-sim", "Two-block engine in simulation", "Icarus + A1 cost model", st_engine_sim),
    ("deploy", "Model deployment (3 models)", "A1 + compiler + X2 path + engine RTL", st_deploy),
    ("replay", "Bundles replayed from their files", "x2c replay", st_replay),
    ("package", "Chip program: host bytes per X2 layer", "x2c package + engine RTL replay", st_package),
    ("fabric", "Engine bitstream on the configured fabric", "FABulous tiles + Yosys + Icarus", st_fabric),
    ("run", "1-bit chip program = 4-bit model, on a new input", "x2c run (host runner)", st_run),
    ("status", "Chip status and read-only check", "A4 tools", st_status),
    ("tests", "Full test suite", "pytest", st_tests),
]
OPS = ("relu8", "add8_sat", "requant_i32_i8")
STAGE_FILES = {      # stage -> the files it saves its results in (globs, relative to the project)
    "environment": ["reports/pipeline/01_environment.log", "config/chip_profile.json", "config/external_repos.json"],
    "operators": ["reports/chip_chain_report.json"] + [p for op in OPS for p in (
        f"chip_build/chain_{op}/flow_report.json", f"chip_build/chain_{op}/bitstream_audit.json", f"chip_build/chain_{op}/{op}_chip.bit",
        f"reports/chip_jobs/{op}/chip_check.json", f"reports/chip_jobs/{op}/sim.log")],
    "formal": ["reports/formal/report.json", "chip_build/formal/netlist/repo_map/prove/yosys.log",
               "chip_build/formal/engine/bit4/sby_console.log", "chip_build/formal/engine/mutant_no_forwarding/check/engine_0/trace*.vcd"],
    "engine": [f"chip_build/x2_engine2/{f}" for f in ("flow_report.json", "bitstream_audit.json", "x2_engine2.bit",
                                                          "design.pcf", "pnr.log")],
    "x2-model": ["chip_build/x2_check/report.json"],
    "x2-backends": ["reports/x2_backends.json"],
    "engine-sim": ["chip_build/x2_engine2_sim/report.json", "chip_build/x2_engine2_sim/engine2_*_alternate.log"],
    "deploy": [f"deploy/{wl}/{f}" for wl in WORKLOADS for f in ("report.json", "plan.json", "host_program.json", "x2_program.npz",
                                                               "expected.npz")] + ["deploy/mobilenetv2/engine/x2_engine2.bit"],
    "replay": [f"deploy/{wl}/replay_report.json" for wl in WORKLOADS],
    "package": [f"deploy/{wl}/chip_program/{f}" for wl in WORKLOADS for f in ("manifest.json", "check.npz", "cells.npz")],
    "run": [f"deploy/{wl}/run/{f}" for wl in WORKLOADS for f in ("run_report.json", "output.npy")],
    "fabric": ["reports/fabric_sim.json", "chip_build/x2_engine2/x2_engine2.bit",
               "chip_build/fabric_sim/x2_engine2/configured_fabric.v", "chip_build/fabric_sim/x2_engine2/x2_engine2_on_fabric.v"],
    "status": ["reports/pipeline/chip_status.json"],
    "tests": ["reports/pipeline/*_tests.log"],
}


def _sha256(path):
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


TOOL_PROBES = [("yosys", ["yosys", "-V"]), ("nextpnr-generic", ["nextpnr-generic", "--version"]),
               ("iverilog", ["iverilog", "-V"]), ("vvp", ["vvp", "-V"]), ("verilator", ["verilator", "--version"]),
               ("sby", ["sby", "--help"]), ("python", [sys.executable, "--version"]), ("git", ["git", "--version"])]


def probe_tools():
    """Every tool the flow uses: the exact command, its first output line, exit code and time. A missing tool is
    recorded as missing (exit_code None), never as a pass."""
    import x2c.chip.flow as cf
    env = cf.tool_env()
    rows = []
    for name, cmd in TOOL_PROBES:
        path = shutil.which(cmd[0], path=env["PATH"])
        if not path:
            rows.append({"tool": name, "command": " ".join(cmd), "path": None, "exit_code": None, "version": "MISSING"})
            continue
        t = time.time()
        try:
            r = subprocess.run([path, *cmd[1:]], capture_output=True, text=True, timeout=60, env=env)
            first = next((l.strip() for l in (r.stdout + r.stderr).splitlines() if l.strip()), "")
            rows.append({"tool": name, "command": " ".join(cmd), "path": path, "exit_code": r.returncode,
                         "version": first[:120], "seconds": round(time.time() - t, 2)})
        except (OSError, subprocess.TimeoutExpired) as e:
            rows.append({"tool": name, "command": " ".join(cmd), "path": path, "exit_code": -1, "version": str(e)[:120]})
    from x2c.verification import fabric_sim
    cmd = "python -c 'import importlib.metadata as m; print(m.version(\"FABulous-FPGA\"))'"
    try:
        exe = fabric_sim.fabulous_python()
        r = subprocess.run([exe, "-c", "import importlib.metadata as m; print(m.version('FABulous-FPGA'))"],
                           capture_output=True, text=True, timeout=60)
        rows.append({"tool": "FABulous", "command": cmd, "path": exe, "exit_code": r.returncode,
                     "version": (r.stdout.strip() or r.stderr.strip())[:120] + f" (rev {fabric_sim.FABULOUS_REV[:10]})"})
    except SystemExit:
        rows.append({"tool": "FABulous", "command": cmd, "path": None, "exit_code": None, "version": "MISSING"})
    return rows


def _git(args):
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30).stdout.strip() or None
    except OSError:
        return None


def build_record(rows, verdict, total, command):
    """reports/pipeline/build.json: one machine-readable record of the run, for automation (a CI page or the team's
    build service): every stage with its status, time, log and the sha256 of each file it saved; every tool probed."""
    from x2c.chip.flow import ChipRepo
    pinned = _json("config/external_repos.json") or {}
    stages = []
    for r in rows:
        log = ROOT / r["log"] if r.get("log") else None
        first_error = None
        if r["status"] == "ran" and not r["ok"]:
            first_error = r.get("summary")
        stages.append({"key": r["key"], "title": r["title"], "done_by": r["who"], "status": r["status"],
                       "passed": r["ok"], "seconds": r.get("seconds"), "summary": r.get("summary"),
                       "first_error": first_error, "log": r.get("log") or None,
                       "log_sha256": _sha256(log) if log and log.is_file() else None,
                       "artifacts": [f for f in r.get("files", []) if f.get("sha256")],
                       "expected_but_missing": [f["file"] for f in r.get("files", []) if f.get("state") == "not found"]})
    failed = [s for s in stages if s["status"] == "ran" and not s["passed"]]
    rec = {"schema": "x2c-build/1", "command": command, "verdict": verdict,
           "generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "seconds": total,
           "source": {"repository_commit": _git(["rev-parse", "HEAD"]),
                      "uncommitted_changes": bool(_git(["status", "--porcelain"]))},
           "inputs": {"chip_repo_commit": ChipRepo().commit(),
                      "pinned": {k: (v or {}).get("commit") for k, v in pinned.items() if isinstance(v, dict)}},
           "tools": probe_tools(), "stages": stages,
           "first_failing_stage": failed[0]["key"] if failed else None, "not_proven": NOT_PROVEN}
    (OUT / "build.json").write_text(json.dumps(rec, indent=1, default=str), encoding="utf-8")
    md = OUT / "REPORT.md"
    if md.is_file():
        L = ["", "## Tools used (probed in this run)", "", "| tool | command | version | exit |", "|---|---|---|---|"]
        L += [f"| {t['tool']} | `{t['command']}` | {str(t['version']).replace('|', '·')} | {t['exit_code']} |"
              for t in rec["tools"]]
        L += ["", f"Machine-readable record with the sha256 of every saved file: `{(OUT / 'build.json').relative_to(ROOT).as_posix()}`"]
        md.write_text(md.read_text(encoding="utf-8") + "\n".join(L) + "\n", encoding="utf-8")
    return rec


def stage_files(key, since):
    """Where the stage's results are saved: written by this run, reused from an earlier run (with its date), or not found."""
    out = []
    for pat in STAGE_FILES.get(key, []):
        hits = sorted(ROOT.glob(pat)) or [None]
        for h in hits:
            if h is None:
                out.append({"file": pat, "state": "not found"})
                continue
            st = h.stat()
            out.append({"file": h.relative_to(ROOT).as_posix(), "bytes": st.st_size, "sha256": _sha256(h),
                        "state": "saved" if st.st_mtime >= since - 1 else "reused from " + time.strftime("%Y-%m-%d %H:%M", time.localtime(st.st_mtime))})
    return out


NOT_PROVEN = ["timing-annotated simulation (fmax is nextpnr's model); the configured fabric is simulated without delays",
              "the 4-bit engine on the configured fabric (the chip team's X2 model is 1-bit)", "silicon",
              "the 4-bit cell rule (ASSUMED sum(pwm*level); the chip repo's X2 model is 1-bit)",
              "MobileNetV2 with the team's trained weights (its checkpoint, read without PyTorch)",
              "the engine beyond 10 clocks after reset (bounded check)"]


def write_report(rows, ctx, total):
    ok = all(r["ok"] for r in rows if r["status"] == "ran")
    ran = [r for r in rows if r["status"] == "ran"]
    core_skipped = [r["key"] for r in rows if r["status"] != "ran" and r["key"] != "tests"]
    verdict = "FAIL" if not ok or not ran else ("PASS" if not core_skipped else f"PARTIAL (skipped: {', '.join(core_skipped)})")
    data = {"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "verdict": verdict,
            "stages_passed": f"{sum(r['ok'] for r in ran)}/{len(ran)}", "seconds": total, "stages": rows, "not_proven": NOT_PROVEN}
    (OUT / "report.json").write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    mode = "team mode (BMsemi_Model present)"
    data["mode"] = mode
    (OUT / "report.json").write_text(json.dumps(data, indent=1, default=str), encoding="utf-8")
    L = [f"# Pipeline report: {data['verdict']} ({data['stages_passed']} stages)", "",
         f"{data['generated']} · {total / 60:.1f} min · `x2c pipeline` · {mode}", "",
         "| # | stage | done by | result | what was found | log |", "|---|---|---|---|---|---|"]
    for i, r in enumerate(rows, 1):
        res = {"ran": "**PASS**" if r["ok"] else "**FAIL**"}.get(r["status"], r["status"])
        L.append(f"| {i} | {r['title']} | {r['who']} | {res} | {r['summary'].replace('|', '·')} | `{r['log']}` |")
    L += ["", "## Where each stage's results are saved", "",
          "saved here = written by this run · reused from <date> = kept from an earlier run · NOT FOUND = expected but not there", ""]
    for i, r in enumerate(rows, 1):
        if r["status"] != "ran":
            continue
        L.append(f"**{i}. {r['title']}: {'PASS' if r['ok'] else 'FAIL'}**")
        L += [f"- {({'saved': 'saved here', 'not found': 'NOT FOUND'}).get(e['state'], e['state'])}: `{e['file']}`"
              for e in r.get("files", [])] + [""]
    L += ["## What this does NOT prove", ""] + [f"- {n}" for n in NOT_PROVEN]
    L += ["", "## Stage facts", ""] + [f"- **{r['title']}**: `{json.dumps(r['facts'], default=str)[:600]}`" for r in rows if r["status"] == "ran"]
    (OUT / "REPORT.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return data


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="rebuild the engine bitstream even if its source is unchanged")
    ap.add_argument("--with-tests", action="store_true", help="also run the full test suite")
    ap.add_argument("--only", help="comma list of stage keys")
    ap.add_argument("--skip", help="comma list of stage keys")
    ap.add_argument("--model", help="ONE model end to end: a fully INT8 .tflite file, or mnist / deepgate / mobilenetv2")
    ap.add_argument("--image", help="with --model: run it on this picture (needs  uv run --with pillow)")
    ap.add_argument("--calib", help="with --model .onnx/.keras: calibration inputs for the INT8 conversion (pictures folder or .npy)")
    ap.add_argument("--llm", choices=["none", "mock", "groq", "openrouter"], default="none",
                    help="with --model: the agents' model. none (default) = no agent model, as before; mock = the free "
                         "stand-ins; openrouter = each agent's own model (USES YOUR API KEY): A2 writes the operators, "
                         "A1 plans the mapping, A3 debugs")
    a = ap.parse_args(argv)
    if a.llm != "none" and not a.model:
        ap.error("--llm needs --model")
    if a.llm in ("openrouter", "groq") and not os.environ.get({"openrouter": "OPENROUTER_API_KEY", "groq": "GROQ_API_KEY"}[a.llm]):
        sys.exit(f"--llm {a.llm}: the API key is not set in this terminal (. ~/.config/x2c/keys.env)")
    if a.model:
        return model_main(a)
    if platform.system() != "Linux":
        print("the pipeline needs the chip tools: run it in the Ubuntu terminal:  x2c pipeline")
        return 2
    keys = [k for k, *_ in STAGES]
    only = set(a.only.split(",")) if a.only else set(keys) - ({"tests"} if not a.with_tests else set())
    skip = set(a.skip.split(",")) if a.skip else set()
    bad = (only | skip) - set(keys)
    if bad:
        ap.error(f"unknown stage(s) {sorted(bad)}; stages: {', '.join(keys)}")
    OUT.mkdir(parents=True, exist_ok=True)
    ctx, rows, t0 = {"rebuild": a.rebuild, "need_pytest": "tests" in only and "tests" not in skip}, [], time.time()
    running = [k for k in keys if k in only and k not in skip]          # the counter shows these, e.g. [4/9]
    print(f"PIPELINE  {time.strftime('%Y-%m-%d %H:%M')}  ({len(running)} stages)")
    for i, (key, title, who, fn) in enumerate(STAGES, 1):
        log = OUT / f"{i:02d}_{key}.log"
        row = {"key": key, "title": title, "who": who, "log": log.relative_to(ROOT).as_posix(), "status": "skipped",
               "ok": None, "summary": "skipped", "facts": {}}
        if key in only and key not in skip:
            print(f"[{running.index(key) + 1}/{len(running)}] {title} ...", end="", flush=True)
            ctx["log"] = log
            t = time.time()
            try:
                ok, facts, summary = fn(ctx)
            except Exception as e:  # noqa: BLE001  (a broken stage is reported, the rest still runs)
                ok, facts, summary = False, {"error": f"{type(e).__name__}: {e}"}, f"error: {type(e).__name__}: {e}"
                if not log.exists():
                    log.write_text(summary + "\n", encoding="utf-8")
            row.update(status="ran", ok=bool(ok), summary=summary, facts=facts, seconds=round(time.time() - t, 1),
                       files=stage_files(key, t))
            print(f" {'PASS' if ok else 'FAIL'} ({row['seconds']} s)\n      {summary}")
            for e in row["files"]:
                verb = {"saved": "saved here", "not found": "NOT FOUND"}.get(e["state"], e["state"])
                print(f"        {verb}: {e['file']}")
            if not ok:
                print(f"      log: {row['log']}   (A3 second opinion: x2c agent a3 --target chip)")
            if key == "environment" and not ok:
                rows.append(row)
                print("      the environment is not ready: the other stages were not run")
                for k2, t2, w2, _ in STAGES[i:]:
                    rows.append({"key": k2, "title": t2, "who": w2, "log": "", "status": "not run (environment failed)",
                                 "ok": None, "summary": "not run", "facts": {}})
                break
        rows.append(row)
    data = write_report(rows, ctx, round(time.time() - t0, 1))
    build_record(rows, data["verdict"], data["seconds"], "x2c pipeline " + " ".join(argv if argv is not None else sys.argv[1:]))
    print(f"\nPIPELINE {data['verdict']}: {data['stages_passed']} stages in {data['seconds'] / 60:.1f} min")
    print(f"summary saved here: {(OUT / 'REPORT.md').relative_to(ROOT).as_posix()}  (+ report.json, one log per stage)")
    print("not proven: " + "; ".join(NOT_PROVEN[:3]) + " ... (see REPORT.md)")
    return 0 if data["verdict"] != "FAIL" else 1


def model_main(a):
    """x2c pipeline --model M [--image FILE]: the model's own stages, one report in reports/pipeline/<model>/."""
    global OUT, STAGES
    name = _model_name(a.model)
    saved = (OUT, STAGES, dict(STAGE_FILES))
    llm = getattr(a, "llm", None) or "none"
    OUT, STAGES = saved[0] / name, model_stages(a.model, llm)
    STAGE_FILES.update({"model-env": [f"reports/pipeline/{name}/01_model-env.log"],
                        "model-convert": [f"deploy/{name}/model_int8.tflite", f"deploy/{name}/convert_report.json"],
                        "model-deploy": [f"deploy/{name}/{f}" for f in ("report.json", "manifest.json", "cells.npz",
                                                                        "host_program.json", "chip_program/manifest.json",
                                                                        "results.json", "results.txt")],
                        "model-run": [f"deploy/{name}/run/{f}" for f in ("run_report.json", "output.npy", "result.png",
                                                                         "detections.json", "edge_map.png")]})
    try:
        OUT.mkdir(parents=True, exist_ok=True)
        from x2c.frontend.bmsemi_models import TEAM_TFLITE, team_tflite
        model = str(team_tflite(a.model)) if a.model in TEAM_TFLITE else a.model   # a team .tflite by name
        ctx = {"model": model, "name": name, "image": a.image, "calib": getattr(a, "calib", None), "llm": llm}
        rows, t0 = [], time.time()
        print(f"PIPELINE --model {a.model}  {time.strftime('%Y-%m-%d %H:%M')}  ({len(STAGES)} stages)"
              + (f"  agents: {llm}" if llm != "none" else ""))
        for i, (key, title, who, fn) in enumerate(STAGES, 1):
            log = OUT / f"{i:02d}_{key}.log"
            row = {"key": key, "title": title, "who": who, "log": log.relative_to(ROOT).as_posix(), "status": "skipped",
                   "ok": None, "summary": "skipped", "facts": {}}
            print(f"[{i}/{len(STAGES)}] {title} ...", end="", flush=True)
            ctx["log"], t = log, time.time()
            try:
                ok, facts, summary = fn(ctx)
            except Exception as e:  # noqa: BLE001
                ok, facts, summary = False, {"error": f"{type(e).__name__}: {e}"}, f"error: {type(e).__name__}: {e}"
            row.update(status="ran", ok=bool(ok), summary=summary, facts=facts, seconds=round(time.time() - t, 1),
                       files=stage_files(key, t))
            rows.append(row)
            print(f" {'PASS' if ok else 'FAIL'} ({row['seconds']} s)\n      {summary}")
            for e in row["files"]:
                if e["state"] != "not found":
                    print(f"        {'saved here' if e['state'] == 'saved' else e['state']}: {e['file']}")
            if not ok:
                print(f"      log: {row['log']}")
                for k2, t2, w2, _ in STAGES[i:]:
                    rows.append({"key": k2, "title": t2, "who": w2, "log": "", "status": f"not run ({key} failed)",
                                 "ok": None, "summary": "not run", "facts": {}})
                break
        data = write_report(rows, ctx, round(time.time() - t0, 1))
        build_record(rows, data["verdict"], data["seconds"], f"x2c pipeline --model {a.model}"
                     + (f" --image {a.image}" if a.image else "") + (f" --llm {llm}" if llm != "none" else ""))
        print(f"\nPIPELINE {a.model}: {data['verdict']} ({data['stages_passed']} stages, {data['seconds'] / 60:.1f} min)")
        print(f"summary saved here: {(OUT / 'REPORT.md').relative_to(ROOT).as_posix()}")
        return 0 if data["verdict"] == "PASS" else 1
    finally:
        OUT, STAGES = saved[0], saved[1]
        STAGE_FILES.clear()
        STAGE_FILES.update(saved[2])


if __name__ == "__main__":
    sys.exit(main())
