"""
Self-repair for deployed bundles (x2c run --repair N): the same feedback lane as the chain repairs (agents/repair.py),
for the stages after deploy. A failed run is diagnosed from its evidence (the bundle's files, the error, run_report.json);
a mechanical cause gets its mechanical fix, everything else stops with the exact next step.

  cause                    evidence                                         repair
  package_missing          chip_program/cells.npz absent (classic bundle)   x2c package, with the arguments the bundle recorded
  bundle_incomplete        a bundle file absent (host_program, manifest...) x2c deploy again, recorded arguments
  model_file_changed       the .tflite's SHA-256 differs from the deploy's   x2c deploy --tflite again, recorded arguments
  engine_sim_not_finished  the RTL replay wrote no DONE line                the run again
  bundle_format_old        no recorded arguments (made before format 2)     stops: deploy it again (the command is printed)
  model_file_missing       the .tflite is not where the deploy read it      stops: restore the file
  tool_missing             Pillow / the TFLite interpreter / Icarus absent  stops: the exact uv run --with ... command
  numbers_wrong            the run finished, a step is not exact            stops: the first wrong step; x2c fix for a code bug
Guards (from repair.repair_loop): at most N repairs, the same repair for the same cause never twice, and a repair only
re-runs commands that make the bundle: no check, golden model or test is touched.
"""
import json
import subprocess
import sys
from pathlib import Path

from x2c import paths
from x2c.agents import repair as R

AUTO = {"package_missing": ("rerun", "package", "the bundle has no byte program / cells: make them with x2c package"),
        "bundle_incomplete": ("rerun", "deploy", "a bundle file is missing: deploy again with the recorded arguments"),
        "model_file_changed": ("rerun", "deploy", "the model file changed since the deploy: deploy it again"),
        "engine_sim_not_finished": ("rerun", "run", "the engine simulation stopped without a result: run it again")}
R.AUTO.update(AUTO)                 # one table of automatic repairs for the whole flow


def _json(p):
    try:
        return json.loads(Path(p).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def recorded(folder):
    """(deploy_args, package_args) the bundle recorded, or None."""
    folder = Path(folder)
    man, rep = _json(folder / "manifest.json") or {}, _json(folder / "report.json") or {}
    cp = _json(folder / "chip_program" / "manifest.json") or {}
    deploy = man.get("deploy_args") or rep.get("deploy_args")
    package = cp.get("package_args")
    if package is None and deploy and "--workload" in deploy:            # a package made from the deploy's own inputs
        keep, it = ["package"], iter(deploy[1:])
        for x in it:
            if x in ("--workload", "--ir", "--weights"):
                keep += [x, next(it, "")]
            elif x == "--synthetic":
                keep.append(x)
        package = keep
    return deploy, package


def diagnose(folder, error=None, report=None):
    """A3's rules for a bundle run: {final_cause, final_cause_source, known_fix, evidence}."""
    folder = Path(folder)
    msg = f"{type(error).__name__}: {error}" if error else ""
    deploy, package = recorded(folder)
    tflite = (_json(folder / "manifest.json") or {}).get("kind") == "tflite_int8"

    def out(cause, fix, evidence):
        return {"final_cause": cause, "final_cause_source": "bundle evidence rules", "known_fix": fix, "evidence": evidence}
    if not folder.is_dir():
        return out("bundle_missing", "deploy the model first: x2c deploy ...", f"{folder} does not exist")
    for tool, how in (("Pillow", "uv run --with pillow x2c run ..."),
                      ("TFLite interpreter", "uv run --with ai-edge-litert x2c run ..."),
                      ("ai-edge-litert", "uv run --with ai-edge-litert x2c run ..."),
                      ("iverilog", "the Ubuntu terminal with the chip toolchain (OSS CAD Suite) on PATH")):
        if tool.lower() in msg.lower():
            return out("tool_missing", f"run it again with: {how}", msg)
    if "did not finish" in msg:
        return out("engine_sim_not_finished", "run it again", msg)
    if tflite:
        man = _json(folder / "manifest.json") or {}
        mp = Path((man.get("model") or {}).get("path", ""))
        if not mp.is_file():
            return out("model_file_missing", f"put the model file back at {mp} (the bundle reads it in place)", str(mp))
        if "SHA-256 differs" in msg or "changed since the deploy" in msg:
            return out("model_file_changed" if deploy else "bundle_format_old",
                       "x2c " + " ".join(deploy) if deploy else f"x2c deploy --tflite {mp}", msg)
        need = ["manifest.json", "cells.npz", "expected.npz"]
    else:
        need = ["host_program.json", "expected.npz", "report.json"]
        if (folder / "host_program.json").is_file() and not (folder / "chip_program" / "cells.npz").is_file():
            return out("package_missing" if package else "bundle_format_old",
                       "x2c " + " ".join(package) if package else "x2c package --workload <model> (as the deploy)",
                       "chip_program/cells.npz not found")
    missing = [f for f in need if not (folder / f).is_file()]
    if missing:
        return out("bundle_incomplete" if deploy else "bundle_format_old",
                   "x2c " + " ".join(deploy) if deploy else "deploy it again: x2c deploy ...", f"missing: {missing}")
    if report is not None and not report.get("ok"):
        steps = report.get("steps") or []
        bad = next((s.get("step") for s in steps if s.get("exact") is False), None)
        where = f"first step not exact: {bad}" if bad else "a check in run_report.json is not exact"
        fix = (f"a code bug on the X2 path: x2c fix --workload {(_json(folder / 'report.json') or {}).get('workload')}"
               if not tflite else "x2c eval yolo-int8 shows which op; then x2c fix for an X2-path bug")
        return out("numbers_wrong", fix, where)
    return out("unknown", "read the error above and run_report.json", msg or "no error, no report")


def act(plan, folder, run_args):
    """Carry out an automatic repair: re-run the command that makes the bundle, then the run itself."""
    deploy, package = recorded(folder)
    cmd = {"package": package, "deploy": deploy, "run": None}[plan.from_stage]
    if cmd:
        r = subprocess.run([sys.executable, "-m", "x2c", *cmd], cwd=paths.ROOT, capture_output=True, text=True)
        tail = [l for l in (r.stdout + r.stderr).splitlines() if l.strip()][-1:] or ["no output"]
        print(f"    x2c {' '.join(cmd)}  ->  {tail[0][:140]}", flush=True)
    return run_args


def repair_run(folder, run_once, max_attempts=2, say=print):
    """run_once() -> (rc, error, report). Repairs mechanical failures; returns (rc, repair record)."""
    state = {}

    def attempt():
        try:
            rc, rep = run_once()
            state.update(rc=rc, error=None, report=rep)
        except (OSError, ValueError, RuntimeError, KeyError) as e:
            state.update(rc=1, error=e, report=None)
        return {"verdict": "PASS" if state["rc"] == 0 else "FAIL"}

    result = attempt()
    if result["verdict"] == "PASS" or max_attempts <= 0:
        if state.get("error"):
            say(f"  failed: {type(state['error']).__name__}: {state['error']}")
        return state["rc"], {"status": "not_needed" if result["verdict"] == "PASS" else "off", "attempts": []}

    def diag(_):
        d = diagnose(folder, state.get("error"), state.get("report"))
        say(f"  A3 (bundle rules): [{d['final_cause']}] {d['evidence']}")
        return d

    def rerun(plan):
        act(plan, folder, None)
        return attempt()
    final, record = R.repair_loop(result, diag, rerun, max_attempts, say=say)
    return (0 if final["verdict"] == "PASS" else 1), record
