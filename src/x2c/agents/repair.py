"""Merged modules: repair, bundle_repair, fix_agent."""
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from x2c import paths
import x2c.agents.llm as harness


# ====================================================================================================
# repair: Automatic repair after A3 (G22): the feedback lane of the simulation flow, closed for the causes where the fix is
# ====================================================================================================

STAGES = ("rtl", "prep", "env", "flow", "sim", "check")


@dataclass
class Plan:
    cause: str
    auto: bool
    action: str
    from_stage: str = "rtl"
    regen_rtl: bool = False
    why: str = ""
    fix: str = ""
    extra: dict = field(default_factory=dict)


# cause -> (action, stage to restart from or "failed" = the stage that did not pass, why)
AUTO = {
    "rtl_not_verified": ("regen_rtl", "rtl",
                         "A2 gets a new attempt budget with the checker's errors; its Verilog is judged by the same checks"),
    "bitstream_not_loaded": ("rerun", "flow", "the fabric ran without a valid bitstream (an empty copy): rebuild and copy it"),
    "ubuntu_died_during_run": ("rerun", "failed", "Ubuntu stopped during the stage and wrote no result: run that stage again"),
    "chip_flow_crashed": ("rerun", "flow", "the chip flow stopped without a report: run it again"),
    "chip_sim_not_finished": ("rerun", "sim", "the netlist simulation did not finish: run it again"),
}
NEEDS_DECISION = {
    "timing_not_met": "the clock target is a design decision: a lower clock only if the team accepts it",
    "chip_timing_not_met": "the clock target is a design decision (the chip flow uses 12 MHz): ask the team",
}


def plan_for(cause, result=None, info=None):
    """The repair for a cause A3 named. info: {suspect, fix} from the cause table (for the message)."""
    fix = (info or {}).get("fix") or ""
    if cause in AUTO:
        action, stage, why = AUTO[cause]
        if stage == "failed":
            stage = _first_bad(result) or "rtl"
        return Plan(cause, True, action, stage, action == "regen_rtl", why, fix)
    if cause in NEEDS_DECISION:
        return Plan(cause, False, "needs_decision", why=NEEDS_DECISION[cause], fix=fix)
    if cause == "unknown":
        return Plan(cause, False, "needs_person", why="A3 could not name a known cause from the evidence", fix=fix)
    return Plan(cause, False, "needs_person", why="the fix is not mechanical (environment, tools, flow setup or a bug)", fix=fix)


def _first_bad(result):
    for s in (result or {}).get("stages", []):
        if s.get("status") in ("fail", "blocked", "unverified"):
            return s.get("stage") if s.get("stage") in STAGES else None
    return None


def passed(result):
    return str((result or {}).get("verdict", "")).startswith("PASS")


def repair_loop(result, diagnose, rerun, max_attempts=2, say=print):
    """result: a chain result that may have failed. diagnose(result) -> A3's answer {final_cause, final_cause_source,
    known_fix, suspect}. rerun(plan) -> a new chain result. Returns (final result, repair record)."""
    attempts, done = [], set()
    if passed(result) or max_attempts <= 0:
        return result, {"status": "not_needed" if passed(result) else "off", "attempts": []}
    for n in range(1, max_attempts + 1):
        d = diagnose(result)
        cause = d.get("final_cause") or "unknown"
        plan = plan_for(cause, result, {"fix": d.get("known_fix")})
        entry = {"attempt": n, "cause": cause, "cause_source": d.get("final_cause_source"), "action": plan.action,
                 "automatic": plan.auto, "why": plan.why}
        if not plan.auto:
            entry["stopped"] = ("needs a decision: " if plan.action == "needs_decision" else "needs a person: ") + \
                (plan.fix or plan.why)
            attempts.append(entry)
            say(f"  repair: [{cause}] not automatic: {entry['stopped']}")
            break
        key = (cause, plan.action, plan.from_stage)
        if key in done:
            entry["stopped"] = f"the same repair ({plan.action} from {plan.from_stage}) already ran and [{cause}] came back"
            attempts.append(entry)
            say(f"  repair: stopped, {entry['stopped']}")
            break
        done.add(key)
        entry["from_stage"] = plan.from_stage
        say(f"  repair {n}/{max_attempts}: [{cause}] -> {plan.action} from stage {plan.from_stage} ({plan.why})")
        result = rerun(plan)
        entry["verdict_after"] = result.get("verdict")
        attempts.append(entry)
        if passed(result):
            break
    status = ("repaired" if passed(result) else
              "stopped" if attempts and "stopped" in attempts[-1] else "attempts_used_up")
    return result, {"status": status, "attempts": attempts, "max_attempts": max_attempts}


# ====================================================================================================
# bundle_repair: Self-repair for deployed bundles (x2c run --repair N): the same feedback lane as the chain repairs (agents/repair.py),
# ====================================================================================================

AUTO__bundle_repair = {"package_missing": ("rerun", "package", "the bundle has no byte program / cells: make them with x2c package"),
        "bundle_incomplete": ("rerun", "deploy", "a bundle file is missing: deploy again with the recorded arguments"),
        "model_file_changed": ("rerun", "deploy", "the model file changed since the deploy: deploy it again"),
        "engine_sim_not_finished": ("rerun", "run", "the engine simulation stopped without a result: run it again")}
AUTO.update(AUTO__bundle_repair)                 # one table of automatic repairs for the whole flow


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
                      ("TFLite interpreter", "uv run --with ai-edge-litert==2.4.1 x2c run ..."),
                      ("ai-edge-litert", "uv run --with ai-edge-litert==2.4.1 x2c run ..."),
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
    final, record = repair_loop(result, diag, rerun, max_attempts, say=say)
    return (0 if final["verdict"] == "PASS" else 1), record


# ====================================================================================================
# fix_agent: The fix agent (G24): the last step of the feedback lane for CODE bugs. A3 names the cause of a deploy that is not exact;
# ====================================================================================================

ALLOWED = ("src/x2c/compiler/x2.py", "src/x2c/verification/x2_checks.py")
READABLE = ("src/x2c/", "docs/", "config/")
TESTS = ("tests/test_x2.py",)     # the X2 path: packing, recombine, engine, INT8 nets, deploys
WORK = ".x2c_fix"
DEMO_BUGS = {
    "sign": ("src/x2c/compiler/x2.py", "y[grp][k] += scale_in * s * scale_w * int(col_counts[c0 + j])",
             "y[grp][k] += scale_in * -s * scale_w * int(col_counts[c0 + j])"),
    "offset": ("src/x2c/compiler/x2.py", "                y[grp][k] += scale_in * s * scale_w * int(col_counts[c0 + j])\n    return y",
               "                y[grp][k] += scale_in * s * scale_w * int(col_counts[c0 + j])\n    return [v + 7 for v in y]"),
}
EVIDENCE_LEVEL = "the fix is checked by re-running the deploy (Python X2 model vs golden) and the X2-path tests (NOT RTL, NOT silicon)"

PROMPT = f"""You are the fix agent for a compiler flow onto the X2 compute-in-memory crossbar. A deploy of a model was NOT
exact: the debug agent (A3) named the cause from the evidence. Your job: change the X2-path code so the deploy is
exact again. Rules:
1. Call evidence first. Then read_file the code you need (you may read src/x2c/**, docs/**, config/**).
2. You may edit ONLY these files: {', '.join(ALLOWED)}. The golden model (src/x2c/compiler/int8_net.py), the checkers,
   the tests and everything else are off limits: a fix that makes a check pass by changing the check is rejected.
3. edit_file replaces one exact, unique piece of text. Keep the change as small as possible; fix the cause, do not
   add special cases for one layer or one input.
4. Call run_check after editing. It runs the deploy and the X2-path tests in your workspace. If it fails, read its
   output and try again. Only run_check decides whether the fix works; never claim it yourself.
5. Final answer: ONLY a JSON object with keys summary (one or two sentences: what was wrong, what you changed) and
   files_changed (list). Write it as your normal reply text; do not call a tool to deliver it."""

SCHEMAS = [
    {"name": "evidence", "description": "A3's root cause, its known fix and the evidence of the failing deploy.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "read_file", "description": "Numbered lines of a file (src/x2c/**, docs/**, config/**).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                       "end": {"type": "integer"}}, "required": ["path"]}},
    {"name": "edit_file", "description": f"Replace one exact, unique text in one of: {', '.join(ALLOWED)}.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                       "new": {"type": "string"}}, "required": ["path", "old", "new"]}},
    {"name": "run_check", "description": "Run the deploy of the failing workload and the X2-path tests in the workspace.",
     "input_schema": {"type": "object", "properties": {}}},
]


# ---------------------------------------------------------------- the workspace (a git worktree)
def _identity(cwd):
    """`-c user.name/-c user.email` for the fix agent's own commits when git has no identity (a fresh CI machine);
    the user's git settings are never changed."""
    have = all(subprocess.run(["git", "config", k], cwd=cwd, capture_output=True, text=True).stdout.strip()
               for k in ("user.name", "user.email"))
    return [] if have else ["-c", "user.name=x2c fix agent", "-c", "user.email=x2c-fix-agent@localhost"]


def _git(args, cwd, check=True):
    pre = _identity(cwd) if args and args[0] == "commit" else []
    r = subprocess.run(["git", *pre, *args], cwd=cwd, capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {(r.stderr or r.stdout).strip()[:300]}")
    return r.stdout.strip()


def make_workspace(root, branch):
    """A git worktree of HEAD at <root>/.x2c_fix/<branch tail> on a new branch; the read-only repos are linked in."""
    root = Path(root)
    wt = root / WORK / branch.split("/", 1)[-1]
    wt.parent.mkdir(exist_ok=True)
    _git(["worktree", "add", "-b", branch, str(wt), "HEAD"], root)
    for name in ("BMsemi_Model", "sky130-reram-fpga"):
        src = root / name
        if src.exists() and not (wt / name).exists():
            try:
                os.symlink(src, wt / name, target_is_directory=True)
            except OSError as e:
                raise RuntimeError(f"cannot link {name} into the workspace ({e}); on Windows run x2c fix in Ubuntu") from e
    return wt


def remove_workspace(root, wt, branch, keep_branch):
    _git(["worktree", "remove", "--force", str(wt)], root, check=False)
    if not keep_branch:
        _git(["branch", "-D", branch], root, check=False)


def changed_files(wt):
    """Files that differ from HEAD (tracked) plus new files git does not ignore."""
    out = _git(["diff", "--name-only", "HEAD"], wt).splitlines() + \
        _git(["ls-files", "--others", "--exclude-standard"], wt).splitlines()
    return sorted({p.strip() for p in out if p.strip() and p.strip() not in ("BMsemi_Model", "sky130-reram-fpga")})


def guard(wt):
    bad = [f for f in changed_files(wt) if f not in ALLOWED]
    return {"ok": not bad, "changed": changed_files(wt), "outside_allowed": bad}


# ---------------------------------------------------------------- checks, run by code in the workspace
def _env(wt):
    env = dict(os.environ, PYTHONPATH=str(Path(wt) / "src"), X2C_ROOT=str(wt))
    return env


def run_deploy(wt, workload, extra=(), timeout=1800, cmd=None):
    """The check the fix must pass: x2c deploy of the workload, or `cmd` (x2c arguments, "{out}" = the output folder;
    x2c flow uses it) whose report.json has "ok" and "a3"."""
    out = Path(wt) / "deploy" / workload
    if cmd:
        cmd = [sys.executable, "-m", "x2c", *[str(c).replace("{out}", str(out)) for c in cmd]]
    else:
        cmd = [sys.executable, "-m", "x2c", "deploy", "--workload", workload, "--out", str(out), *extra]
    r = subprocess.run(cmd, cwd=wt, capture_output=True, text=True, env=_env(wt), timeout=timeout)
    rep = {}
    try:
        rep = json.loads((out / "report.json").read_text())
    except (OSError, ValueError):
        pass
    return {"verified": r.returncode == 0 and bool(rep.get("ok")), "a3": rep.get("a3"), "checks": rep.get("checks"),
            "tail": (r.stdout + r.stderr)[-1500:]}


def run_tests(wt, tests=TESTS, timeout=1800):
    """tests: test files, each optionally narrowed by a keyword ("tests/test_x2.py::recombine")."""
    files = [t for t in tests if (Path(wt) / t.split("::")[0]).is_file()]
    # collect the tests folder and select these modules
    expr = " or ".join(f"({Path(f).name} and {k})" if k else Path(f).name for f, _, k in (t.partition("::") for t in files))
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "tests", "-k", expr]
    r = subprocess.run(cmd, cwd=wt, capture_output=True, text=True, env=_env(wt), timeout=timeout)
    return {"passed": r.returncode == 0, "files": files, "tail": (r.stdout + r.stderr)[-1500:]}


def verify(wt, workload, deploy_extra=(), tests=TESTS, check_cmd=None):
    g = guard(wt)
    if not g["ok"]:
        return {"ok": False, "guard": g, "why": f"changed files outside the allowed set: {g['outside_allowed']}"}
    if not g["changed"]:
        return {"ok": False, "guard": g, "why": "nothing was changed"}
    d = run_deploy(wt, workload, deploy_extra, cmd=check_cmd)
    if not d["verified"]:
        return {"ok": False, "guard": g, "deploy": d, "why": "the deploy is still not exact"}
    t = run_tests(wt, tests)
    return {"ok": t["passed"], "guard": g, "deploy": d, "tests": t,
            "why": "deploy VERIFIED and the X2-path tests pass" if t["passed"] else "an X2-path test fails"}


# ---------------------------------------------------------------- the agent's tools
class Session:
    def __init__(self, wt, workload, a3, deploy_extra=(), tests=TESTS, max_checks=3, check_cmd=None):
        self.wt, self.workload, self.a3, self.extra, self.tests = Path(wt), workload, a3, tuple(deploy_extra), tests
        self.check_cmd = check_cmd
        self.max_checks, self.checks, self.edits, self.last_check = max_checks, 0, [], None

    def _path(self, p, write=False):
        p = str(p or "").replace("\\", "/")
        while p.startswith("./"):
            p = p[2:]
        if ".." in Path(p).parts or p.startswith("/"):
            raise ValueError("no '..' in paths")
        if write and p not in ALLOWED:
            raise ValueError(f"you may edit only: {', '.join(ALLOWED)}")
        if not write and not p.startswith(READABLE):
            raise ValueError(f"you may read only under: {', '.join(READABLE)}")
        q = (self.wt / p).resolve()
        if self.wt.resolve() not in q.parents:
            raise ValueError("path outside the workspace")
        return p, q

    def call(self, name, args):
        try:
            args = args or {}
            if name == "evidence":
                return {k: self.a3.get(k) for k in ("final_cause", "final_cause_source", "known_fix", "facts",
                                                    "observed_failure_categories", "rule_based_baseline")}
            if name == "read_file":
                p, q = self._path(args.get("path"))
                lines = q.read_text(encoding="utf-8").splitlines()
                s = max(1, int(args.get("start") or 1))
                e = min(len(lines), int(args.get("end") or s + 199), s + 399)
                return {"path": p, "lines": len(lines), "text": "\n".join(f"{i}\t{lines[i - 1]}" for i in range(s, e + 1))}
            if name == "edit_file":
                p, q = self._path(args.get("path"), write=True)
                text, old, new = q.read_text(encoding="utf-8"), args.get("old") or "", args.get("new")
                if not old or new is None:
                    return {"error": "old and new are required"}
                n = text.count(old)
                if n != 1:
                    return {"error": f"'old' occurs {n} times in {p}: it must occur exactly once (add surrounding text)"}
                q.write_text(text.replace(old, new), encoding="utf-8")
                self.edits.append({"path": p, "old": old[:400], "new": new[:400]})
                return {"ok": True, "path": p}
            if name == "run_check":
                if self.checks >= self.max_checks:
                    return {"error": f"run_check may be used {self.max_checks} times; stop and answer"}
                self.checks += 1
                v = verify(self.wt, self.workload, self.extra, self.tests, self.check_cmd)
                self.last_check = v
                a3 = ((v.get("deploy") or {}).get("a3") or {})
                return {"ok": v["ok"], "why": v["why"], "changed": v["guard"]["changed"],
                        "a3_now": {k: a3.get(k) for k in ("final_cause", "facts")} if a3 else None,
                        "tail": ((v.get("tests") or v.get("deploy") or {}).get("tail") or "")[-800:]}
            return {"error": f"unknown tool '{name}'"}
        except Exception as e:  # noqa: BLE001  - a bad tool call is reported back, never a crash
            return {"error": f"{type(e).__name__}: {e}"}


def end_check(text, used):
    if "run_check" not in used:
        return "Call run_check before you answer: only run_check decides whether the fix works."
    if harness.parse_json_object(text) is None:
        return "Answer with ONLY a JSON object with keys summary and files_changed."
    return None


# ---------------------------------------------------------------- the whole task
def fix(workload, llm, root=None, demo_bug=None, deploy_extra=(), push=True, tests=TESTS, max_checks=3, keep=False,
        say=print, check_cmd=None):
    root = Path(root or paths.ROOT)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rec = {"workload": workload, "demo_bug": demo_bug, "started": stamp, "evidence_level": EVIDENCE_LEVEL}
    branch = f"fix/{workload}-{stamp}"
    wt = make_workspace(root, branch)
    rec.update(workspace=str(wt), branch=branch)
    try:
        if demo_bug:
            f, a, b = DEMO_BUGS[demo_bug]
            p = wt / f
            text = p.read_text(encoding="utf-8")
            if text.count(a) != 1:
                raise RuntimeError(f"demo bug '{demo_bug}': the line to break is not in {f} (code changed?)")
            p.write_text(text.replace(a, b), encoding="utf-8")
            _git(["commit", "-qam", f"DEMO ONLY: inject the '{demo_bug}' bug (never pushed)"], wt)
            say(f"  demo: '{demo_bug}' bug put into {f} (in the workspace only)")
        say(f"  workspace: {wt} (branch {branch})")
        d = run_deploy(wt, workload, deploy_extra, cmd=check_cmd)
        rec["deploy_before"] = {"verified": d["verified"], "a3": d["a3"]}
        if d["verified"]:
            rec["status"] = "nothing_to_fix"
            say("  the deploy is already exact: nothing to fix")
            return rec
        a3 = d["a3"] or {"final_cause": "unknown", "facts": {}}
        say(f"  A3: {a3.get('final_cause')} at {(a3.get('facts') or {}).get('first_failing_step')} "
            f"({(a3.get('facts') or {}).get('where', '?')})")
        s = Session(wt, workload, a3, deploy_extra, tests, max_checks, check_cmd)
        run = harness.run(llm, PROMPT, f"Fix the X2-path code so the deploy of '{workload}' is exact again.",
                          tools=dict(schemas=SCHEMAS, call=s.call), end_check=end_check, max_steps=12,
                          max_model_calls=30)
        rec.update(agent={"answer": harness.parse_json_object(run["text"]), "stopped": run["stopped"],
                          "steps": run["steps"], "llm_error": run["llm_error"], "model": run.get("model"),
                          "cost_usd": run.get("cost_usd")}, edits=s.edits, checks_used=s.checks)
        final = verify(wt, workload, deploy_extra, tests, check_cmd)   # code's own verdict, not the agent's
        rec["final_check"] = {"ok": final["ok"], "why": final["why"], "changed": final["guard"]["changed"]}
        say(f"  final check (by code): {'PASS' if final['ok'] else 'FAIL'}: {final['why']}")
        if not final["ok"]:
            rec["status"] = "not_fixed"
            return rec
        diff = _git(["diff", "--", *final["guard"]["changed"]], wt)
        rec["diff"] = diff[:6000]
        cause = a3.get("final_cause", "unknown")
        msg = (f"fix({cause}): {((rec['agent']['answer'] or {}).get('summary') or 'X2 path fix')[:200]}\n\n"
               f"A3 named {cause} ({a3.get('final_cause_source')}) for deploy '{workload}' at "
               f"{(a3.get('facts') or {}).get('first_failing_step')}.\nChecked by code in a worktree: deploy VERIFIED, "
               f"X2-path tests pass ({', '.join(final['tests']['files'])}).\nWritten by the fix agent "
               f"({rec['agent'].get('model') or 'stand-in'}); review before merging.")
        _git(["add", *final["guard"]["changed"]], wt)
        _git(["commit", "-qm", msg], wt)
        rec["commit"] = _git(["rev-parse", "--short", "HEAD"], wt)
        if demo_bug:
            rec["status"] = "fixed_demo"
            rec["diff_vs_main"] = _git(["diff", "HEAD~2", "HEAD", "--", *ALLOWED], wt)[:3000]
            say("  demo: fixed and committed in the workspace; NOT pushed (demo)")
            return rec
        if push:
            _git(["push", "-u", "origin", branch], wt)
            url = _git(["remote", "get-url", "origin"], wt)
            m = re.search(r"github\.com[:/](.+?)(?:\.git)?$", url)
            rec["pull_request"] = f"https://github.com/{m.group(1)}/compare/main...{branch}" if m else None
            rec["status"] = "fixed_pushed"
            say(f"  pushed {branch}; open the pull request to review and merge: {rec['pull_request']}")
        else:
            rec["status"] = "fixed_local"
            say(f"  fixed and committed on {branch} (not pushed: --no-push)")
        keep = True
        return rec
    finally:
        if not keep and rec.get("status") not in ("fixed_pushed", "fixed_local"):
            remove_workspace(root, wt, branch, keep_branch=False)
            rec["workspace_removed"] = True
        elif rec.get("status") in ("fixed_pushed",):
            remove_workspace(root, wt, branch, keep_branch=True)       # the branch stays; the folder is not needed
            rec["workspace_removed"] = True


class MockFixLLM:
    """Stand-in for the model (NOT a real model): it knows only the demo bugs and undoes them, so the whole loop
    (workspace, guard, deploy, tests, commit) can be tested and shown for free. On a real bug it changes nothing."""
    def __init__(self):
        self.stage, self.tried = 0, list(DEMO_BUGS)

    def start(self, goal, tool_schemas, system_prompt=None):
        from x2c.agents.llm import Action
        self.stage = 1
        return Action("tool_calls", calls=[("evidence", {})])

    def send_tool_results(self, results, force_final=False):
        from x2c.agents.llm import Action
        name, res = results[-1]
        if name in ("evidence",) or (name == "edit_file" and "error" in res and self.tried):
            if not self.tried:
                return Action("tool_calls", calls=[("run_check", {})])
            f, good, bad = DEMO_BUGS[self.tried.pop(0)]
            return Action("tool_calls", calls=[("edit_file", {"path": f, "old": bad, "new": good})])
        if name == "edit_file":
            return Action("tool_calls", calls=[("run_check", {})])
        return Action("final", text=json.dumps({"summary": "[stand-in] undid a known demo bug" if res.get("ok")
                                                else "[stand-in] no known demo bug found", "files_changed": list(ALLOWED[:1])}))
