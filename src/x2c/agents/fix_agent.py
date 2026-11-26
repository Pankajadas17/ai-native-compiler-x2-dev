"""
The fix agent (G24): the last step of the feedback lane for CODE bugs. A3 names the cause of a deploy that is not exact;
this agent changes the X2-path code to remove it, in a separate git worktree, and the fix counts only if the checks
that found the bug now pass. A passing fix is committed on a new branch fix/<cause>-<time> and pushed; a person
reviews the pull request and merges it. Nothing reaches main by itself.

Guards (code, not the model, enforces them):
  * the agent may READ src/x2c/**, docs/** and specifications/**, and may EDIT only ALLOWED (the X2 path:
    x2_pack.py, chip_x2.py, x2_adapter.py). The golden model (int8_net.py), the checkers (verification/), the agents,
    the tests and the read-only repos can never be changed by it;
  * every edit is an exact, unique text replacement; after the run `git diff` must name only ALLOWED files;
  * accepted only if the deploy of the failing workload is VERIFIED again AND the X2-path tests pass, both run by code
    in the worktree (the agent's own claims are not used);
  * a cost cap per task (the harness) and at most `attempts` check runs.
Demo mode (--demo-bug sign|offset) puts a known bug into the worktree only, to show the whole loop; it never pushes.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

from x2c import paths
from x2c.agents import harness

ALLOWED = ("src/x2c/compiler/x2_pack.py", "src/x2c/compiler/chip_x2.py", "src/x2c/bmsemi/x2_adapter.py")
READABLE = ("src/x2c/", "docs/", "specifications/")
TESTS = ("tests/test_x2_pack.py", "tests/test_x2_recombine.py", "tests/test_int8_net.py", "tests/test_matmul.py",
         "tests/test_deploy_chip.py", "tests/test_deploy_debug.py")
WORK = ".x2c_fix"
DEMO_BUGS = {
    "sign": ("src/x2c/compiler/x2_pack.py", "y[grp][k] += scale_in * s * scale_w * int(col_counts[c0 + j])",
             "y[grp][k] += scale_in * -s * scale_w * int(col_counts[c0 + j])"),
    "offset": ("src/x2c/compiler/x2_pack.py", "                y[grp][k] += scale_in * s * scale_w * int(col_counts[c0 + j])\n    return y",
               "                y[grp][k] += scale_in * s * scale_w * int(col_counts[c0 + j])\n    return [v + 7 for v in y]"),
}
EVIDENCE_LEVEL = "the fix is checked by re-running the deploy (Python X2 model vs golden) and the X2-path tests (NOT RTL, NOT silicon)"

PROMPT = f"""You are the fix agent for a compiler flow onto the X2 compute-in-memory crossbar. A deploy of a model was NOT
exact: the debug agent (A3) named the cause from the evidence. Your job: change the X2-path code so the deploy is
exact again. Rules:
1. Call evidence first. Then read_file the code you need (you may read src/x2c/**, docs/**, specifications/**).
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
    {"name": "read_file", "description": "Numbered lines of a file (src/x2c/**, docs/**, specifications/**).",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"},
                                                       "end": {"type": "integer"}}, "required": ["path"]}},
    {"name": "edit_file", "description": f"Replace one exact, unique text in one of: {', '.join(ALLOWED)}.",
     "input_schema": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"},
                                                       "new": {"type": "string"}}, "required": ["path", "old", "new"]}},
    {"name": "run_check", "description": "Run the deploy of the failing workload and the X2-path tests in the workspace.",
     "input_schema": {"type": "object", "properties": {}}},
]


# ---------------------------------------------------------------- the workspace (a git worktree)
def _git(args, cwd, check=True):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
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


def run_deploy(wt, workload, extra=(), timeout=1800):
    out = Path(wt) / "deploy" / workload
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
    files = [t for t in tests if (Path(wt) / t).is_file()]
    # collect the tests folder (so conftest.py can leave out files a checkout cannot run) and select these modules
    cmd = [sys.executable, "-m", "pytest", "-q", "-x", "tests", "-k", " or ".join(Path(t).stem for t in files)]
    r = subprocess.run(cmd, cwd=wt, capture_output=True, text=True, env=_env(wt), timeout=timeout)
    return {"passed": r.returncode == 0, "files": files, "tail": (r.stdout + r.stderr)[-1500:]}


def verify(wt, workload, deploy_extra=(), tests=TESTS):
    g = guard(wt)
    if not g["ok"]:
        return {"ok": False, "guard": g, "why": f"changed files outside the allowed set: {g['outside_allowed']}"}
    if not g["changed"]:
        return {"ok": False, "guard": g, "why": "nothing was changed"}
    d = run_deploy(wt, workload, deploy_extra)
    if not d["verified"]:
        return {"ok": False, "guard": g, "deploy": d, "why": "the deploy is still not exact"}
    t = run_tests(wt, tests)
    return {"ok": t["passed"], "guard": g, "deploy": d, "tests": t,
            "why": "deploy VERIFIED and the X2-path tests pass" if t["passed"] else "an X2-path test fails"}


# ---------------------------------------------------------------- the agent's tools
class Session:
    def __init__(self, wt, workload, a3, deploy_extra=(), tests=TESTS, max_checks=3):
        self.wt, self.workload, self.a3, self.extra, self.tests = Path(wt), workload, a3, tuple(deploy_extra), tests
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
                v = verify(self.wt, self.workload, self.extra, self.tests)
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
        say=print):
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
        d = run_deploy(wt, workload, deploy_extra)
        rec["deploy_before"] = {"verified": d["verified"], "a3": d["a3"]}
        if d["verified"]:
            rec["status"] = "nothing_to_fix"
            say("  the deploy is already exact: nothing to fix")
            return rec
        a3 = d["a3"] or {"final_cause": "unknown", "facts": {}}
        say(f"  A3: {a3.get('final_cause')} at {(a3.get('facts') or {}).get('first_failing_step')} "
            f"({(a3.get('facts') or {}).get('where', '?')})")
        s = Session(wt, workload, a3, deploy_extra, tests, max_checks)
        run = harness.run(llm, PROMPT, f"Fix the X2-path code so the deploy of '{workload}' is exact again.",
                          tools=dict(schemas=SCHEMAS, call=s.call), end_check=end_check, max_steps=12,
                          max_model_calls=30)
        rec.update(agent={"answer": harness.parse_json_object(run["text"]), "stopped": run["stopped"],
                          "steps": run["steps"], "llm_error": run["llm_error"], "model": run.get("model"),
                          "cost_usd": run.get("cost_usd")}, edits=s.edits, checks_used=s.checks)
        final = verify(wt, workload, deploy_extra, tests)             # code's own verdict, not the agent's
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
        from x2c.agents.llm_client import Action
        self.stage = 1
        return Action("tool_calls", calls=[("evidence", {})])

    def send_tool_results(self, results, force_final=False):
        from x2c.agents.llm_client import Action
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
