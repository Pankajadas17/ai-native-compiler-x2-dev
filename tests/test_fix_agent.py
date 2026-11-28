"""G24: the fix agent. Runs on a throw-away clone of this repository (never on the real one), with the DeepGate
stand-in data (no BMsemi_Model needed) and a scripted model, so it is free and leaves nothing behind."""
import json
import shutil
import subprocess
from pathlib import Path

import pytest

from x2c.agents import fix_agent as fa
from x2c.agents.llm_client import Action

ROOT = Path(__file__).resolve().parents[1]
IR = ROOT / "tests" / "fixtures" / "ir_public" / "mlp_chain.json"      # DeepGate's public stand-in: in every copy
EXTRA = ("--ir", str(IR), "--synthetic")
FAST = ("tests/test_x2_recombine.py",)


@pytest.fixture
def clone(tmp_path):
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a git checkout")
    dst = tmp_path / "repo"
    # --no-hardlinks: the project may sit on another drive than /tmp (WSL: /mnt/e), where git cannot hard-link
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(ROOT), str(dst)], check=True)
    # the code ON DISK, committed or not: a fresh public copy is tested before its files are committed
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True, check=True).stdout.split("\0")
    for rel in filter(None, files):
        if (ROOT / rel).is_file():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst / rel)
    for rel in subprocess.run(["git", "ls-files", "-z"], cwd=dst, capture_output=True, text=True, check=True).stdout.split("\0"):
        if rel and not (ROOT / rel).is_file():                          # deleted on disk: deleted here too
            (dst / rel).unlink(missing_ok=True)
    for k, v in (("user.email", "test@example.com"), ("user.name", "test")):
        subprocess.run(["git", "config", k, v], cwd=dst, check=True)
    subprocess.run(["git", "add", "-A"], cwd=dst, check=True)
    subprocess.run(["git", "commit", "-qm", "the code on disk", "--allow-empty"], cwd=dst, check=True)   # the agent's HEAD
    bare = tmp_path / "remote.git"                      # a bare copy of the clone stands in for GitHub
    subprocess.run(["git", "clone", "-q", "--bare", str(dst), str(bare)], check=True)
    subprocess.run(["git", "remote", "set-url", "origin", str(bare)], cwd=dst, check=True)
    return dst


class Scripted:
    """A test double for the model: plays fixed tool calls, then answers."""
    def __init__(self, calls):
        self.calls = list(calls)

    def start(self, goal, tool_schemas, system_prompt=None):
        return self._next()

    def send_tool_results(self, results, force_final=False):
        self.results = getattr(self, "results", []) + results
        return self._next()

    def _next(self):
        if self.calls:
            return Action("tool_calls", calls=[self.calls.pop(0)])
        return Action("final", text=json.dumps({"summary": "scripted", "files_changed": []}))


def test_the_demo_bug_is_found_fixed_and_checked_by_code(clone):
    rec = fa.fix("deepgate", fa.MockFixLLM(), root=clone, demo_bug="sign", deploy_extra=EXTRA, tests=FAST, say=lambda m: None)
    assert rec["deploy_before"]["a3"]["final_cause"] == "output_sign_inverted"
    assert rec["final_check"]["ok"] and rec["final_check"]["changed"] == ["src/x2c/compiler/x2_pack.py"]
    assert rec["status"] == "fixed_demo" and rec["diff_vs_main"] == ""          # bug + fix = the original code
    assert rec["workspace_removed"] and not Path(rec["workspace"]).exists()
    assert "fix/" not in subprocess.run(["git", "branch"], cwd=clone, capture_output=True, text=True).stdout


def test_a_real_fix_is_committed_and_pushed_to_its_own_branch(clone):
    """No demo commit this time: the bug is committed on main of the clone, as a real one would be. The sign bug: on
    the public DeepGate stand-in the offset bug is rounded away inside every layer and only the replay sees it, where
    A3 does not run (docs/agents.md, known limits)."""
    f, good, bad = fa.DEMO_BUGS["sign"]
    p = clone / f
    p.write_text(p.read_text().replace(good, bad))
    subprocess.run(["git", "commit", "-qam", "a real bug"], cwd=clone, check=True)
    rec = fa.fix("deepgate", fa.MockFixLLM(), root=clone, deploy_extra=EXTRA, tests=FAST, say=lambda m: None)
    assert rec["status"] == "fixed_pushed", rec.get("final_check")
    branches = subprocess.run(["git", "ls-remote", "--heads", "origin"], cwd=clone, capture_output=True, text=True).stdout
    assert rec["branch"] in branches                                            # pushed to the remote
    main = subprocess.run(["git", "show", "HEAD:" + f], cwd=clone, capture_output=True, text=True).stdout
    assert bad in main                                                          # main itself is untouched
    log = subprocess.run(["git", "log", "-1", "--format=%B", rec["branch"]], cwd=clone, capture_output=True, text=True).stdout
    assert log.startswith("fix(output_sign_inverted)") and "review before merging" in log


def test_the_agent_cannot_change_tests_golden_or_checkers(clone):
    llm = Scripted([("edit_file", {"path": "tests/test_x2_pack.py", "old": "import", "new": "import"}),
                    ("edit_file", {"path": "src/x2c/compiler/int8_net.py", "old": "def golden", "new": "def golden"}),
                    ("read_file", {"path": "../outside.txt"}),
                    ("read_file", {"path": "BMsemi_Model/catalog.json"}),
                    ("run_check", {})])
    rec = fa.fix("deepgate", llm, root=clone, demo_bug="sign", deploy_extra=EXTRA, tests=FAST, say=lambda m: None)
    errs = [r[1].get("error", "") for r in llm.results]
    assert "you may edit only" in errs[0] and "you may edit only" in errs[1]
    assert "'..'" in errs[2] and "you may read only" in errs[3]
    assert rec["status"] == "not_fixed" and rec["final_check"]["why"] == "nothing was changed"


def test_a_change_outside_the_allowed_files_is_rejected(clone):
    wt = fa.make_workspace(clone, "fix/guard-test")
    try:
        (wt / "tests" / "test_x2_pack.py").write_text("# weakened\n")
        v = fa.verify(wt, "deepgate", EXTRA, FAST)
        assert not v["ok"] and v["guard"]["outside_allowed"] == ["tests/test_x2_pack.py"]
    finally:
        fa.remove_workspace(clone, wt, "fix/guard-test", keep_branch=False)


def test_an_exact_deploy_needs_no_fix(clone):
    rec = fa.fix("deepgate", fa.MockFixLLM(), root=clone, deploy_extra=EXTRA, tests=FAST, say=lambda m: None)
    assert rec["status"] == "nothing_to_fix" and rec["workspace_removed"]
