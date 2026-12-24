"""Tests: the commands (deploy, run, repair, fix agent, pipeline, media) and the x2c CLI itself (routing, help)."""
import importlib
import importlib.util
import json
import numpy as np
import pytest
import shutil
import subprocess
import x2c.agents.repair as B
import x2c.agents.repair as fa
import x2c.commands.deploy as D
import x2c.commands.deploy as P
import x2c.commands.deploy as R
import x2c.commands.pipeline as P__pipeline
import x2c.verification.debug as dd
from pathlib import Path
from x2c import cli
from x2c import media
from x2c.agents.llm import Action
from x2c.compiler import int8_net as N
from x2c.compiler.partition import has_chip
from x2c.compiler.partition import load_hardware
# ====================================================================================================
# test_deploy_debug.py: G23: A3 inside x2c deploy. A bug is injected into the X2 path of the DeepGate stand-in (no BMsemi_Model needed);
@pytest.fixture(scope="module")


def setup():
    hw = load_hardware()
    if not has_chip(hw):
        pytest.skip("hardware_config.json is the old 0.1 file")
    net, x, _ = D.build("deepgate", None, True)
    return net, x, N.golden(net, x), D.x2_4bit(hw, {})


def buggy(good, layer, kind):
    def mm(L, P):
        y = np.asarray(good(L, P), dtype=np.int64)
        if L.name != layer:
            return y
        return {"sign": -y, "offset": y + 7, "scale": 2 * y}[kind]
    return mm


@pytest.mark.parametrize("kind,cause", [("sign", "output_sign_inverted"), ("offset", "constant_offset"),
                                        ("scale", "output_scaled")])
def test_a3_names_an_x2_bug_in_the_deploy(setup, tmp_path, monkeypatch, kind, cause):
    monkeypatch.chdir(tmp_path)
    net, x, gold, good = setup
    layer = net.steps[2].name
    mm = buggy(good, layer, kind)
    t, rows = N.run(net, x, mm, gold)
    d = dd.diagnose(net, gold, t, rows, mm)
    assert d["facts"]["first_failing_step"] == layer and d["facts"]["acc_equal"] is False
    assert "hidden_earlier" not in d["facts"]                       # only this layer is broken
    assert d["final_cause"] == cause and d["known_fix"]


def test_an_exact_run_needs_no_a3(setup, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    net, x, gold, good = setup
    t, rows = N.run(net, x, good, gold)
    assert dd.diagnose(net, gold, t, rows, good) is None


def test_the_error_is_isolated_to_the_first_failing_step(setup, tmp_path, monkeypatch):
    """A bug in layer 2 makes every later step wrong too; A3 is pointed at layer 2, re-run on its golden input."""
    monkeypatch.chdir(tmp_path)
    net, x, gold, good = setup
    layer = net.steps[2].name
    t, rows = N.run(net, x, buggy(good, layer, "offset"), gold)
    rep = dd.build_report(net, gold, t, rows, buggy(good, layer, "offset"))
    assert rep["facts"]["first_failing_step"] == layer and len(rep["facts"]["failing_steps"]) > 1


def test_deploy_prints_a3_when_a_step_is_not_exact(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    real = D.x2_4bit

    def broken(hw4, programs):
        good = real(hw4, programs)
        return lambda L, P: -np.asarray(good(L, P), dtype=np.int64)
    monkeypatch.setattr(D, "x2_4bit", broken)
    rc = D.main_deploy(["--workload", "deepgate", "--out", str(tmp_path / "bundle")])
    out = capsys.readouterr().out
    assert rc == 1 and "ROOT CAUSE: output_sign_inverted" in out and "DEPLOYMENT FAILED" in out


def test_an_error_hidden_by_requantisation_is_traced_to_its_first_layer(setup, tmp_path, monkeypatch):
    """+7 on every X2 sum: early layers round it away (output still exact), a later one shows it. A3 is pointed at
    the FIRST layer whose X2 sums are wrong, and the report says the error was hidden."""
    monkeypatch.chdir(tmp_path)
    net, x, gold, good = setup
    mm = lambda L, P: np.asarray(good(L, P), dtype=np.int64) + 7
    t, rows = N.run(net, x, mm, gold)
    rep = dd.build_report(net, gold, t, rows, mm)
    assert rep is not None
    first_layer = next(s.name for s in net.steps if isinstance(s, N.Layer))
    assert rep["facts"]["first_failing_step"] == first_layer
    first_wrong_output = next(r["step"] for r in rows if not r["exact"])
    assert ("hidden_earlier" in rep["facts"]) == (first_wrong_output != first_layer)


# ====================================================================================================
# test_run.py: x2c run: a deployed model on any input, the bytes made per input at run time, from the bundle's files alone.
# ====================================================================================================
MNIST = ["--workload", "mnist"]


@pytest.fixture(scope="module")
def bundle(tmp_path_factory):
    d = tmp_path_factory.mktemp("bundle")
    assert D.main_deploy([*MNIST, "--out", str(d)]) == 0
    assert P.main_package([*MNIST, "--out", str(d / "chip_program")]) == 0
    return d


def test_the_test_input_reproduces_every_expected_tensor(bundle):
    x = np.load(bundle / "expected.npz")["input"]
    r = R.run(bundle, x)
    assert R.check(bundle, x, r, True).startswith("expected.npz")
    assert all(row["exact"] for row in r["rows"]) and r["totals"]["bytes"] > 0


def test_a_new_input_matches_the_independent_replay(bundle):
    test_x = np.load(bundle / "expected.npz")["input"]
    x = np.random.default_rng(3).integers(test_x.min(), test_x.max() + 1, size=test_x.shape)
    r = R.run(bundle, x)
    assert "replay" in R.check(bundle, x, r, False)
    assert all(row["exact"] for row in r["rows"])
    y_test = R.run(bundle, test_x)["tensors"][r["output"]]
    assert not np.array_equal(r["tensors"][r["output"]], y_test)                 # a different input, a different answer


def test_a_wrong_engine_is_caught(bundle, monkeypatch):
    real = R.PythonEngine.run
    monkeypatch.setattr(R.PythonEngine, "run", lambda self, tag, ops: [v + (tag == "edge") for v in real(self, tag, ops)])
    x = np.load(bundle / "expected.npz")["input"]
    r = R.run(bundle, x)
    R.check(bundle, x, r, True)
    assert not all(row["exact"] for row in r["rows"])


def test_the_weight_sums_are_measured_on_the_engine(bundle, monkeypatch):
    seen = []
    real = R.PythonEngine.run
    monkeypatch.setattr(R.PythonEngine, "run", lambda self, tag, ops: (seen.append(tag), real(self, tag, ops))[1])
    R.run(bundle, np.load(bundle / "expected.npz")["input"])
    assert seen == ["edge", "edge__weight_sums"]


def test_without_a_package_it_says_what_to_run(tmp_path, bundle):
    import shutil
    shutil.copy(bundle / "host_program.json", tmp_path / "host_program.json")
    with pytest.raises(FileNotFoundError, match="x2c package"):
        R.run(tmp_path, np.zeros((1, 28, 28)))


def test_main_rejects_an_input_of_the_wrong_shape(bundle, tmp_path):
    np.save(tmp_path / "x.npy", np.zeros((3, 3)))
    with pytest.raises(SystemExit, match="shape"):
        R.main_run([str(bundle), "--input", str(tmp_path / "x.npy")])
    assert R.main_run([str(bundle), "--random", "1"]) == 0
    assert (bundle / "run" / "run_report.json").is_file() and (bundle / "run" / "output.npy").is_file()


# ====================================================================================================
# test_bundle_repair.py: Self-repair of deployed bundles (agents/repair.py, x2c run --repair N): mechanical causes are fixed by
# ====================================================================================================
@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("b") / "m"
    assert D.main_deploy([*MNIST, "--out", str(d)]) == 0
    assert P.main_package([*MNIST, "--out", str(d / "chip_program")]) == 0
    return d


@pytest.fixture
def bundle__bundle_repair(made, tmp_path):
    d = tmp_path / "m"
    shutil.copytree(made, d)
    for f in ("report.json", "chip_program/manifest.json"):                     # the recorded --out points at the copy
        j = json.loads((d / f).read_text())
        for k in ("deploy_args", "package_args"):
            if k in j:
                j[k] = [str(d / "chip_program") if v == str(made / "chip_program") else str(d) if v == str(made) else v
                        for v in j[k]]
        (d / f).write_text(json.dumps(j))
    return d


def test_the_bundle_records_how_it_was_made(made):
    deploy, package = B.recorded(made)
    assert deploy[:3] == ["deploy", "--workload", "mnist"]
    assert package[0] == "package" and "--workload" in package
    assert json.loads((made / "report.json").read_text())["bundle_format"] == D.BUNDLE_FORMAT


def test_missing_cells_are_repaired_with_x2c_package(bundle__bundle_repair):
    (bundle__bundle_repair / "chip_program" / "cells.npz").unlink()
    assert B.diagnose(bundle__bundle_repair, FileNotFoundError("cells.npz"))["final_cause"] == "package_missing"
    assert R.main_run([str(bundle__bundle_repair), "--random", "2"]) == 0
    rep = json.loads((bundle__bundle_repair / "run" / "run_report.json").read_text())
    assert rep["ok"] and rep["repair"]["status"] == "repaired" and rep["repair"]["attempts"][0]["cause"] == "package_missing"


def test_a_missing_bundle_file_is_repaired_by_deploying_again(bundle__bundle_repair):
    (bundle__bundle_repair / "host_program.json").unlink()
    assert R.main_run([str(bundle__bundle_repair), "--random", "2"]) == 0
    assert (bundle__bundle_repair / "host_program.json").is_file()


def test_repair_off_changes_nothing(bundle__bundle_repair):
    (bundle__bundle_repair / "host_program.json").unlink()
    assert R.main_run([str(bundle__bundle_repair), "--random", "2", "--repair", "0"]) == 1
    assert not (bundle__bundle_repair / "host_program.json").is_file()


def test_wrong_numbers_are_never_repaired_automatically(bundle__bundle_repair, monkeypatch):
    real = R.PythonEngine.run
    monkeypatch.setattr(R.PythonEngine, "run", lambda self, tag, ops: [v + 1 for v in real(self, tag, ops)])
    assert R.main_run([str(bundle__bundle_repair), "--random", "2"]) == 1
    rep = json.loads((bundle__bundle_repair / "run" / "run_report.json").read_text())
    d = B.diagnose(bundle__bundle_repair, None, rep)
    assert d["final_cause"] == "numbers_wrong" and "x2c fix" in d["known_fix"] and "first step" in d["evidence"]


def test_a_missing_tool_stops_with_the_command(bundle__bundle_repair):
    d = B.diagnose(bundle__bundle_repair, RuntimeError("images need Pillow: run the command as  uv run --with pillow x2c ..."))
    assert d["final_cause"] == "tool_missing" and "--with pillow" in d["known_fix"]
    plan = B.plan_for(d["final_cause"], None, {"fix": d["known_fix"]})
    assert not plan.auto


def test_tflite_bundle_causes(tmp_path):
    model = tmp_path / "m.tflite"
    model.write_bytes(b"model v1")
    man = {"kind": "tflite_int8", "deploy_args": ["deploy", "--tflite", str(model)],
           "model": {"path": str(model), "sha256": "0" * 64}}
    (tmp_path / "manifest.json").write_text(json.dumps(man))
    d = B.diagnose(tmp_path, ValueError(f"{model} changed since the deploy (SHA-256 differs): deploy it again"))
    assert d["final_cause"] == "model_file_changed" and "--tflite" in d["known_fix"]
    model.unlink()
    assert B.diagnose(tmp_path, FileNotFoundError("model"))["final_cause"] == "model_file_missing"


def test_an_old_bundle_without_recorded_arguments_asks_for_a_new_deploy(bundle__bundle_repair):
    rep = json.loads((bundle__bundle_repair / "report.json").read_text())
    del rep["deploy_args"]
    (bundle__bundle_repair / "report.json").write_text(json.dumps(rep))
    shutil.rmtree(bundle__bundle_repair / "chip_program")
    d = B.diagnose(bundle__bundle_repair, FileNotFoundError("cells.npz"))
    assert d["final_cause"] == "bundle_format_old"
    assert R.main_run([str(bundle__bundle_repair), "--random", "2"]) == 1                          # stops: nothing is guessed


def test_package_arguments_are_derived_from_the_deploy_when_not_recorded(bundle__bundle_repair):
    m = json.loads((bundle__bundle_repair / "chip_program" / "manifest.json").read_text())
    del m["package_args"]
    (bundle__bundle_repair / "chip_program" / "manifest.json").write_text(json.dumps(m))
    _, package = B.recorded(bundle__bundle_repair)
    assert package == ["package", "--workload", "mnist"]


def test_a_complete_bundle_without_error_or_report_is_unknown(bundle__bundle_repair):
    d = B.diagnose(bundle__bundle_repair)
    assert d["final_cause"] == "unknown" and d["evidence"] == "no error, no report"
    assert B.diagnose(bundle__bundle_repair, None, {"ok": True})["final_cause"] == "unknown"


def test_either_wording_of_a_changed_model_file_is_recognised(tmp_path):
    model = tmp_path / "m.tflite"
    model.write_bytes(b"v2")
    (tmp_path / "manifest.json").write_text(json.dumps({"kind": "tflite_int8", "deploy_args": ["deploy", "--tflite", "m"],
                                                        "model": {"path": str(model)}}))
    for msg in ("SHA-256 differs", "changed since the deploy"):
        assert B.diagnose(tmp_path, ValueError(msg))["final_cause"] == "model_file_changed", msg
    for f in ("cells.npz", "expected.npz"):                                      # a complete bundle: then the numbers
        (tmp_path / f).write_bytes(b"")
    d = B.diagnose(tmp_path, None, {"ok": False, "steps": []})
    assert d["final_cause"] == "numbers_wrong" and "eval yolo-int8" in d["known_fix"]


def test_the_fix_names_the_workload(bundle__bundle_repair):
    d = B.diagnose(bundle__bundle_repair, None, {"ok": False, "steps": [{"step": "edge", "exact": False}]})
    assert "x2c fix --workload mnist" in d["known_fix"] and d["evidence"] == "first step not exact: edge"


def test_the_repair_status_and_messages(bundle__bundle_repair, capsys):
    rc, rec = B.repair_run(bundle__bundle_repair, lambda: (0, {"ok": True}), 2, say=print)
    assert rc == 0 and rec["status"] == "not_needed"
    rc, rec = B.repair_run(bundle__bundle_repair, lambda: (_ for _ in ()).throw(OSError("disk gone")), 0, say=print)
    assert rc == 1 and rec["status"] == "off" and "failed: OSError: disk gone" in capsys.readouterr().out
    (bundle__bundle_repair / "chip_program" / "cells.npz").unlink()
    B.act(B.plan_for("package_missing"), bundle__bundle_repair, None)
    line = capsys.readouterr().out
    assert "x2c package --workload mnist" in line and "->  CHIP PROGRAM VERIFIED" in line


def test_a_single_repair_is_enough_when_allowed_one(bundle__bundle_repair):
    (bundle__bundle_repair / "chip_program" / "cells.npz").unlink()
    assert R.main_run([str(bundle__bundle_repair), "--random", "2", "--repair", "1"]) == 0
    assert json.loads((bundle__bundle_repair / "run" / "run_report.json").read_text())["repair"]["status"] == "repaired"


# ====================================================================================================
# test_fix_agent.py: G24: the fix agent. Runs on a throw-away clone of this repository (never on the real one), with the DeepGate
# ====================================================================================================
ROOT = Path(__file__).resolve().parents[1]
EXTRA = ()                                                              # the real DeepGate (BMsemi_Model)
FAST = ("tests/test_x2.py::recombine",)


@pytest.fixture
def clone(tmp_path):
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("needs git and a git checkout")
    if not (ROOT / "BMsemi_Model" / "catalog.json").exists():
        pytest.skip("needs the BMsemi_Model clone (the fix agent deploys a BMsemi model)")
    dst = tmp_path / "repo"
    # --no-hardlinks: the project may sit on another drive than /tmp (WSL: /mnt/e), where git cannot hard-link
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(ROOT), str(dst)], check=True)
    # the code ON DISK, committed or not
    files = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           capture_output=True, text=True, check=True).stdout.split("\0")
    for rel in filter(None, files):
        if (ROOT / rel).is_file():
            (dst / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / rel, dst / rel)
    for rel in subprocess.run(["git", "ls-files", "-z"], cwd=dst, capture_output=True, text=True, check=True).stdout.split("\0"):
        if rel and not (ROOT / rel).is_file():                          # deleted on disk: deleted here too
            (dst / rel).unlink(missing_ok=True)
    if (ROOT / "BMsemi_Model").exists():                                 # the team's repository: linked, never copied
        (dst / "BMsemi_Model").symlink_to((ROOT / "BMsemi_Model").resolve())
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
    assert rec["final_check"]["ok"] and rec["final_check"]["changed"] == ["src/x2c/compiler/x2.py"]
    assert rec["status"] == "fixed_demo" and rec["diff_vs_main"] == ""          # bug + fix = the original code
    assert rec["workspace_removed"] and not Path(rec["workspace"]).exists()
    assert "fix/" not in subprocess.run(["git", "branch"], cwd=clone, capture_output=True, text=True).stdout


def test_a_real_fix_is_committed_and_pushed_to_its_own_branch(clone):
    """No demo commit this time: the bug is committed on main of the clone, as a real one would be (the sign bug)."""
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


# ====================================================================================================
# test_pipeline.py: x2c pipeline: the stage order, one summary report, partial runs labelled as partial, failures counted.
# ====================================================================================================
def test_pipeline_engine_is_the_1bit_design_and_run_compares_1bit_with_4bit():
    import x2c.commands.pipeline as P
    assert P.ENGINE_DESIGN == "x2_engine2"
    assert all("x2_engine2_4bit" not in f for f in P.STAGE_FILES["engine"])
    title = next(s[1] for s in P.STAGES if s[0] == "run")
    assert "1-bit" in title and "4-bit" in title


def test_stage_order_is_the_pipeline_order():
    assert [k for k, *_ in P__pipeline.STAGES] == ["environment", "operators", "formal", "engine", "x2-model", "x2-backends", "engine-sim",
                                          "deploy", "replay", "package", "fabric", "run", "status", "tests"]


def _fake(monkeypatch, tmp_path, results):
    monkeypatch.setattr(P__pipeline, "OUT", tmp_path)
    monkeypatch.setattr(P__pipeline, "ROOT", tmp_path.parent)
    monkeypatch.setattr(P__pipeline.platform, "system", lambda: "Linux")
    stages = [(k, t, w, (lambda ok: (lambda ctx: (ok, {"k": 1}, "fine" if ok else "broken")))(results.get(k, True)))
              for k, t, w, _ in P__pipeline.STAGES]
    monkeypatch.setattr(P__pipeline, "STAGES", stages)


def test_all_pass_gives_one_report(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {})
    assert P__pipeline.main([]) == 0
    ev = json.loads((tmp_path / "report.json").read_text())
    assert ev["verdict"] == "PASS" and ev["stages_passed"] == "13/13" and ev["not_proven"]
    md = (tmp_path / "REPORT.md").read_text()
    assert md.startswith("# Pipeline report: PASS (13/13 stages)") and "What this does NOT prove" in md
    assert "## Tools used" in md
    rec = json.loads((tmp_path / "build.json").read_text())
    assert rec["schema"] == "x2c-build/1" and rec["verdict"] == "PASS" and rec["first_failing_stage"] is None
    assert len(rec["stages"]) == 14 and {t["tool"] for t in rec["tools"]} >= {"yosys", "iverilog", "FABulous"}


def test_a_failing_stage_fails_the_pipeline_but_the_rest_still_runs(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {"formal": False})
    assert P__pipeline.main([]) == 1
    ev = json.loads((tmp_path / "report.json").read_text())
    assert ev["verdict"] == "FAIL" and ev["stages_passed"] == "12/13"
    assert [s["status"] for s in ev["stages"]][:13] == ["ran"] * 13
    assert json.loads((tmp_path / "build.json").read_text())["first_failing_stage"] == "formal"


def test_partial_runs_are_labelled(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {})
    assert P__pipeline.main(["--only", "deploy,replay"]) == 0
    assert json.loads((tmp_path / "report.json").read_text())["verdict"].startswith("PARTIAL")
    with pytest.raises(SystemExit):
        P__pipeline.main(["--only", "nonsense"])


def test_windows_is_sent_to_ubuntu(monkeypatch, capsys):
    monkeypatch.setattr(P__pipeline.platform, "system", lambda: "Windows")
    assert P__pipeline.main([]) == 2 and "Ubuntu terminal" in capsys.readouterr().out


def test_a_failed_environment_stops_the_run(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {"environment": False})
    assert P__pipeline.main([]) == 1
    ev = json.loads((tmp_path / "report.json").read_text())
    assert ev["verdict"] == "FAIL" and ev["stages"][0]["status"] == "ran"
    assert all(s["status"].startswith("not run") for s in ev["stages"][1:11])


def test_the_package_stage_reads_each_manifest(monkeypatch, tmp_path):
    """st_package runs x2c package per workload and passes only if every manifest says ok."""
    calls = []
    monkeypatch.setattr(P__pipeline, "_run", lambda name, cmd, log: (calls.append(cmd), log.write_text("ok\n"), (0, 0.1))[-1])
    man = {"ok": True, "engine": {"bitstream": None},
           "layers": [{"counts": {"bytes": 8}, "python": {"reads_match_model": True, "rebuild_equals_numpy": True},
                       "rtl": {"reads_match": True}}]}
    monkeypatch.setattr(P__pipeline, "_json", lambda p: dict(man))
    ok, facts, summary = P__pipeline.st_package({"log": tmp_path / "09_package.log"})
    assert ok and len(calls) == 3 and all("package" in c for c in calls)
    assert facts["mnist"]["rtl_exact"] == "1/1" and "VERIFIED" in summary
    man["ok"] = False
    assert P__pipeline.st_package({"log": tmp_path / "09_package.log"})[0] is False


def test_the_run_stage_uses_a_new_input(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(P__pipeline, "_run", lambda name, cmd, log: (calls.append(cmd), log.write_text("ok\n"), (0, 0.1))[-1])
    monkeypatch.setattr(P__pipeline, "_json", lambda p: {"ok": True, "engine": "python", "steps": [{"exact": True}], "totals": {"bytes": 4}})
    ok, facts, summary = P__pipeline.st_run({"log": tmp_path / "10_run.log"})
    assert ok and len(calls) == 3 and all("--random" in c for c in calls) and "new random input" in summary
    assert [c[c.index("--engine") + 1] for c in calls] == [P__pipeline.RUN_ENGINE[wl] for wl in P__pipeline.WORKLOADS]


def _fake_model_run(monkeypatch, tmp_path, run_ok=True):
    calls = []
    monkeypatch.setattr(P__pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(P__pipeline, "OUT", tmp_path / "pipeline")
    monkeypatch.setattr(P__pipeline, "_run", lambda name, cmd, log: (calls.append(cmd), log.write_text("ok\n"), (0, 0.1))[-1])
    reports = {"deploy/mnist/report.json": {"ok": True, "x2_layers": 1, "checks": {}},
               "deploy/mnist/chip_program/manifest.json": {"ok": True},
               "deploy/mnist/run/run_report.json": {"ok": run_ok, "input": "random", "steps": [{"exact": run_ok}]}}
    monkeypatch.setattr(P__pipeline, "_json", lambda p: reports.get(p))
    return calls


def test_model_mode_runs_deploy_package_and_run_and_writes_its_own_report(monkeypatch, tmp_path):
    calls = _fake_model_run(monkeypatch, tmp_path)
    stages_before = P__pipeline.STAGES
    assert P__pipeline.main(["--model", "mnist"]) == 0
    assert [c[3] for c in calls] == ["deploy", "package", "run"] and "--random" in calls[2]
    ev = json.loads((tmp_path / "pipeline" / "mnist" / "report.json").read_text())
    assert ev["verdict"] == "PASS" and ev["stages_passed"] == "3/3"
    assert P__pipeline.STAGES is stages_before and P__pipeline.OUT == tmp_path / "pipeline"          # the full pipeline is left as it was


def test_model_mode_stops_at_the_first_failing_stage(monkeypatch, tmp_path):
    _fake_model_run(monkeypatch, tmp_path, run_ok=False)
    assert P__pipeline.main(["--model", "mnist"]) == 1
    ev = json.loads((tmp_path / "pipeline" / "mnist" / "report.json").read_text())
    assert ev["verdict"] == "FAIL" and ev["stages"][-1]["key"] == "model-run" and not ev["stages"][-1]["ok"]


def test_model_mode_rejects_an_unknown_model(monkeypatch, tmp_path):
    _fake_model_run(monkeypatch, tmp_path)
    assert P__pipeline.main(["--model", "no_such_model"]) == 1
    ev = json.loads((tmp_path / "pipeline" / "no_such_model" / "report.json").read_text())
    assert "not found" in ev["stages"][0]["summary"] and ev["stages"][1]["status"].startswith("not run")


def test_model_mode_passes_the_picture_to_the_run(monkeypatch, tmp_path):
    pytest.importorskip("PIL")
    calls = _fake_model_run(monkeypatch, tmp_path)
    P__pipeline.main(["--model", "mnist", "--image", "photo.png"])
    assert calls[-1][-2:] == ["--image", "photo.png"]


# ====================================================================================================
# test_media.py: Real files in and out (src/x2c/media.py): letterboxing and mapping boxes back, the INT8 YOLO input, decoding the
# ====================================================================================================
try:
    import PIL as PIL
except ImportError:
    PIL = None
_mark_media_0 = pytest.mark.skipif(PIL is None, reason='PIL is not installed')


@_mark_media_0
def test_letterbox_keeps_the_aspect_ratio_and_boxes_map_back():
    img = np.zeros((600, 800, 3), dtype=np.uint8)
    img[150:450, 200:600] = 255                                                  # a white box in the original
    boxed, (r, px, py) = media.letterbox(img, 640)
    assert boxed.shape == (640, 640, 3) and r == 0.8 and (px, py) == (0, 80)
    assert boxed[0, 0, 0] == 114 and boxed[320, 320, 0] == 255                   # grey padding, the box inside
    ys, xs = np.nonzero(boxed[:, :, 0] == 255)
    frame_box = np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]) / 640.0
    # an output row that says "that box, score 0.9, class 5" decodes back to the original pixels
    scale, zp = 0.04, -128                                                       # class 5 must fit in INT8 too
    q = np.round(np.r_[frame_box, 0.88, 5] / scale + zp).astype(np.int8)
    dets = media.yolo_detections(q[None, None], scale, zp, (r, px, py))
    assert dets[0]["name"] == "bus" and dets[0]["score"] == 0.88
    assert np.allclose(dets[0]["box"], [200, 150, 600, 450], atol=0.04 * 640 / r)   # within one output step


@_mark_media_0
def test_low_scores_are_dropped_and_the_order_is_by_score():
    rows = np.array([[0, 0, .5, .5, .3, 0], [0, 0, .5, .5, .9, 2], [0, 0, .5, .5, .1, 1]])
    q = np.round(rows / 0.01 - 128).astype(np.int8)[None]
    dets = media.yolo_detections(q, 0.01, -128, (1.0, 0, 0))
    assert [d["name"] for d in dets] == ["car", "person"]


@_mark_media_0
def test_yolo_input_is_pixel_minus_128():
    img = np.array([[[0, 128, 255]]], dtype=np.uint8)
    assert media.yolo_input(img).tolist() == [[[[-128, 0, 127]]]]


@_mark_media_0
def test_mnist_input_is_binary_28x28():
    img = np.zeros((56, 56, 3), dtype=np.uint8)
    img[10:40, 10:40] = 255
    x = media.mnist_input(img)
    assert x.shape == (1, 28, 28) and set(np.unique(x)) <= {0, 1} and x.sum() > 100


@_mark_media_0
def test_pictures_are_written(tmp_path):
    media.save_gray(np.arange(28 * 28).reshape(28, 28), tmp_path / "m.png")
    im = PIL.Image.open(tmp_path / "m.png")
    assert im.size == (280, 280)                                                 # small maps enlarged
    img = np.zeros((100, 120, 3), dtype=np.uint8)
    media.draw_detections(img, [{"name": "bus", "score": 0.9, "box": [10, 20, 60, 80]}], tmp_path / "r.png")
    assert PIL.Image.open(tmp_path / "r.png").size == (120, 100)
    media.save_json([{"a": 1}], tmp_path / "d.json")
    assert json.loads((tmp_path / "d.json").read_text()) == [{"a": 1}]


@_mark_media_0
def test_bmsemi_channel_text_files_load_as_one_image(tmp_path):
    for c, v in zip("RGB", (10, 20, 30)):
        (tmp_path / f"bus_{c}_channel_4x4.txt").write_text("\n".join(" ".join([str(v)] * 4) for _ in range(4)))
    img = media.load_image(tmp_path / "bus_G_channel_4x4.txt")
    assert img.shape == (4, 4, 3) and img[0, 0].tolist() == [10, 20, 30]


# ---------------------------------------------------------------- exact values (mutation testing found these gaps)
@_mark_media_0
def test_an_image_whose_name_looks_like_a_channel_file_but_is_a_png(tmp_path):
    p = tmp_path / "bus_R_channel.png"
    PIL.Image.fromarray(np.full((4, 5, 3), 9, np.uint8)).save(p)
    assert media.load_image(p).shape == (4, 5, 3)


@_mark_media_0
@pytest.mark.parametrize("h,w,r,px,py,nw,nh", [(200, 300, 640 / 300, 0, 106, 640, 427),
                                               (300, 100, 640 / 300, 213, 0, 213, 640),
                                               (640, 640, 1.0, 0, 0, 640, 640)])
def test_letterbox_scale_and_padding_exactly(h, w, r, px, py, nw, nh):
    img = np.full((h, w, 3), 200, np.uint8)
    out, (r2, px2, py2) = media.letterbox(img, 640)
    assert (r2, px2, py2) == (r, px, py)
    inside = out[:, :, 0] == 200
    ys, xs = np.nonzero(inside)
    assert (xs.min(), ys.min(), xs.max() + 1 - xs.min(), ys.max() + 1 - ys.min()) == (px, py, nw, nh)
    assert inside.sum() == nw * nh and (out[~inside] == 114).all()


@_mark_media_0
def test_mnist_threshold_is_inclusive():
    assert media.mnist_input(np.full((28, 28), 128, np.uint8)).sum() == 28 * 28
    assert media.mnist_input(np.full((28, 28), 127, np.uint8)).sum() == 0
    assert media.mnist_input(np.full((28, 28), 200, np.uint8), threshold=201).sum() == 0


@_mark_media_0
def test_detection_decoding_exact_numbers():
    zp, scale = -100, 0.01
    rows = np.array([[10, 20, 30, 40, 25, 1], [0, 0, 100, 100, 24, 7], [50, 60, 70, 80, 90, 2]]) / 100
    rows[:, 5] *= 100                                                 # the class column is a plain number
    q = (np.round(rows / scale) + zp).astype(np.int8)[None]
    dets = media.yolo_detections(q, scale, zp, (0.5, 10, 20), frame=100, conf=0.25)
    assert [d["score"] for d in dets] == [0.9, 0.25]                    # a score of exactly conf is kept
    assert dets[0] == {"class": 2, "name": "car", "score": 0.9, "box": [80.0, 80.0, 120.0, 120.0]}
    assert dets[1] == {"class": 1, "name": "bicycle", "score": 0.25, "box": [0.0, 0.0, 40.0, 40.0]}
    past = media.yolo_detections(np.array([[[0, 0, 0, 0, 1, 80]]], np.int8), 1.0, 0, (1.0, 0, 0), conf=0.5)
    assert past[0]["name"] == "80"                                    # past the last COCO class: the number
    one = media.yolo_detections(np.array([[[0, 0, 0, 0, 1, 79]]], np.int8), 1.0, 0, (1.0, 0, 0), conf=0.5)
    assert one[0]["name"] == "toothbrush" and one[0]["score"] == 1.0  # the last COCO class
    neg = media.yolo_detections(np.array([[[0, 0, 0, 0, 1, -1]]], np.int8), 1.0, 0, (1.0, 0, 0), conf=0.5)
    assert neg[0]["name"] == "-1"


@_mark_media_0
def test_box_outline_width_and_colour(tmp_path):
    img = np.zeros((300, 900, 3), np.uint8)
    p = media.draw_detections(img, [{"name": "car", "score": 0.5, "box": [100, 100, 400, 250]}], tmp_path / "r.png")
    a = np.asarray(PIL.Image.open(p).convert("RGB"))
    orange, black = [255, 64, 0], [0, 0, 0]
    w = 900 // 300                                                    # 3 pixels wide on a 900-wide picture
    for x in range(100, 100 + w):
        assert a[180, x].tolist() == orange
    assert a[180, 100 + w].tolist() == black and a[180, 99].tolist() == black
    for y in range(250 - w + 1, 251):
        assert a[y, 250].tolist() == orange
    assert a[251, 250].tolist() == black and a[250 - w, 250].tolist() == black
    assert a[200, 250].tolist() == black                              # not filled
    tw = 6 * len("car 0.50") + 6                                      # the label: 14 high above the box, tw wide
    assert a[86, 100].tolist() == orange and a[99, 100 + tw].tolist() == orange
    assert a[86, 101 + tw].tolist() == black and a[85, 100].tolist() == black
    light = np.nonzero((a[80:100, :, 1] > 100) & (a[80:100, :, 2] > 100))   # the near-white text
    assert light[1].min() == 103 and light[0].min() + 80 >= 87 and light[1].max() < 100 + tw
    small = media.draw_detections(np.zeros((50, 60, 3), np.uint8), [], tmp_path / "s.png")
    assert np.asarray(PIL.Image.open(small)).sum() == 0


@_mark_media_0
def test_save_gray_scaling_and_enlarging(tmp_path):
    a = np.asarray(PIL.Image.open(media.save_gray(np.array([[-5, 0, 5.0]]), tmp_path / "a.png", min_size=3)))
    assert a.tolist() == [[0, 127, 255]]
    c = np.asarray(PIL.Image.open(media.save_gray(np.full((2, 2), 7.0), tmp_path / "c.png", min_size=2)))
    assert c.tolist() == [[0, 0], [0, 0]]
    big = PIL.Image.open(media.save_gray(np.eye(10, 20), tmp_path / "b.png", min_size=280))
    assert big.size == (280, 140)                                     # 20 wide -> k = 14
    e = np.asarray(big)
    assert e[0, :14].tolist() == [255] * 14 and e[0, 14] == 0 and e[13, 0] == 255 and e[14, 0] == 0
    assert PIL.Image.open(media.save_gray(np.eye(10, 20), tmp_path / "d.png", min_size=20)).size == (20, 10)
    assert PIL.Image.open(media.save_gray(np.eye(10, 20), tmp_path / "e.png", min_size=21)).size == (40, 20)


@_mark_media_0
def test_save_json_layout(tmp_path):
    p = media.save_json({"a": [1, 2]}, tmp_path / "o.json")
    assert p.read_text(encoding="utf-8") == '{\n "a": [\n  1,\n  2\n ]\n}'


@_mark_media_0
def test_scores_keep_3_digits_and_boxes_1():
    q = np.array([[[10, 20, 31, 47, 100, 2]]], np.int8)
    d = media.yolo_detections(q, 0.001234, 0, (0.3, 0, 0), frame=100, conf=0.1)[0]
    assert d["score"] == 0.123                                       # 0.1234 -> 3 digits
    assert d["box"] == [4.1, 8.2, 12.8, 19.3]                          # 1.234 / 0.3 = 4.113 -> 4.1, ...


@_mark_media_0
@pytest.mark.parametrize("width,w", [(400, 2), (897, 2), (900, 3), (1500, 5)])
def test_outline_width_follows_the_picture_width(tmp_path, width, w):
    img = np.zeros((200, width, 3), np.uint8)
    p = media.draw_detections(img, [{"name": "car", "score": 0.5, "box": [100, 100, 300, 190]}], tmp_path / "w.png")
    a = np.asarray(PIL.Image.open(p).convert("RGB"))
    row = (a[150, 90:130] == [255, 64, 0]).all(axis=1)
    assert row.sum() == w and row[10:10 + w].all()


@_mark_media_0
def test_a_flat_map_is_saved_black_without_dividing_by_zero(tmp_path):
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p = media.save_gray(np.full((3, 3), -4.0), tmp_path / "f.png", min_size=3)
    assert np.asarray(PIL.Image.open(p)).tolist() == [[0] * 3] * 3


@_mark_media_0
def test_a_box_at_the_top_keeps_its_label_inside_the_picture(tmp_path):
    img = np.zeros((100, 300, 3), np.uint8)
    p = media.draw_detections(img, [{"name": "dog", "score": 0.7, "box": [20, 5, 250, 90]}], tmp_path / "t.png")
    a = np.asarray(PIL.Image.open(p).convert("RGB"))
    tw = 6 * len("dog 0.70") + 6
    col = (a[:, 20 + tw - 1] == [255, 64, 0]).all(axis=1)             # inside the label, inside the box's width
    assert col[0:15].all() and not col[15]                            # the label: rows 0..14 (pushed down to fit)


# ---------------------------------------------------------------- audio out
def _read_wav(p):
    import wave
    with wave.open(str(p), "rb") as w:
        frames = np.frombuffer(w.readframes(w.getnframes()), "<i2")
        return w.getframerate(), w.getnchannels(), w.getsampwidth(), frames.reshape(-1, w.getnchannels())


@_mark_media_0
def test_wav_from_an_int8_output_uses_its_scale_and_zero_point(tmp_path):
    q = np.array([[-128, -3, 5, 13, 127]], np.int8)                       # (1, N): mono
    p = media.save_wav(q, tmp_path / "a.wav", rate=22050, scale=0.125, zero_point=5)
    rate, ch, width, f = _read_wav(p)
    assert (rate, ch, width) == (22050, 1, 2)
    want = np.round(np.clip((q[0].astype(float) - 5) * 0.125, -1, 1) * 32767)
    assert f[:, 0].tolist() == want.tolist() == [-32767, -32767, 0, 32767, 32767]


@_mark_media_0
def test_wav_from_floats_ints_and_channels(tmp_path):
    _, _, _, f = _read_wav(media.save_wav(np.array([0.5, -0.25, 2.0, -3.0]), tmp_path / "f.wav"))
    assert f[:, 0].tolist() == [16384, -8192, 32767, -32767]              # clipped to -1..1
    _, _, _, f = _read_wav(media.save_wav(np.array([100, -400, 200]), tmp_path / "i.wav"))
    assert f[:, 0].tolist() == [8192, -32767, 16384]                       # divided by the peak, 400
    _, _, _, f = _read_wav(media.save_wav(np.zeros(4, np.int32), tmp_path / "z.wav"))
    assert f[:, 0].tolist() == [0, 0, 0, 0]
    rate, ch, _, f = _read_wav(media.save_wav(np.array([[[0.0, 1.0], [0.5, -0.5]]]), tmp_path / "s.wav", rate=8000))
    assert (rate, ch, f.tolist()) == (8000, 2, [[0, 32767], [16384, -16384]])


@_mark_media_0
@pytest.mark.parametrize("shape", [(2, 3, 4), (1, 10, 9), (0,), (4, 0)])
def test_wav_refuses_outputs_that_are_not_audio(tmp_path, shape):
    with pytest.raises(ValueError, match="not audio-shaped"):
        media.save_wav(np.zeros(shape), tmp_path / "x.wav")
    assert not (tmp_path / "x.wav").exists()


@_mark_media_0
def test_run_writes_a_wav_or_says_why_not(tmp_path):
    import x2c.commands.deploy as R
    p = R.wav_output(np.array([[1, -2, 3]], np.int8), tmp_path, 16000, {"scale": [0.25], "zero_point": [0]})
    assert _read_wav(p)[3][:, 0].tolist() == [8192, -16384, 24575]
    with pytest.raises(SystemExit, match="--wav: the output is not audio-shaped"):
        R.wav_output(np.zeros((1, 28, 28)), tmp_path, 16000)


@_mark_media_0
def test_wav_lengths_and_channel_limits(tmp_path):
    clip = np.sin(np.arange(1000) / 7.0)                                  # a real clip: 1000 samples, mono
    rate, ch, _, f = _read_wav(media.save_wav(clip[None], tmp_path / "c.wav"))
    assert (ch, len(f)) == (1, 1000) and f[:, 0].tolist() == np.round(clip * 32767).astype(int).tolist()
    _, ch, _, f = _read_wav(media.save_wav(np.array([0.5]), tmp_path / "one.wav"))
    assert (ch, f.tolist()) == (1, [[16384]])                              # a single sample is still a WAV
    _, ch, _, f = _read_wav(media.save_wav(np.zeros((300, 8)), tmp_path / "eight.wav"))
    assert (ch, len(f)) == (8, 300)                                        # 8 channels: the most allowed


def test_the_fix_agent_commits_without_a_git_identity(tmp_path, monkeypatch):
    """A fresh CI machine has no git user.name/email: the fix agent's own commits still work."""
    if shutil.which("git") is None:
        pytest.skip("needs git")
    home = tmp_path / "home"
    home.mkdir()
    for k in ("HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(k, str(home))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    repo = tmp_path / "r"
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    (repo / "a.txt").write_text("x")
    fa._git(["add", "a.txt"], repo)
    fa._git(["commit", "-qm", "first"], repo)
    assert fa._git(["log", "-1", "--format=%an"], repo) == "x2c fix agent"


# ====================================================================================================
# test_cli.py: x2c CLI: every command maps to a module that exists, arguments pass through, Linux-only commands refuse elsewhere.
# ====================================================================================================
def test_every_command_points_at_an_existing_module():
    missing = []
    for n, (m, _, _) in cli.COMMANDS.items():
        if m.startswith("@"):
            continue
        mod, _, func = m.partition(":")
        if importlib.util.find_spec(f"x2c.{mod}") is None or func and not hasattr(importlib.import_module(f"x2c.{mod}"), func):
            missing.append(f"{n} -> {m}")
    assert not missing, missing


def test_recheck_only_uses_known_commands():
    assert all(name in cli.COMMANDS for name, _ in cli.RECHECK)


def test_list_and_unknown(capsys):
    assert cli.main([]) == 0
    out = capsys.readouterr().out
    assert "deploy" in out and "sim engine2" in out and "[Linux]" in out
    assert cli.main(["no-such-command"]) == 2
    assert cli.main(["sim", "no-such-part"]) == 2


def test_group_alone_lists_that_group(capsys):
    assert cli.main(["sim"]) == 0
    out = capsys.readouterr().out
    assert "sim engine2" in out and "\n  deploy " not in out


def test_linux_only_commands_refuse_elsewhere(monkeypatch, capsys):
    monkeypatch.setattr(cli, "on_linux", lambda: False)
    assert cli.main(["build", "--example", "x2_engine2_4bit"]) == 2
    assert "Ubuntu terminal" in capsys.readouterr().out


@pytest.mark.parametrize("argv, target, rest", [
    (["deploy", "--workload", "mnist"], "x2c.commands.deploy:main_deploy", ["--workload", "mnist"]),
    (["sim", "engine2", "--sim"], "x2c.commands.sim:main_engine2", ["--sim"]),
    (["chip", "costs"], "x2c.chip.fabric:main_costs", []),
])
def test_arguments_pass_through(monkeypatch, argv, target, rest):
    seen = {}
    monkeypatch.setattr(cli, "on_linux", lambda: True)
    mod, _, func = target.partition(":")
    if func:
        def fake():
            seen["argv"] = list(cli.sys.argv)
            return 0
        monkeypatch.setattr(importlib.import_module(mod), func, fake)
    else:
        def fake_run_module(name, run_name):
            seen["module"], seen["argv"] = name, list(cli.sys.argv)
            raise SystemExit(0)
        monkeypatch.setattr(cli.runpy, "run_module", fake_run_module)
    assert cli.main(argv) == 0
    assert seen["argv"][1:] == rest and (func or seen["module"] == mod)


def test_exit_codes(monkeypatch):
    monkeypatch.setattr(cli, "on_linux", lambda: True)
    import x2c.commands.deploy as D
    for code, want in ((None, 0), (0, 0), (3, 3), ("message", 1)):
        def fake(code=code):
            raise SystemExit(code)
        monkeypatch.setattr(D, "main_replay", fake)
        assert cli.main(["replay", "deploy/mnist"]) == want
    monkeypatch.setattr(D, "main_replay", lambda: 3)          # a returned code counts too
    assert cli.main(["replay", "deploy/mnist"]) == 3


# ====================================================================================================
# test_cli_help.py: Every x2c command shows its help and stops (exit 0): a command
# ====================================================================================================
COMMANDS = [n for g in cli.GROUPS.values() for n, (m, _, _) in g.items() if m != "@test"]
# runpy warns when a module that other tests already imported is run again in the same process; a real `x2c`
# command is a fresh process, so the warning says nothing about the commands
_mark_cli_help_0 = pytest.mark.filterwarnings("ignore:.*found in sys.modules after import of package:RuntimeWarning")


@_mark_cli_help_0
@pytest.mark.parametrize("name", COMMANDS)
def test_help_works_everywhere(name, capsys, monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert cli.run(name, ["--help"]) == 0
    out = capsys.readouterr()
    assert len(out.out + out.err) > 30, name


def test_every_python_m_target_in_the_code_exists():
    """Job scripts and subprocesses run `python -m x2c.<module>`: each must exist and be runnable as a script."""
    import re
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "src" / "x2c"
    targets = {m for p in src.rglob("*.py") for m in re.findall(r"-m (x2c(?:\.\w+)+)", p.read_text())}
    assert targets
    for t in sorted(targets):
        spec = importlib.util.find_spec(t)
        assert spec is not None, t
        assert t == "x2c.cli" or '__name__ == "__main__"' in Path(spec.origin).read_text(), t


def test_collect_results_summarises_only_what_exists(tmp_path, monkeypatch):
    """tools/collect_results.py: files grouped by area, summary.md/json, mandatory outputs reported missing, nothing invented."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import collect_results as C
    monkeypatch.setattr(C, "ROOT", tmp_path)
    (tmp_path / "deploy/mnist/run").mkdir(parents=True)
    (tmp_path / "deploy/mnist/report.json").write_text(json.dumps({"ok": True, "x2_layers": 1}))
    (tmp_path / "deploy/mnist/run/run_report.json").write_text(json.dumps({"ok": True, "input": "digit"}))
    (tmp_path / "deploy/mnist/run/edge_map.png").write_bytes(b"png")
    (tmp_path / "reports/formal").mkdir(parents=True)
    (tmp_path / "reports/formal/report.json").write_text(json.dumps({"ok": True, "rows": [{"check": "a", "ok": True}]}))
    (tmp_path / "reports/agents").mkdir(parents=True)
    (tmp_path / "reports/agents/summary.json").write_text("[1, 2]")          # a list, not a dict: must not break anything
    summary = tmp_path / "step_summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert C.main(["--run", "pipeline", "--out", "results"]) == 0
    s = json.loads((tmp_path / "results/summary.json").read_text())
    assert s["models"]["mnist"]["deployed_ok"] and s["models"]["mnist"]["pictures"] == ["edge_map.png"]
    assert "deploy/deepgate/report.json" in s["missing_mandatory"] and "reports/formal/report.json" not in s["missing_mandatory"]
    assert s["formal"]["passed"] == 1 and s["files"]["models"] == 3 and s["pipeline"] is None and s["tests"] is None
    assert (tmp_path / "results/models/deploy/mnist/run/edge_map.png").is_file()
    md = (tmp_path / "results/summary.md").read_text()
    assert md == summary.read_text() and "FP4LLM" in md and "yolo" not in s["models"]


def test_an_agent_that_did_not_finish_is_shown_as_failed(tmp_path, monkeypatch):
    """GitHub run #33: A2 crashed (score None) and the summary showed a green tick with "None/None"."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import collect_results as C
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    (tmp_path / "reports/agents").mkdir(parents=True)
    rows = [{"agent": "A1", "task": "t1", "result": "ok", "score": [1, 1], "cost_usd": 0.01},
            {"agent": "A2", "task": "t2", "result": "FAILED (exit code 1)", "score": None, "cost_usd": None}]
    (tmp_path / "reports/agents/summary.json").write_text(json.dumps({"model": "qwen/qwen3-coder", "llm": "openrouter", "rows": rows}))
    assert C.main(["--run", "proof", "--out", "results"]) == 0
    md = (tmp_path / "results/summary.md").read_text()
    assert "None/None" not in md and "| A2 | t2 | ❌ did not finish |" in md
    assert "did not finish: A2" in md and "| **Agents A1–A4** | ❌ |" in md


def test_one_deploy_command_routes_every_kind_of_model(tmp_path):
    """x2c deploy MODEL: team names, a .tflite, convertible files; pickled PyTorch and unknown files refused."""
    import pytest
    import x2c.commands.deploy as D
    from x2c import paths
    assert D.resolve_model("deepgate", ["--sim"]) == ("workload", ["--workload", "deepgate", "--sim"])
    route, args = D.resolve_model("yolo26n", [])
    assert route == "tflite" and args[1] == str(paths.BMSEMI / D.TEAM_TFLITE["yolo26n"]) and args[2:] == ["--name", "yolo26n"]
    assert D.resolve_model("tcam", ["--query", "0x1"]) == ("tcam", ["--query", "0x1"])
    assert D.resolve_model("m.tflite", ["--random", "2"]) == ("tflite", ["--tflite", "m.tflite", "--random", "2"])
    assert D.resolve_model(str(tmp_path / "m.onnx"), ["--calib", "x.npy"])[0] == "convert"
    (tmp_path / "sm").mkdir()
    (tmp_path / "sm" / "saved_model.pb").write_bytes(b"")
    assert D.resolve_model(str(tmp_path / "sm"), [])[0] == "convert"
    for bad, why in (("model.pt", "run any code"), ("weights.pth", "run any code"), ("notes.txt", "not a model")):
        with pytest.raises(SystemExit, match=why):
            D.resolve_model(bad, [])


def test_the_pipeline_converts_first_and_tcam_has_its_own_stage():
    from x2c.commands import pipeline as P
    keys = lambda m: [k for k, *_ in P.model_stages(m)]
    assert keys("model.keras") == ["model-env", "model-convert", "model-deploy", "model-run"]
    assert keys("m.tflite") == keys("deepgate") == ["model-env", "model-deploy", "model-run"]
    assert keys("tcam") == ["model-env", "model-deploy"]
    assert P._model_name("a/b/net.onnx") == "net" and P._model_name("yolo26n") == "yolo26n"


def test_the_pipeline_with_agents_adds_the_operators_and_passes_the_model_on(monkeypatch):
    """x2c pipeline --model M --llm L (the e2e workflow): A2 writes the operators first (chain --regen-rtl, A3 repair),
    then deploy gets A1's and A3's model; without --llm nothing changes."""
    from x2c.commands import pipeline as P
    keys = lambda m, l: [k for k, *_ in P.model_stages(m, l)]
    assert keys("deepgate", "none") == ["model-env", "model-deploy", "model-run"]
    assert keys("deepgate", "openrouter") == ["model-env", "model-operators", "model-deploy", "model-run"]
    assert keys("tcam", "mock") == ["model-env", "model-deploy"]
    calls = []
    monkeypatch.setattr(P, "_run", lambda key, cmd, log: (calls.append(cmd), (0, 1.0))[1])
    monkeypatch.setattr(P, "_json", lambda path: {"results": [{"op": "relu8", "verdict": "PASS"}]} if "chain" in path else {})
    ok, facts, summary = P.st_model_operators({"llm": "openrouter", "log": Path("x.log")})
    assert ok and "--regen-rtl" in calls[0] and calls[0][calls[0].index("--llm") + 1] == "openrouter"
    assert calls[0][calls[0].index("--a3-llm") + 1] == "openrouter"
    P.st_model_deploy({"model": "deepgate", "name": "deepgate", "llm": "mock", "log": Path("x.log")})
    assert calls[-2][calls[-2].index("--llm") + 1] == "mock" and "--a3-llm" in calls[-2]
    P.st_model_deploy({"model": "deepgate", "name": "deepgate", "log": Path("x.log")})
    assert "--llm" not in calls[-1] and "--llm" not in calls[-2]


def test_the_model_workflow_runs_the_flow():
    """3 · Run a model, task = flow -> x2c flow (run e2e): the model + its mapping file on the crossbars; the chip files
    by choice, repairs and A4 always on; no planted bug; the logs reach the download; paid agents share the paid group."""
    wfs = _workflows()
    w = wfs["model"]
    run = w["jobs"]["run"]["with"]["run"]
    assert "inputs.task == 'flow' && 'e2e'" in run and "inputs.task == 'deploy' && 'model'" in run
    assert "'llm-paid'" in w["concurrency"]["group"] and wfs["agents"]["concurrency"]["group"] == "llm-paid"
    ins = w[True]["workflow_dispatch"]["inputs"]
    assert ins["task"]["options"] == ["flow", "mapped", "compare", "deploy", "coverage"]
    assert not {"plant_bug", "demo_bug", "suggest", "repair", "calib", "resize"} & set(ins)
    opts = w["jobs"]["run"]["with"]["flow_opts"]
    assert "--repair 2" in opts and "--a4" in opts and "--hardware" in opts and ins["chip_files"]["default"] is True
    assert "--plant-bug" not in opts and "--demo-bug" not in opts
    paid = [o for o in ins["agents"]["options"] if o.startswith("openrouter")]          # every paid choice says so and shares the paid group
    assert paid == ["openrouter", "openrouter + improve circuits"] and ins["agents"]["default"] == "mock" and "PAID" in ins["agents"]["description"]
    assert f"inputs.agents == '{paid[1]}' && '--team'" in opts and "startsWith(inputs.agents, 'openrouter') && 'openrouter'" in w["jobs"]["run"]["with"]["llm"]
    steps = wfs["_run"]["jobs"]["run"]["steps"]
    step = next(s for s in steps if s.get("name", "").startswith("Flow:"))
    assert step["if"] == "env.RUN == 'e2e'" and "x2c flow" in step["run"] and '"${OPTS[@]}"' in step["run"]
    names = [s.get("name", "") for s in steps]
    assert names.index("Flow logs into the download and the run page") < names.index("Upload results")
    assert "e2e" in next(s for s in steps if s.get("name", "").startswith("FABulous"))["if"]


def test_workflows_offer_only_the_choices_they_need():
    """Five buttons, numbered in the order to use them; every choice says what it does; few choices each."""
    wfs = {k: v for k, v in _workflows().items() if k != "_run"}
    assert set(wfs) == {"quick", "full", "model", "agents", "llm_benchmark"}
    assert sorted(w["name"][0] for w in wfs.values()) == ["1", "2", "3", "4", "5"]
    limits = {"quick": 0, "full": 2, "model": 8, "agents": 2, "llm_benchmark": 7}
    for k, w in wfs.items():
        ins = (w[True].get("workflow_dispatch") or {}).get("inputs") or {}
        assert len(ins) <= limits[k], (k, sorted(ins))
        assert all(v.get("description") for v in ins.values()), k


def test_bmsemi_pin_writes_only_a_full_commit_id(tmp_path, monkeypatch):
    import json
    import pytest
    from x2c import paths
    import x2c.commands.doctor as Dr
    spec = tmp_path / "external_repos.json"
    spec.write_text(json.dumps({"BMsemi_Model": {"remote": "https://example.invalid/r.git", "commit": "a" * 40}}))
    monkeypatch.setattr(paths, "EXTERNAL_REPOS", spec)
    monkeypatch.setattr(Dr, "bmsemi_commits", lambda: {"pinned": "a" * 40, "clone": None, "latest": "b" * 40, "remote": ""})
    assert Dr.main_bmsemi(["pin", "latest"]) == 0
    assert json.loads(spec.read_text())["BMsemi_Model"]["commit"] == "b" * 40
    assert Dr.main_bmsemi(["pin", "c" * 40]) == 0 and json.loads(spec.read_text())["BMsemi_Model"]["commit"] == "c" * 40
    with pytest.raises(SystemExit, match="40-character"):
        Dr.main_bmsemi(["pin", "abc"])


def test_convert_calibration_inputs_and_what_it_accepts(tmp_path):
    import numpy as np
    import pytest
    from x2c.commands import convert as C
    assert C.convertible(tmp_path / "m.onnx") and C.convertible(tmp_path / "m.keras") and not C.convertible(tmp_path / "m.tflite")
    x, src = C.calibration([1, 4, 4, 3], None, "-1,1", 5)
    assert x.shape == (5, 4, 4, 3) and x.min() >= -1 and x.max() <= 1 and src == "random"
    np.save(tmp_path / "c.npy", np.zeros((7, 4, 4, 3), np.float32))
    assert C.calibration([1, 4, 4, 3], str(tmp_path / "c.npy"), "0,1", 3)[0].shape == (3, 4, 4, 3)
    with pytest.raises(SystemExit, match="shape"):
        C.calibration([1, 8, 8, 3], str(tmp_path / "c.npy"), "0,1", 3)


def test_convert_a_keras_model_and_deploy_it(tmp_path):
    """Needs TensorFlow (not an x2c dependency): skipped without it."""
    import json
    import pytest
    tf = pytest.importorskip("tensorflow")
    pytest.importorskip("ai_edge_litert")
    from x2c.commands import convert as C
    import x2c.commands.deploy as D
    L = tf.keras.layers
    x = tf.keras.Input((12, 12, 3))
    y = L.Dense(4)(L.GlobalAveragePooling2D()(L.Conv2D(4, 3, activation="relu")(x)))
    tf.keras.Model(x, y).save(tmp_path / "m.keras")
    out, rep = C.convert(tmp_path / "m.keras", tmp_path / "out" / "m_int8.tflite", say=lambda s: None)
    assert rep["ok"] and rep["int8"] and rep["random_calibration"] and rep["check_vs_original"]["samples"] == 16
    again = C.convert(tmp_path / "m.keras", tmp_path / "out" / "m_int8.tflite", say=lambda s: None)[1]
    assert again["fingerprint"] == rep["fingerprint"]                       # unchanged: the saved file is reused
    assert D.main_tflite(["--tflite", str(out), "--out", str(tmp_path / "dep")]) == 0
    assert json.loads((tmp_path / "dep" / "report.json").read_text())["checks"]["chained_exact"]


# ====================================================================================================
# The team's trained MobileNetV2: its checkpoint read without PyTorch (frontend/checkpoint.py) and lowered to INT8.
def _zip_pt(path, pkl, blobs=()):
    import zipfile
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("m/data.pkl", pkl)
        z.writestr("m/byteorder", "little")
        for k, v in blobs:
            z.writestr(f"m/data/{k}", v)


def _torch_like_pickle(tensors):
    """Pickle bytes as torch.save writes a state_dict (OrderedDict, torch._utils._rebuild_tensor_v2, torch.FloatStorage,
    persistent storage ids), made with stand-in torch modules so no PyTorch is needed."""
    import io
    import pickle
    import sys
    import types
    from collections import OrderedDict
    torch, utils = types.ModuleType("torch"), types.ModuleType("torch._utils")

    class FloatStorage:
        pass
    FloatStorage.__module__, FloatStorage.__qualname__ = "torch", "FloatStorage"

    def _rebuild_tensor_v2(*a):
        pass
    _rebuild_tensor_v2.__module__, _rebuild_tensor_v2.__qualname__ = "torch._utils", "_rebuild_tensor_v2"
    torch.FloatStorage, utils._rebuild_tensor_v2, torch._utils = FloatStorage, _rebuild_tensor_v2, utils

    class T:
        def __init__(self, key, shape):
            self.key, self.shape = key, shape

        def __reduce__(self):
            st = tuple(int(np.prod(self.shape[i + 1:])) for i in range(len(self.shape)))
            return _rebuild_tensor_v2, (("storage", self.key), 0, self.shape, st, False, OrderedDict())

    class P(pickle.Pickler):
        def persistent_id(self, obj):
            if isinstance(obj, tuple) and obj and obj[0] == "storage":
                return ("storage", FloatStorage, obj[1], "cpu", 0)
            return None
    saved = {k: sys.modules.get(k) for k in ("torch", "torch._utils")}
    sys.modules.update({"torch": torch, "torch._utils": utils})
    try:
        f = io.BytesIO()
        P(f, protocol=2).dump(OrderedDict((name, T(str(i), shape)) for i, (name, shape) in enumerate(tensors)))
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v
    return f.getvalue()


def test_checkpoint_reader_reads_tensors_and_refuses_code(tmp_path):
    import pickle
    from x2c.frontend.checkpoint import read_state_dict
    w, b = np.arange(6, dtype=np.float32), np.array([0.5, -1.5], dtype=np.float32)
    _zip_pt(tmp_path / "ok.pt", _torch_like_pickle([("layer.weight", (2, 3)), ("layer.bias", (2,))]),
            [("0", w.tobytes()), ("1", b.tobytes())])
    sd = read_state_dict(tmp_path / "ok.pt")
    assert list(sd) == ["layer.weight", "layer.bias"]
    assert np.array_equal(sd["layer.weight"], w.reshape(2, 3)) and np.array_equal(sd["layer.bias"], b)
    # anything else, such as a reference to os.getcwd (or os.system), is refused before it can run
    _zip_pt(tmp_path / "bad.pt", pickle.dumps({"w": __import__("os").getcwd}, protocol=2))
    with pytest.raises(pickle.UnpicklingError, match="refused"):
        read_state_dict(tmp_path / "bad.pt")


def test_team_mobilenet_checkpoint_is_read_right():
    """The team's float model (NumPy) reproduces the team's own logged prediction on its sample digit, and our INT8
    network is exact on the X2 path with the trained weights."""
    from x2c import paths
    from x2c.frontend import bmsemi_models as B2
    if not (paths.BMSEMI / B2.TEAM_CHECKPOINT).exists():
        pytest.skip("BMsemi_Model with the team's checkpoint is not here")
    g = D.load_ir("mobilenetv2")
    net, x, info = B2.mobilenet(g, "team")
    c = info["checkpoint_check"]
    assert info["calibrated"] and info["weights"]["real_layers"] == 17
    assert c["float_matches_team_log"] and c["float_numpy"]["class"] == 5 and c["int8"]["class"] == 5
    assert x.shape == (1, 8, 8) and 0 <= x.min() and x.max() <= 127
    adds = [s for s in net.steps if not isinstance(s, N.Layer) and s[0] == "add"]
    assert len(adds) == 3
    hw = load_hardware()
    if has_chip(hw):
        gold = N.golden(net, x)
        _, rows = N.run(net, x, D.x2_4bit(hw, {}), gold)
        assert all(r["exact"] for r in rows)


def _workflows():
    yaml = pytest.importorskip("yaml")
    d = Path(__file__).resolve().parents[1] / ".github/workflows"
    return {f.stem: yaml.safe_load(f.read_text()) for f in d.glob("*.yml")}


def test_full_workflow_runs_every_part():
    """full.yml, at the same time on separate machines (G102): the pipeline, the demo steps and the model step in that
    order, each even if an earlier one failed (_run.yml with run = full); and the whole test suite in parts. The collector
    expects every part. The agent proof is a separate job with its own results."""
    from tools import collect_results as C
    wfs = _workflows()
    assert wfs["full"]["jobs"]["full"]["with"]["run"] == "full" and "run" not in wfs["full"][True]["workflow_dispatch"]["inputs"]
    steps = [s for s in wfs["_run"]["jobs"]["run"]["steps"] if "full" in str(s.get("if", ""))]
    names = [s["name"] for s in steps]
    # the parts, in this order (setup steps such as the chip tools may come before the pipeline)
    parts = ["Pipeline", "Demo:", "Model (one model"]
    first = [next(i for i, n in enumerate(names) if n.startswith(p)) for p in parts]
    assert first == sorted(first), names
    assert sum(n.startswith("Demo:") for n in names) == 5
    assert all("failure()" in s["if"] for s in steps[first[1]:])          # every part after the pipeline runs after a failure
    assert set(C.MANDATORY["demo"]) <= set(C.MANDATORY["full"]) and C.MANDATORY["tests"] == ["reports/tests/junit.xml"]


def test_full_workflow_s_test_parts_cover_every_test_file_once():
    """A test file that is in no part would silently never run in a full check; one in two parts would run twice."""
    here = Path(__file__).resolve().parent
    wfs = _workflows()
    job = wfs["full"]["jobs"]["tests"]
    parts = job["strategy"]["matrix"]["include"]
    files = [f for p in parts for f in p["files"].split()]
    assert sorted(files) == sorted(f"tests/{f.name}" for f in here.glob("test_*.py"))
    assert len({p["part"] for p in parts}) == len(parts) and job["strategy"]["fail-fast"] is False
    assert job["with"]["run"] == "tests" and job["with"]["chip"] is True and "matrix.files" in job["with"]["files"]
    assert "files" not in wfs["quick"]["jobs"]["run"]["with"]                 # 1 · Quick check: all of them, in one job
    steps = wfs["_run"]["jobs"]["run"]["steps"]
    at = {s.get("name", "").split(" (")[0]: i for i, s in enumerate(steps)}
    for tool in ("OSS CAD Suite", "FABulous"):                                # chip: true installs the chip tools
        assert "|| inputs.chip" in steps[at[tool]]["if"], tool
    old, new = at["Example chip builds of earlier runs"], at["Keep the example chip builds for the next runs"]
    assert old < at["Tests"] < new and "always()" in steps[new]["if"]         # kept even when another test failed
    assert all("env.EXAMPLES == 'true'" in steps[i]["if"] for i in (old, new))
    assert "test_chip.py" in wfs["_run"]["jobs"]["run"]["env"]["EXAMPLES"]    # only one part writes the cache


def test_full_workflow_s_results_come_as_one_download():
    import fnmatch
    jobs = _workflows()["full"]["jobs"]
    d = jobs["download"]
    assert set(d["needs"]) == set(jobs) - {"download"} and "always()" in d["if"]
    w = d["steps"][0]["with"]
    name, pattern = (w[k].replace("${{ github.run_number }}", "7") for k in ("name", "pattern"))
    assert all(fnmatch.fnmatch(x, pattern) for x in ("results-full-7", "results-tests-chip-7", "results-proof-7"))
    assert not fnmatch.fnmatch(name, pattern) and not fnmatch.fnmatch("results-full-17", "results-*-7")
    assert w["separate-directories"] is True                                  # two parts have a summary.md each


def test_planted_bugs_run_only_in_the_proof_run():
    """G84: no normal run (full, demo, pipeline, model, tests) plants a bug or runs the agent benchmark; that is its own
    run, proof (agents.yml, or the separate proof job of full.yml). Real failures are debugged where they happen
    (chain --repair, deploy's A3) and listed in the summary."""
    from tools import collect_results as C
    wfs = _workflows()
    assert wfs["agents"]["jobs"]["run"]["with"]["run"] == "proof"
    assert wfs["full"]["jobs"]["proof"]["with"]["run"] == "proof" and wfs["full"]["jobs"]["proof"]["needs"] == ["full", "tests"]
    assert wfs["full"]["jobs"]["proof"]["concurrency"]["group"] == wfs["agents"]["concurrency"]["group"]   # paid runs never overlap
    assert wfs["model"][True]["workflow_dispatch"]["inputs"]["task"]["options"] == ["flow", "mapped", "compare", "deploy", "coverage"]
    planted = ("--demo-bug", "eval agents", "eval a3", "eval a4")
    for st in wfs["_run"]["jobs"]["run"]["steps"]:
        body = str(st.get("run", ""))
        if any(x in body for x in planted):
            assert str(st.get("if", "")).replace(" ", "").startswith("env.RUN=='proof'"), st["name"]
    assert "reports/fix_report.json" not in C.MANDATORY["full"] + C.MANDATORY["demo"]
    assert "reports/agents/summary.json" not in C.MANDATORY["full"]
    assert {"reports/agents/summary.json", "reports/fix_report.json"} <= set(C.MANDATORY["proof"])


def test_summary_lists_real_failures_and_says_none_when_all_passed(tmp_path, monkeypatch):
    import json
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import collect_results as C
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    C.main(["--run", "pipeline", "--out", "results"])
    md = (tmp_path / "results/summary.md").read_text()
    assert "## Real failures" in md and "no debugging was triggered" in md
    (tmp_path / "reports/a3_inbox").mkdir(parents=True)
    (tmp_path / "reports/a3_inbox/abc.json").write_text(json.dumps(
        {"id": "abc", "source": "deploy deepgate", "a3_suggested": "output_sign_inverted", "rules_alone": "output_sign_inverted"}))
    (tmp_path / "reports/chip_chain_report.json").write_text(json.dumps({"results": [
        {"op": "relu8", "verdict": "PASS"},
        {"op": "max8", "verdict": "FAIL", "diagnosis": {"rule_based_candidates": ["rtl_logic"]}, "repair": {"status": "fixed"}}]}))
    C.main(["--run", "full", "--out", "results"])
    md = (tmp_path / "results/summary.md").read_text()
    assert "| chip chain `max8` | verdict FAIL | rtl_logic | fixed |" in md and "relu8" not in md.split("## Real failures")[1].split("##")[0]
    assert "| deploy deepgate | X2 result differs from the reference | output_sign_inverted | - |" in md
    assert "x2c casebook confirm abc" in md
    C.main(["--run", "proof", "--out", "results"])
    md = (tmp_path / "results/summary.md").read_text()
    assert "## Real failures" not in md and "planted on purpose" in md


# build record: tool probes, file hashes, first failing stage (G67)
# ====================================================================================================

def test_build_record_has_hashes_probes_and_first_failure(tmp_path, monkeypatch):
    import hashlib
    from x2c.commands import pipeline as P
    monkeypatch.setattr(P, "ROOT", tmp_path)
    monkeypatch.setattr(P, "OUT", tmp_path / "reports" / "pipeline")
    (tmp_path / "reports" / "pipeline").mkdir(parents=True)
    art = tmp_path / "a.bin"
    art.write_bytes(b"chip bytes")
    log = tmp_path / "reports" / "pipeline" / "02_b.log"
    log.write_text("boom\n")
    monkeypatch.setattr(P, "STAGE_FILES", {"a": ["a.bin", "missing.json"], "b": []})
    rows = [{"key": "a", "title": "A", "who": "x", "log": "", "status": "ran", "ok": True, "summary": "fine",
             "seconds": 1.0, "files": P.stage_files("a", 0)},
            {"key": "b", "title": "B", "who": "y", "log": "reports/pipeline/02_b.log", "status": "ran", "ok": False,
             "summary": "configured fabric NOT exact", "seconds": 2.0, "files": []}]
    monkeypatch.setattr(P, "probe_tools", lambda: [{"tool": "yosys", "command": "yosys -V", "exit_code": None,
                                                     "version": "MISSING"}])
    rec = P.build_record(rows, "FAIL", 3.0, "x2c pipeline")
    saved = json.loads((tmp_path / "reports" / "pipeline" / "build.json").read_text())
    assert saved == json.loads(json.dumps(rec, default=str))
    a = saved["stages"][0]
    assert a["artifacts"][0]["sha256"] == hashlib.sha256(b"chip bytes").hexdigest()
    assert a["expected_but_missing"] == ["missing.json"]
    assert saved["first_failing_stage"] == "b" and saved["stages"][1]["first_error"] == "configured fabric NOT exact"
    assert saved["stages"][1]["log_sha256"] == hashlib.sha256(b"boom\n").hexdigest()
    assert saved["tools"][0]["version"] == "MISSING"             # a missing tool is recorded, never a pass


def test_probe_tools_reports_missing_tool(monkeypatch):
    from x2c.commands import pipeline as P
    monkeypatch.setattr(P, "TOOL_PROBES", [("nothere", ["x2c-no-such-tool-xyz", "--version"])])
    rows = P.probe_tools()
    assert rows[0]["tool"] == "nothere" and rows[0]["exit_code"] is None and rows[0]["version"] == "MISSING"


def test_pipeline_has_the_configured_fabric_stage():
    from x2c.commands import pipeline as P
    keys = [k for k, *_ in P.STAGES]
    assert keys.index("fabric") == keys.index("package") + 1
    assert not any("configured fabric (the chip's tile RTL" in n for n in P.NOT_PROVEN)


def test_summary_separates_what_the_compiler_gets_from_the_models_own_score(tmp_path, monkeypatch):
    """Run #44's rows: A3 model 11/12 but the system (checked) 12/12; the practice FIFO 2/3. The compiler got
    everything right, so the agents pass; the model's own numbers are still shown."""
    import json
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import collect_results as C
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    (tmp_path / "reports/agents").mkdir(parents=True)
    rows = [{"agent": "A1", "task": "t1", "result": "ok", "score": [1, 1], "gate": [1, 1], "cost_usd": 0.01},
            {"agent": "A2", "task": "t2", "result": "ok", "score": [4, 4], "gate": [4, 4], "cost_usd": 0.01},
            {"agent": "A2B", "task": "bench", "result": "2/3", "score": [2, 3], "gate": None, "benchmark_only": True},
            {"agent": "A3", "task": "t3", "result": "system 12/12", "score": [11, 12], "gate": [12, 12]},
            {"agent": "A4", "task": "t4", "result": "13/13", "score": [13, 13], "gate": [13, 13]}]
    (tmp_path / "reports/agents/summary.json").write_text(json.dumps({"model": "q", "llm": "openrouter", "rows": rows}))
    assert C.main(["--run", "proof", "--out", "results"]) == 0
    md = (tmp_path / "results/summary.md").read_text()
    assert "| **Agents A1–A4** | ✅ | 30/30 results the compiler uses" in md
    assert "model's own answers 31/33" in md and "practice designs (A2B) 2/3" in md
    assert "| A3 | t3 | ✅ 12/12 | 11/12 |" in md and "| A2B | bench | 🟡 practice | 2/3 |" in md
    rows[3]["gate"] = [11, 12]                      # the system itself wrong: still a failure
    (tmp_path / "reports/agents/summary.json").write_text(json.dumps({"model": "q", "llm": "openrouter", "rows": rows}))
    C.main(["--run", "proof", "--out", "results"])
    assert "| **Agents A1–A4** | ❌ |" in (tmp_path / "results/summary.md").read_text()


def test_operators_stage_passes_when_every_operator_that_fits_passes(tmp_path, monkeypatch):
    """GitHub run #50: all 4 operators PASSED (max8 joined in G82) but the stage still expected exactly 3 and failed."""
    import json as _j
    from x2c.commands import pipeline as P
    from x2c.verification.chain import wrappable_ops
    ops = wrappable_ops()[0]
    assert "max8" in ops and len(ops) == 4
    monkeypatch.setattr(P, "ROOT", tmp_path)
    (tmp_path / "reports").mkdir()
    rep = {"results": [{"op": o, "verdict": "PASS"} for o in ops]}
    (tmp_path / "reports/chip_chain_report.json").write_text(_j.dumps(rep))
    monkeypatch.setattr(P, "_run", lambda name, cmd, log: (0, 1.0))
    ok, facts, summary = P.st_operators({"log": tmp_path / "op.log"})
    assert ok, summary
    rep["results"] = rep["results"][:3]                                     # one operator missing: not a pass
    (tmp_path / "reports/chip_chain_report.json").write_text(_j.dumps(rep))
    assert not P.st_operators({"log": tmp_path / "op.log"})[0]


def test_proof_run_writes_a_bug_by_bug_log(tmp_path, monkeypatch):
    """G86: run = proof writes PROOF.md: for each planted bug what was planted, what A3 and A4 did, and the fix agent's
    plant -> diagnose -> repair -> check, with the diff. Parts that did not run are said to be missing."""
    import json as _j
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import collect_results as C
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    C.main(["--run", "proof", "--out", "results"])
    md = (tmp_path / "results/PROOF.md").read_text()
    assert md.count("Not run") == 3 and "per-bug rows" in md
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports/fix_report.json").write_text(_j.dumps({
        "workload": "deepgate", "demo_bug": "sign", "branch": "fix/x", "status": "fixed_demo",
        "deploy_before": {"verified": False, "a3": {"facts": {"first_failing_step": "fc0", "failing_steps": ["fc0"]},
                                                    "final_cause": "output_sign_inverted", "rule_based_baseline": ["output_sign_inverted"]}},
        "edits": [{"path": "src/x2c/compiler/x2.py", "old": "a * -s", "new": "a * s"}],
        "final_check": {"ok": True, "why": "deploy VERIFIED and the X2-path tests pass"}}))
    (tmp_path / "reports/eval_a3_answers.json").write_text(_j.dumps([
        {"bug": "sign_flip", "planted": "every output has the wrong sign (y = -y)", "truth": "output_sign_inverted",
         "rules_alone": "output_sign_inverted", "llm_cause": "output_sign_inverted", "system_cause": "output_sign_inverted"},
        {"bug": "HOLDOUT_zero_last_row", "planted": "the last output row is all zeros", "truth": "unknown",
         "rules_alone": "unknown", "llm_cause": "constant_offset", "system_cause": "constant_offset"}]))
    (tmp_path / "reports/eval_a4_summary.json").write_text(_j.dumps({"rows": [
        {"bug": "EXT_rows_beyond_16_lost", "family": "extended", "planted": "weight rows after the 16th are never programmed",
         "fixed_suite_failed": [0, 25], "generated_failed": [1, 10], "caught_by_generated": ["gen_03_full_tile_k"]}]}))
    C.main(["--run", "proof", "--out", "results"])
    md = (tmp_path / "results/PROOF.md").read_text()
    assert "```diff\n- a * -s\n+ a * s\n```" in md and "`fixed_demo`" in md and "`output_sign_inverted`" in md
    assert "| `sign_flip` | every output has the wrong sign (y = -y) |" in md and md.count("✅") >= 2 and "❌" in md
    assert "| 0/25 | 1/10 | ✅ A4 only | `gen_03_full_tile_k` |" in md
    assert "PROOF.md" in (tmp_path / "results/summary.md").read_text()
    C.main(["--run", "full", "--out", "results2"])
    assert not (tmp_path / "results2/PROOF.md").exists()


def test_every_planted_bug_has_a_plain_description():
    import x2c.verification.x2_checks as f
    from x2c.commands import agents as ag
    labels = ["sign_flip", "off_by_one", "doubled", "transposed_output", "transposed_weights", "mapper_drop_last_fold",
              "mapper_drop_last_output_channel", "UNSEEN_clipped_output", "UNSEEN_stale_accumulator",
              "HOLDOUT_swap_first_two_columns", "HOLDOUT_int8_wraparound", "HOLDOUT_zero_last_row",
              "LATENT_wrap16", "LATENT_long_k", "LATENT_int8_min_clamp"] + [l for l, _ in f.EXTENDED]
    assert all(f.planted(l) != "(no description)" for l in labels), [l for l in labels if f.planted(l) == "(no description)"]


def test_full_with_every_model_does_not_deploy_yolo_or_mnist_twice():
    """G94: in full with model = all, the Model step deploys and runs YOLO26n and MNIST on the same pictures, so the
    demo steps for them are skipped there (they still run in demo, and in full with one chosen model)."""
    steps = {s.get("name", ""): s for s in _workflows()["_run"]["jobs"]["run"]["steps"]}
    for name in ("Demo: YOLO26n deployed from the team's .tflite", "Demo: YOLO26n on a photo (the team's bus.jpg)",
                 "Demo: MNIST on the team's sample digit"):
        cond = steps[name]["if"].replace(" ", "")
        assert "env.RUN=='demo'" in cond and "env.MODEL_CHOICE!='all'" in cond and "failure()" in cond, name
    tcam = steps["Demo: TCAM search on the two X2 blocks (the team's bus.jpg)"]["if"]
    assert "MODEL_CHOICE" not in tcam                       # TCAM's demo uses --sim, unlike the Model step: it stays
