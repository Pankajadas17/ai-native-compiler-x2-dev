"""Tests: cli (2 former files: test_cli.py, test_cli_help.py)."""
import importlib
import importlib.util
import pytest
from x2c import cli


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
