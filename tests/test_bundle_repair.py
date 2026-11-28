"""Self-repair of deployed bundles (agents/bundle_repair.py, x2c run --repair N): mechanical causes are fixed by
re-running the command that makes the bundle, with the arguments the bundle recorded; everything else stops with the
exact next step, and nothing that judges a result is touched."""
import json
import shutil

import pytest

from x2c.agents import bundle_repair as B
from x2c.commands import deploy as D
from x2c.commands import package as P
from x2c.commands import run as R

MNIST = ["--workload", "mnist", "--ir", "tests/fixtures/ir_public/edge5x5.json", "--synthetic"]


@pytest.fixture(scope="module")
def made(tmp_path_factory):
    d = tmp_path_factory.mktemp("b") / "m"
    assert D.main([*MNIST, "--out", str(d)]) == 0
    assert P.main([*MNIST, "--out", str(d / "chip_program")]) == 0
    return d


@pytest.fixture
def bundle(made, tmp_path):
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
    assert deploy[:2] == ["deploy", "--workload"] and "--synthetic" in deploy
    assert package[0] == "package" and "--workload" in package
    assert json.loads((made / "report.json").read_text())["bundle_format"] == D.BUNDLE_FORMAT


def test_missing_cells_are_repaired_with_x2c_package(bundle):
    (bundle / "chip_program" / "cells.npz").unlink()
    assert B.diagnose(bundle, FileNotFoundError("cells.npz"))["final_cause"] == "package_missing"
    assert R.main([str(bundle), "--random", "2"]) == 0
    rep = json.loads((bundle / "run" / "run_report.json").read_text())
    assert rep["ok"] and rep["repair"]["status"] == "repaired" and rep["repair"]["attempts"][0]["cause"] == "package_missing"


def test_a_missing_bundle_file_is_repaired_by_deploying_again(bundle):
    (bundle / "host_program.json").unlink()
    assert R.main([str(bundle), "--random", "2"]) == 0
    assert (bundle / "host_program.json").is_file()


def test_repair_off_changes_nothing(bundle):
    (bundle / "host_program.json").unlink()
    assert R.main([str(bundle), "--random", "2", "--repair", "0"]) == 1
    assert not (bundle / "host_program.json").is_file()


def test_wrong_numbers_are_never_repaired_automatically(bundle, monkeypatch):
    real = R.PythonEngine.run
    monkeypatch.setattr(R.PythonEngine, "run", lambda self, tag, ops: [v + 1 for v in real(self, tag, ops)])
    assert R.main([str(bundle), "--random", "2"]) == 1
    rep = json.loads((bundle / "run" / "run_report.json").read_text())
    d = B.diagnose(bundle, None, rep)
    assert d["final_cause"] == "numbers_wrong" and "x2c fix" in d["known_fix"] and "first step" in d["evidence"]


def test_a_missing_tool_stops_with_the_command(bundle):
    d = B.diagnose(bundle, RuntimeError("images need Pillow: run the command as  uv run --with pillow x2c ..."))
    assert d["final_cause"] == "tool_missing" and "--with pillow" in d["known_fix"]
    plan = B.R.plan_for(d["final_cause"], None, {"fix": d["known_fix"]})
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


def test_an_old_bundle_without_recorded_arguments_asks_for_a_new_deploy(bundle):
    rep = json.loads((bundle / "report.json").read_text())
    del rep["deploy_args"]
    (bundle / "report.json").write_text(json.dumps(rep))
    shutil.rmtree(bundle / "chip_program")
    d = B.diagnose(bundle, FileNotFoundError("cells.npz"))
    assert d["final_cause"] == "bundle_format_old"
    assert R.main([str(bundle), "--random", "2"]) == 1                          # stops: nothing is guessed


def test_package_arguments_are_derived_from_the_deploy_when_not_recorded(bundle):
    m = json.loads((bundle / "chip_program" / "manifest.json").read_text())
    del m["package_args"]
    (bundle / "chip_program" / "manifest.json").write_text(json.dumps(m))
    _, package = B.recorded(bundle)
    assert package == ["package", "--workload", "mnist", "--ir", "tests/fixtures/ir_public/edge5x5.json", "--synthetic"]


def test_a_complete_bundle_without_error_or_report_is_unknown(bundle):
    d = B.diagnose(bundle)
    assert d["final_cause"] == "unknown" and d["evidence"] == "no error, no report"
    assert B.diagnose(bundle, None, {"ok": True})["final_cause"] == "unknown"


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


def test_the_fix_names_the_workload(bundle):
    d = B.diagnose(bundle, None, {"ok": False, "steps": [{"step": "edge", "exact": False}]})
    assert "x2c fix --workload mnist" in d["known_fix"] and d["evidence"] == "first step not exact: edge"


def test_the_repair_status_and_messages(bundle, capsys):
    rc, rec = B.repair_run(bundle, lambda: (0, {"ok": True}), 2, say=print)
    assert rc == 0 and rec["status"] == "not_needed"
    rc, rec = B.repair_run(bundle, lambda: (_ for _ in ()).throw(OSError("disk gone")), 0, say=print)
    assert rc == 1 and rec["status"] == "off" and "failed: OSError: disk gone" in capsys.readouterr().out
    (bundle / "chip_program" / "cells.npz").unlink()
    B.act(B.R.plan_for("package_missing"), bundle, None)
    line = capsys.readouterr().out
    assert "x2c package --workload mnist" in line and "->  CHIP PROGRAM VERIFIED" in line


def test_a_single_repair_is_enough_when_allowed_one(bundle):
    (bundle / "chip_program" / "cells.npz").unlink()
    assert R.main([str(bundle), "--random", "2", "--repair", "1"]) == 0
    assert json.loads((bundle / "run" / "run_report.json").read_text())["repair"]["status"] == "repaired"
