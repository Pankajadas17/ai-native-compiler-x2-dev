"""x2c pipeline: the stage order, one summary report, partial runs labelled as partial, failures counted."""
import json

import pytest

import x2c.commands.pipeline as P


def test_stage_order_is_the_pipeline_order():
    assert [k for k, *_ in P.STAGES] == ["environment", "operators", "formal", "engine", "x2-model", "engine-sim",
                                          "deploy", "replay", "package", "status", "tests"]


def _fake(monkeypatch, tmp_path, results):
    monkeypatch.setattr(P, "OUT", tmp_path)
    monkeypatch.setattr(P, "ROOT", tmp_path.parent)
    monkeypatch.setattr(P.platform, "system", lambda: "Linux")
    stages = [(k, t, w, (lambda ok: (lambda ctx: (ok, {"k": 1}, "fine" if ok else "broken")))(results.get(k, True)))
              for k, t, w, _ in P.STAGES]
    monkeypatch.setattr(P, "STAGES", stages)


def test_all_pass_gives_one_report(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {})
    assert P.main([]) == 0
    ev = json.loads((tmp_path / "report.json").read_text())
    assert ev["verdict"] == "PASS" and ev["stages_passed"] == "10/10" and ev["not_proven"]
    md = (tmp_path / "REPORT.md").read_text()
    assert md.startswith("# Pipeline report: PASS (10/10 stages)") and "What this does NOT prove" in md


def test_a_failing_stage_fails_the_pipeline_but_the_rest_still_runs(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {"formal": False})
    assert P.main([]) == 1
    ev = json.loads((tmp_path / "report.json").read_text())
    assert ev["verdict"] == "FAIL" and ev["stages_passed"] == "9/10"
    assert [s["status"] for s in ev["stages"]][:10] == ["ran"] * 10


def test_partial_runs_are_labelled(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {})
    assert P.main(["--only", "deploy,replay"]) == 0
    assert json.loads((tmp_path / "report.json").read_text())["verdict"].startswith("PARTIAL")
    with pytest.raises(SystemExit):
        P.main(["--only", "nonsense"])


def test_windows_is_sent_to_ubuntu(monkeypatch, capsys):
    monkeypatch.setattr(P.platform, "system", lambda: "Windows")
    assert P.main([]) == 2 and "Ubuntu terminal" in capsys.readouterr().out


def test_a_failed_environment_stops_the_run(monkeypatch, tmp_path):
    _fake(monkeypatch, tmp_path, {"environment": False})
    assert P.main([]) == 1
    ev = json.loads((tmp_path / "report.json").read_text())
    assert ev["verdict"] == "FAIL" and ev["stages"][0]["status"] == "ran"
    assert all(s["status"].startswith("not run") for s in ev["stages"][1:10])


def test_public_deploy_uses_only_public_graphs():
    for wl, args in P.PUBLIC_DEPLOY.items():
        assert args[1].startswith("tests/fixtures/ir_public/") and (P.ROOT / args[1]).is_file()


def test_the_package_stage_reads_each_manifest(monkeypatch, tmp_path):
    """st_package runs x2c package per workload and passes only if every manifest says ok."""
    calls = []
    monkeypatch.setattr(P, "_run", lambda name, cmd, log: (calls.append(cmd), log.write_text("ok\n"), (0, 0.1))[-1])
    man = {"ok": True, "engine": {"bitstream": None},
           "layers": [{"counts": {"bytes": 8}, "python": {"reads_match_model": True, "rebuild_equals_numpy": True},
                       "rtl": {"reads_match": True}}]}
    monkeypatch.setattr(P, "_json", lambda p: dict(man))
    ok, facts, summary = P.st_package({"log": tmp_path / "09_package.log"})
    assert ok and len(calls) == 3 and all("package" in c for c in calls)
    assert facts["mnist"]["rtl_exact"] == "1/1" and "VERIFIED" in summary
    man["ok"] = False
    assert P.st_package({"log": tmp_path / "09_package.log"})[0] is False
