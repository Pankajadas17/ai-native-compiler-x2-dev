"""x2c eval agents: runs A1-A4 one after another and collects one table. Here each agent command is replaced by a stand-in
that writes the report file the real command writes, so the test needs no model, no BMsemi_Model and no key."""
import json

import pytest

from x2c.commands import eval_agents as ea

REPORTS = {
    "agent a1": ("mapping_plan.json", {"llm_plan_legal": True, "final_source": "llm_validated", "cost_usd": 0.004}),
    "agent a2": ("rtl_agent_report.json", [{"verified": True, "attempts": 1, "cost_usd": 0.002},
                                           {"verified": True, "attempts": 2, "cost_usd": 0.003},
                                           {"verified": False, "attempts": 4, "cost_usd": 0.005}]),
    "eval a3": ("eval_a3_summary.json", {"bugs": 12, "system_correct": 12, "raw_correct": 11, "answered": 12,
                                         "wrong_specific": 0, "cost_usd": 0.05}),
    "eval a4": ("eval_a4_summary.json", {"bugs": 13, "either_detected": 13, "only_generated": ["a", "b", "c"], "specs": 7,
                                         "cost_usd": 0.01}),
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    calls = []

    def fake_step(args):
        calls.append(args)
        name = " ".join(args[:2])
        if name == "eval a4":
            return 1                                     # crashed before writing its summary
        file, data = REPORTS[name]
        (tmp_path / "reports").mkdir(exist_ok=True)
        (tmp_path / "reports" / file).write_text(json.dumps(data))
        return 1 if name == "agent a2" else 0          # x2c agent a2 exits 1 when an operator is not verified
    monkeypatch.setattr(ea, "run_step", fake_step)
    return tmp_path, calls


def test_one_table_with_every_result_and_the_total(project, capsys, monkeypatch):
    tmp, calls = project
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    (tmp / "reports").mkdir()
    (tmp / "reports" / "eval_a4_summary.json").write_text(json.dumps(REPORTS["eval a4"][1]))   # an OLD run's numbers
    code = ea.main(["--llm", "openrouter", "--model", "openai/gpt-5.6-terra"])
    out = capsys.readouterr().out
    assert code == 1                                                   # not every agent passed
    assert [c[:2] for c in calls] == [["agent", "a1"], ["agent", "a2"], ["eval", "a3"], ["eval", "a4"]]
    assert calls[1][2:4] == ["--out-dir", "reports/agents/operators"]           # the hardware folder is never changed
    assert all(c[-4:] == ["--llm", "openrouter", "--model", "openai/gpt-5.6-terra"] for c in calls)
    assert "USES YOUR API KEY" in out
    assert "legal plan" in out and "2/3 operators verified (7 submissions) [exit code 1]" in out
    assert "system 12/12 correct; LLM 11/12" in out
    assert "A4" in out and "FAILED (exit code 1" in out                # the old summary was removed, never reused
    summary = json.loads((tmp / "reports" / "agents" / "summary.json").read_text())
    assert summary["total_cost_usd"] == pytest.approx(0.004 + 0.010 + 0.05)
    assert "$0.064" in out and (tmp / "reports" / "agents" / "REPORT.md").is_file()


def test_skip_and_no_model(project, capsys):
    tmp, calls = project
    assert ea.main(["--skip", "a2,a4"]) == 0
    assert [c[:2] for c in calls] == [["agent", "a1"], ["eval", "a3"]] and all("mock" in c for c in calls)
    assert "free" in capsys.readouterr().out


def test_a_missing_key_stops_before_anything_runs(project, monkeypatch):
    tmp, calls = project
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        ea.main(["--llm", "openrouter"])
    assert calls == []
