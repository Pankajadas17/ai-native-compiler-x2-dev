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
    "agent a2 bench": ("rtl_bench_report.json", [{"verified": True, "attempts": 1, "suite": "bench", "cost_usd": 0.001}] * 3),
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
        name = " ".join(args[:2]) + (" bench" if "bench" in args else "")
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
    assert [c[:2] for c in calls] == [["agent", "a1"], ["agent", "a2"], ["agent", "a2"], ["eval", "a3"], ["eval", "a4"]]
    assert calls[1][2:4] == ["--out-dir", "reports/agents/operators"]           # the hardware folder is never changed
    assert calls[2][2:6] == ["--suite", "bench", "--out-dir", "reports/agents/bench"]
    assert all(c[-4:] == ["--llm", "openrouter", "--model", "openai/gpt-5.6-terra"] for c in calls)
    assert "USES YOUR API KEY" in out
    assert "legal plan" in out and "2/3 operators verified (7 submissions) [exit code 1]" in out
    assert "system 12/12 correct; LLM 11/12" in out and "3/3 designs verified (3 submissions)" in out
    assert "A4" in out and "FAILED (exit code 1" in out                # the old summary was removed, never reused
    summary = json.loads((tmp / "reports" / "agents" / "summary.json").read_text())
    assert summary["total_cost_usd"] == pytest.approx(0.004 + 0.010 + 0.003 + 0.05)
    assert "$0.067" in out and (tmp / "reports" / "agents" / "REPORT.md").is_file()


def test_skip_and_no_model(project, capsys):
    tmp, calls = project
    assert ea.main(["--skip", "a2,a2b,a4"]) == 0
    assert [c[:2] for c in calls] == [["agent", "a1"], ["eval", "a3"]] and all("mock" in c for c in calls)
    assert "free" in capsys.readouterr().out


def test_a_missing_key_stops_before_anything_runs(project, monkeypatch):
    tmp, calls = project
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(SystemExit, match="OPENROUTER_API_KEY"):
        ea.main(["--llm", "openrouter"])
    assert calls == []


def test_repeat_gives_each_runs_score_the_mean_and_the_range(tmp_path, monkeypatch, capsys):
    """A model answers differently each run: --repeat 3 runs everything 3 times and reports every score, the total, the
    rate and the range. A run where an agent wrote no report counts as failed (-) and is left out of the total."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    run = {"n": 0}
    a2_verified = [3, 2, 4]

    def fake_step(args):
        name = " ".join(args[:2])
        if name == "agent a1":
            run["n"] += 1
        i = run["n"] - 1
        (tmp_path / "reports").mkdir(exist_ok=True)
        if name == "agent a1":
            data = {"llm_plan_legal": True, "final_source": "llm_validated", "cost_usd": 0.01}
        elif name == "agent a2":
            data = [{"verified": k < a2_verified[i], "attempts": 1, "cost_usd": 0.002} for k in range(4)]
        elif name == "eval a3":
            if i == 1:
                return 1                                   # this run crashed before its summary
            data = {"bugs": 12, "system_correct": 12, "raw_correct": [11, 0, 10][i], "answered": 12,
                    "wrong_specific": 1, "cost_usd": 0.03}
        else:
            data = {"bugs": 13, "either_detected": 13, "generated_detected": [13, 12, 13][i], "only_generated": ["x"],
                    "specs": 8, "cost_usd": 0.003}
        file = {"agent a1": "mapping_plan.json", "agent a2": "rtl_agent_report.json", "eval a3": "eval_a3_summary.json",
                "eval a4": "eval_a4_summary.json"}[name]
        (tmp_path / "reports" / file).write_text(json.dumps(data))
        return 0
    monkeypatch.setattr(ea, "run_step", fake_step)
    code = ea.main(["--llm", "openrouter", "--model", "qwen/qwen3-coder", "--repeat", "3", "--skip", "a2b"])
    out = capsys.readouterr().out
    assert code == 1 and run["n"] == 3                                   # one A3 run failed
    assert "3 runs, so about 3x the cost" in out and "run 3/3" in out and "across 3 runs" in out
    s = json.loads((tmp_path / "reports" / "agents" / "summary.json").read_text())
    st = {x["agent"]: x for x in s["across_runs"]}
    assert st["A2"]["each_run"] == [[3, 4], [2, 4], [4, 4]] and st["A2"]["total"] == [9, 12] and st["A2"]["rate"] == 0.75
    assert (st["A2"]["min_rate"], st["A2"]["max_rate"]) == (0.5, 1.0) and "9/12" in out and "75%" in out and "50%-100%" in out
    assert st["A3"]["each_run"] == [[11, 12], None, [10, 12]] and st["A3"]["total"] == [21, 24] and st["A3"]["failed_runs"] == 1
    assert "11/12 - 10/12" in out and st["A2"]["runs_hit_by_outage"] == 0
    assert st["A4"]["each_run"] == [[13, 13], [12, 13], [13, 13]]
    assert s["total_cost_usd"] == pytest.approx(3 * (0.01 + 0.008 + 0.003) + 2 * 0.03)
    hist = sorted((tmp_path / "reports" / "agents" / "history").iterdir())
    assert [p.suffix for p in hist] == [".json", ".md"] and "qwen-qwen3-coder" in hist[0].name


def test_every_report_is_also_kept_in_history(project, monkeypatch):
    """REPORT.md always holds the latest run; history/ keeps a copy of every run, so a later run never loses one."""
    tmp, calls = project
    ea.main(["--skip", "a2,a4"])
    ea.main(["--skip", "a2,a4"])                                         # same second: the name gets a suffix
    md = sorted(p.name for p in (tmp / "reports" / "agents" / "history").glob("*.md"))
    assert len(md) == 2 and all("mock" in n for n in md)


def test_repeat_must_be_sensible(project):
    with pytest.raises(SystemExit, match="between 1 and 10"):
        ea.main(["--repeat", "0"])
    with pytest.raises(SystemExit, match="between 1 and 10"):
        ea.main(["--repeat", "11"])


def test_the_report_names_the_model_really_used(project, monkeypatch, capsys):
    """Without --model the default model is named (not 'the default'), in the output and in the history file name."""
    tmp, calls = project
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    monkeypatch.delenv("BM_LLM_MODEL", raising=False)
    from x2c.agents.harness import DEFAULT_MODEL
    ea.main(["--llm", "openrouter", "--skip", "a2,a4"])
    assert f"model: {DEFAULT_MODEL} via openrouter" in capsys.readouterr().out
    slug = DEFAULT_MODEL.replace("/", "-")
    assert [p for p in (tmp / "reports" / "agents" / "history").glob(f"*_{slug}.md")]
    assert json.loads((tmp / "reports" / "agents" / "summary.json").read_text())["model"] == DEFAULT_MODEL


def test_a_service_outage_is_not_counted_as_a_wrong_answer(tmp_path, monkeypatch, capsys):
    """The real case from 2026-11-24: OpenRouter could not reach the model in runs 2 and 3. An operator the model never
    finished because of that is left out of the score (and counted as an outage); a run with no answer at all is 'down'."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("OPENROUTER_API_KEY", "test")
    down = {"stopped": "llm_unavailable", "llm_error": "no model available: busy or not reachable", "cost_usd": 0}
    runs = [
        [{"verified": True, "attempts": 1, "stopped": "finished"}] * 4,                                    # 4/4
        [{"verified": True, "attempts": 1, "stopped": "finished"}] * 3 + [{"verified": False, "attempts": 3, **down}],
        [{"verified": True, "attempts": 1, "stopped": "finished"}] + [{"verified": False, "attempts": 0, **down}] * 3,
        [{"verified": False, "attempts": 0, **down}] * 4,                                                  # nothing answered
    ]
    n = {"i": -1}

    def fake_step(args):
        n["i"] += 1
        (tmp_path / "reports").mkdir(exist_ok=True)
        (tmp_path / "reports" / "rtl_agent_report.json").write_text(json.dumps(runs[n["i"]]))
        return 0 if n["i"] == 0 else 1
    monkeypatch.setattr(ea, "run_step", fake_step)
    ea.main(["--llm", "openrouter", "--skip", "a1,a2b,a3,a4", "--repeat", "4"])
    out = capsys.readouterr().out
    st = json.loads((tmp_path / "reports" / "agents" / "summary.json").read_text())["across_runs"][0]
    assert st["each_run"] == [[4, 4], [3, 3], [1, 1], "down"]               # outages left out, not counted as failures
    assert st["total"] == [8, 8] and st["rate"] == 1.0 and st["runs_hit_by_outage"] == 3
    assert "(6 submissions); 1 service down" in out and "(1 submissions); 3 service down" in out and "4/4 3/3 1/1 down" in out


def test_outages_in_a1_a3_a4_are_marked_down():
    import pathlib
    r = pathlib.Path("reports")
    assert ea.DOWN == "down"
    for reader, file, data in [
        (ea.read_a1, "mapping_plan.json", {"llm_plan_legal": False, "llm_error": "no model available", "final_source": "baseline"}),
        (ea.read_a3, "eval_a3_summary.json", {"bugs": 12, "system_correct": 12, "raw_correct": 0, "answered": 0,
                                              "wrong_specific": 0, "llm_down": 12}),
        (ea.read_a4, "eval_a4_summary.json", {"setup_error": "no valid specs were produced", "llm_error": "busy"}),
    ]:
        r.mkdir(exist_ok=True)
        (r / file).write_text(json.dumps(data))
        text, _, score = reader()
        assert score == "down" and "service down" in text, (file, text)
