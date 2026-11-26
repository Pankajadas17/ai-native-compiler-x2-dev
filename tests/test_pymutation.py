"""Mutation testing of the X2 simulator code for A4 (x2c eval a4-mutants), on tests/toy_pe.py: a stand-in with the
simulator's interface that computes INT8 vector x matrix like a crossbar (4-bit cells, bit-serial inputs)."""
import importlib
import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("BMsemi_Model.bm_models.core.pe")      # the adapter imports the simulator at import time

from x2c.verification import pymutation as pm  # noqa: E402

TOY = Path(__file__).with_name("toy_pe.py").read_text()


@pytest.fixture(scope="module")
def specs():
    from x2c.agents.llm_client import MockPlannerLLM
    from x2c.agents.test_agent import plan_tests
    return plan_tests(MockPlannerLLM())["specs"]


def test_the_toy_simulator_is_correct():
    from tests import toy_pe
    rng = np.random.default_rng(1)
    for _ in range(100):
        k, n = rng.integers(1, 13, 2)
        W, v = rng.integers(-128, 128, (k, n)), rng.integers(-128, 128, k)
        out = toy_pe.simulate({"rows": k, "cols": n, "weights": W.tolist(), "input": v.tolist()})["output"]
        assert np.array_equal(out, v @ W)


def test_mutants_are_automatic_deterministic_and_leave_docstrings_alone():
    a, b = pm.mutants(TOY), pm.mutants(TOY)
    assert len(a) >= 30 and [m["id"] for m in a] == [m["id"] for m in b]
    assert all('"""' in m["source"] or "'''" in m["source"] or "A small stand-in" in m["source"] for m in a)
    rules = {m["rule"] for m in a}
    assert {"LShift_to_RShift", "int_plus_1", "negate_condition", "aug_Add_to_Sub", "BitAnd_to_BitOr"} <= rules


def test_a_mutant_is_loaded_in_memory_only():
    real = importlib.import_module("tests.toy_pe")
    m = next(x for x in pm.mutants(TOY) if x["rule"] == "aug_Add_to_Sub")
    mod = pm.load_module(m["source"], real)
    assert mod is not real and importlib.import_module("tests.toy_pe") is real
    assert Path(real.__file__).read_text() == TOY                         # the file is never touched


def test_run_on_the_toy_simulator(specs):
    res = pm.run(specs, entry="tests.toy_pe:simulate", max_mutants=0)
    s = pm.summarize(res["rows"])
    assert res["healthy"]["fixed_failed"] == 0 and res["healthy"]["gen_failed"] == 0
    assert s["real_bugs"] >= 30 and s["either_caught"] == s["real_bugs"]
    no_change = {r["rule"] for r in res["rows"] if r["cls"] == "no_change"}
    assert "Mult_to_Add" in no_change                                     # it only changes total_cycles


def test_subtle_bugs_go_to_the_right_class(specs):
    """Two hand-made subtle mutants check the classes the rules rarely produce: a bug only for the weight -128 (the
    fixed suite uses -8..8; A4's extreme-value specs and the battery hit it) and a bug only when K == 11 (neither
    suite uses K = 11; the battery covers K = 1..12, so it is reported as MISSED by both)."""
    clamp = TOY.replace("u = int(w) + 128", "u = max(int(w), -127) + 128")
    k11 = TOY.replace("    total = 0\n", "    total = 1 if len(vec) == 11 else 0\n")
    assert clamp != TOY and k11 != TOY
    mlist = [{"id": "clamp", "rule": "hand_clamp", "line": 12, "code": "max(w, -127)", "source": clamp},
             {"id": "k11", "rule": "hand_k11", "line": 23, "code": "total = 1 if K == 11", "source": k11}]
    rows = {r["id"]: r for r in pm.run(specs, entry="tests.toy_pe:simulate", mutant_list=mlist, max_mutants=0)["rows"]}
    assert rows["clamp"]["cls"] == "caught_by_generated_only", rows["clamp"]
    assert rows["k11"]["cls"] == "missed_by_both" and len(rows["k11"]["example"]["A"][0]) == 11


def test_a_broken_baseline_is_refused(specs, monkeypatch):
    from tests import toy_pe
    monkeypatch.setattr(toy_pe, "simulate", lambda cfg: (_ for _ in ()).throw(ValueError("broken")))
    with pytest.raises(RuntimeError, match="already fails"):
        pm.run(specs, entry="tests.toy_pe:simulate", max_mutants=3)


def test_the_command_writes_its_report(tmp_path, monkeypatch, capsys):
    from x2c.commands import eval_a4_mutants
    monkeypatch.chdir(tmp_path)
    assert eval_a4_mutants.main(["--entry", "tests.toy_pe:simulate", "--max", "10"]) == 0
    out = capsys.readouterr().out
    assert "caught by A4's generated tests" in out and "10 run of" in out
    rep = json.loads((tmp_path / "reports" / "a4_mutation_report.json").read_text())
    assert rep["mutants_run"] == 10 and rep["summary"]["real_bugs"] >= 1


def test_the_compute_module_is_mutated_through_the_entry(specs):
    """Like BMsemi (pe.py imports NeuromorphicX2 from the vendored chip model): mutate tests/toy_chip.py, call
    tests/toy_entry.py:simulate. A fresh in-memory copy of the entry imports the mutant; sys.modules is restored."""
    import sys
    from tests import toy_chip, toy_entry
    before = dict(sys.modules)
    res = pm.run(specs, module="tests.toy_chip", entry="tests.toy_entry:simulate", max_mutants=0)
    s = pm.summarize(res["rows"])
    assert s["real_bugs"] >= 20 and s["either_caught"] == s["real_bugs"]
    assert sys.modules["tests.toy_chip"] is toy_chip and sys.modules["tests.toy_entry"] is toy_entry
    assert set(sys.modules) - set(before) <= {"x2c.verification.pymutation"}
    out = toy_entry.simulate({"rows": 2, "cols": 1, "weights": [[3], [4]], "input": [1, 1]})["output"]
    assert out == [7.0]                                                   # the real code is untouched afterwards


def test_a_hanging_mutant_is_stopped_and_counted_as_caught(specs):
    """The old in-process time limit was swallowed when the code under test catches Exception (the adapter does), so
    a hanging mutant ran forever. Now each mutant runs in its own process and is killed on time."""
    import time
    hang = TOY.replace("    total = 0\n", "    total = 0\n    while True:\n        pass\n")
    crash = TOY.replace("    total = 0\n", "    total = 0\n    raise SystemExit(3)\n")
    assert hang != TOY and crash != TOY
    mlist = [{"id": "hang", "rule": "hand_hang", "line": 23, "code": "while True", "source": hang},
             {"id": "crash", "rule": "hand_exit", "line": 23, "code": "raise SystemExit", "source": crash}]
    t0 = time.monotonic()
    res = pm.run(specs, entry="tests.toy_pe:simulate", mutant_list=mlist, max_mutants=0, timeout_s=3, jobs=2)
    rows = {r["id"]: r for r in res["rows"]}
    assert time.monotonic() - t0 < 60
    assert rows["hang"]["cls"] == "caught_by_both" and rows["hang"]["stopped"] == "hang"
    assert rows["crash"]["cls"] == "caught_by_both" and rows["crash"]["stopped"] == "crash"
    s = pm.summarize(res["rows"])
    assert s["hangs"] == 1 and s["crashes"] == 1


def test_parallel_and_one_at_a_time_give_the_same_rows(specs):
    one = pm.run(specs, entry="tests.toy_pe:simulate", max_mutants=12, jobs=1)["rows"]
    many = pm.run(specs, entry="tests.toy_pe:simulate", max_mutants=12, jobs=4)["rows"]
    assert [(r["id"], r["cls"]) for r in one] == [(r["id"], r["cls"]) for r in many]
