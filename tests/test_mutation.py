"""Mutation testing of the RTL checker (x2c eval mutation). Needs Yosys (pip install yowasp-yosys)."""
import json

import numpy as np
import pytest

from x2c.agents.rtl_agent import REFERENCE_VERILOG
from x2c.verification import mutation as mu
from x2c.verification import rtl_check

try:
    rtl_check._yosys()
    HAVE = True
except RuntimeError:
    HAVE = False
pytestmark = pytest.mark.skipif(not HAVE, reason="Yosys not installed (pip install yowasp-yosys)")

REQUANT = REFERENCE_VERILOG["requant_i32_i8"]
ROUNDING_511 = REQUANT.replace("48'sd512", "48'sd511")


def test_mutants_are_automatic_deterministic_and_leave_the_ports_alone():
    for op, src in REFERENCE_VERILOG.items():
        a, b = mu.mutants(src), mu.mutants(src)
        assert a and [m["id"] for m in a] == [m["id"] for m in b]                 # same list every time
        head, _ = mu.split_header(src)
        assert all(m["verilog"].startswith(head) and m["verilog"] != src for m in a)
        assert len({m["verilog"] for m in a}) == len(a)                           # no duplicates
    assert any(m["verilog"] == ROUNDING_511 for m in mu.mutants(REQUANT))         # the rounding mutant is generated


def test_the_rounding_gap_found_by_mutation_testing_is_closed():
    """Before 2026-11-24 no requant vector hit a rounding tie, so 'acc*19 + 511' passed every vector. SAT showed the
    input (acc = 6656) where it differs; the tie vectors added then catch it."""
    acc = rtl_check.checker_vectors("requant_i32_i8")["acc"]
    assert ((acc * rtl_check.REQUANT_M + 512) % 1024 == 0).sum() >= 8
    assert len(rtl_check.vectors_for("requant_i32_i8")["acc"]) == 485       # recorded chip simulations replay these
    r = mu.classify("requant_i32_i8", REQUANT, ROUNDING_511)
    assert r["class"] == "killed" and r["stage"] == "function"


def test_without_the_tie_vectors_sat_reports_the_missed_bug_with_its_input(monkeypatch):
    real = rtl_check.checker_vectors

    def no_ties(op, seed=0):
        v = real(op, seed)
        if op == "requant_i32_i8":
            acc = v["acc"]
            v = {"acc": acc[(acc * rtl_check.REQUANT_M + 512) % 1024 != 0]}
        return v
    monkeypatch.setattr(rtl_check, "checker_vectors", no_ties)
    r = mu.classify("requant_i32_i8", REQUANT, ROUNDING_511)
    assert r["class"] == "missed"
    acc = r["counterexample"]["acc"]
    assert (acc * 19 + 512) % 1024 == 0                                           # exactly a rounding tie
    assert ((acc * 19 + 512) >> 10) - ((acc * 19 + 511) >> 10) == 1               # and there the two really differ


def test_sat_labels_a_harmless_change_equivalent_and_bad_code_invalid():
    add = REFERENCE_VERILOG["add8_sat"]
    assert mu.classify("add8_sat", add, add.replace("(s > 9'sd127)", "(s >= 9'sd127)"))["class"] == "equivalent"
    assert mu.classify("add8_sat", add, add.replace("a + b", "a + "))["class"] == "invalid"
    assert mu.classify("add8_sat", add, add.replace("a + b", "a - b"))["class"] == "killed"


def test_score_counts_unproven_as_missed():
    rows = [{"class": c} for c in ("killed", "killed", "killed", "unproven", "equivalent", "invalid")]
    assert mu.score(rows) == 0.75 and mu.score([{"class": "equivalent"}]) is None


def test_the_command_reports_and_exits_0_when_nothing_is_missed(tmp_path, monkeypatch, capsys):
    from x2c.commands import eval_mutation
    monkeypatch.chdir(tmp_path)
    assert eval_mutation.main(["--op", "relu8", "--op", "x2_acc_step"]) == 0
    out = capsys.readouterr().out
    assert "every mutant that changes behaviour was caught" in out and "100%" in out
    rep = json.loads((tmp_path / "reports" / "mutation_report.json").read_text())
    assert rep["score"] == 1.0 and rep["counts"]["killed"] == 8 and rep["counts"]["equivalent"] == 3
    assert (tmp_path / "reports" / "mutation_report.md").is_file()


# ------------------------------------------------------------ bench designs (clocked ones: bounded proof)
def test_bench_designs_are_mutated_too():
    from x2c.verification.rtl_bench import REFERENCE_BENCH
    counts = {op: len(mu.mutants(src)) for op, src in REFERENCE_BENCH.items()}
    assert all(n >= 5 for n in counts.values()), counts
    rules = {m["rule"] for m in mu.mutants(REFERENCE_BENCH["fifo4x8"])}
    assert {"if_never_taken", "ne_to_eq", "eq_to_ne", "and_to_or"} <= rules


def test_a_harmless_change_to_a_clocked_design_is_proved_equal_for_10_cycles():
    from x2c.verification.rtl_bench import REFERENCE_BENCH as RB
    r = mu.classify("mac8", RB["mac8"], RB["mac8"].replace("acc + a * b", "a * b + acc"))
    assert r["class"] == "equivalent" and "bounded" in r["why"]


def test_a_clocked_bug_the_vectors_miss_gets_an_input_sequence(monkeypatch):
    """Weaken the test sequences (en always 1) so 'ignores en' passes them: SAT must give cycle-by-cycle inputs
    where the design is wrong, and they must have en = 0 somewhere."""
    from x2c.verification import rtl_bench
    real = rtl_bench.BENCH_OPS["mac8"]["stimulus"]

    def en_always(rng):
        s = real(rng)
        s["en"][:] = 1
        return s
    monkeypatch.setitem(rtl_bench.BENCH_OPS["mac8"], "stimulus", en_always)
    src = rtl_bench.REFERENCE_BENCH["mac8"]
    r = mu.classify("mac8", src, src.replace("else if (en) acc", "else acc"))
    assert r["class"] == "missed" and any(c.get("en") == 0 for c in r["counterexample"]["cycles"])
