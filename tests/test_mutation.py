"""Tests: mutation (2 former files: test_mutation.py, test_module_mutation.py)."""
import json
import pytest
from x2c.agents.rtl_agent import REFERENCE_VERILOG
import x2c.verification.mutation as mm
import x2c.verification.mutation as mu
import x2c.verification.rtl as rtl_check


# ====================================================================================================
# test_mutation.py: Mutation testing of the RTL checker (x2c eval mutation). Needs Yosys (pip install yowasp-yosys).
# ====================================================================================================
try:
    rtl_check._yosys()
    HAVE = True
except RuntimeError:
    HAVE = False
_mark_mutation_0 = pytest.mark.skipif(not HAVE, reason="Yosys not installed (pip install yowasp-yosys)")

REQUANT = REFERENCE_VERILOG["requant_i32_i8"]
ROUNDING_511 = REQUANT.replace("48'sd512", "48'sd511")


@_mark_mutation_0
def test_mutants_are_automatic_deterministic_and_leave_the_ports_alone():
    for op, src in REFERENCE_VERILOG.items():
        a, b = mu.mutants(src), mu.mutants(src)
        assert a and [m["id"] for m in a] == [m["id"] for m in b]                 # same list every time
        head, _ = mu.split_header(src)
        assert all(m["verilog"].startswith(head) and m["verilog"] != src for m in a)
        assert len({m["verilog"] for m in a}) == len(a)                           # no duplicates
    assert any(m["verilog"] == ROUNDING_511 for m in mu.mutants(REQUANT))         # the rounding mutant is generated


@_mark_mutation_0
def test_the_rounding_gap_found_by_mutation_testing_is_closed():
    """Before 2026-11-24 no requant vector hit a rounding tie, so 'acc*19 + 511' passed every vector. SAT showed the
    input (acc = 6656) where it differs; the tie vectors added then catch it."""
    acc = rtl_check.checker_vectors("requant_i32_i8")["acc"]
    assert ((acc * rtl_check.REQUANT_M + 512) % 1024 == 0).sum() >= 8
    assert len(rtl_check.vectors_for("requant_i32_i8")["acc"]) == 485       # recorded chip simulations replay these
    r = mu.classify("requant_i32_i8", REQUANT, ROUNDING_511)
    assert r["class"] == "killed" and r["stage"] == "function"


@_mark_mutation_0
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


@_mark_mutation_0
def test_sat_labels_a_harmless_change_equivalent_and_bad_code_invalid():
    add = REFERENCE_VERILOG["add8_sat"]
    assert mu.classify("add8_sat", add, add.replace("(s > 9'sd127)", "(s >= 9'sd127)"))["class"] == "equivalent"
    assert mu.classify("add8_sat", add, add.replace("a + b", "a + "))["class"] == "invalid"
    assert mu.classify("add8_sat", add, add.replace("a + b", "a - b"))["class"] == "killed"


@_mark_mutation_0
def test_score_counts_unproven_as_missed():
    rows = [{"class": c} for c in ("killed", "killed", "killed", "unproven", "equivalent", "invalid")]
    assert mu.score(rows) == 0.75 and mu.score([{"class": "equivalent"}]) is None


@_mark_mutation_0
def test_the_command_reports_and_exits_0_when_nothing_is_missed(tmp_path, monkeypatch, capsys):
    import x2c.commands.evals as eval_mutation
    monkeypatch.chdir(tmp_path)
    assert eval_mutation.main_eval_mutation(["--op", "relu8", "--op", "x2_acc_step"]) == 0
    out = capsys.readouterr().out
    assert "every mutant that changes behaviour was caught" in out and "100%" in out
    rep = json.loads((tmp_path / "reports" / "mutation_report.json").read_text())
    assert rep["score"] == 1.0 and rep["counts"]["killed"] == 8 and rep["counts"]["equivalent"] == 3
    assert (tmp_path / "reports" / "mutation_report.md").is_file()


# ------------------------------------------------------------ bench designs (clocked ones: bounded proof)
@_mark_mutation_0
def test_bench_designs_are_mutated_too():
    from x2c.verification.rtl import REFERENCE_BENCH
    counts = {op: len(mu.mutants(src)) for op, src in REFERENCE_BENCH.items()}
    assert all(n >= 5 for n in counts.values()), counts
    rules = {m["rule"] for m in mu.mutants(REFERENCE_BENCH["fifo4x8"])}
    assert {"if_never_taken", "ne_to_eq", "eq_to_ne", "and_to_or"} <= rules


@_mark_mutation_0
def test_a_harmless_change_to_a_clocked_design_is_proved_equal_for_10_cycles():
    from x2c.verification.rtl import REFERENCE_BENCH as RB
    r = mu.classify("mac8", RB["mac8"], RB["mac8"].replace("acc + a * b", "a * b + acc"))
    assert r["class"] == "equivalent" and "bounded" in r["why"]


@_mark_mutation_0
def test_a_clocked_bug_the_vectors_miss_gets_an_input_sequence(monkeypatch):
    """Weaken the test sequences (en always 1) so 'ignores en' passes them: SAT must give cycle-by-cycle inputs
    where the design is wrong, and they must have en = 0 somewhere."""
    import x2c.verification.rtl as rtl_bench
    real = rtl_bench.BENCH_OPS["mac8"]["stimulus"]

    def en_always(rng):
        s = real(rng)
        s["en"][:] = 1
        return s
    monkeypatch.setitem(rtl_bench.BENCH_OPS["mac8"], "stimulus", en_always)
    src = rtl_bench.REFERENCE_BENCH["mac8"]
    r = mu.classify("mac8", src, src.replace("else if (en) acc", "else acc"))
    assert r["class"] == "missed" and any(c.get("en") == 0 for c in r["counterexample"]["cycles"])


# ====================================================================================================
# test_module_mutation.py: Mutation testing of the compiler's Python (verification/mutation.py, x2c eval code-mutants): on a tiny
# ====================================================================================================
TOY = '''def f(a, b):
    if a > 0:
        return a + b
    return b


def log(n):
    print(f"step {n + 1}")
    return n
'''
TEST = '''import sys
from toy import f, log


def test_f():
    assert f(2, 3) == 5 and f(-1, 3) == 3


def test_log():
    assert log(4) == 4


def test_the_copy_writes_no_bytecode():
    assert sys.dont_write_bytecode
'''


def _toy_project(tmp_path, monkeypatch, explained):
    (tmp_path / "src").mkdir()
    (tmp_path / "tests").mkdir()
    (tmp_path / "src" / "toy.py").write_text(TOY, encoding="utf-8")
    (tmp_path / "tests" / "test_toy.py").write_text(TEST, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("", encoding="utf-8")
    eq = tmp_path / "tests" / "mutation_equivalent.json"
    eq.write_text(json.dumps({"toy": explained}), encoding="utf-8")
    monkeypatch.setattr(mm, "ROOT", tmp_path)
    monkeypatch.setattr(mm, "EQUIVALENT", eq)
    monkeypatch.setitem(mm.MODULES, "toy", ("src/toy.py", ["tests/test_toy.py"], None))


def test_key_has_no_line_number():
    m = {"id": "Gt_to_GtE@12:7", "code": "if a > 0:"}
    assert mm.key(m) == "Gt_to_GtE@7 | if a > 0:"
    known = {"lines": {"print(x)": "text"}, "mutants": {"Gt_to_GtE@7 | if a > 0:": "unreachable"}}
    assert mm.why(m, known) == "unreachable"
    assert mm.why({"id": "Add_to_Sub@99:4", "code": "print(x)"}, known) == "text"
    assert mm.why({"id": "Add_to_Sub@99:4", "code": "y = 1"}, known) is None


def test_summary_score_leaves_explained_out():
    rows = [{"status": s, "id": "r@1:0", "key": "r@0 | x", "line": 1, "code": "x"}
            for s in ("caught", "caught", "caught", "explained", "survived")]
    s = mm.summarize__module_mutation(rows)
    assert (s["mutants"], s["caught"], s["explained"], s["survived"], s["score_percent"]) == (5, 3, 1, 1, 75.0)
    assert s["survivors"] == [{"id": "r@1:0", "key": "r@0 | x", "line": 1, "code": "x"}]


def test_a_missing_explanations_file_explains_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "EQUIVALENT", tmp_path / "none.json")
    assert mm.equivalent("x2_fast") == {"lines": {}, "mutants": {}}


def test_a_toy_module_end_to_end(tmp_path, monkeypatch):
    _toy_project(tmp_path, monkeypatch, {"lines": {'print(f"step {n + 1}")': "progress text only"}})
    r = mm.run__module_mutation("toy", jobs=1, say=lambda s: None)
    status = {row["key"]: row["status"] for row in r["rows"]}
    assert status["Add_to_Sub@15 | return a + b"] == "caught"
    assert status["Gt_to_Lt@7 | if a > 0:"] == "caught"
    assert all(v == "explained" for k, v in status.items() if k.endswith('print(f"step {n + 1}")'))
    assert status["Gt_to_GtE@7 | if a > 0:"] == "survived"                   # f(0, b) is never tested
    assert r["survived"] == len(r["survivors"]) and r["caught"] + r["explained"] + r["survived"] == r["mutants"]
    assert (tmp_path / "src" / "toy.py").read_text(encoding="utf-8") == TOY  # the real file is never touched
