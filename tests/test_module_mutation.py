"""Mutation testing of the compiler's Python (verification/module_mutation.py, x2c eval code-mutants): on a tiny
throwaway project, every mutant is caught, explained or a survivor, explanations do not depend on line numbers, and the
copies never use cached bytecode (a same-size mutant would otherwise run the previous version)."""
import json

from x2c.verification import module_mutation as mm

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
    s = mm.summarize(rows)
    assert (s["mutants"], s["caught"], s["explained"], s["survived"], s["score_percent"]) == (5, 3, 1, 1, 75.0)
    assert s["survivors"] == [{"id": "r@1:0", "key": "r@0 | x", "line": 1, "code": "x"}]


def test_a_missing_explanations_file_explains_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(mm, "EQUIVALENT", tmp_path / "none.json")
    assert mm.equivalent("x2_fast") == {"lines": {}, "mutants": {}}


def test_a_toy_module_end_to_end(tmp_path, monkeypatch):
    _toy_project(tmp_path, monkeypatch, {"lines": {'print(f"step {n + 1}")': "progress text only"}})
    r = mm.run("toy", jobs=1, say=lambda s: None)
    status = {row["key"]: row["status"] for row in r["rows"]}
    assert status["Add_to_Sub@15 | return a + b"] == "caught"
    assert status["Gt_to_Lt@7 | if a > 0:"] == "caught"
    assert all(v == "explained" for k, v in status.items() if k.endswith('print(f"step {n + 1}")'))
    assert status["Gt_to_GtE@7 | if a > 0:"] == "survived"                   # f(0, b) is never tested
    assert r["survived"] == len(r["survivors"]) and r["caught"] + r["explained"] + r["survived"] == r["mutants"]
    assert (tmp_path / "src" / "toy.py").read_text(encoding="utf-8") == TOY  # the real file is never touched
