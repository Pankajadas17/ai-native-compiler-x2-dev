"""
Mutation testing of the RTL checker (review: "we wrote the bugs"). Nobody picks these bugs: every small change a rule
can make to the reference Verilog of each A2 operator is generated automatically, and each one is judged by code.

    mutant = the reference design with ONE small change (an operator, a constant, a bit index, a condition, signedness)

Each mutant ends up in exactly one class:
  invalid     the checker's structure stage rejects it (does not compile / wrong ports): not a behaviour bug, left out
  killed      the checker's test vectors find a wrong output (stage 'function'): the tests caught the bug
  equivalent  the vectors pass AND Yosys SAT proves it equals the reference for EVERY input: not a bug at all, left out
  missed      the vectors pass BUT SAT finds an input where it differs: a real bug the test vectors MISSED (a test gap),
              reported with that input
  unproven    the vectors pass and SAT gave no verdict (timeout / error): counted as missed, so the score never flatters

mutation score = killed / (killed + missed + unproven)      (the same score a software team would report)

ML analogy: adversarial evaluation of a classifier. The checker is the classifier ("buggy or not"), the mutants are
labelled examples that nobody hand-picked, SAT supplies the ground truth label for the ones the checker accepted.
Evidence level: Yosys RTL evaluation + Yosys SAT on the A2 operators (NOT nextpnr, NOT silicon).
"""
import re
import subprocess
import tempfile
from pathlib import Path

from x2c.verification.rtl_check import OPS, _yosys, check_rtl

EVIDENCE_LEVEL = "yosys_rtl_evaluation + yosys_sat_equivalence on the A2 operators (NOT nextpnr, NOT silicon)"
SAT_TIMEOUT_S = 300
_LIT = re.compile(r"(\d+)'(s?)d(\d+)")


def _plus_minus_one(m):
    width, signed, value = int(m.group(1)), m.group(2), int(m.group(3))
    out = []
    for v in (value - 1, value + 1):
        if 0 <= v < (1 << width):
            out.append((f"{value}->{v}", f"{width}'{signed}d{v}"))
    return out


def _part_select(m):
    hi, lo = int(m.group(1)), int(m.group(2))
    return [(f"[{hi}:{lo}]->[{hi - 1}:{lo}]", f"[{hi - 1}:{lo}]")] if hi - 1 > lo else []


def _bit_select(m):
    n = int(m.group(1))
    return [(f"[{n}]->[{n - 1}]", f"[{n - 1}]")] if n > 0 else []


# (rule name, pattern, replacement: a string, or a function match -> [(detail, replacement)])
RULES = [
    ("add_to_sub", re.compile(r"(?<=\s)\+(?=\s)"), "-"),
    ("sub_to_add", re.compile(r"(?<=\s)-(?=\s)"), "+"),
    ("mul_to_add", re.compile(r"(?<=\s)\*(?=\s)"), "+"),
    ("drop_unary_minus", re.compile(r"(?<=[\s(:?])-(?=\d)"), ""),
    ("gt_to_ge", re.compile(r"(?<![<>=!])>(?![>=])"), ">="),
    ("gt_to_lt", re.compile(r"(?<![<>=!])>(?![>=])"), "<"),
    ("lt_to_le", re.compile(r"(?<![<>=!])<(?![<=])"), "<="),
    ("lt_to_gt", re.compile(r"(?<![<>=!])<(?![<=])"), ">"),
    ("arith_to_logic_shift", re.compile(r">>>"), ">>"),
    ("left_to_right_shift", re.compile(r"<<"), ">>"),
    ("constant_off_by_one", _LIT, _plus_minus_one),
    ("bit_index_minus_one", re.compile(r"\[(\d+)\]"), _bit_select),
    ("part_select_narrower", re.compile(r"\[(\d+):(\d+)\]"), _part_select),
    ("invert_condition", re.compile(r"(?<![\w\]])([A-Za-z_]\w*(?:\[\d+\])?)(?=\s*\?)"), lambda m: [("negated", f"!{m.group(1)}")]),
    ("signed_to_unsigned_cast", re.compile(r"\$signed\("), "$unsigned("),
    ("drop_signed_wire", re.compile(r"(?<=wire )signed "), ""),
]


def split_header(verilog):
    """(module header up to and including the first ');', body). Only the body is mutated: a changed port list is
    an interface change the structure stage rejects anyway, not a behaviour bug."""
    i = verilog.index(");") + 2
    return verilog[:i], verilog[i:]


def mutants(verilog):
    """Every single-change mutant of a design: [{id, rule, detail, line, verilog}], in a fixed order (deterministic)."""
    head, body = split_header(verilog)
    out, seen = [], {verilog}
    for rule, pat, repl in RULES:
        for m in pat.finditer(body):
            options = repl(m) if callable(repl) else [(f"{m.group(0)}->{repl}", repl)]
            for detail, new in options:
                text = head + body[:m.start()] + new + body[m.end():]
                if text in seen:
                    continue
                seen.add(text)
                line_no = verilog[:len(head) + m.start()].count("\n") + 1
                out.append({"id": f"{rule}@{line_no}:{m.start()}" + (f"/{detail}" if callable(repl) else ""),
                            "rule": rule, "detail": detail, "line": text.splitlines()[line_no - 1].strip(),
                            "verilog": text})
    return out


def _sat_equal(op, reference, mutant):
    """Yosys SAT miter: reference == mutant for EVERY input? -> proved | counterexample (input values) | error."""
    from x2c.verification.formal import _miter, parse_sat
    top = OPS[op]["top"]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "gold.v").write_text(reference, encoding="utf-8")
        Path(d, "gate.v").write_text(mutant, encoding="utf-8")
        script = _miter([f"read_verilog -sv gold.v", "proc"], [f"read_verilog -sv gate.v", "proc"],
                        (top, "gold"), (top, "gate"))
        try:
            r = subprocess.run([_yosys(), "-p", script], cwd=d, capture_output=True, text=True, timeout=SAT_TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"result": "error", "error": f"SAT timed out after {SAT_TIMEOUT_S}s"}
        return parse_sat(r.stdout + r.stderr)


def classify(op, reference, mutant_text, prove=True):
    """One mutant -> {class, stage, errors / counterexample}."""
    r = check_rtl(op, mutant_text)
    if r["status"] == "fail" and r["stage"] in ("screen", "structure"):
        return {"class": "invalid", "stage": r["stage"], "why": (r.get("errors") or [""])[0][:160]}
    if r["status"] == "fail":
        return {"class": "killed", "stage": r["stage"], "why": (r.get("errors") or [""])[0][:160]}
    if not prove:
        return {"class": "unproven", "stage": "pass", "why": "vectors passed; SAT not run (--no-prove)"}
    sat = _sat_equal(op, reference, mutant_text)
    if sat["result"] == "proved":
        return {"class": "equivalent", "stage": "pass", "why": "SAT: equal to the reference for every input"}
    if sat["result"] == "counterexample":
        ins = {k: v for k, v in sat["values"].items() if k in OPS[op]["inputs"]}
        return {"class": "missed", "stage": "pass", "why": "vectors passed but SAT found a differing input",
                "counterexample": ins, "outputs": {k: v for k, v in sat["values"].items() if "." in k}}
    return {"class": "unproven", "stage": "pass", "why": sat.get("error", "no SAT verdict")}


def score(rows):
    """killed / (killed + missed + unproven); None when no mutant is a real behaviour bug."""
    k = sum(r["class"] == "killed" for r in rows)
    bad = sum(r["class"] in ("missed", "unproven") for r in rows)
    return k / (k + bad) if k + bad else None


def run(ops=None, prove=True, progress=None):
    """Mutation test every A2 operator's reference design. Returns {op: [row, ...]}."""
    from x2c.agents.rtl_agent import REFERENCE_VERILOG
    out = {}
    for op in ops or sorted(OPS):
        ref = REFERENCE_VERILOG[op]
        rows = []
        for i, m in enumerate(mutants(ref)):
            res = classify(op, ref, m["verilog"], prove=prove)
            rows.append({k: v for k, v in m.items() if k != "verilog"} | res)
            if progress:
                progress(op, i + 1, rows[-1])
        out[op] = rows
    return out
