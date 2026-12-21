"""Plain-text RTL tasks (no tool calls, so every model can answer) and their graders: Yosys, Icarus, golden models."""
import re, shutil, subprocess, tempfile
from pathlib import Path

# extra repair bugs for the clocked designs
SEQ_BUGS = {
    "enable": ("mac8", "else if (en) acc", "else acc"),
    "fifo_full": ("fifo4x8", "(n != 3'd4) || do_pop", "(n != 3'd3) || do_pop"),
}
BUG_CLASS = {"syntax": "syntax", "width": "width", "signedness": "signedness", "arithmetic": "arithmetic",
             "control": "control", "shift": "shift", "enable": "control", "fifo_full": "control"}
TB_EXTRA = {"mac8": [("rst || clr", "rst"), ("else if (en) acc", "else acc"), ("acc + a * b", "acc - a * b")]}
SAFE_DOLLAR = {"display", "write", "finish", "signed", "unsigned", "random", "time", "error", "fatal", "clog2"}


def strip_think(text):
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)


def verilog_of(text):
    """The last fenced code block, else everything from the first 'module' to the last 'endmodule'."""
    text = strip_think(text)
    blocks = re.findall(r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        return blocks[-1].strip()
    m = re.search(r"\bmodule\b.*\bendmodule\b", text, flags=re.S)
    return m.group(0) if m else ""


def reference_of(op):
    from x2c.agents.rtl_agent import reference
    return reference(op)


def grade_rtl(op, code):
    """compile = passed Yosys structure checks; sim = matches the golden model; formal = SAT equivalence (combinational)."""
    from x2c.agents.rtl_agent import check, suite_of
    res = check(op, code)
    sim = res["status"] == "pass"
    out = {"compile": sim or res.get("stage") == "function", "sim": sim, "formal": None,
           "errors": (res.get("errors") or [])[:3], "check": res}
    if suite_of(op) == "fabric":
        out["formal"] = False
        if sim:
            from x2c.verification.rtl import prove_same
            proof = prove_same(op, code, reference_of(op))
            out["formal"] = proof["result"] == "proved"
            if proof["result"] == "error":
                out["errors"].append(f"formal: {proof.get('error')}")
    return out


def unsafe(code):
    from x2c.verification.rtl import BANNED
    bad = BANNED.search(code) or set(re.findall(r"\$(\w+)", code)) - SAFE_DOLLAR
    return bool(bad)


def run_tb(tb, dut, why=None):
    """(compiled, passed): passed means TEST_PASS was printed and TEST_FAIL was not. why: a list that gets the reason."""
    why = [] if why is None else why
    iverilog, vvp = shutil.which("iverilog"), shutil.which("vvp")
    if not (iverilog and vvp):
        raise RuntimeError("Icarus Verilog not found (iverilog, vvp)")
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "dut.v").write_text(dut)
        (Path(d) / "tb.v").write_text(tb)
        c = subprocess.run([iverilog, "-g2012", "-s", "tb", "-o", "s.vvp", "dut.v", "tb.v"], cwd=d, capture_output=True,
                           text=True, timeout=60)
        if c.returncode:
            why.append("does not compile (Icarus): " + " | ".join((c.stderr or c.stdout).strip().splitlines()[:6]))
            return False, False
        try:
            r = subprocess.run([vvp, "s.vvp"], cwd=d, capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            why.append("simulation did not finish in 60 s (no $finish?)")
            return True, False
        ok = "TEST_PASS" in r.stdout and "TEST_FAIL" not in r.stdout
        if not ok:
            lines = [l for l in r.stdout.splitlines() if l.strip()]
            bad = [l for l in lines if "FAIL" in l or "mismatch" in l.lower() or "error" in l.lower()] or lines
            why.append(("printed no TEST_PASS" if "TEST_FAIL" not in r.stdout else "printed TEST_FAIL") +
                       "; its output: " + " | ".join(bad[:6])[:900])
        return True, ok


def grade_tb(tb, op, mutants):
    """The testbench must pass the correct design and fail every planted bug."""
    ref = reference_of(op)
    if not tb or unsafe(tb):
        return {"compile": False, "sim": False, "score": 0.0, "errors": ["no testbench, or it uses a forbidden construct"]}
    why = []
    compiled, ok = run_tb(tb, ref, why)
    caught, missed = 0, []
    if ok:
        for good, bad in mutants:
            assert good in ref, f"planted bug does not apply: {good}"
            hit = not run_tb(tb, ref.replace(good, bad, 1))[1]
            caught += hit
            if not hit:
                missed.append(f"{good!r} -> {bad!r}")
    errors = ([f"missed {len(missed)} of {len(mutants)} planted bugs: " + "; ".join(missed)] if missed else []) if ok \
        else ["testbench does not pass the correct design: " + "; ".join(why)]
    return {"compile": compiled, "sim": ok, "false_positive": compiled and not ok, "score": caught / len(mutants),
            "errors": errors}


def checker_module(op, body):
    from x2c.verification.rtl import OPS
    s = OPS[op]
    def decl(name, width):
        signed = "" if name in s.get("unsigned", ()) else "signed "
        return f"{signed}[{width - 1}:0] {name}"
    out, w = s["output"]
    ports = ", ".join(f"input {decl(n, wd)}" for n, wd in s["inputs"].items())
    conn = ", ".join(f".{n}({n})" for n in [*s["inputs"], out])
    return f"module chk({ports});\n  wire {decl(out, w)};\n  {s['top']} dut({conn});\n  always @* begin\n{body}\n  end\nendmodule\n"


def prove_asserts(op, body, dut, why=None):
    """(compiled, proved): Yosys SAT proves the immediate assertions for every input. why: a list that gets the reason
    (the Yosys error, or the input values SAT found where an assertion is false)."""
    why = [] if why is None else why
    from x2c.verification.rtl import _yosys
    with tempfile.TemporaryDirectory() as d:
        (Path(d) / "dut.v").write_text(dut)
        (Path(d) / "chk.v").write_text(checker_module(op, body))
        base = "read_verilog -sv -formal dut.v chk.v; prep -top chk -flatten; chformal -lower; select -assert-min 1 t:$assert; "
        try:
            c = subprocess.run([_yosys(), "-q", "-p", base], cwd=d, capture_output=True, text=True, timeout=120)
            if c.returncode:
                why.append("does not compile (Yosys): " + " | ".join((c.stderr or c.stdout).strip().splitlines()[-4:]))
                return False, False
            p = subprocess.run([_yosys(), "-p", base + "sat -verify -prove-asserts -show-inputs chk"], cwd=d,
                               capture_output=True, text=True, timeout=300)
        except subprocess.TimeoutExpired:
            why.append("Yosys SAT gave no answer in time")
            return True, False
        if p.returncode:
            vals = re.findall(r"^\s*\\(\w+)\s+\S+\s+(\S+)\s+[01x]+\s*$", p.stdout, flags=re.M)
            why.append("SAT found inputs where an assertion is false for the correct design: " +
                       (", ".join(f"{n}=0x{v}" for n, v in vals) or (p.stderr or p.stdout)[-300:]))
        return True, p.returncode == 0


def grade_sva(reply, op, mutants):
    body = strip_think(reply)
    blocks = re.findall(r"```(?:systemverilog|verilog|sv|v)?\s*\n(.*?)```", body, flags=re.S)
    body = blocks[-1].strip() if blocks else body.strip()
    wrap = re.fullmatch(r"always\s*@\s*(?:\*|\(\s*\*\s*\))\s*begin\s*(.*?)\s*end", body, flags=re.S)
    if wrap:                                     # the statements go inside always @* already: a wrapper is a format slip
        body = wrap.group(1)
    if "assert" not in body or unsafe(body) or re.search(r"\b(assume|restrict|endmodule|module)\b", body):
        return {"compile": False, "formal": False, "score": 0.0, "errors": ["need assert statements only"]}
    ref = reference_of(op)
    why = []
    compiled, ok = prove_asserts(op, body, ref, why)
    caught, missed = 0, []
    if ok:
        for good, bad in mutants:
            assert good in ref, f"planted bug does not apply: {good}"
            hit = not prove_asserts(op, body, ref.replace(good, bad, 1))[1]
            caught += hit
            if not hit:
                missed.append(f"{good!r} -> {bad!r}")
    errors = ([f"missed {len(missed)} of {len(mutants)} planted bugs: " + "; ".join(missed)] if missed else []) if ok \
        else [("assertions do not compile: " if not compiled else "assertions are not true for the correct design: ")
              + "; ".join(why)]
    return {"compile": compiled, "formal": ok, "false_positive": compiled and not ok, "score": caught / len(mutants),
            "errors": errors}
