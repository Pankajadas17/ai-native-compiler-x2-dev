"""
Deterministic RTL checker (no LLM). Takes Verilog text for one eFPGA-side operator and decides pass/fail:
  1. text screen   - refuse `include, $readmem, $system, etc. (untrusted LLM text must not touch the filesystem)
  2. structure     - Yosys parses it, top module exists, ports match the spec exactly, no flip-flops, `check -assert` is clean
  3. function      - Yosys `eval` runs the circuit on test vectors; outputs are compared with a NumPy golden model

ML analogy: this is unit-testing a function. The spec is the docstring, `golden_*` is the reference implementation,
the vectors are the test inputs, and Yosys is the interpreter that actually runs the candidate.

Operators here are ASSUMED eFPGA-side ops (ReLU, saturating add, requantise). Their exact numeric conventions must be confirmed
with the X2 ABI owners; change OPS below when they are.
Evidence level: Yosys RTL evaluation vs NumPy golden (NOT nextpnr, NOT bitstream, NOT silicon).
"""
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

EVIDENCE_LEVEL = "yosys_rtl_evaluation_vs_numpy_golden (ASSUMED op conventions; NOT nextpnr, NOT silicon)"
MAX_VERILOG_CHARS = 20000
YOSYS_TIMEOUT_S = 120
REQUANT_M, REQUANT_S = 19, 10          # ASSUMED fixed-point scale: y = clip((acc*19 + 512) >> 10)


def golden_relu8(x):
    return np.maximum(x, 0)


def golden_add8_sat(a, b):
    return np.clip(a.astype(np.int64) + b.astype(np.int64), -128, 127)


def golden_requant(acc):
    return np.clip((acc.astype(np.int64) * REQUANT_M + (1 << (REQUANT_S - 1))) >> REQUANT_S, -128, 127)


def golden_x2_acc_step(acc_in, count, shift, neg):
    """One X2 recombination step (compiler/x2_pack.py recombine): acc +/- (count << shift), wrapping like 32-bit hardware."""
    v = count.astype(np.int64) << shift.astype(np.int64)
    s = acc_in.astype(np.int64) + np.where(neg.astype(np.int64) == 1, -v, v)
    return ((s + (1 << 31)) % (1 << 32)) - (1 << 31)


# ports: name -> (direction, width, signed)
OPS = {
    "relu8": {"top": "relu8", "inputs": {"x": 8}, "output": ("y", 8),
              "text": "y = max(x, 0) for signed 8-bit x.", "golden": lambda v: golden_relu8(v["x"])},
    "add8_sat": {"top": "add8_sat", "inputs": {"a": 8, "b": 8}, "output": ("y", 8),
                 "text": "y = clip(a + b, -128, 127) for signed 8-bit a, b (saturating add; the true sum needs 9 bits).",
                 "golden": lambda v: golden_add8_sat(v["a"], v["b"])},
    "requant_i32_i8": {"top": "requant_i32_i8", "inputs": {"acc": 32}, "output": ("y", 8),
                       "text": f"y = clip((acc*{REQUANT_M} + {1 << (REQUANT_S - 1)}) >> {REQUANT_S}, -128, 127) for signed 32-bit acc; "
                               "arithmetic shift (round half up); the product needs more than 32 bits.",
                       "golden": lambda v: golden_requant(v["acc"])},
    "x2_acc_step": {"top": "x2_acc_step", "inputs": {"acc_in": 32, "count": 14, "shift": 4, "neg": 1}, "output": ("acc_out", 32),
                    "unsigned": ("count", "shift", "neg"),
                    "text": "acc_out = acc_in + (neg ? -(count << shift) : (count << shift)), wrapping at 32 bits; acc_in and "
                            "acc_out signed 32-bit, count unsigned 14-bit (one X2 column count), shift unsigned 4-bit (0..15), "
                            "neg 1 bit. One step of rebuilding a layer output from X2 counts (sign bank, weight digit, input slice).",
                    "golden": lambda v: golden_x2_acc_step(v["acc_in"], v["count"], v["shift"], v["neg"])},
}
BANNED = re.compile(r"`include|\$readmem|\$system|\$fopen|\$fwrite|\$fscanf|\$dumpfile|\$value\$plusargs|`define\s+\w+\s*\(", re.I)


def describe_op(op):
    s = OPS[op]
    return {"op": op, "top_module": s["top"], "behaviour": s["text"], "combinational_only": True,
            "ports": [{"name": n, "dir": "input", "width": w, "signed": n not in s.get("unsigned", ())} for n, w in s["inputs"].items()]
                     + [{"name": s["output"][0], "dir": "output", "width": s["output"][1], "signed": True}],
            "convention": "ASSUMED - to be confirmed with the X2 ABI owners"}


def vectors_for(op, seed=0):
    """Corner cases + seeded random. Exhaustive for 8-bit single-input ops; dense for the rest."""
    s = OPS[op]
    rng = np.random.default_rng(seed)
    names = list(s["inputs"])
    if op == "relu8":
        return {"x": np.arange(-128, 128, dtype=np.int64)}
    if op == "add8_sat":
        edge = np.array([-128, -127, -64, -1, 0, 1, 63, 64, 126, 127], dtype=np.int64)
        a, b = np.meshgrid(edge, edge)
        ra, rb = rng.integers(-128, 128, 400), rng.integers(-128, 128, 400)
        return {"a": np.concatenate([a.ravel(), ra]), "b": np.concatenate([b.ravel(), rb])}
    if op == "x2_acc_step":
        lo, hi = -(2 ** 31), 2 ** 31 - 1
        acc_e = np.array([lo, lo + 1, -1, 0, 1, hi - 1, hi], dtype=np.int64)
        cnt_e = np.array([0, 1, 7200, 16383], dtype=np.int64)
        sh_e = np.array([0, 1, 4, 8, 12, 15], dtype=np.int64)
        A, C, S, N = (x.ravel() for x in np.meshgrid(acc_e, cnt_e, sh_e, np.array([0, 1]), indexing="ij"))
        n = 300
        return {"acc_in": np.concatenate([A, rng.integers(lo, hi, n, dtype=np.int64)]),
                "count": np.concatenate([C, rng.integers(0, 1 << 14, n)]),
                "shift": np.concatenate([S, rng.integers(0, 16, n)]),
                "neg": np.concatenate([N, rng.integers(0, 2, n)])}
    lo, hi = -(2 ** 31), 2 ** 31 - 1
    edge = np.array([lo, lo + 1, -100000, -1000, -54, -27, -1, 0, 1, 26, 27, 53, 54, 1000, 100000, hi - 1, hi], dtype=np.int64)
    near = np.array([(k * (1 << REQUANT_S) - (1 << (REQUANT_S - 1))) // REQUANT_M + d for k in (-128, -127, 0, 126, 127, 128) for d in (-1, 0, 1)], dtype=np.int64)
    rnd = np.concatenate([rng.integers(-3000, 3000, 300), rng.integers(lo, hi, 150, dtype=np.int64)])
    return {names[0]: np.concatenate([edge, near, rnd])}


def rounding_ties():
    """requant inputs where acc*M + 2^(S-1) is an exact multiple of 2^S: there "round half up" alone decides the result.
    Mutation testing (x2c eval mutation, 2026-11-24) found that no vector hit one, so a wrong rounding constant
    (acc*19 + 511) passed every vector; Yosys SAT gave the input where it differs (acc = 6656)."""
    inv = pow(REQUANT_M, -1, 1 << REQUANT_S)
    t = (-(1 << (REQUANT_S - 1)) * inv) % (1 << REQUANT_S)
    return np.array([t + k * (1 << REQUANT_S) for k in range(-8, 8)], dtype=np.int64)


def checker_vectors(op, seed=0):
    """The vectors check_rtl uses: vectors_for(op) plus the cases mutation testing showed were missing. vectors_for
    itself stays as it was, because recorded chip-chain and fabric simulations replay exactly those vectors."""
    vec = vectors_for(op, seed)
    if op == "requant_i32_i8":
        vec = {"acc": np.concatenate([vec["acc"], rounding_ties()])}
    return vec


def _yosys():
    exe = shutil.which("yowasp-yosys") or shutil.which("yosys")
    if not exe:                                     # venv not "activated": look next to this Python (Scripts\\ on Windows, bin/ elsewhere)
        for d in (Path(sys.executable).parent, Path(sys.executable).parent / "Scripts"):
            exe = shutil.which("yowasp-yosys", path=str(d))
            if exe:
                break
    if not exe:
        raise RuntimeError("Yosys not found: pip install yowasp-yosys (or install OSS CAD Suite)")
    return exe


def _run(args, cwd):
    return subprocess.run([_yosys(), *args], cwd=cwd, capture_output=True, text=True, timeout=YOSYS_TIMEOUT_S)


def _signed(v, w):
    v &= (1 << w) - 1
    return v - (1 << w) if v >> (w - 1) else v


_EVAL_BITS = re.compile(r"Eval result: \\\w+ = (\d+)'([01xXzZ]+)")
_EVAL_DEC = re.compile(r"Eval result: \\\w+ = (\d+)\.\s*$")


def parse_eval_results(stdout, width):
    """Yosys `eval -show` prints a result as <width>'<bits>, or, for a fully defined 32-bit value, as a plain decimal
    ('= 2147483647.'). Both forms -> [(width, bits)] in output order."""
    out = []
    for line in stdout.splitlines():
        m = _EVAL_BITS.search(line)
        if m:
            out.append((m.group(1), m.group(2)))
            continue
        m = _EVAL_DEC.search(line)
        if m:
            out.append((str(width), format(int(m.group(1)) & ((1 << width) - 1), f"0{width}b")))
    return out


# Fix hints for mistakes models make again and again. Each one is matched on the checker's error text AND on the
# submitted Verilog, so a hint only appears when that exact mistake is in the code. A hint never changes the verdict.
_NEG_LITERAL = re.compile(r"\b\d+\s*'\s*[sS]?[dDhHbBoO]\s*-\s*\w+")
FIX_HINTS = [
    ("negative_sized_literal",
     re.compile(r"unexpected '-'.*TOK_BASED_CONSTVAL"), _NEG_LITERAL,
     "A sized literal cannot have a minus sign after the base: {found} is a syntax error in Verilog. Put the minus in "
     "front of the whole literal (-8'sd5, not 8'sd-5). The most negative 8-bit value is -8'sd128 or 8'sh80."),
    ("multiple_drivers",
     re.compile(r"multiple conflicting drivers|Driver-driver conflict"), re.compile(r"\b(always|assign)\b"),
     "A signal is driven from more than one place (for example assigned both in always @(posedge clk) and in "
     "always @(*) or an assign). Every signal needs exactly one driver: compute it in one always block or one assign."),
]


def fix_hints(errors, verilog):
    """Hints for the known mistakes found in this submission (an empty list when none matches)."""
    text = "\n".join(str(e) for e in errors or [])
    out = []
    for _name, err_re, code_re, hint in FIX_HINTS:
        m = code_re.search(verilog or "")
        if err_re.search(text) and m:
            out.append(hint.format(found=re.sub(r"\s+", "", m.group(0))))
    return out


def try_vectors(op, inputs=None, n=16, seed=1):
    """Inputs for A2's test tool: the agent's own list of {port: value}, or a small default set: corner values plus
    random ones from a DIFFERENT seed than the final checker, so passing the test is not passing the grading set."""
    s = OPS[op]
    names = list(s["inputs"])
    if inputs:
        if not isinstance(inputs, list) or len(inputs) > 64:
            raise ValueError("inputs must be a list of at most 64 {port: integer} objects")
        out = {k: [] for k in names}
        for row in inputs:
            if not isinstance(row, dict) or set(row) != set(names):
                raise ValueError(f"each input must give exactly the ports {names}")
            for k in names:
                w = s["inputs"][k]
                lo, hi = (0, (1 << w) - 1) if k in s.get("unsigned", ()) else (-(1 << (w - 1)), (1 << (w - 1)) - 1)
                v = int(row[k])
                if not lo <= v <= hi:
                    raise ValueError(f"{k}={v} is outside {lo}..{hi}")
                out[k].append(v)
        return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}
    full = vectors_for(op, seed=seed)
    m = len(next(iter(full.values())))
    rng = np.random.default_rng(seed + 100)
    pick = np.unique(np.r_[np.arange(min(n // 2, m)), rng.choice(m, size=min(n - n // 2, m), replace=False)])
    return {k: np.asarray(v)[pick] for k, v in full.items()}


def check_rtl(op, verilog, vectors=None, show=0):
    """Returns {status: pass|fail, stage: screen|structure|function, errors: [...], ...}. Never raises on bad Verilog.
    vectors: other test inputs (A2's test tool); show: also return the first `show` results (inputs, expected, got)."""
    if op not in OPS:
        return {"status": "fail", "stage": "screen", "errors": [f"unknown op '{op}'; known: {sorted(OPS)}"]}
    if not isinstance(verilog, str) or not verilog.strip():
        return {"status": "fail", "stage": "screen", "errors": ["verilog must be a non-empty string"]}
    if len(verilog) > MAX_VERILOG_CHARS or BANNED.search(verilog):
        return {"status": "fail", "stage": "screen", "errors": ["verilog rejected: too long or uses include/file/system constructs"]}
    s = OPS[op]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "dut.v").write_text(verilog, encoding="utf-8")
        try:
            r = _run(["-p", f"read_verilog -sv dut.v; hierarchy -check -top {s['top']}; proc; opt_clean; check -assert; write_json dut.json"], d)
        except subprocess.TimeoutExpired:
            return {"status": "fail", "stage": "structure", "errors": ["yosys timed out"]}
        if r.returncode != 0:
            errs = [l.strip() for l in (r.stdout + r.stderr).splitlines() if re.search(r"ERROR|Warning: .*(driver|loop)|syntax", l)]
            out = {"status": "fail", "stage": "structure", "errors": (errs or ["yosys failed"])[:6]}
            hints = fix_hints(out["errors"], verilog)
            return {**out, "hints": hints} if hints else out
        mod = json.loads(Path(d, "dut.json").read_text())["modules"].get(s["top"])
        if mod is None:
            return {"status": "fail", "stage": "structure", "errors": [f"top module '{s['top']}' not found"]}
        want = {**{n: ("input", w) for n, w in s["inputs"].items()}, s["output"][0]: ("output", s["output"][1])}
        got = {n: (p["direction"], len(p["bits"])) for n, p in mod["ports"].items()}
        if got != want:
            return {"status": "fail", "stage": "structure", "errors": [f"ports must be exactly {want}, got {got}"]}
        seq = sorted({c["type"] for c in mod["cells"].values() if c["type"].startswith(("$dff", "$adff", "$sdff", "$dlatch", "$mem"))})
        if seq:
            return {"status": "fail", "stage": "structure", "errors": [f"combinational module expected; found state elements {seq}"]}

        vec = checker_vectors(op) if vectors is None else vectors
        n = len(next(iter(vec.values())))
        oname, owidth = s["output"]
        lines = ["read_verilog -sv dut.v", f"hierarchy -top {s['top']}", "proc", "opt"]
        for i in range(n):
            sets = " ".join(f"-set {k} {s['inputs'][k]}'b{(int(vec[k][i]) & ((1 << s['inputs'][k]) - 1)):0{s['inputs'][k]}b}" for k in s["inputs"])
            lines.append(f"eval {sets} -show {oname}")
        Path(d, "run.ys").write_text("\n".join(lines) + "\n")
        try:
            r = _run(["-s", "run.ys"], d)
        except subprocess.TimeoutExpired:
            return {"status": "fail", "stage": "function", "errors": ["evaluation timed out"]}
        found = parse_eval_results(r.stdout, owidth)
        if r.returncode != 0 or len(found) != n:
            return {"status": "fail", "stage": "function", "errors": [f"could not evaluate all vectors ({len(found)}/{n})"]}
        gold = s["golden"](vec)
        bad, table = [], []
        for i, (w, bits) in enumerate(found):
            got = f"undefined ({bits})" if set(bits) - {"0", "1"} else _signed(int(bits, 2), int(w))
            row = {"inputs": {k: int(vec[k][i]) for k in vec}, "expected": int(gold[i]), "got": got}
            if got != int(gold[i]):
                bad.append(row)
            if i < show:
                table.append(row)
        extra = {"results": table} if show else {}
        if bad:
            return {"status": "fail", "stage": "function", "errors": [f"{len(bad)}/{n} vectors differ from the golden model"],
                    "mismatches": bad[:4], "vectors": n, **extra}
        return {"status": "pass", "stage": "function", "errors": [], "vectors": n, "evidence_level": EVIDENCE_LEVEL, **extra}
