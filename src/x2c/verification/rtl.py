"""Merged modules: rtl_check, netsim, rtl_bench, formal."""
import json
import numpy as np
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from x2c import paths


# ====================================================================================================
# rtl_check: Deterministic RTL checker (no LLM). Takes Verilog text for one eFPGA-side operator and decides pass/fail:
# ====================================================================================================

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


def golden_max8(a, b):
    return np.maximum(a.astype(np.int64), b.astype(np.int64))


def golden_x2_acc_step(acc_in, count, shift, neg):
    """One X2 recombination step (compiler/x2.py recombine): acc +/- (count << shift), wrapping like 32-bit hardware."""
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
    "max8": {"top": "max8", "inputs": {"a": 8, "b": 8}, "output": ("y", 8),
             "text": "y = max(a, b) for signed 8-bit a, b: the building block of max pooling (a 2 x 2 max pool is a tree "
                     "of three of these). Signed comparison: -1 is smaller than 0.",
             "golden": lambda v: golden_max8(v["a"], v["b"])},
    "x2_acc_step": {"top": "x2_acc_step", "inputs": {"acc_in": 32, "count": 14, "shift": 4, "neg": 1}, "output": ("acc_out", 32),
                    "unsigned": ("count", "shift", "neg"),
                    "text": "acc_out = acc_in + (neg ? -(count << shift) : (count << shift)), wrapping at 32 bits; acc_in and "
                            "acc_out signed 32-bit, count unsigned 14-bit (one X2 column count), shift unsigned 4-bit (0..15), "
                            "neg 1 bit. One step of rebuilding a layer output from X2 counts (sign bank, weight digit, input slice).",
                    "golden": lambda v: golden_x2_acc_step(v["acc_in"], v["count"], v["shift"], v["neg"])},
}
BANNED = re.compile(r"`include|\$readmem|\$system|\$fopen|\$fwrite|\$fscanf|\$dumpfile|\$value\$plusargs|`define\s+\w+\s*\(", re.I)


def _spec(op, kind="fabric"):
    """The spec of an operator x2c has a reference for (OPS / BENCH_OPS), or of a gap only A2 writes (gap_circuits)."""
    own = OPS if kind == "fabric" else BENCH_OPS
    if op in own:
        return own[op]
    from x2c.verification.gap_circuits import GAPS
    return GAPS[op] if op in GAPS and GAPS[op]["kind"] == kind else None


def describe_op(op):
    s = _spec(op)
    return {"op": op, "top_module": s["top"], "behaviour": s["text"], "combinational_only": True,
            "ports": [{"name": n, "dir": "input", "width": w, "signed": n not in s.get("unsigned", ())} for n, w in s["inputs"].items()]
                     + [{"name": s["output"][0], "dir": "output", "width": s["output"][1], "signed": True}],
            "convention": "ASSUMED - to be confirmed with the X2 ABI owners"}


def vectors_for(op, seed=0):
    """Corner cases + seeded random. Exhaustive for 8-bit single-input ops; dense for the rest."""
    s = _spec(op)
    if "vectors" in s:
        return s["vectors"](seed)
    rng = np.random.default_rng(seed)
    names = list(s["inputs"])
    if op == "relu8":
        return {"x": np.arange(-128, 128, dtype=np.int64)}
    if op == "max8":                    # 2^16 pairs: every input, exhaustive
        a, b = np.meshgrid(np.arange(-128, 128, dtype=np.int64), np.arange(-128, 128, dtype=np.int64))
        return {"a": a.ravel(), "b": b.ravel()}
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


_WRONG_VALUES = re.compile(r"differ from the golden model")
FIX_HINTS += [
    ("registered_outputs",
     _WRONG_VALUES, re.compile(r"\boutput\s+reg\b[^;]*?\b(count|empty|full|dout|q)\b"),
     "Outputs are compared right after the clock edge, so they must show the state AFTER this cycle's update. You made "
     "'{found}' a register assigned in the clocked block from the OLD state, so it is one cycle late. Keep the state "
     "in internal registers and drive the outputs combinationally from them, e.g. assign count = n; "
     "assign empty = (n == 0); assign dout = mem[rd];"),
    ("same_register_updated_twice",
     _WRONG_VALUES, None,
     "'{found}' is updated in two separate if-statements in the same clock edge (one +1, one -1). With non-blocking "
     "assignments only the LAST one takes effect, so when both happen in the same cycle (e.g. push and pop together) "
     "one update is lost. Compute both conditions first (e.g. wire do_push, do_pop) and update it in ONE statement: "
     "n <= n + do_push - do_pop;"),
]
_SELF_UPDATE = re.compile(r"\b(\w+)\s*<=\s*\1\s*[+-]")


def _updated_twice(verilog):
    """A register with two or more separate 'r <= r +/- ...' updates (the push+pop counter mistake)."""
    names = _SELF_UPDATE.findall(verilog or "")
    twice = [n for n in dict.fromkeys(names) if names.count(n) >= 2 and not re.search(r"(ptr|wr|rd|addr)", n)]
    return twice[0] if twice else None


def fix_hints(errors, verilog):
    """Hints for the known mistakes found in this submission (an empty list when none matches)."""
    text = "\n".join(str(e) for e in errors or [])
    out = []
    for name, err_re, code_re, hint in FIX_HINTS:
        if not err_re.search(text):
            continue
        if name == "same_register_updated_twice":
            found = _updated_twice(verilog)
        else:
            m = code_re.search(verilog or "")
            found = (m.group(1) if m.groups() else re.sub(r"\s+", "", m.group(0))) if m else None
        if found:
            out.append(hint.format(found=found))
    return out


def _int_value(x):
    """An input value from the model: an integer, or a string in decimal or hex ("0x7FFFFFFF", "-0x80000000").
    Hex strings let the model avoid long decimal digit runs, which some providers' content filters cut out."""
    if isinstance(x, bool):
        raise ValueError(f"not an integer: {x!r}")
    if isinstance(x, int):
        return x
    if isinstance(x, str):
        return int(x.replace("_", "").strip(), 0)
    raise ValueError(f"not an integer: {x!r}")


def try_vectors(op, inputs=None, n=16, seed=1):
    """Inputs for A2's test tool: the agent's own list of {port: value}, or a small default set: corner values plus
    random ones from a DIFFERENT seed than the final checker, so passing the test is not passing the grading set."""
    s = _spec(op)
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
                v = _int_value(row[k])
                if not lo <= v <= hi:
                    raise ValueError(f"{k}={v} is outside {lo}..{hi}")
                out[k].append(v)
        return {k: np.asarray(v, dtype=np.int64) for k, v in out.items()}
    full = vectors_for(op, seed=seed)
    m = len(next(iter(full.values())))
    rng = np.random.default_rng(seed + 100)
    pick = np.unique(np.r_[np.arange(min(n // 2, m)), rng.choice(m, size=min(n - n // 2, m), replace=False)])
    return {k: np.asarray(v)[pick] for k, v in full.items()}


def icarus_errors(verilog):
    """What Icarus Verilog cannot read (Yosys is more lenient: it takes a memory named `table`, a reserved word), or []."""
    if not shutil.which("iverilog"):
        return []
    with tempfile.TemporaryDirectory() as d:
        Path(d, "dut.v").write_text(verilog, encoding="utf-8")
        r = subprocess.run(["iverilog", "-g2012", "-t", "null", "dut.v"], cwd=d, capture_output=True, text=True, timeout=60)
    if r.returncode == 0:
        return []
    lines = [l.strip() for l in r.stderr.splitlines() if l.strip()][:3]
    return ["a second simulator (Icarus) cannot read this: " + "; ".join(lines) + ". Look at the first line it names: a common cause "
            "is a name that is a reserved word of Verilog (table, reg, buf, ...)"]


def check_rtl(op, verilog, vectors=None, show=0):
    """Returns {status: pass|fail, stage: screen|structure|function, errors: [...], ...}. Never raises on bad Verilog.
    vectors: other test inputs (A2's test tool); show: also return the first `show` results (inputs, expected, got)."""
    if _spec(op) is None:
        return {"status": "fail", "stage": "screen", "errors": [f"unknown op '{op}'; known: {sorted(OPS)}"]}
    if not isinstance(verilog, str) or not verilog.strip():
        return {"status": "fail", "stage": "screen", "errors": ["verilog must be a non-empty string"]}
    if len(verilog) > MAX_VERILOG_CHARS or BANNED.search(verilog):
        return {"status": "fail", "stage": "screen", "errors": ["verilog rejected: too long or uses include/file/system constructs"]}
    s = _spec(op)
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
        if op not in OPS and op not in BENCH_OPS and (bad := icarus_errors(verilog)):      # a circuit x2c flow simulates in Icarus
            return {"status": "fail", "stage": "structure", "errors": bad}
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


# ====================================================================================================
# netsim: Cycle-accurate simulation of a Yosys gate netlist in Python, so clocked designs (registers, memories) can be checked with
# ====================================================================================================

LOWER = "proc; flatten; memory; opt -fast; async2sync; techmap; opt -fast; dffunmap; opt_clean"

_UNARY = {"$_NOT_": lambda a: ~a, "$_BUF_": lambda a: a}
_BINARY = {"$_AND_": lambda a, b: a & b, "$_OR_": lambda a, b: a | b, "$_XOR_": lambda a, b: a ^ b,
           "$_NAND_": lambda a, b: ~(a & b), "$_NOR_": lambda a, b: ~(a | b), "$_XNOR_": lambda a, b: ~(a ^ b),
           "$_ANDNOT_": lambda a, b: a & ~b, "$_ORNOT_": lambda a, b: a | ~b}
FLOPS = ("$_DFF_P_", "$_DFF_N_")
LATCHES = ("$_DLATCH", "$_SR_", "$_DFFSR", "$_DLATCHSR", "$_ALDFF", "$_DFFE", "$_SDFF", "$_DFF_")


class NetlistError(ValueError):
    """The netlist uses something this simulator does not model (a latch, a second clock, an unknown cell)."""


class Netlist:
    def __init__(self, netlist_json, top, clock="clk"):
        mod = json.loads(netlist_json)["modules"][top] if isinstance(netlist_json, str) else netlist_json["modules"][top]
        self.ports = {n: (p["direction"], p["bits"]) for n, p in mod["ports"].items()}
        self.clock_bit = self.ports[clock][1][0] if clock in self.ports else None
        self.gates, self.flops = [], []
        for name, c in mod["cells"].items():
            t, con = c["type"], c["connections"]
            if t == "$_DFF_P_":
                if self.clock_bit is None or con["C"][0] != self.clock_bit:
                    raise NetlistError(f"flip-flop {name} is not clocked by the '{clock}' input")
                self.flops.append((con["D"][0], con["Q"][0]))
            elif t == "$_DFF_N_":
                raise NetlistError(f"flip-flop {name} is clocked on the falling edge; use posedge {clock} only")
            elif t in _UNARY:
                self.gates.append((t, (con["A"][0],), con["Y"][0]))
            elif t in _BINARY:
                self.gates.append((t, (con["A"][0], con["B"][0]), con["Y"][0]))
            elif t == "$_MUX_":
                self.gates.append((t, (con["A"][0], con["B"][0], con["S"][0]), con["Y"][0]))
            elif t == "$_FF_":
                raise NetlistError(f"{name} stores a value without the '{clock}' edge (a latch, e.g. an always @(*) that "
                                   "does not assign in every branch); every register must be clocked by posedge clk")
            elif t == "$scopeinfo":
                continue                                         # hierarchy metadata kept by `flatten`: no logic
            elif t.startswith(LATCHES):
                raise NetlistError(f"{name} is a {t}: latches and asynchronous set/reset flops are not allowed")
            else:
                raise NetlistError(f"cell {name} has type {t}, which the simulator does not model")
        self.gates = self._topo(self.gates, {q for _, q in self.flops})

    @staticmethod
    def _topo(gates, state_bits):
        """Order the gates so every gate comes after the gates driving its inputs (a combinational loop is an error)."""
        driver = {y: i for i, (_, _, y) in enumerate(gates)}
        order, mark = [], [0] * len(gates)
        for start in range(len(gates)):
            stack = [(start, False)]
            while stack:
                i, done = stack.pop()
                if done:
                    if mark[i] != 2:
                        mark[i] = 2
                        order.append(gates[i])
                    continue
                if mark[i] == 2:
                    continue
                if mark[i] == 1:
                    raise NetlistError("combinational loop in the design")
                mark[i] = 1
                stack.append((i, True))
                for b in gates[i][1]:
                    j = driver.get(b) if isinstance(b, int) and b not in state_bits else None
                    if j is not None and mark[j] != 2:
                        if mark[j] == 1:
                            raise NetlistError("combinational loop in the design")
                        stack.append((j, False))
        return order

    def _eval(self, val):
        for t, ins, y in self.gates:
            a = [val[b] if isinstance(b, int) else self._const(b, val) for b in ins]
            if t == "$_MUX_":
                val[y] = np.where(a[2], a[1], a[0])
            elif t in _BINARY:
                val[y] = _BINARY[t](a[0], a[1])
            else:
                val[y] = _UNARY[t](a[0])

    @staticmethod
    def _const(b, val):
        n = len(next(iter(val.values()))) if val else 1
        if b == "1":
            return np.ones(n, dtype=bool)
        return np.zeros(n, dtype=bool)                       # "0", and undriven "x"/"z" read as 0

    def run(self, inputs, cycles, lanes, init_seed=0, clocked=True):
        """inputs: {port: int array [cycles, lanes]} (two's complement for signed). Flops start at random values (so a
        design that forgets its reset is caught). Returns {output port: int array [cycles, lanes]} (unsigned bit
        patterns), read after each rising edge with that cycle's inputs still applied (combinational designs: no edge)."""
        rng = np.random.default_rng(init_seed)
        val = {}
        state = {q: rng.integers(0, 2, lanes).astype(bool) for _, q in self.flops}
        outs = {n: np.zeros((cycles, lanes), dtype=np.int64) for n, (d, _) in self.ports.items() if d == "output"}
        for t in range(cycles):
            for n, (d, bits) in self.ports.items():
                if d != "input" or (self.clock_bit is not None and bits == [self.clock_bit]):
                    continue
                word = np.asarray(inputs[n][t], dtype=np.int64)
                for i, b in enumerate(bits):
                    if isinstance(b, int):
                        val[b] = ((word >> i) & 1).astype(bool)
            if clocked and self.flops:
                val.update(state)
                self._eval(val)                              # settle with the old state, then the clock rises
                state = {q: val[d].copy() if isinstance(d, int) else self._const(d, val) for d, q in self.flops}
            val.update(state)
            self._eval(val)
            for n in outs:
                word = np.zeros(lanes, dtype=np.int64)
                for i, b in enumerate(self.ports[n][1]):
                    bit = val[b] if isinstance(b, int) else self._const(b, val)
                    word |= bit.astype(np.int64) << i
                outs[n][t] = word
        return outs


# ====================================================================================================
# rtl_bench: A2 benchmark designs: bigger, real-world style blocks, including CLOCKED ones (registers, memory), checked by code.
# ====================================================================================================

EVIDENCE_LEVEL__bench = "yosys_gate_netlist_simulated_in_python_vs_python_golden (NOT nextpnr, NOT silicon)"
LANES, CYCLES = 96, 48
MAX_MISMATCHES = 8          # shown to the model: every wrong output at least once, then more examples of each


def _s(v, w):
    """Two's-complement value of a w-bit pattern."""
    v = np.asarray(v, dtype=np.int64) & ((1 << w) - 1)
    return np.where(v >> (w - 1), v - (1 << w), v)


# ------------------------------------------------------------------ alu8 (combinational)
ALU_OPS = ("add", "sub", "and", "or", "xor", "slt", "shl", "sra")


def golden_alu8(i):
    a, b, op = _s(i["a"], 8), _s(i["b"], 8), i["op"]
    sh = i["b"] & 7
    y = np.select([op == 0, op == 1, op == 2, op == 3, op == 4, op == 5, op == 6, op == 7],
                  [a + b, a - b, a & b, a | b, a ^ b, (a < b).astype(np.int64), a << sh, a >> sh])
    return {"y": y & 0xFF}, {"y": np.ones_like(y, dtype=bool)}


def stim_alu8(rng):
    edge = np.array([-128, -127, -1, 0, 1, 2, 7, 8, 63, 64, 126, 127])
    a, b, op = np.meshgrid(edge, edge, np.arange(8), indexing="ij")
    n = 600
    return {"a": np.concatenate([a.ravel(), rng.integers(-128, 128, n)]) & 0xFF,
            "b": np.concatenate([b.ravel(), rng.integers(-128, 128, n)]) & 0xFF,
            "op": np.concatenate([op.ravel(), rng.integers(0, 8, n)])}


# ------------------------------------------------------------------ mac8 (clocked)
def golden_mac8(i):
    cyc, lanes = i["rst"].shape
    acc = np.zeros(lanes, dtype=np.int64)
    out = np.zeros((cyc, lanes), dtype=np.int64)
    for t in range(cyc):
        prod = _s(i["a"][t], 8) * _s(i["b"][t], 8)
        nxt = np.where(i["en"][t] == 1, acc + prod, acc)
        nxt = np.where((i["rst"][t] == 1) | (i["clr"][t] == 1), 0, nxt)
        acc = _s(nxt, 32)
        out[t] = acc & 0xFFFFFFFF
    return {"acc": out}, {"acc": np.ones_like(out, dtype=bool)}


def stim_mac8(rng, cycles=CYCLES, lanes=LANES):
    rst = (rng.random((cycles, lanes)) < 0.03).astype(np.int64)
    rst[0] = 1
    a = rng.integers(-128, 128, (cycles, lanes))
    b = rng.integers(-128, 128, (cycles, lanes))
    a[:, :8], b[:, :8] = -128, -128                           # largest products: the accumulator must be wide
    a[:, 8:12], b[:, 8:12] = -128, 127
    return {"rst": rst, "en": (rng.random((cycles, lanes)) < 0.8).astype(np.int64),
            "clr": (rng.random((cycles, lanes)) < 0.06).astype(np.int64), "a": a & 0xFF, "b": b & 0xFF}


# ------------------------------------------------------------------ fifo4x8 (clocked, stores data)
DEPTH = 4


def golden_fifo4x8(i):
    cyc, lanes = i["rst"].shape
    out = {k: np.zeros((cyc, lanes), dtype=np.int64) for k in ("dout", "empty", "full", "count")}
    care = {k: np.ones((cyc, lanes), dtype=bool) for k in out}
    queues = [[] for _ in range(lanes)]
    for t in range(cyc):
        for l in range(lanes):
            q = queues[l]
            if i["rst"][t, l]:
                q.clear()
            else:
                do_pop = i["pop"][t, l] and len(q) > 0
                do_push = i["push"][t, l] and (len(q) < DEPTH or do_pop)
                if do_pop:
                    q.pop(0)
                if do_push:
                    q.append(int(i["din"][t, l]))
            out["count"][t, l] = len(q)
            out["empty"][t, l] = int(len(q) == 0)
            out["full"][t, l] = int(len(q) == DEPTH)
            out["dout"][t, l] = q[0] if q else 0
            care["dout"][t, l] = bool(q)                       # dout is "don't care" while the FIFO is empty
    return out, care


def stim_fifo4x8(rng, cycles=CYCLES, lanes=LANES):
    rst = (rng.random((cycles, lanes)) < 0.02).astype(np.int64)
    rst[0] = 1
    phase = (np.arange(cycles)[:, None] // 8) % 2              # alternate push-heavy and pop-heavy phases: full and empty
    p_push = np.where(phase == 0, 0.85, 0.25)
    p_pop = np.where(phase == 0, 0.2, 0.8)
    return {"rst": rst, "push": (rng.random((cycles, lanes)) < p_push).astype(np.int64),
            "pop": (rng.random((cycles, lanes)) < p_pop).astype(np.int64), "din": rng.integers(0, 256, (cycles, lanes))}


# ------------------------------------------------------------------ the suite
BENCH_OPS = {
    "alu8": {"top": "alu8", "clocked": False,
             "inputs": {"a": (8, True), "b": (8, True), "op": (3, False)}, "outputs": {"y": (8, True)},
             "text": ("8-bit ALU, combinational. a and b are signed 8-bit. op selects: 0 add (a+b), 1 sub (a-b), 2 and, "
                      "3 or, 4 xor, 5 slt (1 if a < b as signed numbers, else 0), 6 shl (a << b[2:0]), "
                      "7 sra (a >>> b[2:0], arithmetic shift right). Results wrap to 8 bits."),
             "golden": golden_alu8, "stimulus": stim_alu8},
    "mac8": {"top": "mac8", "clocked": True,
             "inputs": {"clk": (1, False), "rst": (1, False), "en": (1, False), "clr": (1, False),
                        "a": (8, True), "b": (8, True)}, "outputs": {"acc": (32, True)},
             "text": ("Signed multiply-accumulate. On each rising edge of clk: if rst or clr, acc becomes 0; otherwise if "
                      "en, acc becomes acc + a*b (a, b signed 8-bit, product 16-bit signed, acc signed 32-bit, wraps); "
                      "otherwise acc keeps its value. rst is synchronous and active high. acc is a register output."),
             "golden": golden_mac8, "stimulus": stim_mac8},
    "fifo4x8": {"top": "fifo4x8", "clocked": True,
                "inputs": {"clk": (1, False), "rst": (1, False), "push": (1, False), "pop": (1, False),
                           "din": (8, False)},
                "outputs": {"dout": (8, False), "empty": (1, False), "full": (1, False), "count": (3, False)},
                "text": ("4-entry FIFO of 8-bit values, first in first out. On each rising edge of clk: if rst "
                         "(synchronous, active high) the FIFO becomes empty. Otherwise a pop happens if pop is 1 and the "
                         "FIFO is not empty, and a push of din happens if push is 1 and the FIFO is not full OR a pop "
                         "happens in the same cycle; both may happen together. A push or pop that does not happen (push while full "
                         "without a pop, pop while empty) changes nothing: count goes up only for a push that happens and "
                         "down only for a pop that happens. Outputs (from the current contents, not "
                         "registered separately): count = number of entries (0-4), empty = (count == 0), "
                         "full = (count == 4), dout = the oldest entry (its value is not checked while empty). It is a "
                         "first-word fall-through (show-ahead) FIFO: dout shows the oldest entry immediately, with no "
                         "read latency, so right after a push into an empty FIFO dout already equals that value."),
                "golden": golden_fifo4x8, "stimulus": stim_fifo4x8},
}


def describe_bench(op):
    s = _spec(op, "bench")
    ports = [{"name": n, "dir": "input", "width": w, "signed": sg} for n, (w, sg) in s["inputs"].items()]
    ports += [{"name": n, "dir": "output", "width": w, "signed": sg} for n, (w, sg) in s["outputs"].items()]
    return {"op": op, "top_module": s["top"], "behaviour": s["text"], "clocked": s["clocked"], "ports": ports,
            "timing": (s.get("timing") or TIMING if s["clocked"] else "combinational only: no clock, registers or latches")}


TIMING = ("Registers change only on the rising edge of clk; rst is synchronous and active high; registers start at random "
          "values, so reset everything the outputs depend on. Test protocol, every cycle: the inputs are applied, the "
          "clock rises, then the outputs are compared (that cycle's inputs still applied). So an output that depends "
          "only on registers must already show the effect of this cycle's push/pop/en/clr.")


def _yosys_run(args, cwd):
    return subprocess.run([_yosys(), *args], cwd=cwd, capture_output=True, text=True, timeout=YOSYS_TIMEOUT_S)


def check_bench(op, verilog, seed=0):
    """Returns {status: pass|fail, stage: screen|structure|function, errors: [...], ...}. Never raises on bad Verilog."""
    if _spec(op, "bench") is None:
        return {"status": "fail", "stage": "screen", "errors": [f"unknown design '{op}'; known: {sorted(BENCH_OPS)}"]}
    if not isinstance(verilog, str) or not verilog.strip():
        return {"status": "fail", "stage": "screen", "errors": ["verilog must be a non-empty string"]}
    if len(verilog) > MAX_VERILOG_CHARS or BANNED.search(verilog):
        return {"status": "fail", "stage": "screen", "errors": ["verilog rejected: too long or uses include/file/system constructs"]}
    s = _spec(op, "bench")
    with tempfile.TemporaryDirectory() as d:
        Path(d, "dut.v").write_text(verilog, encoding="utf-8")
        try:
            # check -assert right after proc: later optimisation silently "resolves" a signal with two drivers
            r = _yosys_run(["-p", f"read_verilog -sv dut.v; hierarchy -check -top {s['top']}; proc; check -assert; "
                                  f"{LOWER}; check -assert; write_json net.json"], d)
        except subprocess.TimeoutExpired:
            return {"status": "fail", "stage": "structure", "errors": ["yosys timed out"]}
        if r.returncode != 0:
            errs = [l.strip() for l in (r.stdout + r.stderr).splitlines() if re.search(r"ERROR|Warning: .*(driver|loop)|syntax", l)]
            out = {"status": "fail", "stage": "structure", "errors": (errs or ["yosys failed"])[:6]}
            hints = fix_hints(out["errors"], verilog)
            return {**out, "hints": hints} if hints else out
        if op not in OPS and op not in BENCH_OPS and (bad := icarus_errors(verilog)):      # a circuit x2c flow simulates in Icarus
            return {"status": "fail", "stage": "structure", "errors": bad}
        net = Path(d, "net.json").read_text()
    import json
    mod = json.loads(net)["modules"].get(s["top"])
    if mod is None:
        return {"status": "fail", "stage": "structure", "errors": [f"top module '{s['top']}' not found"]}
    want = {**{n: ("input", w) for n, (w, _) in s["inputs"].items()}, **{n: ("output", w) for n, (w, _) in s["outputs"].items()}}
    got = {n: (p["direction"], len(p["bits"])) for n, p in mod["ports"].items()}
    if got != want:
        return {"status": "fail", "stage": "structure", "errors": [f"ports must be exactly {want}, got {got}"]}
    try:
        nl = Netlist(net, s["top"])
    except NetlistError as e:
        return {"status": "fail", "stage": "structure", "errors": [str(e)]}
    if not s["clocked"] and nl.flops:
        return {"status": "fail", "stage": "structure", "errors": [f"combinational module expected; found {len(nl.flops)} flip-flops"]}

    rng = np.random.default_rng(seed)
    stim = s["stimulus"](rng)
    if s["clocked"]:
        cycles, lanes = next(iter(stim.values())).shape
        got_out = nl.run(stim, cycles, lanes, init_seed=seed + 1)
    else:
        lanes = len(next(iter(stim.values())))
        got_out = {k: v for k, v in nl.run({k: v[None, :] for k, v in stim.items()}, 1, lanes, clocked=False).items()}
        stim = {k: v[None, :] for k, v in stim.items()}
    want_out, care = s["golden"](stim)
    checked, wrong_per_output, cands = 0, {}, {}
    for name, (w, sg) in s["outputs"].items():
        exp, act, m = want_out[name] & ((1 << w) - 1), got_out[name], care[name]
        checked += int(m.sum())
        diff = (exp != act) & m
        if diff.any():
            wrong_per_output[name] = int(diff.sum())
            conv = (lambda v, w=w: int(_s(v, w))) if sg else int
            cands[name] = [(name, int(t), int(l), conv(exp[t, l]), conv(act[t, l]))
                           for t, l in list(zip(*np.nonzero(diff)))[:MAX_MISMATCHES]]
    bad = []
    while len(bad) < MAX_MISMATCHES and any(cands.values()):   # round robin: every wrong output shown, then more of each
        for name in list(cands):
            if cands[name] and len(bad) < MAX_MISMATCHES:
                name, t, l, e, g = cands[name].pop(0)
                row = {"cycle": t, "output": name, "expected": e, "got": g,
                       "inputs_this_cycle": {k: int(v[t, l]) for k, v in stim.items() if k != "clk"}}
                if s["clocked"] and t:
                    row["earlier_cycles"] = [{"cycle": u, **{k: int(v[u, l]) for k, v in stim.items() if k != "clk"}}
                                             for u in range(max(0, t - 3), t)]
                bad.append(row)
    n_wrong = int(sum(((want_out[n] & ((1 << w) - 1)) != got_out[n])[care[n]].sum() for n, (w, _) in s["outputs"].items()))
    if n_wrong:
        out = {"status": "fail", "stage": "function",
               "errors": [f"{n_wrong}/{checked} checked output values differ from the golden model"],
               "wrong_per_output": wrong_per_output, "mismatches": bad, "evidence_level": EVIDENCE_LEVEL__bench}
        if s["clocked"]:
            out["how_to_read"] = ("cycle = test cycle (0 = first); inputs_this_cycle were applied, then the clock rose, "
                                  "then the output was read; earlier_cycles = the inputs of up to 3 cycles before it in "
                                  "the same test sequence; wrong_per_output = how many values of each output are wrong")
            when = when_wrong(stim, want_out, got_out, care, s["outputs"])
            if when:
                out["when_wrong"] = when
        hints = fix_hints(out["errors"], verilog)
        if hints:
            out["hints"] = hints
        return out
    return {"status": "pass", "stage": "function", "errors": [], "vectors": checked,
            "flip_flops": len(nl.flops), "gates": len(nl.gates), "evidence_level": EVIDENCE_LEVEL__bench}


def when_wrong(stim, want_out, got_out, care, outputs):
    """For a clocked design: the situation in which most wrong values happen, from the 1-bit inputs of that cycle and
    the 1-bit outputs the golden model had just before it (e.g. 'push=1, pop=1, and before the edge full=1'). It says
    WHERE the design is wrong, not how to fix it, so it fits any design. None when there is no clear pattern."""
    bits_in = [k for k, v in stim.items() if k not in ("clk", "rst") and v.size and int(v.max()) <= 1 and int(v.min()) >= 0]
    bits_out = [n for n, (w, _) in outputs.items() if w == 1]
    first = next(iter(stim.values()))
    if first.shape[0] < 2 or not (bits_in or bits_out):
        return None
    wrong = np.zeros(first.shape, bool)
    for n, (w, _) in outputs.items():
        wrong |= ((want_out[n] & ((1 << w) - 1)) != got_out[n]) & care[n]
    parts = [stim[k][1:].astype(np.int64) for k in bits_in] + [(want_out[n][:-1] & 1).astype(np.int64) for n in bits_out]
    code = np.zeros((first.shape[0] - 1, first.shape[1]), np.int64)
    for p_ in parts:
        code = code * 2 + p_
    rst = stim.get("rst")
    # only the FIRST wrong cycle after each reset: once the state is corrupted, later cycles are wrong anyway
    firsts = []
    for lane in range(first.shape[1]):
        armed = False
        for t in range(1, first.shape[0]):
            if rst is not None and (rst[t, lane] or rst[t - 1, lane]):
                armed = rst[t, lane] == 0
                continue
            if t == 1 and rst is None:
                armed = True
            if armed and wrong[t, lane]:
                firsts.append(int(code[t - 1, lane]))
                armed = False
    if not firsts:
        return None
    vals, counts = np.unique(np.array(firsts), return_counts=True)
    n_first = len(firsts)
    names = [f"{k}={{}}" for k in bits_in] + [f"(before the edge) {n}={{}}" for n in bits_out]

    def situation(code_):
        return ", ".join(nm.format((code_ >> (len(names) - 1 - i)) & 1) for i, nm in enumerate(names))
    order = np.argsort(-counts, kind="stable")
    top, n_top = int(vals[order[0]]), int(counts[order[0]])
    if n_top * 2 >= n_first:                                # one situation explains most of them
        return (f"In {n_top} of the {n_first} test sequences, the FIRST wrong output (after reset) comes in this "
                f"situation: {situation(top)}. Later wrong values follow from the state already being wrong. "
                "Check what your design does in exactly that case.")
    # else the few situations that together explain most of them (each at least 1 in 8), at most three
    picked, covered = [], 0
    for i in order[:3]:
        if counts[i] * 8 < n_first or covered * 2 >= n_first:
            break
        picked.append(i)
        covered += int(counts[i])
    if covered * 2 < n_first:
        return None
    listed = "; ".join(f"{int(counts[i])} of {n_first}: {situation(int(vals[i]))}" for i in picked)
    return (f"The FIRST wrong output (after reset) of each test sequence comes mostly in these situations: {listed}. "
            "Later wrong values follow from the state already being wrong. "
            "Check what your design does in exactly those cases.")


# Reference solutions: used ONLY by the mock stand-in and by tests (never shown to a real model).
REFERENCE_BENCH = {
    "alu8": """module alu8(input signed [7:0] a, input signed [7:0] b, input [2:0] op, output reg signed [7:0] y);
  always @(*) begin
    case (op)
      3'd0: y = a + b;
      3'd1: y = a - b;
      3'd2: y = a & b;
      3'd3: y = a | b;
      3'd4: y = a ^ b;
      3'd5: y = (a < b) ? 8'sd1 : 8'sd0;
      3'd6: y = a << b[2:0];
      default: y = a >>> b[2:0];
    endcase
  end
endmodule
""",
    "mac8": """module mac8(input clk, input rst, input en, input clr, input signed [7:0] a, input signed [7:0] b,
            output reg signed [31:0] acc);
  always @(posedge clk) begin
    if (rst || clr) acc <= 32'sd0;
    else if (en) acc <= acc + a * b;
  end
endmodule
""",
    "fifo4x8": """module fifo4x8(input clk, input rst, input push, input pop, input [7:0] din,
               output [7:0] dout, output empty, output full, output [2:0] count);
  reg [7:0] mem [0:3];
  reg [1:0] rd, wr;
  reg [2:0] n;
  wire do_pop = pop && (n != 3'd0);
  wire do_push = push && ((n != 3'd4) || do_pop);
  always @(posedge clk) begin
    if (rst) begin
      rd <= 2'd0; wr <= 2'd0; n <= 3'd0;
    end else begin
      if (do_push) begin mem[wr] <= din; wr <= wr + 2'd1; end
      if (do_pop) rd <= rd + 2'd1;
      n <= n + (do_push ? 3'd1 : 3'd0) - (do_pop ? 3'd1 : 3'd0);
    end
  end
  assign dout = mem[rd];
  assign count = n;
  assign empty = (n == 3'd0);
  assign full = (n == 3'd4);
endmodule
""",
}


# ====================================================================================================
# formal: Formal checks and lint (review item 4): proofs over ALL inputs / all behaviours instead of chosen test vectors.
# ====================================================================================================

ROOT = paths.ROOT
FORMAL_DIR = ROOT / "hardware" / "verify"
EVIDENCE = ("formal: Yosys SAT over all inputs (operators, RTL and chip-synthesized netlist with the repo's primitive models) "
            "+ SymbiYosys BOUNDED model check of the engine + Verilator lint; NOT the configured fabric, NOT silicon")
OPS__formal = ("relu8", "add8_sat", "requant_i32_i8")

# Independent specs: written from the operators' definitions, NOT from the RTL (different constructions).
SPECS = {
    "relu8": """module relu8_spec(input signed [7:0] x, output signed [7:0] y);
  assign y = (x < 0) ? 8'sd0 : x;                                   // ReLU on signed INT8
endmodule""",
    "add8_sat": """module add8_sat_spec(input signed [7:0] a, input signed [7:0] b, output signed [7:0] y);
  integer s; reg signed [7:0] r;                                     // exact sum in 32 bits, then saturate
  always @(*) begin s = a + b; if (s > 127) r = 127; else if (s < -128) r = -128; else r = s; end
  assign y = r;
endmodule""",
    "requant_i32_i8": """module requant_i32_i8_spec(input signed [31:0] acc, output signed [7:0] y);
  // clamp(floor((acc*19 + 512) / 1024)): floor written as truncating division with a correction for negatives
  wire signed [63:0] n = $signed(acc) * 64'sd19 + 64'sd512;
  wire signed [63:0] q = (n >= 0) ? n / 64'sd1024 : -((-n + 64'sd1023) / 64'sd1024);
  assign y = (q > 64'sd127) ? 8'sd127 : (q < -64'sd128) ? -8'sd128 : q[7:0];
endmodule""",
}
MUTANTS = {"relu8": ("x[7]", "x[6]"), "add8_sat": ("8'sd127 :", "8'sd126 :"), "requant_i32_i8": ("48'sd19", "48'sd18")}
ENGINE_MUTANT = ("(s2_writes && s2_idx == s1_idx) ? nxt_full : acc[s1_idx]", "acc[s1_idx]")      # forwarding removed
LINT_DESIGNS = {             # top -> files (ours); the X2 primitive declaration comes from the chip repo, read-only
    "relu8": ["hardware/rtl/relu8.v"], "add8_sat": ["hardware/rtl/add8_sat.v"], "requant_i32_i8": ["hardware/rtl/requant_i32_i8.v"],
    "x2_recombiner": ["hardware/rtl/x2_recombiner.v"],
    "x2_engine2_4bit": ["hardware/rtl/x2_engine2_4bit.v", "hardware/rtl/x2_engine2.v"],
    "x2_vendor_cfg": ["hardware/rtl/x2_vendor_cfg.sv"],
    "x2_epilogue": ["hardware/rtl/x2_epilogue.v"],
    "x2_engine2_epi1": ["hardware/rtl/x2_engine2_epi.v", "hardware/rtl/x2_engine2.v", "hardware/rtl/x2_epilogue.v"],
}
SERIOUS = {"UNDRIVEN", "MULTIDRIVEN", "LATCH", "COMBDLY", "BLKSEQ", "BLKANDNBLK", "CASEINCOMPLETE", "CASEX", "IMPLICIT",
           "SELRANGE", "ALWCOMBORDER", "INITIALDLY", "SYNCASYNCNET", "UNOPTFLAT", "MULTIDRIVEN", "PINMISSING"}
X2_PRIMITIVE = "ip/extra-tiles/primitives/RERAM_CIM_32x32/yosys/primitives/RERAM_CIM_32x32.v"
PRIM_MODELS = ("ip/fabulous-tiles/primitives/FABULOUS_LC/yosys/primitives/prims.v",
               "ip/fabulous-tiles/primitives/MACC_8x8_20/yosys/primitives/MACC_8x8_20.v")
REPO_MULTIPLIER = "ip/fabulous-tiles/primitives/MACC_8x8_20/yosys/techmap/MACC_8x8_20_map.v"


def _run__formal(cmd, cwd, env, timeout=1800):
    t0 = time.time()
    try:
        r = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
        return r.returncode, r.stdout + r.stderr, round(time.time() - t0, 1)
    except subprocess.TimeoutExpired as e:
        return None, (e.stdout or "") if isinstance(e.stdout, str) else "", round(time.time() - t0, 1)


_SAT_ROW = re.compile(r"^\s+\\(in_|gold_|gate_)?(\w+)\s+(-?\d+)\s+\S+\s+([01xz]+)\s*$", re.M)


def _signed__formal(bits):
    """Two's-complement value of a SAT bit string (the miter shows outputs unsigned)."""
    v = int(bits, 2)
    return v - (1 << len(bits)) if bits[0] == "1" else v


def parse_sat(text):
    """Yosys 'sat -prove' output -> proved / counterexample (with the input values) / error."""
    if "SUCCESS!" in text and "proof did fail" not in text:
        return {"result": "proved"}
    if "model found: FAIL!" in text:
        vals = {}
        for pre, name, dec, bits in _SAT_ROW.findall(text):
            if name == "trigger":
                continue
            v = _signed__formal(bits) if set(bits) <= {"0", "1"} else bits
            vals[f"{pre.rstrip('_')}.{name}" if pre in ("gold_", "gate_") else name] = v
        return {"result": "counterexample", "values": vals}
    err = next((l for l in text.splitlines() if l.startswith("ERROR")), "no SAT verdict in the log")
    return {"result": "error", "error": err}


def _miter(gold_cmds, gate_cmds, gold, gate):
    return "; ".join(gate_cmds + [f"rename {gate[0]} {gate[1]}"] + gold_cmds + [f"rename {gold[0]} {gold[1]}", "proc",
                     f"miter -equiv -flatten -make_outputs {gold[1]} {gate[1]} miter", "hierarchy -top miter", "flatten",
                     "opt -fast", "sat -verify -prove trigger 0 -show-inputs -show-outputs -set-init-zero miter"])


EPILOGUE_PROOF = FORMAL_DIR / "epilogue_requant_equiv.v"
EPILOGUE_MUTANT = ("? r - 34'sd1 : r;", "? r : r;")          # the negative correction of the rounding removed


def prove_epilogue(work, env, mutate=False, yosys="yosys"):
    """The epilogue's add-and-shift requant == TFLite's C code for EVERY 64-bit product and shift 0..31 (Yosys SAT on
    hardware/verify/epilogue_requant_equiv.v). mutate: a broken copy, which must give a counterexample."""
    work.mkdir(parents=True, exist_ok=True)
    text = EPILOGUE_PROOF.read_text(encoding="utf-8")
    if mutate:
        assert EPILOGUE_MUTANT[0] in text
        text = text.replace(*EPILOGUE_MUTANT)
    (work / "equiv.v").write_text(text, encoding="utf-8")
    script = "read_verilog -sv equiv.v; prep -top epilogue_requant_equiv; flatten; sat -prove ok 1 -verify -show-inputs"
    rc, out, sec = _run__formal([yosys, "-p", script], work, env)
    (work / "yosys.log").write_text(out, encoding="utf-8")
    return {**parse_sat(out), "seconds": sec}


def prove_spec(op, rtl_text, work, env):
    """RTL == spec for every input. rtl_text may be a mutated copy."""
    work.mkdir(parents=True, exist_ok=True)
    (work / f"{op}.v").write_text(rtl_text, encoding="utf-8")
    (work / f"{op}_spec.v").write_text(SPECS[op] + "\n", encoding="utf-8")
    script = _miter([f"read_verilog -sv {op}_spec.v"], [f"read_verilog -sv {op}.v", "proc"], (f"{op}_spec", "gold"), (op, "gate"))
    rc, out, sec = _run__formal(["yosys", "-p", script], work, env)
    (work / "yosys.log").write_text(out, encoding="utf-8")
    return {**parse_sat(out), "seconds": sec}


def prove_same(op, candidate, reference, work=None):
    """Formal equivalence: the candidate Verilog (A2's) gives the same output as the reference (the hand-written block)
    for EVERY input (Yosys SAT over a miter), not only the test vectors. Returns {"result": proved | counterexample
    (with the input values) | error, "seconds"}. Needs only Yosys (yowasp-yosys works)."""
    import tempfile
    top = OPS[op]["top"]
    work = Path(work) if work else Path(tempfile.mkdtemp(prefix=f"prove_{op}_"))
    work.mkdir(parents=True, exist_ok=True)
    (work / "reference.v").write_text(reference, encoding="utf-8")
    (work / "candidate.v").write_text(candidate, encoding="utf-8")
    script = _miter(["read_verilog -sv reference.v"], ["read_verilog -sv candidate.v", "proc"], (top, "gold"), (top, "gate"))
    try:
        rc, out, sec = _run__formal([_yosys(), "-p", script], work, None, timeout=600)
    except RuntimeError as e:                         # no Yosys
        return {"result": "error", "error": str(e), "seconds": 0}
    (work / "yosys.log").write_text(out or "", encoding="utf-8")
    if rc is None:
        return {"result": "error", "error": "Yosys timed out", "seconds": sec}
    return {**parse_sat(out), "seconds": sec}


def synth_core(op, rtl_file, work, env, repo, multiplier=None):
    """The chip's own synthesis (repo makefile.include via the generated Makefile) of the bare operator -> JSON netlist."""
    import x2c.chip.flow as cf
    work.mkdir(parents=True, exist_ok=True)
    (work / "rtl").mkdir(exist_ok=True)
    shutil.copyfile(rtl_file, work / "rtl" / f"{op}.v")
    mm, args = multiplier or cf.multiplier_override(repo)
    (work / "Makefile").write_text(cf.MAKEFILE.format(name=f"formal_{op}", top=op, rtl=f"rtl/{op}.v", multiplier_map=mm,
                                                      multiplier_args=args), encoding="ascii", newline="\n")
    e = dict(env, REPO=str(repo.root))
    rc, out, sec = _run__formal(["make", "synth"], work, e)
    (work / "synth.log").write_text(out, encoding="utf-8")
    if rc != 0 or not (work / f"{op}.json").is_file():
        raise RuntimeError(f"chip synthesis of {op} failed (see {work / 'synth.log'})")
    return work / f"{op}.json"


def strip_pads(netlist, top):
    """Remove the IOBUF pad cells synthesis adds at the ports (EN=0: input pin, EN=1: output pin) and the blackbox stubs,
    so the netlist's ports are the operator's ports and its cells are modelled by the repo's primitive models."""
    m = netlist["modules"][top]
    sub = {}
    for name, c in list(m["cells"].items()):
        if c["type"] != "IOBUF":
            continue
        en, pad = c["connections"]["EN"], c["connections"]["PAD"]
        if en == ["0"]:
            sub.update(zip(c["connections"]["OUT"], pad))
        elif en == ["1"]:
            sub.update(zip(pad, c["connections"]["IN"]))
        else:
            raise ValueError(f"IOBUF {name}: EN is not a constant")
        del m["cells"][name]
    f = lambda bits: [sub.get(b, b) for b in bits]      # noqa: E731
    for c in m["cells"].values():
        c["connections"] = {k: f(v) for k, v in c["connections"].items()}
    for p in m["ports"].values():
        p["bits"] = f(p["bits"])
    for n in m.get("netnames", {}).values():
        n["bits"] = f(n["bits"])
    return {**netlist, "modules": {top: m}}


def prove_netlist(op, rtl_file, netlist_json, work, env, repo):
    """Chip-synthesized netlist (with the repo's primitive models) == RTL, for every input."""
    work.mkdir(parents=True, exist_ok=True)
    g = strip_pads(json.loads(Path(netlist_json).read_text()), op)
    (work / "gate.json").write_text(json.dumps(g), encoding="utf-8")
    shutil.copyfile(rtl_file, work / f"{op}.v")
    prims = " ".join(str(repo.path(p)) for p in PRIM_MODELS)
    gate = ["read_json gate.json", f"read_verilog -sv {prims}", f"hierarchy -top {op}", "proc", "flatten"]
    script = _miter([f"read_verilog -sv {op}.v"], gate, (op, "gold"), (op, "gate"))
    rc, out, sec = _run__formal(["yosys", "-p", script], work, env)
    (work / "yosys.log").write_text(out, encoding="utf-8")
    return {**parse_sat(out), "seconds": sec}


_LINT = re.compile(r"^%(Warning|Error)(?:-([A-Z0-9_]+))?: ([^:]+):(\d+):", re.M)


def lint(top, files, work, env, repo):
    work.mkdir(parents=True, exist_ok=True)
    cfg = work / "waivers.vlt"
    cfg.write_text('`verilator_config\n// the chip repo\'s X2 primitive is a port-only declaration: not our code\n'
                   f'lint_off -file "*{Path(X2_PRIMITIVE).name}"\n'
                   '// outputs of the X2 primitive we deliberately leave open (status pins the engine does not use)\n'
                   'lint_off -rule PINCONNECTEMPTY\nlint_off -rule DECLFILENAME\n', encoding="utf-8")
    srcs = [str(cfg)] + [str(ROOT / f) for f in files] + [str(repo.path(X2_PRIMITIVE))]
    rc, out, sec = _run__formal(["verilator", "--lint-only", "-Wall", "-Wno-fatal", "--top-module", top, *srcs], work, env, 600)
    (work / "verilator.log").write_text(out, encoding="utf-8")
    errors, warns = [], {}
    for kind, code, path, line in _LINT.findall(out):
        if kind == "Error":
            errors.append(f"{Path(path).name}:{line} {code}")
        else:
            warns.setdefault(code or "?", []).append(f"{Path(path).name}:{line}")
    serious = {k: v for k, v in warns.items() if k in SERIOUS}
    ok = rc is not None and not errors and not serious
    return {"result": "clean" if ok else "findings", "errors": errors, "serious": serious,
            "warnings": {k: len(v) for k, v in warns.items()}, "seconds": sec}


def _prop_name(loc):
    """'x2_engine2_props.vh:37.54-37.78' -> 'P3 (x2_engine2_props.vh:37)' using the // Pn tag on that line."""
    m = re.match(r"([^:]+):(\d+)", loc)
    if not m:
        return loc
    try:
        line = (FORMAL_DIR / m.group(1)).read_text(encoding="utf-8").splitlines()[int(m.group(2)) - 1]
    except (OSError, IndexError):
        return loc
    tag = re.search(r"//\s*(P\d)", line)
    return f"{tag.group(1) if tag else '?'} ({m.group(1)}:{m.group(2)})"


def engine_bmc(cell_bits, depth, work, env, mutate=False, solver="bitwuzla", timeout=3600):
    """SymbiYosys BMC of x2_engine2 (CELL_BITS 1 or 4) to `depth` clocks after reset."""
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True)
    src = (ROOT / "hardware" / "rtl" / "x2_engine2.v").read_text(encoding="utf-8")
    if mutate:
        if ENGINE_MUTANT[0] not in src:
            raise RuntimeError("the engine's forwarding expression changed: update ENGINE_MUTANT")
        src = src.replace(ENGINE_MUTANT[0], ENGINE_MUTANT[1])
    (work / "x2_engine2.v").write_text(src, encoding="utf-8")
    for f in ("RERAM_CIM_32x32_formal.v", "x2_engine2_props.vh"):
        shutil.copyfile(FORMAL_DIR / f, work / f)
    (work / "check.sby").write_text(
        f"[options]\nmode bmc\ndepth {depth}\n\n[engines]\nsmtbmc {solver}\n\n[script]\n"
        "read -formal RERAM_CIM_32x32_formal.v\nread -formal -I. x2_engine2.v\n"
        f"chparam -set CELL_BITS {cell_bits} x2_engine2\nprep -top x2_engine2\n\n[files]\n"
        "RERAM_CIM_32x32_formal.v\nx2_engine2_props.vh\nx2_engine2.v\n", encoding="utf-8")
    rc, out, sec = _run__formal(["sby", "-f", "check.sby"], work, env, timeout)
    (work / "sby_console.log").write_text(out, encoding="utf-8")
    m = re.search(r"DONE \((PASS|FAIL|ERROR|UNKNOWN|TIMEOUT)", out)
    res = {"PASS": "pass", "FAIL": "fail"}.get(m.group(1), m.group(1).lower()) if m else ("timeout" if rc is None else "error")
    trace = next(iter(sorted(work.glob("check/engine_0/trace*.vcd"))), None)
    failed = [_prop_name(f) for f in re.findall(r"Assert failed in \S+: (\S+)", out)]
    return {"result": res, "depth": depth, "cell_bits": cell_bits, "seconds": sec,
            "trace": str(trace.relative_to(ROOT)) if trace and trace.is_relative_to(ROOT) else (str(trace) if trace else None),
            "failed_asserts": failed[:5]}
