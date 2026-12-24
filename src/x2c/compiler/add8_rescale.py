"""add8_rescale: TFLite's quantized INT8 ADD / SUB as an eFPGA block, one layer's numbers baked in (G99).

The design that goes to the chip (hardware/rtl/x2_engine3.v) does this ADD in three passes of its own multiplier, with the
numbers from params_from_op below; the separate blocks here are the first version, kept as a verified reference.

Why: in an INT8 model an ADD's two inputs usually have DIFFERENT scales (each tensor has its own), so a plain
saturating add (add8_sat) gives the wrong answer. TFLite brings both inputs to a common scale, adds, and rescales to
the output's scale, all in integers (YOLO26n: 21 such ops).

The arithmetic is exactly TFLite's reference kernel (x2c.verification.tflite._add_sub):
    x1  = MBQM((a - za) << 20, M1, S1)        MBQM = MultiplyByQuantizedMultiplier: SaturatingRoundingDoublingHighMul
    x2  = MBQM((b - zb) << 20, M2, S2)               then RoundingDivideByPOT (both TFLite's own roundings)
    y   = clamp(zo + MBQM(x1 +/- x2, Mo, So), lo, hi)
The template writes this as one combinational Verilog module with the layer's constants as localparams; verify() checks
it with Yosys on ALL 65,536 input pairs against the kernel, which is a complete check for that layer's numbers.
"""
import numpy as np

LEFT = 20


def params_from_op(g, op):
    """The layer's numbers from a .tflite ADD / SUB op (int8 output)."""
    from x2c.verification import tflite as T
    if op.type not in ("ADD", "SUB"):
        raise ValueError(f"op {op.index} is {op.type}, not ADD / SUB")
    o = op.outputs[0]
    (sa, za), (sb, zb), (so, zo) = T._q(g, op.inputs[0]), T._q(g, op.inputs[1]), T._q(g, o)
    twice = 2 * max(np.float64(sa), np.float64(sb))
    m1, s1 = T.quantize_multiplier(np.float64(sa) / twice)
    m2, s2 = T.quantize_multiplier(np.float64(sb) / twice)
    mo, so_ = T.quantize_multiplier(twice / ((1 << LEFT) * np.float64(so)))
    lo, hi = T._act_range(g, o, op.options.get("activation"))
    return {"za": za, "zb": zb, "zo": zo, "m1": m1, "s1": s1, "m2": m2, "s2": s2, "mo": mo, "so": so_,
            "lo": int(lo), "hi": int(hi), "sign": -1 if op.type == "SUB" else 1, "op": int(op.index)}


def golden(a, b, p):
    """TFLite's arithmetic (the same helpers as x2c's kernel)."""
    from x2c.verification.tflite import multiply_by_quantized_multiplier as mbqm
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    x1 = mbqm((a - p["za"]) << LEFT, p["m1"], p["s1"])
    x2 = mbqm((b - p["zb"]) << LEFT, p["m2"], p["s2"])
    return np.clip(p["zo"] + mbqm(x1 + p["sign"] * x2, p["mo"], p["so"]), p["lo"], p["hi"])


def _mbqm_verilog(tag, x, m, shift):
    """Verilog lines for MBQM of the 64-bit signed wire x by the constant (m, shift); result wire {tag}_r (64-bit)."""
    left, right = max(shift, 0), max(-shift, 0)
    mask = (1 << right) - 1
    return [
        f"    wire signed [63:0] {tag}_x  = {x} <<< {left};",
        f"    wire signed [63:0] {tag}_ab = {tag}_x * 64'sd{m};",
        f"    wire signed [63:0] {tag}_s  = {tag}_ab + ({tag}_ab >= 0 ? 64'sd{1 << 30} : -64'sd{(1 << 30) - 1});",
        # C division by 2^31 toward zero
        f"    wire signed [63:0] {tag}_h  = ({tag}_s >= 0) ? ({tag}_s >>> 31) : -((-{tag}_s) >>> 31);",
        # RoundingDivideByPOT by `right`
        f"    wire signed [63:0] {tag}_rem = {tag}_h & 64'sd{mask};",
        f"    wire signed [63:0] {tag}_th  = 64'sd{mask >> 1} + ({tag}_h < 0 ? 64'sd1 : 64'sd0);",
        f"    wire signed [63:0] {tag}_r   = ({tag}_h >>> {right}) + ({tag}_rem > {tag}_th ? 64'sd1 : 64'sd0);",
    ]


def verilog(p, top="add8_rescale"):
    """The block for one layer: module top(input signed [7:0] a, b, output signed [7:0] y), combinational."""
    op = "-" if p["sign"] < 0 else "+"
    lines = [f"// x2c add8_rescale (generated): TFLite INT8 {'SUB' if p['sign'] < 0 else 'ADD'} of model op {p.get('op', '?')}.",
             f"// za={p['za']} zb={p['zb']} zo={p['zo']} M1={p['m1']} S1={p['s1']} M2={p['m2']} S2={p['s2']} "
             f"Mo={p['mo']} So={p['so']} range [{p['lo']}, {p['hi']}]",
             f"module {top} (input wire signed [7:0] a, input wire signed [7:0] b, output wire signed [7:0] y);",
             f"    wire signed [63:0] a64 = a, b64 = b;",
             f"    wire signed [63:0] da = (a64 - 64'sd{p['za']}) <<< {LEFT};" if p["za"] >= 0 else
             f"    wire signed [63:0] da = (a64 + 64'sd{-p['za']}) <<< {LEFT};",
             f"    wire signed [63:0] db = (b64 - 64'sd{p['zb']}) <<< {LEFT};" if p["zb"] >= 0 else
             f"    wire signed [63:0] db = (b64 + 64'sd{-p['zb']}) <<< {LEFT};"]
    lines += _mbqm_verilog("u1", "da", p["m1"], p["s1"])
    lines += _mbqm_verilog("u2", "db", p["m2"], p["s2"])
    lines += [f"    wire signed [63:0] sum = u1_r {op} u2_r;"]
    lines += _mbqm_verilog("uo", "sum", p["mo"], p["so"])
    zo = f"64'sd{p['zo']}" if p["zo"] >= 0 else f"-64'sd{-p['zo']}"
    lo = f"64'sd{p['lo']}" if p["lo"] >= 0 else f"-64'sd{-p['lo']}"
    hi = f"64'sd{p['hi']}" if p["hi"] >= 0 else f"-64'sd{-p['hi']}"
    lines += [f"    wire signed [63:0] v = {zo} + uo_r;",
              f"    wire signed [63:0] c = (v < {lo}) ? {lo} : (v > {hi}) ? {hi} : v;",
              "    assign y = c[7:0];",
              "endmodule", ""]
    return "\n".join(lines)


def verify(p, verilog_text=None, top="add8_rescale"):
    """Yosys evaluates the block on every input pair (65,536) and compares with TFLite's arithmetic. The template's
    Verilog by default; give verilog_text to check another (e.g. A2's) against the same golden model."""
    from x2c.verification import rtl
    a, b = np.meshgrid(np.arange(-128, 128, dtype=np.int64), np.arange(-128, 128, dtype=np.int64))
    vec = {"a": a.ravel(), "b": b.ravel()}
    key = f"_add8_rescale_op{p.get('op', 'x')}"
    rtl.OPS[key] = {"top": top, "inputs": {"a": 8, "b": 8}, "output": ("y", 8),
                    "text": "TFLite INT8 ADD with rescaling (generated spec)", "golden": lambda v: golden(v["a"], v["b"], p)}
    try:
        return rtl.check_rtl(key, verilog_text or verilog(p, top), vectors=vec)
    finally:
        rtl.OPS.pop(key, None)


# ---------------------------------------------------------------- the shared block (G100): one for every layer
SHARED_RTL = "hardware/rtl/add8_rescale_shared.v"
SHARED_TB = "hardware/verify/add8_rescale_shared_tb.v"


def shared_unsupported(p):
    """Why the shared block cannot compute this layer exactly, or None. It does right shifts only (0..31)."""
    for k in ("s1", "s2", "so"):
        if not -31 <= p[k] <= 0:
            return f"{k} = {p[k]}: the shared block does right shifts of 0..31 only"
    for k in ("m1", "m2", "mo"):
        if not 0 <= p[k] < (1 << 31):
            return f"{k} = {p[k]} does not fit 31 bits"
    return None


def shared_load_bytes(p):
    """The 21 bytes the host writes to the block before the layer (addr 0..20), as in the RTL's header."""
    why = shared_unsupported(p)
    if why:
        raise ValueError(f"op {p.get('op', '?')}: {why}")
    out = []
    for m in (p["m1"], p["m2"], p["mo"]):
        out += [(m >> (8 * i)) & 0xFF for i in range(4)]
    out += [-p["s1"], -p["s2"], -p["so"]]
    out += [v & 0xFF for v in (p["za"], p["zb"], p["zo"], p["lo"], p["hi"])]
    out += [1 if p["sign"] < 0 else 0]
    return out


def simulate_shared(p, a=None, b=None, root=None, workdir=None, rtl=None):
    """Run the shared block's Verilog in Icarus Verilog on (a, b) pairs (default: all 65,536) with this layer's numbers
    loaded, against golden(). rtl: another Verilog file for the block (tests plant bugs in a copy).
    Returns {status, vectors, mismatches, max_clocks, first_mismatches}."""
    import shutil
    import subprocess
    import tempfile
    from pathlib import Path
    root = Path(root or Path(__file__).resolve().parents[3])
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        raise RuntimeError("needs Icarus Verilog (iverilog, vvp): the OSS CAD Suite has it")
    if a is None:
        a, b = (v.ravel() for v in np.meshgrid(np.arange(-128, 128), np.arange(-128, 128)))
    a, b = np.asarray(a, np.int64), np.asarray(b, np.int64)
    want = golden(a, b, p)
    with tempfile.TemporaryDirectory(dir=workdir) as d:
        d = Path(d)
        (d / "params.hex").write_text("\n".join(f"{v:02x}" for v in shared_load_bytes(p)) + "\n")
        (d / "vectors.hex").write_text("\n".join(f"{x & 0xFF:02x}{y & 0xFF:02x}{w & 0xFF:02x}"
                                                 for x, y, w in zip(a, b, want)) + "\n")
        subprocess.run(["iverilog", "-g2012", "-o", str(d / "tb.vvp"), str(rtl or root / SHARED_RTL), str(root / SHARED_TB)],
                       check=True, capture_output=True, text=True)
        out = subprocess.run(["vvp", "-n", str(d / "tb.vvp")], cwd=d, capture_output=True, text=True, check=True).stdout
    summary = next(l for l in out.splitlines() if l.startswith("SUMMARY")).split()
    n, bad, most = (int(v) for v in summary[1:])
    return {"status": "pass" if n == len(a) and bad == 0 else "fail", "vectors": n, "mismatches": bad,
            "max_clocks": most, "first_mismatches": [l for l in out.splitlines() if l.startswith("MISMATCH")]}


def rounding_stress_params(seed=0, n=4):
    """Made-up layers where both of TFLite's roundings decide many results (exact halves, both signs): the inputs are
    first divided down (e1, e2 large) so the output stage works on small numbers with small shifts. Real layers almost
    never hit these cases, so a rounding mistake would pass them; these make it fail."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        out.append({"za": int(rng.integers(-128, 128)), "zb": int(rng.integers(-128, 128)), "zo": int(rng.integers(-20, 21)),
                    "m1": 1 << 30, "s1": -int(rng.integers(19, 22)), "m2": 1 << 30, "s2": -int(rng.integers(19, 22)),
                    "mo": int(rng.integers(1 << 30, 1 << 31)), "so": -int(i % 4),
                    "lo": -128, "hi": 127, "sign": -1 if i % 2 else 1, "op": f"stress{i}"})
    return out
