"""add8_rescale: TFLite's quantized INT8 ADD / SUB as an eFPGA block, one layer's numbers baked in (G98+, A2's work list).

Why: in an INT8 model an ADD's two inputs usually have DIFFERENT scales (each tensor has its own), so a plain
saturating add (add8_sat) gives the wrong answer. TFLite brings both inputs to a common scale, adds, and rescales to
the output's scale, all in integers. x2c coverage lists these ADDs as the first gap (YOLO26n: 21 on the host).

The arithmetic is exactly TFLite's reference kernel (x2c.verification.tflite._add_sub):
    x1  = MBQM((a - za) << 20, M1, S1)        MBQM = MultiplyByQuantizedMultiplier: SaturatingRoundingDoublingHighMul
    x2  = MBQM((b - zb) << 20, M2, S2)               then RoundingDivideByPOT (both TFLite's own roundings)
    y   = clamp(zo + MBQM(x1 +/- x2, Mo, So), lo, hi)
The template writes this as one combinational Verilog module with the layer's constants as localparams; verify() checks
it with Yosys on ALL 65,536 input pairs against the kernel, which is a complete check for that layer's numbers.
Size and timing on the chip are NOT measured here (the chip chain measures them).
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
