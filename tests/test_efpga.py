"""The eFPGA's operations unit (hardware/rtl/x2_engine3.v) and its Python model (compiler/efpga.py): every kind of operation
against TFLite's arithmetic, then the Verilog against the model, command by command, on made-up layers with hard numbers."""
import shutil
import subprocess
from types import SimpleNamespace as NS

import numpy as np
import pytest

from x2c.compiler import add8_rescale as A
from x2c.compiler import efpga as F
from x2c.compiler import efpga_programs as P
from x2c.paths import ROOT
from x2c.verification import tflite as T

RTL = ROOT / "hardware/rtl"
needs_icarus = pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")


def multipliers(rng, n):
    """(M, e) of real scale factors, the exact powers of two and the largest shifts among them."""
    reals = [*rng.uniform(1e-6, 0.999, n), *(2.0 ** -k for k in range(1, 32)), 0.5 + 2.0 ** -31]
    return [(m, -s) for m, s in map(T.quantize_multiplier, reals) if s <= 0]


def hard_sums(rng, c, m, e, n):
    """Sums whose accumulators sit on roundings (exact halves of both stages, both signs), at the INT32 ends, or anywhere."""
    half = np.where(e > 0, np.int64(1) << np.maximum(e - 1, 0), 0)
    acc = np.concatenate([(rng.integers(-130, 130, (n, len(c))) * (np.int64(1) << e) + half) * 2 + rng.integers(-1, 2, (n, len(c))),
                          np.round(rng.uniform(-140, 140, (n, len(c))) / (m / 2.0 ** (31 + e))).astype(np.int64),
                          rng.integers(-(1 << 31), 1 << 31, (n, len(c))), np.array([[(1 << 31) - 1] * len(c), [-(1 << 31)] * len(c), [0] * len(c), [-1] * len(c)])])
    return F.wrap32(acc - c)


def made_up_layer(rng, once=False):
    ms = multipliers(rng, 40)
    pick = [ms[i] for i in rng.integers(0, len(ms), 16)]
    pick[0] = (1 << 30, 0)
    return {"c": rng.integers(-(1 << 24), 1 << 24, 16).tolist(), "M": [m for m, _ in pick], "e": [e for _, e in pick], "zo": int(rng.integers(-30, 30)),
            "once": once, "table": rng.integers(-128, 128, 256).astype(np.int8)}


# ---------------------------------------------------------------- the model against TFLite's kernels
@pytest.mark.parametrize("once", [False, True])
def test_a_pass_is_tflites_requantization(once):
    rng = np.random.default_rng(1)
    kernel = T.multiply_by_quantized_multiplier_single if once else T.multiply_by_quantized_multiplier
    for m, e in multipliers(rng, 60):
        s = hard_sums(rng, np.array([0]), np.array([m]), np.array([e]), 300)[:, 0]
        assert (F.one_pass(s, 0, m, e, once) == kernel(s, m, -e)).all(), (m, e)


def graph(tensors, ops, data=None):
    ts = [NS(dtype=d, shape=s, scale=None if sc is None else [sc], zero_point=[z], constant=i in (data or {}), name=f"t{i}")
          for i, (d, s, sc, z) in enumerate(tensors)]
    ops = [NS(index=i, type=t, inputs=a, outputs=b, options=o) for i, (t, a, b, o) in enumerate(ops)]
    return NS(tensors=ts, ops=ops, data=lambda i: np.asarray(data[i]), producer=lambda: {})


S = (1, 8, 8, 4)
SMALL = [("int8", S, 0.05, 3), ("int8", S, 0.031, -20), ("int8", S, 0.08, 5), ("int8", (), 0.004, -128), ("int8", S, 0.05, 3), ("int8", (1, 4, 4), 0.05, 3)]
CASES = {"ADD": ([0, 1], [2], {"activation": None}), "SUB": ([0, 1], [2], {"activation": "RELU"}), "MUL": ([0, 1], [2], {"activation": None}),
         "MUL by a fixed number": ([0, 3], [2], {}), "a fixed number MUL": ([3, 0], [2], {}), "LOGISTIC": ([0], [2], {}), "QUANTIZE": ([0], [2], {}),
         "RELU": ([0], [2], {}), "MAX_POOL_2D": ([0], [4], {"filter": (3, 3), "stride": (1, 1), "padding": "SAME", "activation": None}),
         "BATCH_MATMUL": ([0, 1], [2], {"adj_y": True})}


@pytest.mark.parametrize("name", CASES)
def test_every_operation_equals_its_kernel(name):
    ins, outs, options = CASES[name]
    kind = "MUL" if "MUL" in name.split() else name
    tensors = [(d, (1, 8, 8, 8) if kind == "BATCH_MATMUL" and s else s, sc, z) for d, s, sc, z in SMALL]
    g = graph(tensors, [(kind, ins, outs, options)], {3: np.int8(77)})
    step, = F.plan(g)
    assert step["where"] == "efpga", step
    rng = np.random.default_rng(2)
    x = [g.data(i) if g.tensors[i].constant else rng.integers(-128, 128, g.tensors[i].shape).astype(np.int8) for i in ins]
    assert (F.run(step, x) == T.execute(g, g.ops[0], x)[0]).all()
    assert ("needs" in step) == (name in ("MUL", "BATCH_MATMUL"))                             # two inputs that change: A2's circuit


def test_what_the_unit_cannot_do_is_said():
    g = graph([("int8", S, 0.05, 3), ("int8", S, 1 / 256, -128), ("int8", S, 0.01, 0), ("float32", S, None, 0)],
              [("SOFTMAX", [0], [1], {}), ("MUL", [0, 0], [2], {}), ("DEQUANTIZE", [0], [3], {}), ("NEW_OP", [0], [1], {})])
    steps = F.plan(g)
    assert [s["where"] for s in steps] == ["efpga", "efpga", "memory", "missing"] and "why" in steps[3] and [s.get("needs") for s in steps[:2]] == [F.SLOT] * 2
    assert F.count(steps)["in_the_bitstream"] == 0 and F.count(steps, slot=True)["in_the_bitstream"] == 2
    odd = graph([("int8", S, 0.05, 3), ("int8", S, 0.01, 0)], [("SOFTMAX", [0], [1], {})])
    assert F.plan(odd)[0]["where"] == "missing" and "1/256" in F.plan(odd)[0]["why"]
    big = graph([("int8", S, 0.5, 0), ("int8", S, 0.5, 0), ("int8", S, 0.01, 0)], [("MUL", [0, 1], [2], {})])
    step, = F.plan(big)                                            # 0.5 x 0.5 / 0.01 = 25: a left shift
    assert step["where"] == "missing" and "right" in step["why"]


def test_numbers_survive_the_file():
    g = graph(SMALL, [("ADD", *CASES["ADD"]), ("MUL", [0, 3], [2], {})], {3: np.int8(77)})
    steps = F.plan(g)
    import json
    back = F.from_json(json.loads(json.dumps(F.to_json(steps))))
    assert (back[0]["table"] == steps[0]["table"]).all() and (back[1]["tables"][0] == steps[1]["tables"][0]).all() and back[0]["M"] == steps[0]["M"]


# ---------------------------------------------------------------- operations that take many commands
def signed(byte):
    return [b - 256 if b > 127 else b for b in byte]


def on_the_unit(program, *a):
    """(what the program gives, its commands with the answers, the slot's sum after every product, the unit)."""
    said, sums = [], []

    class Unit(P.Unit):
        def MAC(self, a, b, code=None):
            super().MAC(a, b, code)
            sums.append(self.total)
    u = Unit(lambda word, answer: said.append((word, answer)))
    P.setup(u)
    return program(u, *a), said, sums, u


@pytest.mark.parametrize("n,scale", [(2, 0.5), (10, 0.21), (400, 0.0986484), (511, 0.004), (512, 0.05), (1001, 0.08)])
def test_softmax_in_whole_numbers_is_tflites(n, scale):
    rng = np.random.default_rng(n)
    g = graph([("int8", (6, n), scale, 3), ("int8", (6, n), 1 / 256, -128)], [("SOFTMAX", [0], [1], {"beta": 1.0})])
    step, = F.from_json(F.to_json(F.plan(g)))
    x = np.concatenate([rng.integers(-128, 128, (3, n)), np.clip(rng.normal(-60, 25, (2, n)), -128, 127).round(), np.full((1, n), 7)]).astype(np.int8)
    y, theirs = F.run(step, [x]), T.execute(g, g.ops[0], [x])[0]
    assert T.rounding_edges(g, g.ops[0], [x], y, theirs)[0] and (y != theirs).mean() < 1e-3                # equal, but for exact halves in float32
    for row in (0, 3, 5):
        assert signed(on_the_unit(P.softmax, (x[row].astype(int) & 255).tolist(), step)[0]) == y[row].tolist()


def test_top_k_and_a_byte_from_an_index():
    rng = np.random.default_rng(4)
    x = rng.integers(-4, 3, (2, 30)).astype(np.int8)                    # many equal values: the first one comes first
    values, places = P.topk_run(x, 12)
    want = T._topk(None, None, x, 12)
    assert (values == want[0]).all() and (places == want[1]).all()
    assert on_the_unit(P.topk, (x[1].astype(int) & 255).tolist())[0][:12] == places[1].tolist()
    answers = rng.integers(-128, 128, 700).astype(np.int8)
    step, i = P.lookup_numbers(answers), np.array([0, 255, 256, 511, 699, 3])
    assert len(step["pages"]) == 3 and (P.lookup_run(i, step) == answers[i]).all()
    assert signed(on_the_unit(P.lookup, i.tolist(), step)[0]) == answers[i].tolist()


# DEQUANTIZE -> TOPK_V2 -> index arithmetic -> GATHER, and QUANTIZE of boxes, scores and a class number: how a detection model ends
END = [("int8", (1, 300), 0.1, -128), ("float32", (1, 300), None, 0), ("int32", (), None, 0), ("float32", (1, 5), None, 0), ("int32", (1, 5), None, 0),
       ("int64", (), None, 0), ("int64", (1, 5), None, 0), ("int64", (1, 5), None, 0), ("int8", (300, 4), 0.1, -128), ("int8", (1, 5, 4), 0.1, -128),
       ("float32", (1, 5, 4), None, 0), ("int64", (), None, 0), ("int64", (1, 5), None, 0), ("float32", (1, 5), None, 0), ("float32", (1, 5, 1), None, 0),
       ("float32", (1, 5, 5), None, 0), ("int8", (1, 5, 5), 0.1, -128), ("float32", (1, 5), None, 0), ("float32", (1, 5), None, 0)]
END_OPS = [("DEQUANTIZE", [0], [1], {}), ("TOPK_V2", [1, 2], [3, 4], {}), ("ADD", [4, 5], [6], {}), ("FLOOR_MOD", [6, 5], [7], {}), ("GATHER", [8, 7], [9], {"axis": 0}),
           ("DEQUANTIZE", [9], [10], {}), ("FLOOR_MOD", [4, 11], [12], {}), ("CAST", [12], [13], {}), ("RESHAPE", [13], [14], {}),
           ("CONCATENATION", [10, 14], [15], {"axis": 2}), ("QUANTIZE", [15], [16], {}), ("ADD", [4, 1], [17], {}), ("MEAN", [3], [18], {})]


def test_the_end_of_a_detection_model():
    rng = np.random.default_rng(8)
    g = graph(END, END_OPS, {2: np.int32(5), 5: np.int64(300), 11: np.int64(80)})
    steps = F.from_json(F.to_json(F.plan(g)))
    assert [s["where"] for s in steps] == ["memory", "efpga", "memory", "memory", "memory", "memory", "fused", "memory", "memory", "memory", "efpga", "missing", "missing"]
    assert steps[1]["does"] == "TOPK" and steps[6]["into"] == 10 and [p["does"] for p in steps[10]["parts"]] == ["SAME", "LOOKUP"] and "note" in steps[3]
    t = {0: rng.integers(-128, 128, (1, 300)).astype(np.int8), 8: rng.integers(-128, 128, (300, 4)).astype(np.int8)}
    for op in g.ops[:11]:                                              # the model, with x2c's exact kernels
        for i, y in zip(op.outputs, T.execute(g, op, [np.asarray(g.data(i)) if g.tensors[i].constant else t[i] for i in op.inputs])):
            t[i] = np.asarray(y).reshape(g.tensors[i].shape)
    kept = F.held(g, steps[:11] + [{"op": 11}, {"op": 12}], lambda i: t.get(i, np.zeros(g.tensors[i].shape)))
    assert (kept[1] == t[0]).all() and (kept[15][0, :, 4] == t[4][0]).all()                                # bytes, and the index itself
    assert (F.run(steps[1], [kept[1]])[1] == t[4]).all() and (F.run(steps[10], [kept[15]]) == t[16]).all()


def test_numbers_that_are_not_what_went_in_are_not_followed():
    """DEQUANTIZE -> MUL -> QUANTIZE is one table; behind a PAD, a SHAPE or a TRANSPOSEd copy of itself the plan says that it cannot."""
    f, i8 = ("float32", (4, 4), None, 0), ("int8", (4, 4), 0.1, 0)
    end = lambda t: [("MUL", [t, 2], [3], {}), ("QUANTIZE", [3], [4], {})]                                 # noqa: E731
    fixed = {2: np.float32(0.5), 5: np.array([[1, 1], [0, 0]])}
    whole = [i8, f, ("float32", (), None, 0), f, i8, ("int32", (2, 2), None, 0), f]
    g = graph(whole, [("DEQUANTIZE", [0], [1], {}), *end(1)], fixed)
    steps = F.plan(g)
    assert [s["where"] for s in steps] == ["memory", "fused", "efpga"] and steps[2]["does"] == "LUT" and steps[2]["kept"]
    x = np.arange(-8, 8, dtype=np.int8).reshape(4, 4)
    assert (F.run(steps[2], [F.held(g, steps, lambda i: x)[3]]) == np.asarray(T.execute(g, g.ops[2], [x * np.float32(0.1) * np.float32(0.5)])[0])).all()
    for op in (("PAD", [1, 5], [6], {}), ("SHAPE", [1], [6], {})):
        assert [s["where"] for s in F.plan(graph(whole, [("DEQUANTIZE", [0], [1], {}), op, *end(6)], fixed))][2:] == ["missing", "missing"]
    mixed = graph(whole, [("DEQUANTIZE", [0], [1], {}), ("TRANSPOSE", [1, 5], [6], {}), ("ADD", [1, 6], [3], {}), ("QUANTIZE", [3], [4], {})], fixed)
    assert [s["where"] for s in F.plan(mixed)] == ["memory", "memory", "missing", "missing"]              # two different places of the tensor


def test_the_hardware_team_gets_programs_that_run():
    """efpga_numbers.json has the programs as text: they must be complete."""
    from x2c.compiler import hardware_files as H
    g = graph([("int8", (2, 9), 0.3, 3), ("int8", (2, 9), 1 / 256, -128)], [("SOFTMAX", [0], [1], {})])
    steps = F.plan(g)
    text = H.programs(steps)
    assert H.programs([]) == {} and set(text) == {"how_to_read", "ZERO", "ONE", "SAME", "FITS", "setup", "softmax"}
    names = {"four": P.four, "SAME": P.SAME, "FITS": P.FITS, "ZERO": P.ZERO, "ONE": P.ONE, "F": F}
    exec("\n".join(text["setup"] + text["softmax"]), names)
    u, x = P.Unit(), [5, 250, 17, 128, 127, 0, 0, 255, 90]
    names["setup"](u)
    assert names["softmax"](u, x, steps[0]) == on_the_unit(P.softmax, x, steps[0])[0]


# ---------------------------------------------------------------- the Verilog against the model
# Not a matmul8: it plays back the sums that the test computed, with the timing the slot's circuit must have (agent A2 writes the real one).
PLAYBACK = """module matmul8 (input clk, input en, input first, input signed [7:0] a, b, za, zb, output reg signed [31:0] sum);
  reg [31:0] list [0:4095]; integer n = 0; reg en_r = 0; initial $readmemh("slot.hex", list);
  always @(posedge clk) begin en_r <= en; if (en_r) begin sum <= list[n]; n <= n + 1; end end
endmodule
"""


def simulate(folder, lines, slot=(), rtl=None):
    """lines: [(command word, 32-bit sum)] -> [(result, clocks)] of the commands that read one."""
    (folder / "vectors.hex").write_text("".join(f"{w:08x} {int(s) & 0xFFFFFFFF:08x}\n" for w, s in lines))
    (folder / "slot.hex").write_text("".join(f"{int(v) & 0xFFFFFFFF:08x}\n" for v in [*slot, 0]))
    (folder / "playback.v").write_text(PLAYBACK)
    subprocess.run(["iverilog", "-g2012", "-s", "x2_unit_tb", "-o", str(folder / "tb.vvp"), str(rtl or RTL / "x2_engine3.v"), str(RTL / "x2_engine2.v"),
                    str(ROOT / "hardware/verify/RERAM_CIM_32x32_formal.v"), str(RTL / "max8.v"), str(ROOT / "agent_store/a2/table8.v"),
                    str(folder / "playback.v"), str(ROOT / "hardware/verify/x2_unit_tb.v")], check=True)
    out = subprocess.run(["vvp", "-n", str(folder / "tb.vvp")], cwd=folder, capture_output=True, text=True, check=True).stdout
    return [tuple(int(v) if v.lstrip("-").isdigit() else None for v in line.split()[1:]) for line in out.splitlines() if line.startswith("V ")]


# The rule of the slot's circuit in plain 32-bit numbers. Before the first sum has started the answer is free; then it must be this, always.
RULE = """module rule(input clk, input en, input first, input signed [7:0] a, b, za, zb);
  wire signed [31:0] sum; matmul8 dut(.clk(clk), .en(en), .first(first), .a(a), .b(b), .za(za), .zb(zb), .sum(sum));
  wire signed [31:0] A = a, B = b, ZA = za, ZB = zb; reg signed [31:0] p, want; reg e = 0, f = 0, started = 0;
  always @(posedge clk) begin
    e <= en; f <= first; p <= (A - ZA) * (B - ZB);
    if (e) begin want <= f ? p : want + p; if (f) started <= 1; end
    if (started) assert(sum == want);
  end
endmodule
"""


@pytest.mark.skipif(not (shutil.which("sby") and shutil.which("yosys")), reason="needs SymbiYosys (OSS CAD Suite)")
def test_a2_s_matmul8_is_proved_right_for_every_input(tmp_path):
    """Not tried but proved (k-induction): all 2^32 values of a, b, za, zb, and every sequence of clocks. One wrong product must fail."""
    text = (ROOT / "agent_store/a2/matmul8.v").read_text()
    wrong = text.replace("diff_a * diff_b", "diff_a * diff_b + (diff_a == -9'sd255 && diff_b == 9'sd201)")
    assert wrong != text
    for name, verilog, code in (("right", text, 0), ("wrong", wrong, 2)):
        d = tmp_path / name
        d.mkdir()
        (d / "matmul8.v").write_text(verilog)
        (d / "rule.sv").write_text(RULE)
        (d / "t.sby").write_text("[options]\nmode prove\ndepth 4\n[engines]\nsmtbmc bitwuzla\n[script]\nread_verilog -sv matmul8.v\n"
                                 "read_verilog -formal -sv rule.sv\nprep -top rule\n[files]\nmatmul8.v\nrule.sv\n")
        assert subprocess.run(["sby", "t.sby"], cwd=d, capture_output=True, text=True, timeout=600).returncode == code


def load(p):
    return [(w, 0) for w in [*F.load_table(p["table"]), *F.load_output(p), *(w for k in range(len(p["M"])) for w in F.load_filter(k, p["c"][k] if k < len(p["c"]) else 0, p["M"][k], p["e"][k]))]]


@needs_icarus
@pytest.mark.parametrize("once", [False, True])
def test_finishing_a_layer(tmp_path, once):
    rng = np.random.default_rng(3 + once)
    lines, want, clocks = [], [], []
    for _ in range(3):
        p = made_up_layer(rng, once)
        s = hard_sums(rng, np.array(p["c"]), np.array(p["M"]), np.array(p["e"]), 25)
        y, acc = F.finish(s, p), F.wrap32(s + np.array(p["c"]))
        lines += load(p)
        for i, row in enumerate(s):
            for k in range(16):
                lines.append((F.word(F.FIN, k, read=F.ONE_BYTE), row[k]))
                want.append(int(y[i, k]))
                clocks.append(F.clocks(p["e"][k]))
                if i % 5 == 0:                                      # the same sum as a part of a split one: 32 bits come back
                    lines.append((F.word(F.SUM, k, read=F.FOUR_BYTES), row[k]))
                    want.append(int(acc[i, k]))
                    clocks.append(5)
    got = simulate(tmp_path, lines)
    assert [v for v, _ in got] == want
    assert [n for _, n in got] == clocks                              # the time model of compiler/efpga.py


@needs_icarus
def test_add_and_sub(tmp_path):
    rng = np.random.default_rng(5)
    g = graph([("int8", S, 0.05, 3), ("int8", S, 0.031, -20), ("int8", S, 0.08, 5)], [("ADD", [0, 1], [2], {}), ("SUB", [0, 1], [2], {"activation": "RELU6"})])
    layers = [s for s in F.plan(g)]
    for q in A.rounding_stress_params(seed=1, n=6):                    # exact halves in every stage
        layers.append({"does": "SUB" if q["sign"] < 0 else "ADD", "c": [int(F.wrap32(-q["za"] << 20)), int(F.wrap32(-q["zb"] << 20))], "M": [q["m1"], q["m2"], q["mo"]],
                       "e": [-q["s1"], -q["s2"], -q["so"]], "zo": q["zo"], "once": False, "table": F.IDENTITY, "golden": q})
    lines, want, clocks = [], [], []
    for p in layers:
        a, b = np.r_[rng.integers(-128, 128, 120), [-128, -128, 127, 127]], np.r_[rng.integers(-128, 128, 120), [-128, 127, -128, 127]]
        y = F.run(p, [a, b])
        if "golden" in p:
            assert (y == A.golden(a, b, p["golden"])).all()
        lines += load(p) + [(F.word(getattr(F, p["does"]), int(v), int(u), read=F.ONE_BYTE), 0) for u, v in zip(a, b)]
        want += y.tolist()
        clocks += [F.clocks(p["e"], 3)] * len(a)
    got = simulate(tmp_path, lines)
    assert [v for v, _ in got] == want and [n for _, n in got] == clocks


@needs_icarus
def test_table_maximum_and_the_slot(tmp_path):
    rng = np.random.default_rng(7)
    p = made_up_layer(rng)
    lines, want, sums = load(p), [], []
    for x in rng.permutation(256) - 128:
        lines.append((F.word(F.LUT, int(x), read=F.ONE_BYTE), 0))
        want.append(int(p["table"][x + 128]))
    for _ in range(12):
        v = rng.integers(-128, 128, 9)
        lines += [(F.word(F.MAX if i else F.MAX1, int(x), read=F.ONE_BYTE), 0) for i, x in enumerate(v)]
        want += [int(p["table"][m + 128]) for m in np.maximum.accumulate(v)]
    for k in range(16):                                                # a row times a column, then FIN right behind the last product
        a, b = rng.integers(-128, 128, 7), rng.integers(-128, 128, 7)
        part = np.cumsum((a - 20) * (b + 128))
        sums += part.tolist()
        lines += [(F.word(F.MAC if i else F.MAC1, int(b[i]), int(a[i])), 0) for i in range(7)] + [(F.word(F.FIN, 16 | k, read=F.ONE_BYTE), 12345)]
        want.append(int(F.output(F.one_pass(part[-1], p["c"][k], p["M"][k], p["e"][k]), p)))
    assert [v for v, _ in simulate(tmp_path, lines, sums)] == want


@needs_icarus
def test_the_programs_on_the_verilog(tmp_path):
    """Every command of a softmax row, a top-k and an index table, with every answer in between; the slot plays back the right sums."""
    rng = np.random.default_rng(12)
    x = (rng.integers(-128, 128, 20) & 255).tolist()
    jobs = [(P.softmax, x, P.softmax_numbers(0.07, 20)), (P.topk, [3, 250, 3, 7, 250, 128], (135, 131, 122, 0)), (P.lookup, [5, 300, 299], P.lookup_numbers(rng.integers(-128, 128, 400)))]
    for i, (program, *a) in enumerate(jobs):
        _, said, sums, u = on_the_unit(program, *a)
        folder = tmp_path / str(i)
        folder.mkdir()
        got = simulate(folder, [(w, 0) for w, _ in said], sums)
        assert [v for v, _ in got] == [a for _, a in said if a is not None] and len(got) > 5, program.__name__


@needs_icarus
@pytest.mark.parametrize("right,wrong", [("34'sd1 : r_r;", "34'sd0 : r_r;"), ("(t + 34'sd1) >>> 1", "t >>> 1"), ("(op == MAX) ? larger", "(op == MAX) ? arg"),
                                         ("tb ^ {8{sub}}", "tb"), ("zt_r[34] ? -8'sd128 : 8'sd127", "zt_r[34] ? 8'sd127 : -8'sd128")])
def test_a_bug_in_the_verilog_is_seen(tmp_path, right, wrong):
    text = (RTL / "x2_engine3.v").read_text()
    assert text.count(right) == 1
    (tmp_path / "broken.v").write_text(text.replace(right, wrong))
    rng = np.random.default_rng(9)
    p = {**made_up_layer(rng), "table": F.IDENTITY}
    s = hard_sums(rng, np.array(p["c"]), np.array(p["M"]), np.array(p["e"]), 6)
    lines = load(p) + [(F.word(F.FIN, k, read=F.ONE_BYTE), row[k]) for row in s for k in range(16)]
    want = F.finish(s, p).ravel().tolist()
    lines += [(F.word(F.MAX1, 9, read=F.ONE_BYTE), 0), (F.word(F.MAX, 4, read=F.ONE_BYTE), 0)]
    want += [9, 9]
    q = {"does": "SUB", "c": [0, 0], "M": [1 << 30] * 3, "e": [0, 0, 18], "zo": 0, "once": False, "table": F.IDENTITY}
    lines += load(q) + [(F.word(F.SUB, 3, 50, read=F.ONE_BYTE), 0)]
    want.append(int(F.run(q, [np.array(50), np.array(3)])))
    assert [v for v, _ in simulate(tmp_path, lines)] == want
    assert [v for v, _ in simulate(tmp_path, lines, rtl=tmp_path / "broken.v")] != want


def test_the_design_has_36_pins():
    import re
    ports = re.search(r"module x2_engine3 #\(.*?\) \((.*?)\);", (RTL / "x2_engine3.v").read_text(), re.S).group(1)
    assert sum(int(w or 0) + 1 for w in re.findall(r"(?:input|output)\s+wire\s*(?:\[(\d+):0\])?", ports)) == 36


def test_the_chip_build_tries_other_placements(tmp_path, monkeypatch):
    """The same design reaches 13.6 or 15.2 MHz: a right circuit must not be thrown away because of one unlucky placement."""
    import json
    import x2c.chip.fabric as fabric
    tries, now = [], []

    def fake(results):
        tries.clear()
        todo = iter(results)

        def run(cmd, env, **k):
            tries.append(env.get("CORNER"))
            (tmp_path / "d").mkdir(exist_ok=True)
            now[:] = [next(todo)]
            rep = {"status": "ok"} if isinstance(now[0], float) else {"status": "failed", "failure": {"stage": now[0][0], "details": {"over": now[0][1]}}}
            (tmp_path / "d" / "flow_report.json").write_text(json.dumps(rep))
            return NS(stdout="what the tools said\n")
        monkeypatch.setattr(subprocess, "run", run)
        return F.build("d", "d", ["a.v"], tmp_path, 14, tmp_path / "log.txt")
    monkeypatch.setattr(fabric, "_fmax", lambda d: now[0])
    monkeypatch.delenv("CORNER", raising=False)
    rep, mhz, seen = fake([13.6, ("pnr", None), 14.4, 15.0])
    assert rep["status"] == "ok" and mhz == 14.4 and tries == [None, " --seed 2", " --seed 3"] and [t["mhz"] for t in seen] == [13.6, None, 14.4]
    assert (tmp_path / "log.txt").read_text().count("==== placement") == 3
    rep, mhz, seen = fake([("pnr", {"FABULOUS_LC": 2200})])                   # too big: another placement cannot help
    assert rep["status"] == "failed" and mhz is None and len(seen) == 1
    assert fake([("synth", None)])[2] == [{"seed": 1, "mhz": None}]
    rep, mhz, seen = fake([13.1 + i / 100 for i in range(F.PLACEMENTS)])       # never fast enough: said, not hidden
    assert len(seen) == F.PLACEMENTS and mhz < 14
    assert len(fake([12.4, 12.5, 12.3])[2]) == 3                               # far away: no use to go on
