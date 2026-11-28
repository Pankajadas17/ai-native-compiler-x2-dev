"""The conv epilogue (compiler/epilogue.py, hardware/operators/x2_epilogue.v): the operator's add-and-shift requant
equals TFLite's C code, conv -> SiLU on the operator's arithmetic equals TFLite's ops, and the Verilog equals the
Python model on every value (Icarus)."""
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tests.test_tflite_exec import graph, op
from tests.test_tflite_int8 import _c_mbqm, fake
from x2c.compiler import epilogue as EP
from x2c.verification import tflite_exec as E
from x2c.verification import tflite_int8 as T

ROOT = Path(__file__).resolve().parents[1]


def _multipliers(rng, n):
    reals = list(rng.uniform(1e-6, 0.999, n)) + [2.0 ** -k for k in range(1, 31)] + [0.5 + 2.0 ** -31]
    return [m for m in (T.quantize_multiplier(r) for r in reals) if m[1] <= 0]


def _accs(rng):
    return np.array(list(range(-3000, 3001)) + [(1 << 31) - 1, -(1 << 31), -(1 << 31) + 1, -1, 1]
                    + list(rng.integers(-(1 << 31), 1 << 31, 2000)) + [k * (1 << 20) + (1 << 19) for k in range(-60, 60)])


def test_the_add_and_shift_requant_equals_tflites_c_code():
    rng = np.random.default_rng(1)
    acc = _accs(rng)
    for M, s in _multipliers(rng, 120):
        got = EP.requant(acc, [M] * len(acc), [-s] * len(acc))
        assert got.tolist() == [_c_mbqm(int(a), M, s) for a in acc], (M, s)


def _silu_graph():
    g = graph([("int8", (1, 7, 7, 8), 0.05, 3), ("int8", (1, 7, 7, 8), 1 / 256, -128), ("int8", (1, 7, 7, 8), 0.031, -20)])
    return g, op("LOGISTIC", [0], [1]), op("MUL", [0, 1], [2], activation=None)


@pytest.mark.parametrize("case", [("CONV_2D", 3, 8, 3, 1, "SAME"), ("DEPTHWISE_CONV_2D", 4, -1, 3, 2, "SAME"),
                                  ("CONV_2D", 16, 8, 1, 1, "VALID")])
def test_conv_then_silu_equals_tflites_ops(case):
    g, cop, x, *_ = fake(*case)
    L = T.conv_layer(g, cop, x)
    sums = L["acc"] - T.offset_correction(L)
    gq, lg, mu = _silu_graph()
    y = L["y"][None]
    want = E.execute(gq, mu, [y, E.execute(gq, lg, [y])[0]])[0][0]
    assert np.array_equal(EP.apply(sums, EP.params(L, EP.table(gq, lg, mu, conv_out=0))).reshape(want.shape), want)
    assert np.array_equal(EP.apply(sums, EP.params(L, EP.table())).reshape(L["y"].shape), L["y"])
    relu = EP.table(lo=L["requant"]["zp_out"])
    assert np.array_equal(EP.apply(sums, EP.params(L, relu)).reshape(L["y"].shape), np.maximum(L["y"], L["requant"]["zp_out"]))


def test_exactly_32_inputs_per_output_fit_and_33_do_not():
    for C, fit in ((32, True), (33, False)):
        g, cop, x, *_ = fake("CONV_2D", C, 4, 1, 1, "VALID")
        L = T.conv_layer(g, cop, x, compute=False)
        L["requant"]["shift"] = [0, -1, -7, 0]                       # shift 0 (multiplier in [0.5, 1)) is allowed
        assert EP.fits(L)[0] is fit, C


def test_the_add_wraps_like_32_bit_hardware():
    p = {"c": [5] * 16, "M": [1 << 30] * 16, "e": [0] * 16, "zo": 0, "table": EP.table()}
    s = np.zeros((1, 16), np.int64)
    s[0, 0] = (1 << 31) - 1                                         # + 5 -> -2^31 + 4: r = -2^30 + 2 -> clamp -128
    s[0, 1] = -(1 << 31) - 6                                        # - 1 -> 2^31 - 1 -> clamp 127
    assert EP.apply(s, p)[0, :2].tolist() == [-128, 127]


def test_convs_the_epilogue_cannot_finish_are_refused():
    g, cop, x, *_ = fake("CONV_2D", 4, 8, 3, 1, "SAME")            # 4 x 3 x 3 = 36 inputs per output > 32 rows
    L = T.conv_layer(g, cop, x, compute=False)
    assert EP.fits(L) == (False, "36 inputs per output > 32 rows: the sum is split over 2 tiles")
    with pytest.raises(ValueError, match="split over 2 tiles"):
        EP.params(L, EP.table())
    g, cop, x, *_ = fake("CONV_2D", 3, 8, 3, 1, "SAME")
    L = T.conv_layer(g, cop, x, compute=False)
    L["requant"]["shift"][2] = 1
    assert EP.fits(L)[0] is False and "left shift" in EP.fits(L)[1]


# ---------------------------------------------------------------- the Verilog against the model
def _vectors(rng, layers):
    """layers: [(params, sums (n, 16))] -> hex lines, expected [(k, y)]."""
    lines, want = [], []
    for p, sums in layers:
        for x in range(256):
            lines.append((1 << 44) | (0 << 40) | (x << 32) | (int(p["table"][x]) & 0xFF))
        for kk in range(16):
            for b in range(4):
                lines.append((1 << 44) | (1 << 40) | (((kk << 2) | b) << 32) | ((p["c"][kk] >> (8 * b)) & 0xFF))
                lines.append((1 << 44) | (2 << 40) | (((kk << 2) | b) << 32) | ((p["M"][kk] >> (8 * b)) & 0xFF))
            lines.append((1 << 44) | (3 << 40) | (kk << 32) | p["e"][kk])
        lines.append((1 << 44) | (3 << 40) | (16 << 32) | (p["zo"] & 0xFF))
        y = EP.apply(sums, p)
        for row, yrow in zip(sums, y):
            for kk in range(16):
                lines.append((2 << 44) | (int(kk) << 40) | (int(row[kk]) & 0xFFFFFFFF))
                want.append((int(kk), int(yrow[kk])))
    return [f"{v:012x}" for v in lines] + ["000000000000"], want


def _random_layer(rng, silu):
    """Random multipliers; sums chosen so most outputs land inside -120..120 (not at the clamp, where rounding
    cannot show), plus INT32 extremes."""
    Ms = _multipliers(rng, 40)
    pick = [Ms[i] for i in rng.integers(0, len(Ms), 16)]
    pick[0], pick[1] = T.quantize_multiplier(0.5), T.quantize_multiplier(2.0 ** -20)    # e = 0 and a long shift
    gq, lg, mu = _silu_graph()
    p = {"c": [int(v) for v in rng.integers(-(1 << 24), 1 << 24, 16)], "M": [m for m, _ in pick],
         "e": [-s for _, s in pick], "zo": int(rng.integers(-20, 20)),
         "table": EP.table(gq, lg, mu, conv_out=0) if silu else EP.table()}
    real = np.array([m / 2.0 ** 31 * 2.0 ** s for m, s in pick])
    target = rng.uniform(-120, 120, (120, 16))
    target[60:] = rng.choice([-1, 1], (60, 16)) * rng.uniform(120, 300, (60, 16))   # just past INT8: the clamp acts
    acc = np.clip(np.round(target / real) + rng.integers(-3, 4, (120, 16)), -(1 << 31), (1 << 31) - 1).astype(np.int64)
    sums = acc - np.array(p["c"])
    sums[0] = (1 << 31) - 1 - np.array(p["c"])                      # acc = INT32_MAX
    sums[1] = -(1 << 31) - np.array(p["c"])                         # acc = INT32_MIN
    sums[2] = (1 << 31) + 5 - np.array(p["c"])                      # acc past INT32_MAX: wraps to -2^31 + 5 (32-bit add)
    return p, sums


def _ties_layer(rng):
    """M = 2^30 (r = floor((acc + 1) / 2): every odd acc is a tie in the first rounding) and e = 0..15, with sums that
    make the second rounding an exact half too, both signs: the cases where the nudge and the negative correction act."""
    e = list(range(16))
    p = {"c": [0] * 16, "M": [1 << 30] * 16, "e": e, "zo": 0, "table": EP.table()}
    rows = []
    for k in range(-40, 41):
        row = []
        for ch in range(16):
            r = k * (1 << e[ch]) + ((1 << (e[ch] - 1)) if e[ch] else 0)         # r exactly half-way for this e
            row.append(2 * r + (k & 1))                                           # odd: also a first-stage tie
        rows.append(row)
    return p, np.array(rows, dtype=np.int64)


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")
def test_the_verilog_equals_the_model(tmp_path):
    rng = np.random.default_rng(3)
    lines, want = _vectors(rng, [_random_layer(rng, True), _random_layer(rng, False), _ties_layer(rng)])
    (tmp_path / "vectors.hex").write_text("\n".join(lines) + "\n")
    out = tmp_path / "tb.vvp"
    subprocess.run(["iverilog", "-g2012", "-o", str(out), str(ROOT / "hardware/operators/x2_epilogue.v"),
                    str(ROOT / "hardware/sim/x2_epilogue_tb.v")], check=True)
    run = subprocess.run(["vvp", "-n", str(out)], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    got = [tuple(int(v) for v in line.split()[1:3]) for line in run.splitlines() if line.startswith("Y ")]
    assert len(got) == len(want) and got == want
    clocks = [int(line.split()[3]) for line in run.splitlines() if line.startswith("Y ")]
    assert max(clocks) <= 4 + 3 * 2 + 12 + 6 + 30 + 2                          # bytes, gaps, mul, rounding, shift


# ---------------------------------------------------------------- the combined design: engine + epilogue, 36 pins
STUB = ROOT / "tests/fixtures/engine_ops/stub_engine.v"            # accumulator n holds n * 123457 - 600000


def _stub_sum(n):
    return n * 123457 - 600000


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")
@pytest.mark.parametrize("silu", [True, False])
def test_the_combined_design_reads_finished_values_through_its_pins(tmp_path, silu):
    _through_pins(tmp_path, silu, "x2_engine2_epi")


@pytest.mark.skipif(shutil.which("iverilog") is None, reason="needs Icarus Verilog")
def test_the_1bit_variant_too(tmp_path):
    _through_pins(tmp_path, True, "x2_engine2_epi1")


def _through_pins(tmp_path, silu, top):
    rng = np.random.default_rng(5 + silu)
    p, _ = _random_layer(rng, silu)
    p["c"] = [int(v) for v in rng.integers(-(1 << 20), 1 << 20, 16)]
    lines, _ = _vectors(rng, [(p, np.zeros((0, 16), np.int64))])
    lines = lines[:-1]
    want = EP.apply(np.array([[_stub_sum(n) for n in range(16)]]), p)[0]
    order = list(rng.permutation(16)) + [3, 3]
    lines += [f"{(3 << 44) | (int(n) << 40):012x}" for n in order]
    lines += [f"{(4 << 44) | (n << 40) | (b << 36):012x}" for n in (0, 9, 15) for b in range(4)]   # raw reads still work
    (tmp_path / "vectors.hex").write_text("\n".join(lines + ["000000000000"]) + "\n")
    out = tmp_path / "tb.vvp"
    tb = (ROOT / "hardware/sim/x2_engine2_epi_tb.v").read_text().replace("x2_engine2_epi dut", f"{top} dut")
    (tmp_path / "tb.v").write_text(tb)
    subprocess.run(["iverilog", "-g2012", "-s", "x2_engine2_epi_tb", "-o", str(out), str(ROOT / "hardware/designs/x2_engine2_epi.v"), str(STUB),
                    str(ROOT / "hardware/operators/x2_epilogue.v"), str(tmp_path / "tb.v")], check=True)
    run = subprocess.run(["vvp", "-n", str(out)], cwd=tmp_path, capture_output=True, text=True, check=True).stdout
    got = [tuple(int(v) for v in ln.split()[1:]) for ln in run.splitlines() if ln.startswith("Y ")]
    assert [(a, y) for a, y, _ in got] == [(int(n), int(want[n])) for n in order]
    raw = [tuple(int(v) for v in ln.split()[1:]) for ln in run.splitlines() if ln.startswith("R ")]
    assert raw == [(n, b, (_stub_sum(n) % (1 << 32) >> (8 * b)) & 0xFF) for n in (0, 9, 15) for b in range(4)]
    assert max(c for *_, c in got) <= 60


@pytest.mark.parametrize("top", ["x2_engine2_epi", "x2_engine2_epi1"])
def test_the_combined_design_has_36_pins(top):
    import re
    src = (ROOT / "hardware/designs/x2_engine2_epi.v").read_text()
    m = re.search(rf"module {top}\s*(?:#\(.*?\)\s*)?\((.*?)\);", src, re.S)
    bits = 0
    for width, names in re.findall(r"(?:input|output)\s+wire\s*(\[\d+:\d+\])?\s*([\w ,]+?)(?=,\s*(?:input|output)|$)",
                                   m.group(1).strip()):
        w = 1 if not width else int(width[1:-1].split(":")[0]) + 1
        bits += w * len([x for x in names.split(",") if x.strip()])
    assert bits == 36


# ---------------------------------------------------------------- x2c eval epilogue on a fake model
def _fake_model():
    """conv A (27 inputs per output) -> SiLU; conv B (16 inputs, no activation); conv C (36 inputs: too big)."""
    from types import SimpleNamespace as NS
    rng = np.random.default_rng(9)
    WA, WB, WC = rng.integers(-127, 128, (8, 3, 3, 3)), rng.integers(-127, 128, (4, 1, 1, 16)), rng.integers(-127, 128, (4, 3, 3, 4))
    consts = {1: WA, 2: rng.integers(-900, 900, 8), 7: WB, 8: rng.integers(-900, 900, 4), 11: WC, 12: np.zeros(4, np.int64)}
    specs = [("int8", (1, 6, 6, 3), 0.02, -7), ("int8", WA.shape, None, None), ("int32", (8,), None, None),
             ("int8", (1, 6, 6, 8), 0.05, 3), ("int8", (1, 6, 6, 8), 1 / 256, -128), ("int8", (1, 6, 6, 8), 0.031, -20),
             ("int8", (1, 5, 5, 16), 0.03, 4), ("int8", WB.shape, None, None), ("int32", (4,), None, None),
             ("int8", (1, 5, 5, 4), 0.07, -2), ("int8", (1, 5, 5, 4), 0.02, 1), ("int8", WC.shape, None, None),
             ("int32", (4,), None, None), ("int8", (1, 5, 5, 4), 0.09, 0)]
    g = graph(specs, consts)
    g.data = lambda i: np.asarray(consts[i])
    for i, s in ((1, [0.004] * 8), (7, [0.006] * 4), (11, [0.005] * 4)):
        g.tensors[i].scale, g.tensors[i].zero_point = s, [0] * len(s)
    conv = {"stride": (1, 1), "padding": "SAME", "dilation": (1, 1), "activation": None}
    A = NS(index=1, type="CONV_2D", inputs=[0, 1, 2], outputs=[3], options=conv)
    lg = NS(index=2, type="LOGISTIC", inputs=[3], outputs=[4], options={})
    mul = NS(index=3, type="MUL", inputs=[4, 3], outputs=[5], options={"activation": None})
    B = NS(index=4, type="CONV_2D", inputs=[6, 7, 8], outputs=[9], options=conv)
    C = NS(index=5, type="CONV_2D", inputs=[10, 11, 12], outputs=[13], options=conv)
    g.ops = [A, lg, mul, B, C]

    def consumers():
        out = {}
        for o in g.ops:
            for i in o.inputs:
                out.setdefault(i, []).append(o)
        return out
    g.consumers = consumers
    t = {0: rng.integers(-128, 128, (1, 6, 6, 3)), 6: rng.integers(-128, 128, (1, 5, 5, 16)),
         10: rng.integers(-128, 128, (1, 5, 5, 4))}
    for o in (A, B, C):
        t[o.outputs[0]] = T.conv_layer(g, o, t[o.inputs[0]][0])["y"][None]
    t[4] = E.execute(g, lg, [t[3]])[0]
    t[5] = E.execute(g, mul, [t[4], t[3]])[0]
    return g, NS(get_tensor=lambda i: t[i]), t


def test_eval_epilogue_on_a_fake_model():
    from x2c.commands import eval_epilogue as EV
    from x2c.compiler.partition import load_hardware
    g, it, t = _fake_model()
    lines = []
    r = EV.check(g, it, load_hardware(), say=lines.append)
    assert (r["convs"], r["on_chip"], r["on_chip_with_silu"], r["exact_layers"], r["ok"]) == (3, 2, 1, 2, True)
    a, b, c = r["rows"]
    assert (a["silu"], a["on_chip"], a["inputs_per_output"], a["values"]) == (True, True, 27, 288)
    assert (b["silu"], b["on_chip"], c["on_chip"]) == (False, True, False) and "split over 2 tiles" in c["why"]
    assert r["readback_bytes"] == {"without": 4 * 288 + 4 * 100 + 4 * 100 * 2, "with_epilogue": 288 + 100 + 800,
                                   "saved_percent": round(100 * (2352 - 1188) / 2352, 1)}
    assert len(lines) == 2 and "SiLU" in lines[0] and "exact" in lines[0]
    t[5] = t[5].copy()
    t[5][0, 0, 0, 0] += 1                                                       # TFLite says otherwise: caught
    r = EV.check(g, it, load_hardware(), say=lambda s: None)
    assert not r["ok"] and r["rows"][0]["mismatches"] == 1


def test_the_requant_identity_is_proved_for_every_input(tmp_path):
    """Yosys SAT: every 64-bit product, every shift 0..31; a broken copy gives a counterexample (also in x2c formal)."""
    from x2c.verification import formal as F
    from x2c.verification.rtl_check import _yosys
    try:
        exe = _yosys()
    except RuntimeError:
        pytest.skip("Yosys not installed (pip install yowasp-yosys)")
    import os
    assert F.prove_epilogue(tmp_path / "good", dict(os.environ), yosys=exe)["result"] == "proved"
    bad = F.prove_epilogue(tmp_path / "bad", dict(os.environ), mutate=True, yosys=exe)
    assert bad["result"] == "counterexample" and "e" in bad["values"]
