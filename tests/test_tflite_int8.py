"""TFLite INT8 convs on the X2 path (verification/tflite_int8.py): the requantization against a line-by-line copy of
TFLite's C code, the conv against a naive loop (SAME padding, stride 2, grouped, depthwise), the X2 paths against the
accumulators. The real YOLO26n file is checked when present (BMsemi_Model or X2C_TFLITE_FULL) with ai-edge-litert."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.conftest import yolo_full_int8_file
from x2c.verification import tflite_int8 as T


# ---------------------------------------------------------------- TFLite's C code, one integer at a time
def _c_div(a, b):
    q = abs(a) // abs(b)
    return q if (a >= 0) == (b >= 0) else -q


def _c_srdhm(a, b):
    if a == b == -(1 << 31):
        return (1 << 31) - 1
    ab = a * b
    nudge = (1 << 30) if ab >= 0 else 1 - (1 << 30)
    return _c_div(ab + nudge, 1 << 31)


def _c_rdbpot(x, e):
    mask = (1 << e) - 1
    rem = x & mask
    th = (mask >> 1) + (1 if x < 0 else 0)
    return (x >> e) + (1 if rem > th else 0)


def _c_mbqm(x, M, shift):
    left, right = (shift, 0) if shift > 0 else (0, -shift)
    return _c_rdbpot(_c_srdhm(x * (1 << left), M), right)


def test_quantize_multiplier():
    for real in (0.5, 0.25, 1e-3, 0.0078125, 0.75, 1.5, 3.1e-5):
        M, s = T.quantize_multiplier(real)
        assert (1 << 30) <= M < (1 << 31) and abs(M * 2.0 ** (s - 31) - real) < 1e-9 * max(1, real)
    assert T.quantize_multiplier(0) == (0, 0)


def test_requantization_equals_tflites_c_code():
    rng = np.random.default_rng(0)
    acc = rng.integers(-(1 << 24), 1 << 24, 4000)
    for real in rng.uniform(1e-5, 0.9, 25):
        M, s = T.quantize_multiplier(real)
        got = T.multiply_by_quantized_multiplier(acc, M, s)
        assert got.tolist() == [_c_mbqm(int(a), M, s) for a in acc]


# ---------------------------------------------------------------- a conv layer from a fake graph
def fake(kind, C, K, R, stride, padding, H=7, seed=0, act=None):
    rng = np.random.default_rng(seed)
    if kind == "CONV_2D":
        Cg = C if K != -1 else 1
        W = rng.integers(-127, 128, (K, R, R, Cg))
    else:
        W = rng.integers(-127, 128, (1, R, R, C))
        K = C
    Ho = -(-H // stride) if padding == "SAME" else (H - R) // stride + 1
    t_in = NS(scale=[0.02], zero_point=[-7], shape=(1, H, H, C))
    t_w = NS(scale=list(rng.uniform(0.001, 0.01, K)), zero_point=[0] * K, shape=W.shape)
    t_b = NS(scale=[], zero_point=[], shape=(K,))
    t_o = NS(scale=[0.05], zero_point=[3], shape=(1, Ho, Ho, K))
    data = {1: W, 2: rng.integers(-5000, 5000, K)}
    g = NS(tensors=[t_in, t_w, t_b, t_o], data=lambda i: data[i])
    op = NS(index=9, type=kind, inputs=[0, 1, 2], outputs=[3],
            options={"stride": (stride, stride), "padding": padding, "dilation": (1, 1), "activation": act})
    x = rng.integers(-128, 128, (H, H, C))
    return g, op, x, W, data[2]


def naive(kind, x, W, b, stride, padding, zi, groups):
    """Loop conv in the real-zero domain: SAME pads the bottom/right more (TFLite), pad value = zp."""
    H, _, C = x.shape
    R = W.shape[1]
    Ho = -(-H // stride) if padding == "SAME" else (H - R) // stride + 1
    pad = max((Ho - 1) * stride + R - H, 0) if padding == "SAME" else 0
    xp = np.full((H + pad, H + pad, C), zi)
    xp[pad // 2:pad // 2 + H, pad // 2:pad // 2 + H] = x
    xp = xp - zi
    K = W.shape[0] if kind == "CONV_2D" else C
    Cg, Kg = C // groups, K // groups
    acc = np.zeros((Ho, Ho, K), dtype=np.int64)
    for oy in range(Ho):
        for ox in range(Ho):
            win = xp[oy * stride:oy * stride + R, ox * stride:ox * stride + R]
            for k in range(K):
                gi = k // Kg
                w = W[k] if kind == "CONV_2D" else W[0, :, :, k:k + 1]
                acc[oy, ox, k] = (win[:, :, gi * Cg:(gi + 1) * Cg] * w).sum() + b[k]
    return acc


CASES = [("CONV_2D", 3, 8, 3, 2, "SAME"), ("CONV_2D", 4, 6, 1, 1, "VALID"), ("CONV_2D", 5, 4, 3, 1, "SAME"),
         ("DEPTHWISE_CONV_2D", 6, -1, 3, 1, "SAME"), ("DEPTHWISE_CONV_2D", 4, -1, 3, 2, "SAME")]


@pytest.mark.parametrize("case", CASES)
def test_conv_layer_equals_a_naive_loop(case):
    kind, C, K, R, st, pad = case
    g, op, x, W, b = fake(kind, C, K, R, st, pad)
    L = T.conv_layer(g, op, x)
    ref = naive(kind, x, W, b, st, pad, -7, L["attrs"]["groups"])
    assert np.array_equal(L["acc"].reshape(ref.shape), ref)
    assert L["y"].min() >= -128 and L["y"].max() <= 127


def test_grouped_conv():
    g, op, x, W, b = fake("CONV_2D", 4, 4, 3, 1, "SAME")
    W = W[:, :, :, :1]                                                           # 4 groups of 1 channel
    g.data = lambda i, d={1: W, 2: b}: d[i]
    g.tensors[1].shape = W.shape
    L = T.conv_layer(g, op, x)
    assert L["attrs"]["groups"] == 4
    assert np.array_equal(L["acc"].reshape(-1, 4), naive("CONV_2D", x, W, b, 1, "SAME", -7, 4).reshape(-1, 4))


def test_relu_clamps_at_the_output_zero_point():
    g, op, x, *_ = fake("CONV_2D", 3, 8, 3, 1, "SAME", act="RELU")
    assert T.conv_layer(g, op, x)["y"].min() >= 3


@pytest.mark.parametrize("case", CASES[:4])
def test_both_x2_paths_give_the_accumulators(case):
    from x2c.compiler.partition import load_hardware
    g, op, x, W, b = fake(*case)
    L = T.conv_layer(g, op, x)
    pos = np.array([0, L["u"].shape[0] // 2, L["u"].shape[0] - 1])
    corr = -(128 + L["zp_in"]) * L["w"].reshape(L["attrs"]["K"], -1).sum(axis=1) + L["bias"]
    for bits in (4, 1):
        y_u, _ = T.x2_sums(L, pos, bits, load_hardware())
        assert np.array_equal(y_u + corr, L["acc"][pos]), bits



def test_real_yolo26n_full_integer_quant():
    path = yolo_full_int8_file()
    if path is None:
        pytest.skip("yolo26n_full_integer_quant.tflite not here (BMsemi_Model or X2C_TFLITE_FULL)")
    pytest.importorskip("ai_edge_litert")
    from x2c.inputs import tflite_model
    convs = [op.index for op in tflite_model.load(path).ops if op.type in T.CONV_OPS]
    assert len(convs) == 102
    r = T.check(path, samples=1, ops=set(convs[:3] + convs[-2:]))
    assert r["ok"] and r["formula_exact_layers"] == 5


# ---------------------------------------------------------------- edges the random tests never reach
def test_quantize_multiplier_exact_values_and_the_rounding_carry():
    assert T.quantize_multiplier(1.0) == (1 << 30, 1)
    assert T.quantize_multiplier(2.0 ** -7) == (1 << 30, -6)
    assert T.quantize_multiplier(3.0) == (3 << 29, 2)
    # a mantissa that rounds up to 2^31 carries into the exponent (TFLite: q /= 2, ++shift)
    assert T.quantize_multiplier(1 - 2.0 ** -40) == (1 << 30, 1)
    assert T.quantize_multiplier(0.5 - 2.0 ** -41) == (1 << 30, 0)


def test_requantization_on_exact_rounding_ties_and_big_accumulators():
    """M = 2^30 makes every odd accumulator an exact half after the high multiply, and powers of two make exact
    halves in the final divide: the cases where round-half-away-from-zero and the C truncation matter."""
    acc = np.concatenate([np.arange(-3000, 3001), (1 << 31) - 1 - np.arange(50), -(1 << 31) + np.arange(50),
                          np.arange(-50, 51) * (1 << 20) + (1 << 19), np.arange(-50, 51) * (1 << 20) - (1 << 19)])
    for real in [2.0 ** -k for k in range(1, 22)] + [0.75, 0.5 + 2.0 ** -20, 0.999]:
        M, s = T.quantize_multiplier(real)
        got = T.multiply_by_quantized_multiplier(acc, M, s)
        assert got.tolist() == [_c_mbqm(int(a), M, s) for a in acc], real


def test_requantization_with_a_multiplier_above_one():
    acc = np.arange(-4000, 4001)
    for real in (1.0, 1.5, 3.0, 17.25):
        M, s = T.quantize_multiplier(real)
        assert s > 0
        got = T.multiply_by_quantized_multiplier(acc, M, s)
        assert got.tolist() == [_c_mbqm(int(a), M, s) for a in acc], real


def test_requantize_is_clip_of_the_c_code_per_channel():
    g, op, x, *_ = fake("CONV_2D", 3, 8, 3, 1, "SAME")
    L = T.conv_layer(g, op, x)
    r = L["requant"]
    flat = L["y"].reshape(-1, 8)
    for p in range(0, L["acc"].shape[0], 7):
        for k in range(8):
            want = min(max(r["zp_out"] + _c_mbqm(int(L["acc"][p, k]), r["M"][k], r["shift"][k]), -128), 127)
            assert flat[p, k] == want


@pytest.mark.parametrize("act,lo,hi", [(None, -128, 127), ("RELU", 3, 127), ("RELU6", 3, 123),
                                       ("RELU_N1_TO_1", -17, 23)])
def test_activation_ranges(act, lo, hi):
    g, op, x, *_ = fake("CONV_2D", 3, 8, 3, 1, "SAME", act=act)        # output scale 0.05, zero point 3
    L = T.conv_layer(g, op, x)
    assert (L["requant"]["lo"], L["requant"]["hi"]) == (lo, hi)
    assert L["y"].min() >= lo and L["y"].max() <= hi


def test_one_weight_scale_for_all_channels_and_no_bias():
    g, op, x, W, _ = fake("CONV_2D", 3, 5, 3, 1, "VALID")
    g.tensors[1].scale = [0.004]
    op.inputs = [0, 1, -1]
    L = T.conv_layer(g, op, x)
    assert L["bias"].tolist() == [0] * 5
    assert L["requant"]["M"] == [T.quantize_multiplier(0.02 * 0.004 / 0.05)[0]] * 5
    assert L["requant"]["shift"] == [T.quantize_multiplier(0.02 * 0.004 / 0.05)[1]] * 5
    ref = naive("CONV_2D", x, W, np.zeros(5, dtype=np.int64), 1, "VALID", -7, 1)
    assert np.array_equal(L["acc"].reshape(ref.shape), ref)


def _naive_rect(x, W, b, stride, zi):
    """CONV_2D, SAME, any H != W: the loop in the real-zero domain."""
    H, Wd, C = x.shape
    K, R, S, _ = W.shape
    Ho, Wo = -(-H // stride), -(-Wd // stride)
    ph, pw = max((Ho - 1) * stride + R - H, 0), max((Wo - 1) * stride + S - Wd, 0)
    xp = np.full((H + ph, Wd + pw, C), zi)
    xp[ph // 2:ph // 2 + H, pw // 2:pw // 2 + Wd] = x
    xp = xp - zi
    acc = np.zeros((Ho, Wo, K), dtype=np.int64)
    for oy in range(Ho):
        for ox in range(Wo):
            win = xp[oy * stride:oy * stride + R, ox * stride:ox * stride + S]
            for k in range(K):
                acc[oy, ox, k] = (win * W[k]).sum() + b[k]
    return acc


@pytest.mark.parametrize("H,Wd,stride,R,S", [(5, 9, 1, 3, 3), (8, 5, 2, 3, 3), (6, 7, 2, 1, 3)])
def test_non_square_inputs_and_kernels(H, Wd, stride, R, S):
    rng = np.random.default_rng(H * Wd)
    C, K = 3, 4
    W = rng.integers(-127, 128, (K, R, S, C))
    b = rng.integers(-500, 500, K)
    Ho, Wo = -(-H // stride), -(-Wd // stride)
    g = NS(tensors=[NS(scale=[0.02], zero_point=[-7], shape=(1, H, Wd, C)), NS(scale=[0.003] * K, shape=W.shape),
                    NS(scale=[], shape=(K,)), NS(scale=[0.05], zero_point=[3], shape=(1, Ho, Wo, K))],
           data=lambda i: {1: W, 2: b}[i])
    op = NS(index=1, type="CONV_2D", inputs=[0, 1, 2], outputs=[3],
            options={"stride": (stride, stride), "padding": "SAME", "dilation": (1, 1), "activation": None})
    x = rng.integers(-128, 128, (H, Wd, C))
    L = T.conv_layer(g, op, x)
    assert L["out_shape"] == (Ho, Wo, K) and L["y"].shape == (Ho, Wo, K)
    assert np.array_equal(L["acc"].reshape(Ho, Wo, K), _naive_rect(x, W, b, stride, -7))
    assert (L["attrs"]["R"], L["attrs"]["S"], L["attrs"]["C"], L["attrs"]["K"]) == (R, S, C, K)


def test_offset_correction_is_what_the_host_adds_to_the_x2_sums():
    for case in CASES:
        g, op, x, *_ = fake(*case)
        L = T.conv_layer(g, op, x)
        K, gr = L["attrs"]["K"], L["attrs"]["groups"]
        wf = L["w"].reshape(K, -1)
        Kg = K // gr
        y_u = np.concatenate([L["u"][:, gi] @ wf[gi * Kg:(gi + 1) * Kg].T for gi in range(gr)], axis=1)
        assert np.array_equal(y_u + T.offset_correction(L), L["acc"])


def test_description_only_and_unhandled_layers():
    g, op, x, *_ = fake("CONV_2D", 3, 8, 3, 1, "SAME")
    L = T.conv_layer(g, op, x, compute=False)
    assert L["acc"] is None and L["y"] is None and len(L["requant"]["M"]) == 8 and L["u"].shape == (49, 1, 27)
    op.options["dilation"] = (2, 2)
    with pytest.raises(ValueError, match="dilation"):
        T.conv_layer(g, op, x)
    g, op, x, *_ = fake("DEPTHWISE_CONV_2D", 3, -1, 3, 1, "SAME")
    W2 = np.zeros((1, 3, 3, 6), dtype=np.int64)
    g.data = lambda i, d={1: W2, 2: np.zeros(6)}: d[i]
    with pytest.raises(ValueError, match="depth multiplier 2 "):
        T.conv_layer(g, op, x)


# ---------------------------------------------------------------- the model input and check(), on a fake interpreter
class FakeIt:
    def __init__(self, shape, tensors=None):
        self.shape, self.tensors, self.set = shape, tensors or {}, None

    def get_input_details(self):
        return [{"index": 0, "shape": np.array(self.shape), "dtype": np.int8}]

    def set_tensor(self, i, v):
        self.set = v

    def invoke(self):
        pass

    def get_tensor(self, i):
        return self.tensors[i]


def test_model_input_from_an_image_and_seeded_random():
    it = FakeIt((1, 2, 3, 3))
    img = np.arange(18, dtype=np.uint8).reshape(2, 3, 3) * 14
    x = T.model_input(it, image=img)
    assert x.dtype == np.int8 and x.shape == (1, 2, 3, 3)
    assert x[0].astype(int).tolist() == (img.astype(int) - 128).tolist()
    with pytest.raises(ValueError, match=r"image shape \(3, 2, 3\), the model takes \(2, 3, 3\)"):
        T.model_input(it, image=np.zeros((3, 2, 3), np.uint8))
    big = FakeIt((1, 64, 64, 3))
    r = T.model_input(big, seed=5)
    assert r.shape == (1, 64, 64, 3) and r.dtype == np.int8
    assert r.min() == -128 and r.max() == 127
    assert np.array_equal(r, T.model_input(big, seed=5)) and not np.array_equal(r, T.model_input(big, seed=6))
    assert T.run_model(it, x).set is not None


def test_check_reports_exact_and_wrong_layers(monkeypatch):
    from x2c.inputs import tflite_model
    g1, op1, x1, *_ = fake("CONV_2D", 3, 4, 3, 1, "SAME", H=5)
    g2, op2, x2, *_ = fake("DEPTHWISE_CONV_2D", 3, -1, 3, 1, "SAME", H=5, seed=1)
    good = T.conv_layer(g1, op1, x1)["y"]
    bad = T.conv_layer(g2, op2, x2)["y"].copy()
    bad[0, 0, 0] += 1
    # one graph holding both layers: tensors 0-3 (conv) and 4-7 (depthwise)
    tens = g1.tensors + g2.tensors
    data = {1: g1.data(1), 2: g1.data(2), 5: g2.data(1), 6: g2.data(2)}
    op2b = NS(index=4, type=op2.type, inputs=[4, 5, 6], outputs=[7], options=op2.options)
    other = NS(index=2, type="ADD", inputs=[3], outputs=[4], options={})
    G = NS(tensors=tens, data=lambda i: data[i], ops=[op1, other, op2b])
    it = FakeIt((1, 5, 5, 3), {0: x1[None], 3: good[None], 4: x2[None], 7: bad[None]})
    monkeypatch.setattr(tflite_model, "load", lambda p: G)
    monkeypatch.setattr(T, "interpreter", lambda p, k: it)
    lines, widths = [], []
    real_sums = T.x2_sums
    monkeypatch.setattr(T, "x2_sums", lambda L, pos, bits, hw, **k: widths.append(bits) or real_sums(L, pos, bits, hw, **k))
    rep = T.check("m.tflite", x=x1[None], samples=3, x2=("4bit", "1bit"), say=lines.append)
    assert widths == [4, 1, 4, 1]                                     # "4bit" uses 4-bit cells, "1bit" 1-bit, per layer
    assert rep["convs"] == 2 and not rep["ok"] and rep["formula_exact_layers"] == 1
    a, b = rep["rows"]
    assert (a["op"], a["formula_mismatches"], a["ok"], a["x2_4bit"]["exact"]) == (9, 0, True, True)
    assert (b["op"], b["formula_mismatches"], b["ok"]) == (4, 1, False)
    assert a["outputs"] == 5 * 5 * 4 and a["positions"] == 25 and a["x2_4bit"]["samples"] == 3
    assert rep["x2_exact_layers"] == {"4bit": 2, "1bit": 2} and rep["outputs_compared"] == 100 + 75
    assert "bytes" in a["x2_1bit"] and "bytes" not in a["x2_4bit"] and a["x2_1bit"]["tiles"] > a["x2_4bit"]["tiles"]
    from x2c.compiler.partition import load_hardware
    L1 = T.conv_layer(g1, op1, x1)
    for bits, kind in ((4, "4bit"), (1, "1bit")):                    # each check uses its own cell width
        assert a[f"x2_{kind}"]["tiles"] == real_sums(L1, np.array([0]), bits, load_hardware())[1]["tiles"]
    assert len(lines) == 2 and "exact" in lines[0] and "1 WRONG" in lines[1] and " g3" in lines[1]
    only = T.check("m.tflite", x=x1[None], samples=3, x2=("4bit",), ops={9})
    assert only["convs"] == 1 and only["ok"] and only["formula_exact_layers"] == 1
    assert T.check("m.tflite", x=x1[None], x2=(), ops=set())["ok"] is False


def test_srdhm_at_the_negative_nudge_boundary():
    """acc * M = -(2^30 + 1) - k 2^31: the nudged sum is an exact multiple of 2^31, where C's truncation decides."""
    for M in ((1 << 30) + 1, (1 << 30) + 3, (1 << 31) - 1, 3 << 29):
        acc = np.array([-1, -2, -3, -5, 1, 2, -(1 << 20) - 1, (1 << 20) + 1])
        assert T._srdhm(acc, M).tolist() == [_c_srdhm(int(a), M) for a in acc], M
    assert T.multiply_by_quantized_multiplier(np.array([-1]), (1 << 30) + 1, 0).tolist() == [-1]


def _conv_graph(K, C, groups, R, S, H, Wd, stride, scales, bias_at_zero=False):
    rng = np.random.default_rng(K * 7 + C)
    W = rng.integers(-127, 128, (K, R, S, C // groups))
    b = rng.integers(-3000, 3000, K)
    Ho, Wo = -(-H // stride), -(-Wd // stride)
    t_in = NS(scale=[0.02], zero_point=[-7], shape=(1, H, Wd, C))
    t_w = NS(scale=scales, zero_point=[0] * len(scales), shape=W.shape)
    t_b = NS(scale=[], zero_point=[], shape=(K,))
    t_o = NS(scale=[0.05], zero_point=[3], shape=(1, Ho, Wo, K))
    if bias_at_zero:                                       # tensor 0 is the bias: an index the code must not skip
        tensors, ins, data = [t_b, t_w, t_in, t_o], [2, 1, 0], {1: W, 0: b}
    else:
        tensors, ins, data = [t_in, t_w, t_b, t_o], [0, 1, 2], {1: W, 2: b}
    g = NS(tensors=tensors, data=lambda i: data[i])
    op = NS(index=1, type="CONV_2D", inputs=ins, outputs=[3], options={"stride": (stride, stride), "padding": "SAME"})
    return g, op, rng.integers(-128, 128, (H, Wd, C)), W, b


def test_a_conv_with_no_dilation_option_groups_of_two_and_two_scales():
    g, op, x, W, b = _conv_graph(4, 4, 2, 3, 3, 6, 6, 1, [0.003, 0.005, 0.007, 0.009])
    L = T.conv_layer(g, op, x)                                  # no "dilation" or "activation" in the options
    assert L["attrs"]["groups"] == 2
    assert np.array_equal(L["acc"].reshape(-1, 4), naive("CONV_2D", x, W, b, 1, "SAME", -7, 2).reshape(-1, 4))
    g, op, x, W, b = _conv_graph(2, 3, 1, 3, 3, 5, 5, 1, [0.003, 0.011])
    L = T.conv_layer(g, op, x)
    assert L["requant"]["M"] == [T.quantize_multiplier(0.02 * s / 0.05)[0] for s in (0.003, 0.011)]
    assert L["y"].shape == (5, 5, 2)


def test_a_width_one_kernel_with_stride_two_and_a_bias_at_tensor_zero():
    g, op, x, W, b = _conv_graph(3, 2, 1, 3, 1, 5, 6, 2, [0.004] * 3, bias_at_zero=True)
    L = T.conv_layer(g, op, x)
    assert L["bias"].tolist() == b.tolist()
    assert np.array_equal(L["acc"].reshape(3, 3, 3), _naive_rect(x, W, b, 2, -7))


def test_x2_sums_takes_the_path_it_is_asked_for():
    from x2c.compiler.partition import load_hardware
    g, op, x, *_ = fake("CONV_2D", 3, 8, 3, 1, "SAME")
    L = T.conv_layer(g, op, x)
    pos, hw = np.array([0, 5]), load_hardware()
    want = L["acc"][pos] - T.offset_correction(L)
    for bits, fast, keys in ((1, False, {"tiles", "bytes"}), (1, True, {"tiles"}), (4, False, {"tiles"})):
        y, info = T.x2_sums(L, pos, bits, hw, fast=fast)
        assert np.array_equal(y, want) and set(info) == keys, (bits, fast)
    one, four = T.x2_sums(L, pos, 1, hw)[1]["tiles"], T.x2_sums(L, pos, 4, hw)[1]["tiles"]
    assert one > four and hw["x2"]["cell_bits"] == load_hardware()["x2"]["cell_bits"]   # the setting is not changed
