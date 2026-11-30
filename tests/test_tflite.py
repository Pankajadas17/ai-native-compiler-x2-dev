"""Tests: tflite (6 former files: test_tflite_conv.py, test_tflite_int8.py, test_tflite_exec.py, test_tflite_exec_ops.py, test_tflite_ir.py, test_epilogue.py)."""
from tests.helpers import FIXTURES
import json
import numpy as np
import os
import pytest
import shutil
import subprocess
from pathlib import Path
from tests.conftest import yolo_full_int8_file
from types import SimpleNamespace as NS
import x2c.compiler.program as EP
from x2c.compiler.ir import build_ir_from_tflite
from x2c.compiler.ir import validate_ir
from x2c.compiler.partition import has_chip
from x2c.compiler.partition import load_hardware
from x2c.compiler.partition import propose_partition_baseline
from x2c.compiler.partition import validate_partition
from x2c.inputs.sources import Op
from x2c.inputs.sources import Tensor
from x2c.inputs.sources import TFLiteGraph
import x2c.verification.tflite as tc
import x2c.verification.tflite as E
import x2c.verification.tflite as T


# ====================================================================================================
# test_tflite_conv.py: G21: one .tflite conv layer on the X2, checked exactly (x2c eval yolo-layer0). Synthetic layers need no file and no
# ====================================================================================================
ROOT = Path(__file__).resolve().parents[1]
YOLO = Path(os.environ.get("X2C_TFLITE_FILE") or
            ROOT / "BMsemi_Model" / "projects" / "3_example_models" / "Yolo26_INT8_mac" / "yolo26n_int8.tflite")


def ideal_x2(A, B):
    return {"output": np.asarray(A, float) @ np.asarray(B, float), "total_cycles": len(A), "backend": "ideal stand-in"}


def layer(rng, K=4, R=3, C=3, stride=2, pad=1):
    return {"w": rng.integers(-127, 128, (K, R, R, C)), "scale": rng.uniform(0.01, 0.1, K), "bias": rng.normal(size=K),
            "stride": stride, "pad": pad, "out_tensor": "t", "op_index": 0}


def test_patch_rows_and_the_strided_golden_agree():
    rng = np.random.default_rng(1)
    img = rng.integers(0, 256, (9, 11, 3))
    L = layer(rng)
    acc = tc.golden_acc(img, L["w"], 2, 1)
    assert acc.shape == (5, 6, 4)
    pos = [(y, x) for y in range(5) for x in range(6)]
    P = tc.patches(img, 3, 3, 2, 1, pos)
    assert np.array_equal(P @ L["w"].reshape(4, -1).T, acc.reshape(-1, 4))


def test_signed_inputs_and_the_column_sum_correction_are_exact_even_on_the_padding():
    rng = np.random.default_rng(2)
    img = rng.integers(0, 256, (8, 8, 3))
    L = layer(rng)
    acc = tc.golden_acc(img, L["w"], 2, 1)
    pos = tc.sample_positions(*acc.shape[:2], 10)
    assert (0, 0) in pos and (3, 3) in pos                            # corners (padding) are always sampled
    got, info = tc.x2_acc(img, L, pos, ideal_x2)
    assert np.array_equal(got, np.asarray([acc[y, x] for y, x in pos])) and info["rows_per_mvm"] == 27


def test_a_missing_shift_correction_is_caught():
    rng = np.random.default_rng(3)
    img = rng.integers(0, 256, (8, 8, 3))
    L = layer(rng)
    acc = tc.golden_acc(img, L["w"], 2, 1)
    pos = tc.sample_positions(*acc.shape[:2], 8)

    def x2_without_offset(A, B):                                     # forgets that the inputs were shifted by 128
        return {"output": (np.asarray(A) + 0) @ np.asarray(B) - 128 * np.asarray(B).sum(axis=0)}
    got, _ = tc.x2_acc(img, L, pos, x2_without_offset)
    assert not np.array_equal(got, np.asarray([acc[y, x] for y, x in pos]))


def test_bmsemi_text_files_are_parsed(tmp_path):
    ch = tmp_path / "bus_R_channel_640x640.txt"
    ch.write_text("R channel\nFormat: 2 rows x 3 columns\n\n1 2 3\n4 5 255\n")
    assert tc.read_channel_txt(ch).tolist() == [[1, 2, 3], [4, 5, 255]]
    out = tmp_path / "out.txt"
    out.write_text("LayerID: 0\nOutputShape: (2, 2, 2)\n====\n\nCHANNEL 0\n1.0 2.0\n3.0 4.0\n\nCHANNEL 1\n5 6\n7 8\n")
    a = tc.read_layer_output_txt(out)
    assert a.shape == (2, 2, 2) and a[1, 0, 1] == 7.0


@pytest.mark.skipif(not YOLO.is_file(), reason="yolo26n_int8.tflite not here (BMsemi_Model or X2C_TFLITE_FILE)")
def test_yolo26n_layer0_is_exact_on_the_x2_stand_in():
    pytest.importorskip("tflite")
    rng = np.random.default_rng(4)
    img = np.full((640, 640, 3), 114)
    img[:, 80:560] = rng.integers(0, 256, (640, 480, 3))
    res = tc.check__conv(YOLO, img, samples=32, x2_fn=ideal_x2, use_tflite=False)
    assert res["output_shape"] == [320, 320, 16] and res["stride"] == 2 and res["padding"] == 1
    assert res["x2"]["equal"] and res["x2"]["values_checked"] == 32 * 16


# ====================================================================================================
# test_tflite_int8.py: TFLite INT8 convs on the X2 path (verification/tflite.py): the requantization against a line-by-line copy of
# ====================================================================================================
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
    import x2c.inputs.sources as tflite_model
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
    op.options["dilation"] = (2, 2)                     # dilation: a 3x3 kernel reading a 5x5 window, every 2nd pixel
    L = T.conv_layer(g, op, x)
    xp = np.pad(x.astype(np.int64), ((2, 2), (2, 2), (0, 0)), constant_values=-7)
    W = g.data(1).astype(np.int64)
    ref = sum(int(((xp[3 + 2 * r, 3 + 2 * c] + 128) * W[0, r, c]).sum()) for r in range(3) for c in range(3))
    assert L["y"].shape == (7, 7, 8) and int(L["u"][3 * 7 + 3, 0] @ W[0].transpose(2, 0, 1).reshape(-1)) == ref
    g, op, x, *_ = fake("DEPTHWISE_CONV_2D", 3, -1, 3, 1, "SAME")
    W2 = np.arange(54, dtype=np.int64).reshape(1, 3, 3, 6) - 27      # depth multiplier 2: output k reads channel k // 2
    g.data = lambda i, d={1: W2, 2: np.zeros(6)}: d[i]
    g.tensors[1].scale, g.tensors[1].zero_point = [0.01] * 6, [0] * 6
    L = T.conv_layer(g, op, x)
    assert L["acc"].shape == (49, 6) and L["attrs"]["groups"] == 3
    xp = np.pad(x.astype(np.int64), ((1, 1), (1, 1), (0, 0)), constant_values=-7) + 7
    assert L["acc"][3 * 7 + 3, 5] == int((xp[3:6, 3:6, 2] * W2[0, :, :, 5]).sum())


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
    import x2c.inputs.sources as tflite_model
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


# ====================================================================================================
# test_tflite_exec.py: The INT8 executor (verification/tflite.py): each op family against an independent scalar copy of TFLite's
# ====================================================================================================
def graph(specs, consts=None):
    """specs: [(dtype, shape, scale, zp)] -> a fake graph with those tensors."""
    tensors = [NS(dtype=d, shape=tuple(sh), scale=[s] if s is not None else [], zero_point=[z] if z is not None else [],
                  constant=i in (consts or {})) for i, (d, sh, s, z) in enumerate(specs)]
    return NS(tensors=tensors, data=lambda i: np.asarray((consts or {})[i]))


def op(kind, ins, outs, **options):
    return NS(index=0, type=kind, inputs=ins, outputs=outs, options=options)


def test_add_and_sub_equal_tflites_scalar_code():
    rng = np.random.default_rng(1)
    a, b = rng.integers(-128, 128, 500), rng.integers(-128, 128, 500)
    sa, za, sb, zb, so, zo = 0.03, -5, 0.07, 11, 0.06, -3
    g = graph([("int8", (500,), sa, za), ("int8", (500,), sb, zb), ("int8", (500,), so, zo)])
    for kind, sign in (("ADD", 1), ("SUB", -1)):
        got = E.execute(g, op(kind, [0, 1], [2], activation=None), [a.astype(np.int8), b.astype(np.int8)])[0]
        twice = 2 * max(sa, sb)
        m1, s1 = T.quantize_multiplier(sa / twice)
        m2, s2 = T.quantize_multiplier(sb / twice)
        mo, so_ = T.quantize_multiplier(twice / ((1 << 20) * so))
        want = [max(-128, min(127, zo + _c_mbqm(_c_mbqm((int(x) - za) << 20, m1, s1) + sign * _c_mbqm((int(y) - zb) << 20, m2, s2),
                                                 mo, so_))) for x, y in zip(a, b)]
        assert got.tolist() == want, kind


def test_mul_equals_tflites_scalar_code_and_broadcasts():
    rng = np.random.default_rng(2)
    a, b = rng.integers(-128, 128, (3, 40)), rng.integers(-128, 128, ())
    g = graph([("int8", (3, 40), 0.5, -3), ("int8", (), 0.004, -128), ("int8", (3, 40), 0.29, -127)])
    got = E.execute(g, op("MUL", [0, 1], [2], activation=None), [a.astype(np.int8), np.int8(b)])[0]
    M, s = T.quantize_multiplier(0.5 * 0.004 / 0.29)
    want = [[max(-128, min(127, -127 + _c_mbqm((int(x) + 3) * (int(b) + 128), M, s))) for x in row] for row in a]
    assert got.tolist() == want


def test_logistic_table_is_the_quantized_sigmoid():
    g = graph([("int8", (256,), 0.06, 5), ("int8", (256,), 1 / 256, -128)])
    x = np.arange(-128, 128, dtype=np.int8)
    got = E.execute(g, op("LOGISTIC", [0], [1]), [x])[0].astype(np.int64)
    want = np.clip(np.round(256 / (1 + np.exp(-0.06 * (x.astype(np.int64) - 5)))) - 128, -128, 127)
    assert np.abs(got - want).max() <= 1 and np.mean(got == want) > 0.98        # float32 vs float64 at the .5 edges
    assert np.all(np.diff(got) >= 0)                                             # monotone


def test_softmax_rows_sum_to_one_and_follow_the_inputs():
    rng = np.random.default_rng(3)
    x = rng.integers(-128, 128, (4, 50)).astype(np.int8)
    g = graph([("int8", (4, 50), 0.13, -17), ("int8", (4, 50), 1 / 256, -128)])
    y = E.execute(g, op("SOFTMAX", [0], [1], beta=1.0), [x])[0].astype(np.int64)
    p = (y + 128) / 256
    ref = np.exp(0.13 * x.astype(np.float64))
    ref /= ref.sum(axis=1, keepdims=True)
    assert np.abs(p - ref).max() <= 1 / 256 + 1e-9


def test_data_movement_ops():
    x = np.arange(2 * 6 * 6 * 3).reshape(1, 6, 6, 6)[:, :, :, :3].astype(np.int8)
    g = graph([("int8", x.shape, 0.1, 0), ("int8", (1, 12, 12, 3), 0.1, 0), ("int8", (1, 3, 3, 3), 0.1, 0)])
    assert np.array_equal(E.OPS["RESIZE_NEAREST_NEIGHBOR"](g, op("R", [0], [1], align_corners=False, half_pixel_centers=True),
                                                           x, np.array([12, 12]))[0], x.repeat(2, axis=1).repeat(2, axis=2))
    mp = E.OPS["MAX_POOL_2D"](g, op("M", [0], [2], filter=(3, 3), stride=(2, 2), padding="SAME", activation=None), x)[0]
    assert mp.shape == (1, 3, 3, 3) and mp[0, 0, 0, 0] == x[0, :3, :3, 0].max()          # SAME: the 1 pad goes bottom/right
    assert mp[0, 2, 2, 0] == x[0, 4:, 4:, 0].max()                                          # the last window: 2 rows + the pad
    sl = E.OPS["STRIDED_SLICE"](g, op("S", [0], [1], begin_mask=7, end_mask=7, ellipsis_mask=0, new_axis_mask=0,
                                       shrink_axis_mask=0), x, np.array([0, 0, 0, 1]), np.array([0, 0, 0, 3]),
                                np.array([1, 1, 1, 1]))[0]
    assert np.array_equal(sl, x[..., 1:3])


def test_topk_breaks_ties_by_the_lower_index():
    v, i = E.OPS["TOPK_V2"](None, None, np.array([[1.0, 3.0, 3.0, 2.0, 3.0]], dtype=np.float32), 3)
    assert i.tolist() == [[1, 2, 4]] and v.tolist() == [[3.0, 3.0, 3.0]]


def test_a_missing_op_is_reported_not_guessed():
    with pytest.raises(NotImplementedError, match="has no kernel here"):
        E.execute(graph([("int8", (2,), 1.0, 0)]), op("SVDF", [0], [0]), [np.zeros(2, np.int8)])



def test_real_yolo26n_whole_model_equals_tflite():
    path = yolo_full_int8_file()
    if path is None:
        pytest.skip("yolo26n_full_integer_quant.tflite not here (BMsemi_Model or X2C_TFLITE_FULL)")
    pytest.importorskip("ai_edge_litert")
    import x2c.inputs.sources as tflite_model
    g = tflite_model.load(path)
    it = T.interpreter(path)
    x = T.model_input(it, seed=4)
    T.run_model(it, x)
    rows = E.check_ops(g, it)
    assert len(rows) == 440 and not [r for r in rows if r.get("error") or (r["mismatches"] and not r.get("rounding_edges_only"))]
    out, chained, _ = E.run(g, x, it, anchor=E.FLOAT_OPS)
    assert not [r for r in chained if r["mismatches"]]
    assert np.array_equal(out[g.outputs[0]], it.get_tensor(g.outputs[0]))


def test_softmax_difference_counts_only_at_a_rounding_edge():
    rng = np.random.default_rng(5)
    x = rng.integers(-128, 128, (400, 256)).astype(np.int8)
    g = graph([("int8", x.shape, 0.13, -17), ("int8", x.shape, 1 / 256, -128)])
    sm = op("SOFTMAX", [0], [1], beta=1.0)
    ours = E.execute(g, sm, [x])[0]
    frac = np.abs(np.abs(E.softmax_rescaled(g, sm, x) % 1) - 0.5)
    near, far = np.unravel_index(np.argmin(frac), x.shape), np.unravel_index(np.argmax(frac), x.shape)
    assert frac[near] < E.EDGE < frac[far]
    for idx, want in ((near, True), (far, False)):
        theirs = ours.copy()
        theirs[idx] += 1
        assert E.rounding_edges(g, sm, [x], ours, theirs) == (want, 1)
    theirs = ours.copy()
    theirs[near] += 2                                                            # off by 2 is never a rounding edge
    assert E.rounding_edges(g, sm, [x], ours, theirs)[0] is False


def test_anchoring_takes_the_interpreters_values_for_float_ops():
    x = np.arange(-4, 4, dtype=np.int8).reshape(1, 8)
    g = graph([("int8", (1, 8), 0.1, 0), ("int8", (1, 8), 1 / 256, -128)])
    g.ops, g.inputs, g.outputs = [op("SOFTMAX", [0], [1], beta=1.0)], [0], [1]
    planted = np.full((1, 8), 7, dtype=np.int8)
    it = NS(get_tensor=lambda i: planted if i == 1 else x)
    out, rows, _ = E.run(g, x, it, anchor=E.FLOAT_OPS)
    assert np.array_equal(out[1], planted) and rows[0]["mismatches"] == 0
    out, rows, _ = E.run(g, x, it)
    assert rows[0]["mismatches"] > 0                                             # not anchored: ours, not TFLite's


# ====================================================================================================
# test_tflite_exec_ops.py: The INT8 executor op by op (verification/tflite.py), each against an independent scalar copy of TFLite's
# ====================================================================================================
def _rha(v):
    """Round half away from zero, one Python float."""
    return float(np.floor(v + 0.5)) if v >= 0 else float(np.ceil(v - 0.5))


# ---------------------------------------------------------------- arithmetic
def test_add_and_sub_every_int8_pair():
    a, b = np.meshgrid(np.arange(-128, 128), np.arange(-128, 128))
    a, b = a.ravel(), b.ravel()
    # the third set: TFLite's input shift of 20 matters (19 or 21 changes exactly one of the 65,536 results)
    for sa, za, sb, zb, so, zo in ((0.031, -5, 0.0173, 11, 0.047, -3), (0.0021, 100, 0.009, -128, 0.0102, 7),
                                   (0.06377292795539688, -62, 0.05016059768608645, 44, 0.017190798203451547, -37)):
        g = graph([("int8", a.shape, sa, za), ("int8", a.shape, sb, zb), ("int8", a.shape, so, zo)])
        twice = 2 * max(sa, sb)
        m1, s1 = T.quantize_multiplier(sa / twice)
        m2, s2 = T.quantize_multiplier(sb / twice)
        mo, so_ = T.quantize_multiplier(twice / ((1 << 20) * so))
        x1 = [_c_mbqm((int(x) - za) << 20, m1, s1) for x in range(-128, 128)]
        x2 = [_c_mbqm((int(y) - zb) << 20, m2, s2) for y in range(-128, 128)]
        for kind, sign in (("ADD", 1), ("SUB", -1)):
            got = E.execute(g, op(kind, [0, 1], [2], activation=None), [a.astype(np.int8), b.astype(np.int8)])[0]
            want = [max(-128, min(127, zo + _c_mbqm(x1[x + 128] + sign * x2[y + 128], mo, so_))) for x, y in zip(a, b)]
            assert got.tolist() == want, (kind, sa)


def test_int32_arithmetic_is_plain_integers():
    a, b = np.array([3, -7, 1 << 20], np.int32), np.array([-2, 5, 3], np.int32)
    g = graph([("int32", (3,), None, None)] * 3)
    assert E.execute(g, op("MUL", [0, 1], [2]), [a, b])[0].tolist() == [-6, -35, 3 << 20]
    assert E.execute(g, op("ADD", [0, 1], [2]), [a, b])[0].tolist() == [1, -2, (1 << 20) + 3]
    assert E.execute(g, op("SUB", [0, 1], [2]), [a, b])[0].tolist() == [5, -12, (1 << 20) - 3]
    assert E.execute(g, op("ADD", [0, 1], [2]), [a, b])[0].dtype == np.int32


@pytest.mark.parametrize("act,lo,hi", [("RELU", 4, 127), ("RELU6", 4, 4 + 60), (None, -128, 127)])
def test_activation_clamps_on_mul_add_and_max_pool(act, lo, hi):
    x = np.arange(-128, 128, dtype=np.int8).reshape(1, 16, 16, 1)
    g = graph([("int8", x.shape, 0.5, 0), ("int8", (), 1.0, 0), ("int8", x.shape, 0.1, 4)])
    y = E.execute(g, op("MUL", [0, 1], [2], activation=act), [x, np.int8(1)])[0].astype(int)
    assert y.min() == lo and y.max() == hi
    y = E.execute(g, op("ADD", [0, 2], [2], activation=act), [x, np.zeros_like(x)])[0].astype(int)
    assert y.min() == lo and y.max() == hi
    g2 = graph([("int8", x.shape, 0.1, 4), ("int8", x.shape, 0.1, 4)])
    y = E.execute(g2, op("MAX_POOL_2D", [0], [1], filter=(1, 1), stride=(1, 1), padding="VALID", activation=act), [x])[0]
    assert y.astype(int).min() == max(-128, lo) and y.astype(int).max() == min(127, hi)


def test_batch_matmul_with_and_without_transposes():
    rng = np.random.default_rng(7)
    a = rng.integers(-128, 128, (2, 3, 4)).astype(np.int8)
    b = rng.integers(-128, 128, (2, 4, 5)).astype(np.int8)
    sa, za, sb, zb, so, zo = 0.02, 3, 0.05, -9, 0.4, -20
    M, s = T.quantize_multiplier(sa * sb / so)

    def want(A, B):
        n, i, k = A.shape
        j = B.shape[2]
        return [[[max(-128, min(127, zo + _c_mbqm(sum((int(A[q, r, t]) - za) * (int(B[q, t, c]) - zb) for t in range(k)),
                                                    M, s))) for c in range(j)] for r in range(i)] for q in range(n)]
    for adj_x, adj_y in ((False, False), (True, False), (False, True), (True, True)):
        A = np.swapaxes(a, 1, 2) if adj_x else a
        B = np.swapaxes(b, 1, 2) if adj_y else b
        g = graph([("int8", A.shape, sa, za), ("int8", B.shape, sb, zb), ("int8", (2, 3, 5), so, zo)])
        got = E.execute(g, op("BATCH_MATMUL", [0, 1], [2], adj_x=adj_x, adj_y=adj_y), [A, B])[0]
        assert got.dtype == np.int8 and got.tolist() == want(a, b), (adj_x, adj_y)
    g = graph([("int8", a.shape, sa, za), ("int8", b.shape, sb, zb), ("int8", (2, 3, 5), 0.001, 0)])
    sat = E.execute(g, op("BATCH_MATMUL", [0, 1], [2]), [a, b])[0].astype(int)
    assert sat.min() == -128 and sat.max() == 127


# ---------------------------------------------------------------- quantize / dequantize / tables
def test_quantize_from_float_rounds_half_away_from_zero_and_clamps():
    x = np.array([-2.5, -1.5, -0.5, -0.49, 0.0, 0.5, 1.5, 2.5, 1000.0, -1000.0], np.float32) * np.float32(0.25)
    for dt, zo, lo, hi in (("int8", 3, -128, 127), ("uint8", 100, 0, 255), ("int16", 0, -32768, 32767)):
        g = graph([("float32", x.shape, None, None), (dt, x.shape, 0.25, zo)])
        got = E.execute(g, op("QUANTIZE", [0], [1]), [x])[0]
        want = [max(lo, min(hi, int(_rha(float(v) / 0.25)) + zo)) for v in x]
        assert got.tolist() == want and got.dtype == E._NP[dt], dt
    assert E._round(np.array([-0.5, 0.5, -1.5, 1.5, 0.0, -0.0])).tolist() == [-1, 1, -2, 2, 0, 0]


def test_quantize_int8_to_int8_rescales_like_the_c_code():
    x = np.arange(-128, 128, dtype=np.int8)
    for si, zi, so, zo in ((0.03, -7, 0.011, 5), (0.002, 30, 0.05, -128), (0.1, 0, 0.1, 0)):
        g = graph([("int8", x.shape, si, zi), ("int8", x.shape, so, zo)])
        M, s = T.quantize_multiplier(si / so)
        got = E.execute(g, op("QUANTIZE", [0], [1]), [x])[0]
        assert got.tolist() == [max(-128, min(127, zo + _c_mbqm(int(v) - zi, M, s))) for v in x]


def test_dequantize():
    x = np.array([-128, -3, 0, 7, 127], np.int8)
    g = graph([("int8", x.shape, 0.0625, -3), ("float32", x.shape, None, None)])
    y = E.execute(g, op("DEQUANTIZE", [0], [1]), [x])[0]
    assert y.dtype == np.float32 and y.tolist() == [-7.8125, 0.0, 0.1875, 0.625, 8.125]


def _logistic_ref(si, zi, so, zo):
    out = []
    for v in range(-128, 128):
        d = np.float32(si) * np.float32(v - zi)
        with np.errstate(over="ignore"):
            f = np.float32(1) / (np.float32(1) + np.exp(-d))
        q = _rha(float(f * (np.float32(1) / np.float32(so)))) + zo
        out.append(int(max(-128, min(127, q))))
    return out


@pytest.mark.parametrize("si,zi,so,zo", [(0.06, 5, 1 / 256, -128), (0.11, -30, 1 / 128, -100), (0.9, 0, 1 / 256, 0)])
def test_logistic_equals_the_float32_table_exactly(si, zi, so, zo):
    x = np.arange(-128, 128, dtype=np.int8)[::-1].copy()
    g = graph([("int8", x.shape, si, zi), ("int8", x.shape, so, zo)])
    got = E.execute(g, op("LOGISTIC", [0], [1]), [x])[0]
    assert got.dtype == np.int8 and got.tolist() == _logistic_ref(si, zi, so, zo)[::-1]


def _softmax_row(row, si, so, zo, beta):
    table = [np.float32(np.exp(np.float32(-np.float32(si) * np.float32(beta)) * np.float32(k))) for k in range(256)]
    m = max(int(v) for v in row)
    e = [table[m - int(v)] for v in row]
    total = np.float32(0)
    for v in e:                                                          # fewer than 8 values: numpy sums in order
        total = np.float32(total + v)
    inv = np.float32(1) / np.float32(total * np.float32(so))
    return [int(max(-128, min(127, _rha(float(np.float32(v * inv))) + zo))) for v in e]


@pytest.mark.parametrize("si,so,zo,beta", [(0.13, 1 / 256, -128, 1.0), (0.4, 1 / 200, -110, 0.7), (0.05, 1 / 64, -40, 1.0)])
def test_softmax_equals_a_scalar_float32_copy(si, so, zo, beta):
    rng = np.random.default_rng(11)
    x = rng.integers(-128, 128, (30, 7)).astype(np.int8)
    x[0] = [5] * 7
    g = graph([("int8", x.shape, si, -17), ("int8", x.shape, so, zo)])
    got = E.execute(g, op("SOFTMAX", [0], [1], beta=beta), [x])[0]
    assert got.dtype == np.int8 and got.tolist() == [_softmax_row(r, si, so, zo, beta) for r in x]


def test_rounding_edges_with_no_difference():
    x = np.zeros((1, 4), np.int8)
    g = graph([("int8", x.shape, 0.1, 0), ("int8", x.shape, 1 / 256, -128)])
    y = E.execute(g, op("SOFTMAX", [0], [1], beta=1.0), [x])[0]
    assert E.rounding_edges(g, op("SOFTMAX", [0], [1], beta=1.0), [x], y, y.copy()) == (True, 0)


# ---------------------------------------------------------------- data movement
def test_strided_slice_masks_strides_and_refusals():
    x = np.arange(5 * 6 * 7).reshape(5, 6, 7)
    s = lambda bm, em, b, e, st, **k: E.OPS["STRIDED_SLICE"](None, op("S", [0], [1], begin_mask=bm, end_mask=em, **k), x,
                                                             np.array(b), np.array(e), np.array(st))[0]
    assert np.array_equal(s(0, 0, [1, 2, 3], [4, 5, 6], [1, 2, 1]), x[1:4, 2:5:2, 3:6])
    assert np.array_equal(s(0b001, 0, [3, 0, 0], [2, 6, 7], [1, 1, 1]), x[:2])
    assert np.array_equal(s(0, 0b100, [0, 0, 2], [5, 6, 0], [1, 1, 1]), x[:, :, 2:])
    assert np.array_equal(s(0b010, 0b010, [0, 4, 0], [5, 1, 7], [1, -1, 3]), x[:, ::-1, ::3])
    assert np.array_equal(s(0, 0b110, [2, 0, 0], [3, 6, 7], [1, 1, 1], shrink_axis_mask=1), x[2])    # axis 0 goes away
    for mask in ("ellipsis_mask", "new_axis_mask"):
        with pytest.raises(NotImplementedError, match="masks"):
            s(0, 0, [0, 0, 0], [1, 1, 1], [1, 1, 1], **{mask: 1})


def test_pad_with_the_zero_point_and_with_zero_for_plain_integers():
    x = np.ones((1, 2, 2, 1), np.int8)
    g = graph([("int8", x.shape, 0.1, -9), ("int32", x.shape, None, None), ("int32", (4, 2), None, None)])
    y = E.OPS["PAD"](g, op("P", [0, 2], [0]), x, np.array([[0, 0], [1, 2], [0, 1], [0, 0]]))[0]   # input 2: the pads
    assert y.shape == (1, 5, 3, 1) and y[0, 0, 0, 0] == -9 and y[0, 4, 2, 0] == -9 and y[0, 1, 0, 0] == 1
    assert (y == -9).sum() == 15 - 4
    z = E.OPS["PAD"](g, op("P", [1, 2], [1]), x.astype(np.int32), np.array([[0, 0], [1, 0], [0, 0], [0, 0]]))[0]
    assert z[0, 0].tolist() == [[0], [0]]


def test_concatenation_same_quantization_only():
    a, b = np.zeros((1, 2, 3), np.int8), np.ones((1, 2, 4), np.int8)
    g = graph([("int8", a.shape, 0.1, 2), ("int8", b.shape, 0.1, 2), ("int8", (1, 2, 7), 0.1, 2)])
    y = E.OPS["CONCATENATION"](g, op("C", [0, 1], [2], axis=2), a, b)[0]
    assert y.shape == (1, 2, 7) and y[0, 0].tolist() == [0, 0, 0, 1, 1, 1, 1]
    g.tensors[1].zero_point = [3]
    with pytest.raises(NotImplementedError, match="rescaling"):
        E.OPS["CONCATENATION"](g, op("C", [0, 1], [2], axis=2), a, b)
    g.tensors[1].zero_point, g.tensors[2].scale = [2], [0.2]
    with pytest.raises(NotImplementedError, match="rescaling"):
        E.OPS["CONCATENATION"](g, op("C", [0, 1], [2], axis=2), a, b)
    gi = graph([("int32", (2,), None, None)] * 3)
    assert E.OPS["CONCATENATION"](gi, op("C", [0, 1], [2], axis=0), np.array([1, 2]), np.array([3]))[0].tolist() == [1, 2, 3]


def _pool_ref(x, fh, fw, sh, sw, padding):
    N, H, W, C = x.shape
    if padding == "SAME":
        Ho, Wo = -(-H // sh), -(-W // sw)
        ph, pw = max((Ho - 1) * sh + fh - H, 0) // 2, max((Wo - 1) * sw + fw - W, 0) // 2
    else:
        Ho, Wo, ph, pw = (H - fh) // sh + 1, (W - fw) // sw + 1, 0, 0
    out = np.zeros((N, Ho, Wo, C), np.int64)
    for oy in range(Ho):
        for ox in range(Wo):
            y0, x0 = oy * sh - ph, ox * sw - pw
            ys, xs = slice(max(y0, 0), min(y0 + fh, H)), slice(max(x0, 0), min(x0 + fw, W))
            out[:, oy, ox] = x[:, ys, xs].max(axis=(1, 2))
    return out


@pytest.mark.parametrize("H,W,fh,fw,sh,sw,pad", [(7, 9, 3, 2, 2, 3, "SAME"), (6, 5, 2, 3, 2, 1, "VALID"),
                                                 (5, 8, 5, 5, 1, 2, "SAME"), (4, 4, 2, 2, 2, 2, "SAME"),
                                                 (6, 6, 3, 3, 1, 1, "SAME"), (6, 5, 1, 1, 2, 2, "SAME")])
def test_max_pool_against_a_loop(H, W, fh, fw, sh, sw, pad):
    x = np.random.default_rng(H * W).integers(-128, 128, (2, H, W, 3)).astype(np.int8)
    ref = _pool_ref(x, fh, fw, sh, sw, pad)
    g = graph([("int8", x.shape, 0.1, 0), ("int8", ref.shape, 0.1, 0)])
    got = E.OPS["MAX_POOL_2D"](g, op("M", [0], [1], filter=(fh, fw), stride=(sh, sw), padding=pad, activation=None), x)[0]
    assert got.dtype == np.int8 and got.tolist() == ref.tolist()
    neg = np.full((1, H, W, 1), -128, np.int8)
    g2 = graph([("int8", neg.shape, 0.1, 0), ("int8", (1,) + ref.shape[1:3] + (1,), 0.1, 0)])
    assert (E.OPS["MAX_POOL_2D"](g2, op("M", [0], [1], filter=(fh, fw), stride=(sh, sw), padding=pad,
                                         activation=None), neg)[0] == -128).all()         # the padding never wins


def _resize_index(n_out, n_in, align, half):
    """TFLite reference_ops::ResizeNearestNeighbor, one output index at a time (float32)."""
    scale = np.float32((n_in - 1) / (n_out - 1)) if align and n_out > 1 else np.float32(n_in / n_out)
    off = np.float32(0.5) if half else np.float32(0.0)
    out = []
    for i in range(n_out):
        v = np.float32((np.float32(i) + off) * scale)
        j = int(_rha(float(v))) if align else int(np.floor(v))
        j = min(j, n_in - 1)
        out.append(max(j, 0) if half else j)
    return out


@pytest.mark.parametrize("align,half", [(False, False), (True, False), (False, True), (True, True)])
@pytest.mark.parametrize("H,W,Ho,Wo", [(3, 5, 7, 4), (6, 4, 6, 9), (5, 5, 2, 3), (4, 1, 8, 1)])
def test_resize_nearest_every_mode(align, half, H, W, Ho, Wo):
    x = np.arange(H * W * 2).reshape(1, H, W, 2).astype(np.int8)
    got = E.OPS["RESIZE_NEAREST_NEIGHBOR"](None, op("R", [0], [1], align_corners=align, half_pixel_centers=half),
                                           x, np.array([Ho, Wo]))[0]
    iy, ix = _resize_index(Ho, H, align, half), _resize_index(Wo, W, align, half)
    assert got.shape == (1, Ho, Wo, 2)
    assert got.tolist() == x[:, iy][:, :, ix].tolist()


def test_topk_gather_tile_and_friends():
    x = np.array([[5, -3, 9, 9, 0], [-1, -1, -2, 7, -1]], np.int8)
    v, i = E.OPS["TOPK_V2"](None, None, x, np.int32(2))
    assert v.tolist() == [[9, 9], [7, -1]] and i.tolist() == [[2, 3], [3, 0]] and i.dtype == np.int32
    v, i = E.OPS["TOPK_V2"](None, None, x, 5)
    assert i.tolist() == [[2, 3, 0, 4, 1], [3, 0, 1, 4, 2]]
    assert E.OPS["GATHER"](None, op("G", [], [], axis=1), x, np.array([4, 0, 0]))[0].tolist() == [[0, 5, 5], [-1, -1, -1]]
    assert E.OPS["GATHER"](None, op("G", [], []), x, np.array([1]))[0].tolist() == [[-1, -1, -2, 7, -1]]
    nd = E.OPS["GATHER_ND"](None, None, x, np.array([[1, 3], [0, 2], [0, 0]], np.int32))[0]
    assert nd.tolist() == [7, 9, 5]
    rows = E.OPS["GATHER_ND"](None, None, x, np.array([[1], [0]]))[0]
    assert rows.tolist() == [x[1].tolist(), x[0].tolist()]
    assert E.OPS["TILE"](None, None, np.array([[1, 2]]), np.array([2, 3]))[0].tolist() == [[1, 2] * 3] * 2
    assert E.OPS["TRANSPOSE"](None, None, x, np.array([1, 0]))[0].tolist() == x.T.tolist()
    t3 = np.arange(24).reshape(2, 3, 4)
    assert E.OPS["REDUCE_MAX"](None, op("X", [], [], keep_dims=True), t3, np.array([0, 2]))[0].tolist() == [[[15], [19], [23]]]
    assert E.OPS["REDUCE_MAX"](None, op("X", [], []), t3, np.int32(1))[0].tolist() == t3.max(axis=1).tolist()
    assert E.OPS["FLOOR_MOD"](None, None, np.array([-7, 7, -1]), np.array([3, -3, 5]))[0].tolist() == [2, -2, 4]
    assert E.OPS["LESS"](None, None, np.array([1, 2, 3]), np.array([2, 2, 2]))[0].tolist() == [True, False, False]
    g = graph([("int8", (2, 5), 0.1, 0), ("int8", (5, 2), 0.1, 0)])
    assert E.OPS["RESHAPE"](g, op("R", [0], [1]), x)[0].shape == (5, 2)


def test_cast_truncates_toward_zero_from_float():
    x = np.array([-1.7, -0.2, 0.9, 2.5], np.float32)
    g = graph([("float32", (4,), None, None), ("int32", (4,), None, None), ("float32", (4,), None, None),
               ("bool", (4,), None, None), ("int8", (4,), None, None)])
    y = E.OPS["CAST"](g, op("C", [0], [1]), x)[0]
    assert y.tolist() == [-1, 0, 0, 2] and y.dtype == np.int32
    assert E.OPS["CAST"](g, op("C", [0], [4]), x)[0].tolist() == [-1, 0, 0, 2]
    f = E.OPS["CAST"](g, op("C", [1], [2]), np.array([3, -4], np.int32))[0]
    assert f.dtype == np.float32 and f.tolist() == [3.0, -4.0]
    assert E.OPS["CAST"](g, op("C", [1], [3]), np.array([0, 2], np.int32))[0].tolist() == [False, True]
    assert E.OPS["CAST"](g, op("C", [2], [2]), np.array([1.5], np.float64))[0].dtype == np.float32


# ---------------------------------------------------------------- convs on the X2 path, execute, check_ops, run
def _conv_graph__tflite_exec_ops(case):
    g, cop, x, W, b = fake(*case)
    for t, dt in zip(g.tensors, ("int8", "int8", "int32", "int8")):
        t.dtype, t.constant = dt, dt != "int8" or t is g.tensors[1]
    g.tensors[1].constant = True
    d = {1: W, 2: b}
    g.data = lambda i: np.asarray(d[i])
    return g, cop, x


@pytest.mark.parametrize("case", [("CONV_2D", 3, 8, 3, 2, "SAME"), ("DEPTHWISE_CONV_2D", 4, -1, 3, 1, "SAME")])
def test_conv_on_every_x2_path_equals_the_formula(case):
    from x2c.compiler.partition import load_hardware
    g, cop, x = _conv_graph__tflite_exec_ops(case)
    hw = load_hardware()
    want = E.conv_op(g, cop, x[None])[0]
    assert want.dtype == np.int8 and np.array_equal(want[0], T.conv_layer(g, cop, x)["y"])
    for x2 in ((4, hw), (1, hw), (1, hw, True)):
        got = E.conv_op(g, cop, x[None], x2)[0]
        assert got.dtype == np.int8 and np.array_equal(got, want), x2[:1]
    seen = []
    assert E.execute(g, cop, [x[None], None, None], conv=lambda g_, o, ins: seen.append(len(ins)) or ["mine"]) == ["mine"]
    assert seen == [3]


def test_x2_cost_is_positions_times_tiles():
    import copy
    from x2c.compiler import chip_x2
    from x2c.compiler.partition import load_hardware
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 1
    g = graph([("int8", (1, 9, 9, 6), 0.1, 0), ("int8", (10, 3, 1, 3), 0.1, 0), ("int8", (1, 5, 4, 10), 0.1, 0),
               ("int8", (1, 3, 3, 6), 0.1, 0), ("int8", (1, 5, 4, 6), 0.1, 0)])
    c = op("CONV_2D", [0, 1, -1], [2])
    assert E.x2_cost(g, c) == 5 * 4 * chip_x2.layer_tiles({"K": 10, "C": 6, "R": 3, "S": 1, "groups": 2}, hw)
    d = op("DEPTHWISE_CONV_2D", [0, 3, -1], [4])
    assert E.x2_cost(g, d) == 5 * 4 * chip_x2.layer_tiles({"K": 6, "C": 6, "R": 3, "S": 3, "groups": 6}, hw)


def _small_model():
    """input 0 -> MUL(0, const 1) -> 2 -> SOFTMAX -> 3, plus a missing op on 3 -> 4."""
    g = graph([("int8", (1, 6), 0.1, 0), ("int8", (), 0.5, 0), ("int8", (1, 6), 0.05, 0), ("int8", (1, 6), 1 / 256, -128),
               ("int8", (1, 6), 0.1, 0)], consts={1: np.int8(2)})
    m = NS(index=0, type="MUL", inputs=[0, 1], outputs=[2], options={"activation": None})
    s = NS(index=1, type="SOFTMAX", inputs=[2], outputs=[3], options={"beta": 1.0})
    h = NS(index=2, type="SVDF", inputs=[3], outputs=[4], options={})
    g.ops, g.inputs, g.outputs = [m, s, h], [0], [3]
    return g, m, s


def test_inputs_take_constants_from_the_file_and_skip_absent_ones():
    g, m, _ = _small_model()
    ins = E._inputs(g, NS(inputs=[1, -1, 0]), lambda i: f"tensor{i}")
    assert ins[0].tolist() == 2 and ins[0].shape == () and ins[1] is None and ins[2] == "tensor0"


def test_check_ops_rows_evidence_and_rounding_edges(tmp_path):
    g, m, s = _small_model()
    x = np.array([[-50, -3, 0, 4, 20, 90]], np.int8)
    mul = E.execute(g, m, [x, np.int8(2)])[0]
    sm = E.execute(g, s, [mul])[0]
    wrong_mul = mul.copy()
    wrong_mul[0, 0] += 1
    off2 = sm.copy()
    off2[0, 5] -= 2
    t = {0: x, 2: wrong_mul, 3: off2}
    it = NS(get_tensor=lambda i: t[i])
    rows = E.check_ops(g, it, evidence_dir=tmp_path / "ev")
    assert rows[0] == {"op": 0, "type": "MUL", "mismatches": 1, "values": 6}
    assert rows[1]["mismatches"] >= 1 and rows[1]["rounding_edges_only"] is False and rows[1]["values"] == 6
    assert rows[2] == {"op": 2, "type": "SVDF", "error": "op 2: SVDF (int8) has no kernel here"}
    f = np.load(tmp_path / "ev" / "op0_MUL.npz")
    assert sorted(f.files) == ["in0", "in1", "ours_out0", "tflite_out0"]
    assert np.array_equal(f["tflite_out0"], wrong_mul) and np.array_equal(f["ours_out0"], mul)
    assert sorted(p.name for p in (tmp_path / "ev").iterdir()) == ["op0_MUL.npz", "op1_SOFTMAX.npz"]
    t[2], t[3] = mul, E.execute(g, s, [wrong_mul])[0]
    rows = E.check_ops(g, it, types={"MUL"}, evidence_dir=tmp_path / "ev2")
    assert rows == [{"op": 0, "type": "MUL", "mismatches": 0, "values": 6}] and not (tmp_path / "ev2").exists()


def test_run_with_x2_ops_and_a_callback():
    from x2c.compiler.partition import load_hardware
    g, cop, x = _conv_graph__tflite_exec_ops(("CONV_2D", 3, 8, 3, 1, "SAME"))
    g.ops, g.inputs, g.outputs = [cop], [0], [3]
    seen = []
    out, rows, t = E.run(g, x[None], on_op=lambda o, outs: seen.append((o.index, outs[0].shape)))
    assert rows == [] and seen == [(9, (1, 7, 7, 8))] and set(t) == {0, 3}
    want = out[3]
    out2, _, _ = E.run(g, x[None], x2_ops=[9], x2=(1, load_hardware()))
    assert np.array_equal(out2[3], want)
    called = []
    E.run(g, x[None], x2_ops=[5], x2=(1, None), conv=None, on_op=lambda o, outs: called.append(o.index))
    assert called == [9]                                                       # op 9 not in x2_ops: the formula


# ---------------------------------------------------------------- more than 2 dimensions, clipping, which path runs
def test_softmax_topk_and_gather_nd_work_on_the_last_axis_of_3d_tensors():
    rng = np.random.default_rng(12)
    x = rng.integers(-128, 128, (3, 4, 6)).astype(np.int8)
    g = graph([("int8", x.shape, 0.2, 0), ("int8", x.shape, 1 / 256, -128)])
    got = E.execute(g, op("SOFTMAX", [0], [1], beta=1.0), [x])[0]
    assert got.tolist() == [[_softmax_row(r, 0.2, 1 / 256, -128, 1.0) for r in m] for m in x]
    v, i = E.OPS["TOPK_V2"](None, None, x, 2)
    for a in range(3):
        for b in range(4):
            want = sorted(range(6), key=lambda j: (-int(x[a, b, j]), j))[:2]
            assert i[a, b].tolist() == want and v[a, b].tolist() == [x[a, b, j] for j in want]
    idx = np.array([[[0, 1], [2, 3]], [[1, 0], [2, 2]]])                       # (2, 2, 2): pairs into x's first two axes
    nd = E.OPS["GATHER_ND"](None, None, x, idx)[0]
    assert nd.shape == (2, 2, 6) and nd[0, 1].tolist() == x[2, 3].tolist() and nd[1, 0].tolist() == x[1, 0].tolist()


def test_softmax_clips_a_certain_class_at_127():
    x = np.array([[127, -128, -128, -128]], np.int8)
    g = graph([("int8", x.shape, 0.5, 0), ("int8", x.shape, 1 / 256, -128)])
    y = E.execute(g, op("SOFTMAX", [0], [1], beta=1.0), [x])[0]
    assert y.tolist() == [[127, -128, -128, -128]]                               # 1.0 / (1/256) - 128 = 128 -> 127


def test_the_fast_x2_model_runs_only_when_asked(monkeypatch):
    import x2c.compiler.x2 as x2_fast
    from x2c.compiler.partition import load_hardware
    g, cop, x = _conv_graph__tflite_exec_ops(("CONV_2D", 3, 4, 3, 1, "SAME"))
    hw, calls = load_hardware(), []
    real = x2_fast.layer_sums
    monkeypatch.setattr(x2_fast, "layer_sums", lambda *a: calls.append(1) or real(*a))
    want = E.conv_op(g, cop, x[None])[0]
    for x2, used in (((1, hw), False), ((1, hw, False), False), ((1, hw, True), True)):
        calls.clear()
        assert np.array_equal(E.conv_op(g, cop, x[None], x2)[0], want)
        assert bool(calls) == used, x2


def test_execute_runs_a_conv_on_its_first_input_without_a_callback():
    g, cop, x = _conv_graph__tflite_exec_ops(("CONV_2D", 3, 4, 3, 1, "SAME"))
    ins = E._inputs(g, cop, {0: x[None]}.__getitem__)
    assert np.array_equal(E.execute(g, cop, ins)[0], E.conv_op(g, cop, x[None])[0])


def test_x2_cost_describes_the_layer_exactly(monkeypatch):
    from x2c.compiler import chip_x2
    seen = []
    monkeypatch.setattr(chip_x2, "layer_tiles", lambda a, hw: seen.append(dict(a)) or 7)
    g = graph([("int8", (1, 9, 8, 12), 0.1, 0), ("int8", (12, 3, 2, 4), 0.1, 0), ("int8", (1, 5, 4, 12), 0.1, 0),
               ("int8", (1, 5, 3, 12), 0.1, 0), ("int8", (1, 3, 2, 6), 0.1, 0)])
    assert E.x2_cost(g, op("CONV_2D", [0, 1, -1], [2])) == 5 * 4 * 7
    assert E.x2_cost(g, op("DEPTHWISE_CONV_2D", [0, 3, -1], [2])) == 5 * 4 * 7
    assert seen == [{"K": 12, "C": 12, "R": 3, "S": 2, "groups": 3}, {"K": 12, "C": 12, "R": 5, "S": 3, "groups": 12}]


# ====================================================================================================
# test_tflite_ir.py: G20: .tflite -> IR -> A1 plan. The builder is tested on a small hand-made graph (no file, no 'tflite' package);
# ====================================================================================================
class FakeGraph(TFLiteGraph):
    """A TFLiteGraph whose constants come from a dict instead of a file."""
    def __init__(self, tensors, ops, inputs, outputs, consts):
        super().__init__("fake.tflite", 3, tensors, ops, inputs, outputs)
        self._consts = consts

    def data(self, i):
        return self._consts.get(i)


def mini():
    """input 1x8x8x3 -> PAD 1 -> CONV 3x3/2 (4) -> SiLU -> CONV 1x1 (4) -> ADD(silu, conv) -> CONCAT(add, silu) -> out."""
    T = lambda i, name, shape, dtype="float32", const=False: Tensor(i, name, shape, dtype, const)
    t = [T(0, "in", (1, 8, 8, 3)), T(1, "pads", (4, 2), "int32", True), T(2, "padded", (1, 10, 10, 3)),
         T(3, "w0", (4, 3, 3, 3), "int8", True), T(4, "b0", (4,), "float32", True), T(5, "c0", (1, 4, 4, 4)),
         T(6, "sig", (1, 4, 4, 4)), T(7, "silu", (1, 4, 4, 4)),
         T(8, "w1", (4, 1, 1, 4), "int8", True), T(9, "b1", (4,), "float32", True), T(10, "c1", (1, 4, 4, 4)),
         T(11, "sum", (1, 4, 4, 4)), T(12, "cat", (1, 4, 4, 8))]
    t[3].scale = [0.1] * 4
    t[3].zero_point = [0] * 4
    conv = {"stride": (2, 2), "padding": "VALID", "dilation": (1, 1), "activation": None}
    ops = [Op(0, "PAD", [0, 1], [2]), Op(1, "CONV_2D", [2, 3, 4], [5], conv), Op(2, "LOGISTIC", [5], [6]),
           Op(3, "MUL", [5, 6], [7]), Op(4, "CONV_2D", [7, 8, 9], [10], dict(conv, stride=(1, 1))),
           Op(5, "ADD", [7, 10], [11]), Op(6, "CONCATENATION", [11, 7], [12], {"axis": 3, "activation": None})]
    consts = {1: np.array([[0, 0], [1, 1], [1, 1], [0, 0]], np.int32)}
    return FakeGraph(t, ops, [0], [12], consts)


@pytest.fixture(scope="module")
def hw():
    h = load_hardware()
    if not has_chip(h):
        pytest.skip("hardware_config.json is the old 0.1 file: run x2c chip config")
    return h


def test_the_builder_folds_pad_fuses_silu_and_keeps_other_ops():
    ir = build_ir_from_tflite(mini(), "mini")
    ops = [(n.name, n.op) for n in ir.nodes]
    assert ops == [("input", "input"), ("conv1", "conv2d"), ("silu3", "shape_preserving"), ("conv4", "pointwise_conv2d"),
                   ("add5", "add"), ("concat6", "other"), ("output", "output")]
    by = ir.by_name()
    assert by["conv1"].attrs["padding"] == 1 and by["conv1"].inputs == ["input"]      # PAD folded into the conv
    assert by["silu3"].attrs == {"kind": "silu"} and by["concat6"].attrs["source_op"] == "CONCATENATION"
    assert by["input"].out.shape == (1, 3, 8, 8) and by["concat6"].out.shape == (1, 8, 4, 4)   # NHWC -> NCHW
    errors, warnings = validate_ir(ir)
    assert errors == [] and any("'other'" in w for w in warnings)


def test_a1_plans_the_mini_graph_and_lists_what_has_no_block(hw):
    ir = build_ir_from_tflite(mini(), "mini")
    plan = propose_partition_baseline(ir, hw)
    assert validate_partition(ir, plan, hw) == []
    assert plan["totals"]["x2_nodes"] == 2
    why = {u["node"]: u["why"] for u in plan["efpga"]["uncosted_nodes"]}
    assert why == {"silu3": "SiLU: no eFPGA block yet (only ReLU is built)",
                   "concat6": "CONCATENATION: no eFPGA block yet"}


def test_an_asymmetric_same_padding_gets_a_symmetric_equivalent_or_an_other_node():
    from x2c.compiler.ir import validate_ir
    g = mini()
    g.ops[4].options = dict(g.ops[4].options, padding="SAME", stride=(2, 2))
    g.tensors[8].shape = (4, 3, 3, 4)
    ir = build_ir_from_tflite(g, "asym")
    assert not validate_ir(ir)[0]
    n = next(n for n in ir.nodes if n.origin.get("tflite_index") == 4)
    assert (n.op in ("conv2d", "pointwise_conv2d") and n.attrs["padding"] >= 0) or (n.op == "other" and n.origin.get("ir_note"))


def test_spec_crosscheck_matches_by_tflite_op_index():
    from x2c.inputs.sources import crosscheck
    ir = build_ir_from_tflite(mini(), "mini")
    spec = """Network M {
    Layer Conv2D {
        Type: Conv
        Stride { X: 2, Y: 2 }
        Dimensions { K: 4, C: 3, R: 3, S: 3, Y: 8, X: 8 }
        Dataflow {
            // Parsed from CONV_2D op 1.
        }
    }

    Layer Conv2D_1 {
        Type: Conv
        Stride { X: 1, Y: 1 }
        Dimensions { K: 5, C: 4, R: 1, S: 1, Y: 4, X: 4 }
        Dataflow {
            // Parsed from CONV_2D op 4.
        }
    }
}"""
    r = crosscheck(ir, spec)
    assert r["spec_layers"] == 2 and r["matched"] == 1
    assert r["mismatches"] == [{"spec_layer": "Conv2D_1", "ir_node": "conv4", "differences": ["K spec 5 vs model 4"]}]


@pytest.mark.skipif(not YOLO.is_file(), reason="yolo26n_int8.tflite not here (BMsemi_Model or X2C_TFLITE_FILE)")
def test_the_real_yolo26n_graph(hw):
    pytest.importorskip("tflite")
    import x2c.inputs.sources as tflite_model
    g = tflite_model.load(YOLO)
    assert len(g.ops) == 413 and g.op_counts()["CONV_2D"] == 94 and g.op_counts()["DEPTHWISE_CONV_2D"] == 8
    conv0 = next(op for op in g.ops if op.type == "CONV_2D")
    w = g.data(conv0.inputs[1])
    assert w.shape == (16, 3, 3, 3) and w.dtype == np.int8 and len(g.tensors[conv0.inputs[1]].scale) == 16
    ir = build_ir_from_tflite(g, "yolo26n")
    errors, _ = validate_ir(ir)
    assert errors == []
    matrix = [n for n in ir.nodes if n.op in ("conv2d", "pointwise_conv2d", "depthwise_conv2d")]
    assert len(matrix) == 102 and sum(n.op == "depthwise_conv2d" for n in matrix) == 8
    plan = propose_partition_baseline(ir, hw)
    assert validate_partition(ir, plan, hw) == []
    assert plan["efpga"]["pins"]["used"] == 36 and plan["efpga"]["fits"]          # engine + operators: x2_engine2_ops
    assert plan["chip"]["totals"]["tiles"] > 2 * hw["x2"]["blocks"]          # far more tiles than X2 blocks


# ====================================================================================================
# test_epilogue.py: The conv epilogue (compiler/program.py, hardware/operators/x2_epilogue.v): the operator's add-and-shift requant
# ====================================================================================================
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
STUB = FIXTURES / "engine_ops/stub_engine.v"            # accumulator n holds n * 123457 - 600000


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
    import x2c.commands.evals as EV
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
    import x2c.verification.rtl as F
    from x2c.verification.rtl import _yosys
    try:
        exe = _yosys()
    except RuntimeError:
        pytest.skip("Yosys not installed (pip install yowasp-yosys)")
    import os
    assert F.prove_epilogue(tmp_path / "good", dict(os.environ), yosys=exe)["result"] == "proved"
    bad = F.prove_epilogue(tmp_path / "bad", dict(os.environ), mutate=True, yosys=exe)
    assert bad["result"] == "counterexample" and "e" in bad["values"]


# ====================================================================================================
# any fully INT8 .tflite model (G60): every op against TFLite's reference kernels, deploy and run on new inputs
# ====================================================================================================
SMALL = ["mlp", "mnist_cnn", "audio_1d", "op_mix", "shape_ops", "seq_ops", "conv_variants"]


@pytest.mark.parametrize("name", SMALL + ["keras_mobilenet_v2"])
def test_every_op_of_the_test_models_equals_tflite(name):
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("tflite")
    import x2c.inputs.sources as S
    path = FIXTURES / "tflite" / f"{name}.tflite"
    g, it = S.load(path), E.interpreter(path)
    assert E.reference_loads(path) and "reference" in it.x2c_kernels
    for seed in range(2):
        E.run_model(it, E.model_input(it, seed))
        rows = E.check_ops(g, it)
        bad = [r for r in rows if r.get("mismatches") or (r.get("error") and E.ours(g, next(o for o in g.ops if o.index == r["op"])))]
        assert not bad, bad
    assert E.by_tflite(g) == ({"ELU": 1, "AVERAGE_POOL_2D": 1} if name == "op_mix" else {})    # float32 ops in op_mix


@pytest.mark.parametrize("name", SMALL)
def test_deploy_and_run_any_int8_model(tmp_path, name):
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("tflite")
    from types import SimpleNamespace
    import x2c.commands.deploy as D
    out = tmp_path / name
    assert D.main_tflite(["--tflite", str(FIXTURES / "tflite" / f"{name}.tflite"), "--out", str(out)]) == 0
    rep = json.loads((out / "report.json").read_text())
    c = rep["checks"]
    assert rep["ok"] and c["chained_exact"] and c["bytes_match_layers"] == c["layers"] > 0 and c["free_output_values_different"] == 0
    assert c["host_ops_by_tflite_kernel"] == ({"ELU": 1, "AVERAGE_POOL_2D": 1} if name == "op_mix" else {})
    man = json.loads((out / "manifest.json").read_text())
    assert set(man["split"]["x2"]) <= set(E.CONV_OPS)
    r = D.run_bundle(out, np.random.default_rng(5).integers(-128, 128, size=man["input"]["shape"]).astype(np.int8), say=lambda s: None)
    assert r["tflite"]["output_values_different"] == 0 and r["tflite"]["anchored_chain_exact"]


def test_fully_connected_and_transpose_conv_are_x2_matrix_ops():
    pytest.importorskip("tflite")
    import x2c.inputs.sources as S
    g = S.load(FIXTURES / "tflite" / "conv_variants.tflite")
    tc = next(op for op in g.ops if op.type == "TRANSPOSE_CONV")
    a = E.matrix_attrs(g, tc)
    assert E.data_in(tc) == tc.inputs[2] and a["groups"] == 1 and E.matrix_weights(g, tc).shape == (a["K"], a["C"], a["R"], a["S"])
    pytest.importorskip("ai_edge_litert")
    path = FIXTURES / "tflite" / "seq_ops.tflite"
    g = S.load(path)
    fc = next(op for op in g.ops if op.type == "FULLY_CONNECTED")
    it = E.interpreter(path)
    assert E.runtime_shapes(g, E.run_model(it, E.model_input(it))) > 0           # the file stores (1, 1) placeholders
    assert E.matrix_attrs(g, fc)["R"] == 1 and E.positions(g, fc) == 20          # every row of the (1, 20, 10) input


def test_fully_connected_rounds_once_and_convs_twice():
    """TFLite's reference FULLY_CONNECTED (ai-edge-litert 2.4.1) rounds once; its convs round twice. On 0.49905 the
    two differ (seen on seq_ops: TFLite gives -128 for acc 178, M 1541296541, shift -8, zero point -128)."""
    acc, M, sh = np.array([178]), 1541296541, -8
    assert E.multiply_by_quantized_multiplier_single(acc, M, sh)[0] == 0
    assert E.multiply_by_quantized_multiplier(acc, M, sh)[0] == 1


def test_a_float_model_is_refused_with_how_to_quantize(tmp_path, capsys):
    pytest.importorskip("tflite")
    import x2c.commands.deploy as D
    import x2c.inputs.sources as S
    g = S.load(FIXTURES / "tflite" / "mlp.tflite")
    fc = next(op for op in g.ops if op.type == "FULLY_CONNECTED")
    g.tensors[fc.inputs[1]].dtype = "float32"
    assert D.not_int8(g) == ["FULLY_CONNECTED"]
