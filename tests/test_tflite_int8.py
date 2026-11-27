"""TFLite INT8 convs on the X2 path (verification/tflite_int8.py): the requantization against a line-by-line copy of
TFLite's C code, the conv against a naive loop (SAME padding, stride 2, grouped, depthwise), the X2 paths against the
accumulators. The real YOLO26n file is checked when present (BMsemi_Model or X2C_TFLITE_FULL) with ai-edge-litert."""
import os
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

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


def _real_file():
    for p in (os.environ.get("X2C_TFLITE_FULL"),
              Path(__file__).resolve().parents[1] / "BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite"):
        if p and Path(p).is_file():
            return Path(p)
    return None


def test_real_yolo26n_full_integer_quant():
    path = _real_file()
    if path is None:
        pytest.skip("yolo26n_full_integer_quant.tflite not here (BMsemi_Model or X2C_TFLITE_FULL)")
    pytest.importorskip("ai_edge_litert")
    from x2c.inputs import tflite_model
    convs = [op.index for op in tflite_model.load(path).ops if op.type in T.CONV_OPS]
    assert len(convs) == 102
    r = T.check(path, samples=1, ops=set(convs[:3] + convs[-2:]))
    assert r["ok"] and r["formula_exact_layers"] == 5
