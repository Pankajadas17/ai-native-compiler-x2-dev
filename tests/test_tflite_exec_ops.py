"""The INT8 executor op by op (verification/tflite_exec.py), each against an independent scalar copy of TFLite's
reference kernel or a plain definition, on fake tensors: no TFLite, no model file, so these run everywhere (mutation
testing found the real-file test was the only check of many ops)."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.test_tflite_exec import graph, op
from tests.test_tflite_int8 import _c_mbqm, fake
from x2c.verification import tflite_exec as E
from x2c.verification import tflite_int8 as T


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
    for mask in ("ellipsis_mask", "new_axis_mask", "shrink_axis_mask"):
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
def _conv_graph(case):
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
    g, cop, x = _conv_graph(case)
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
    h = NS(index=2, type="HARD_SWISH", inputs=[3], outputs=[4], options={})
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
    assert rows[2] == {"op": 2, "type": "HARD_SWISH", "error": "op 2: HARD_SWISH is not implemented"}
    f = np.load(tmp_path / "ev" / "op0_MUL.npz")
    assert sorted(f.files) == ["in0", "in1", "ours_out0", "tflite_out0"]
    assert np.array_equal(f["tflite_out0"], wrong_mul) and np.array_equal(f["ours_out0"], mul)
    assert sorted(p.name for p in (tmp_path / "ev").iterdir()) == ["op0_MUL.npz", "op1_SOFTMAX.npz"]
    t[2], t[3] = mul, E.execute(g, s, [wrong_mul])[0]
    rows = E.check_ops(g, it, types={"MUL"}, evidence_dir=tmp_path / "ev2")
    assert rows == [{"op": 0, "type": "MUL", "mismatches": 0, "values": 6}] and not (tmp_path / "ev2").exists()


def test_run_with_x2_ops_and_a_callback():
    from x2c.compiler.partition import load_hardware
    g, cop, x = _conv_graph(("CONV_2D", 3, 8, 3, 1, "SAME"))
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
    from x2c.compiler import x2_fast
    from x2c.compiler.partition import load_hardware
    g, cop, x = _conv_graph(("CONV_2D", 3, 4, 3, 1, "SAME"))
    hw, calls = load_hardware(), []
    real = x2_fast.layer_sums
    monkeypatch.setattr(x2_fast, "layer_sums", lambda *a: calls.append(1) or real(*a))
    want = E.conv_op(g, cop, x[None])[0]
    for x2, used in (((1, hw), False), ((1, hw, False), False), ((1, hw, True), True)):
        calls.clear()
        assert np.array_equal(E.conv_op(g, cop, x[None], x2)[0], want)
        assert bool(calls) == used, x2


def test_execute_runs_a_conv_on_its_first_input_without_a_callback():
    g, cop, x = _conv_graph(("CONV_2D", 3, 4, 3, 1, "SAME"))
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
