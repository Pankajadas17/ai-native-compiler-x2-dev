"""The INT8 executor (verification/tflite_exec.py): each op family against an independent scalar copy of TFLite's
reference kernel or a plain definition, on fake tensors; the real YOLO26n file (op by op and chained) when present."""
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.conftest import yolo_full_int8_file
from x2c.verification import tflite_exec as E
from x2c.verification import tflite_int8 as T
from tests.test_tflite_int8 import _c_mbqm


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
    with pytest.raises(NotImplementedError, match="not implemented"):
        E.execute(graph([("int8", (2,), 1.0, 0)]), op("HARD_SWISH", [0], [0]), [np.zeros(2, np.int8)])



def test_real_yolo26n_whole_model_equals_tflite():
    path = yolo_full_int8_file()
    if path is None:
        pytest.skip("yolo26n_full_integer_quant.tflite not here (BMsemi_Model or X2C_TFLITE_FULL)")
    pytest.importorskip("ai_edge_litert")
    from x2c.inputs import tflite_model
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
