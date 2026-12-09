"""G91: x2c compare (a layer on the X2 vs a reference's float embedding values): the parts that need no TFLite."""
import numpy as np

from x2c.commands import compare as C
from x2c.frontend.sources import Op, Tensor, TFLiteGraph


def test_embedding_csv_and_npy_load_to_the_same_hwk_array(tmp_path):
    e = np.arange(2 * 3 * 4, dtype=np.float64).reshape(2, 3, 4) / 7 - 1
    rows = ["y,x,c0,c1,c2,c3"] + [f"{y},{x}," + ",".join(repr(float(v)) for v in e[y, x]) for y in range(2) for x in range(3)]
    (tmp_path / "e.csv").write_text("\n".join(rows) + "\n")
    np.save(tmp_path / "e.npy", e[None].astype(np.float32))
    assert np.array_equal(C.load_embedding(tmp_path / "e.csv"), e)
    assert np.allclose(C.load_embedding(tmp_path / "e.npy"), e, atol=1e-6)


def test_verdict_match_within_int8_rounding_and_different_otherwise():
    rng = np.random.default_rng(0)
    e = rng.normal(0, 5, (8, 8, 3))
    step = 0.5
    near = e + rng.uniform(-0.3, 0.3, e.shape)                     # under one INT8 step off: a match
    r = C.compare(e, near, step)
    assert r["match"] and r["corr"] > 0.999 and r["max_diff_in_int8_steps"] <= 1.5 and len(r["channels"]) == 3
    far = near.copy()
    far[0, 0, 1] += 20                                             # one value far off (e.g. another input): different
    assert not C.compare(e, far, step)["match"]


def _graph(with_silu):
    t = [Tensor(0, "in", (1, 4, 4, 3), "INT8", False), Tensor(1, "conv", (1, 4, 4, 2), "INT8", False, [0.5], [-3]),
         Tensor(2, "sig", (1, 4, 4, 2), "INT8", False), Tensor(3, "mul", (1, 4, 4, 2), "INT8", False)]
    ops = [Op(0, "CONV_2D", [0], [1], {"activation": "NONE"})]
    if with_silu:
        ops += [Op(1, "LOGISTIC", [1], [2]), Op(2, "MUL", [1, 2], [3])]
    return TFLiteGraph("m.tflite", 3, t, ops, [0], [3 if with_silu else 1])


def test_silu_is_found_after_the_layer_and_applied_to_the_dequantized_int8():
    g = _graph(True)
    op = g.ops[0]
    assert C.activation_after(g, op) == "silu"
    assert C.activation_after(_graph(False), op) == "none"
    y = np.array([[-3, 7]], dtype=np.int8)                          # (q - zp) * scale = 0 and 5
    v, step = C.to_float(g, op, y, "silu")
    assert step == 0.5 and v[0, 0] == 0 and np.isclose(v[0, 1], 5 / (1 + np.exp(-5)))
