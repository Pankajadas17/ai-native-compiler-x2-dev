"""G21: one .tflite conv layer on the X2, checked exactly (x2c eval yolo-layer0). Synthetic layers need no file and no
simulator (an ideal X2 stand-in is passed in); the real YOLO26n layer 0 runs when the .tflite file is available."""
import os
from pathlib import Path

import numpy as np
import pytest

from x2c.verification import tflite_conv as tc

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
    res = tc.check(YOLO, img, samples=32, x2_fn=ideal_x2, use_tflite=False)
    assert res["output_shape"] == [320, 320, 16] and res["stride"] == 2 and res["padding"] == 1
    assert res["x2"]["equal"] and res["x2"]["values_checked"] == 32 * 16
