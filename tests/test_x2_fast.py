"""The fast engine model (compiler/x2_fast.py) and x2c deploy --tflite / x2c run on .tflite bundles.
The fast model must equal NumPy, the packer's model (x2_pack.run_layer) and the exact chip bytes (chip_program)."""
import copy
import os
from types import SimpleNamespace as NS

import numpy as np
import pytest

from tests.conftest import yolo_full_int8_file
from x2c.compiler import chip_x2
from x2c.compiler import x2_fast as F
from x2c.compiler import x2_pack as xp
from x2c.compiler.partition import load_hardware

SHAPES = [{"K": 4, "C": 8, "R": 3, "S": 3, "groups": 1}, {"K": 8, "C": 8, "R": 3, "S": 3, "groups": 8},
          {"K": 10, "C": 40, "R": 1, "S": 1, "groups": 1}, {"K": 64, "C": 64, "R": 3, "S": 3, "groups": 1},
          {"K": 16, "C": 3, "R": 3, "S": 3, "groups": 1}, {"K": 12, "C": 12, "R": 3, "S": 3, "groups": 4}]


def hw(bits):
    h = copy.deepcopy(load_hardware())
    h["x2"]["cell_bits"] = bits
    return h


@pytest.mark.parametrize("bits", [1, 4])
@pytest.mark.parametrize("a", SHAPES)
def test_fast_model_equals_numpy_and_the_packer(bits, a):
    rng = np.random.default_rng(len(SHAPES) * bits + a["K"])
    W = rng.integers(-128, 128, (a["K"], a["C"] // a["groups"], a["R"], a["S"]))
    pkg = xp.pack_layer("t", a, W, hw(bits))
    g, taps, _ = chip_x2.layer_shape(a)
    X = rng.integers(0, 256, (300, g, taps))
    y = F.layer_sums(pkg, X)
    assert np.array_equal(y, xp.reference(W, X, a))
    assert np.array_equal(y[:7], xp.run_layer(pkg, X[:7])[0])


@pytest.mark.parametrize("a", SHAPES[:4])
def test_fast_model_equals_the_chip_bytes(a):
    rng = np.random.default_rng(a["C"])
    W = rng.integers(-128, 128, (a["K"], a["C"] // a["groups"], a["R"], a["S"]))
    pkg = xp.pack_layer("t", a, W, hw(1))
    g, taps, _ = chip_x2.layer_shape(a)
    assert F.check_against_bytes(pkg, rng.integers(0, 256, (6, g, taps)), np.array([0, 3, 5]))


def test_a_wrong_cell_is_seen():
    a = SHAPES[2]
    rng = np.random.default_rng(9)
    W = rng.integers(-128, 128, (a["K"], a["C"], 1, 1))
    pkg = xp.pack_layer("t", a, W, hw(1))
    X = rng.integers(1, 256, (20, 1, a["C"]))
    good = F.layer_sums(pkg, X)
    bad = copy.deepcopy(pkg)
    r, c = np.argwhere(np.asarray(bad.cells[0]) == 1)[0]
    bad.cells[0] = np.array(bad.cells[0])
    bad.cells[0][r, c] = 0                                                       # one cell RESET by mistake
    assert not np.array_equal(F.layer_sums(bad, X), good)


def test_unsupported_ops_are_listed():
    from x2c.commands import deploy_tflite as DT
    g = NS(ops=[NS(type="CONV_2D"), NS(type="HARD_SWISH"), NS(type="ADD"), NS(type="HARD_SWISH")])
    assert DT.unsupported(g) == {"HARD_SWISH": 2}



def test_real_yolo26n_deploy_and_run(tmp_path):
    """About 5 minutes: only with X2C_SLOW=1 (and the file + ai-edge-litert)."""
    path = yolo_full_int8_file()
    if path is None or os.environ.get("X2C_SLOW") != "1":
        pytest.skip("set X2C_SLOW=1 with yolo26n_full_integer_quant.tflite present")
    pytest.importorskip("ai_edge_litert")
    from x2c.commands import deploy_tflite as DT
    from x2c.commands import run as R
    assert DT.main(["--tflite", str(path), "--name", "y", "--out", str(tmp_path / "y")]) == 0
    assert R.main([str(tmp_path / "y"), "--random", "3"]) == 0


@pytest.mark.parametrize("bits", [1, 4])
def test_counts_are_clamped_at_the_x2_ceiling_like_the_packer(bits):
    """Packages never reach the ceiling (the packer sizes TDC_TIME_OUT for the worst count), so force a low one:
    the fast model must clamp exactly where the X2 model does."""
    import dataclasses
    a = SHAPES[3]
    rng = np.random.default_rng(11)
    W = rng.integers(-128, 128, (a["K"], a["C"], a["R"], a["S"]))
    pkg = dataclasses.replace(xp.pack_layer("t", a, W, hw(bits)), required_tdc_time_out=1)     # ceiling 511
    g, taps, _ = chip_x2.layer_shape(a)
    X = rng.integers(200, 256, (5, g, taps))                                                   # big inputs: counts > 255
    y = F.layer_sums(pkg, X)
    assert np.array_equal(y, xp.run_layer(pkg, X)[0])
    assert not np.array_equal(y, xp.reference(W, X, a))                                        # the clamp really acted
