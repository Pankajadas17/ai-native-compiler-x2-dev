"""G20: .tflite -> IR -> A1 plan. The builder is tested on a small hand-made graph (no file, no 'tflite' package);
the reader and the whole YOLO26n graph run when the real file is available (BMsemi_Model checkout, or the path in
X2C_TFLITE_FILE)."""
import os
from pathlib import Path

import numpy as np
import pytest

from x2c.compiler.ir_from_tflite import build_ir_from_tflite
from x2c.compiler.ir_validate import validate_ir
from x2c.compiler.partition import has_chip, load_hardware, propose_partition_baseline, validate_partition
from x2c.inputs.tflite_model import Op, Tensor, TFLiteGraph

ROOT = Path(__file__).resolve().parents[1]
YOLO = Path(os.environ.get("X2C_TFLITE_FILE") or
            ROOT / "BMsemi_Model" / "projects" / "3_example_models" / "Yolo26_INT8_mac" / "yolo26n_int8.tflite")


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


def test_an_asymmetric_same_padding_is_refused():
    g = mini()
    g.ops[4].options = dict(g.ops[4].options, padding="SAME", stride=(2, 2))
    g.tensors[8].shape = (4, 3, 3, 4)
    with pytest.raises(ValueError, match="asymmetric"):
        build_ir_from_tflite(g, "bad")


def test_spec_crosscheck_matches_by_tflite_op_index():
    from x2c.inputs.maestro_spec import crosscheck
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
    from x2c.inputs import tflite_model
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
