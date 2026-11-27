"""
Read a .tflite model WITHOUT running it: every op, the tensors that connect them, shapes, and the constant tensors
(INT8 weights with their per-channel scales and zero points, biases). Uses the `tflite` package: the flatbuffer schema
as plain Python, no TensorFlow and no interpreter. Read-only: the file is never changed.

What you get (plain dataclasses, so the IR builder and the tests do not depend on the flatbuffer classes):
  TFLiteGraph.tensors[i]   Tensor(name, shape, dtype, scale, zero_point, quantized_dimension, constant)
  TFLiteGraph.ops[j]       Op(index, type, inputs, outputs, options)   inputs/outputs = tensor indices (-1 = none)
  TFLiteGraph.data(i)      the constant data of tensor i as a NumPy array (None for an activation)

Options are read for the ops the compiler maps: CONV_2D / DEPTHWISE_CONV_2D (stride, padding SAME|VALID, dilation,
fused activation, depth multiplier), MAX_POOL_2D (filter, stride, padding), CONCATENATION (axis), and for the INT8
executor (verification/tflite_exec.py): STRIDED_SLICE masks, BATCH_MATMUL adj_x/adj_y, RESIZE_NEAREST_NEIGHBOR flags,
SOFTMAX beta, REDUCE_MAX keep_dims, GATHER axis, ADD/SUB/MUL fused activation.
Shapes are TFLite's own (NHWC for 4-D activations); the IR builder converts.
"""
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_DTYPES = {0: ("float32", np.float32), 1: ("float16", np.float16), 2: ("int32", np.int32), 3: ("uint8", np.uint8),
           4: ("int64", np.int64), 6: ("bool", np.bool_), 7: ("int16", np.int16), 9: ("int8", np.int8)}
_PADDING = {0: "SAME", 1: "VALID"}
_ACT = {0: None, 1: "RELU", 2: "RELU_N1_TO_1", 3: "RELU6", 4: "TANH", 5: "SIGN_BIT", 6: "SIGMOID"}


@dataclass
class Tensor:
    index: int
    name: str
    shape: tuple
    dtype: str
    constant: bool
    scale: list = field(default_factory=list)
    zero_point: list = field(default_factory=list)
    quantized_dimension: int = 0


@dataclass
class Op:
    index: int
    type: str
    inputs: list
    outputs: list
    options: dict = field(default_factory=dict)


@dataclass
class TFLiteGraph:
    path: str
    version: int
    tensors: list
    ops: list
    inputs: list
    outputs: list
    _buf: bytes = field(default=b"", repr=False)
    _where: dict = field(default_factory=dict, repr=False)      # tensor index -> (offset, size) of its data in _buf

    def data(self, i):
        t = self.tensors[i]
        if not t.constant:
            return None
        off, size = self._where[i]
        arr = np.frombuffer(self._buf[off:off + size], dtype=_DTYPES[_dtype_code(t.dtype)][1])
        return arr.reshape(t.shape) if t.shape else arr

    def producer(self):
        """tensor index -> the op that writes it."""
        return {o: op for op in self.ops for o in op.outputs if o >= 0}

    def consumers(self):
        out = {}
        for op in self.ops:
            for i in op.inputs:
                if i >= 0:
                    out.setdefault(i, []).append(op)
        return out

    def op_counts(self):
        c = {}
        for op in self.ops:
            c[op.type] = c.get(op.type, 0) + 1
        return dict(sorted(c.items(), key=lambda kv: (-kv[1], kv[0])))


def _dtype_code(name):
    return next(k for k, (n, _) in _DTYPES.items() if n == name)


def _options(tfl, op, kind):
    t = op.BuiltinOptions()
    if t is None:
        return {}
    if kind in ("CONV_2D", "DEPTHWISE_CONV_2D"):
        o = (tfl.Conv2DOptions if kind == "CONV_2D" else tfl.DepthwiseConv2DOptions)()
        o.Init(t.Bytes, t.Pos)
        d = {"stride": (o.StrideH(), o.StrideW()), "padding": _PADDING.get(o.Padding(), o.Padding()),
             "dilation": (o.DilationHFactor(), o.DilationWFactor()), "activation": _ACT.get(o.FusedActivationFunction())}
        if kind == "DEPTHWISE_CONV_2D":
            d["depth_multiplier"] = o.DepthMultiplier()
        return d
    if kind in ("MAX_POOL_2D", "AVERAGE_POOL_2D"):
        o = tfl.Pool2DOptions()
        o.Init(t.Bytes, t.Pos)
        return {"filter": (o.FilterHeight(), o.FilterWidth()), "stride": (o.StrideH(), o.StrideW()),
                "padding": _PADDING.get(o.Padding(), o.Padding()), "activation": _ACT.get(o.FusedActivationFunction())}
    if kind == "CONCATENATION":
        o = tfl.ConcatenationOptions()
        o.Init(t.Bytes, t.Pos)
        return {"axis": o.Axis(), "activation": _ACT.get(o.FusedActivationFunction())}
    simple = {"STRIDED_SLICE": ("StridedSliceOptions", {"begin_mask": "BeginMask", "end_mask": "EndMask",
                                                        "ellipsis_mask": "EllipsisMask", "new_axis_mask": "NewAxisMask",
                                                        "shrink_axis_mask": "ShrinkAxisMask"}),
              "BATCH_MATMUL": ("BatchMatMulOptions", {"adj_x": "AdjX", "adj_y": "AdjY"}),
              "RESIZE_NEAREST_NEIGHBOR": ("ResizeNearestNeighborOptions", {"align_corners": "AlignCorners",
                                                                          "half_pixel_centers": "HalfPixelCenters"}),
              "SOFTMAX": ("SoftmaxOptions", {"beta": "Beta"}),
              "REDUCE_MAX": ("ReducerOptions", {"keep_dims": "KeepDims"}),
              "GATHER": ("GatherOptions", {"axis": "Axis", "batch_dims": "BatchDims"})}
    if kind in simple:
        cls, fields = simple[kind]
        o = getattr(tfl, cls)()
        o.Init(t.Bytes, t.Pos)
        return {k: getattr(o, f)() for k, f in fields.items()}
    if kind in ("ADD", "SUB", "MUL"):
        o = getattr(tfl, kind.capitalize() + "Options")()
        o.Init(t.Bytes, t.Pos)
        return {"activation": _ACT.get(o.FusedActivationFunction())}
    return {}


def load(path):
    """Parse a .tflite file into a TFLiteGraph (one subgraph: the main model)."""
    try:
        import tflite as tfl
    except ImportError as e:
        raise RuntimeError("reading .tflite needs the 'tflite' package (uv add tflite)") from e
    path = Path(path)
    buf = path.read_bytes()
    m = tfl.Model.GetRootAsModel(buf, 0)
    if m.SubgraphsLength() < 1:
        raise ValueError(f"{path.name}: no subgraph")
    codes = [tfl.opcode2name(max(m.OperatorCodes(i).BuiltinCode(), m.OperatorCodes(i).DeprecatedBuiltinCode()))
             for i in range(m.OperatorCodesLength())]
    sg = m.Subgraphs(0)
    base = np.frombuffer(buf, dtype=np.uint8).ctypes.data
    tensors, where = [], {}
    for i in range(sg.TensorsLength()):
        t = sg.Tensors(i)
        if t.Type() not in _DTYPES:
            raise ValueError(f"tensor {i} ({t.Name().decode()}): unsupported type code {t.Type()}")
        b = m.Buffers(t.Buffer())
        const = False
        if b is not None and b.DataLength() > 0:                       # data inside the flatbuffer
            vec = b.DataAsNumpy()                                       # a view into buf: find where it starts
            off = vec.ctypes.data - base
            if not 0 <= off <= len(buf) - b.DataLength():
                raise ValueError(f"tensor {i}: cannot locate its data in the file")
            where[i], const = (int(off), int(b.DataLength())), True
        elif b is not None and b.Offset() > 1:                         # data after the flatbuffer (large models)
            where[i], const = (int(b.Offset()), int(b.Size())), True
        q = t.Quantization()
        scale = q.ScaleAsNumpy().tolist() if q is not None and q.ScaleLength() else []
        zp = q.ZeroPointAsNumpy().tolist() if q is not None and q.ZeroPointLength() else []
        tensors.append(Tensor(i, t.Name().decode(), tuple(int(d) for d in t.ShapeAsNumpy()) if t.ShapeLength() else (),
                              _DTYPES[t.Type()][0], const, [float(s) for s in scale], [int(z) for z in zp],
                              int(q.QuantizedDimension()) if q is not None else 0))
    ops = []
    for j in range(sg.OperatorsLength()):
        op = sg.Operators(j)
        kind = codes[op.OpcodeIndex()]
        ops.append(Op(j, kind, [int(op.Inputs(k)) for k in range(op.InputsLength())],
                      [int(op.Outputs(k)) for k in range(op.OutputsLength())], _options(tfl, op, kind)))
    return TFLiteGraph(str(path), int(m.Version()), tensors, ops,
                       [int(sg.Inputs(k)) for k in range(sg.InputsLength())],
                       [int(sg.Outputs(k)) for k in range(sg.OutputsLength())], buf, where)
