"""
TFLite graph -> local IR (S03), so A1 can plan a real model file (first user: YOLO26n INT8 from BMsemi_Model).

  CONV_2D               -> conv2d (pointwise_conv2d when 1x1)      matrix ops: X2 candidates
  DEPTHWISE_CONV_2D     -> depthwise_conv2d (groups = C = K, depth multiplier 1)
  PAD -> CONV (VALID)   -> folded into the conv's padding (only symmetric H/W padding; otherwise PAD stays 'other')
  LOGISTIC(x), MUL(x,.) -> one shape_preserving node, kind "silu"  (x * sigmoid(x), as Ultralytics exports SiLU)
  LOGISTIC alone        -> shape_preserving, kind "sigmoid"
  ADD of two activations of the same shape -> add
  MAX_POOL_2D that keeps the size -> pool
  everything else       -> other (attrs.source_op = the TFLite op: CONCATENATION, SLICE, RESIZE_NEAREST_NEIGHBOR,
                           RESHAPE, TRANSPOSE, SOFTMAX, BATCH_MATMUL, SUB, MUL by a constant, ...)

Shapes: 4-D activations are NHWC in TFLite and NCHW in the IR (1, C, H, W); other ranks are kept as they are.
Constants (weights, biases, shape tensors) are not nodes. Node names are '<op><index>' with the TFLite op index, so
BMsemi's spec files ("Parsed from CONV_2D op 2") can be matched exactly.
Every conv records its weight tensor, per-channel scales and bias tensor in origin, for the layer checks.
"""
from x2c.compiler.ir import IRGraph, IRNode, TensorType

_SHORT = {"CONV_2D": "conv", "DEPTHWISE_CONV_2D": "dwconv", "LOGISTIC": "sigmoid", "MUL": "mul", "ADD": "add",
          "MAX_POOL_2D": "maxpool", "CONCATENATION": "concat", "SLICE": "slice", "RESHAPE": "reshape",
          "TRANSPOSE": "transpose", "RESIZE_NEAREST_NEIGHBOR": "resize", "SOFTMAX": "softmax", "BATCH_MATMUL": "matmul",
          "SUB": "sub", "PAD": "pad"}


def _nchw(shape):
    return (shape[0], shape[3], shape[1], shape[2]) if len(shape) == 4 else tuple(shape)


def _sym_pad(g, pad_op):
    """PAD's [[n0,n1],[h0,h1],[w0,w1],[c0,c1]] -> p if it pads only H and W, symmetrically, by p; else None."""
    pads = g.data(pad_op.inputs[1]) if len(pad_op.inputs) > 1 else None
    if pads is None or pads.shape != (4, 2):
        return None
    (n0, n1), (h0, h1), (w0, w1), (c0, c1) = pads.tolist()
    if n0 or n1 or c0 or c1 or not (h0 == h1 == w0 == w1):
        return None
    return int(h0)


def build_ir_from_tflite(g, name, meta=None):
    """Returns an IRGraph. Raises ValueError for a conv the IR cannot describe (dilation, non-square stride, ...)."""
    prod = g.producer()
    cons = g.consumers()
    node_of = {}                    # tensor index -> IR node name that produces it
    nodes, skip = [], set()
    for i in g.inputs:
        t = g.tensors[i]
        nodes.append(IRNode("input", "input", [], TensorType(_nchw(t.shape), t.dtype), {}, {"tflite_tensor": t.name}))
        node_of[i] = "input"

    def act_inputs(op):
        return [i for i in op.inputs if i >= 0 and not g.tensors[i].constant]

    # SiLU pairs: MUL(x, LOGISTIC(x)) with that LOGISTIC used only by this MUL
    silu_of = {}
    for op in g.ops:
        if op.type != "MUL" or len(act_inputs(op)) != 2:
            continue
        a, b = act_inputs(op)
        for x, y in ((a, b), (b, a)):
            lg = prod.get(y)
            if lg is not None and lg.type == "LOGISTIC" and lg.inputs[0] == x and len(cons.get(y, [])) == 1:
                silu_of[op.index] = (x, lg.index)
                skip.add(lg.index)
                break
    # PADs folded into the conv that reads them
    pad_into = {}
    for op in g.ops:
        if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D") and op.options.get("padding") == "VALID":
            p = prod.get(op.inputs[0])
            if p is not None and p.type == "PAD" and len(cons.get(op.inputs[0], [])) == 1:
                amount = _sym_pad(g, p)
                if amount is not None:
                    pad_into[op.index] = (p, amount)
                    skip.add(p.index)

    for op in g.ops:
        if op.index in skip:
            continue
        out_t = g.tensors[op.outputs[0]]
        shape = _nchw(out_t.shape)
        nm = f"{_SHORT.get(op.type, op.type.lower())}{op.index}"
        origin = {"tflite_op": op.type, "tflite_index": op.index, "tflite_output": out_t.name}
        if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            src, pad = op.inputs[0], 0
            if op.index in pad_into:
                p_op, pad = pad_into[op.index]
                src = p_op.inputs[0]
            o = op.options
            if o.get("dilation", (1, 1)) != (1, 1):
                raise ValueError(f"{nm}: dilation {o['dilation']} is not supported by the IR")
            if o["stride"][0] != o["stride"][1]:
                raise ValueError(f"{nm}: non-square stride {o['stride']}")
            w = g.tensors[op.inputs[1]]
            in_shape = _nchw(g.tensors[src].shape)
            if op.type == "CONV_2D":
                K, R, S, C = w.shape
                groups, kind = 1, ("pointwise_conv2d" if (R, S) == (1, 1) else "conv2d")
            else:
                _, R, S, K = w.shape
                C = in_shape[1]
                if o.get("depth_multiplier", 1) != 1 or K != C:
                    raise ValueError(f"{nm}: depthwise with depth multiplier {o.get('depth_multiplier')} (K={K}, C={C})")
                groups, kind = C, "depthwise_conv2d"
            if o["padding"] == "SAME":
                if R != S or R % 2 == 0 or o["stride"][0] != 1:
                    raise ValueError(f"{nm}: SAME padding with R={R}, S={S}, stride {o['stride']} is asymmetric")
                pad = (R - 1) // 2
            attrs = {"K": K, "C": C, "R": R, "S": S, "stride": o["stride"][0], "padding": pad, "groups": groups,
                     "weight_dtype": w.dtype, "fused_activation": o.get("activation")}
            origin.update(weight_tensor=op.inputs[1], bias_tensor=(op.inputs[2] if len(op.inputs) > 2 else -1),
                          weight_scale_count=len(w.scale), weight_zero_points=sorted(set(w.zero_point)))
            nodes.append(IRNode(nm, kind, [node_of[src]], TensorType(shape, out_t.dtype), attrs, origin))
        elif op.index in silu_of:
            x, lg = silu_of[op.index]
            nm = f"silu{op.index}"
            nodes.append(IRNode(nm, "shape_preserving", [node_of[x]], TensorType(shape, out_t.dtype), {"kind": "silu"},
                                {**origin, "fused": [f"LOGISTIC op {lg}", f"MUL op {op.index}"]}))
        elif op.type == "LOGISTIC":
            nodes.append(IRNode(nm, "shape_preserving", [node_of[op.inputs[0]]], TensorType(shape, out_t.dtype),
                                {"kind": "sigmoid"}, origin))
        elif op.type == "ADD" and len(act_inputs(op)) == 2 and \
                len({g.tensors[i].shape for i in act_inputs(op)} | {out_t.shape}) == 1:
            nodes.append(IRNode(nm, "add", [node_of[i] for i in act_inputs(op)], TensorType(shape, out_t.dtype), {}, origin))
        elif op.type == "MAX_POOL_2D" and g.tensors[op.inputs[0]].shape[3] == out_t.shape[3]:
            nodes.append(IRNode(nm, "pool", [node_of[op.inputs[0]]], TensorType(shape, out_t.dtype),
                                {"kind": "max", **{k: op.options.get(k) for k in ("filter", "stride", "padding")}}, origin))
        else:
            ins = act_inputs(op)
            consts = [g.tensors[i].name for i in op.inputs if i >= 0 and g.tensors[i].constant]
            nodes.append(IRNode(nm, "other", [node_of[i] for i in ins], TensorType(shape, out_t.dtype),
                                {"source_op": op.type, **({"options": op.options} if op.options else {})},
                                {**origin, **({"constant_inputs": len(consts)} if consts else {})}))
        for o in op.outputs:
            node_of[o] = nodes[-1].name
    for k, i in enumerate(g.outputs):
        nm = "output" if len(g.outputs) == 1 else f"output{k}"
        nodes.append(IRNode(nm, "output", [node_of[i]], TensorType(_nchw(g.tensors[i].shape), g.tensors[i].dtype)))
    return IRGraph(name, nodes, {"source": g.path, "tflite_version": g.version, "op_counts": g.op_counts(),
                                 "assumptions": ["4-D activations converted NHWC -> NCHW",
                                                 "LOGISTIC + MUL(x, sigmoid(x)) read as SiLU",
                                                 "a PAD feeding a VALID conv is folded into the conv's padding"],
                                 **(meta or {})})
