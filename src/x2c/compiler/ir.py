"""Merged modules: ir, ir_builder, ir_validate, ir_from_tflite."""
import hashlib
import json
from dataclasses import dataclass
from dataclasses import field
from x2c.frontend.bmsemi_models import GRAPH


# ====================================================================================================
# ir: Local typed graph IR (S03). Small, explicit and JSON-serialisable.
# ====================================================================================================

MATRIX_OPS = ("conv2d", "depthwise_conv2d", "pointwise_conv2d", "linear")
OPS = MATRIX_OPS + ("input", "output", "add", "flatten", "pool", "shape_preserving", "other")


@dataclass(frozen=True)
class TensorType:
    shape: tuple
    dtype: str = "unspecified"

    def numel(self):
        n = 1
        for d in self.shape:
            n *= d
        return n


@dataclass
class IRNode:
    name: str
    op: str
    inputs: list                       # names of producer nodes, in order
    out: TensorType
    attrs: dict = field(default_factory=dict)
    origin: dict = field(default_factory=dict)   # where this node came from (artifact, fx target, caveats)


@dataclass
class IRGraph:
    name: str
    nodes: list                        # in producer-before-consumer order
    meta: dict = field(default_factory=dict)     # provenance + explicit assumptions

    def by_name(self):
        return {n.name: n for n in self.nodes}

    def consumers(self):
        c = {n.name: [] for n in self.nodes}
        for n in self.nodes:
            for i in n.inputs:
                if i in c:
                    c[i].append(n.name)
        return c

    def to_dict(self):
        return {"name": self.name, "meta": self.meta,
                "nodes": [{"name": n.name, "op": n.op, "inputs": n.inputs, "shape": list(n.out.shape),
                           "dtype": n.out.dtype, "attrs": n.attrs, "origin": n.origin} for n in self.nodes]}

    @staticmethod
    def from_dict(d):
        return IRGraph(d["name"], [IRNode(x["name"], x["op"], list(x["inputs"]), TensorType(tuple(x["shape"]), x.get("dtype", "unspecified")),
                                          dict(x.get("attrs", {})), dict(x.get("origin", {}))) for x in d["nodes"]], dict(d.get("meta", {})))

    def digest(self):
        return hashlib.sha256(json.dumps(self.to_dict(), sort_keys=True, default=str).encode()).hexdigest()


# ====================================================================================================
# ir_builder: Build the local IR from external artifacts / normalised workloads (read-only inputs).
# ====================================================================================================

ASSUMPTIONS = [
    "dtype is not recorded in compiler_graph.json: tensors are 'unspecified' (INT8 is a property of the matrix ops' weights, per the V2 README)",
    "modules that are not in the MAESTRO layer table are classified 'shape_preserving' (norm/activation); their true kind is NOT in the artifact",
    "a module whose target name ends with 'pool' is classified 'pool' (kind of pooling not recorded)",
]


def build_ir_from_compiler_graph(repo, workload, graph_rel=GRAPH):
    g = repo.read_json(graph_rel)["nodes"]
    layers = {l.name: l for l in workload.layers}
    producers = {n["name"]: [] for n in g}
    for n in g:                                              # invert 'users' into ordered producer lists
        for u in n.get("users", []):
            if u in producers:
                producers[u].append(n["name"])
    nodes = []
    for n in g:
        name, fx_op, sh = n["name"], n["op"], n.get("shape")
        origin = {"artifact": graph_rel, "fx_op": fx_op, "target": str(n.get("target"))}
        ins = producers[name]
        if fx_op == "placeholder":
            op, attrs = "input", {}
        elif fx_op == "output":
            op, attrs = "output", {}
            sh = sh or (g[[x["name"] for x in g].index(ins[0])].get("shape") if ins else None)
        elif fx_op == "call_function":
            op, attrs = ("add", {}) if "add" in str(n.get("target")) else ("shape_preserving", {})
            if op != "add":
                origin["caveat"] = "unrecognised function"
        elif fx_op == "call_method":
            op, attrs = ("flatten", {}) if str(n.get("target")) == "flatten" else ("shape_preserving", {})
        elif name in layers:                                   # a mapped matrix layer: attributes come from the MAESTRO table
            L = layers[name]
            op = L.op
            attrs = {"K": L.K, "C": L.C, "R": L.R, "S": L.S, "stride": L.stride, "padding": L.padding, "groups": L.groups,
                     "weight_dtype": L.dtype, "tile_width": L.extra.get("tile_width"),
                     "compiler_expected_tiles": L.extra.get("compiler_expected_tiles")}
            origin["layer_table"] = "maestro_layer_dataflow.json"
        elif str(n.get("target")).endswith("pool"):
            op, attrs = "pool", {}
            origin["caveat"] = "pooling kind not recorded in the artifact"
        else:
            op, attrs = "shape_preserving", {}
            origin["caveat"] = "module kind not recorded in the artifact; classified by shape behaviour only"
        nodes.append(IRNode(name, op, ins, TensorType(tuple(sh) if sh else (), "unspecified"), attrs, origin))
    return IRGraph(workload.id, nodes, {"source": graph_rel, "repo_commit": workload.provenance["repo_commit"], "assumptions": ASSUMPTIONS})


def build_ir_from_chain_workload(workload):
    """Sequential models (DeepGate, MNIST edge filter): input -> layer0 -> layer1 -> ... -> output."""
    L0 = workload.layers[0]
    if workload.kind == "int8_fc_network":
        in_shape = (1, L0.C)
    else:
        h = (L0.Y - 1) * L0.stride + L0.R - 2 * L0.padding
        in_shape = (1, L0.C, h, (L0.X - 1) * L0.stride + L0.S - 2 * L0.padding)
    nodes = [IRNode("input", "input", [], TensorType(in_shape))]
    prev = "input"
    for L in workload.layers:
        out = (1, L.K) if L.op == "linear" else (1, L.K, L.Y, L.X)
        nodes.append(IRNode(L.name, L.op, [prev], TensorType(out),
                            {"K": L.K, "C": L.C, "R": L.R, "S": L.S, "stride": L.stride, "padding": L.padding,
                             "groups": L.groups, "weight_dtype": L.dtype},
                            {"workload": workload.id, "note": "layer sequence from the normalised workload"}))
        prev = L.name
    nodes.append(IRNode("output", "output", [prev], nodes[-1].out))
    return IRGraph(workload.id, nodes, {"repo_commit": workload.provenance["repo_commit"],
                                       "assumptions": ["requantisation / activation between layers is not modelled in this IR (chain of matrix ops only)"]})


# ====================================================================================================
# ir_validate: IR validation = shape inference + structural checks. Returns (errors, warnings); an empty errors list means valid.
# ====================================================================================================

def _conv_out(h, w, a):
    return ((h + 2 * a["padding"] - a["R"]) // a["stride"] + 1, (w + 2 * a["padding"] - a["S"]) // a["stride"] + 1)


def validate_ir(g):
    errors, warnings = [], []
    by = {}
    for n in g.nodes:
        if n.name in by:
            errors.append(f"duplicate node name '{n.name}'")
        by[n.name] = n
        if n.op not in OPS:
            errors.append(f"{n.name}: unknown op '{n.op}'")
    seen = set()
    for n in g.nodes:                                         # producer-before-consumer order
        for i in n.inputs:
            if i not in by:
                errors.append(f"{n.name}: unknown input '{i}'")
            elif i not in seen:
                errors.append(f"{n.name}: input '{i}' appears after its consumer (not topologically ordered)")
        seen.add(n.name)
    if sum(n.op == "input" for n in g.nodes) != 1:
        errors.append("expected exactly one input node")
    if sum(n.op == "output" for n in g.nodes) < 1:
        errors.append("no output node")
    for n in g.nodes:
        if not n.out.shape or any((not isinstance(d, int)) or d <= 0 for d in n.out.shape):
            errors.append(f"{n.name}: invalid shape {n.out.shape}")
            continue
        ins = [by[i] for i in n.inputs if i in by]
        a, s = n.attrs, n.out.shape
        if n.op == "input":
            if n.inputs:
                errors.append(f"{n.name}: input node must not have inputs")
        elif n.op in ("output", "shape_preserving", "flatten", "pool") or n.op in MATRIX_OPS:
            if len(ins) != 1:
                errors.append(f"{n.name}: {n.op} needs exactly 1 input, has {len(n.inputs)}"); continue
            ish = ins[0].out.shape
            if n.op in ("output", "shape_preserving") and ish != s:
                errors.append(f"{n.name}: {n.op} must preserve shape, input {ish} -> output {s}")
            elif n.op == "flatten":
                prod = 1
                for d in ish[1:]:
                    prod *= d
                if s != (ish[0], prod):
                    errors.append(f"{n.name}: flatten of {ish} must give {(ish[0], prod)}, declared {s}")
            elif n.op == "pool":
                if len(ish) != 4 or len(s) != 4 or ish[:2] != s[:2] or s[2] > ish[2] or s[3] > ish[3]:
                    errors.append(f"{n.name}: pool must keep N,C and not grow H,W: {ish} -> {s}")
            elif n.op in MATRIX_OPS:
                if n.op == "linear":
                    if len(ish) != 2 or ish[1] != a["C"] or s != (ish[0], a["K"]):
                        errors.append(f"{n.name}: linear C={a['C']} K={a['K']} does not fit input {ish} -> output {s}")
                else:
                    if len(ish) != 4 or ish[1] != a["C"]:
                        errors.append(f"{n.name}: conv expects input channels C={a['C']}, input shape is {ish}"); continue
                    y, x = _conv_out(ish[2], ish[3], a)
                    if s != (ish[0], a["K"], y, x):
                        errors.append(f"{n.name}: shape inference gives {(ish[0], a['K'], y, x)} but the artifact declares {s}")
                    if a["C"] % a["groups"] or a["K"] % a["groups"]:
                        errors.append(f"{n.name}: groups={a['groups']} must divide C and K")
                    if n.op == "depthwise_conv2d" and not (a["groups"] == a["C"] == a["K"]):
                        errors.append(f"{n.name}: depthwise needs groups == C == K")
        elif n.op == "other":
            if not ins:
                errors.append(f"{n.name}: an 'other' op needs at least 1 input")
        elif n.op == "add":
            if len(ins) < 2:
                errors.append(f"{n.name}: add needs >= 2 inputs, has {len(ins)}")
            elif any(i.out.shape != s for i in ins):
                errors.append(f"{n.name}: add inputs {[i.out.shape for i in ins]} must all equal output {s}")
    unused = [n.name for n in g.nodes if n.op not in ("output",) and not any(n.name in m.inputs for m in g.nodes)]
    if unused:
        warnings.append(f"nodes with no consumer: {unused[:5]}")
    others = sum(1 for n in g.nodes if n.op == "other")
    if others:
        warnings.append(f"{others} 'other' node(s): source-model ops with no IR shape rule (shapes taken from the model file)")
    unknown_kinds = sum(1 for n in g.nodes if n.op == "shape_preserving" and n.origin.get("caveat"))
    if unknown_kinds:
        warnings.append(f"{unknown_kinds} node(s) classified by shape behaviour only (module kind not recorded in the artifact)")
    return errors, warnings


# ====================================================================================================
# ir_from_tflite: TFLite graph -> local IR (S03), so A1 can plan a real model file (first user: YOLO26n INT8 from BMsemi_Model).
# ====================================================================================================

_SHORT = {"CONV_2D": "conv", "DEPTHWISE_CONV_2D": "dwconv", "LOGISTIC": "sigmoid", "MUL": "mul", "ADD": "add",
          "MAX_POOL_2D": "maxpool", "CONCATENATION": "concat", "SLICE": "slice", "RESHAPE": "reshape",
          "TRANSPOSE": "transpose", "RESIZE_NEAREST_NEIGHBOR": "resize", "SOFTMAX": "softmax", "BATCH_MATMUL": "matmul",
          "SUB": "sub", "PAD": "pad"}


def _matrix_node(g, op, nm, out_t, shape, origin, pad_into, node_of):
    """The IR node of a CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED, or ValueError when the IR cannot describe it."""
    o = op.options
    w = g.tensors[op.inputs[1]]
    origin = dict(origin, weight_tensor=op.inputs[1], bias_tensor=(op.inputs[2] if len(op.inputs) > 2 else -1),
                  weight_scale_count=len(w.scale), weight_zero_points=sorted(set(w.zero_point)))
    if op.type == "FULLY_CONNECTED":
        K, C = w.shape
        in_shape = g.tensors[op.inputs[0]].shape
        if len(in_shape) != 2 or len(out_t.shape) != 2 or in_shape[1] != C:
            raise ValueError(f"{nm}: FULLY_CONNECTED on a {in_shape} input is not a plain (N, C) layer")
        attrs = {"K": K, "C": C, "R": 1, "S": 1, "stride": 1, "padding": 0, "groups": 1, "weight_dtype": w.dtype,
                 "fused_activation": o.get("activation")}
        return IRNode(nm, "linear", [node_of[op.inputs[0]]], TensorType(tuple(out_t.shape), out_t.dtype), attrs, origin)
    src, pad = op.inputs[0], 0
    if op.index in pad_into:
        p_op, pad = pad_into[op.index]
        src = p_op.inputs[0]
    if o.get("dilation", (1, 1)) != (1, 1):
        raise ValueError(f"{nm}: dilation {o['dilation']} is not supported by the IR")
    if o["stride"][0] != o["stride"][1]:
        raise ValueError(f"{nm}: non-square stride {o['stride']}")
    in_shape = _nchw(g.tensors[src].shape)
    if op.type == "CONV_2D":
        K, R, S, Cw = w.shape
        C = in_shape[1]
        groups = C // Cw
        kind = "pointwise_conv2d" if (R, S) == (1, 1) and groups == 1 else "conv2d"
    else:
        _, R, S, K = w.shape
        C = in_shape[1]
        groups = C
        kind = "depthwise_conv2d" if K == C else "conv2d"          # a depth multiplier: a grouped conv
    if o["padding"] == "SAME":
        st = o["stride"][0]
        want = tuple(shape[2:])
        cand = [p for p in ((R - 1) // 2, R // 2, (R - 1 + st - 1) // 2) if
                _conv_out(in_shape[2], in_shape[3], {"padding": p, "R": R, "S": S, "stride": st}) == want]
        if not cand:
            raise ValueError(f"{nm}: SAME padding with R={R}, S={S}, stride {o['stride']} has no symmetric equivalent")
        pad = cand[0]
    attrs = {"K": K, "C": C, "R": R, "S": S, "stride": o["stride"][0], "padding": pad, "groups": groups,
             "weight_dtype": w.dtype, "fused_activation": o.get("activation")}
    return IRNode(nm, kind, [node_of[src]], TensorType(shape, out_t.dtype), attrs, origin)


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
        conv = None
        if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"):
            try:
                conv = _matrix_node(g, op, nm, out_t, shape, origin, pad_into, node_of)
            except ValueError as e:             # a conv the IR cannot describe: planned as an 'other' node (still on the X2 at deploy)
                origin["ir_note"] = str(e)
        if conv is not None:
            nodes.append(conv)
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
