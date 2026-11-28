"""A fully INT8 .tflite model executed by our own code, op by op, bit-exact against TFLite's reference kernels.

Convolutions (CONV_2D, DEPTHWISE_CONV_2D) are the X2's work: their integer formula is verification/tflite_int8.py,
whose INT32 accumulators the X2 path reproduces exactly. Every other op is the host's (or the eFPGA's) work and is
written here the way TFLite's reference kernels compute it in integers:
  MUL / BATCH_MATMUL   (a - zp_a) * (b - zp_b) -> MultiplyByQuantizedMultiplier(s_a s_b / s_out) + zp_out
  ADD / SUB            both inputs << 20, each scaled by s_i / (2 max s), summed, scaled by 2 max s / (2^20 s_out)
  QUANTIZE int8->int8  (x - zp_in) -> MultiplyByQuantizedMultiplier(s_in / s_out) + zp_out
  LOGISTIC             a 256-entry table built in float32: round(sigmoid(s_in (q - zp_in)) / s_out) + zp_out
  SOFTMAX              exp table in float32 over (max - x), round(e / (sum s_out)) + zp_out. TFLite computes this in
                       FLOAT32 and its sum's rounding depends on how TFLite was compiled, so a value that lands within
                       1e-4 of x.5 can round the other way (measured: 2 of 7,680,000 values). check_ops reports such a
                       value as a rounding edge, and run(anchor=FLOAT_OPS) proves every other op chained.
  data movement        PAD (with the zero point), STRIDED_SLICE, CONCATENATION, RESHAPE, TRANSPOSE, MAX_POOL_2D,
                       RESIZE_NEAREST_NEIGHBOR, REDUCE_MAX, GATHER, GATHER_ND, TILE, TOPK_V2, CAST, ...
check_ops(): each op on the interpreter's OWN inputs must give the interpreter's output, bit for bit.
run(): the whole model from its input with our own tensors only; every tensor and the output are compared.
Evidence: TFLite reference kernels; NOT the configured fabric, NOT silicon.
"""
import numpy as np

from x2c.verification import tflite_int8 as T

_INT = {"int8": (-128, 127), "uint8": (0, 255), "int16": (-32768, 32767), "int32": (-(1 << 31), (1 << 31) - 1)}
_NP = {"int8": np.int8, "uint8": np.uint8, "int16": np.int16, "int32": np.int32, "int64": np.int64,
       "float32": np.float32, "bool": np.bool_}


def _q(g, i):
    t = g.tensors[i]
    return float(t.scale[0]), int(t.zero_point[0])


def _act_range(g, i, act):
    s, z = _q(g, i)
    lo, hi = _INT[g.tensors[i].dtype]
    if act in ("RELU", "RELU6"):
        lo = max(lo, z)
    if act == "RELU6":
        hi = min(hi, z + int(round(6 / s)))
    return lo, hi


def _round(x):
    """TfLiteRound: half away from zero."""
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


def _out(g, i, x):
    return np.asarray(x).astype(_NP[g.tensors[i].dtype])


# ---------------------------------------------------------------- arithmetic
def _mul(g, op, a, b):
    o = op.outputs[0]
    if g.tensors[o].dtype != "int8":
        return [_out(g, o, a.astype(np.int64) * b.astype(np.int64))]
    (sa, za), (sb, zb), (so, zo) = _q(g, op.inputs[0]), _q(g, op.inputs[1]), _q(g, o)
    M, s = T.quantize_multiplier(np.float64(sa) * np.float64(sb) / np.float64(so))
    prod = (a.astype(np.int64) - za) * (b.astype(np.int64) - zb)
    lo, hi = _act_range(g, o, op.options.get("activation"))
    return [_out(g, o, np.clip(zo + T.multiply_by_quantized_multiplier(prod, M, s), lo, hi))]


def _add_sub(g, op, a, b, sign):
    o = op.outputs[0]
    if g.tensors[o].dtype != "int8":
        return [_out(g, o, a.astype(np.int64) + sign * b.astype(np.int64))]
    (sa, za), (sb, zb), (so, zo) = _q(g, op.inputs[0]), _q(g, op.inputs[1]), _q(g, o)
    left = 20
    twice = 2 * max(np.float64(sa), np.float64(sb))
    m1, s1 = T.quantize_multiplier(np.float64(sa) / twice)
    m2, s2 = T.quantize_multiplier(np.float64(sb) / twice)
    mo, so_ = T.quantize_multiplier(twice / ((1 << left) * np.float64(so)))
    x1 = T.multiply_by_quantized_multiplier((a.astype(np.int64) - za) << left, m1, s1)
    x2 = T.multiply_by_quantized_multiplier((b.astype(np.int64) - zb) << left, m2, s2)
    lo, hi = _act_range(g, o, op.options.get("activation"))
    return [_out(g, o, np.clip(zo + T.multiply_by_quantized_multiplier(x1 + sign * x2, mo, so_), lo, hi))]


def _batch_matmul(g, op, a, b):
    o = op.outputs[0]
    (sa, za), (sb, zb), (so, zo) = _q(g, op.inputs[0]), _q(g, op.inputs[1]), _q(g, o)
    A = a.astype(np.int64) - za
    B = b.astype(np.int64) - zb
    if op.options.get("adj_x"):
        A = np.swapaxes(A, -1, -2)
    if op.options.get("adj_y"):
        B = np.swapaxes(B, -1, -2)
    M, s = T.quantize_multiplier(np.float64(sa) * np.float64(sb) / np.float64(so))
    return [_out(g, o, np.clip(zo + T.multiply_by_quantized_multiplier(A @ B, M, s), -128, 127))]


def _quantize(g, op, x):
    o = op.outputs[0]
    so, zo = _q(g, o)
    lo, hi = _INT[g.tensors[o].dtype]
    if g.tensors[op.inputs[0]].dtype == "float32":
        return [_out(g, o, np.clip(_round(x.astype(np.float32) / np.float32(so)) + zo, lo, hi))]
    si, zi = _q(g, op.inputs[0])
    M, s = T.quantize_multiplier(np.float64(si) / np.float64(so))
    return [_out(g, o, np.clip(zo + T.multiply_by_quantized_multiplier(x.astype(np.int64) - zi, M, s), lo, hi))]


def _dequantize(g, op, x):
    s, z = _q(g, op.inputs[0])
    return [(np.float64(s) * (x.astype(np.int64) - z)).astype(np.float32)]


def _lut(g, op, fn):
    """A 256-entry table, as TFLite's LUTPopulate (float32 arithmetic)."""
    (si, zi), (so, zo) = _q(g, op.inputs[0]), _q(g, op.outputs[0])
    v = np.arange(-128, 128, dtype=np.int32)
    deq = np.float32(si) * (v - zi).astype(np.float32)
    q = _round(fn(deq) * (np.float32(1) / np.float32(so))).astype(np.int64) + zo
    return np.clip(q, -128, 127)


def _logistic(g, op, x):
    with np.errstate(over="ignore"):
        lut = _lut(g, op, lambda d: np.float32(1) / (np.float32(1) + np.exp(-d)))
    return [_out(g, op.outputs[0], lut[x.astype(np.int64) + 128])]


def softmax_rescaled(g, op, x):
    """The float value TFLite rounds for each output: e / (sum(e) s_out), e from an exp table over (max - x)."""
    (si, _), (so, _) = _q(g, op.inputs[0]), _q(g, op.outputs[0])
    beta = op.options.get("beta", 1.0)
    table = np.exp(np.float32(-np.float32(si) * np.float32(beta)) * np.arange(256, dtype=np.float32))
    xi = x.astype(np.int64)
    e = table[xi.max(axis=-1, keepdims=True) - xi]
    total = e.sum(axis=-1, dtype=np.float32, keepdims=True)
    return e * (np.float32(1) / (total * np.float32(so)))


def _softmax(g, op, x):
    zo = _q(g, op.outputs[0])[1]
    return [_out(g, op.outputs[0], np.clip(_round(softmax_rescaled(g, op, x)) + zo, -128, 127))]


FLOAT_OPS = ("SOFTMAX",)            # computed in float32 by TFLite: the sum's rounding depends on its build
EDGE = 1e-4                         # a difference is a rounding edge if our value is within EDGE of x.5


def rounding_edges(g, op, ins, ours, theirs):
    """For a float op: are ALL differences +-1 at a rounding edge (our pre-rounding value within EDGE of x.5)?"""
    diff = np.asarray(ours).astype(np.int64) - np.asarray(theirs).astype(np.int64)
    where = diff != 0
    if not where.any():
        return True, 0
    v = softmax_rescaled(g, op, ins[0])[where]
    return bool(np.all(np.abs(diff[where]) == 1) and np.all(np.abs(np.abs(v - np.floor(v)) - 0.5) < EDGE)), int(where.sum())


# ---------------------------------------------------------------- data movement
def _strided_slice(g, op, x, begin, end, strides):
    o = op.options
    sl = []
    for d in range(x.ndim):
        b = None if (o["begin_mask"] >> d) & 1 else int(begin[d])
        e = None if (o["end_mask"] >> d) & 1 else int(end[d])
        sl.append(slice(b, e, int(strides[d])))
    if o.get("ellipsis_mask") or o.get("new_axis_mask") or o.get("shrink_axis_mask"):
        raise NotImplementedError(f"op {op.index}: STRIDED_SLICE ellipsis/new-axis/shrink masks")
    return [x[tuple(sl)]]


def _pad(g, op, x, pads):
    z = _q(g, op.inputs[0])[1] if g.tensors[op.inputs[0]].scale else 0
    return [np.pad(x, [tuple(int(v) for v in p) for p in pads], constant_values=z)]


def _concat(g, op, *xs):
    o = op.outputs[0]
    if g.tensors[o].scale and any(_q(g, i) != _q(g, o) for i in op.inputs):
        raise NotImplementedError(f"op {op.index}: CONCATENATION with rescaling")
    return [np.concatenate(xs, axis=op.options["axis"])]


def _max_pool(g, op, x):
    o = op.options
    (fh, fw), (sh, sw) = o["filter"], o["stride"]
    N, H, W, C = x.shape
    Ho, Wo = g.tensors[op.outputs[0]].shape[1:3]
    ph = max((Ho - 1) * sh + fh - H, 0) if o["padding"] == "SAME" else 0
    pw = max((Wo - 1) * sw + fw - W, 0) if o["padding"] == "SAME" else 0
    xp = np.pad(x.astype(np.int64), ((0, 0), (ph // 2, ph - ph // 2), (pw // 2, pw - pw // 2), (0, 0)),
                constant_values=-(1 << 40))                                          # padding never wins
    win = np.lib.stride_tricks.sliding_window_view(xp, (fh, fw), axis=(1, 2))[:, ::sh, ::sw][:, :Ho, :Wo]
    lo, hi = _act_range(g, op.outputs[0], o.get("activation"))
    return [_out(g, op.outputs[0], np.clip(win.max(axis=(-1, -2)), lo, hi))]


def _resize_nearest(g, op, x, size):
    o = op.options
    N, H, W, C = x.shape
    Ho, Wo = int(size[0]), int(size[1])

    def idx(n_out, n_in):
        sc = np.float32((n_in - 1) / (n_out - 1) if o["align_corners"] and n_out > 1 else n_in / n_out)
        off = np.float32(0.5 if o["half_pixel_centers"] else 0.0)
        v = (np.arange(n_out, dtype=np.float32) + off) * sc
        v = _round(v) if o["align_corners"] else np.floor(v)
        v = np.minimum(v.astype(np.int64), n_in - 1)
        return np.maximum(v, 0) if o["half_pixel_centers"] else v
    return [x[:, idx(Ho, H)][:, :, idx(Wo, W)]]


def _topk(g, op, x, k):
    k = int(k)
    order = np.argsort(-x.astype(np.float64), axis=-1, kind="stable")[..., :k]      # value down, index up on ties
    return [np.take_along_axis(x, order, axis=-1), order.astype(np.int32)]


def _gather_nd(g, op, x, idx):
    idx = idx.astype(np.int64)
    return [x[tuple(np.moveaxis(idx, -1, 0))]]


def _cast(g, op, x):
    dt = g.tensors[op.outputs[0]].dtype
    if x.dtype.kind == "f" and dt.startswith("int"):
        return [np.trunc(x).astype(_NP[dt])]
    return [x.astype(_NP[dt])]


OPS = {
    "MUL": lambda g, op, a, b: _mul(g, op, a, b),
    "ADD": lambda g, op, a, b: _add_sub(g, op, a, b, +1),
    "SUB": lambda g, op, a, b: _add_sub(g, op, a, b, -1),
    "BATCH_MATMUL": _batch_matmul,
    "QUANTIZE": _quantize,
    "DEQUANTIZE": _dequantize,
    "LOGISTIC": _logistic,
    "SOFTMAX": _softmax,
    "STRIDED_SLICE": _strided_slice,
    "PAD": _pad,
    "CONCATENATION": _concat,
    "MAX_POOL_2D": _max_pool,
    "RESIZE_NEAREST_NEIGHBOR": _resize_nearest,
    "RESHAPE": lambda g, op, x, shape=None: [x.reshape(g.tensors[op.outputs[0]].shape)],
    "TRANSPOSE": lambda g, op, x, perm: [np.transpose(x, [int(p) for p in perm])],
    "REDUCE_MAX": lambda g, op, x, axes: [x.max(axis=tuple(int(a) for a in np.atleast_1d(axes)),
                                                keepdims=bool(op.options.get("keep_dims")))],
    "TOPK_V2": _topk,
    "GATHER": lambda g, op, x, idx: [np.take(x, idx.astype(np.int64), axis=op.options.get("axis", 0))],
    "GATHER_ND": _gather_nd,
    "TILE": lambda g, op, x, reps: [np.tile(x, [int(r) for r in reps])],
    "FLOOR_MOD": lambda g, op, a, b: [np.mod(a, b)],
    "LESS": lambda g, op, a, b: [np.less(a, b)],
    "CAST": _cast,
}


def conv_op(g, op, x, x2=None):
    """CONV_2D / DEPTHWISE_CONV_2D. x2=None: the integer formula (the X2 reproduces its accumulators, see
    tflite_int8.check). x2=(cell_bits, hw[, fast]): the accumulators of EVERY position come from the X2 path (1-bit: the
    exact chip bytes on the engine model; fast: compiler/x2_fast, the same arithmetic as matrix products), then the
    offset correction and TFLite's requantization."""
    L = T.conv_layer(g, op, x[0])
    if x2 is None:
        return [L["y"][None].astype(np.int8)]
    y_u, _ = T.x2_sums(L, np.arange(L["u"].shape[0]), x2[0], x2[1], fast=len(x2) > 2 and x2[2])
    return [T.requantize(L, y_u + T.offset_correction(L))[None].astype(np.int8)]


def execute(g, op, ins, x2=None, conv=None):
    """One op: inputs (arrays, None for an absent input) -> outputs. conv(g, op, ins): another conv executor."""
    if op.type in T.CONV_OPS:
        return conv(g, op, ins) if conv else conv_op(g, op, ins[0], x2)
    if op.type not in OPS:
        raise NotImplementedError(f"op {op.index}: {op.type} is not implemented")
    return OPS[op.type](g, op, *[x for x in ins if x is not None])


def _inputs(g, op, get):
    return [None if i < 0 else (g.data(i).reshape(g.tensors[i].shape) if g.tensors[i].constant else get(i))
            for i in op.inputs]


def check_ops(g, it, types=None, evidence_dir=None):
    """Each op on the interpreter's own inputs == the interpreter's outputs. Returns rows per op. With evidence_dir, a
    mismatching op's inputs, TFLite's outputs and ours are saved there (op<N>_<TYPE>.npz) to debug without the image."""
    rows = []
    for op in g.ops:
        if types and op.type not in types:
            continue
        try:
            ins = _inputs(g, op, it.get_tensor)
            outs = execute(g, op, ins)
            diff = [int(np.sum(np.asarray(y) != it.get_tensor(o))) for y, o in zip(outs, op.outputs)]
            edge = None
            if sum(diff) and op.type in FLOAT_OPS:
                edge = rounding_edges(g, op, [x for x in ins if x is not None], outs[0], it.get_tensor(op.outputs[0]))[0]
            if evidence_dir is not None and sum(diff):
                from pathlib import Path
                Path(evidence_dir).mkdir(parents=True, exist_ok=True)
                np.savez_compressed(Path(evidence_dir) / f"op{op.index}_{op.type}.npz",
                                    **{f"in{k}": v for k, v in enumerate(ins) if v is not None},
                                    **{f"tflite_out{k}": it.get_tensor(o) for k, o in enumerate(op.outputs)},
                                    **{f"ours_out{k}": np.asarray(y) for k, y in enumerate(outs)})
            rows.append({"op": op.index, "type": op.type, "mismatches": sum(diff),
                         "values": int(sum(np.asarray(it.get_tensor(o)).size for o in op.outputs)),
                         **({"rounding_edges_only": edge} if edge is not None else {})})
        except NotImplementedError as e:
            rows.append({"op": op.index, "type": op.type, "error": str(e)})
    return rows


def x2_cost(g, op):
    """How much X2 work a conv is in the engine model (positions x 1-bit tiles): to pick layers that run fast here."""
    import copy
    from x2c.compiler import chip_x2
    from x2c.compiler.partition import load_hardware
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 1
    W = g.tensors[op.inputs[1]].shape
    Ho, Wo = g.tensors[op.outputs[0]].shape[1:3]
    C = g.tensors[op.inputs[0]].shape[3]
    if op.type == "CONV_2D":
        a = {"K": W[0], "C": C, "R": W[1], "S": W[2], "groups": C // W[3]}
    else:
        a = {"K": W[3], "C": C, "R": W[1], "S": W[2], "groups": C}
    return Ho * Wo * chip_x2.layer_tiles(a, hw)


def run(g, x, it=None, on_op=None, x2_ops=(), x2=None, anchor=(), conv=None):
    """The whole model from input x with our own tensors only. With the interpreter `it`, every tensor is compared.
    x2_ops: conv op indices whose accumulators come from the X2 path over the whole layer (x2 = (cell_bits, hw)).
    anchor: op types whose outputs are TFLite's (e.g. FLOAT_OPS), so the rest of the chain is checked exactly.
    conv: an executor for every conv (e.g. the X2 model over programmed cells, commands/deploy_tflite.x2_conv)."""
    t = {g.inputs[0]: np.asarray(x)}
    rows = []
    for op in g.ops:
        if op.type in anchor and it is not None:
            outs = [it.get_tensor(o) for o in op.outputs]
        else:
            outs = execute(g, op, _inputs(g, op, t.__getitem__), x2 if op.index in set(x2_ops) else None, conv)
        for y, o in zip(outs, op.outputs):
            t[o] = np.asarray(y)
        if it is not None:
            bad = sum(int(np.sum(t[o] != it.get_tensor(o))) for o in op.outputs)
            rows.append({"op": op.index, "type": op.type, "mismatches": bad})
        if on_op:
            on_op(op, outs)
    return {o: t[o] for o in g.outputs}, rows, t
