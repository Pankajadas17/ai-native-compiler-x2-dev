"""Merged modules: tflite_int8, tflite_exec, tflite_conv."""
import copy
import json
import numpy as np
import re
import time
from pathlib import Path


# ====================================================================================================
# tflite_int8: Every convolution of a fully INT8 .tflite model (YOLO26n full_integer_quant) on the X2 path, against TFLite.
# ====================================================================================================

CONV_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D")


# ---------------------------------------------------------------- TFLite's integer requantization
def quantize_multiplier(real):
    """real > 0 -> (M, shift) with real = M * 2^(shift - 31), M in [2^30, 2^31) (TFLite QuantizeMultiplier)."""
    if real == 0:
        return 0, 0
    m, e = np.frexp(np.float64(real))
    q = int(round(float(m) * (1 << 31)))
    if q == 1 << 31:
        q //= 2
        e += 1
    return q, int(e)


def _srdhm(a, b):
    """SaturatingRoundingDoublingHighMul, elementwise (b may be an array)."""
    ab = a.astype(np.int64) * np.asarray(b, dtype=np.int64)
    s = ab + np.where(ab >= 0, 1 << 30, 1 - (1 << 30))
    r = np.where(s >= 0, s >> 31, -((-s) >> 31))                     # C integer division by 2^31 (toward zero)
    return np.where((a == -(1 << 31)) & (np.asarray(b) == -(1 << 31)), (1 << 31) - 1, r)


def _rounding_divide_by_pot(x, e):
    e = np.asarray(e, dtype=np.int64)
    mask = (np.int64(1) << e) - 1
    rem = x & mask
    th = (mask >> 1) + (x < 0)
    return (x >> e) + (rem > th)


def multiply_by_quantized_multiplier(acc, M, shift):
    """TFLite's MultiplyByQuantizedMultiplier (double rounding), elementwise over the last axis' channels."""
    shift = np.asarray(shift, dtype=np.int64)
    left, right = np.maximum(shift, 0), np.maximum(-shift, 0)
    return _rounding_divide_by_pot(_srdhm(acc.astype(np.int64) << left, M), right)


# ---------------------------------------------------------------- one conv layer of the graph
def conv_layer(g, op, x_hwc, compute=True):
    """The layer's integer description + its accumulators over the whole layer, from its input tensor (H, W, C) int8.
    compute=False: only the description (patches, bias, requantization), not the accumulators from the weights."""
    ti, tw, tb = op.inputs[:3]
    Ti, Tw, To = g.tensors[ti], g.tensors[tw], g.tensors[op.outputs[0]]
    o = op.options
    if tuple(o.get("dilation", (1, 1))) != (1, 1):
        raise ValueError(f"op {op.index}: dilation {o['dilation']} is not handled")
    W = g.data(tw).astype(np.int64)
    x = np.asarray(x_hwc, dtype=np.int64)
    H, Wd, C = x.shape
    if op.type == "CONV_2D":
        K, R, S, Cg = W.shape
        groups = C // Cg
        w = W.transpose(0, 3, 1, 2)                                   # (K, C/groups, R, S): the IR's layout
    else:
        _, R, S, K = W.shape
        if K != C:
            raise ValueError(f"op {op.index}: depth multiplier {K // C} is not handled")
        groups, Cg = C, 1
        w = W[0].transpose(2, 0, 1)[:, None]                          # (K, 1, R, S)
    sh, sw = o["stride"]
    Ho, Wo = To.shape[1], To.shape[2]
    if o["padding"] == "SAME":
        ph, pw = max((Ho - 1) * sh + R - H, 0), max((Wo - 1) * sw + S - Wd, 0)
    else:
        ph = pw = 0
    zi = int(Ti.zero_point[0])
    xp = np.full((H + ph, Wd + pw, C), zi, dtype=np.int64)
    xp[ph // 2:ph // 2 + H, pw // 2:pw // 2 + Wd] = x
    win = np.lib.stride_tricks.sliding_window_view(xp, (R, S), axis=(0, 1))[::sh, ::sw][:Ho, :Wo]   # (Ho, Wo, C, R, S)
    u = (win + 128).reshape(Ho * Wo, groups, Cg * R * S)              # the X2's unsigned inputs, c-r-s per group
    bias = g.data(tb).astype(np.int64) if tb >= 0 else np.zeros(K, dtype=np.int64)
    Kg = K // groups
    wf = w.reshape(K, -1)
    acc = None
    if compute:
        y_u = np.concatenate([u[:, gi] @ wf[gi * Kg:(gi + 1) * Kg].T for gi in range(groups)], axis=1)   # (P, K)
        acc = y_u - (128 + zi) * wf.sum(axis=1) + bias
    sws = list(Tw.scale) if len(Tw.scale) > 1 else list(Tw.scale) * K
    mult = [quantize_multiplier(np.float64(Ti.scale[0]) * np.float64(s) / np.float64(To.scale[0])) for s in sws]
    zo = int(To.zero_point[0])
    lo, hi = -128, 127
    act = o.get("activation")
    if act in ("RELU", "RELU6", "RELU_N1_TO_1"):
        lo = max(lo, zo + (int(round(-1 / To.scale[0])) if act == "RELU_N1_TO_1" else 0))
    if act in ("RELU6", "RELU_N1_TO_1"):
        hi = min(hi, zo + int(round((6 if act == "RELU6" else 1) / To.scale[0])))
    rq = {"M": [m for m, _ in mult], "shift": [s for _, s in mult], "zp_out": zo, "lo": lo, "hi": hi}
    attrs = {"K": K, "C": C, "R": R, "S": S, "groups": groups, "stride": sh, "padding": None, "op": "conv2d"}
    L = {"attrs": attrs, "w": w, "u": u, "acc": acc, "zp_in": zi, "bias": bias, "out_shape": (Ho, Wo, K), "requant": rq}
    L["y"] = requantize(L, acc) if compute else None
    return L


def requantize(L, acc):
    """INT32 accumulators (positions, K) -> the layer's INT8 output (Ho, Wo, K): TFLite's per-channel requantization."""
    r = L["requant"]
    y = np.clip(r["zp_out"] + multiply_by_quantized_multiplier(acc, r["M"], r["shift"]), r["lo"], r["hi"])
    return y.reshape(L["out_shape"])


def offset_correction(L):
    """What the host adds to the X2's sum(u * w): -(128 + zp_in) * sum(w) + bias, per output channel."""
    return -(128 + L["zp_in"]) * L["w"].reshape(L["attrs"]["K"], -1).sum(axis=1) + L["bias"]


# ---------------------------------------------------------------- the interpreter
def interpreter(path, kernels="reference"):
    try:
        import ai_edge_litert.interpreter as I
    except ImportError as e:
        raise RuntimeError("the TFLite interpreter is not installed: uv run --with ai-edge-litert ...") from e
    kind = {"reference": I.OpResolverType.BUILTIN_REF, "optimized": I.OpResolverType.BUILTIN_WITHOUT_DEFAULT_DELEGATES,
            "default": I.OpResolverType.AUTO}[kernels]
    it = I.Interpreter(model_path=str(path), experimental_op_resolver_type=kind, experimental_preserve_all_tensors=True)
    it.allocate_tensors()
    return it


def run_model(it, x):
    inp = it.get_input_details()[0]
    it.set_tensor(inp["index"], np.asarray(x).astype(inp["dtype"]))
    it.invoke()
    return it


def model_input(it, seed=0, image=None):
    """An INT8 model input: an image (H, W, 3) uint8 -> pixel - 128 (scale 1/255, zp -128), or seeded random."""
    inp = it.get_input_details()[0]
    if image is not None:
        img = np.asarray(image)
        want = tuple(int(v) for v in inp["shape"][1:])
        if img.shape != want:
            raise ValueError(f"image shape {img.shape}, the model takes {want}")
        return (img.astype(np.int64) - 128).astype(np.int8)[None]
    return np.random.default_rng(seed).integers(-128, 128, size=inp["shape"]).astype(np.int8)


# ---------------------------------------------------------------- the X2 path at sampled positions
def x2_sums(layer, positions, cell_bits, hw, fast=False):
    """sum(u * w) per output on the X2 path at the given positions: (len(positions), K).
    fast=True: the fast engine model (compiler/x2_fast: the same arithmetic as the bytes, as matrix products)."""
    import x2c.compiler.x2 as xp
    hw = copy.deepcopy(hw)
    hw["x2"]["cell_bits"] = cell_bits
    a = {k: layer["attrs"][k] for k in ("K", "C", "R", "S", "groups")}
    pkg = xp.pack_layer("layer", a, layer["w"], hw)
    P = layer["u"][positions]
    if fast:
        import x2c.compiler.x2 as x2_fast
        return x2_fast.layer_sums(pkg, P), {"tiles": pkg.tiles}
    if cell_bits != 1:
        return xp.run_layer(pkg, P)[0], {"tiles": pkg.tiles}
    from x2c.chip.x2 import X2Config
    import x2c.compiler.program as cp
    prog = cp.layer_program(pkg, P)
    reads = cp.execute(cp.from_bytes(cp.to_bytes(prog.ops)), hw, X2Config(tdc_time_out=63))
    return cp.rebuild(pkg, P, prog, reads), {"tiles": pkg.tiles, "bytes": prog.counts["bytes"]}


def check(path, x=None, samples=4, seed=0, x2=("4bit", "1bit"), ops=None, say=lambda s: None):
    from x2c.compiler.partition import load_hardware
    import x2c.inputs.sources as tflite_model
    g = tflite_model.load(path)
    it = interpreter(path, "reference")
    x = model_input(it, seed) if x is None else x
    t0 = time.time()
    run_model(it, x)
    hw = load_hardware()
    rng = np.random.default_rng(seed)
    rows = []
    convs = [op for op in g.ops if op.type in CONV_OPS and (ops is None or op.index in ops)]
    for n, op in enumerate(convs):
        t = time.time()
        L = conv_layer(g, op, it.get_tensor(op.inputs[0])[0])
        ref = it.get_tensor(op.outputs[0])[0].astype(np.int64)
        a = L["attrs"]
        P = L["u"].shape[0]
        pos = np.sort(rng.choice(P, size=min(samples, P), replace=False))
        row = {"op": op.index, "type": op.type, "shape": [a["R"], a["S"], a["C"], a["K"]], "groups": a["groups"],
               "stride": a["stride"], "positions": P, "formula_mismatches": int((L["y"] != ref).sum()),
               "outputs": int(ref.size)}
        bias_corr = offset_correction(L)
        for kind in x2:
            y_u, info = x2_sums(L, pos, 1 if kind == "1bit" else 4, hw)
            row[f"x2_{kind}"] = {"exact": bool(np.array_equal(y_u + bias_corr, L["acc"][pos])), "samples": len(pos), **info}
        row["ok"] = row["formula_mismatches"] == 0 and all(row[f"x2_{k}"]["exact"] for k in x2)
        row["seconds"] = round(time.time() - t, 2)
        rows.append(row)
        say(f"  [{n + 1:3d}/{len(convs)}] op {op.index:3d} {op.type[:9]:9s} {a['R']}x{a['S']} {a['C']:4d}->{a['K']:4d}"
            f"{' g' + str(a['groups']) if a['groups'] > 1 else '':6s} {P:6d} pos  formula "
            f"{'exact' if not row['formula_mismatches'] else str(row['formula_mismatches']) + ' WRONG'}"
            + "".join(f"  x2 {k} {'exact' if row[f'x2_{k}']['exact'] else 'WRONG'}" for k in x2))
    return {"model": str(path), "convs": len(rows), "rows": rows, "ok": bool(rows) and all(r["ok"] for r in rows),
            "formula_exact_layers": sum(r["formula_mismatches"] == 0 for r in rows),
            "x2_exact_layers": {k: sum(r[f"x2_{k}"]["exact"] for r in rows) for k in x2},
            "outputs_compared": sum(r["outputs"] for r in rows), "samples_per_layer": samples,
            "seconds": round(time.time() - t0, 1), "kernels": "TFLite reference kernels (BUILTIN_REF)"}


# ====================================================================================================
# tflite_exec: A fully INT8 .tflite model executed by our own code, op by op, bit-exact against TFLite's reference kernels.
# ====================================================================================================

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
    M, s = quantize_multiplier(np.float64(sa) * np.float64(sb) / np.float64(so))
    prod = (a.astype(np.int64) - za) * (b.astype(np.int64) - zb)
    lo, hi = _act_range(g, o, op.options.get("activation"))
    return [_out(g, o, np.clip(zo + multiply_by_quantized_multiplier(prod, M, s), lo, hi))]


def _add_sub(g, op, a, b, sign):
    o = op.outputs[0]
    if g.tensors[o].dtype != "int8":
        return [_out(g, o, a.astype(np.int64) + sign * b.astype(np.int64))]
    (sa, za), (sb, zb), (so, zo) = _q(g, op.inputs[0]), _q(g, op.inputs[1]), _q(g, o)
    left = 20
    twice = 2 * max(np.float64(sa), np.float64(sb))
    m1, s1 = quantize_multiplier(np.float64(sa) / twice)
    m2, s2 = quantize_multiplier(np.float64(sb) / twice)
    mo, so_ = quantize_multiplier(twice / ((1 << left) * np.float64(so)))
    x1 = multiply_by_quantized_multiplier((a.astype(np.int64) - za) << left, m1, s1)
    x2 = multiply_by_quantized_multiplier((b.astype(np.int64) - zb) << left, m2, s2)
    lo, hi = _act_range(g, o, op.options.get("activation"))
    return [_out(g, o, np.clip(zo + multiply_by_quantized_multiplier(x1 + sign * x2, mo, so_), lo, hi))]


def _batch_matmul(g, op, a, b):
    o = op.outputs[0]
    (sa, za), (sb, zb), (so, zo) = _q(g, op.inputs[0]), _q(g, op.inputs[1]), _q(g, o)
    A = a.astype(np.int64) - za
    B = b.astype(np.int64) - zb
    if op.options.get("adj_x"):
        A = np.swapaxes(A, -1, -2)
    if op.options.get("adj_y"):
        B = np.swapaxes(B, -1, -2)
    M, s = quantize_multiplier(np.float64(sa) * np.float64(sb) / np.float64(so))
    return [_out(g, o, np.clip(zo + multiply_by_quantized_multiplier(A @ B, M, s), -128, 127))]


def _quantize(g, op, x):
    o = op.outputs[0]
    so, zo = _q(g, o)
    lo, hi = _INT[g.tensors[o].dtype]
    if g.tensors[op.inputs[0]].dtype == "float32":
        return [_out(g, o, np.clip(_round(x.astype(np.float32) / np.float32(so)) + zo, lo, hi))]
    si, zi = _q(g, op.inputs[0])
    M, s = quantize_multiplier(np.float64(si) / np.float64(so))
    return [_out(g, o, np.clip(zo + multiply_by_quantized_multiplier(x.astype(np.int64) - zi, M, s), lo, hi))]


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
    L = conv_layer(g, op, x[0])
    if x2 is None:
        return [L["y"][None].astype(np.int8)]
    y_u, _ = x2_sums(L, np.arange(L["u"].shape[0]), x2[0], x2[1], fast=len(x2) > 2 and x2[2])
    return [requantize(L, y_u + offset_correction(L))[None].astype(np.int8)]


def execute(g, op, ins, x2=None, conv=None):
    """One op: inputs (arrays, None for an absent input) -> outputs. conv(g, op, ins): another conv executor."""
    if op.type in CONV_OPS:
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


# ====================================================================================================
# tflite_conv: One conv layer of a .tflite model on the X2 simulator, checked exactly (G21; first use: YOLO26n layer 0 on the bus
# ====================================================================================================

EVIDENCE_LEVEL = "python_behavioral_X2_simulator_on_real_tflite_weights (NOT RTL, NOT silicon)"


# ---------------------------------------------------------------- inputs
def read_channel_txt(path):
    """BMsemi's bus_<C>_channel_640x640.txt: a few header lines, then rows of space-separated integers."""
    rows = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        parts = line.split()
        if parts and all(re.fullmatch(r"-?\d+", p) for p in parts):
            rows.append([int(p) for p in parts])
    if not rows or len({len(r) for r in rows}) != 1:
        raise ValueError(f"{Path(path).name}: no rectangular block of integers found")
    a = np.asarray(rows, dtype=np.int64)
    if a.min() < 0 or a.max() > 255:
        raise ValueError(f"{Path(path).name}: values outside 0..255")
    return a


def read_image(r_path, g_path, b_path):
    return np.stack([read_channel_txt(p) for p in (r_path, g_path, b_path)], axis=-1)     # H, W, 3 (RGB)


def read_layer_output_txt(path):
    """BMsemi's yolo26n_layer0_output.txt: 'CHANNEL k' blocks of rows of floats -> array (H, W, K)."""
    chans, cur = {}, None
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\s*CHANNEL\s+(\d+)", line)
        if m:
            cur = int(m.group(1)); chans[cur] = []
            continue
        if cur is None:
            continue
        parts = line.split()
        if parts:
            try:
                chans[cur].append([float(p) for p in parts])
            except ValueError:
                continue
    if not chans:
        raise ValueError(f"{Path(path).name}: no CHANNEL blocks")
    return np.stack([np.asarray(chans[k]) for k in sorted(chans)], axis=-1)


# ---------------------------------------------------------------- the layer
def conv_layer__conv(g, op):
    """Weights (K, R, S, C) int8, per-channel scales, float bias, stride, padding of a CONV_2D op in a TFLiteGraph."""
    if op.type != "CONV_2D":
        raise ValueError(f"op {op.index} is {op.type}, not CONV_2D")
    w = np.asarray(g.data(op.inputs[1]), dtype=np.int64)
    wt = g.tensors[op.inputs[1]]
    if any(z != 0 for z in wt.zero_point):
        raise ValueError("weights with a non-zero zero point are not supported")
    bias = np.asarray(g.data(op.inputs[2]), dtype=np.float64) if len(op.inputs) > 2 and op.inputs[2] >= 0 else None
    pad = 0
    prod = g.producer().get(op.inputs[0])
    if op.options["padding"] == "VALID" and prod is not None and prod.type == "PAD":
        pads = np.asarray(g.data(prod.inputs[1]))
        pad = int(pads[1][0])
        if pads.tolist() != [[0, 0], [pad, pad], [pad, pad], [0, 0]]:
            raise ValueError(f"asymmetric PAD {pads.tolist()}")
    elif op.options["padding"] == "SAME":
        pad = (w.shape[1] - 1) // 2
    return {"w": w, "scale": np.asarray(wt.scale, dtype=np.float64), "bias": bias, "stride": op.options["stride"][0],
            "pad": pad, "out_tensor": g.tensors[op.outputs[0]].name, "op_index": op.index}


def patches(img, R, S, stride, pad, positions):
    """img (H, W, C) uint8-valued -> (len(positions), R*S*C) rows in (ky, kx, c) order (TFLite's OHWI flatten)."""
    H, W, C = img.shape
    padded = np.zeros((H + 2 * pad, W + 2 * pad, C), dtype=np.int64)
    padded[pad:pad + H, pad:pad + W] = img
    return np.asarray([padded[y * stride:y * stride + R, x * stride:x * stride + S].reshape(-1) for y, x in positions])


def golden_acc(img, w, stride, pad):
    """The whole layer in NumPy int64 (an independent path: a strided view, not the patch rows above)."""
    K, R, S, C = w.shape
    H, W, _ = img.shape
    padded = np.zeros((H + 2 * pad, W + 2 * pad, C), dtype=np.int64)
    padded[pad:pad + H, pad:pad + W] = img
    oy, ox = (H + 2 * pad - R) // stride + 1, (W + 2 * pad - S) // stride + 1
    acc = np.zeros((oy, ox, K), dtype=np.int64)
    for ky in range(R):
        for kx in range(S):
            win = padded[ky:ky + stride * oy:stride, kx:kx + stride * ox:stride, :]           # (oy, ox, C)
            acc += np.einsum("yxc,kc->yxk", win, w[:, ky, kx, :])
    return acc


def to_float(acc, layer, input_scale=1 / 255):
    return acc * (layer["scale"] * input_scale) + (layer["bias"] if layer["bias"] is not None else 0.0)


def sample_positions(oy, ox, n, seed=0):
    """Corners, edge midpoints, the centre, then seeded random positions: n in total (or all if n >= oy*ox)."""
    if n >= oy * ox:
        return [(y, x) for y in range(oy) for x in range(ox)]
    fixed = [(0, 0), (0, ox - 1), (oy - 1, 0), (oy - 1, ox - 1), (0, ox // 2), (oy // 2, 0), (oy - 1, ox // 2),
             (oy // 2, ox - 1), (oy // 2, ox // 2)]
    rng = np.random.default_rng(seed)
    out = list(dict.fromkeys(fixed))
    while len(out) < n:
        p = (int(rng.integers(oy)), int(rng.integers(ox)))
        if p not in out:
            out.append(p)
    return out[:n]


def x2_acc(img, layer, positions, x2_fn=None):
    """The sampled outputs on the X2: signed inputs (pixel - 128), then + 128 * column sums."""
    if x2_fn is None:
        from x2c.bmsemi.x2_adapter import x2_matmul_report as x2_fn
    w = layer["w"]
    K = w.shape[0]
    Wm = w.reshape(K, -1).T                                    # (R*S*C, K): one column per output channel
    A = patches(img, w.shape[1], w.shape[2], layer["stride"], layer["pad"], positions) - 128
    rep = x2_fn(A, Wm)
    out = np.rint(np.asarray(rep["output"], dtype=float)).astype(np.int64) + 128 * Wm.sum(axis=0)
    return out, {"rows_per_mvm": int(Wm.shape[0]), "cols": int(K), "mvms": len(positions),
                 "total_cycles": rep.get("total_cycles"), "backend": rep.get("backend")}


def tflite_reference(model_path, img, out_tensor):
    """TFLite's own result for the layer on the same image (None if ai-edge-litert / tflite-runtime is missing)."""
    Interp = None
    for mod in ("ai_edge_litert.interpreter", "tflite_runtime.interpreter", "tensorflow.lite"):
        try:
            Interp = __import__(mod, fromlist=["Interpreter"]).Interpreter
            break
        except (ImportError, AttributeError):
            continue
    if Interp is None:
        return None
    it = Interp(model_path=str(model_path), experimental_preserve_all_tensors=True)
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    x = (img.astype(np.float32) / 255.0)
    shape = tuple(inp["shape"])
    x = x.transpose(2, 0, 1)[None] if shape[1] == 3 else x[None]                # NCHW model input, as YOLO26n has
    it.set_tensor(inp["index"], x.astype(np.float32))
    it.invoke()
    det = next(d for d in it.get_tensor_details() if d["name"] == out_tensor)
    return np.asarray(it.get_tensor(det["index"]))[0].astype(np.float64)        # (H, W, K)


# ---------------------------------------------------------------- the check
def check__conv(model_path, img, conv_op_index=None, samples=128, seed=0, bmsemi_dir=None, x2_fn=None, use_tflite=True):
    import x2c.inputs.sources as tflite_model
    g = tflite_model.load(model_path)
    op = next(o for o in g.ops if o.type == "CONV_2D" and (conv_op_index is None or o.index == conv_op_index))
    layer = conv_layer__conv(g, op)
    acc = golden_acc(img, layer["w"], layer["stride"], layer["pad"])
    oy, ox, K = acc.shape
    pos = sample_positions(oy, ox, samples, seed)
    got, x2_info = x2_acc(img, layer, pos, x2_fn)
    want = np.asarray([acc[y, x] for y, x in pos])
    bad = np.argwhere(got != want)
    res = {"model": Path(model_path).name, "conv_op_index": layer["op_index"], "input_shape": list(img.shape),
           "output_shape": [oy, ox, K], "stride": layer["stride"], "padding": layer["pad"],
           "x2": {**x2_info, "positions_checked": len(pos), "values_checked": int(got.size),
                  "mismatches": int(len(bad)), "equal": not len(bad),
                  "first_mismatches": [{"position": list(pos[i]), "channel": int(k), "x2": int(got[i, k]),
                                        "numpy": int(want[i, k])} for i, k in bad[:5]]},
           "evidence_level": EVIDENCE_LEVEL}
    flt = to_float(acc, layer)
    ref = tflite_reference(model_path, img, layer["out_tensor"]) if use_tflite else None
    if ref is not None:
        d = np.abs(flt - ref)
        res["tflite"] = {"compared": "whole layer", "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean()),
                         "max_abs_value": float(np.abs(ref).max()), "close": bool(d.max() <= 1e-3 * max(1.0, np.abs(ref).max()))}
    else:
        res["tflite"] = {"skipped": "no TFLite runtime: uv run --with ai-edge-litert x2c eval yolo-int8"
                         if use_tflite else "not requested"}
    if bmsemi_dir:
        res["bmsemi_files"] = _bmsemi_crosscheck(Path(bmsemi_dir), layer, flt)
    return res


def _bmsemi_crosscheck(d, layer, flt):
    out = {}
    wf, bf, of = d / "layer0_weights.txt", d / "bias.txt", d / "yolo26n_layer0_output.txt"
    if wf.is_file():
        w = np.asarray(json.loads(wf.read_text()))
        if w.shape != layer["w"].shape:
            out["layer0_weights"] = {"same": False, "why": f"shape {list(w.shape)} vs model {list(layer['w'].shape)}"}
        elif np.allclose(w, np.rint(w)) and np.array_equal(w.astype(np.int64), layer["w"]):
            out["layer0_weights"] = {"same": True, "as": "the INT8 weights"}
        else:
            deq = layer["w"] * layer["scale"][:, None, None, None]
            out["layer0_weights"] = {"same": bool(np.allclose(w, deq, atol=1e-6)), "as": "dequantised floats",
                                     "max_abs_diff": float(np.abs(w - deq).max())}
    if bf.is_file() and layer["bias"] is not None:
        b = np.asarray(json.loads(bf.read_text()), dtype=np.int64)
        mine = np.rint(layer["bias"] * 255.0 / layer["scale"]).astype(np.int64)
        out["bias_int32"] = {"same": bool(b.shape == mine.shape and np.array_equal(b, mine)),
                             "rule": "round(bias * 255 / w_scale): the input scale is 1/255",
                             "max_abs_diff": int(np.abs(b - mine).max()) if b.shape == mine.shape else None}
    if of.is_file():
        saved = read_layer_output_txt(of)
        if saved.shape != flt.shape:
            out["saved_layer0_output"] = {"shape": list(saved.shape), "why": "shape differs from the layer"}
        else:
            dd = np.abs(saved - flt)
            out["saved_layer0_output"] = {
                "max_abs_diff": float(dd.max()), "mean_abs_diff": float(dd.mean()),
                "correlation": float(np.corrcoef(saved.ravel(), flt.ravel())[0, 1]),
                "note": "BMsemi's saved output (their crossbar simulation) is reported, not required to match: at the "
                        "first position it differs from TFLite's own result"}
    return out
