"""Every convolution of a fully INT8 .tflite model (YOLO26n full_integer_quant) on the X2 path, against TFLite.

TFLite's INT8 convolution, per output channel k (the reference kernels, double rounding):
    acc[k] = sum((x - zp_in) * w[k]) + bias[k]                                  int32
    y[k]   = clamp(zp_out + MultiplyByQuantizedMultiplier(acc[k], M_k, shift_k), activation range)
    M_k, shift_k = QuantizeMultiplier(scale_in * scale_w[k] / scale_out)
On the X2 the inputs are unsigned: u = x + 128 (0..255), so  acc = sum(u * w) - (128 + zp_in) * sum(w) + bias.
Padding is the real value 0, i.e. zp_in (u = zp_in + 128).

check() runs the model once in the TFLite interpreter (reference kernels, every tensor kept), and for every CONV_2D and
DEPTHWISE_CONV_2D, on the interpreter's OWN input tensor of that layer:
  1. formula  the integer formula above over the whole layer == TFLite's output tensor, every value
  2. x2_4bit  the X2 path with 4-bit cells (x2_pack, the project's setting) == the formula's accumulators,
              at `samples` output positions
  3. x2_1bit  the exact chip bytes (compiler/chip_program, 1-bit cells) run on the engine model == the same accumulators
TFLite's optimized and XNNPACK kernels round differently from the reference kernels (a few outputs differ by 1 between
TFLite's own backends), so the reference kernels are the bit-exact target.
Evidence: TFLite reference kernels + Python X2 models (4-bit ASSUMED cell rule; 1-bit = the chip bytes on the engine
model); NOT the configured fabric, NOT silicon.
"""
import copy
import time

import numpy as np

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
    from x2c.compiler import x2_pack as xp
    hw = copy.deepcopy(hw)
    hw["x2"]["cell_bits"] = cell_bits
    a = {k: layer["attrs"][k] for k in ("K", "C", "R", "S", "groups")}
    pkg = xp.pack_layer("layer", a, layer["w"], hw)
    P = layer["u"][positions]
    if fast:
        from x2c.compiler import x2_fast
        return x2_fast.layer_sums(pkg, P), {"tiles": pkg.tiles}
    if cell_bits != 1:
        return xp.run_layer(pkg, P)[0], {"tiles": pkg.tiles}
    from x2c.chip.x2_golden import X2Config
    from x2c.compiler import chip_program as cp
    prog = cp.layer_program(pkg, P)
    reads = cp.execute(cp.from_bytes(cp.to_bytes(prog.ops)), hw, X2Config(tdc_time_out=63))
    return cp.rebuild(pkg, P, prog, reads), {"tiles": pkg.tiles, "bytes": prog.counts["bytes"]}


def check(path, x=None, samples=4, seed=0, x2=("4bit", "1bit"), ops=None, say=lambda s: None):
    from x2c.compiler.partition import load_hardware
    from x2c.inputs import tflite_model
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
