"""
One conv layer of a .tflite model on the X2 simulator, checked exactly (G21; first use: YOLO26n layer 0 on the bus
image from BMsemi_Model).

The layer, in integers (the input of YOLO26n is pixel / 255, so the pixel byte IS the quantised activation, scale 1/255):
    acc[y, x, k] = sum over (ky, kx, c) of  pixel[y*s + ky - p, x*s + kx - p, c] * w[k, ky, kx, c]      (int32)
    out[y, x, k] = acc * w_scale[k] / 255 + bias[k]                                                     (float)
The X2 takes signed INT8 inputs, so it gets (pixel - 128) and the shift is undone with the column sums of the weights
(BMsemi's README: acc = acc_signed + 128 * col_sum_w). Zero padding is pixel 0, i.e. -128 on the X2: the same rule.

Checks:
  1. X2 simulator vs NumPy integer conv, on a sample of output positions x all output channels: must be EQUAL.
  2. NumPy float layer vs TFLite's own interpreter on the same image (ai-edge-litert, optional): max abs difference.
  3. Cross-checks with BMsemi's files when present: layer0_weights.txt, bias.txt (int32 = round(b * 255 / w_scale)),
     and the saved yolo26n_layer0_output.txt (reported, not required to match: it is not the plain TFLite result).
Evidence level: Python behavioral X2 simulator on real weights and a real image (NOT RTL, NOT silicon).
"""
import json
import re
from pathlib import Path

import numpy as np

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
def conv_layer(g, op):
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
def check(model_path, img, conv_op_index=None, samples=128, seed=0, bmsemi_dir=None, x2_fn=None, use_tflite=True):
    from x2c.inputs import tflite_model
    g = tflite_model.load(model_path)
    op = next(o for o in g.ops if o.type == "CONV_2D" and (conv_op_index is None or o.index == conv_op_index))
    layer = conv_layer(g, op)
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
        res["tflite"] = {"skipped": "no TFLite runtime: uv run --with ai-edge-litert x2c eval yolo-layer0"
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
