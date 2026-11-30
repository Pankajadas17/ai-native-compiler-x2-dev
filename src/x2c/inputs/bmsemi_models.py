"""The team's models (BMsemi_Model, read live, read-only) as data for the compiler: ONLY reading lives here.

    deepgate_data()          the team's DeepGate: forward function, 10 INT8 layers, test cases (deepgate._load)
    mnist_kernels() / mnist_digit(d) / mnist_edge_filter(d)   the team's MNIST edge filter: kernels, digits, its output
    tcam_code() / tcam_fingerprint(path)   the team's TCAM search (models.tcam) and its 16-bit image fingerprint
    TEAM_TFLITE / team_tflite(name)        the team's .tflite files by model name (yolo26n)
    deepgate() / mnist() / mobilenet(g)   -> (our INT8 network, its test input, notes) for x2c deploy

Rule of the code base: inputs/ reads, verification/ checks, commands/ runs. Who uses these: commands/deploy.py (the
deployment) and verification/model_workloads.py (the X2 checks against the team's own results).
"""
import base64
from pathlib import Path

import numpy as np

from x2c import paths
from x2c.compiler import int8_net as N

TEAM_TFLITE = {"yolo26n": "projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite"}


def team_tflite(name):
    """The team's .tflite file for a model name (yolo26n), in the BMsemi_Model clone."""
    return paths.BMSEMI / TEAM_TFLITE[name]


# ---------------------------------------------------------------- the team's code, one import point each
def deepgate_data():
    """(fwd, layers, cases): the team's DeepGate forward function (their exact integer requantization), its layers
    (W, bias, mult, shift, zero points, scales) and test cases."""
    from BMsemi_Model.bm_models.models import deepgate as dg
    return dg._load()


def mnist_kernels():
    """The team's 5x5 edge-filter kernels (positive, negative)."""
    from BMsemi_Model.bm_models.models.mnist import default_kernels
    return default_kernels()


def mnist_kernel_size():
    from BMsemi_Model.bm_models.models.mnist import R, S
    return R, S


def mnist_digit(digit):
    """The team's bundled 28 x 28 binary digit (5 or 9)."""
    from BMsemi_Model.bm_models.models.mnist import _digit
    return _digit(digit)


def mnist_edge_filter(digit):
    """The team's own MNIST operation result (models.mnist.edge_filter): the reference output."""
    from BMsemi_Model.bm_models.models.mnist import edge_filter
    return edge_filter({"digit": digit})


def tcam_code():
    """The team's TCAM operation module (models.tcam: search, the dual-PE engine, the fingerprint)."""
    try:
        from BMsemi_Model.bm_models.models import tcam
    except ModuleNotFoundError as e:
        raise SystemExit("BMsemi_Model is needed (clone it into the project folder at the pinned commit)") from e
    return tcam


def tcam_fingerprint(path):
    """A picture's 16-bit key, computed by the team's own fingerprint code."""
    t = tcam_code()
    _, fp = t._mods()
    return t._fingerprint(base64.b64encode(Path(path).read_bytes()).decode(), fp)


# ---------------------------------------------------------------- as our INT8 networks (x2c deploy)
def mobilenet(g, weights=None):
    """MobileNetV2 from the team compiler's graph (IR g), seeded INT8 weights unless an .npz of real ones is given."""
    net = N.build_mobilenet(g)
    info = {"input": "random uint8 image 0..127 (seeded)"}
    if weights:
        info["weights"] = apply_weights(net, weights)
    x = np.random.default_rng(7).integers(0, 128, size=net.input_shape)
    return net, x, info


def apply_weights(net, path):
    """Real INT8 weights for MobileNetV2: an .npz with one array per layer name, shape (K, C/groups, R, S), values in
    -128..127 (BatchNorm already folded in), and optionally '<layer>__bias' (K,) int32. Layers not in the file keep the
    seeded weights; the report says how many layers are real. Shifts are re-calibrated afterwards."""
    data = np.load(path)
    layers = {s.name: s for s in net.steps if isinstance(s, N.Layer)}
    unknown = sorted(k for k in data.files if k.split("__")[0] not in layers)
    if unknown:
        raise SystemExit(f"--weights {path}: unknown names {unknown[:5]}; layer names are {sorted(layers)}")
    real = []
    for name, L in layers.items():
        if name in data.files:
            w = np.asarray(data[name])
            if w.shape != L.W.shape:
                raise SystemExit(f"--weights: {name} has shape {w.shape}, the graph needs {L.W.shape} (K, C/groups, R, S)")
            if not np.array_equal(w, np.round(w)) or w.min() < -128 or w.max() > 127:
                raise SystemExit(f"--weights: {name} must be INT8 values -128..127 (quantize first)")
            L.W = w.astype(np.int64)
            real.append(name)
        if f"{name}__bias" in data.files:
            b = np.asarray(data[f"{name}__bias"])
            if b.shape != L.bias.shape:
                raise SystemExit(f"--weights: {name}__bias has shape {b.shape}, needs {L.bias.shape}")
            L.bias = b.astype(np.int64)
    net.notes.append(f"real weights from {Path(path).name} for {len(real)}/{len(layers)} layers"
                     + ("" if len(real) == len(layers) else "; the rest are seeded random INT8"))
    return {"file": str(path), "real_layers": len(real), "layers": len(layers)}


def _requant_spec(L, req, acc):
    """The repo's requantization as data, if one integer formula reproduces the repo's fwd exactly on this layer's real
    accumulators and on 64 random ones around them; otherwise the bundle says replay needs BMsemi_Model's fwd."""
    params = {k: np.asarray(L[k]).tolist() for k in ("bias", "mult", "shift", "out_zp")}
    span = int(np.abs(acc).max()) + 1
    rng = np.random.default_rng(len(acc))
    tests = [acc] + [rng.integers(-2 * span, 2 * span + 1, size=acc.shape) for _ in range(64)]
    name = N.match_formula(req, params, tests)
    if name:
        return {"kind": "fixed_point", "formula": name, **params,
                "source": f"equals BMsemi deepgate fwd on {len(tests)} accumulator vectors (1 real + 64 random)"}
    return {"kind": "bmsemi_deepgate_fwd", **params, "note": "no integer formula matched the repo's fwd: replay imports it"}


def deepgate(synthetic=False, g=None):
    if not synthetic:
        fwd, layers, cases = deepgate_data()
        ds = []
        x = np.asarray(cases[0][0]["output"], dtype=np.int64).reshape(-1)
        xi = x.copy()
        for i, L in enumerate(layers):
            req = (lambda L: (lambda acc: fwd(np.asarray(acc, dtype=np.int64), np.eye(L["n_out"], dtype=np.int8), L["bias"], L["mult"],
                                              L["shift"], L["out_zp"], np.int8)))(L)
            acc = np.asarray(L["W"], dtype=np.int64) @ (xi - int(L["in_zp"]))
            ds.append({"name": f"fc{i}", "W": L["W"], "bias": np.zeros(L["n_out"]), "requant": req, "model_zp": int(L["in_zp"]),
                       "requant_spec": _requant_spec(L, req, acc)})
            xi = np.asarray(req(acc), dtype=np.int64)
        net = N.build_chain("bm_deepgate_ad01_int8", ds, x.shape, True,
                            notes=["real INT8 weights, zero points and requantization from BMsemi_Model deepgate._load()",
                                   "requantization runs the repo's own fwd on the X2's int32 sums"])
        # the repo's own chain, layer by layer, for a check independent of our golden model
        ref, xr = [], x.astype(np.int8)
        for L in layers:
            xr = fwd(xr.astype(np.int32) - L["in_zp"], L["W"], L["bias"], L["mult"], L["shift"], L["out_zp"], np.int8)
            ref.append(np.asarray(xr, dtype=np.int64))
        return net, x, {"input": "DeepGate test case 0 (repo)", "repo_chain_final": np.asarray(ref[-1]).reshape(-1)}
    rng = np.random.default_rng(1)
    dims = [640, 128, 128, 128, 128, 8, 128, 128, 128, 128, 640]
    fcs = [n for n in (g.nodes if g is not None else []) if n.op == "linear"]
    if fcs and all(fcs[i].attrs["K"] == fcs[i + 1].attrs["C"] for i in range(len(fcs) - 1)):
        dims = [fcs[0].attrs["C"]] + [n.attrs["K"] for n in fcs]       # the stand-in follows the graph it is planned on
    ds = [{"name": f"fc{i}", "W": rng.integers(-128, 128, size=(dims[i + 1], dims[i])),
           "requant": (lambda acc: np.clip(np.asarray(acc) >> 12, -128, 127)), "model_zp": -3,
           "requant_spec": {"kind": "shift_clip", "shift": 12, "round": False}} for i in range(len(dims) - 1)]
    x = rng.integers(-128, 128, size=dims[0])
    net = N.build_chain("deepgate_SYNTHETIC", ds, x.shape, True, notes=["SYNTHETIC stand-in (no BMsemi_Model here)"])
    return net, x, {"input": "SYNTHETIC"}


def mnist(synthetic=False):
    if not synthetic:
        kp, kn = mnist_kernels()
        img = np.asarray(mnist_digit(5), dtype=np.int64)
        net = N.build_mnist("bm_mnist_edge_filter", kp, kn, *img.shape)
        return net, img[None], {"input": "MNIST digit 5 (repo)", "repo_map": np.asarray(mnist_edge_filter(5)["map"])}
    rng = np.random.default_rng(5)
    kp, kn = rng.integers(0, 2, size=(5, 5)), rng.integers(0, 2, size=(5, 5))
    net = N.build_mnist("mnist_SYNTHETIC", kp, kn)
    return net, rng.integers(0, 2, size=(1, 28, 28)), {"input": "SYNTHETIC"}
