"""The team's models (BMsemi_Model, read live, read-only) as data for the compiler: ONLY reading lives here.

    deepgate_data()          the team's DeepGate: forward function, 10 INT8 layers, test cases (deepgate._load)
    mnist_kernels() / mnist_digit(d) / mnist_edge_filter(d)   the team's MNIST edge filter: kernels, digits, its output
    *_workload(repo)         the team models' layer sizes as WorkloadSpecs (A1 plans with them; normalize section)
    map_layer / schedule_layer / energy_estimate   the team platform's own canvas operations (BMsemi's mapper, ...)
    tcam_code() / tcam_fingerprint(path)   the team's TCAM search (models.tcam) and its 16-bit image fingerprint
    TEAM_TFLITE / team_tflite(name)        the team's .tflite files by model name (yolo26n)
    deepgate() / mnist() / mobilenet(g)   -> (our INT8 network, its test input, notes) for x2c deploy

Rule of the code base: frontend/ reads, verification/ checks, commands/ runs. Who uses these: commands/deploy.py (the
deployment) and verification/x2_checks.py (the X2 checks against the team's own results).
"""
import base64
from pathlib import Path

import numpy as np

from x2c import paths
from x2c.frontend.sources import COMPILER_V2, EXAMPLES, LayerSpec, WorkloadSpec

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
    from x2c.compiler import int8_net as N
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
    from x2c.compiler import int8_net as N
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
    from x2c.compiler import int8_net as N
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
    from x2c.compiler import int8_net as N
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
    from x2c.compiler import int8_net as N
    if not synthetic:
        kp, kn = mnist_kernels()
        img = np.asarray(mnist_digit(5), dtype=np.int64)
        net = N.build_mnist("bm_mnist_edge_filter", kp, kn, *img.shape)
        return net, img[None], {"input": "MNIST digit 5 (repo)", "repo_map": np.asarray(mnist_edge_filter(5)["map"])}
    rng = np.random.default_rng(5)
    kp, kn = rng.integers(0, 2, size=(5, 5)), rng.integers(0, 2, size=(5, 5))
    net = N.build_mnist("mnist_SYNTHETIC", kp, kn)
    return net, rng.integers(0, 2, size=(1, 28, 28)), {"input": "SYNTHETIC"}


# ====================================================================================================
# platform_ops: The team platform's canvas operations, called directly (BMsemi_Model imported on first use; no fallback)
# ====================================================================================================

def _bm(module, name):
    try:
        return getattr(__import__(f"BMsemi_Model.bm_models.{module}", fromlist=[name]), name)
    except ModuleNotFoundError as e:  # no silent fallback on purpose
        raise ModuleNotFoundError("Cannot import BMsemi_Model (needed for this step). Run this from the project folder "
                                  "and make sure the BMsemi_Model folder is inside it (see README).") from e


def map_layer(p):
    """Same parameter names as the canvas 'core.map_layer' panel."""
    PEGeometry, LayerDims = _bm("core.mapping", "PEGeometry"), _bm("core.mapping", "LayerDims")
    pe = PEGeometry(rows=int(p.get("pe_rows", 64)), cols=int(p.get("pe_cols", 32)))
    dims = LayerDims(**{k: int(p[k]) for k in ("K", "C", "R", "S", "Y", "X") if k in p})
    return _bm("core.mapping", "map_layer")(dims, pe).to_dict()


def schedule_layer(*args, **kwargs):
    return _bm("models.blocks", "schedule_layer")(*args, **kwargs)


def energy_estimate(*args, **kwargs):
    return _bm("models.blocks", "energy_estimate")(*args, **kwargs)


# ====================================================================================================
# normalize: Normalise BMsemi_Model assets into local WorkloadSpec objects. Read-only; every spec carries provenance
# ====================================================================================================

DATAFLOW = f"{COMPILER_V2}/artifacts/maestro_layer_dataflow.json"
GRAPH = f"{COMPILER_V2}/artifacts/compiler_graph.json"
SCHEDULE = f"{COMPILER_V2}/artifacts/maestro_schedule.json"
DEEP = f"{EXAMPLES}/Deep_gate"
MNIST_DIR = "projects/2_building_blocks/Neuromorphic_compiler"
_OP = {"CONV": "conv2d", "DEPTHWISE_CONV": "depthwise_conv2d", "POINTWISE_CONV": "pointwise_conv2d", "GEMM": "linear"}


def _prov(repo, rels):
    return {"repo_commit": repo.commit(), "files": [repo.fingerprint(r) for r in rels]}


def compiler_v2_workload(repo):
    layers = []
    for l in repo.read_json(DATAFLOW)["layers"]:
        d = l["dimensions"]
        if l["stride_x"] != l["stride_y"] or l["padding_x"] != l["padding_y"]:
            raise ValueError(f"{l['layer_name']}: non-square stride/padding is not supported by the local schema")
        layers.append(LayerSpec(
            name=l["layer_name"], op=_OP[l["layer_type"]], K=d["K"], C=d["C"], R=d["R"], S=d["S"], Y=d["Y"], X=d["X"],
            stride=l["stride_x"], padding=l["padding_x"], groups=l["groups"],
            extra={"compiler_expected_tiles": l["expected_tile_count"], "tile_width": l["tile_width"],
                   "compiler_layer_type": l["layer_type"], "module": l["module_name"]}))
    return WorkloadSpec(
        id="bm_compiler_v2_tiny_mobilenetv2", title="Compiler V2: TinyMobileNetV2 (digits), 17 mapped layers",
        source_model="Neuromorphic_compiler_V2 (maestro_layer_dataflow.json)", kind="conv_net_geometry",
        data_source="synthetic_values_real_geometry", loader="compiler_v2_layers", layers=layers,
        pe={"rows": 64, "cols": 32}, provenance=_prov(repo, [DATAFLOW, GRAPH, SCHEDULE]),
        stages=["S01", "S02", "S03", "S04"],
        notes="Geometry (K,C,R,S,Y,X,stride,padding,groups) and compiler tile counts are real; weights/inputs are seeded synthetic integers.")


def deepgate_workload(repo):
    S = repo.read_json(f"{DEEP}/schema.json")
    layers = [LayerSpec(name=f"fc{i}", op="linear", K=L["shape_out"][0], C=L["shape_in"][0], dtype="int8")
              for i, L in enumerate(S)]
    return WorkloadSpec(
        id="bm_deepgate_ad01_int8", title="DeepGate AD01 autoencoder: 10 INT8 fully-connected layers",
        source_model="bm_models.models.deepgate:infer", kind="int8_fc_network", data_source="repo_bundled_vectors",
        loader="deepgate_int8", layers=layers, pe={"rows": 32, "cols": 32},
        provenance=_prov(repo, [f"{DEEP}/schema.json", f"{DEEP}/test_cases.json"]), stages=["S01", "S02", "S04"],
        notes="Real INT8 weights and bundled test vectors; X2 computes the integer dot products, the repo's own requantisation finishes each layer.")


def mnist_workload(repo):
    imgs = [f"{MNIST_DIR}/mnist5_bin_28x28.txt", f"{MNIST_DIR}/mnist9_bin_28x28.txt"]
    layer = LayerSpec(name="edge_5x5", op="conv2d", K=2, C=1, R=5, S=5, Y=28, X=28, stride=1, padding=2, dtype="binary",
                      extra={"columns": "positive kernel, negative kernel; output = pos - neg"})
    return WorkloadSpec(
        id="bm_mnist_edge_filter", title="MNIST multi-PE edge filter (digits 5 and 9)",
        source_model="bm_models.models.mnist:edge_filter", kind="crossbar_conv", data_source="repo_bundled_vectors",
        loader="mnist_edge", layers=[layer], pe={"rows": 32, "cols": 32},
        provenance=_prov(repo, [r for r in imgs if repo.exists(r)] or [f"{MNIST_DIR}/mnist5_bin_28x28.txt"]), stages=["S01", "S02", "S04"],
        notes="Real bundled digit images and kernels; compared with the repo's own operation output.")


YOLO_DIR = f"{EXAMPLES}/Yolo26_INT8_mac"
YOLO_TFLITE = f"{YOLO_DIR}/yolo26n_int8.tflite"
YOLO_SPEC = f"{YOLO_DIR}/Yolo26n_full_model_spec.m"


def tflite_layers(ir):
    """LayerSpecs of the matrix nodes of an IR built from a .tflite file (Y, X = OUTPUT size)."""
    from x2c.compiler.ir import MATRIX_OPS
    out = []
    for n in ir.nodes:
        if n.op in MATRIX_OPS:
            a = n.attrs
            out.append(LayerSpec(name=n.name, op=n.op, K=a["K"], C=a["C"], R=a["R"], S=a["S"], Y=n.out.shape[2],
                                 X=n.out.shape[3], stride=a["stride"], padding=a["padding"], groups=a["groups"],
                                 dtype=a.get("weight_dtype", "int8"), extra={"tflite_index": n.origin["tflite_index"]}))
    return out


def yolo26_workload(repo):
    """YOLO26n INT8 (Ultralytics, 640 x 640, 80 classes) from the real .tflite file: the whole graph, INT8 weights."""
    from x2c.compiler.ir import build_ir_from_tflite
    import x2c.frontend.sources as tflite_model
    if not repo.exists(YOLO_TFLITE):
        raise FileNotFoundError(YOLO_TFLITE)
    ir = build_ir_from_tflite(tflite_model.load(repo.path(YOLO_TFLITE)), "bm_yolo26n_int8")
    files = [YOLO_TFLITE] + ([YOLO_SPEC] if repo.exists(YOLO_SPEC) else [])
    return WorkloadSpec(
        id="bm_yolo26n_int8", title="YOLO26n INT8 detection (Ultralytics, 640x640): the real TFLite graph",
        source_model="bm_models.models.yolo26:detect (Yolo26_INT8_mac/yolo26n_int8.tflite)", kind="tflite_graph",
        data_source="real_weights", loader="tflite", layers=tflite_layers(ir), pe={"rows": 32, "cols": 32},
        provenance=_prov(repo, files), stages=["S01", "S03", "S04"],
        notes="Graph, shapes and INT8 weights read from the .tflite file (not run). Activations are float in this "
              "file (weight-only INT8); the conv layers are checked against BMsemi's own Yolo26n_full_model_spec.m.")


def tflite_workloads(repo):
    """Workloads read from .tflite files. Kept apart from all_workloads(): they are planned (A1), not yet run on X2."""
    out = []
    for f in (yolo26_workload,):
        try:
            out.append(f(repo))
        except (FileNotFoundError, RuntimeError):
            continue                       # missing file, or the 'tflite' package is not installed
    return out


def all_workloads(repo):
    out = []
    for f in (compiler_v2_workload, deepgate_workload, mnist_workload):
        try:
            out.append(f(repo))
        except FileNotFoundError:
            continue                       # an asset family missing from this checkout is simply not offered
    return out
