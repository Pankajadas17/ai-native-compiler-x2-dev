"""Merged modules: schemas, normalize, graph_check."""
from collections import Counter
from collections import deque
from dataclasses import asdict
from dataclasses import dataclass
from dataclasses import field
from x2c.inputs.sources import COMPILER_V2
from x2c.inputs.sources import EXAMPLES


# ====================================================================================================
# schemas: Local (internal) schemas. External assets are normalised into these; agents and the verification pipeline
# ====================================================================================================

OPS = {"conv2d", "depthwise_conv2d", "pointwise_conv2d", "linear"}
DATA_SOURCES = {"real_weights", "repo_bundled_vectors", "synthetic_values_real_geometry"}
KINDS = {"conv_net_geometry", "int8_fc_network", "crossbar_conv", "tflite_graph"}


@dataclass
class LayerSpec:
    name: str
    op: str
    K: int                      # output channels / features
    C: int                      # input channels / features
    R: int = 1
    S: int = 1
    Y: int = 1                  # OUTPUT height
    X: int = 1                  # OUTPUT width
    stride: int = 1
    padding: int = 0
    groups: int = 1
    dtype: str = "int8"
    extra: dict = field(default_factory=dict)


@dataclass
class WorkloadSpec:
    id: str
    title: str
    source_model: str           # BMsemi operation or project the workload comes from
    kind: str
    data_source: str
    loader: str                 # which local verifier consumes it
    layers: list
    pe: dict                    # {"rows": .., "cols": ..}
    provenance: dict            # {"repo_commit": .., "files": [{"path","size","sha256_lf"}]}
    stages: list = field(default_factory=list)   # stage ids this workload can exercise
    notes: str = ""

    def to_dict(self):
        d = asdict(self)
        return d

    @staticmethod
    def from_dict(d):
        errs = validate_workload(d)
        if errs:
            raise ValueError("invalid workload: " + "; ".join(errs))
        d = dict(d); d["layers"] = [LayerSpec(**l) for l in d["layers"]]
        return WorkloadSpec(**d)


def validate_workload(d):
    """Return a list of problems (empty list = valid). Hand-written: no extra dependencies."""
    errs = []
    if not isinstance(d, dict):
        return ["workload must be an object"]
    for k in ("id", "title", "source_model", "kind", "data_source", "loader", "layers", "pe", "provenance"):
        if k not in d:
            errs.append(f"missing field '{k}'")
    if errs:
        return errs
    if not str(d["id"]).replace("_", "").isalnum():
        errs.append("id must be letters, digits, underscore")
    if d["kind"] not in KINDS:
        errs.append(f"kind must be one of {sorted(KINDS)}")
    if d["data_source"] not in DATA_SOURCES:
        errs.append(f"data_source must be one of {sorted(DATA_SOURCES)}")
    pe = d["pe"]
    if not (isinstance(pe, dict) and all(isinstance(pe.get(k), int) and pe[k] > 0 for k in ("rows", "cols"))):
        errs.append("pe must be {'rows': int>0, 'cols': int>0}")
    prov = d["provenance"]
    if not (isinstance(prov, dict) and prov.get("repo_commit") and isinstance(prov.get("files"), list) and prov["files"]):
        errs.append("provenance needs repo_commit and a non-empty files list")
    if not isinstance(d["layers"], list) or not d["layers"]:
        errs.append("layers must be a non-empty list"); return errs
    names = set()
    for i, l in enumerate(d["layers"]):
        w = f"layer[{i}]"
        if not isinstance(l, dict):
            errs.append(f"{w}: must be an object"); continue
        miss = [k for k in ("name", "op", "K", "C") if k not in l]
        if miss:
            errs.append(f"{w}: missing {miss}"); continue
        if l["name"] in names:
            errs.append(f"{w}: duplicate name '{l['name']}'")
        names.add(l["name"])
        if l["op"] not in OPS:
            errs.append(f"{w}: op must be one of {sorted(OPS)}")
        for k in ("K", "C", "R", "S", "Y", "X", "stride", "groups"):
            v = l.get(k, 1)
            if not (isinstance(v, int) and v >= 1):
                errs.append(f"{w}: {k} must be an int >= 1")
        if not (isinstance(l.get("padding", 0), int) and l.get("padding", 0) >= 0):
            errs.append(f"{w}: padding must be an int >= 0")
        g = l.get("groups", 1)
        if isinstance(g, int) and g >= 1 and isinstance(l.get("K"), int) and isinstance(l.get("C"), int):
            if l["C"] % g or l["K"] % g:
                errs.append(f"{w}: groups={g} must divide both C={l['C']} and K={l['K']}")
        if l.get("op") == "depthwise_conv2d" and g != l.get("C"):
            errs.append(f"{w}: depthwise_conv2d needs groups == C")
    return errs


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
    import x2c.inputs.sources as tflite_model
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


# ====================================================================================================
# graph_check: S03-style validation of an EXTERNAL compiler graph (compiler_graph.json) and its consistency with the
# ====================================================================================================

LAYERS = f"{COMPILER_V2}/artifacts/maestro_layer_dataflow.json"


def validate_compiler_graph(repo, graph_rel=GRAPH, layers_rel=LAYERS):
    errors = []
    g = repo.read_json(graph_rel)
    nodes = g.get("nodes", [])
    by_name, dup = {}, []
    for n in nodes:
        (dup.append(n["name"]) if n["name"] in by_name else by_name.__setitem__(n["name"], n))
    if dup:
        errors.append(f"duplicate node names: {sorted(set(dup))[:5]}")
    ops = Counter(n.get("op") for n in nodes)
    if ops.get("placeholder", 0) != 1:
        errors.append(f"expected exactly 1 placeholder, found {ops.get('placeholder', 0)}")
    if ops.get("output", 0) < 1:
        errors.append("no output node")
    for n in nodes:                                         # edges and shapes
        for u in n.get("users", []):
            if u not in by_name:
                errors.append(f"node '{n['name']}' lists unknown user '{u}'")
        sh = n.get("shape")
        if n.get("op") == "call_module":
            if not (isinstance(sh, list) and sh and all(isinstance(v, int) and v > 0 for v in sh)):
                errors.append(f"call_module '{n['name']}' has an invalid shape {sh}")
    # acyclic + reachability (Kahn on the users graph)
    indeg = Counter({n["name"]: 0 for n in nodes})
    for n in nodes:
        for u in n.get("users", []):
            if u in by_name:
                indeg[u] += 1
    q = deque(sorted(k for k, v in indeg.items() if v == 0)); seen = 0
    d = dict(indeg)
    while q:
        k = q.popleft(); seen += 1
        for u in by_name[k].get("users", []):
            if u in d:
                d[u] -= 1
                if d[u] == 0:
                    q.append(u)
    if seen != len(nodes):
        errors.append(f"graph has a cycle or unreachable part ({len(nodes) - seen} nodes not ordered)")
    roots = [k for k, v in indeg.items() if v == 0]
    if len(roots) != 1:
        errors.append(f"expected a single root, found {len(roots)}: {sorted(roots)[:5]}")
    # consistency with the MAESTRO layer table
    layer_mismatch = []
    for l in repo.read_json(layers_rel)["layers"]:
        n = by_name.get(l["layer_name"])
        if n is None:
            layer_mismatch.append(f"{l['layer_name']}: not in graph")
        elif n.get("shape") != l.get("output_shape"):
            layer_mismatch.append(f"{l['layer_name']}: graph shape {n.get('shape')} != layer output_shape {l.get('output_shape')}")
    errors += layer_mismatch
    return {"ok": not errors, "errors": errors, "node_count": len(nodes), "ops": dict(sorted(ops.items())),
            "layers_checked": len(repo.read_json(layers_rel)["layers"])}
