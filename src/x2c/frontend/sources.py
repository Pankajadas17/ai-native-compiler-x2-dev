"""Reading, generic (any model file) and the safe access to the team repository. Merged modules: catalog, bmsemi_source, maestro_spec, tflite_model."""
import hashlib
import json
import numpy as np
import re
import subprocess
from collections import Counter
from dataclasses import dataclass
from dataclasses import asdict
from dataclasses import field
from pathlib import Path
from x2c import paths


# ====================================================================================================
# catalog: Discover what the BMsemi_Model repository offers, without modifying it.
# ====================================================================================================

COMPILER_V2 = "projects/2_building_blocks/Neuromorphic_compiler_V2"
EXAMPLES = "projects/3_example_models"

# Which asset kinds we can already consume, and with which local loader.
LOADERS = {
    "operation_catalog": "catalog_json",
    "compiler_layer_dataflow": "compiler_v2_normalizer",
    "compiler_graph": "graph_check",
    "compiler_schedule": "none (cataloged)",
    "model_schema": "deepgate_int8",
    "model_test_vectors": "deepgate_int8",
    "bundled_image": "mnist_edge",
}


def _kind(rel):
    n = rel.lower()
    if n.endswith("maestro_layer_dataflow.json"): return "compiler_layer_dataflow"
    if n.endswith("compiler_graph.json"): return "compiler_graph"
    if n.endswith("maestro_schedule.json"): return "compiler_schedule"
    if n.endswith("fx_graph.json"): return "compiler_fx_graph"
    if "deep_gate/schema.json" in n: return "model_schema"
    if "deep_gate/test_cases.json" in n: return "model_test_vectors"
    if n.endswith(".pt"): return "checkpoint"
    if n.endswith(".tflite") or n.endswith(".onnx"): return "exported_model"
    if "mnist" in n and n.endswith(".txt"): return "bundled_image"
    if n.endswith(".json"): return "json_artifact"
    return "other"


def _record(repo, rel):
    fp = repo.fingerprint(rel)
    k = _kind(rel)
    loader = LOADERS.get(k, "none (cataloged)")
    if k == "checkpoint":
        loader = "none (needs torch)"
    return {"path": rel, "kind": k, "size": fp["size"], "sha256_lf": fp["sha256_lf"], "loader": loader}


def discover(repo):
    cat = repo.read_json("catalog.json")
    ops = cat["operations"]
    operations = [{"name": o.get("name", f"op{i}"), "module": o.get("module", ""), "status": o.get("status", ""),
                   "entrypoint": o.get("entrypoint", "")} for i, o in enumerate(ops if isinstance(ops, list) else ops.values())]
    # small, directly consumable assets
    wanted = []
    for base in (f"{COMPILER_V2}/artifacts", f"{COMPILER_V2}/checkpoints"):
        if repo.exists(base):
            wanted += [f"{base}/{n}" for n in repo.list_dir(base)]
    deep = f"{EXAMPLES}/Deep_gate"
    if repo.exists(deep):
        wanted += [f"{deep}/schema.json", f"{deep}/test_cases.json"]
    wanted += [r for r in repo.walk("projects/2_building_blocks/Neuromorphic_compiler") if "mnist" in r.lower() and r.endswith(".txt")]
    assets = [_record(repo, r) for r in sorted(set(wanted)) if repo.exists(r)]
    # large corpora: summarised only (counted by extension), not hashed file by file
    corpora = []
    for d in sorted(repo.list_dir(EXAMPLES)) if repo.exists(EXAMPLES) else []:
        files = list(repo.walk(f"{EXAMPLES}/{d}"))
        ext = Counter(f.rsplit(".", 1)[-1].lower() if "." in f.rsplit("/", 1)[-1] else "(none)" for f in files)
        size = sum(repo.path(f).stat().st_size for f in files)
        corpora.append({"project": f"{EXAMPLES}/{d}", "files": len(files), "bytes": size, "extensions": dict(sorted(ext.items())),
                        "loader": "deepgate_int8 (schema + vectors)" if d == "Deep_gate" else "none (cataloged only)"})
    return {"repo_commit": repo.commit(), "operations": operations, "assets": assets, "corpora": corpora}


# ====================================================================================================
# bmsemi_source: ReadOnlyRepo: the ONLY way our code touches the BMsemi_Model clone.
# ====================================================================================================

TEXT_SUFFIXES = {".json", ".txt", ".md", ".py", ".m", ".log", ".csv", ".yaml", ".yml", ".toml"}
SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
HASH_LIMIT = 8 * 1024 * 1024          # files above this are identified by size only (e.g. model binaries)


class RepoAccessError(Exception):
    pass


class ReadOnlyRepo:
    def __init__(self, root=None):
        root = Path(root) if root else paths.BMSEMI
        self.root = root.resolve()
        if not (self.root / "catalog.json").exists():
            raise FileNotFoundError(f"BMsemi_Model not found at {self.root} (expected catalog.json inside). "
                                    f"Clone it into the project folder; it is used read-only.")

    # ---- path safety -------------------------------------------------------------------
    def path(self, rel):
        p = (self.root / rel).resolve()
        if self.root != p and self.root not in p.parents:
            raise RepoAccessError(f"path escapes the repository: {rel}")
        return p

    # ---- read-only access --------------------------------------------------------------
    def exists(self, rel):
        try:
            return self.path(rel).exists()
        except RepoAccessError:
            return False

    def read_bytes(self, rel):
        return self.path(rel).read_bytes()

    def read_text(self, rel, encoding="utf-8"):
        return self.path(rel).read_text(encoding=encoding)

    def read_json(self, rel):
        return json.loads(self.read_text(rel))

    def list_dir(self, rel=""):
        return sorted(x.name for x in self.path(rel).iterdir() if x.name not in SKIP_DIRS)

    def walk(self, rel=""):
        base = self.path(rel)
        for p in sorted(base.rglob("*")):
            if p.is_file() and not (set(p.relative_to(self.root).parts) & SKIP_DIRS):
                yield p.relative_to(self.root).as_posix()

    # ---- identity / audit --------------------------------------------------------------
    def commit(self):
        try:
            r = subprocess.run(["git", "-C", str(self.root), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
            return r.stdout.strip() if r.returncode == 0 and r.stdout.strip() else "unknown"
        except (OSError, subprocess.SubprocessError):
            return "unknown"

    def fingerprint(self, rel):
        p = self.path(rel)
        size = p.stat().st_size
        out = {"path": rel, "size": size}              # raw on-disk size: differs between LF and CRLF checkouts
        if size <= HASH_LIMIT:
            data = p.read_bytes()
            if p.suffix.lower() in TEXT_SUFFIXES:
                data = data.replace(b"\r\n", b"\n")
            out["sha256_lf"] = hashlib.sha256(data).hexdigest()
            out["size_lf"] = len(data)                 # size after line-ending normalisation: identical on every OS
        else:
            out["sha256_lf"] = None                    # large binary: identified by size + git commit only
            out["size_lf"] = size
        return out

    def snapshot(self, rels):
        return {r: self.fingerprint(r) for r in sorted(set(rels))}

    def assert_unchanged(self, snap):
        """Raise if any previously fingerprinted file changed or disappeared."""
        bad = []
        for rel, before in snap.items():
            if not self.exists(rel):
                bad.append(f"{rel}: missing"); continue
            if self.fingerprint(rel) != before:
                bad.append(f"{rel}: content changed")
        if bad:
            raise RepoAccessError("read-only repository was modified: " + "; ".join(bad))
        return True

    def pycache_dirs(self):
        return sorted(p.relative_to(self.root).as_posix() for p in self.root.rglob("__pycache__"))


# ====================================================================================================
# maestro_spec: Cross-check an IR built from a .tflite file against a MAESTRO-style model spec (.m) of the same model, such as BMsemi's
# ====================================================================================================

_LAYER = re.compile(r"Layer\s+(\w+)\s*\{(.*?)\n    \}", re.S)
_TYPE = re.compile(r"Type:\s*(\w+)")
_STRIDE = re.compile(r"Stride\s*\{\s*X:\s*(\d+)\s*,\s*Y:\s*(\d+)\s*\}")
_DIMS = re.compile(r"Dimensions\s*\{([^}]*)\}")
_FROM = re.compile(r"Parsed from\s+(\w+)\s+op\s+(\d+)")


def parse(text):
    """-> [{name, type, stride, dims{K,C,R,S,Y,X}, tflite_op, tflite_index}] in file order."""
    out = []
    for name, body in _LAYER.findall(text):
        d = _DIMS.search(body)
        f = _FROM.search(body)
        st = _STRIDE.search(body)
        dims = {k: int(v) for k, v in re.findall(r"(\w+)\s*:\s*(\d+)", d.group(1))} if d else {}
        out.append({"name": name, "type": (_TYPE.search(body) or [None, None])[1], "dims": dims,
                    "stride": (int(st.group(2)), int(st.group(1))) if st else None,
                    "tflite_op": f.group(1) if f else None, "tflite_index": int(f.group(2)) if f else None})
    return out


def crosscheck(ir, text):
    """{"spec_layers", "matched", "mismatches": [...], "unmatched_spec": [...], "ir_not_in_spec": [...]}"""
    from x2c.compiler.ir import MATRIX_OPS
    spec = parse(text)
    by_index = {n.origin.get("tflite_index"): n for n in ir.nodes if n.op in MATRIX_OPS}
    by_name = ir.by_name()
    mism, unmatched, seen = [], [], set()
    for L in spec:
        n = by_index.get(L["tflite_index"])
        if n is None:
            unmatched.append(L["name"])
            continue
        seen.add(n.name)
        a, d = n.attrs, L["dims"]
        src = by_name[n.inputs[0]].out.shape
        want = {"K": a["K"], "R": a["R"], "S": a["S"], "Y": src[2], "X": src[3]}
        bad = [f"{k} spec {d.get(k)} vs model {v}" for k, v in want.items() if d.get(k) != v]
        c_ok = d.get("C") == a["C"] or (n.op == "depthwise_conv2d" and d.get("C") in (1, a["C"]))
        if not c_ok:
            bad.append(f"C spec {d.get('C')} vs model {a['C']}")
        if L["stride"] and L["stride"] != (a["stride"], a["stride"]):
            bad.append(f"stride spec {L['stride']} vs model {a['stride']}")
        if bad:
            mism.append({"spec_layer": L["name"], "ir_node": n.name, "differences": bad})
    return {"spec_layers": len(spec), "matched": len(spec) - len(unmatched) - len(mism), "mismatches": mism,
            "unmatched_spec": unmatched, "ir_not_in_spec": sorted(set(by_index[k].name for k in by_index) - seen)}


# ====================================================================================================
# tflite_model: Read a .tflite model WITHOUT running it: every op, the tensors that connect them, shapes, and the constant tensors
# ====================================================================================================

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
              "REDUCE_MIN": ("ReducerOptions", {"keep_dims": "KeepDims"}),
              "REDUCE_PROD": ("ReducerOptions", {"keep_dims": "KeepDims"}),
              "MEAN": ("ReducerOptions", {"keep_dims": "KeepDims"}),
              "SUM": ("ReducerOptions", {"keep_dims": "KeepDims"}),
              "LEAKY_RELU": ("LeakyReluOptions", {"alpha": "Alpha"}),
              "SPLIT": ("SplitOptions", {"num_splits": "NumSplits"}),
              "SPLIT_V": ("SplitVOptions", {"num_splits": "NumSplits"}),
              "PACK": ("PackOptions", {"values_count": "ValuesCount", "axis": "Axis"}),
              "UNPACK": ("UnpackOptions", {"num": "Num", "axis": "Axis"}),
              "ARG_MAX": ("ArgMaxOptions", {"output_type": "OutputType"}),
              "ARG_MIN": ("ArgMinOptions", {"output_type": "OutputType"}),
              "RESIZE_BILINEAR": ("ResizeBilinearOptions", {"align_corners": "AlignCorners",
                                                            "half_pixel_centers": "HalfPixelCenters"}),
              "DEPTH_TO_SPACE": ("DepthToSpaceOptions", {"block_size": "BlockSize"}),
              "SPACE_TO_DEPTH": ("SpaceToDepthOptions", {"block_size": "BlockSize"}),
              "MIRROR_PAD": ("MirrorPadOptions", {"mode": "Mode"}),
              "GATHER": ("GatherOptions", {"axis": "Axis", "batch_dims": "BatchDims"})}
    if kind in simple:
        cls, fields = simple[kind]
        o = getattr(tfl, cls)()
        o.Init(t.Bytes, t.Pos)
        return {k: getattr(o, f)() for k, f in fields.items()}
    if kind == "FULLY_CONNECTED":
        o = tfl.FullyConnectedOptions()
        o.Init(t.Bytes, t.Pos)
        return {"activation": _ACT.get(o.FusedActivationFunction()), "keep_num_dims": o.KeepNumDims(),
                "weights_format": o.WeightsFormat()}
    if kind == "SQUEEZE":
        o = tfl.SqueezeOptions()
        o.Init(t.Bytes, t.Pos)
        return {"squeeze_dims": [int(v) for v in o.SqueezeDimsAsNumpy()] if o.SqueezeDimsLength() else []}
    if kind == "TRANSPOSE_CONV":
        o = tfl.TransposeConvOptions()
        o.Init(t.Bytes, t.Pos)
        return {"stride": (o.StrideH(), o.StrideW()), "padding": _PADDING.get(o.Padding(), o.Padding()),
                "activation": _ACT.get(o.FusedActivationFunction())}
    if kind in ("ADD", "SUB", "MUL", "DIV"):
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
