"""Team mapping files (MAESTRO-style .m): read one, check it, and use it as a model's mapping (G87).

YOLO26n's mapping onto the X2 crossbars comes from the team's file config/mappings/yolo26n_auto_full_mapping.m, not
from x2c's own plan. Per layer the file gives the shape (K filters, C channels, R x S kernel, Y x X input, stride) and the
dataflow: SpatialMap(k,k) K = k filters per PE (one PE = one crossbar), the row fold (input rows per PE), the C folds
(rows the layer needs / row fold), C waves (folds one PE does one after another) and Cluster(n,P) (n PEs share the folds).

    x2c mapping                                   # the team's YOLO26n file, checked against 512 crossbars
    x2c mapping FILE --blocks 512 --model yolo26n # any file; --model also matches it to that model's real layers

Checked: every number the file derives (K groups, C folds, C waves) is recomputed from the shape; its PE totals; every
layer's PEs at once fit the crossbars; with --model, layer i of the file = convolution i of the .tflite (filters,
channels, kernel, conv/depthwise, output size). Report: reports/mapping_check.json.
Evidence: the team's file and its own cost model (cycles); NOT simulated by x2c, NOT silicon.
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

from x2c import paths

MAPPINGS = paths.ROOT / "config" / "mappings"
TEAM_MAPPING = {"yolo26n": MAPPINGS / "yolo26n_auto_full_mapping.m"}
# the file's layer Type -> the model ops it can describe (G90: every model's mapping file is in this format)
KINDS = {"conv": ("CONV_2D",), "conv2d": ("CONV_2D",), "depthwiseconv": ("DEPTHWISE_CONV_2D",),
         "depthwiseconv2d": ("DEPTHWISE_CONV_2D",), "dwconv": ("DEPTHWISE_CONV_2D",),
         "fc": ("FULLY_CONNECTED",), "fullyconnected": ("FULLY_CONNECTED",), "linear": ("FULLY_CONNECTED",),
         "gemm": ("FULLY_CONNECTED",), "matmul": ("FULLY_CONNECTED",), "dense": ("FULLY_CONNECTED",),
         "transposeconv": ("TRANSPOSE_CONV",), "convtranspose": ("TRANSPOSE_CONV",), "deconv": ("TRANSPOSE_CONV",)}


def kinds(type_name):
    return KINDS.get(type_name.lower().replace("_", ""), ())


def mapping_for(model, mapping=None):
    """The mapping file of a model: `mapping` if given; else the team's (TEAM_MAPPING); else config/mappings/<name>.m or
    config/mappings/<name>_*.m; else <model>.m next to a .tflite path. None when there is none."""
    if mapping:
        return Path(mapping)
    name = Path(str(model)).stem
    from x2c.frontend.bmsemi_models import TEAM_TFLITE
    name = next((n for n, f in TEAM_TFLITE.items() if Path(f).stem == name), name)     # the team's model given as a file
    if name in TEAM_MAPPING and TEAM_MAPPING[name].is_file():
        return TEAM_MAPPING[name]
    for cand in [MAPPINGS / f"{name}.m", *sorted(MAPPINGS.glob(f"{name}_*.m"))]:
        if cand.is_file():
            return cand
    side = Path(str(model)).with_suffix(".m")
    return side if side.is_file() else None


def crossbars_per_pe(x, rows=32, cols=32, cells_per_weight=4):
    """32 x 32 crossbars one PE of this layer takes: its input rows over 32, times its filters' columns over 32."""
    return math.ceil(x["row_fold"] / rows) * math.ceil(x["filters_per_pe"] * cells_per_weight / cols)
REPORT = "reports/mapping_check.json"
EVIDENCE = "the team's mapping file and its own cost model; NOT simulated by x2c, NOT silicon"


def parse(text):
    """{"network", "layers": [...], "claimed": {...}}. Raises ValueError naming the layer that cannot be read."""
    text = text.replace("\r\n", "\n")
    net = re.search(r"Network\s+(\S+)\s*\{", text)
    layers = []
    for m in re.finditer(r"Layer\s+(\S+)\s*\{(.*?)\n    \}", text, re.S):
        name, body = m.group(1), m.group(2)
        try:
            dims = {k: int(v) for k, v in re.findall(r"(\w):\s*(\d+)", re.search(r"Dimensions\s*\{([^}]*)\}", body).group(1))}
            info = re.search(r"K groups=(\d+), C folds=(\d+), C waves=(\d+), row fold=(\d+)", body)
            cl = re.search(r"Cluster\((\d+),\s*P\)", body)
            layers.append({
                "name": name, "type": re.search(r"Type:\s*(\w+)", body).group(1),
                "stride": int(re.search(r"Stride\s*\{\s*X:\s*(\d+)", body).group(1)),
                **{k: dims[k] for k in ("K", "C", "R", "S", "Y", "X")},
                "filters_per_pe": int(re.search(r"SpatialMap\((\d+),\s*\d+\)\s*K", body).group(1)),
                "k_groups": int(info.group(1)), "c_folds": int(info.group(2)), "c_waves": int(info.group(3)),
                "row_fold": int(info.group(4)), "cluster": int(cl.group(1)) if cl else 1,
                "cost_cycles": int(re.search(r"Optimized cost:\s*(\d+)\s*cycles", body).group(1))})
        except (AttributeError, KeyError) as e:
            raise ValueError(f"layer {name}: cannot read it ({type(e).__name__}: {e})") from None
    if not layers:
        raise ValueError("no layers found (expected 'Layer NAME { ... }' blocks)")
    claimed = {}
    for key, pat in (("k_spatial_pes", r"Total KSpatialPEs[^:]*:\s*(\d+)"), ("active_pes", r"Total ActivePEs[^:]*:\s*(\d+)"),
                     ("layers", r"Layers counted:\s*(\d+)")):
        c = re.search(pat, text)
        if c:
            claimed[key] = int(c.group(1))
    return {"network": net.group(1) if net else None, "layers": layers, "claimed": claimed}


def pes_at_once(L):
    """PEs (crossbars) one layer uses at the same time: its filter groups x the PEs a cluster spreads the folds over."""
    return math.ceil(L["K"] / L["filters_per_pe"]) * L["cluster"]


def check(m, blocks, rows=32, cols=32, cells_per_weight=4):
    """(errors, totals, findings) for a parsed file on `blocks` crossbars of rows x cols (cells_per_weight per weight)."""
    errs, findings, L = [], [], m["layers"]
    for x in L:
        if not kinds(x["type"]):
            errs.append(f"{x['name']}: layer type {x['type']!r} is not one x2c can run on the X2 "
                        f"(known: {', '.join(sorted(set(KINDS)))})")
        x["crossbars_at_once"] = pes_at_once(x) * crossbars_per_pe(x, rows, cols, cells_per_weight)
        if x["crossbars_at_once"] > blocks:
            errs.append(f"{x['name']}: its {pes_at_once(x)} PEs take {x['crossbars_at_once']} crossbars of {rows} x {cols} "
                        f"at once, there are {blocks}")
        taps = x["C"] * x["R"] * x["S"]
        want = {"k_groups": math.ceil(x["K"] / x["filters_per_pe"]), "c_folds": math.ceil(taps / x["row_fold"])}
        for k, v in want.items():
            if x[k] != v:
                errs.append(f"{x['name']}: {k} = {x[k]}, but the shape gives {v}")
        if x["c_folds"] != x["c_waves"] * x["cluster"]:
            errs.append(f"{x['name']}: C folds {x['c_folds']} != C waves {x['c_waves']} x cluster {x['cluster']}")
        if pes_at_once(x) > blocks:
            errs.append(f"{x['name']}: needs {pes_at_once(x)} crossbars at once, there are {blocks}")
    totals = {"layers": len(L), "weights": sum(x["K"] * x["C"] * x["R"] * x["S"] for x in L),
              "k_spatial_pes": sum(math.ceil(x["K"] / x["filters_per_pe"]) for x in L),
              "active_pes": sum(pes_at_once(x) for x in L), "max_pes_one_layer": max(pes_at_once(x) for x in L),
              "pe_loads_to_hold_every_weight": sum(x["k_groups"] * x["c_folds"] for x in L),
              "max_row_fold": max(x["row_fold"] for x in L), "max_filters_per_pe": max(x["filters_per_pe"] for x in L),
              "cost_cycles": sum(x["cost_cycles"] for x in L), "crossbars": blocks,
              "max_crossbars_one_layer": max(x["crossbars_at_once"] for x in L)}
    for key, v in m["claimed"].items():
        if totals[key] != v:
            errs.append(f"the file says {key} = {v}; its layers give {totals[key]}")
    t = totals
    over = "fits" if t["active_pes"] <= blocks else f"{t['active_pes'] / blocks:.1f}x the {blocks} crossbars"
    findings.append(f"busiest layer: {t['max_pes_one_layer']} PEs = {t['max_crossbars_one_layer']} of {blocks} crossbars; "
                    f"{t['active_pes']} PEs over all layers ({over} if every layer had its own)")
    findings.append(f"holding every weight at once takes {t['pe_loads_to_hold_every_weight']} PE loads "
                    f"({t['pe_loads_to_hold_every_weight'] / blocks:.1f}x the {blocks} crossbars): PEs are reprogrammed between layers and waves")
    if t["max_row_fold"] > rows:
        findings.append(f"PEs take up to {t['max_row_fold']} input rows: a PE then spans {math.ceil(t['max_row_fold'] / rows)} "
                        f"crossbars of {rows} rows; busiest layer {t['max_crossbars_one_layer']} of {blocks} crossbars")
    return errs, totals, findings


def match(g, layers):
    """Layer i of the file vs matrix op i of a .tflite graph (x2c.frontend.sources.load): conv, depthwise, fully
    connected, transposed conv, in model order. Returns mismatch strings."""
    import x2c.verification.tflite as T
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    out = [] if len(ops) == len(layers) else [f"the file has {len(layers)} layers, the model {len(ops)} matrix ops"]
    for i, (op, x) in enumerate(zip(ops, layers)):
        a = T.matrix_attrs(g, op)
        got = [a["K"], a["C"] // a["groups"], a["R"], a["S"], op.type]
        want = [x["K"], x["C"], x["R"], x["S"], op.type if op.type in kinds(x["type"]) else f"{x['type']} (no {op.type})"]
        if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            got.append(g.tensors[op.outputs[0]].shape[1])
            want.append(math.ceil(x["Y"] / x["stride"]))
        if got != want:
            out.append(f"layer {i + 1} {x['name']}: file {tuple(want)} != model op {op.index} {tuple(got)} "
                       "(K, C, R, S, op, output size)")
    return out


def plan(m, blocks, model_ops=None):
    """The mapping as x2c's plan file content: per layer what the file says, plus PEs at once."""
    errs, totals, findings = check(m, blocks)
    rows = []
    for i, x in enumerate(m["layers"]):
        rows.append({**x, "pes_at_once": pes_at_once(x), "pe_loads": x["k_groups"] * x["c_folds"],
                     **({"model_op": model_ops[i]} if model_ops and i < len(model_ops) else {})})
    return {"source": "team mapping file", "network": m["network"], "legal": not errs, "errors": errs[:20],
            "totals": totals, "findings": findings, "layers": rows, "evidence_level": EVIDENCE}


def load(path):
    return parse(Path(path).read_text(encoding="utf-8", errors="replace"))


def team_plan(name, g=None, blocks=None, mapping=None):
    """The mapping file for model `name` (mapping_for) as a plan, or None when there is none."""
    path = mapping_for(name, mapping)
    if path is None or not path.is_file():
        return None
    if blocks is None:
        import x2c.chip.x2 as x2_facts
        blocks = x2_facts.value("blocks")
    m = load(path)
    ops, mism = None, []
    if g is not None:
        import x2c.verification.tflite as T
        ops = [op.index for op in g.ops if op.type in T.CONV_OPS]
        mism = match(g, m["layers"])
    p = plan(m, blocks, ops)
    p["model_name"] = name
    p["file"] = str(path.relative_to(paths.ROOT)) if path.is_relative_to(paths.ROOT) else str(path)
    if g is not None:
        p["matches_model"] = not mism
        p["model_mismatches"] = mism[:20]
        p["legal"] = p["legal"] and not mism
    return p


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", default=str(TEAM_MAPPING["yolo26n"]))
    ap.add_argument("--blocks", type=int, default=None, help="crossbars (default: the chip/x2.py fact, 512)")
    ap.add_argument("--model", default=None, help="match the layers to this model's convolutions (a team name or .tflite)")
    a = ap.parse_args(argv)
    if a.blocks is None:
        import x2c.chip.x2 as x2_facts
        a.blocks = x2_facts.value("blocks")
    try:
        m = load(a.file)
    except (OSError, ValueError) as e:
        sys.exit(f"cannot read {a.file}: {e}")
    p = plan(m, a.blocks)
    if a.model:
        import x2c.frontend.sources as S
        from x2c.frontend.bmsemi_models import TEAM_TFLITE
        src = paths.BMSEMI / TEAM_TFLITE[a.model] if a.model in TEAM_TFLITE else Path(a.model)
        mism = match(S.load(src), m["layers"])
        p.update(matches_model=not mism, model_mismatches=mism[:20], legal=p["legal"] and not mism)
    t = p["totals"]
    print(f"MAPPING {Path(a.file).name}: {m['network']}, {t['layers']} layers, {t['weights']:,} weights, {a.blocks} crossbars")
    print(f"  PEs: busiest layer {t['max_pes_one_layer']} ({t['max_crossbars_one_layer']} crossbars of 32 x 32), all layers {t['active_pes']} (filter groups {t['k_spatial_pes']}), "
          f"to hold every weight {t['pe_loads_to_hold_every_weight']} | cost {t['cost_cycles']:,} cycles (the file's model)")
    for f in p["findings"]:
        print(f"  - {f}")
    if a.model:
        print(f"  matches {a.model}: {'yes, layer by layer' if p['matches_model'] else 'NO'}")
        for x in p["model_mismatches"][:5]:
            print(f"    {x}")
    for e in p["errors"][:10]:
        print(f"  ERROR {e}")
    Path(REPORT).parent.mkdir(parents=True, exist_ok=True)
    Path(REPORT).write_text(json.dumps(p, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"{'LEGAL' if p['legal'] else 'NOT LEGAL'} | report: {REPORT} [{EVIDENCE}]")
    return 0 if p["legal"] else 1
