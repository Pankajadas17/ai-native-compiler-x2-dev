"""x2c coverage: where every operation of an INT8 .tflite model runs on the BM Labs chip, and what is still missing (G98).

    x2c coverage yolo26n                    # a team model (in the BMsemi_Model clone)
    x2c coverage path/to/model.tflite       # any fully INT8 .tflite

Each op gets one place:
  x2         the matrix ops (CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, TRANSPOSE_CONV) on the X2 crossbars
  epilogue   on the eFPGA, after an X2 op: its requantization, and the element-wise op right after it when that op is
             the conv's only use (SiLU = LOGISTIC + MUL, RELU, RELU6, TANH, ...), as the layer's 256-entry table
             (hardware/rtl/x2_epilogue.v: per-layer numbers are DATA, the same bitstream serves every model)
  block      on the eFPGA, by an operator block that already exists (max8 for MAX_POOL_2D / MAXIMUM / REDUCE_MAX;
             add8_sat for an ADD whose two inputs and output share one scale and zero point)
  host       on the host computer (our own kernel, or TFLite's when we have none)
For the ops on the host it lists the NEW eFPGA blocks that would take them over, with how many ops each one covers:
that list is A2's work list (A2 writes a block only for a gap, and the Yosys checks and equivalence proof decide).
Data-movement ops (reshape, concat, pad, slice, ...) compute nothing and are listed apart.
No model calls, free. Report: reports/coverage/<model>/coverage.json and COVERAGE.md.
Evidence: the model file's graph and quantization numbers; where an op can run, NOT a measurement of the chip.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

X2_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "TRANSPOSE_CONV")
TABLE_OPS = ("LOGISTIC", "TANH", "RELU", "RELU6", "RELU_N1_TO_1", "LEAKY_RELU", "HARD_SWISH", "ELU")
DATA_MOVE = ("RESHAPE", "TRANSPOSE", "CONCATENATION", "STRIDED_SLICE", "PAD", "SLICE", "SPLIT", "SPLIT_V", "PACK",
             "UNPACK", "SQUEEZE", "EXPAND_DIMS", "TILE", "GATHER", "GATHER_ND", "SHAPE", "CAST", "DEPTH_TO_SPACE", "SPACE_TO_DEPTH", "MIRROR_PAD", "RESIZE_NEAREST_NEIGHBOR")
MAX_OPS = ("MAX_POOL_2D", "MAXIMUM", "REDUCE_MAX")
# a new eFPGA block that would take over host ops: name -> (what it does, ports)
NEW_BLOCKS = {
    "add8_rescale": ("y = sat8(zo + rescale(a - za) + rescale(b - zb)): TFLite's quantized ADD/SUB with different "
                     "input scales (two multipliers and shifts, as in the epilogue)", "a[8], b[8] -> y[8]"),
    "mul8_rescale": ("y = sat8(zo + rescale((a - za) * (b - zb))): TFLite's quantized MUL", "a[8], b[8] -> y[8]"),
    "table8": ("y = table[x]: any one-input INT8 element-wise op as 256 bytes, standalone (not right after a conv)",
               "x[8] -> y[8]"),
    "min8": ("y = min(a, b), signed 8-bit: the building block of MINIMUM", "a[8], b[8] -> y[8]"),
    "avgpool8": ("y = sat8(round(sum of a window / n)): AVERAGE_POOL_2D / MEAN", "window of x[8] -> y[8]"),
}
HOST_ONLY = {"SOFTMAX": "computed in float32 by TFLite", "TOPK_V2": "sorting, control flow",
             "ARG_MAX": "control flow", "ARG_MIN": "control flow", "BATCH_MATMUL": "both inputs change at run time "
             "(the X2 holds fixed weights)", "FLOOR_MOD": "integer index arithmetic", "LESS": "a comparison for indexing",
             "DEQUANTIZE": "its output is float", "QUANTIZE": "its input is float"}
INT8 = ("int8", "uint8")


def _q(g, i):
    t = g.tensors[i]
    if t.scale is None or len(t.scale) == 0:
        return None
    return float(t.scale[0]), int(t.zero_point[0])


def _rows(g, op):
    """Crossbar rows one output of this X2 op needs (= the length of its dot product)."""
    w = g.tensors[op.inputs[1]].shape
    if op.type == "DEPTHWISE_CONV_2D":
        return int(w[1] * w[2])
    if op.type == "FULLY_CONNECTED":
        return int(w[-1])
    return int(w[1] * w[2] * w[3])


def _consumers(g):
    cons = defaultdict(list)
    for op in g.ops:
        for i in op.inputs:
            if i is not None and i >= 0:
                cons[i].append(op)
    return cons


def analyse(g, tile_rows=32):
    cons = _consumers(g)
    place, why = {}, {}
    for op in g.ops:                                  # 1. the X2 ops, and what the epilogue takes right after them
        if op.type not in X2_OPS:
            continue
        place[op.index], rows = "x2", _rows(g, op)
        why[op.index] = f"{rows} rows per output" + ("" if rows <= tile_rows else
                        f" > {tile_rows}: split in row folds, the partial sums are added before the epilogue")
        act = str((op.options or {}).get("activation") or "NONE").upper()
        if act != "NONE":
            why[op.index] += f"; its built-in {act} goes in the epilogue's table"
        out = op.outputs[0]
        use = cons.get(out, [])
        if len(use) == 2:                             # SiLU: LOGISTIC(x) and MUL(x, LOGISTIC(x)), nothing else uses x
            lg = next((u for u in use if u.type == "LOGISTIC" and list(u.inputs[:1]) == [out]), None)
            mu = next((u for u in use if u.type == "MUL"), None)
            if lg and mu and set(mu.inputs) == {out, lg.outputs[0]} and len(cons.get(lg.outputs[0], [])) == 1:
                for u in (lg, mu):
                    place[u.index], why[u.index] = "epilogue", f"SiLU after op {op.index}: the layer's table"
        elif len(use) == 1 and use[0].type in TABLE_OPS and list(use[0].inputs[:1]) == [out]:
            place[use[0].index], why[use[0].index] = "epilogue", f"{use[0].type} after op {op.index}: the layer's table"
    jobs = Counter()
    for op in g.ops:                                  # 2. everything else
        if op.index in place:
            continue
        t = op.type
        int8_data = g.tensors[op.outputs[0]].dtype in INT8 and _q(g, op.outputs[0]) is not None
        if t in ("ADD", "SUB", "MUL", "MINIMUM", "MAXIMUM") + MAX_OPS and not int8_data:
            place[op.index] = "host"                  # integer index arithmetic (int32/int64), not int8 data
            why[op.index] = f"stays on the host: {g.tensors[op.outputs[0]].dtype} index arithmetic, not int8 data"
        elif t in MAX_OPS:
            place[op.index], why[op.index] = "block", "max8 (a tree of them for a window or a reduction)"
        elif t == "ADD" and len({_q(g, i) for i in list(op.inputs[:2]) + [op.outputs[0]]}) == 1:
            place[op.index], why[op.index] = "block", "add8_sat (inputs and output share one scale and zero point)"
        elif t == "QUANTIZE" and g.tensors[op.inputs[0]].dtype in INT8 and g.tensors[op.outputs[0]].dtype in INT8:
            place[op.index] = "host"                  # int8 -> int8 with a new scale: one table
            jobs["table8"] += 1
            why[op.index] = "no eFPGA block yet: needs table8 (an int8 -> int8 change of scale)"
        elif t in DATA_MOVE:
            place[op.index], why[op.index] = "data", "moves or re-labels data, computes nothing"
        else:
            place[op.index] = "host"
            new = ("add8_rescale" if t in ("ADD", "SUB") else "mul8_rescale" if t == "MUL" else
                   "table8" if t in TABLE_OPS else "min8" if t == "MINIMUM" else
                   "avgpool8" if t in ("AVERAGE_POOL_2D", "MEAN") else None)
            if new:
                jobs[new] += 1
                why[op.index] = f"no eFPGA block yet: needs {new}"
            else:
                why[op.index] = f"stays on the host: {HOST_ONLY.get(t, 'no eFPGA block planned for this op')}"
    rows = [{"op": op.index, "type": op.type, "runs_on": place[op.index], "why": why[op.index]} for op in g.ops]
    by_place = Counter(r["runs_on"] for r in rows)
    a2_jobs = [{"block": b, "ops_it_would_take_over": n, "does": NEW_BLOCKS[b][0], "ports": NEW_BLOCKS[b][1]}
               for b, n in jobs.most_common()]
    host_types = Counter(r["type"] for r in rows if r["runs_on"] == "host")
    return {"ops": len(rows), "runs_on": dict(by_place), "a2_jobs": a2_jobs, "host_op_types": dict(host_types),
            "x2_ops_needing_row_folds": sum(1 for r in rows if r["runs_on"] == "x2" and ">" in r["why"]),
            "tile_rows": tile_rows, "rows": rows}


def _markdown(name, rep):
    on = rep["runs_on"]
    L = [f"# Where {name} runs on the chip", "",
         f"{rep['ops']} operations. Evidence: the model file's graph and quantization numbers; where an op CAN run, "
         "not a measurement of the chip.", "",
         "| Runs on | Ops | What it is |", "|---|---:|---|",
         f"| X2 crossbars | {on.get('x2', 0)} | the matrix ops ({rep['x2_ops_needing_row_folds']} need row folds) |",
         f"| eFPGA epilogue | {on.get('epilogue', 0)} | requant + the element-wise op right after a conv, as data |",
         f"| eFPGA existing block | {on.get('block', 0)} | max8 / add8_sat |",
         f"| data movement | {on.get('data', 0)} | reshape, concat, pad, slice ... (no arithmetic) |",
         f"| host computer | {on.get('host', 0)} | everything else |", ""]
    if rep["a2_jobs"]:
        L += ["## New eFPGA blocks that would take over host ops (A2's work list)", "",
              "| Block | Host ops it would take over | Does | Ports |", "|---|---:|---|---|"]
        L += [f"| {j['block']} | {j['ops_it_would_take_over']} | {j['does']} | {j['ports']} |" for j in rep["a2_jobs"]]
        L += ["", "A2 writes a block only from this list; it is kept only if the Yosys checks and the equivalence proof pass.", ""]
    else:
        L += ["No new eFPGA block would take over a host op.", ""]
    L += ["## Every op", "", "| # | Op | Runs on | Why |", "|---:|---|---|---|"]
    L += [f"| {r['op']} | {r['type']} | {r['runs_on']} | {r['why']} |" for r in rep["rows"]]
    return "\n".join(L) + "\n"


def _resolve(model):
    if Path(model).suffix == ".tflite":
        return Path(model), Path(model).stem
    from x2c.frontend.bmsemi_models import TEAM_TFLITE, team_tflite
    if model not in TEAM_TFLITE:
        raise SystemExit(f"{model}: give a .tflite path, or a team model with a .tflite file: {', '.join(TEAM_TFLITE)}")
    return team_tflite(model), model


def main(argv=None):
    ap = argparse.ArgumentParser(prog="x2c coverage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a team model name (yolo26n) or a fully INT8 .tflite path")
    ap.add_argument("--out", default=None, help="folder for the report (default reports/coverage/<model>)")
    a = ap.parse_args(argv)
    path, name = _resolve(a.model)
    if not path.is_file():
        raise SystemExit(f"model file not found: {path}")
    import x2c.frontend.sources as tflite_model
    from x2c.compiler.partition import load_hardware
    tile_rows = int(load_hardware().get("x2", {}).get("rows", 32))
    rep = {"model": name, "file": str(path), **analyse(tflite_model.load(str(path)), tile_rows)}
    out = Path(a.out or f"reports/coverage/{name}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(rep, indent=1))
    (out / "COVERAGE.md").write_text(_markdown(name, rep))
    on = rep["runs_on"]
    print(f"COVERAGE {name}: {rep['ops']} ops -> X2 {on.get('x2', 0)}, epilogue {on.get('epilogue', 0)}, "
          f"existing eFPGA blocks {on.get('block', 0)}, data movement {on.get('data', 0)}, host {on.get('host', 0)}")
    for j in rep["a2_jobs"]:
        print(f"  A2 job: {j['block']:14} would take over {j['ops_it_would_take_over']:3} host ops  ({j['ports']})")
    print(f"report: {out / 'COVERAGE.md'}")
    return 0
