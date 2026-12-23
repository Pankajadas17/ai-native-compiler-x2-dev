"""x2c coverage: where every operation of an INT8 .tflite model runs on the BM Labs chip (G98, corrected in G102).

    x2c coverage yolo26n                    # a team model (in the BMsemi_Model clone)
    x2c coverage path/to/model.tflite       # any fully INT8 .tflite

Where each op runs with the engine x2c deploys (x2_engine2: the two X2 blocks and their accumulators, nothing else):
  x2      the matrix ops (CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, TRANSPOSE_CONV): the crossbars give the sums
  host    everything else, on the host computer: adding the parts of a split sum, requantization, SiLU, ADD, pooling, ...
  data    also on the host: ops that only move or re-label data (reshape, concat, pad, slice, ...)
What could move from the host to the eFPGA, and whether it would help:
  epilogue   an OPTIONAL engine (x2_engine2_epi1, hardware/rtl/x2_epilogue.v) can finish a conv on the chip: requantization
             and the element-wise op right after it. Only where ONE tile holds the whole sum (inputs per output <= the
             crossbar's rows). A split sum exists only on the host, so nothing after it can run on the chip.
  blocks     any other op has its inputs on the host (the chip's RAM is far smaller than a feature map), so a block for it
             must first receive every input byte and send every result back. The report gives the time for those bytes
             alone, at one byte per clock (the engine's bus at its best): a block is worth building only if that is less
             than the host needs for the op itself.
No model calls, free. Report: reports/coverage/<model>/coverage.json and COVERAGE.md.
Evidence: the model file's graph and quantization numbers, and measured facts of the engine; NOT a run on the chip.
"""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

X2_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED", "TRANSPOSE_CONV")
EPILOGUE_OPS = ("CONV_2D", "DEPTHWISE_CONV_2D")       # what x2c eval epilogue proves exact (FULLY_CONNECTED rounds differently)
TABLE_OPS = ("LOGISTIC", "TANH", "RELU", "RELU6", "RELU_N1_TO_1", "LEAKY_RELU", "HARD_SWISH", "ELU")
DATA_MOVE = ("RESHAPE", "TRANSPOSE", "CONCATENATION", "STRIDED_SLICE", "PAD", "SLICE", "SPLIT", "SPLIT_V", "PACK",
             "UNPACK", "SQUEEZE", "EXPAND_DIMS", "TILE", "GATHER", "GATHER_ND", "SHAPE", "CAST", "DEPTH_TO_SPACE",
             "SPACE_TO_DEPTH", "MIRROR_PAD", "RESIZE_NEAREST_NEIGHBOR")
MAX_OPS = ("MAX_POOL_2D", "MAXIMUM", "REDUCE_MAX")
EPILOGUE_ENGINE = "x2_engine2_epi1"
# eFPGA blocks for ops outside the epilogue: name -> (what it does, already written, most clocks per value or None)
BLOCKS = {
    "max8": ("y = max(a, b): a tree of them for a window or a reduction", True, None),
    "add8_sat": ("y = sat8(a + b): an ADD whose inputs and output share one scale and zero point", True, None),
    "add8_rescale": ("TFLite's quantized ADD / SUB with different input scales", True, 90),
    "mul8_rescale": ("TFLite's quantized MUL", False, None),
    "table8": ("any one-input INT8 element-wise op as a 256-byte table", False, None),
    "min8": ("y = min(a, b)", False, None),
    "avgpool8": ("AVERAGE_POOL_2D / MEAN", False, None),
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


def _size(g, i):
    n = 1
    for d in g.tensors[i].shape:
        n *= int(d)
    return n


def _rows(g, op):
    """Crossbar rows one output of this X2 op needs (= the length of its dot product)."""
    w = g.tensors[op.inputs[1]].shape
    if op.type == "DEPTHWISE_CONV_2D":
        return int(w[1] * w[2])
    if op.type == "FULLY_CONNECTED":
        return int(w[-1])
    return int(w[1] * w[2] * w[3])


def _left_shift(g, op):
    """Does a channel's requant multiplier exceed 1? The epilogue shifts right only (compiler/program.py fits)."""
    from x2c.verification.tflite import quantize_multiplier
    x, w, y = (g.tensors[i] for i in (op.inputs[0], op.inputs[1], op.outputs[0]))
    if any(t.scale is None or len(t.scale) == 0 for t in (x, w, y)):
        return True                                   # not a fully quantized op: the epilogue cannot compute it
    return any(quantize_multiplier(float(x.scale[0]) * float(s) / float(y.scale[0]))[1] > 0 for s in w.scale)


def _consumers(g):
    cons = defaultdict(list)
    for op in g.ops:
        for i in op.inputs:
            if i is not None and i >= 0:
                cons[i].append(op)
    return cons


def _follows(g, cons, op):
    """The element-wise op right after a conv, when nothing else uses the conv's output: ("SiLU", [LOGISTIC, MUL]) or
    ("RELU", [op]) or None."""
    out = op.outputs[0]
    use = cons.get(out, [])
    if len(use) == 2:                                 # SiLU: LOGISTIC(x) and MUL(x, LOGISTIC(x))
        lg = next((u for u in use if u.type == "LOGISTIC" and list(u.inputs[:1]) == [out]), None)
        mu = next((u for u in use if u.type == "MUL"), None)
        if lg and mu and set(mu.inputs) == {out, lg.outputs[0]} and len(cons.get(lg.outputs[0], [])) == 1:
            return "SiLU", [lg, mu]
    elif len(use) == 1 and use[0].type in TABLE_OPS and list(use[0].inputs[:1]) == [out]:
        return use[0].type, [use[0]]
    return None


def _block_for(g, op):
    """The eFPGA block that computes this int8 op, or None."""
    t = op.type
    if g.tensors[op.outputs[0]].dtype not in INT8 or _q(g, op.outputs[0]) is None:
        return None
    if t in MAX_OPS:
        return "max8"
    if t == "ADD" and len({_q(g, i) for i in list(op.inputs[:2]) + [op.outputs[0]]}) == 1:
        return "add8_sat"
    if t == "QUANTIZE":                               # int8 -> int8 with a new scale is one table; from float it is not
        return "table8" if g.tensors[op.inputs[0]].dtype in INT8 else None
    return ("add8_rescale" if t in ("ADD", "SUB") else "mul8_rescale" if t == "MUL" else "table8" if t in TABLE_OPS else
            "min8" if t == "MINIMUM" else "avgpool8" if t in ("AVERAGE_POOL_2D", "MEAN") else None)


def analyse(g, tile_rows=32, clock_mhz=14.0):
    cons = _consumers(g)
    place, why, could, blocks = {}, {}, {}, defaultdict(lambda: {"ops": 0, "values": 0, "bytes": 0})
    for op in g.ops:                                  # 1. the X2 ops, and whether the epilogue engine could finish them
        if op.type not in X2_OPS:
            continue
        rows, tiles = _rows(g, op), -(-_rows(g, op) // tile_rows)
        place[op.index] = "x2"
        why[op.index] = (f"{rows} rows per output: one tile holds the whole sum" if tiles == 1 else
                         f"{rows} rows per output > {tile_rows}: the sum is split over {tiles} tiles, the host adds the parts")
        fits = tiles == 1 and op.type in EPILOGUE_OPS and not _left_shift(g, op)
        if fits:
            could[op.index] = "epilogue"              # its requantization (and a built-in activation) on the chip
        after = _follows(g, cons, op)
        for u in (after[1] if after else []):
            place[u.index] = "host"
            if fits:
                could[u.index] = "epilogue"
                why[u.index] = f"{after[0]} after op {op.index}: the optional epilogue engine could do it as a table"
            else:
                why[u.index] = f"{after[0]} after op {op.index}, whose finished value exists only on the host"
    for op in g.ops:                                  # 2. everything else
        if op.index in place:
            continue
        b = _block_for(g, op)
        if op.type in DATA_MOVE:
            place[op.index], why[op.index] = "data", "moves or re-labels data, computes nothing"
            continue
        place[op.index] = "host"
        if b is None:
            kind = str(g.tensors[op.outputs[0]].dtype)
            index = op.type in ("ADD", "SUB", "MUL", "MINIMUM", "MAXIMUM") + MAX_OPS
            why[op.index] = "stays on the host: " + (
                HOST_ONLY[op.type] if op.type in HOST_ONLY else "it works on float values" if kind.startswith("float") else
                f"{kind} index arithmetic, not int8 data" if index else "no eFPGA block for this op")
            continue
        could[op.index], n = b, _size(g, op.outputs[0])
        moved = n + sum(_size(g, i) for i in op.inputs if i is not None and i >= 0
                        and g.tensors[i].dtype in INT8 and not g.tensors[i].constant)
        blocks[b]["ops"] += 1
        blocks[b]["values"] += n
        blocks[b]["bytes"] += moved
        why[op.index] = f"its inputs are on the host; a block ({b}) would have to receive and return {moved:,} bytes"
    rows = [{"op": op.index, "type": op.type, "runs_on": place[op.index], "could": could.get(op.index), "why": why[op.index]}
            for op in g.ops]
    cand = []
    for b, v in sorted(blocks.items(), key=lambda kv: -kv[1]["bytes"]):
        does, written, clocks = BLOCKS[b]
        cand.append({"block": b, "written": written, **v, "does": does,
                     "seconds_to_move_the_bytes": round(v["bytes"] / (clock_mhz * 1e6), 3),
                     "seconds_to_compute": round(v["values"] * clocks / (clock_mhz * 1e6), 1) if clocks else None})
    on = Counter(r["runs_on"] for r in rows)
    epi = [r for r in rows if r["could"] == "epilogue"]
    return {"ops": len(rows), "engine": "x2_engine2", "runs_on": {k: on.get(k, 0) for k in ("x2", "host", "data")},
            "x2_ops_with_a_split_sum": sum(1 for r in rows if r["runs_on"] == "x2" and "is split" in r["why"]),
            "epilogue_engine": {"design": EPILOGUE_ENGINE, "convs_it_could_finish": sum(r["runs_on"] == "x2" for r in epi),
                                "host_ops_it_could_take": sum(r["runs_on"] == "host" for r in epi)},
            "blocks": cand, "host_op_types": dict(Counter(r["type"] for r in rows if r["runs_on"] == "host")),
            "tile_rows": tile_rows, "clock_mhz": clock_mhz, "rows": rows}


def _markdown(name, rep):
    on, epi = rep["runs_on"], rep["epilogue_engine"]
    L = [f"# Where {name} runs", "",
         f"{rep['ops']} operations, with the engine x2c deploys (`{rep['engine']}`). Evidence: the model file's graph and "
         "numbers, and measured facts of the engine; not a run on the chip.", "",
         "| Runs on | Ops | What it is |", "|---|---:|---|",
         f"| X2 crossbars | {on['x2']} | the matrix ops: the crossbars give the sums |",
         f"| host computer | {on['host']} | everything that computes after that: requantization, activations, ADD, pooling, ... |",
         f"| host computer, data only | {on['data']} | reshape, concat, pad, slice, ...: no arithmetic |", "",
         "## What the optional epilogue engine could take", "",
         f"`{epi['design']}` can finish a conv on the chip only when one tile holds the whole sum. Here: "
         f"**{epi['convs_it_could_finish']} of {on['x2']}** matrix ops, and **{epi['host_ops_it_could_take']}** host ops right after them. "
         f"{rep['x2_ops_with_a_split_sum']} matrix ops have a split sum: the host adds the parts, so what follows stays there. "
         "x2c does not deploy this engine; `x2c eval epilogue` measures how many bytes it would save.", ""]
    if rep["blocks"]:
        L += ["## Other host ops: would an eFPGA block help?", "",
              "Their inputs are on the host. A block must receive every input byte and return every result, so the time for "
              f"the bytes alone (one per clock at {rep['clock_mhz']:g} MHz, the bus at its best) is a floor. A block helps "
              "only if that is less than the host needs for the op.", "",
              "| Block | Written | Host ops | Values | Bytes to move | At least | Computing (at most) |", "|---|:-:|---:|---:|---:|---:|---:|"]
        L += [f"| {b['block']} | {'yes' if b['written'] else 'no'} | {b['ops']} | {b['values']:,} | {b['bytes']:,} | "
              f"{b['seconds_to_move_the_bytes']:g} s | {'%g s' % b['seconds_to_compute'] if b['seconds_to_compute'] else '-'} |"
              for b in rep["blocks"]]
        L += [""]
    L += ["## Every op", "", "| # | Op | Runs on | Could move to | Why |", "|---:|---|---|---|---|"]
    L += [f"| {r['op']} | {r['type']} | {r['runs_on']} | {r['could'] or '-'} | {r['why']} |" for r in rep["rows"]]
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
    from x2c.chip import x2 as x2_facts
    tile_rows = int(load_hardware().get("x2", {}).get("rows", 32))
    rep = {"model": name, "file": str(path),
           **analyse(tflite_model.load(str(path)), tile_rows, float(x2_facts.value("clock_mhz")))}
    out = Path(a.out or f"reports/coverage/{name}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(rep, indent=1))
    (out / "COVERAGE.md").write_text(_markdown(name, rep))
    on, epi = rep["runs_on"], rep["epilogue_engine"]
    print(f"COVERAGE {name}: {rep['ops']} ops -> X2 crossbars {on['x2']}, host {on['host']}, host (data only) {on['data']}"
          f"   [engine {rep['engine']}]")
    print(f"  optional epilogue engine ({epi['design']}, not deployed): could finish {epi['convs_it_could_finish']} of "
          f"{on['x2']} matrix ops and take {epi['host_ops_it_could_take']} host ops; {rep['x2_ops_with_a_split_sum']} matrix ops "
          "have a split sum, finished on the host")
    for b in rep["blocks"]:
        took = f", computing at most {b['seconds_to_compute']:g} s" if b["seconds_to_compute"] else ""
        print(f"  {b['block']:13} {b['ops']:3} host ops, {b['values']:>9,} values: moving the bytes alone takes at least "
              f"{b['seconds_to_move_the_bytes']:g} s{took}")
    if rep["blocks"]:
        print("  (these inputs are on the host: a block helps only if that is less than the host needs for the op itself)")
    print(f"report: {out / 'COVERAGE.md'}")
    return 0
