"""
YOLO26n FULLY INT8: every convolution on the X2 path and the whole model, bit-exact against TFLite.

    uv run --with ai-edge-litert x2c eval yolo-int8                 # all 102 convs, BMsemi's bus image (about 1 min)
    uv run --with ai-edge-litert x2c eval yolo-int8 --rtl 6         # Ubuntu: also replay 6 layers' bytes on the engine RTL
    uv run --with ai-edge-litert x2c eval yolo-int8 --random 3      # a random INT8 input instead of the image

Model: BMsemi's yolo26n_full_integer_quant.tflite (weights AND activations INT8, per-tensor activation scales), read
in place, read-only. The model runs once in the TFLite interpreter (reference kernels, every tensor kept). Then for each
of its 96 CONV_2D and 6 DEPTHWISE_CONV_2D layers, on the interpreter's own input tensor of that layer:
  formula   TFLite's integer conv + requantization (verification/tflite_int8.py) over the whole layer == TFLite's output
  x2 4bit   the X2 path, 4-bit cells (the project's setting) == the same INT32 accumulators, at --samples positions
  x2 1bit   the exact chip bytes (x2c package's format, 1-bit cells) on the engine model == the same accumulators
  --rtl N   the 1-bit bytes of the N smallest layers also replayed on hardware/designs/x2_engine2.v + the chip repo's X2
Then the WHOLE model (verification/tflite_exec.py: all 440 ops, the non-conv ops written as TFLite's reference kernels):
  ops       each op on the interpreter's own inputs == its output (SOFTMAX, float32 in TFLite: +-1 allowed only where
            our value is within 1e-4 of x.5, a rounding edge; measured 2 of 7,680,000 values)
  anchored  the model from the input with our own tensors, SOFTMAX values from TFLite: every other op must be exact
  chain-x2  the anchored chain with the --chain-x2 N smallest conv layers computed WHOLE by the 1-bit chip bytes
  free      everything ours, SOFTMAX too: how many of the 300 x 6 output values differ, and are the detections the same
TFLite's optimized and XNNPACK kernels round a few outputs differently from its reference kernels (by 1); the
reference kernels are the target. Free: no API key. Report: reports/yolo_int8/report.json
Evidence: TFLite reference kernels + Python X2 models (+ engine RTL with --rtl); NOT the configured fabric, NOT silicon.
"""
import argparse
import json
import sys
import time

import numpy as np

from x2c import paths
from x2c.verification import tflite_int8 as T

YOLO_DIR = paths.ROOT / "BMsemi_Model" / "projects" / "3_example_models" / "Yolo26_INT8_mac"
OUT = paths.ROOT / "reports" / "yolo_int8"


def rtl_replay(path, rows, n, x, seed, say):
    """Replay the 1-bit bytes of the n layers with the fewest tiles on the engine RTL: reads == the engine model."""
    import copy
    from x2c.compiler import chip_program as cp
    from x2c.compiler import x2_pack as xp
    from x2c.compiler.partition import load_hardware
    from x2c.commands.package import Replay, engine_x2_config
    from x2c.inputs import tflite_model
    g = tflite_model.load(path)
    it = T.run_model(T.interpreter(path), x)
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 1
    cfg = engine_x2_config()
    (OUT / "sim").mkdir(parents=True, exist_ok=True)
    sim = Replay(OUT / "sim", cfg)
    ops = {op.index: op for op in g.ops}
    out = []
    for r in sorted(rows, key=lambda r: r["x2_1bit"]["tiles"])[:n]:
        op = ops[r["op"]]
        L = T.conv_layer(g, op, it.get_tensor(op.inputs[0])[0])
        pkg = xp.pack_layer("layer", {k: L["attrs"][k] for k in ("K", "C", "R", "S", "groups")}, L["w"], hw)
        P = L["u"][np.sort(np.random.default_rng(seed).choice(L["u"].shape[0], size=2, replace=False))]
        prog = cp.layer_program(pkg, P)
        vals, cycles, bad = sim.run(f"op{op.index}", prog.ops)
        ok = bad is None and vals == cp.execute(prog.ops, hw, cfg) and np.array_equal(cp.rebuild(pkg, P, prog, vals), _sums(L, P))
        r["rtl"] = {"exact": bool(ok), "cycles": cycles, "tiles": pkg.tiles}
        out.append(r["rtl"])
        say(f"  rtl op {op.index:3d}: {pkg.tiles} tiles, {cycles} cycles, {'exact' if ok else 'WRONG'}")
    return out


def chain(path, x, n_x2, say):
    """The whole model on our own code:
      ops       each op on TFLite's own inputs: exact, or (SOFTMAX, float in TFLite) +-1 only at rounding edges
      anchored  chained from the input with our tensors, SOFTMAX outputs taken from TFLite: every other op exact
      x2        the anchored chain with n_x2 conv layers computed WHOLE by the 1-bit chip bytes
      free      chained with our own SOFTMAX too: how close the final 300 boxes are"""
    from collections import Counter
    from x2c.compiler.partition import load_hardware
    from x2c.inputs import tflite_model
    from x2c.verification import tflite_exec as E
    g = tflite_model.load(path)
    it = T.run_model(T.interpreter(path), x)
    o = g.outputs[0]
    rows = E.check_ops(g, it, evidence_dir=OUT / "mismatch")
    exact = [r for r in rows if not r.get("error") and not r["mismatches"]]
    edges = [r for r in rows if r.get("rounding_edges_only")]
    wrong = [r for r in rows if r not in exact and r not in edges]
    say(f"  op by op on TFLite's own inputs: {len(exact)}/{len(rows)} ops exact"
        + (f", {len(edges)} SOFTMAX with {sum(r['mismatches'] for r in edges)} of {sum(r['values'] for r in edges)} "
           f"values +-1 at float rounding edges" if edges else "")
        + (f"; WRONG: {wrong[:2]} (inputs saved in {(OUT / 'mismatch').relative_to(paths.ROOT).as_posix()}/)" if wrong else ""))
    _, arows, _ = E.run(g, x, it, anchor=E.FLOAT_OPS)
    anch_ok = not any(r["mismatches"] for r in arows)
    say(f"  chained from the input, SOFTMAX values from TFLite: {sum(not r['mismatches'] for r in arows)}/{len(arows)} "
        f"ops exact -> {'every other op proven end to end' if anch_ok else 'NOT exact'}")
    convs = sorted((op for op in g.ops if op.type in T.CONV_OPS), key=lambda op: E.x2_cost(g, op))
    x2_ops = [op.index for op in convs[:n_x2]]
    x2_ok = None
    if x2_ops:
        _, xrows, _ = E.run(g, x, it, x2_ops=x2_ops, x2=(1, load_hardware()), anchor=E.FLOAT_OPS)
        x2_ok = not any(r["mismatches"] for r in xrows)
        say(f"  ... the same with {len(x2_ops)} whole conv layers from the 1-bit chip bytes: "
            f"{'every tensor EQUAL' if x2_ok else 'DIFFERENT'}")
    fout, frows, _ = E.run(g, x, it)
    ours, theirs = fout[o][0].astype(np.int64), it.get_tensor(o)[0].astype(np.int64)
    s_, z_ = g.tensors[o].scale[0], g.tensors[o].zero_point[0]
    det = lambda y: sorted(tuple(int(v) for v in r) for r in y if r[4] > z_)      # boxes with a score above 0
    same_det = det(ours) == det(theirs)
    say(f"  fully our own (our SOFTMAX too): {int((ours != theirs).sum())}/{ours.size} output values differ, "
        f"max {int(np.abs(ours - theirs).max())} step(s); detections with a score > 0: "
        f"{'the SAME' if same_det else 'different'} ({len(det(theirs))} in TFLite)")
    y = (theirs - z_) * s_
    top = [[round(float(v), 3) for v in row] for row in y[np.argsort(-y[:, 4], kind="stable")[:5]]]
    say(f"  TFLite's output: 300 x (x1, y1, x2, y2, score, class) on ONE scale {s_:.4f}; top 5 by score: {top}")
    split = {"x2": {"ops": len(convs), "types": dict(Counter(op.type for op in convs))},
             "host": {"ops": len(g.ops) - len(convs),
                      "types": dict(Counter(op.type for op in g.ops if op.type not in T.CONV_OPS))}}
    return {"ops": len(rows), "ops_exact": len(exact), "softmax_rounding_edges": edges, "ops_wrong": wrong[:5],
            "anchored_chain_exact": anch_ok, "x2_whole_layers": x2_ops, "x2_chain_equal": x2_ok,
            "free_chain": {"output_values_different": int((ours != theirs).sum()), "output_values": int(ours.size),
                           "max_steps": int(np.abs(ours - theirs).max()), "same_detections": same_det,
                           "detections": len(det(theirs))},
            "top5": top, "output_scale": s_, "split": split,
            "ok": not wrong and anch_ok and x2_ok is not False}


def _sums(L, P):
    """sum(u * w) per output for the patches P (positions, groups, taps): NumPy."""
    a = L["attrs"]
    Kg = a["K"] // a["groups"]
    wf = L["w"].reshape(a["K"], -1)
    return np.concatenate([P[:, gi] @ wf[gi * Kg:(gi + 1) * Kg].T for gi in range(a["groups"])], axis=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tflite", default=str(YOLO_DIR / "yolo26n_full_integer_quant.tflite"))
    ap.add_argument("--image-dir", default=str(YOLO_DIR), help="folder with bus_R/G/B_channel_640x640.txt")
    ap.add_argument("--random", type=int, metavar="SEED", help="a random INT8 input instead of the bus image")
    ap.add_argument("--samples", type=int, default=4, help="output positions per layer run on the X2 paths")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rtl", type=int, default=0, metavar="N", help="replay N layers' 1-bit bytes on the engine RTL")
    ap.add_argument("--no-chain", action="store_true", help="only the conv layers, not the whole model")
    ap.add_argument("--chain-x2", type=int, default=4, metavar="N",
                    help="in the whole-model run, N conv layers computed whole by the 1-bit chip bytes (default 4)")
    a = ap.parse_args(argv)
    from pathlib import Path
    if not Path(a.tflite).is_file():
        sys.exit(f"missing {a.tflite} (BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac)")
    files = [Path(a.image_dir) / f"bus_{c}_channel_640x640.txt" for c in "RGB"]
    it = T.interpreter(a.tflite)
    if a.random is None and all(f.is_file() for f in files):
        from x2c.verification.tflite_conv import read_image
        x, source = T.model_input(it, image=read_image(*files)), "BMsemi's bus image (640 x 640)"
    else:
        x, source = T.model_input(it, seed=a.random or 0), f"random INT8, seed {a.random or 0}"
    print(f"YOLO26n fully INT8 on the X2: {Path(a.tflite).name}, input: {source}")
    t0 = time.time()
    r = T.check(a.tflite, x, samples=a.samples, seed=a.seed, say=lambda s: print(s, flush=True))
    if a.rtl:
        r["rtl"] = rtl_replay(a.tflite, r["rows"], a.rtl, x, a.seed, lambda s: print(s, flush=True))
        r["ok"] = r["ok"] and all(x["exact"] for x in r["rtl"])
    if not a.no_chain:
        r["chain"] = chain(a.tflite, x, a.chain_x2, lambda s: print(s, flush=True))
        r["ok"] = r["ok"] and r["chain"]["ok"]
    r.update(input=source, seconds=round(time.time() - t0, 1),
             evidence_level="TFLite reference kernels + Python X2 models (4-bit ASSUMED cell rule; 1-bit = the chip bytes"
                            + (" + engine RTL replay" if a.rtl else "") + "); NOT the configured fabric, NOT silicon")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
    print(f"  formula == TFLite: {r['formula_exact_layers']}/{r['convs']} layers ({r['outputs_compared']} INT8 outputs)")
    print("  " + ", ".join(f"X2 {k}: {v}/{r['convs']} layers exact" for k, v in r["x2_exact_layers"].items())
          + f" ({a.samples} positions each)")
    if a.rtl:
        print(f"  engine RTL: {sum(x['exact'] for x in r['rtl'])}/{len(r['rtl'])} layers exact")
    if "chain" in r:
        c, f = r["chain"], r["chain"]["free_chain"]
        print(f"  whole model: {c['ops_exact']}/{c['ops']} ops exact"
              + (f" + {len(c['softmax_rounding_edges'])} SOFTMAX rounding-edge only" if c["softmax_rounding_edges"] else "")
              + f"; chained (SOFTMAX anchored) {'EXACT' if c['anchored_chain_exact'] else 'NOT exact'}"
              + (f", with {len(c['x2_whole_layers'])} whole layers from the chip bytes {'EXACT' if c['x2_chain_equal'] else 'NOT exact'}"
                 if c["x2_whole_layers"] else "")
              + f"; fully our own: detections {'the same' if f['same_detections'] else 'differ'}"
              + f" | X2: {c['split']['x2']['ops']} ops, host: {c['split']['host']['ops']} ops")
    print(f"YOLO INT8 {'MODEL' if 'chain' in r else 'CONVS'} {'EXACT' if r['ok'] else 'NOT EXACT'}   [{r['evidence_level']}]   {r['seconds']} s")
    print(f"report: {(OUT / 'report.json').relative_to(paths.ROOT).as_posix()}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
