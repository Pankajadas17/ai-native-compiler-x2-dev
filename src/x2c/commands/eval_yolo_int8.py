"""
YOLO26n FULLY INT8: every convolution on the X2 path, bit-exact against TFLite.   x2c eval yolo-int8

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
    print(f"YOLO INT8 CONVS {'EXACT' if r['ok'] else 'NOT EXACT'}   [{r['evidence_level']}]   {r['seconds']} s")
    print(f"report: {(OUT / 'report.json').relative_to(paths.ROOT).as_posix()}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
