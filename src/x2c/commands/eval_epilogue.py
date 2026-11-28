"""
The conv epilogue on the chip (requant + SiLU in the eFPGA), on a real model, bit-exact against TFLite.

    uv run --with ai-edge-litert x2c eval epilogue                 # YOLO26n, BMsemi's bus image (about 1 min)
    uv run --with ai-edge-litert x2c eval epilogue --tflite m.tflite --random 3

For every conv whose whole sum fits in one X2 tile (C/groups x R x S <= 32 rows; YOLO26n: 16 of 102), on TFLite's
own input tensor of that layer: the X2 sums of the whole layer are finished with the operator's arithmetic
(compiler/epilogue.py == hardware/operators/x2_epilogue.v, tested in simulation): add c, the add-and-shift requant,
then the layer's table, made from the model's own LOGISTIC and MUL when the conv is followed by SiLU. The result must
equal TFLite's tensor after the SiLU (or the conv's output) on every value.
Also counted: the host's read-back bytes for all convs (4 per INT32 sum and row fold) with and without the epilogue
(1 per finished value), and the load beats the epilogue adds (its table per layer, c / M / e per tile).
Free: no API key. Report: reports/epilogue/report.json
Evidence: TFLite reference kernels + the operator's arithmetic (its Verilog == the same arithmetic in Icarus); the
X2 sums are the exact INT32 sums the X2 path gives (x2c eval yolo-int8); NOT a chip build or the fabric (x2c build
--example x2_engine2_epi measures that), NOT silicon.
"""
import argparse
import json
import sys
import time

import numpy as np

from x2c import paths
from x2c.compiler import epilogue as EP
from x2c.verification import tflite_int8 as T

OUT = paths.ROOT / "reports" / "epilogue"
CONVS = ("CONV_2D", "DEPTHWISE_CONV_2D")
BEATS_PER_WRITE = 2                       # x2_engine2_epi.v: a load is one low and one high command beat


def silu_after(g, op):
    """(LOGISTIC, MUL) if the conv's output goes into x * sigmoid(x), else (None, None)."""
    cons = g.consumers().get(op.outputs[0], [])
    lg = next((c for c in cons if c.type == "LOGISTIC"), None)
    if lg is None:
        return None, None
    mul = next((c for c in cons if c.type == "MUL" and lg.outputs[0] in c.inputs and op.outputs[0] in c.inputs), None)
    return (lg, mul) if mul is not None else (None, None)


def check(g, it, hw, say=print):
    """Every conv of graph g on the interpreter `it` (TFLite's tensors): rows + totals."""
    from x2c.compiler import chip_x2
    rows, before, after, loads = [], 0, 0, 0
    for op in g.ops:
        if op.type not in CONVS:
            continue
        L = T.conv_layer(g, op, it.get_tensor(op.inputs[0])[0], compute=False)
        a = L["attrs"]
        _, taps, _ = chip_x2.layer_shape(a)
        values = int(np.prod(L["out_shape"]))
        folds = -(-taps // hw["x2"]["rows"])
        before += 4 * values * folds
        ok, why = EP.fits(L, hw["x2"]["rows"])
        lg, mul = silu_after(g, op)
        row = {"op": op.index, "type": op.type, "inputs_per_output": taps, "values": values, "silu": lg is not None}
        if not ok:
            after += 4 * values * folds
            rows.append({**row, "on_chip": False, "why": why})
            continue
        L = T.conv_layer(g, op, it.get_tensor(op.inputs[0])[0])
        sums = L["acc"] - T.offset_correction(L)
        r = L["requant"]
        tab = EP.table(g, lg, mul, conv_out=op.outputs[0]) if lg is not None else EP.table(lo=r["lo"], hi=r["hi"])
        got = EP.apply(sums, EP.params(L, tab)).reshape(L["out_shape"])
        want = np.asarray(it.get_tensor((mul if mul is not None else op).outputs[0]))[0]
        bad = int((got != want).sum())
        tiles = chip_x2.layer_tiles({k: a[k] for k in ("K", "C", "R", "S", "groups")}, hw)
        load = BEATS_PER_WRITE * (256 + 1 + tiles * 16 * 9)                     # table + zo, then c/M (4+4) + e per acc
        after += values
        loads += load
        rows.append({**row, "on_chip": True, "mismatches": bad, "exact": bad == 0, "tiles": tiles, "load_beats": load,
                     "e_range": [min(-s for s in r["shift"]), max(-s for s in r["shift"])]})
        say(f"  op {op.index:4d} {op.type:18s} {taps:3d} inputs  {'SiLU ' if lg is not None else 'plain'}"
            f"  {values:>9,d} values  {'exact' if bad == 0 else f'{bad} WRONG'}")
    on = [r for r in rows if r["on_chip"]]
    tot = sum(r["values"] for r in rows)
    return {"convs": len(rows), "on_chip": len(on), "on_chip_with_silu": sum(r["silu"] for r in on),
            "exact_layers": sum(r["exact"] for r in on), "ok": bool(on) and all(r["exact"] for r in on),
            "values_compared": sum(r["values"] for r in on),
            "share_of_conv_values": round(100 * sum(r["values"] for r in on) / max(tot, 1), 1),
            "readback_bytes": {"without": before, "with_epilogue": after,
                               "saved_percent": round(100 * (before - after) / max(before, 1), 1)},
            "load_beats": loads, "rows": rows}


def main(argv=None):
    from x2c.commands.eval_yolo_int8 import YOLO_DIR
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tflite", default=str(YOLO_DIR / "yolo26n_full_integer_quant.tflite"))
    ap.add_argument("--image-dir", default=str(YOLO_DIR), help="folder with bus_R/G/B_channel_640x640.txt")
    ap.add_argument("--random", type=int, metavar="SEED", help="a random INT8 input instead of the bus image")
    a = ap.parse_args(argv)
    from pathlib import Path
    from x2c.compiler.partition import load_hardware
    from x2c.inputs import tflite_model
    if not Path(a.tflite).is_file():
        sys.exit(f"missing {a.tflite}")
    files = [Path(a.image_dir) / f"bus_{c}_channel_640x640.txt" for c in "RGB"]
    it = T.interpreter(a.tflite)
    if a.random is None and all(f.is_file() for f in files):
        from x2c.verification.tflite_conv import read_image
        x, source = T.model_input(it, image=read_image(*files)), "BMsemi's bus image (640 x 640)"
    else:
        x, source = T.model_input(it, seed=a.random or 0), f"random INT8, seed {a.random or 0}"
    print(f"the conv epilogue on the chip: {Path(a.tflite).name}, input: {source}")
    t0 = time.time()
    r = check(tflite_model.load(a.tflite), T.run_model(it, x), load_hardware(), say=lambda s: print(s, flush=True))
    r.update(input=source, seconds=round(time.time() - t0, 1),
             evidence_level="TFLite reference kernels + the operator's arithmetic (== its Verilog in Icarus); NOT a chip "
                            "build or the configured fabric, NOT silicon")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "report.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    b = r["readback_bytes"]
    print(f"  on the chip: {r['on_chip']}/{r['convs']} convs ({r['on_chip_with_silu']} with SiLU), "
          f"{r['share_of_conv_values']} % of the conv output values; exact {r['exact_layers']}/{r['on_chip']} layers "
          f"({r['values_compared']:,d} values)")
    print(f"  read-back per image: {b['without'] / 1e6:.1f} MB -> {b['with_epilogue'] / 1e6:.1f} MB "
          f"(-{b['saved_percent']} %), plus {r['load_beats']:,d} load beats")
    print(f"{'EPILOGUE PASS' if r['ok'] else 'EPILOGUE FAIL'}  ->  {OUT / 'report.json'}")
    return 0 if r["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
