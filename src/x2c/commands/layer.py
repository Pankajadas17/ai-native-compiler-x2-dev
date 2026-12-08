"""x2c layer: ONE layer of YOLO26n on the X2 crossbars, exactly as its mapping file says (G89; G90: a shortcut for
x2c mapped yolo26n --layers N --x2 bit).

    x2c layer                       # layer 1 on the team's bus.jpg: 2 crossbars (8 filters each)
    x2c layer --layer 5 --image my.jpg

Writes deploy/yolo26n/layers/layer<N>/: report.json, output_int8.npy, feature_maps.png, crossbar_cells.npz, input.png.
Any model with a mapping file, and any set of layers: x2c mapped. Evidence: x2c's X2 model and TFLite; NOT silicon.
"""
import argparse
import sys
from pathlib import Path

from x2c.commands import mapped as Mp

EVIDENCE = Mp.EVIDENCE


def run(layer=1, image=None, out=None, model="yolo26n", mapping=None):
    """One layer, bit-level X2 model, files saved. Returns (that layer's report, its folder)."""
    base = Path(out).parent.parent if out else None          # out = <base>/layers/layer<N>
    rep, root = Mp.run(model, str(layer), image, mapping, "bit", base, save=True)
    folder = root / "layers" / f"layer{layer}"
    if out and Path(out) != folder:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        folder.rename(out)
        folder = Path(out)
    import json
    return json.loads((folder / "report.json").read_text()), folder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="yolo26n", help="a team model name (yolo26n) or an INT8 .tflite file")
    ap.add_argument("--layer", type=int, default=1, help="layer number in the mapping file (1 = the first matrix layer)")
    ap.add_argument("--image", default=None, help="input picture (default: the team's bus.jpg)")
    ap.add_argument("--mapping", default=None, help="the mapping file (default: config/mappings/<model>.m)")
    ap.add_argument("--out", default=None, help="output folder (default deploy/<model>/layers/layer<N>)")
    a = ap.parse_args(argv)
    try:
        rep, out = run(a.layer, a.image, a.out, a.model, a.mapping)
    except ModuleNotFoundError as e:
        sys.exit(f"{e}: run it as  uv run --with ai-edge-litert==2.4.1 --with pillow x2c layer ...")
    s = rep["shape"]
    print(f"LAYER {rep['layer']} of {rep['model']} ({rep['name']}, model op {rep['model_op']}): {s['K']} filters, "
          f"{s['C']} channels, {s['R']}x{s['S']}, stride {s['stride']} | input {rep['input']}")
    for p in rep["per_pe"]:
        print(f"  PE {p['pe']}: filters {p['filters'][0]}-{p['filters'][1]} on crossbar(s) {p['crossbars']}, "
              f"rows used {p['rows_used']}, cells programmed {p['cells_nonzero']}"
              + (f", weak codes 14/15: {p['weak_cells_14_15']}" if p["weak_cells_14_15"] else ""))
    print(f"  {rep['positions']:,} positions through the X2 model in {rep['seconds']} s -> output "
          f"{tuple(rep['output_shape'])}, values {rep['output_range'][0]}..{rep['output_range'][1]}")
    print(f"{'EXACT' if rep['exact'] else 'NOT EXACT'}: {rep['differs_from_tflite']} of {rep['output_values']:,} values "
          f"differ from TFLite | {rep['pes']} PE(s) on {rep['crossbars']} crossbar(s) | {out} [{EVIDENCE}]")
    return 0 if rep["exact"] else 1
