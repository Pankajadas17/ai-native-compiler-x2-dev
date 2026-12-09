"""x2c compare: check a layer run on the X2 crossbars against a reference's float embedding values (G91).

The team maps models in its own tools and saves, per mapped layer, the layer's output in float after its activation
("embedding values": a CSV with columns y, x, c0, c1, ... or an .npy of shape (H, W, K)). This command runs the same
layer the way x2c does (the model's own mapping file, X2 crossbar model, exact against TFLite in INT8), turns the INT8
result into float (the layer's scale and zero point) and applies the same activation (SiLU when the model follows the
layer with LOGISTIC and MUL), then compares value by value:

    x2c compare yolo26n --embedding yolo26n_layer0_embedding_values.csv
    x2c compare yolo26n --embedding emb.csv --layer 1 --resize letterbox --image bus.jpg

Only the reference's file is read; the mapping file is used as it is. Differences of about one INT8 step are expected:
the reference keeps decimals that INT8 rounds. The input must be prepared the same way as the reference's (--resize:
stretch = resize to the model's size, as the team's layer-0 script does; letterbox = YOLO grey bars).
Writes deploy/<model>/compare/layer<N>.json. Evidence: x2c's X2 model and TFLite; NOT silicon.
"""
import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

from x2c import paths

TEAM_IMAGE = "projects/3_example_models/Yolo26_INT8_mac/bus.jpg"   # the picture the team's layer-0 script used
MATCH_CORR = 0.999          # correlation needed to call it a match
MATCH_STEPS = 1.5           # and the largest difference within this many INT8 steps of the layer's output


def load_embedding(path):
    """CSV (y, x, c0..) or .npy (H, W, K) -> float array (H, W, K)."""
    path = Path(path)
    if path.suffix == ".npy":
        e = np.load(path)
        return e[0] if e.ndim == 4 else e
    with open(path, encoding="utf-8") as f:
        head = f.readline().strip().lower().split(",")
    if head[:2] != ["y", "x"]:
        raise SystemExit(f"{path.name}: expected a header 'y,x,c0,c1,...' (or give an .npy of shape H x W x K)")
    a = np.loadtxt(path, delimiter=",", skiprows=1, dtype=np.float64, ndmin=2)
    ys, xs = a[:, 0].astype(int), a[:, 1].astype(int)
    e = np.zeros((ys.max() + 1, xs.max() + 1, a.shape[1] - 2))
    e[ys, xs] = a[:, 2:]
    return e


def prepare_input(img, shape, resize):
    """RGB uint8 picture -> (INT8 model input, the picture used). stretch: OpenCV bilinear, as the team's script
    (Pillow's bilinear resize gives visibly different pixels); letterbox: YOLO grey bars."""
    from x2c import media
    _, H, W, C = shape
    if resize == "letterbox":
        boxed, _ = media.letterbox(img, H)
        return media.yolo_input(boxed), boxed, "letterbox (Pillow)"
    try:
        import cv2
    except ImportError:
        raise SystemExit("--resize stretch needs OpenCV, as the reference used: run it as  uv run --with ai-edge-litert==2.4.1 "
                         "--with pillow --with opencv-python-headless x2c compare ...")
    im, how = cv2.resize(img, (W, H), interpolation=cv2.INTER_LINEAR), "stretch (OpenCV bilinear)"
    return (im.astype(np.int16) - 128).astype(np.int8)[None], im, how


def activation_after(g, op):
    """What the model applies to the layer's output: 'silu' (LOGISTIC + MUL), a fused one (already in the INT8
    output) or 'none'."""
    fused = (op.options or {}).get("activation")
    if fused not in (None, "NONE"):
        return f"fused {fused}"
    out = op.outputs[0]
    cons = g.consumers().get(out, [])
    sig = [c for c in cons if c.type == "LOGISTIC"]
    for s in sig:
        if any(c.type == "MUL" and set(c.inputs) >= {out, s.outputs[0]} for c in cons):
            return "silu"
    return "none"


def to_float(g, op, y, act):
    t = g.tensors[op.outputs[0]]
    s, z = float(t.scale[0]), int(t.zero_point[0])
    v = (y.astype(np.float64) - z) * s
    if act == "silu":
        v = v / (1 + np.exp(-v))
    return v, s


def pick_layer(g, ops, e_shape, layer, name):
    if layer:
        return layer
    hits = [i + 1 for i, op in enumerate(ops) if tuple(g.tensors[op.outputs[0]].shape[1:]) == tuple(e_shape)]
    if not hits:
        raise SystemExit(f"no layer of {name} has an output of shape {tuple(e_shape)}: give --layer N")
    if len(hits) > 1:
        print(f"  {len(hits)} layers have output shape {tuple(e_shape)} (layers {hits[:8]}...); using layer {hits[0]}."
              " Give --layer N to choose.")
    return hits[0]


def compare(e, v, step):
    d = np.abs(v - e)
    corr = float(np.corrcoef(v.ravel(), e.ravel())[0, 1])
    per = [{"channel": c, "corr": round(float(np.corrcoef(v[..., c].ravel(), e[..., c].ravel())[0, 1]), 5),
            "mean_diff": round(float(d[..., c].mean()), 5), "max_diff": round(float(d[..., c].max()), 5)}
           for c in range(e.shape[-1])]
    ok = corr >= MATCH_CORR and float(d.max()) <= MATCH_STEPS * step
    return {"corr": round(corr, 5), "mean_diff": round(float(d.mean()), 5), "max_diff": round(float(d.max()), 5),
            "max_diff_in_int8_steps": round(float(d.max()) / step, 2), "int8_step": round(step, 6),
            "match": ok, "channels": per}


def run(model="yolo26n", embedding=None, layer=None, image=None, resize="stretch", mapping=None, x2="bit", out=None):
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    import x2c.verification.tflite as T
    from x2c import media
    from x2c.commands.mapped import EVIDENCE, model_file, run_layer
    from x2c.compiler.partition import load_hardware

    e = load_embedding(embedding)
    name, tfl = model_file(model)
    mpath = M.mapping_for(model if model.endswith(".tflite") else name, mapping)
    if mpath is None:
        raise SystemExit(f"no mapping file for {name}: pass --mapping FILE")
    g, m = S.load(tfl), M.load(mpath)
    mism = M.match(g, m["layers"])
    if mism:
        raise SystemExit(f"{mpath.name} does not match {name}: " + "; ".join(mism[:4]))
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    n = pick_layer(g, ops, e.shape, layer, name)
    op = ops[n - 1]
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 4

    img_path = Path(image) if image else paths.BMSEMI / TEAM_IMAGE
    it = T.interpreter(str(tfl))
    x, shown, how = prepare_input(media.load_image(img_path), list(it.get_input_details()[0]["shape"]), resize)
    T.run_model(it, x)
    row, y, _ = run_layer(g, op, m["layers"][n - 1], it, hw, x2)
    if y.shape != e.shape:
        raise SystemExit(f"layer {n} output is {y.shape}, the embedding is {e.shape}: give the right --layer")
    act = activation_after(g, op)
    v, step = to_float(g, op, y, act)
    res = compare(e, v, step)
    rep = {"model": name, "layer": n, "name": row["name"], "op_type": row["op_type"], "mapping": str(mpath),
           "embedding": str(embedding), "input": img_path.name, "resize": how, "activation_applied": act,
           "x2_exact_vs_tflite": row["exact"], "pes": row["pes"], "crossbars": row["crossbars"], **res,
           "hint": None if res["match"] else
           "check that the reference used the same model file, input picture and resize, and the same layer",
           "evidence_level": EVIDENCE}
    d = Path(out or paths.ROOT / "deploy" / name) / "compare"
    d.mkdir(parents=True, exist_ok=True)
    for f in (f"layer{n}.json", "report.json"):                 # report.json: this run's result
        (d / f).write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    return rep, d / f"layer{n}.json"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="yolo26n", help="a team model name (yolo26n) or an INT8 .tflite file")
    ap.add_argument("--embedding", required=True, help="the reference's float values: CSV (y,x,c0..) or .npy (H,W,K)")
    ap.add_argument("--layer", type=int, default=None, help="layer N of the mapping file (1 = first); default: by shape")
    ap.add_argument("--image", default=None, help="input picture (default: the bus.jpg the team's layer-0 script used)")
    ap.add_argument("--resize", choices=("stretch", "letterbox"), default="stretch",
                    help="how the reference prepared the picture (default stretch, as the team's layer-0 script)")
    ap.add_argument("--mapping", default=None, help="the mapping file (default: config/mappings/<model>.m)")
    ap.add_argument("--x2", choices=("bit", "fast"), default="bit")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    try:
        rep, path = run(a.model, a.embedding, a.layer, a.image, a.resize, a.mapping, a.x2, a.out)
    except ModuleNotFoundError as err:
        sys.exit(f"{err}: run it as  uv run --with ai-edge-litert==2.4.1 --with pillow --with opencv-python-headless x2c compare ...")
    worst = max(rep["channels"], key=lambda c: c["max_diff"])
    print(f"{'MATCH' if rep['match'] else 'DIFFERENT'}: layer {rep['layer']} of {rep['model']} ({rep['name']}) on the X2 vs "
          f"{Path(rep['embedding']).name} | correlation {rep['corr']} | mean diff {rep['mean_diff']} | max diff "
          f"{rep['max_diff']} = {rep['max_diff_in_int8_steps']} INT8 steps (worst channel {worst['channel']}) | "
          f"activation {rep['activation_applied']} | input {rep['resize']} | {path}")
    if rep["hint"]:
        print("  " + rep["hint"])
    return 0 if rep["match"] else 1
