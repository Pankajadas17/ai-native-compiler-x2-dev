"""
YOLO26n layer 0 on the X2 simulator, checked exactly.   x2c eval yolo-layer0 [--samples N] [--tflite FILE]

Real weights from BMsemi's yolo26n_int8.tflite (16 x 3x3x3, INT8, per-channel scales) and BMsemi's bus image
(bus_R/G/B_channel_640x640.txt, the letterboxed 640 x 640 input). The X2 simulator computes a sample of the 320 x 320
output positions (all 16 channels) with signed inputs; the result must EQUAL an independent NumPy integer conv.
The float layer is compared with TFLite's own interpreter when ai-edge-litert is installed:
    uv run --with ai-edge-litert x2c eval yolo-layer0
and BMsemi's layer0_weights.txt, bias.txt and saved yolo26n_layer0_output.txt are cross-checked when present.
Free: no API key. Report: reports/yolo_layer0.json and .md
"""
import argparse
import json
import sys
import time
from pathlib import Path

from x2c import paths
from x2c.verification import tflite_conv as tc

YOLO_DIR = paths.ROOT / "BMsemi_Model" / "projects" / "3_example_models" / "Yolo26_INT8_mac"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tflite", default=str(YOLO_DIR / "yolo26n_int8.tflite"))
    ap.add_argument("--image-dir", default=str(YOLO_DIR), help="folder with bus_R/G/B_channel_640x640.txt")
    ap.add_argument("--samples", type=int, default=128, help="output positions run on the X2 (all 16 channels each)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-tflite", action="store_true", help="skip the TFLite interpreter comparison")
    a = ap.parse_args(argv)
    d = Path(a.image_dir)
    files = [d / f"bus_{c}_channel_640x640.txt" for c in "RGB"]
    missing = [f.name for f in files if not f.is_file()] + ([] if Path(a.tflite).is_file() else [a.tflite])
    if missing:
        sys.exit(f"missing: {', '.join(missing)} (BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac)")
    t0 = time.time()
    img = tc.read_image(*files)
    res = tc.check(a.tflite, img, samples=a.samples, seed=a.seed, bmsemi_dir=d, use_tflite=not a.no_tflite)
    res["seconds"] = round(time.time() - t0, 1)
    x = res["x2"]
    lines = [f"YOLO26n layer 0 (CONV_2D op {res['conv_op_index']}): input {res['input_shape']} -> output "
             f"{res['output_shape']}, stride {res['stride']}, padding {res['padding']}",
             f"  X2 simulator vs NumPy integer conv: {x['positions_checked']} positions x {x['cols']} channels = "
             f"{x['values_checked']} values, {x['mismatches']} different -> {'EQUAL' if x['equal'] else 'NOT EQUAL'} "
             f"({x['rows_per_mvm']} rows per MVM, {x['total_cycles']:,} simulator cycles)"]
    t = res["tflite"]
    lines.append("  NumPy float layer vs TFLite interpreter (whole layer): " +
                 (f"max |diff| {t['max_abs_diff']:.2e} (largest value {t['max_abs_value']:.2f}) -> "
                  f"{'same' if t['close'] else 'DIFFERENT'}" if "max_abs_diff" in t else t["skipped"]))
    for k, v in res.get("bmsemi_files", {}).items():
        if k == "saved_layer0_output" and "max_abs_diff" in v:
            lines.append(f"  BMsemi saved layer-0 output vs this layer: max |diff| {v['max_abs_diff']:.3f}, mean "
                         f"{v['mean_abs_diff']:.3f}, correlation {v['correlation']:.4f} (their crossbar simulation; "
                         "reported, not required to match)")
        else:
            lines.append(f"  BMsemi {k}: " + ", ".join(f"{a_}={b_}" for a_, b_ in v.items()))
    lines.append(f"[{res['evidence_level']}] {res['seconds']}s")
    print("\n".join(lines))
    out = Path("reports"); out.mkdir(exist_ok=True)
    (out / "yolo_layer0.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    (out / "yolo_layer0.md").write_text("# YOLO26n layer 0 on the X2 simulator\n\n```text\n" + "\n".join(lines) + "\n```\n",
                                        encoding="utf-8")
    print("report: reports/yolo_layer0.md")
    return 0 if x["equal"] and t.get("close", True) else 1


if __name__ == "__main__":
    sys.exit(main())
