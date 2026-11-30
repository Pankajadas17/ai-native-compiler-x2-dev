"""x2c convert MODEL: an ONNX / Keras / TensorFlow model -> a fully INT8 .tflite that x2c deploys, checked against the original.

    uv run --with tensorflow-cpu==2.21.0 --with ai-edge-litert==2.4.1 x2c convert model.keras --calib pictures/
    uv run --with tensorflow-cpu==2.21.0 --with tf-keras==2.21.0 --with onnx2tf==1.28.8 --with onnx==1.23.2 \\
           --with onnxruntime==1.32.0 --with onnx-graphsurgeon==0.6.1 --with sng4onnx==2.0.1 --with psutil==7.2.2 \\
           --with ai-edge-litert==2.4.1 x2c convert model.onnx --calib data.npy
    PyTorch: export to ONNX first (torch.onnx.export(model, example_input, "model.onnx")), then convert that file
    (a pickled .pt can run any code when it is loaded, so x2c never opens one).

What it does:
  1. reads the model: .onnx (onnx2tf turns it into a TensorFlow model; NCHW inputs become NHWC), .keras / .h5 (Keras),
     or a SavedModel folder
  2. calibration inputs, in the converted model's input shape: --calib a folder of pictures (resized; pixels scaled
     by --pixels: "0,1" (default) or "-1,1" or "0,255"), or an .npy array (N, ...); without --calib: random values
     in the --pixels range, which runs exactly on the chip but gives a poor INT8 model (said in the report)
  3. TFLite's full-integer quantization: every weight and activation INT8, int8 input and output
  4. checks the INT8 model against the original on the calibration inputs: the dequantized outputs' largest error
     (relative to the output range) and, for a class vector, how often the top class agrees
  5. writes <out> (default deploy/<name>/model_int8.tflite) and convert_report.json next to it. When the model file,
     the calibration inputs, the options and the TensorFlow version are unchanged, the saved file is reused.
Then:  x2c deploy <out>   (or x2c pipeline --model MODEL, which converts first)
Evidence: TFLite's quantizer + the comparison above. INT8 is an approximation of a float model: the deploy that
follows is exact against this INT8 file, not against the float original.
"""
import argparse
import hashlib
import json
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

from x2c import paths

CONVERTIBLE = (".onnx", ".keras", ".h5")
PIXELS = {"0,1": (0.0, 1.0), "-1,1": (-1.0, 1.0), "0,255": (0.0, 255.0)}


def convertible(model):
    p = Path(model)
    return p.suffix.lower() in CONVERTIBLE or (p.is_dir() and (p / "saved_model.pb").is_file())


def _fingerprint(model, calib, opts):
    h = hashlib.sha256()
    for p in ([model] if model.is_file() else sorted(q for q in model.rglob("*") if q.is_file())):
        h.update(p.read_bytes())
    if calib and Path(calib).exists():
        c = Path(calib)
        for p in ([c] if c.is_file() else sorted(q for q in c.rglob("*") if q.is_file())):
            h.update(p.name.encode())
            h.update(p.read_bytes())
    h.update(json.dumps(opts, sort_keys=True).encode())
    return h.hexdigest()


def _need(mod, what):
    try:
        return __import__(mod)
    except ImportError as e:
        raise SystemExit(f"x2c convert needs {what}: run it with the --with packages shown in `x2c convert --help`") from e


def _to_saved_model(model, work):
    """(tf callable for the float model, how to run the ORIGINAL, input shape NHWC/...)."""
    tf = _need("tensorflow", "TensorFlow (tensorflow-cpu==2.21.0)")
    suffix = model.suffix.lower()
    if suffix == ".onnx":
        onnx2tf = _need("onnx2tf", "onnx2tf and its packages")
        out = work / "saved_model"
        # onnx2tf downloads sample pictures for its own self-check unless this file is in the current folder: give it
        # one (random), so the conversion needs no network and is the same every time
        np.save(work / "calibration_image_sample_data_20x128x128x3_float32.npy",
                np.random.default_rng(0).uniform(0, 1, (20, 128, 128, 3)).astype(np.float32))
        import os
        here = os.getcwd()
        os.chdir(work)
        try:
            onnx2tf.convert(input_onnx_file_path=str(model.resolve()), output_folder_path=str(out), non_verbose=True,
                            copy_onnx_input_output_names_to_tflite=True)
        finally:
            os.chdir(here)
        return out, "onnx"
    if suffix in (".keras", ".h5"):
        m = tf.keras.models.load_model(model, compile=False)
        out = work / "saved_model"
        m.export(str(out)) if hasattr(m, "export") else tf.saved_model.save(m, str(out))
        return out, "keras"
    return model, "saved_model"


def _signature(saved):
    import tensorflow as tf
    loaded = tf.saved_model.load(str(saved))
    fn = loaded.signatures["serving_default"]
    spec = list(fn.structured_input_signature[1].values())
    if len(spec) != 1:
        raise SystemExit(f"the model has {len(spec)} inputs: x2c deploys models with one input")
    shape = [1 if d is None else int(d) for d in spec[0].shape]
    return loaded, fn, list(fn.structured_input_signature[1])[0], shape


def calibration(shape, calib, pixels, n, seed=0):
    lo, hi = PIXELS[pixels]
    if calib is None:
        return np.random.default_rng(seed).uniform(lo, hi, (n, *shape[1:])).astype(np.float32), "random"
    c = Path(calib)
    if c.suffix == ".npy":
        x = np.load(c).astype(np.float32)
        if tuple(x.shape[1:]) != tuple(shape[1:]):
            raise SystemExit(f"--calib {c}: shape {x.shape}, the converted model takes (N, {', '.join(map(str, shape[1:]))})")
        return x[:n], f"{c.name} ({len(x[:n])} samples)"
    if c.is_dir():
        from PIL import Image
        if len(shape) != 4 or shape[3] not in (1, 3):
            raise SystemExit(f"--calib pictures need an NHWC image input; the converted model takes {shape}")
        files = sorted(p for p in c.iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".bmp"))[:n]
        if not files:
            raise SystemExit(f"--calib {c}: no pictures inside")
        xs = []
        for f in files:
            im = Image.open(f).convert("L" if shape[3] == 1 else "RGB").resize((shape[2], shape[1]), Image.BILINEAR)
            a = np.asarray(im, dtype=np.float32)
            xs.append((a[..., None] if shape[3] == 1 else a) / 255.0 * (hi - lo) + lo)
        return np.stack(xs).astype(np.float32), f"{c.name}/ ({len(xs)} pictures, pixels {pixels})"
    raise SystemExit(f"--calib {c}: a folder of pictures or an .npy file")


def quantize(saved, x):
    import tensorflow as tf
    conv = tf.lite.TFLiteConverter.from_saved_model(str(saved))
    conv.optimizations = [tf.lite.Optimize.DEFAULT]
    conv.representative_dataset = lambda: ([x[i:i + 1]] for i in range(len(x)))
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def original_runner(model, kind, fn, key):
    """x (NHWC batch of 1) -> the ORIGINAL model's output: ONNX Runtime on the .onnx file itself (NCHW), else the model's
    TensorFlow form."""
    if kind == "onnx":
        ort = _need("onnxruntime", "onnxruntime")
        sess = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
        name = sess.get_inputs()[0].name
        nchw = len(sess.get_inputs()[0].shape) == 4

        def run(x):
            return np.asarray(sess.run(None, {name: np.transpose(x, (0, 3, 1, 2)) if nchw else x})[0], dtype=np.float64)
        return run, "ONNX Runtime on the .onnx file"
    return (lambda x: np.asarray(list(fn(**{key: x}).values())[0], dtype=np.float64)), "the model in TensorFlow"


def compare(run_orig, tfl_path, x):
    """The original model vs the INT8 file on the same inputs."""
    from x2c.verification import tflite as T
    it = T.interpreter(tfl_path, "default")
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    si, zi = inp["quantization"]
    so, zo = out["quantization"]
    errs, agree, rng_, cls = [], 0, 0.0, False
    for i in range(len(x)):
        ref = run_orig(x[i:i + 1])
        q = np.clip(np.round(x[i:i + 1] / si) + zi, -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], q)
        it.invoke()
        y = (it.get_tensor(out["index"]).astype(np.float64) - zo) * so
        if y.shape != ref.shape:
            y = y.reshape(ref.shape)
        errs.append(float(np.abs(y - ref).max()))
        rng_ = max(rng_, float(ref.max() - ref.min()))
        if ref.size == ref.shape[-1] and ref.size > 1:                    # a class vector: does the top class agree?
            cls = True
            agree += int(np.argmax(y) == np.argmax(ref))
    return {"samples": len(x), "max_abs_error": round(max(errs), 6), "output_range": round(rng_, 6),
            "max_error_percent_of_range": round(100 * max(errs) / rng_, 3) if rng_ else None,
            "top1_agreement": f"{agree}/{len(x)}" if cls else None}


def convert(model, out=None, calib=None, pixels="0,1", samples=64, name=None, say=print):
    model = Path(model)
    if not model.exists():
        raise SystemExit(f"no such model: {model}")
    if not convertible(model):
        raise SystemExit(f"{model}: x2c convert takes .onnx, .keras, .h5 or a SavedModel folder (a .tflite deploys as it is)")
    name = name or re.sub(r"[^A-Za-z0-9_.-]", "_", model.stem)
    out = Path(out or paths.ROOT / "deploy" / name / "model_int8.tflite")
    rep_path = out.with_name("convert_report.json")
    tf = _need("tensorflow", "TensorFlow (tensorflow-cpu==2.21.0)")
    opts = {"pixels": pixels, "samples": samples, "tensorflow": tf.__version__}
    fp = _fingerprint(model, calib, opts)
    if out.is_file() and rep_path.is_file():
        old = json.loads(rep_path.read_text())
        if old.get("fingerprint") == fp and old.get("ok"):
            say(f"CONVERT {model.name}: unchanged since the last conversion, reusing {out.as_posix()}")
            return out, old
    t0 = time.time()
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        saved, kind = _to_saved_model(model, Path(tmp))
        _, fn, key, shape = _signature(saved)
        x, source = calibration(shape, calib, pixels, samples)
        say(f"CONVERT {model.name} ({kind}): input {shape}, calibration {source}")
        out.write_bytes(quantize(saved, x))
        run_orig, against = original_runner(model, kind, fn, key)
        check = dict(compare(run_orig, out, x[:min(len(x), 16)]), against=against)
    from x2c.commands.deploy import not_int8
    import x2c.inputs.sources as S
    g = S.load(out)
    report = {"model": str(model), "kind": kind, "tflite": str(out), "input_shape": shape, "calibration": source,
              "random_calibration": calib is None, "fingerprint": fp, "options": opts, "ops": g.op_counts(),
              "int8": not not_int8(g), "check_vs_original": check, "seconds": round(time.time() - t0, 1),
              "ok": not not_int8(g),
              "note": ("random calibration: exact on the chip, but the INT8 model is a poor copy of the float one; "
                       "give --calib with real inputs") if calib is None else None}
    rep_path.write_text(json.dumps(report, indent=1))
    say(f"  wrote {out.as_posix()} ({out.stat().st_size / 1e3:.0f} kB, {len(g.ops)} ops, fully INT8: {report['int8']})")
    say(f"  vs the original ({check['against']}) on {check['samples']} inputs: largest error {check['max_error_percent_of_range']} % of the "
        f"output range" + (f", top class agrees {check['top1_agreement']}" if check["top1_agreement"] else ""))
    if calib is None:
        say(f"  NOTE: {report['note']}")
    return out, report


def main_convert(argv=None):
    ap = argparse.ArgumentParser(prog="x2c convert", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help=".onnx, .keras, .h5 or a SavedModel folder")
    ap.add_argument("--calib", help="calibration inputs: a folder of pictures or an .npy array (N, ...)")
    ap.add_argument("--pixels", choices=sorted(PIXELS), default="0,1", help="how the model expects pixels (default 0,1)")
    ap.add_argument("--samples", type=int, default=64, help="calibration inputs used (default 64)")
    ap.add_argument("--name", help="bundle name (default: the file name)")
    ap.add_argument("--out", help="the INT8 .tflite to write (default deploy/<name>/model_int8.tflite)")
    a = ap.parse_args(argv)
    out, rep = convert(a.model, a.out, a.calib, a.pixels, a.samples, a.name)
    print(f"CONVERTED {'OK' if rep['ok'] else 'FAILED'} -> {out.as_posix()}   then: x2c deploy {out.as_posix()}")
    return 0 if rep["ok"] else 1
