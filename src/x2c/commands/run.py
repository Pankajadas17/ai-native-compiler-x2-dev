"""
x2c run: run a deployed model on ANY input. The host's side: per X2 layer it makes the bytes for THIS input at run
time, sends them to the engine, reads the results back and finishes the layer; host steps run on the host.

    x2c run deploy/mnist                          # the bundle's test input, Python model of the engine
    x2c run deploy/mobilenetv2 --random 5         # a new random input (in the test input's value range)
    x2c run deploy/mnist --input image.npy        # your own input (same shape as the test input)
    x2c run deploy/mnist --engine rtl             # Ubuntu terminal: the engine RTL + the chip repo's X2 (Icarus)

Needs (files only, nothing about the model itself):
  <bundle>/host_program.json            the steps: X2 layers (offsets, epilogue as data), adds, pool  (x2c deploy)
  <bundle>/chip_program/cells.npz       the 1-bit cells and placement of every tile                    (x2c package)
  <bundle>/chip_program/manifest.json   the engine design, its X2 settings and the chip's X2 size       (x2c package)
Per X2 layer: im2col (host) -> the bytes for this input (compiler/chip_program.layer_program) -> the engine
(--engine python: the bytes on a Python model of the engine and two X2 blocks; rtl: on x2_engine2.v in Icarus) ->
the READ values -> the layer sums (row folds added) -> offset correction, whose weight sums are MEASURED on the
engine with an all-ones input (the host never sees the weights) -> the stored epilogue.
Checked: the bundle's test input against expected.npz; any other input against a second, independent route, the
4-bit Python replay of the bundle (x2c replay: other cells, other packing, other executor).
Writes <bundle>/run/: output.npy, run_report.json.
Evidence: the engine backend named in the report; NOT the configured fabric, NOT silicon.
"""
from x2c import paths
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = paths.ROOT

from x2c.compiler import chip_program as cp  # noqa: E402
from x2c.compiler import chip_x2  # noqa: E402
from x2c.compiler import int8_net as N  # noqa: E402
from x2c.compiler import x2_pack as xp  # noqa: E402


class PythonEngine:
    name = "python"
    evidence = "Python model of the engine (x2_engine2.v rules) + two X2 golden blocks"

    def __init__(self, hw, cfg, **_):
        self.hw, self.cfg = hw, cfg

    def run(self, tag, ops):
        return cp.execute(ops, self.hw, self.cfg)


class RTLEngine:
    name = "rtl"
    evidence = "engine RTL (hardware/designs/x2_engine2.v) + the chip repo's behavioral X2, in Icarus"

    def __init__(self, hw, cfg, out=None, **_):
        from x2c.commands.package import Replay
        (out / "sim").mkdir(parents=True, exist_ok=True)
        self.sim = Replay(out / "sim", cfg)

    def run(self, tag, ops):
        vals, cycles, bad = self.sim.run(tag, ops)
        if bad or cycles is None:
            raise RuntimeError(f"{tag}: the engine simulation did not finish ({bad or 'no DONE line'})")
        return vals


ENGINES = {"python": PythonEngine, "rtl": RTLEngine}


def load_layers(folder):
    """{layer name: LayerPackage with the 1-bit cells} from chip_program/ + the manifest."""
    cpd = Path(folder) / "chip_program"
    if not (cpd / "cells.npz").is_file():
        raise FileNotFoundError(f"{cpd / 'cells.npz'} not found: run x2c package for this model first")
    man = json.loads((cpd / "manifest.json").read_text(encoding="utf-8"))
    arrays = np.load(cpd / "cells.npz")
    hw = man["hw"]
    out = {}
    for row in man["layers"]:
        if not row.get("ok"):
            raise ValueError(f"layer {row['name']} has no checked chip program: {row.get('error', 'see manifest')}")
        name = row["name"]
        placement = [[tuple(e) for e in tile] for tile in json.loads(str(arrays[f"{name}__placement"]))]
        cells = [np.asarray(arrays[f"{name}__tile{i}__cells"], dtype=np.int64) for i in range(len(placement))]
        out[name] = xp.LayerPackage(name, dict(row["attrs"]), hw, row["input_split_bits"], placement, cells, None,
                                    row["required_tdc_time_out"], 0)
    return out, man


def run(folder, x, engine="python", out=None, say=lambda s: None):
    from x2c.chip.x2_golden import X2Config
    from x2c.commands.replay import _layer
    folder = Path(folder)
    out = Path(out or folder / "run")
    out.mkdir(parents=True, exist_ok=True)
    prog = json.loads((folder / "host_program.json").read_text(encoding="utf-8"))
    pkgs, man = load_layers(folder)
    eng = ENGINES[engine](man["hw"], X2Config(**man["engine"]["x2_config"]), out=out)
    t, notes, rows = {"input": np.asarray(x, dtype=np.int64)}, [], []
    totals = {"bytes": 0, "reads": 0}
    for step in prog["steps"]:
        t0 = time.time()
        if step["step"] != "x2_layer":
            t[step["writes"]] = N._host_step((step["step"], step["writes"], *step["reads"]), t)
            rows.append({"step": step["writes"], "kind": step["step"], "where": "host"})
            continue
        L = _layer(step, notes)
        pkg = pkgs[L.name]
        P, hwd = N.im2col(N._src(t, L), L)
        if P.min() < 0 or P.max() > 255:
            raise ValueError(f"{L.name}: X2 inputs outside uint8 ({P.min()}..{P.max()}): this input is out of range")
        lp = cp.layer_program(pkg, P)                                               # the bytes for THIS input
        y_u = cp.rebuild(pkg, P, lp, eng.run(L.name, cp.from_bytes(cp.to_bytes(lp.ops))))
        g, taps, _ = chip_x2.layer_shape(L.attrs)
        ones = np.ones((1, g, taps), dtype=np.int64)
        lw = cp.layer_program(pkg, ones)
        w_sum = cp.rebuild(pkg, ones, lw, eng.run(L.name + "__weight_sums", lw.ops))[0]   # measured, not read from a file
        acc = (y_u - (L.in_zp + L.model_zp) * w_sum).T
        acc = acc.reshape(-1) if hwd is None else acc.reshape(-1, *hwd)
        t[L.out] = N.epilogue(acc, L)
        totals["bytes"] += 4 * (len(lp.ops) + len(lw.ops))
        totals["reads"] += lp.counts["reads"] + lw.counts["reads"]
        rows.append({"step": L.out, "kind": "x2_layer", "where": f"engine ({eng.name})", "positions": int(P.shape[0]),
                     "bytes": 4 * len(lp.ops), "seconds": round(time.time() - t0, 2)})
        say(f"  {L.name:24s} {P.shape[0]:6d} positions  {4 * len(lp.ops):9d} bytes  {rows[-1]['seconds']} s")
    return {"tensors": t, "rows": rows, "notes": notes, "totals": totals, "output": prog["output"],
            "engine": eng.name, "evidence": eng.evidence}


def check(folder, x, r, is_test_input):
    """The test input: every tensor against expected.npz. Another input: every tensor against the 4-bit replay."""
    from x2c.commands.replay import replay
    if is_test_input:
        ref = dict(np.load(Path(folder) / "expected.npz"))
        against = "expected.npz (the golden model)"
    else:
        ref = replay(folder, x)["tensors"]
        against = "the 4-bit Python replay of the bundle (x2c replay: other cells, packing and executor)"
    for row in r["rows"]:
        row["exact"] = row["step"] in ref and bool(np.array_equal(r["tensors"][row["step"]], ref[row["step"]]))
    return against


def main(argv=None):
    """x2c run with self-repair (--repair N, default 2; 0 = off): a failed run is diagnosed from its evidence and a
    mechanical cause fixed (agents/bundle_repair.py), then the run is repeated."""
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("bundle", nargs="?")
    ap.add_argument("--repair", type=int, default=2)
    known, rest = ap.parse_known_args(argv)
    if known.bundle is None or "-h" in rest or "--help" in rest:
        return _main(argv)
    from x2c.agents import bundle_repair
    folder = Path(known.bundle)
    report = folder / "run" / "run_report.json"

    def once():
        report.unlink(missing_ok=True)
        rc = _main([known.bundle, *rest])
        try:
            rep = json.loads(report.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            rep = None
        return rc, rep
    rc, record = bundle_repair.repair_run(folder, once, known.repair)
    if record["attempts"]:
        print(f"  self-repair: {record['status']} after {len(record['attempts'])} attempt(s)")
        if report.is_file():
            rep = json.loads(report.read_text(encoding="utf-8"))
            rep["repair"] = record
            report.write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    return rc


def _main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bundle", help="a deploy bundle, e.g. deploy/mnist (with chip_program/ from x2c package)")
    ap.add_argument("--repair", type=int, default=2, metavar="N",
                    help="self-repair: up to N mechanical repairs of a failed run (agents/bundle_repair.py); 0 = off")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--input", help=".npy input, the same shape as the test input")
    g.add_argument("--random", type=int, metavar="SEED", help="a random input in the test input's value range")
    g.add_argument("--image", help="a picture (PNG/JPG, or BMsemi's *_R_channel_*.txt): needs  uv run --with pillow")
    ap.add_argument("--engine", choices=sorted(ENGINES), default="python")
    ap.add_argument("--wav", action="store_true", help="also write the output as run/output.wav (an audio model)")
    ap.add_argument("--sample-rate", type=int, default=16000, metavar="HZ", help="for --wav (default 16000)")
    ap.add_argument("--check-bytes", type=int, default=1, metavar="N",
                    help=".tflite bundles: positions per conv whose exact chip bytes are made and checked (default 1)")
    a = ap.parse_args(argv)
    folder = Path(a.bundle)
    man = folder / "manifest.json"
    if man.is_file() and json.loads(man.read_text(encoding="utf-8")).get("kind") == "tflite_int8":
        return run_tflite_bundle(folder, a)
    test_x = np.load(folder / "expected.npz")["input"]
    if a.input:
        x = np.load(a.input)
        if x.shape != test_x.shape:
            raise SystemExit(f"--input has shape {x.shape}, the model takes {test_x.shape}")
        source = a.input
    elif a.random is not None:
        x = np.random.default_rng(a.random).integers(int(test_x.min()), int(test_x.max()) + 1, size=test_x.shape)
        source = f"random, seed {a.random}, values {int(test_x.min())}..{int(test_x.max())}"
    elif a.image:
        x, source = image_input(a.image, test_x), a.image
    else:
        x, source = test_x, "the bundle's test input"
    is_test = bool(np.array_equal(x, test_x))
    t0 = time.time()
    print(f"RUN {folder.as_posix()} on {source}, engine: {a.engine}")
    r = run(folder, x, a.engine, say=lambda s: print(s, flush=True))
    against = check(folder, x, r, is_test)
    ok = all(row["exact"] for row in r["rows"])
    y = r["tensors"][r["output"]]
    out = folder / "run"
    np.save(out / "output.npy", y)
    files = write_outputs(np.asarray(y), out) if a.image else []
    if a.wav:
        files.append(wav_output(np.asarray(y), out, a.sample_rate))
    rep = {"bundle": folder.as_posix(), "input": source, "engine": r["engine"], "ok": ok, "checked_against": against,
           "steps": r["rows"], "totals": r["totals"], "notes": r["notes"], "seconds": round(time.time() - t0, 1),
           "output_shape": list(np.shape(y)), "evidence_level": r["evidence"] + "; NOT the configured fabric, NOT silicon"}
    (out / "run_report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    bad = next((row["step"] for row in r["rows"] if not row["exact"]), None)
    print(f"  {sum(row['exact'] for row in r['rows'])}/{len(r['rows'])} steps exact against {against}")
    print(f"  {r['totals']['bytes']} bytes sent, {r['totals']['reads']} reads; output {list(np.shape(y))} -> {(out / 'output.npy').as_posix()}")
    for f in files:
        print(f"  wrote {f.as_posix()}")
    print(f"RUN {'EXACT' if ok else 'MISMATCH at ' + str(bad)}   [{rep['evidence_level']}]   {rep['seconds']} s")
    return 0 if ok else 1


def image_input(path, test_x):
    """A picture -> the input of a classic bundle, by its shape: (1, 28, 28) binary (MNIST edge filter), or
    (3, H, W) scaled into the test input's value range (a classifier)."""
    from x2c import media
    img = media.load_image(path)
    if test_x.shape == (1, 28, 28):
        return media.mnist_input(img)
    if test_x.ndim == 3 and test_x.shape[0] == 3:
        from PIL import Image
        im = np.asarray(Image.fromarray(img).resize((test_x.shape[2], test_x.shape[1]), Image.BILINEAR), dtype=np.int64)
        lo, hi = int(test_x.min()), int(test_x.max())
        return (lo + im.transpose(2, 0, 1) * (hi - lo) // 255).astype(np.int64)
    raise SystemExit(f"no picture adapter for the input shape {test_x.shape}")


def write_outputs(y, out):
    """The output as a file people can open: a 2-D map -> PNG, a vector -> the top-5 classes as JSON."""
    from x2c import media
    if y.ndim == 2:
        return [media.save_gray(y, out / "edge_map.png")]
    if y.ndim == 1:
        top = [{"class": int(i), "score": int(y[i])} for i in np.argsort(-y, kind="stable")[:5]]
        return [media.save_json(top, out / "top5.json")]
    return []


def wav_output(y, out, rate, q=None):
    """--wav: the output as run/output.wav; q = the output tensor's quantization (scale, zero point lists) if known."""
    from x2c import media
    try:
        return media.save_wav(y, out / "output.wav", rate, scale=q["scale"][0] if q else None,
                              zero_point=q["zero_point"][0] if q else 0)
    except ValueError as e:
        raise SystemExit(f"--wav: the output is {e}") from e


def run_tflite_bundle(folder, a):
    """x2c run on a bundle of x2c deploy --tflite (any INT8 .tflite model)."""
    from x2c.commands import deploy_tflite as DT
    test_x = np.load(folder / "expected.npz")["input"]
    if a.input:
        x = np.load(a.input).astype(np.int8)
        if x.shape != test_x.shape:
            raise SystemExit(f"--input has shape {x.shape}, the model takes {test_x.shape}")
        source = a.input
    elif a.random is not None:
        x, source = np.random.default_rng(a.random).integers(-128, 128, size=test_x.shape).astype(np.int8), f"random INT8, seed {a.random}"
    elif a.image:
        from x2c import media
        img = media.load_image(a.image)
        if test_x.ndim != 4 or test_x.shape[3] != 3 or test_x.shape[1] != test_x.shape[2]:
            raise SystemExit(f"no picture adapter for the input shape {test_x.shape} (a square RGB NHWC input is)")
        boxed, letter = media.letterbox(img, test_x.shape[1])
        x, source = media.yolo_input(boxed), f"{a.image} ({img.shape[1]} x {img.shape[0]}, letterboxed to {test_x.shape[1]})"
    else:
        x, source = test_x, "the bundle's test input"
    print(f"RUN {folder.as_posix()} on {source} (fast engine model over the bundle's X2 cells)")
    r = DT.run_bundle(folder, x, a.check_bytes, say=lambda s: print(s, flush=True))
    out = folder / "run"
    out.mkdir(parents=True, exist_ok=True)
    y = r.pop("output")
    np.save(out / "output.npy", y)
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if a.image and y.ndim == 3 and y.shape[2] == 6:                       # (1, N, 6): boxes, score, class
        from x2c import media
        q = man["output"]
        dets = media.yolo_detections(y, q["scale"][0], q["zero_point"][0], letter, test_x.shape[1])
        r["detections"] = dets
        media.save_json(dets, out / "detections.json")
        media.draw_detections(img, dets, out / "result.png")
        print(f"  {len(dets)} detections (score >= 0.25): "
              + ", ".join(f"{d['name']} {d['score']}" for d in dets[:8]) + (" ..." if len(dets) > 8 else ""))
        print(f"  wrote {(out / 'result.png').as_posix()} and detections.json")
    if a.wav:
        print(f"  wrote {wav_output(y, out, a.sample_rate, man['output']).as_posix()} ({a.sample_rate} Hz)")
    t = r.get("tflite")
    ok = r["bytes_checked_layers"]["exact"] == r["bytes_checked_layers"]["layers"] and (t is None or t["anchored_chain_exact"])
    rep = {"bundle": folder.as_posix(), "input": source, "ok": ok, **r,
           "evidence_level": "fast engine model over the X2 cells (== chip bytes on samples) + TFLite reference "
                             "kernels; NOT the configured fabric, NOT silicon"}
    (out / "run_report.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(f"RUN {'EXACT' if ok else 'MISMATCH'}   [{rep['evidence_level']}]   -> {(out / 'output.npy').as_posix()}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
