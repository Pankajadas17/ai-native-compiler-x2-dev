"""
x2c deploy --tflite FILE: deploy ANY fully INT8 .tflite model onto the chip (X2 crossbars + host), verified.

    uv run --with ai-edge-litert x2c deploy --tflite BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite
    uv run --with ai-edge-litert x2c deploy --tflite model.tflite --name mynet --random 3

What it does:
  1. reads the file (read in place: the bundle stores its path and SHA-256, never a copy) and checks that every op is
     one the compiler handles: CONV_2D / DEPTHWISE_CONV_2D go to the X2, the other ops to the host
     (verification/tflite_exec.py, written as TFLite's reference kernels); anything else is listed and stops the deploy
  2. [A1] partition + X2 schedule of the graph (latency at the chip clock)
  3. packs every conv into X2 tiles (1-bit cells: what the chip's commands can program) -> cells.npz
  4. verifies on a test input (--random SEED, --input .npy, default seed 0) against TFLite's interpreter (reference
     kernels): every conv WHOLE on the fast engine model (compiler/x2_fast) inside the chained model, the float ops
     (SOFTMAX) anchored to TFLite's values -> every tensor must be equal; each conv's fast model == the exact chip
     bytes at sampled positions; the fully-our-own chain is reported
  5. writes deploy/<name>/: manifest.json, cells.npz, expected.npz (input, output), report.json
Then:  x2c run deploy/<name> --random 5   (a new input; the bytes are made per input, layer by layer)
Evidence: TFLite reference kernels + Python X2 models (fast model == chip bytes on samples); NOT the fabric, NOT silicon.
"""
from x2c import paths
import argparse
import copy
import hashlib
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = paths.ROOT

from x2c.compiler import chip_x2  # noqa: E402
from x2c.compiler import x2_fast  # noqa: E402
from x2c.compiler import x2_pack as xp  # noqa: E402
from x2c.compiler.partition import load_hardware  # noqa: E402
from x2c.verification import tflite_exec as E  # noqa: E402
from x2c.verification import tflite_int8 as T  # noqa: E402

KIND = "tflite_int8"
BUNDLE_FORMAT = 2                   # 2: the bundle records the arguments that made it (deploy_args), for repairs


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def unsupported(g):
    return dict(Counter(op.type for op in g.ops if op.type not in T.CONV_OPS and op.type not in E.OPS))


def conv_attrs(g, op):
    W = g.tensors[op.inputs[1]].shape
    C = g.tensors[op.inputs[0]].shape[3]
    if op.type == "CONV_2D":
        return {"K": W[0], "C": C, "R": W[1], "S": W[2], "groups": C // W[3]}
    return {"K": W[3], "C": C, "R": W[1], "S": W[2], "groups": C}


def conv_weights(g, op):
    """(K, C/groups, R, S) int64, the IR's layout (as tflite_int8.conv_layer)."""
    W = g.data(op.inputs[1]).astype(np.int64)
    return W.transpose(0, 3, 1, 2) if op.type == "CONV_2D" else W[0].transpose(2, 0, 1)[:, None]


def pack_all(g, cell_bits=1):
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = cell_bits
    pkgs = {}
    for op in g.ops:
        if op.type in T.CONV_OPS:
            pkgs[op.index] = xp.pack_layer(f"op{op.index}", conv_attrs(g, op), conv_weights(g, op), hw)
    return pkgs, hw


def size_per_image(g, pkgs):
    """X2 work per input: MVMs, compute beats, the host bytes the chip program needs (1-bit), cells programmed."""
    mvms = beats = prog = 0
    for op in g.ops:
        if op.index not in pkgs:
            continue
        pkg = pkgs[op.index]
        Ho, Wo = g.tensors[op.outputs[0]].shape[1:3]
        n_sl = -(-8 // pkg.input_split_bits)
        for ti, tile in enumerate(pkg.placement):
            rows = sum(e[5] for e in tile)
            mvms += Ho * Wo * n_sl
            beats += Ho * Wo * n_sl * rows
        prog += sum(int(np.count_nonzero(c)) for c in pkg.cells)
    return {"mvms": mvms, "compute_beats": beats, "program_commands_upper": prog,
            "host_bytes": 4 * (beats + prog + 3 * mvms)}


def save_cells(path, pkgs):
    arrays = {}
    for i, pkg in pkgs.items():
        for ti, c in enumerate(pkg.cells):
            arrays[f"op{i}__tile{ti}"] = np.asarray(c, dtype=np.uint8)
        arrays[f"op{i}__placement"] = np.asarray(json.dumps(pkg.placement))
    np.savez_compressed(path, **arrays)


def load_cells(path, g, hw, meta):
    arrays = np.load(path)
    pkgs = {}
    for i, m in meta.items():
        placement = [[tuple(e) for e in tile] for tile in json.loads(str(arrays[f"op{i}__placement"]))]
        cells = [np.asarray(arrays[f"op{i}__tile{t}"], dtype=np.int64) for t in range(len(placement))]
        pkgs[int(i)] = xp.LayerPackage(f"op{i}", m["attrs"], hw, m["input_split_bits"], placement, cells, None,
                                       m["required_tdc_time_out"], 0)
    return pkgs


def x2_conv(pkgs, measured_w_sum=None):
    """A conv executor for tflite_exec.run: the accumulators from the fast engine model over the programmed cells.
    The offset correction uses sum(w) MEASURED on the same cells (an all-ones input), not read from the weights."""
    cache = {} if measured_w_sum is None else measured_w_sum

    def conv(g, op, ins):
        L = T.conv_layer(g, op, ins[0][0], compute=False)   # patches, bias, requantization (host side, from the file)
        pkg = pkgs[op.index]
        y_u = x2_fast.layer_sums(pkg, L["u"])
        if op.index not in cache:
            gg, taps, _ = chip_x2.layer_shape(pkg.attrs)
            cache[op.index] = x2_fast.layer_sums(pkg, np.ones((1, gg, taps), dtype=np.int64))[0]
        corr = -(128 + L["zp_in"]) * cache[op.index] + L["bias"]
        return [T.requantize(L, y_u + corr)[None].astype(np.int8)]
    return conv


def verify(g, path, x, pkgs, hw, samples=2, seed=0, say=print):
    it = T.run_model(T.interpreter(path), x)
    o = g.outputs[0]
    conv = x2_conv(pkgs)
    t0 = time.time()
    out, rows, _ = E.run(g, x, it, anchor=E.FLOAT_OPS, conv=conv)
    chained = not any(r["mismatches"] for r in rows)
    say(f"  chained on the X2 model (all {len(pkgs)} convs whole, float ops anchored): "
        f"{sum(not r['mismatches'] for r in rows)}/{len(rows)} ops exact ({time.time() - t0:.0f} s)")
    rng = np.random.default_rng(seed)
    bytes_ok, it_ops = 0, {op.index: op for op in g.ops}
    for i, pkg in pkgs.items():
        if hw["x2"]["cell_bits"] != 1:
            break
        L = T.conv_layer(g, it_ops[i], it.get_tensor(it_ops[i].inputs[0])[0], compute=False)
        pos = np.sort(rng.choice(L["u"].shape[0], size=min(samples, L["u"].shape[0]), replace=False))
        bytes_ok += x2_fast.check_against_bytes(pkg, L["u"], pos)
    say(f"  fast engine model == the exact chip bytes: {bytes_ok}/{len(pkgs)} conv layers ({samples} positions each)")
    fout, frows, _ = E.run(g, x, it, conv=conv)
    diff = int((fout[o] != it.get_tensor(o)).sum())
    say(f"  fully our own (our float ops too): {diff}/{fout[o].size} output values differ")
    return {"chained_exact": chained, "ops": len(rows), "bytes_match_layers": bytes_ok, "layers": len(pkgs),
            "free_output_values_different": diff, "output_values": int(fout[o].size),
            "ok": chained and (hw["x2"]["cell_bits"] != 1 or bytes_ok == len(pkgs))}, it.get_tensor(o)


def main(argv=None):
    from x2c.inputs import tflite_model
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tflite", required=True)
    ap.add_argument("--name", help="bundle name (default: the file name)")
    g_in = ap.add_mutually_exclusive_group()
    g_in.add_argument("--random", type=int, default=0, metavar="SEED", help="test input: random INT8 (default seed 0)")
    g_in.add_argument("--input", help="test input: .npy with the model's input shape (INT8)")
    ap.add_argument("--samples", type=int, default=2, help="positions per conv checked with the exact chip bytes")
    ap.add_argument("--llm", choices=["none", "mock", "groq", "openrouter"], default="none")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    path = Path(a.tflite)
    if not path.is_file():
        sys.exit(f"no such file: {path}")
    name = a.name or re.sub(r"[^A-Za-z0-9_.-]", "_", path.stem)
    out = Path(a.out or f"deploy/{name}")
    out.mkdir(parents=True, exist_ok=True)
    g = tflite_model.load(path)
    bad = unsupported(g)
    print(f"DEPLOY {path.name}: {len(g.ops)} ops")
    if bad:
        print(f"  NOT SUPPORTED: {bad} (the compiler handles {len(E.OPS) + len(T.CONV_OPS)} op types)")
        return 1
    convs = [op for op in g.ops if op.type in T.CONV_OPS]
    split = {"x2": dict(Counter(op.type for op in convs)), "host": dict(Counter(op.type for op in g.ops if op not in convs))}
    print(f"  X2: {len(convs)} conv ops | host: {len(g.ops) - len(convs)} ops ({len(split['host'])} types)")
    from x2c.commands import deploy as D
    from x2c.compiler.ir_from_tflite import build_ir_from_tflite
    a1 = D.plan(build_ir_from_tflite(g, name), load_hardware(), a.llm, out / "a1_log.jsonl")
    sched = (a1.get("schedule") or {}).get("metrics") or {}
    pkgs, hw = pack_all(g, 1)
    save_cells(out / "cells.npz", pkgs)
    size = size_per_image(g, pkgs)
    print(f"  packed: {sum(p.tiles for p in pkgs.values())} X2 tiles (1-bit cells); per input: {size['mvms']:,} MVMs, "
          f"{size['compute_beats']:,} beats, about {size['host_bytes'] / 1e9:.2f} GB of host bytes")
    lat = sched.get("latency_us")
    print(f"  A1 schedule (4-bit plan, both X2 blocks): {lat / 1e6:.1f} s per input at {sched.get('clock_mhz')} MHz"
          if lat else "  A1 schedule: none")
    it = T.interpreter(path)
    x = np.load(a.input).astype(np.int8) if a.input else T.model_input(it, seed=a.random)
    res, y_tfl = verify(g, path, x, pkgs, hw, a.samples, a.random, say=lambda s: print(s, flush=True))
    meta = {str(i): {"attrs": p.attrs, "input_split_bits": p.input_split_bits,
                     "required_tdc_time_out": p.required_tdc_time_out, "tiles": p.tiles} for i, p in pkgs.items()}
    inp, outp = g.tensors[g.inputs[0]], g.tensors[g.outputs[0]]
    manifest = {"kind": KIND, "name": name, "bundle_format": BUNDLE_FORMAT,
                "deploy_args": ["deploy", *(sys.argv[1:] if argv is None else argv)],
                "model": {"path": str(path), "sha256": sha256(path), "ops": len(g.ops)},
                "input": {"shape": list(inp.shape), "dtype": inp.dtype, "scale": inp.scale, "zero_point": inp.zero_point},
                "output": {"shape": list(outp.shape), "dtype": outp.dtype, "scale": outp.scale, "zero_point": outp.zero_point},
                "split": split, "engine": {"design": "x2_engine2", "cell_bits": 1},
                "hw": {"x2": {k: hw["x2"][k] for k in ("rows", "cols", "cell_bits", "input_bits")}, "weights": hw["weights"]},
                "convs": meta, "per_input": size,
                "a1": {"final_source": a1.get("final_source"), "latency_us": sched.get("latency_us"),
                       "clock_mhz": sched.get("clock_mhz")}}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    np.savez_compressed(out / "expected.npz", input=x, output=y_tfl)
    report = {"ok": res["ok"], "checks": res, "seconds": round(time.time() - t0, 1),
              "evidence_level": "TFLite reference kernels + Python X2 models (fast model == chip bytes on samples); "
                                "NOT the configured fabric, NOT silicon"}
    (out / "report.json").write_text(json.dumps(report, indent=1, default=str))
    print(f"  bundle: {out.as_posix()}/  (manifest.json, cells.npz, expected.npz, report.json)   {report['seconds']} s")
    print(f"DEPLOYMENT {'VERIFIED' if res['ok'] else 'FAILED'}   [{report['evidence_level']}]")
    return 0 if res["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())


# ---------------------------------------------------------------- x2c run for a .tflite bundle
def run_bundle(folder, x, check_bytes=1, seed=0, say=print):
    """Run a deploy/<name> bundle on input x: per conv, the X2 (fast engine model over the bundle's cells, bytes made
    per input for sampled positions and checked); the host ops from the model file. Compared with TFLite if installed."""
    from x2c.inputs import tflite_model
    folder = Path(folder)
    man = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    path = Path(man["model"]["path"])
    if not path.is_file():
        raise FileNotFoundError(f"the model file {path} is needed for the host ops (its constants): not found")
    if sha256(path) != man["model"]["sha256"]:
        raise ValueError(f"{path} changed since the deploy (SHA-256 differs): deploy it again")
    g = tflite_model.load(path)
    hw = man["hw"]
    pkgs = load_cells(folder / "cells.npz", g, hw, man["convs"])
    conv = x2_conv(pkgs)
    t0 = time.time()
    rng = np.random.default_rng(seed)
    sampled = {"layers": 0, "exact": 0}

    def on_op(op, outs):
        if op.index in pkgs and check_bytes and hw["x2"]["cell_bits"] == 1:
            L = T.conv_layer(g, op, tensors[op.inputs[0]][0], compute=False)
            pos = np.sort(rng.choice(L["u"].shape[0], size=min(check_bytes, L["u"].shape[0]), replace=False))
            sampled["layers"] += 1
            sampled["exact"] += x2_fast.check_against_bytes(pkgs[op.index], L["u"], pos)
    tensors = {}

    def track(op, outs):
        for y, o in zip(outs, op.outputs):
            tensors[o] = np.asarray(y)
        on_op(op, outs)
    tensors[g.inputs[0]] = np.asarray(x)
    out, _, _ = E.run(g, x, None, on_op=track, conv=conv)
    y = out[g.outputs[0]]
    res = {"seconds": round(time.time() - t0, 1), "bytes_checked_layers": sampled, "output": y}
    say(f"  ran {len(g.ops)} ops: {len(pkgs)} convs on the X2 model, {len(g.ops) - len(pkgs)} on the host "
        f"({res['seconds']} s); chip bytes made for {check_bytes} position(s) per conv: "
        f"{sampled['exact']}/{sampled['layers']} layers equal the X2 model")
    try:
        it = T.run_model(T.interpreter(path), x)
    except RuntimeError:
        res["tflite"] = None
        say("  TFLite not installed: no comparison (uv run --with ai-edge-litert ...)")
        return res
    ref = it.get_tensor(g.outputs[0])
    _, arows, _ = E.run(g, x, it, anchor=E.FLOAT_OPS, conv=conv)
    res["tflite"] = {"output_values_different": int((y != ref).sum()), "output_values": int(y.size),
                     "anchored_chain_exact": not any(r["mismatches"] for r in arows)}
    say(f"  vs TFLite: {res['tflite']['output_values_different']}/{y.size} output values differ; chained with float ops "
        f"anchored: {'EXACT' if res['tflite']['anchored_chain_exact'] else 'NOT exact'}")
    return res
