"""x2c mapped: run a model's layers on the X2 crossbars exactly as its mapping file says (G90).

Every model comes with a mapping file in the team's MAESTRO-style format (config/mappings/<model>.m, or <model>.m next
to its .tflite, or --mapping FILE). Layer i of the file = matrix op i of the model (conv, depthwise, fully connected,
transposed conv); x2c mapping checks that first.

    x2c mapped yolo26n                          # every layer, the team's bus.jpg
    x2c mapped yolo26n --layers 1               # one layer (x2c layer is the same, for YOLO26n)
    x2c mapped path/to/model.tflite --layers 1-10,20 --image pic.jpg --mapping path/to/model.m

For each layer: its filters_per_pe filters go on each PE; a PE is packed on 32 x 32 crossbars (4-bit cells; more than
one when it has more than 32 input rows or more than 8 filters); the layer's crossbars are numbered 0.. within the
hardware's crossbars (hw x2.blocks, 512: x2c chip config --crossbars N), in waves when a layer needs more. Every output
position goes through the X2 model (bit-level X2 for up to 5 layers, else the equivalent fast model; --x2 bit|fast),
the host adds the zero-point correction and bias and requantises, and the result is compared value by value with
TFLite's output of that layer, from TFLite's input to it. Every layer exact and the other ops TFLite's own: the model's
output is TFLite's.

Writes deploy/<model>/mapped/report.json (every layer) and, for up to 5 layers, deploy/<model>/layers/layer<N>/
(report, output, feature maps, crossbar cells, input). Evidence: x2c's X2 model and TFLite; NOT silicon.
"""
import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

from x2c import paths

BUS = "projects/2_building_blocks/TCAM_Search_FPGA/zcu106_tcam_rag_flow/deploy/tcam_yolo_shared_pe/bus.jpg"
EVIDENCE = "x2c's X2 model (32 x 32 crossbars, 4-bit cells) per the model's mapping file, checked against TFLite; NOT silicon"
SAVE_UP_TO = 5


def parse_layers(spec, n):
    """'all' | '3' | '1-10,20' -> sorted 1-based layer numbers within 1..n."""
    if spec in (None, "", "all"):
        return list(range(1, n + 1))
    out = set()
    for part in str(spec).split(","):
        part = part.strip()
        lo, _, hi = part.partition("-")
        if not lo.isdigit() or (hi and not hi.isdigit()):
            raise SystemExit(f"--layers {spec!r}: use all, N, N-M or a list like 1-10,20")
        a, b = int(lo), int(hi or lo)
        if not 1 <= a <= b <= n:
            raise SystemExit(f"--layers {spec!r}: the mapping file has layers 1..{n}")
        out.update(range(a, b + 1))
    return sorted(out)


def model_file(model):
    from x2c.frontend.bmsemi_models import TEAM_TFLITE
    if model in TEAM_TFLITE:
        return model, paths.BMSEMI / TEAM_TFLITE[model]
    p = Path(model)
    if p.suffix != ".tflite" or not p.is_file():
        raise SystemExit(f"{model}: give a team model name ({', '.join(TEAM_TFLITE)}) or an INT8 .tflite file")
    return p.stem, p


def model_input(g, it, image, name):
    """A picture -> the model's INT8 input: YOLO-style letterbox for a 640 x 640 x 3 detector, else resized."""
    from x2c import media
    from x2c.commands.deploy import picture_input
    img = media.load_image(image)
    shape = list(it.get_input_details()[0]["shape"])
    if shape[1:] == [640, 640, 3] and "yolo" in name.lower():
        boxed, _ = media.letterbox(img, 640)
        return media.yolo_input(boxed), boxed
    x = picture_input(img, shape)
    return x, (x[0].astype(np.int16) + 128).astype(np.uint8).squeeze()


def feature_grid(y, n=16):
    """The first n output channels side by side (4 per row), each scaled to 0..255."""
    H, W = y.shape[:2]
    n, cols = min(n, y.shape[2]), 4
    rows = math.ceil(n / cols)
    grid = np.full((rows * (H + 4), cols * (W + 4)), 255, dtype=np.uint8)
    for k in range(n):
        f = y[..., k].astype(np.int64)
        f = ((f - f.min()) * 255 // max(1, int(f.max() - f.min()))).astype(np.uint8)
        r, c = divmod(k, cols)
        grid[r * (H + 4) + 2:r * (H + 4) + 2 + H, c * (W + 4) + 2:c * (W + 4) + 2 + W] = f
    return grid


def fault_sums(fault, A, B):
    """A planted X2 bug (verification/x2_checks: fn(A, B) -> {"output"}) on one fold's matrix product, computed exactly
    with NumPy instead of BMsemi's per-row simulator (the same values, fast enough for a whole YOLO26n layer)."""
    import x2c.verification.x2_checks as F
    real = F.x2_matmul_report
    F.x2_matmul_report = lambda a, b: {"output": np.asarray(a, dtype=np.float64) @ np.asarray(b, dtype=np.float64)}
    want = (np.shape(A)[0], np.shape(B)[1])
    try:
        try:
            o = np.rint(np.asarray(fault(A, B)["output"], dtype=np.float64)).astype(np.int64)
        except ValueError:          # the bug breaks the product itself (shapes no longer fit): every value is wrong
            return np.asarray(A, dtype=np.int64) @ np.asarray(B, dtype=np.int64) + 1
        # a bug that changes the shape (e.g. a transposed result): the values land in the wrong places
        return o if o.shape == want else np.resize(o.reshape(-1), want)
    finally:
        F.x2_matmul_report = real


def run_layer(g, op, Lm, it, hw, x2="bit", x_in=None, y_ref=None, fault=None, keep=None):
    """One layer as its mapping says. Returns (report row, output int8, {crossbar name: cells}).
    x_in: the layer's input (H, W, C) int8 (default: TFLite's tensor, from the interpreter `it`); y_ref: the output to
    compare with (default TFLite's; None with an x_in of your own and no `it` = no comparison). fault: a planted X2 bug
    applied to every fold's product (x2c flow --plant-bug, A4's self-check). keep: a dict that gets "acc" (the
    crossbar accumulators, P x K, before zero-point correction and bias) and "golden_acc" (the same, exact integers)."""
    import x2c.compiler.x2 as xp
    import x2c.verification.tflite as T
    if x_in is None:
        src = op.inputs[2] if op.type == "TRANSPOSE_CONV" else op.inputs[0]
        x_in = it.get_tensor(src)
        if y_ref is None:
            y_ref = np.asarray(it.get_tensor(op.outputs[0]))
    x_in = np.asarray(x_in)
    x_in = x_in[0] if x_in.ndim == 4 else x_in
    if y_ref is not None:
        y_ref = np.asarray(y_ref)
        if y_ref.ndim == 4 and y_ref.shape[0] == 1:
            y_ref = y_ref[0]                                    # one picture: (H, W, K)
    Lh = T.conv_layer(g, op, x_in, compute=False)           # host side: patches, bias, requantisation (as the deploy)
    attrs, W, u = Lh["attrs"], Lh["w"], Lh["u"]
    K, groups = attrs["K"], attrs["groups"]
    Kg = K // groups
    per = Lm["filters_per_pe"]
    if groups > 1:
        per = max(Kg, per // Kg * Kg)                          # a PE holds whole groups (depthwise: 1 filter each)
    sums, gold, pes, cells, t0 = [], [], [], {}, time.time()
    nb = hw["x2"]["blocks"]
    fab = int(hw["x2"].get("fabric_bels") or 2)                 # the crossbars on the fabricated chip (G92)
    rf, cluster = Lm["row_fold"], Lm["cluster"]
    run_one = (lambda pkg, uu: xp.run_layer(pkg, uu)[0]) if x2 == "bit" else xp.layer_sums
    slot = 0                                                    # crossbar slots in use at once, over all PEs
    for p in range(math.ceil(K / per)):
        lo, hi = p * per, min(K, (p + 1) * per)
        n = hi - lo
        folds = []
        if groups == 1:
            # the file's dataflow: the PE's input rows in folds of row_fold rows; `cluster` folds at once (one per PE of
            # the cluster), the rest as C waves on the same crossbars, reprogrammed; partial sums added
            taps = u.shape[2]
            wf = W[lo:hi].reshape(n, taps)
            for f in range(math.ceil(taps / rf)):
                a0, a1 = f * rf, min(taps, (f + 1) * rf)
                a = {"K": n, "C": a1 - a0, "R": 1, "S": 1, "groups": 1}
                folds.append((f, xp.pack_layer(f"{Lm['name']}_PE{p}_fold{f}", a, wf[:, a0:a1, None, None], hw), u[:, :, a0:a1]))
        else:                                                   # depthwise: each filter its own channel, one fold
            a = {k: attrs[k] for k in ("R", "S")}
            a.update(K=n, C=n // Kg, groups=n // Kg)
            folds.append((0, xp.pack_layer(f"{Lm['name']}_PE{p}", a, W[lo:hi], hw), u[:, lo // Kg:hi // Kg]))
        total = np.zeros((u.shape[0], n), dtype=np.int64)
        exact = np.zeros((u.shape[0], n), dtype=np.int64)
        fold_w = []                                             # each fold's weights as a matrix (rows x filters)
        if groups == 1:
            for f in range(len(folds)):
                a0, a1 = f * rf, min(u.shape[2], (f + 1) * rf)
                fold_w.append(W[lo:hi].reshape(n, -1)[:, a0:a1].T)
        tiles_per_fold = max(len(pk.cells) for _, pk, _ in folds)
        width = min(cluster, len(folds)) * tiles_per_fold        # this PE's crossbars at once
        ids, weak, nz, rows_used = [], [], [], []
        for f, pk, uu in folds:
            if groups == 1:
                A, B = np.asarray(uu)[:, 0, :].astype(np.int64), fold_w[f].astype(np.int64)
                exact += A @ B
                total += fault_sums(fault, A, B) if fault else np.asarray(run_one(pk, uu), dtype=np.int64)
            else:                                               # depthwise: one channel per filter
                for c in range(n):
                    A = np.asarray(uu)[:, c // Kg, :].astype(np.int64)
                    B = W[lo + c].reshape(-1, 1).astype(np.int64)
                    exact[:, c:c + 1] += A @ B
                    if fault:
                        total[:, c:c + 1] += fault_sums(fault, A, B)
                if not fault:
                    total += np.asarray(run_one(pk, uu), dtype=np.int64)
            base = slot + (f % max(1, min(cluster, len(folds)))) * tiles_per_fold
            for t, c in enumerate(pk.cells):
                cid = (base + t) % nb
                if f < max(1, min(cluster, len(folds))):
                    ids.append(cid)
                cells[f"PE{p}_fold{f}_crossbar{cid}"] = np.asarray(c).astype(np.uint8)
                c0 = np.asarray(c)
                nz.append(int((c0 != 0).sum()))
                weak.append(int(((c0 == 14) | (c0 == 15)).sum()))
            rows_used.append(int(sum(e[5] for tile in pk.placement for e in tile)))
        slot += width
        sums.append(total)
        gold.append(exact)
        pes.append({"pe": p, "filters": [lo, hi - 1], "crossbars": ids, "folds": len(folds),
                    "folds_at_once": max(1, min(cluster, len(folds))),
                    "waves": math.ceil(len(folds) / max(1, min(cluster, len(folds)))),
                    "rows_per_fold": rows_used[:4] + (["..."] if len(rows_used) > 4 else []),
                    "cells_nonzero": sum(nz), "cells_programmed_per_wave_max": max(nz) if nz else 0,
                    "weak_cells_14_15": sum(weak) if hw["x2"]["cell_bits"] == 4 else None,
                    "input_passes": -(-8 // folds[0][1].input_split_bits)})
    acc = np.concatenate(sums, axis=1)
    if keep is not None:
        keep["acc"], keep["golden_acc"] = acc, np.concatenate(gold, axis=1)
    corr = -(128 + Lh["zp_in"]) * W.reshape(K, -1).sum(axis=1) + Lh["bias"]
    y = T.requantize(Lh, acc + corr).astype(np.int8)
    if y_ref is not None:
        y = y.reshape(y_ref.shape)
        differ = int((y != y_ref).sum())
    else:                                                       # no reference given: compare with the exact integers
        y_gold = T.requantize(Lh, np.concatenate(gold, axis=1) + corr).astype(np.int8)
        differ = int((y != y_gold).sum())
        shape = tuple(Lh["out_shape"])
        y = y.reshape(shape[1:] if len(shape) == 4 and shape[0] == 1 else shape)
    used = slot                                                 # crossbars in use at once (all PEs, one wave)
    waves = max(x["waves"] for x in pes)
    row = {"layer": None, "name": Lm["name"], "model_op": op.index, "op_type": op.type,
           "shape": {k: Lm[k] for k in ("K", "C", "R", "S", "Y", "X", "stride")},
           "mapping": {k: Lm[k] for k in ("filters_per_pe", "k_groups", "row_fold", "c_folds", "c_waves", "cluster", "cost_cycles")},
           "filter_groups": len(pes), "pes": sum(x["folds_at_once"] for x in pes), "crossbars": used,
           "file_crossbars": Lm["k_groups"] * Lm["cluster"] * math.ceil(Lm["row_fold"] / hw["x2"]["rows"]),
           "c_waves": waves, "fits": used <= nb,
           "crossbar_rounds": math.ceil(used / nb),
           # G92: a PE is a job of the mapping file, not silicon. pe_jobs = filter groups x C folds; the fabricated chip
           # has hw x2.fabric_bels crossbars (2), so every job takes its turn on them: rounds counted in x2c's 32 x 32 units
           "pe_jobs": Lm["k_groups"] * Lm["c_folds"], "fabricated_crossbars": fab,
           "rounds_on_fabricated_chip": math.ceil(used * waves / fab), "per_pe": pes,
           "positions": int(u.shape[0]), "output_shape": list(y.shape), "output_values": int(y.size),
           "output_range": [int(y.min()), int(y.max())], "differs_from_tflite": differ, "exact": differ == 0,
           "x2_model": x2, "seconds": round(time.time() - t0, 1)}
    return row, y, cells


def run(model="yolo26n", layers="all", image=None, mapping=None, x2="auto", out=None, save=None):
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    import x2c.verification.tflite as T
    from x2c.compiler.partition import load_hardware

    name, tfl = model_file(model)
    mpath = M.mapping_for(model if model.endswith(".tflite") else name, mapping)
    if mpath is None:
        raise SystemExit(f"no mapping file for {name}: put it at config/mappings/{name}.m, next to the .tflite, or "
                         "pass --mapping FILE")
    g = S.load(tfl)
    m = M.load(mpath)
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 4
    errs, totals, findings = M.check(m, hw["x2"]["blocks"])
    mism = M.match(g, m["layers"])
    if errs or mism:
        raise SystemExit(f"{mpath.name} cannot run {name} as it is: " + "; ".join((errs + mism)[:4]))
    chosen = parse_layers(layers, len(m["layers"]))
    if x2 == "auto":
        x2 = "bit" if len(chosen) <= SAVE_UP_TO else "fast"
    save = len(chosen) <= SAVE_UP_TO if save is None else save

    img_path = Path(image) if image else paths.BMSEMI / BUS
    it = T.interpreter(str(tfl))
    x, shown = model_input(g, it, img_path, name)
    T.run_model(it, x)
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    out = Path(out or paths.ROOT / "deploy" / name)
    rows, t0 = [], time.time()
    for n in chosen:
        row, y, cells = run_layer(g, ops[n - 1], m["layers"][n - 1], it, hw, x2)
        row["layer"] = n
        rows.append(row)
        waves = "" if row["c_waves"] == 1 else f", {row['c_waves']} C waves"
        waves += "" if row["fits"] else f", {row['crossbar_rounds']} rounds of {hw['x2']['blocks']}"
        note = "" if row["crossbars"] == row["file_crossbars"] else f" (file: {row['file_crossbars']})"
        print(f"  layer {n:3} {row['name']:22} {row['op_type']:18} {row['pes']:3} PEs at once, {row['pe_jobs']:4} PE jobs"
              f" | {row['rounds_on_fabricated_chip']:5} rounds on the {row['fabricated_crossbars']} fabricated crossbars{waves}"
              f" | {row['positions']:7,} positions | {'exact' if row['exact'] else str(row['differs_from_tflite']) + ' values differ'}"
              f" ({row['seconds']} s)", flush=True)
        if save:
            d = out / "layers" / f"layer{n}"
            d.mkdir(parents=True, exist_ok=True)
            np.save(d / "output_int8.npy", y)
            np.savez_compressed(d / "crossbar_cells.npz", **cells)
            from PIL import Image
            Image.fromarray(np.asarray(shown)).save(d / "input.png")
            files = ["report.json", "output_int8.npy", "crossbar_cells.npz", "input.png"]
            if y.ndim == 3:
                Image.fromarray(feature_grid(y)).save(d / "feature_maps.png")
                files.append("feature_maps.png")
            (d / "report.json").write_text(json.dumps({"model": name, "input": f"{img_path.name}", **row, "files": files,
                                                       "evidence_level": EVIDENCE}, indent=1) + "\n", encoding="utf-8")
    rep = {"model": name, "tflite": str(tfl), "mapping": str(mpath), "input": img_path.name,
           "crossbars_hardware": hw["x2"]["blocks"], "cell_bits": 4, "x2_model": x2, "layers_run": len(rows),
           "layers_in_file": len(m["layers"]), "exact_layers": sum(r["exact"] for r in rows),
           "all_exact": all(r["exact"] for r in rows),
           "max_crossbars_one_layer": max(r["crossbars"] for r in rows),
           "pes_planned": hw["x2"]["blocks"], "max_pes_at_once": max(r["pes"] for r in rows),
           "pe_jobs_total": sum(r["pe_jobs"] for r in rows), "fabricated_crossbars": rows[0]["fabricated_crossbars"],
           "max_rounds_on_fabricated_chip": max(r["rounds_on_fabricated_chip"] for r in rows),
           "rounds_on_fabricated_chip_total": sum(r["rounds_on_fabricated_chip"] for r in rows), "layers_over_crossbars": sum(not r["fits"] for r in rows),
           "layers_with_c_waves": sum(r["c_waves"] > 1 for r in rows),
           "layers_more_crossbars_than_file": [r["layer"] for r in rows if r["crossbars"] > r["file_crossbars"]],
           "output_values": sum(r["output_values"] for r in rows), "differs_from_tflite": sum(r["differs_from_tflite"] for r in rows),
           "file_totals": totals, "file_findings": findings, "seconds": round(time.time() - t0, 1), "layers": rows,
           "evidence_level": EVIDENCE}
    (out / "mapped").mkdir(parents=True, exist_ok=True)
    (out / "mapped" / "report.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    return rep, out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", nargs="?", default="yolo26n", help="a team model name (yolo26n) or an INT8 .tflite file")
    ap.add_argument("--layers", default="all", help="all (default), N, N-M or a list like 1-10,20 (file numbering)")
    ap.add_argument("--mapping", default=None, help="the mapping file (default: config/mappings/<model>.m or next to the .tflite)")
    ap.add_argument("--image", default=None, help="input picture (default: the team's bus.jpg)")
    ap.add_argument("--x2", choices=("auto", "bit", "fast"), default="auto",
                    help="bit = the bit-level X2 model, fast = the equivalent vectorised one (auto: bit for up to 5 layers)")
    ap.add_argument("--out", default=None, help="output folder (default deploy/<model>)")
    a = ap.parse_args(argv)
    try:
        rep, out = run(a.model, a.layers, a.image, a.mapping, a.x2, a.out)
    except ModuleNotFoundError as e:
        sys.exit(f"{e}: run it as  uv run --with ai-edge-litert==2.4.1 --with pillow x2c mapped ...")
    print(f"{'EXACT' if rep['all_exact'] else 'NOT EXACT'}: {rep['exact_layers']} of {rep['layers_run']} layers of {rep['model']} "
          f"exact ({rep['differs_from_tflite']} of {rep['output_values']:,} values differ from TFLite) | busiest layer "
          f"{rep['max_pes_at_once']} PEs at once of {rep['pes_planned']} planned, {rep['pe_jobs_total']:,} PE jobs in all | on the "
          f"{rep['fabricated_crossbars']} fabricated crossbars: {rep['rounds_on_fabricated_chip_total']:,} rounds in all, up to "
          f"{rep['max_rounds_on_fabricated_chip']:,} in one layer"
          + f", {rep['layers_with_c_waves']} layers reprogram in C waves"
          + (f", {len(rep['layers_more_crossbars_than_file'])} layers need more rows per PE than the file counts "
             "(depthwise/grouped: each filter reads its own inputs)" if rep["layers_more_crossbars_than_file"] else "")
          + f" | {rep['seconds']} s | {out / 'mapped' / 'report.json'} [{EVIDENCE}]")
    return 0 if rep["all_exact"] else 1
