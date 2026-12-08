"""Commands: eval_code_mutants, eval_epilogue, eval_mutation, eval_yolo_int8 (one function per command: main_<name>)."""
import argparse
import json
import numpy as np
import sys
import time
from collections import Counter
from pathlib import Path
from x2c import paths
import x2c.compiler.program as EP
import x2c.verification.mutation as mm
import x2c.verification.mutation as mu
import x2c.verification.tflite as T
from x2c.verification.rtl import BENCH_OPS
from x2c.verification.rtl import OPS


# ====================================================================================================
# x2c eval_code_mutants
# ====================================================================================================
_DOC_eval_code_mutants = "Mutation testing of the compiler's own Python: plant one small bug at a time, do the tests notice?\n\n    uv run --with pillow x2c eval code-mutants                      # all modules (about 1 h on 2 cores)\n    uv run --with pillow x2c eval code-mutants --module x2_fast     # one module (repeat --module for more)\n    uv run --with pillow x2c eval code-mutants --strict             # exit 1 if any bug is neither caught nor explained\n\nFor each module below, every single-change mutant (verification/mutation.py: a flipped comparison, + for -, a\nconstant +-1, a dropped minus, a negated condition, ...) is written into a throwaway copy of the project and that\nmodule's tests run there. A failing test = the bug is CAUGHT. A mutant the tests miss must be EXPLAINED in\ntests/mutation_equivalent.json (why the change cannot alter a result: a branch that cannot be reached, progress text,\na timing estimate, ...); anything else is a SURVIVOR, i.e. a missing test.\nScore = caught / (mutants - explained). Free: no API key, no network. Report: reports/code_mutants/report.json\nModules: x2_fast (fast engine model), chip_program (chip bytes), tflite_exec (INT8 executor), tflite_int8 (INT8 convs),\nbundle_repair (self-repair of deployed bundles), media (images in, pictures out), epilogue (the conv epilogue's\narithmetic: requant + table)."

OUT = paths.ROOT / "reports" / "code_mutants"


def main_eval_code_mutants(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_eval_code_mutants, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", action="append", choices=sorted(mm.MODULES), help="default: all")
    ap.add_argument("--jobs", type=int, default=None, help="copies tested in parallel (default: cores, at most 8)")
    ap.add_argument("--max", type=int, default=None, help="only the first N mutants per module (a quick look)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any mutant survived")
    ap.add_argument("--out", default=str(OUT / "report.json"))
    a = ap.parse_args(argv)
    mods = a.module or list(mm.MODULES)
    t0 = time.time()
    rows = {}
    for m in mods:
        print(f"{m}:", flush=True)
        rows[m] = mm.run__module_mutation(m, jobs=a.jobs, max_mutants=a.max, say=lambda s: print(s, flush=True))
    print(f"\n{'module':14s} {'mutants':>7s} {'caught':>7s} {'explained':>9s} {'survived':>8s} {'score':>7s}")
    for m, r in rows.items():
        print(f"{m:14s} {r['mutants']:7d} {r['caught']:7d} {r['explained']:9d} {r['survived']:8d} {r['score_percent']:6.1f}%")
        for s in r["survivors"][:20]:
            print(f"    survived  {s['key'][:110]}")
        if len(r["survivors"]) > 20:
            print(f"    ... {len(r['survivors']) - 20} more in the report")
    total = {k: sum(r[k] for r in rows.values()) for k in ("mutants", "caught", "explained", "survived")}
    total["score_percent"] = round(100 * total["caught"] / max(1, total["mutants"] - total["explained"]), 1)
    rep = {"modules": rows, "total": total, "seconds": round(time.time() - t0, 1),
           "evidence": "the project's own pytest suites on mutated copies of the source; NOT a proof of correctness"}
    from pathlib import Path
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\ntotal: {total['caught']} of {total['mutants'] - total['explained']} caught ({total['score_percent']}%), "
          f"{total['explained']} explained, {total['survived']} survived  ->  {out}")
    return 1 if a.strict and total["survived"] else 0


# ====================================================================================================
# x2c eval_epilogue
# ====================================================================================================
_DOC_eval_epilogue = "The conv epilogue on the chip (requant + SiLU in the eFPGA), on a real model, bit-exact against TFLite.\n\n    uv run --with ai-edge-litert==2.4.1 x2c eval epilogue                 # YOLO26n, BMsemi's bus image (about 1 min)\n    uv run --with ai-edge-litert==2.4.1 x2c eval epilogue --tflite m.tflite --random 3\n\nFor every conv whose whole sum fits in one X2 tile (C/groups x R x S <= 32 rows; YOLO26n: 16 of 102), on TFLite's\nown input tensor of that layer: the X2 sums of the whole layer are finished with the operator's arithmetic\n(compiler/program.py == hardware/rtl/x2_epilogue.v, tested in simulation): add c, the add-and-shift requant,\nthen the layer's table, made from the model's own LOGISTIC and MUL when the conv is followed by SiLU. The result must\nequal TFLite's tensor after the SiLU (or the conv's output) on every value.\nAlso counted: the host's read-back bytes for all convs (4 per INT32 sum and row fold) with and without the epilogue\n(1 per finished value), and the load beats the epilogue adds (its table per layer, c / M / e per tile).\nFree: no API key. Report: reports/epilogue/report.json\nEvidence: TFLite reference kernels + the operator's arithmetic (its Verilog == the same arithmetic in Icarus); the\nX2 sums are the exact INT32 sums the X2 path gives (x2c eval yolo-int8); NOT a chip build or the fabric (x2c build\n--example x2_engine2_epi measures that), NOT silicon."

OUT__eval_epilogue = paths.ROOT / "reports" / "epilogue"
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
    import x2c.compiler.x2 as xp
    rows, before, after, loads = [], 0, 0, 0
    for op in g.ops:
        if op.type not in CONVS:
            continue
        L = T.conv_layer(g, op, it.get_tensor(op.inputs[0])[0], compute=False)
        a = L["attrs"]
        _, taps, _ = xp.layer_shape(a)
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
        tiles = xp.layer_tiles({k: a[k] for k in ("K", "C", "R", "S", "groups")}, hw)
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


def main_eval_epilogue(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_eval_epilogue, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tflite", default=str(YOLO_DIR / "yolo26n_full_integer_quant.tflite"))
    ap.add_argument("--image-dir", default=str(YOLO_DIR), help="folder with bus_R/G/B_channel_640x640.txt")
    ap.add_argument("--random", type=int, metavar="SEED", help="a random INT8 input instead of the bus image")
    a = ap.parse_args(argv)
    from pathlib import Path
    from x2c.compiler.partition import load_hardware
    import x2c.frontend.sources as tflite_model
    if not Path(a.tflite).is_file():
        sys.exit(f"missing {a.tflite}")
    files = [Path(a.image_dir) / f"bus_{c}_channel_640x640.txt" for c in "RGB"]
    it = T.interpreter(a.tflite)
    if a.random is None and all(f.is_file() for f in files):
        from x2c.verification.tflite import read_image
        x, source = T.model_input(it, image=read_image(*files)), "BMsemi's bus image (640 x 640)"
    else:
        x, source = T.model_input(it, seed=a.random or 0), f"random INT8, seed {a.random or 0}"
    print(f"the conv epilogue on the chip: {Path(a.tflite).name}, input: {source}")
    t0 = time.time()
    r = check(tflite_model.load(a.tflite), T.run_model(it, x), load_hardware(), say=lambda s: print(s, flush=True))
    r.update(input=source, seconds=round(time.time() - t0, 1),
             evidence_level="TFLite reference kernels + the operator's arithmetic (== its Verilog in Icarus); NOT a chip "
                            "build or the configured fabric, NOT silicon")
    OUT__eval_epilogue.mkdir(parents=True, exist_ok=True)
    (OUT__eval_epilogue / "report.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    b = r["readback_bytes"]
    print(f"  on the chip: {r['on_chip']}/{r['convs']} convs ({r['on_chip_with_silu']} with SiLU), "
          f"{r['share_of_conv_values']} % of the conv output values; exact {r['exact_layers']}/{r['on_chip']} layers "
          f"({r['values_compared']:,d} values)")
    print(f"  read-back per image: {b['without'] / 1e6:.1f} MB -> {b['with_epilogue'] / 1e6:.1f} MB "
          f"(-{b['saved_percent']} %), plus {r['load_beats']:,d} load beats")
    print(f"{'EPILOGUE PASS' if r['ok'] else 'EPILOGUE FAIL'}  ->  {OUT__eval_epilogue / 'report.json'}")
    return 0 if r["ok"] else 1


# ====================================================================================================
# x2c eval_mutation
# ====================================================================================================
_DOC_eval_mutation = "Mutation testing of the RTL checker: bugs nobody picked.   x2c eval mutation [--op OP] [--no-prove]\n\nEvery single small change a rule can make to the reference Verilog of each A2 design (the 4 fabric operators and the\nbench designs alu8, mac8, fifo4x8: an operator, a constant, a bit index, a condition, signedness, an if that is never\ntaken) is generated automatically and judged by code:\n  killed      the checker's test vectors catch it                       -> good\n  missed      the vectors pass, but Yosys SAT finds an input where it is wrong   -> a gap in OUR tests (shown with that input)\n  equivalent  SAT proves it behaves the same for every input             -> not a bug, left out\n              (clocked designs: every input sequence for 10 cycles from reset: a BOUNDED proof)\n  invalid     does not compile / wrong ports                            -> not a behaviour bug, left out\n  unproven    vectors pass, SAT gave no verdict                         -> counted as missed\nscore = killed / (killed + missed + unproven). Free: no model, no key. Exit code 1 when anything is missed.\nReport: reports/mutation_report.json and reports/mutation_report.md"

CLASSES = ("killed", "missed", "unproven", "equivalent", "invalid")


def main_eval_mutation(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_eval_mutation, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--op", choices=sorted(OPS) + sorted(BENCH_OPS), action="append",
                    help="only this operator or design (repeatable)")
    ap.add_argument("--no-prove", action="store_true", help="skip the SAT step (survivors then count as unproven)")
    a = ap.parse_args(argv)
    t0 = time.time()

    def progress(op, i, row):
        print(f"  {op:15} #{i:<3} {row['class']:10} {row['rule']:24} {row['line'][:70]}", flush=True)
    print("mutation testing of the RTL checker (free: no model)")
    res = mu.run(ops=a.op, prove=not a.no_prove, progress=progress)

    lines = [f"{'design':15}  {'mutants':>7}  " + "  ".join(f"{c:>10}" for c in CLASSES) + f"  {'score':>6}"]
    total = Counter()
    for op, rows in res.items():
        c = Counter(r["class"] for r in rows)
        total.update(c)
        sc = mu.score(rows)
        lines.append(f"{op:15}  {len(rows):>7}  " + "  ".join(f"{c[k]:>10}" for k in CLASSES)
                     + f"  {(f'{sc:.0%}' if sc is not None else '-'):>6}")
    all_rows = [r for rows in res.values() for r in rows]
    sc = mu.score(all_rows)
    lines.append(f"{'TOTAL':15}  {len(all_rows):>7}  " + "  ".join(f"{total[k]:>10}" for k in CLASSES)
                 + f"  {(f'{sc:.0%}' if sc is not None else '-'):>6}")
    print("\n" + "\n".join(lines))
    gaps = [(op, r) for op, rows in res.items() for r in rows if r["class"] in ("missed", "unproven")]
    if gaps:
        print("\nbugs the test vectors MISSED (add a vector for each):")
        for op, r in gaps:
            print(f"  {op}: {r['line']}  -> {r.get('counterexample') or r['why']}")
    else:
        print("\nevery mutant that changes behaviour was caught by the test vectors")
    print(f"[evidence level: {mu.EVIDENCE_LEVEL}] {time.time() - t0:.0f}s")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    summary = {"score": sc, "counts": dict(total), "mutants": len(all_rows), "evidence_level": mu.EVIDENCE_LEVEL,
               "per_operator": {op: {"score": mu.score(rows), "counts": dict(Counter(r["class"] for r in rows)),
                                     "mutants": rows} for op, rows in res.items()}}
    (out / "mutation_report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "mutation_report.md").write_text(
        "# Mutation testing of the RTL checker\n\n```text\n" + "\n".join(lines) + "\n```\n\n"
        + ("Missed:\n" + "".join(f"- {op}: `{r['line']}` -> {r.get('counterexample') or r['why']}\n" for op, r in gaps)
           if gaps else "Every mutant that changes behaviour was caught.\n")
        + f"\nEvidence level: {mu.EVIDENCE_LEVEL}\n", encoding="utf-8")
    print("report: reports/mutation_report.md")
    return 1 if gaps else 0


# ====================================================================================================
# x2c eval_yolo_int8
# ====================================================================================================
_DOC_eval_yolo_int8 = "YOLO26n FULLY INT8: every convolution on the X2 path and the whole model, bit-exact against TFLite.\n\n    uv run --with ai-edge-litert==2.4.1 x2c eval yolo-int8                 # all 102 convs, BMsemi's bus image (about 1 min)\n    uv run --with ai-edge-litert==2.4.1 x2c eval yolo-int8 --rtl 6         # Ubuntu: also replay 6 layers' bytes on the engine RTL\n    uv run --with ai-edge-litert==2.4.1 x2c eval yolo-int8 --random 3      # a random INT8 input instead of the image\n\nModel: BMsemi's yolo26n_full_integer_quant.tflite (weights AND activations INT8, per-tensor activation scales), read\nin place, read-only. The model runs once in the TFLite interpreter (reference kernels, every tensor kept). Then for each\nof its 96 CONV_2D and 6 DEPTHWISE_CONV_2D layers, on the interpreter's own input tensor of that layer:\n  formula   TFLite's integer conv + requantization (verification/tflite.py) over the whole layer == TFLite's output\n  x2 4bit   the X2 path, 4-bit cells (the project's setting) == the same INT32 accumulators, at --samples positions\n  x2 1bit   the exact chip bytes (x2c package's format, 1-bit cells) on the engine model == the same accumulators\n  --rtl N   the 1-bit bytes of the N smallest layers also replayed on hardware/rtl/x2_engine2.v + the chip repo's X2\nThen the WHOLE model (verification/tflite.py: all 440 ops, the non-conv ops written as TFLite's reference kernels):\n  ops       each op on the interpreter's own inputs == its output (SOFTMAX, float32 in TFLite: +-1 allowed only where\n            our value is within 1e-4 of x.5, a rounding edge; measured 2 of 7,680,000 values)\n  anchored  the model from the input with our own tensors, SOFTMAX values from TFLite: every other op must be exact\n  chain-x2  the anchored chain with the --chain-x2 N smallest conv layers computed WHOLE by the 1-bit chip bytes\n  free      everything ours, SOFTMAX too: how many of the 300 x 6 output values differ, and are the detections the same\nTFLite's optimized and XNNPACK kernels round a few outputs differently from its reference kernels (by 1); the\nreference kernels are the target. Free: no API key. Report: reports/yolo_int8/report.json\nEvidence: TFLite reference kernels + Python X2 models (+ engine RTL with --rtl); NOT the configured fabric, NOT silicon."

YOLO_DIR = paths.BMSEMI / "projects" / "3_example_models" / "Yolo26_INT8_mac"
OUT__eval_yolo_int8 = paths.ROOT / "reports" / "yolo_int8"


def rtl_replay(path, rows, n, x, seed, say):
    """Replay the 1-bit bytes of the n layers with the fewest tiles on the engine RTL: reads == the engine model."""
    import copy
    import x2c.compiler.program as cp
    import x2c.compiler.x2 as xp
    from x2c.compiler.partition import load_hardware
    from x2c.commands.deploy import Replay, engine_x2_config
    import x2c.frontend.sources as tflite_model
    g = tflite_model.load(path)
    it = T.run_model(T.interpreter(path), x)
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 1
    cfg = engine_x2_config()
    (OUT__eval_yolo_int8 / "sim").mkdir(parents=True, exist_ok=True)
    sim = Replay(OUT__eval_yolo_int8 / "sim", cfg)
    ops = {op.index: op for op in g.ops}
    out = []
    for r in sorted(rows, key=lambda r: r["x2_1bit"]["tiles"])[:n]:
        op = ops[r["op"]]
        L = T.conv_layer(g, op, it.get_tensor(op.inputs[0])[0])
        pkg = xp.pack_layer("layer", {k: L["attrs"][k] for k in ("K", "C", "R", "S", "groups")}, L["w"], hw)
        P = L["u"][np.sort(np.random.default_rng(seed).choice(L["u"].shape[0], size=2, replace=False))]
        prog = cp.layer_program(pkg, P, blocks=cp.BUILT_ENGINE_BLOCKS)      # the RTL engine: 2 crossbars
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
    import x2c.frontend.sources as tflite_model
    import x2c.verification.tflite as E
    g = tflite_model.load(path)
    it = T.run_model(T.interpreter(path), x)
    o = g.outputs[0]
    rows = E.check_ops(g, it, evidence_dir=OUT__eval_yolo_int8 / "mismatch")
    exact = [r for r in rows if not r.get("error") and not r["mismatches"]]
    edges = [r for r in rows if r.get("rounding_edges_only")]
    wrong = [r for r in rows if r not in exact and r not in edges]
    say(f"  op by op on TFLite's own inputs: {len(exact)}/{len(rows)} ops exact"
        + (f", {len(edges)} SOFTMAX with {sum(r['mismatches'] for r in edges)} of {sum(r['values'] for r in edges)} "
           f"values +-1 at float rounding edges" if edges else "")
        + (f"; WRONG: {wrong[:2]} (inputs saved in {(OUT__eval_yolo_int8 / 'mismatch').relative_to(paths.ROOT).as_posix()}/)" if wrong else ""))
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


def main_eval_yolo_int8(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_eval_yolo_int8, formatter_class=argparse.RawDescriptionHelpFormatter)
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
        from x2c.verification.tflite import read_image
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
    OUT__eval_yolo_int8.mkdir(parents=True, exist_ok=True)
    (OUT__eval_yolo_int8 / "report.json").write_text(json.dumps(r, indent=1, default=str), encoding="utf-8")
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
    print(f"report: {(OUT__eval_yolo_int8 / 'report.json').relative_to(paths.ROOT).as_posix()}")
    return 0 if r["ok"] else 1
