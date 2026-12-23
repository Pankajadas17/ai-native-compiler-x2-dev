"""Commands: sim_x2, sim_pack, sim_recombine, sim_engine2, sim_layers (one function per command: main_<name>); the engine model helpers."""
import argparse
import copy
import json
import numpy as np
import shutil
import subprocess
import time
import zlib
from pathlib import Path
from x2c import paths
from x2c.chip.flow import ChipRepo
from x2c.chip.flow import INPUT_FILES
from x2c.chip.x2 import all_scenarios
from x2c.chip.x2 import compare
from x2c.chip.x2 import parse_log
from x2c.chip.x2 import Scenario
from x2c.chip.x2 import write_results
from x2c.chip.x2 import write_vectors
from x2c.chip.x2 import X2Config
import x2c.compiler.x2 as xp
from x2c.compiler.ir import MATRIX_OPS
from x2c.compiler.partition import load_hardware
from x2c.verification.rtl import golden_x2_acc_step


# ====================================================================================================
# x2c sim_x2
# ====================================================================================================
_DOC_x2 = "Check the X2 golden model against the BM Labs X2 behavioral model (Icarus Verilog).\n\nUbuntu terminal (needs iverilog/vvp on PATH):\n    x2c sim x2 --sim\nAny terminal (re-compare logs already in the output folder, no simulator):\n    x2c sim x2\n\nWrites only to the output folder (default chip_build/x2_check). The chip repo is\nread (the behavioral model source is passed to iverilog) and fingerprinted before\nand after; the run fails if anything in it changed."

ROOT = paths.ROOT


TB = ROOT / "hardware" / "verify" / "x2_vector_tb.sv"
OUT = ROOT / "chip_build" / "x2_check"


def simulate(repo, out, scenarios):
    for tool in ("iverilog", "vvp"):
        if not shutil.which(tool):
            raise SystemExit(f"{tool} not found on PATH (run this in the Ubuntu terminal after the export line)")
    model = repo.path(INPUT_FILES["x2_behavioral"])
    vvp = out / "x2_tb.vvp"
    cmd = ["iverilog", "-g2012", "-o", str(vvp), str(model), str(TB)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    (out / "compile.log").write_text(r.stdout + r.stderr)
    if r.returncode != 0:
        raise SystemExit(f"iverilog failed (see {out / 'compile.log'}):\n{r.stderr[-2000:]}")
    timings = {}
    for sc in scenarios:
        t0 = time.time()
        r = subprocess.run(["vvp", "-n", str(vvp), f"+VECTORS={out / (sc.name + '.vec')}",
                            f"+LOG={out / (sc.name + '.sim.txt')}", *getattr(sc, "plusargs", ())], capture_output=True, text=True)
        (out / (sc.name + ".vvp.txt")).write_text(r.stdout + r.stderr)
        timings[sc.name] = round(time.time() - t0, 1)
        print(f"  simulated {sc.name:22s} {timings[sc.name]:6.1f} s")
    return timings


def main_x2(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="run Icarus (Ubuntu); otherwise only compare")
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--repo")
    a = ap.parse_args(argv)

    repo = ChipRepo(a.repo)
    before = repo.tree_fingerprint()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    scenarios = all_scenarios()
    for sc in scenarios:
        write_vectors(out / (sc.name + ".vec"), sc)
        write_results(out / (sc.name + ".expected.txt"), sc.expected())

    timings = simulate(repo, out, scenarios) if a.sim else {}

    reports = []
    for sc in scenarios:
        log = out / (sc.name + ".sim.txt")
        if not log.is_file():
            reports.append({"scenario": sc.name, "pass": False,
                            "bench_problems": ["no simulator log: run with --sim in the Ubuntu terminal"]})
            continue
        rep = compare(sc, log.read_text())
        rep["sim_seconds"] = timings.get(sc.name)
        reports.append(rep)

    untouched = before == repo.tree_fingerprint()
    summary = {"chip_repo_read_only": untouched, "source": repo.provenance()["input_digest"],
               "all_pass": untouched and all(r["pass"] for r in reports), "scenarios": reports}
    (out / "report.json").write_text(json.dumps(summary, indent=2) + "\n")

    print(f"{'scenario':22s} {'beats':>6s} {'results':>15s} {'cycles':>8s}  verdict")
    for r in reports:
        res = f"{r.get('simulated_results', '-')}/{r.get('expected_results', '-')}"
        print(f"{r['scenario']:22s} {r.get('beats', '-'):>6} {res:>15s} {str(r.get('cycles', '-')):>8s}  "
              f"{'PASS' if r['pass'] else 'FAIL'}")
        n = r.get("numeric_check")
        if n:
            print(f"{'':22s} numeric: {n['what']}: {n['ok']} ({n['values']} values, max {n['max_value']})")
        for m in r.get("mismatches", [])[:3]:
            print(f"{'':22s} result #{m['index']}: expected {m['expected']} | simulated {m['simulated']}")
        for p in r.get("bench_problems", [])[:3]:
            print(f"{'':22s} problem: {p}")
    print(f"chip repo read-only: {untouched}")
    print(f"X2 CHECK: {'PASS' if summary['all_pass'] else 'FAIL'}  (report: {out / 'report.json'})")
    return 0 if summary["all_pass"] else 1


# ====================================================================================================
# x2c sim_pack
# ====================================================================================================
_DOC_pack = "Check X2 packing end to end: pack layers, run the command streams, rebuild the outputs, compare with NumPy.\n\nAny terminal (Python models only):\n    x2c sim pack\nUbuntu terminal (also runs the 1-bit command streams on the BM Labs X2 behavioral model in Icarus):\n    x2c sim pack --sim\n\nLayers: the synthetic tiny-MobileNetV2 shapes (conv, depthwise, pointwise, linear) with random INT8 weights and\nrandom uint8 inputs (seeded). 4-bit cells (the configured decision) run on MultiLevelX2 only; 1-bit cells run on\nthe chip-semantics golden model and, with --sim, on the chip repo's own X2 model.\nWrites only to chip_build/x2_pack/."



OUT__pack = ROOT / "chip_build" / "x2_pack"
LAYERS = {  # name: (K, C, R, S, groups)  -- the synthetic tiny-MobileNetV2 shapes used by tests/test_chip.py
    "conv": (8, 3, 3, 3, 1), "dw": (8, 8, 3, 3, 8), "pw": (16, 8, 1, 1, 1), "fc": (10, 16, 1, 1, 1)}


def attrs(k):
    K, C, R, S, g = LAYERS[k]
    return {"K": K, "C": C, "R": R, "S": S, "groups": g}


def make_data(k, positions, seed):
    a = attrs(k)
    g, taps, outs = xp.layer_shape(a)
    rng = np.random.default_rng(seed)
    W = rng.integers(-128, 128, size=(a["K"], a["C"] // g, a["R"], a["S"]))
    X = rng.integers(0, 256, size=(positions, g, taps))
    return a, W, X


def stream_for_sim(pkg, X):
    """Full 1-bit command stream for one block (program tile, compute every position, next tile), plus a map
    telling which simulator results belong to which (position, tile, slice)."""
    beats, plan, state = [], [], np.zeros_like(pkg.cells[0])
    n_slices = -(-8 // pkg.input_split_bits)
    for ti in range(pkg.tiles):
        prog = xp.program_commands(pkg, ti, state)
        beats += prog
        plan += [("program", None)] * len(prog)            # each SET/RESET returns one readback result
        state = pkg.cells[ti].copy()
        for p in range(X.shape[0]):
            for si in range(n_slices):
                beats += xp.compute_beats(pkg, ti, X[p], si)
                plan.append(("compute", (p, ti, si)))      # all_columns COMPUTE returns 32 results
    return beats, plan


def rebuild_from_results(pkg, X, plan, results, cols):
    counts = counts_from_results(pkg, X, plan, results, cols)
    return np.stack([np.concatenate(xp.recombine(pkg, counts[p])) for p in range(X.shape[0])])


def counts_from_results(pkg, X, plan, results, cols):
    """Simulator results in stream order -> per position {(tile, slice): 32 column counts}."""
    counts = [dict() for _ in range(X.shape[0])]
    i = 0
    for kind, key in plan:
        if kind == "program":
            i += 1
            continue
        chunk = results[i:i + cols]
        i += cols
        col = [0] * cols
        for r in chunk:
            col[r.col] = r.count
        p, ti, si = key
        counts[p][(ti, si)] = col
    if i != len(results):
        raise ValueError(f"simulator returned {len(results)} results, the stream implies {i}")
    return counts


def main_pack(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true", help="also run the 1-bit streams on the BM Labs X2 model (Ubuntu)")
    ap.add_argument("--positions", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(OUT__pack))
    a = ap.parse_args(argv)
    hw4 = load_hardware()
    hw1 = copy.deepcopy(hw4); hw1["x2"]["cell_bits"] = 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rows, ok = [], True
    repo = vvp = None
    if a.sim:
        for tool in ("iverilog", "vvp"):
            if not shutil.which(tool):
                raise SystemExit(f"{tool} not on PATH (Ubuntu terminal, after the export line)")
        repo = ChipRepo()
        before = repo.tree_fingerprint()
        vvp = out / "x2_tb.vvp"
        r = subprocess.run(["iverilog", "-g2012", "-o", str(vvp), str(repo.path(INPUT_FILES["x2_behavioral"])), str(TB)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("iverilog failed:\n" + r.stderr[-2000:])
    print(f"{'layer':5s} {'cells':6s} {'tiles':>5s} {'TDC>=':>5s} {'prog cmds':>9s} {'computes':>8s}  python model  BM X2 model (Icarus)")
    for i, k in enumerate(LAYERS):
        at, W, X = make_data(k, a.positions, a.seed + i)
        ref = xp.reference(W, X, at)
        for label, hw in (("4-bit", hw4), ("1-bit", hw1)):
            pkg = xp.pack_layer(k, at, W, hw)
            y, st = xp.run_layer(pkg, X)
            py_ok = bool(np.array_equal(y, ref)) and pkg.tiles == xp.layer_tiles(at, hw)
            sim = "-"
            if a.sim and label == "1-bit":
                beats, plan = stream_for_sim(pkg, X)
                sc = Scenario(f"pack_{k}", "packed layer", X2Config(tdc_time_out=pkg.required_tdc_time_out), beats)
                vec, log = out / f"pack_{k}.vec", out / f"pack_{k}.sim.txt"
                write_vectors(vec, sc)
                subprocess.run(["vvp", "-n", str(vvp), f"+VECTORS={vec}", f"+LOG={log}"], capture_output=True, text=True)
                rep = compare(sc, log.read_text())
                sim_y = rebuild_from_results(pkg, X, plan, parse_log(log.read_text())[0], hw["x2"]["cols"])
                sim_ok = rep["pass"] and bool(np.array_equal(sim_y, ref))
                sim = f"{'PASS' if sim_ok else 'FAIL'} ({rep['simulated_results']} results, {rep['cycles']} cycles)"
                ok &= sim_ok
            ok &= py_ok
            rows.append({"layer": k, "cells": label, "tiles": pkg.tiles, "required_tdc_time_out": pkg.required_tdc_time_out,
                         "python_exact": py_ok, "sim": sim, **st})
            print(f"{k:5s} {label:6s} {pkg.tiles:5d} {pkg.required_tdc_time_out:5d} {st['program_commands']:9d} "
                  f"{st['computes']:8d}  {'PASS' if py_ok else 'FAIL':12s}  {sim}")
    if a.sim:
        untouched = before == repo.tree_fingerprint()
        print(f"chip repo read-only: {untouched}")
        ok &= untouched
    (out / "report.json").write_text(json.dumps({"all_pass": ok, "rows": rows}, indent=2) + "\n")
    print(f"X2 PACK CHECK: {'PASS' if ok else 'FAIL'}  (outputs == NumPy for every layer and cell size)")
    return 0 if ok else 1


# ====================================================================================================
# x2c sim_recombine
# ====================================================================================================
_DOC_recombine = "Recombiner check: X2 counts -> eFPGA recombiner RTL -> layer outputs, compared with NumPy.\n\nAny terminal (Python model of the recombiner steps only):\n    x2c sim recombine\nUbuntu terminal (also simulates hardware/rtl/x2_recombiner.v in Icarus):\n    x2c sim recombine --sim\n\nCounts come from two sources:\n  * 4-bit cells: MultiLevelX2 (the 4-bit decision model) running the packed command stream\n  * 1-bit cells: the BM Labs X2 behavioral model's own results (Icarus logs recorded by the packing check,\n    tests/fixtures/x2_pack/), so this links the chip's X2 model to the recombiner RTL\nWrites only to chip_build/x2_recombine/."



OUT__recombine = ROOT / "chip_build" / "x2_recombine"
RTL = ROOT / "hardware" / "rtl" / "x2_recombiner.v"
TB__recombine = ROOT / "hardware" / "verify" / "x2_recombiner_tb.v"
RECORDED = ROOT / "tests" / "fixtures.zip"     # recorded Icarus runs of the packing check (x2_pack/pack_<layer>.sim.txt)


def recorded_pack_log(layer):
    import zipfile
    with zipfile.ZipFile(RECORDED) as z:
        return z.read(f"x2_pack/pack_{layer}.sim.txt").decode()


def stimulus(steps_per_position):
    """[[steps per output] per position] -> stimulus text (clear, steps, read) and expected order of reads."""
    lines = []
    for per_out in steps_per_position:
        for steps in per_out:
            lines.append("C")
            lines += [f"S {c} {s} {n}" for c, s, n in steps]
            lines.append("R")
    return "\n".join(lines) + "\n"


def python_model(steps_per_position):
    """Runs the steps through golden_x2_acc_step (the operator's golden model in rtl_check)."""
    out = []
    for per_out in steps_per_position:
        row = []
        for steps in per_out:
            acc = np.array([0], dtype=np.int64)
            for c, s, n in steps:
                acc = golden_x2_acc_step(acc, np.array([c]), np.array([s]), np.array([n]))
            row.append(int(acc[0]))
        out.append(row)
    return np.array(out, dtype=np.int64)


def parse_acc(text):
    vals = [int(l.split()[1]) for l in text.splitlines() if l.startswith("ACC ")]
    done = [int(l.split()[1]) for l in text.splitlines() if l.startswith("DONE ")]
    return vals, (done[0] if done else None)


def cases(hw4, hw1, positions, seed):
    """(name, cells, pkg, X, reference, counts per position)."""
    for i, k in enumerate(LAYERS):
        a, W, X = make_data(k, positions, seed + i)
        pkg = xp.pack_layer(k, a, W, hw4)
        _, _, counts = xp.run_layer(pkg, X, return_counts=True)
        yield k, "4-bit (model)", pkg, X, xp.reference(W, X, a), counts
        a1, W1, X1 = make_data(k, 2, 2026 + i)                      # the exact data of the recorded BM-model runs
        pkg1 = xp.pack_layer(k, a1, W1, hw1)
        beats, plan = stream_for_sim(pkg1, X1)
        results, failures, done = parse_log(recorded_pack_log(k))
        if failures or not done or done["beats"] != len(beats):
            raise SystemExit(f"recorded BM X2 log for {k} does not match this stream")
        counts1 = counts_from_results(pkg1, X1, plan, results, hw1["x2"]["cols"])
        yield k, "1-bit (BM X2 log)", pkg1, X1, xp.reference(W1, X1, a1), counts1


def main_recombine(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--positions", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(OUT__recombine))
    a = ap.parse_args(argv)
    hw4 = load_hardware()
    hw1 = copy.deepcopy(hw4); hw1["x2"]["cell_bits"] = 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    vvp = None
    if a.sim:
        for tool in ("iverilog", "vvp"):
            if not shutil.which(tool):
                raise SystemExit(f"{tool} not on PATH (Ubuntu terminal, after the export line)")
        vvp = out / "recombiner_tb.vvp"
        r = subprocess.run(["iverilog", "-g2012", "-o", str(vvp), str(RTL), str(TB__recombine)], capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("iverilog failed:\n" + r.stderr[-2000:])
    ok, rows = True, []
    print(f"{'layer':5s} {'counts from':18s} {'outputs':>7s} {'steps':>6s}  python model  recombiner RTL (Icarus)")
    for k, label, pkg, X, ref, counts in cases(hw4, hw1, a.positions, a.seed):
        steps = [xp.recombine_steps(pkg, counts[p]) for p in range(X.shape[0])]
        n_steps = sum(len(s) for per in steps for s in per)
        py = python_model(steps)
        py_ok = bool(np.array_equal(py, ref))
        sim = "-"
        if vvp is not None:
            tag = f"{k}_{label.split()[0].replace('-', '')}"
            stim, log = out / f"{tag}.stim", out / f"{tag}.log"
            stim.write_text(stimulus(steps))
            subprocess.run(["vvp", "-n", str(vvp), f"+STIM={stim}", f"+LOG={log}"], capture_output=True, text=True)
            vals, done = parse_acc(log.read_text())
            sim_ok = done == ref.size and np.array_equal(np.array(vals).reshape(ref.shape), ref)
            sim = "PASS" if sim_ok else "FAIL"
            ok &= sim_ok
        ok &= py_ok
        rows.append({"layer": k, "counts": label, "outputs": int(ref.size), "steps": n_steps, "python": py_ok, "sim": sim})
        print(f"{k:5s} {label:18s} {ref.size:7d} {n_steps:6d}  {'PASS' if py_ok else 'FAIL':12s}  {sim}")
    (out / "report.json").write_text(json.dumps({"all_pass": ok, "rows": rows}, indent=2) + "\n")
    print(f"X2 RECOMBINE CHECK: {'PASS' if ok else 'FAIL'}  (rebuilt outputs == NumPy for every layer)")
    return 0 if ok else 1


# ====================================================================================================
# sim_bridge: the packing check's layers as X2 scenarios (the stand-alone host-bridge design is retired)
# ====================================================================================================



PARAMS = ("TARGET_SET1", "TARGET_SET2", "TARGET_RESET1", "TARGET_RESET2", "NO_OF_CLK_CYCLES", "COUNTER_VALUE",
          "TDC_TIME_OUT", "TDC_DEAD_TIME")


def layer_cases(hw1):
    for i, k in enumerate(LAYERS):
        a, W, X = make_data(k, 2, 2026 + i)                 # the same data as the packing check's recorded runs
        pkg = xp.pack_layer(k, a, W, hw1)
        beats, plan = stream_for_sim(pkg, X)
        sc = Scenario(f"bridge_{k}", "packed layer through the bridge", X2Config(tdc_time_out=pkg.required_tdc_time_out), beats)
        yield k, pkg, X, xp.reference(W, X, a), sc, plan


# ====================================================================================================
# sim_engine1: the engine's Python model: layout, read order, recombination (the one-block RTL is retired)
# ====================================================================================================





def engine_layout(pkg):
    """Per tile: {accumulator index: (group, output channel)} for every column group that holds weights."""
    cpw = xp.cells_per_weight(pkg.hw)
    out = []
    for tile in pkg.placement:
        m = {}
        for grp, ro, co, r0, c0, nr, nc in tile:
            if c0 % cpw or co % cpw or nc % cpw:
                raise ValueError("block not aligned to cells_per_weight: the engine's column rule would not hold")
            for j in range(0, nc, cpw):
                m[(c0 + j) // cpw] = (grp, (co + j) // cpw)
        out.append(m)
    return out


def read_order(pkg, X):
    """Order of accumulator reads: every position of tile 0, then of tile 1, ... [(position, tile)]."""
    return [(p, ti) for ti in range(pkg.tiles) for p in range(X.shape[0])]


def script(pkg, X, cfg):
    """Host script for the testbench and the order of accumulator reads [(position, tile)]."""
    nacc = pkg.hw["x2"]["cols"] // xp.cells_per_weight(pkg.hw)
    n_slices = -(-8 // pkg.input_split_bits)
    lines = ["CFG " + " ".join(str(v) for v in cfg.as_list())]
    order, state = [], np.zeros_like(pkg.cells[0])
    for ti in range(pkg.tiles):
        lines += ["B %d %d %d %d %d %d" % (m, r, c, p, int(l), int(a)) for m, r, c, p, l, a in xp.program_commands(pkg, ti, state)]
        state = pkg.cells[ti].copy()
        for p in range(X.shape[0]):
            lines.append("C")
            for si in range(n_slices):
                lines.append(f"P {si}")
                lines += ["B %d %d %d %d %d %d" % (m, r, c, pw, int(l), int(a)) for m, r, c, pw, l, a in xp.compute_beats(pkg, ti, X[p], si)]
            lines.append(f"A {nacc}")
            order.append((p, ti))
    assert order == read_order(pkg, X)
    return "\n".join(lines) + "\n", order, nacc


def engine_model(pkg, counts):
    """What the engine's accumulators hold after one (position, tile): the fabric rule, written in Python."""
    cb, cpw = pkg.hw["x2"]["cell_bits"], xp.cells_per_weight(pkg.hw)
    half, nacc = cpw // 2, pkg.hw["x2"]["cols"] // cpw
    out = {}
    for ti in range(pkg.tiles):
        acc = [0] * nacc
        for (t, si), cols in counts.items():
            if t != ti:
                continue
            for c, count in enumerate(cols):
                slot = c % cpw
                v = count << ((slot % half) * cb + si * pkg.input_split_bits)
                acc[c // cpw] += -v if slot >= half else v
        out[ti] = acc
    return out


def host_rebuild(pkg, X, order, accs, layout):
    g, taps, outs = xp.layer_shape(pkg.attrs)
    y = np.zeros((X.shape[0], g * outs), dtype=np.int64)
    for (p, ti), vals in zip(order, accs):
        for a, (grp, k) in layout[ti].items():
            y[p, grp * outs + k] += vals[a]                      # row folds of the same outputs add up here
    return y


def parse(text, nacc):
    vals = [int(l.split()[2]) for l in text.splitlines() if l.startswith("ACC ")]
    done = next((l.split()[1:] for l in text.splitlines() if l.startswith("DONE ")), None)
    return [vals[i:i + nacc] for i in range(0, len(vals), nacc)], done


def cases__engine1(hw1, positions, seed):
    for i, k in enumerate(LAYERS):
        a, W, X = make_data(k, positions, seed + i)
        pkg = xp.pack_layer(k, a, W, hw1)
        yield k, pkg, X, xp.reference(W, X, a), X2Config(tdc_time_out=pkg.required_tdc_time_out)


def check(pkg, X, ref, text, order, nacc):
    accs, done = parse(text, nacc)
    _, _, counts = xp.run_layer(pkg, X, return_counts=True)
    model = engine_model_by_order(pkg, X, counts, order)
    model_ok = accs == model
    y = host_rebuild(pkg, X, order, accs, engine_layout(pkg)) if len(accs) == len(order) else None
    numpy_ok = y is not None and bool(np.array_equal(y, ref))
    return {"pass": bool(done) and model_ok and numpy_ok, "reads": len(accs) * nacc, "model_match": model_ok,
            "numpy_exact": numpy_ok, "cycles": int(done[2]) if done else None}


def engine_model_by_order(pkg, X, counts, order):
    per = [engine_model(pkg, counts[p]) for p in range(X.shape[0])]
    return [per[p][ti] for p, ti in order]


# ====================================================================================================
# x2c sim_engine2
# ====================================================================================================
_DOC_engine2 = "Two-block X2 engine (hardware/rtl/x2_engine2.v): does using both X2 blocks really cut the latency the schedule\npredicts? Each layer of the one-block engine check runs twice on the SAME design, with one command queue per block driven at once:\n  single:     every tile on block 0 (block 1 idle)                  -- what the one-block engine can do\n  alternate:  tile i on block i % 2, so one block programs while the other computes\nBoth runs must reproduce every accumulator (the engine rule) and NumPy exactly. The cycles are MEASURED in the BM behavioral\nX2 model and compared with compiler/x2_schedule.simulate (the latency model A1 uses), fed with this run's exact command counts.\n\n    x2c sim engine2 --sim         # Ubuntu terminal (Icarus + the chip repo); without --sim: the scripts only\nEvidence level: RTL simulation with the BM behavioral X2 (1-bit cells), NOT the configured fabric, NOT silicon."



OUT__engine2 = ROOT / "chip_build" / "x2_engine2_sim"
SOURCES__engine2 = [ROOT / "hardware" / "verify" / "RERAM_CIM_32x32_sim.v", ROOT / "hardware" / "rtl" / "x2_engine2.v",
           ROOT / "hardware" / "verify" / "x2_engine2_tb.v"]
LAYOUTS = {"single": lambda ti: 0, "alternate": lambda ti: ti % 2}


def queues(pkg, X, layout):
    """Per-block scripts, the issue order [(tile, block)] and per-tile costs from the exact commands sent."""
    nacc = pkg.hw["x2"]["cols"] // xp.cells_per_weight(pkg.hw)
    n_slices = -(-8 // pkg.input_split_bits)
    lines, state, costs, entries = {0: [], 1: []}, {0: np.zeros_like(pkg.cells[0]), 1: np.zeros_like(pkg.cells[0])}, [], []
    for ti in range(pkg.tiles):
        b = LAYOUTS[layout](ti)
        prog = list(xp.program_commands(pkg, ti, state[b]))
        state[b] = pkg.cells[ti].copy()
        q = lines[b]
        q += ["B %d %d %d %d %d %d" % (m, r, c, p, int(l), int(a)) for m, r, c, p, l, a in prog]
        mvms = beats = 0
        for p in range(X.shape[0]):
            q.append("C")
            for si in range(n_slices):
                q.append(f"P {si}")
                cb = list(xp.compute_beats(pkg, ti, X[p], si))
                q += ["B %d %d %d %d %d %d" % (m, r, c, pw, int(l), int(a)) for m, r, c, pw, l, a in cb]
                beats += len(cb)
                mvms += sum(1 for x in cb if x[4])
            q.append(f"A {nacc} {ti} {p}")
        costs.append({"program": xp.PROGRAM_CMD * len(prog), "compute": xp.MVM * mvms + xp.BEAT * beats})
        entries.append(("L", ti, b))
    return {b: "\n".join(v) + "\n" for b, v in lines.items()}, entries, {"L": costs}, nacc


def predicted(entries, costs):
    return xp.simulate(costs, {"L": []}, entries, [], 2)["latency_cycles"]


def parse__engine2(text, nacc):
    got = {}
    for line in text.splitlines():
        f = line.split()
        if f and f[0] == "ACC":
            b, ti, p, k, v = map(int, f[1:])
            got.setdefault((p, ti), [0] * nacc)[k] = v
    done = next((l.split()[1:] for l in text.splitlines() if l.startswith("DONE ")), None)
    return got, done


def check__engine2(pkg, X, ref, text, nacc):
    got, done = parse__engine2(text, nacc)
    order = read_order(pkg, X)
    accs = [got.get(o) for o in order]
    _, _, counts = xp.run_layer(pkg, X, return_counts=True)
    model_ok = None not in accs and accs == engine_model_by_order(pkg, X, counts, order)
    y = host_rebuild(pkg, X, order, accs, engine_layout(pkg)) if None not in accs else None
    numpy_ok = y is not None and bool(np.array_equal(y, ref))
    return {"pass": bool(done) and model_ok and numpy_ok, "model_match": model_ok, "numpy_exact": numpy_ok,
            "cycles": int(done[2]) if done else None}


def main_engine2(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_engine2, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true")
    ap.add_argument("--positions", type=int, default=2)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", default=str(OUT__engine2))
    a = ap.parse_args(argv)
    hw1 = copy.deepcopy(load_hardware()); hw1["x2"]["cell_bits"] = 1
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    repo = before = None
    if a.sim:
        for tool in ("iverilog", "vvp"):
            if not shutil.which(tool):
                raise SystemExit(f"{tool} not on PATH (Ubuntu terminal, after the export line)")
        repo = ChipRepo(); before = repo.tree_fingerprint()
    ok, rows = True, []
    print(f"{'layer':5s} {'tiles':>5s} {'layout':9s} {'measured':>9s} {'predicted':>9s} {'model err':>9s}  exact")
    for k, pkg, X, ref, cfg in cases__engine1(hw1, a.positions, a.seed):
        res = {}
        for layout in LAYOUTS:
            scripts, entries, costs, nacc = queues(pkg, X, layout)
            log = out / f"engine2_{k}_{layout}.log"
            if a.sim:
                paths = []
                for b in (0, 1):
                    pth = out / f"engine2_{k}_{layout}_b{b}.script"
                    pth.write_text(scripts[b])
                    paths.append(pth)
                vvp = out / f"engine2_{k}.vvp"
                params = [f"-Px2_engine2_tb.{n}={v}" for n, v in zip(PARAMS, cfg.as_list())] + ["-Px2_engine2_tb.CELL_BITS=1"]
                r = subprocess.run(["iverilog", "-g2012", "-o", str(vvp), *params, str(repo.path(INPUT_FILES["x2_behavioral"])),
                                    *map(str, SOURCES__engine2)], capture_output=True, text=True)
                if r.returncode:
                    raise SystemExit("iverilog failed:\n" + r.stderr[-2000:])
                subprocess.run(["vvp", "-n", str(vvp), f"+SCRIPT0={paths[0]}", f"+SCRIPT1={paths[1]}", f"+LOG={log}"],
                               capture_output=True, text=True, timeout=3600)
            if not log.is_file():
                ok = False
                print(f"{k:5s} {layout}: no log (run with --sim in the Ubuntu terminal)")
                continue
            row = check__engine2(pkg, X, ref, log.read_text(), nacc)
            row.update(layer=k, layout=layout, tiles=pkg.tiles, predicted=predicted(entries, costs))
            row["model_error_percent"] = None if not row["cycles"] else round(100 * (row["predicted"] / row["cycles"] - 1), 2)
            rows.append(row)
            res[layout] = row
            ok &= row["pass"]
            print(f"{k:5s} {pkg.tiles:5d} {layout:9s} {str(row['cycles']):>9s} {row['predicted']:9d} "
                  f"{str(row['model_error_percent']) + ' %':>9s}  {'yes' if row['pass'] else 'NO'}")
        if len(res) == 2 and res["single"]["cycles"] and res["alternate"]["cycles"]:
            cut = round(100 * (1 - res["alternate"]["cycles"] / res["single"]["cycles"]), 1)
            pcut = round(100 * (1 - res["alternate"]["predicted"] / res["single"]["predicted"]), 1)
            print(f"{'':5s} {'':5s} two blocks: measured latency cut {cut} %, predicted {pcut} %")
            res["alternate"]["measured_cut_percent"], res["alternate"]["predicted_cut_percent"] = cut, pcut
    if a.sim:
        untouched = before == repo.tree_fingerprint()
        print(f"chip repo read-only: {untouched}")
        ok &= untouched
    (out / "report.json").write_text(json.dumps({"all_pass": ok, "rows": rows}, indent=2) + "\n")
    print(f"X2 TWO-BLOCK ENGINE CHECK: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


# ====================================================================================================
# x2c sim_layers
# ====================================================================================================
_DOC_layers = "Real tiny-MobileNetV2 layers end to end on the chip's X2: IR layer -> pack -> two-block schedule -> engine -> NumPy.\n\nFor every chosen matrix layer of the BMsemi compiler graph (shapes from the IR):\n  4-bit (the project's cells per weight): packed and run in Python with the ASSUMED 4-bit cell rule (count = sum pwm * level;\n         chip/x2.py 'cell_compute_4bit' is missing because the chip's X2 model has no 4-bit cells) -> exact vs NumPy?\n  1-bit (what the chip's X2 model computes): simulated in Icarus on hardware/rtl/x2_engine2.v with tiles alternating\n         over both blocks and with all tiles on one block -> every output exact vs NumPy? measured vs predicted cycles?\nWeights: random INT8, seeded by the layer name (the compiler artifact gives shapes, not trained weights);\n         --weights FILE.npz with arrays named like the layers replaces them later. Inputs: random UINT8 patches.\n\n    x2c sim layers --sim                      # Ubuntu terminal (needs BMsemi_Model, Icarus, the chip repo)\n    x2c sim layers --sim --layer features_0_0 --positions 4\n    x2c sim layers --shape 16,16,1,1,1         # a layer shape without BMsemi (for testing)\nEvidence: Python model (4-bit, ASSUMED cell rule) + RTL simulation with the BM behavioral X2 (1-bit); NOT silicon."



OUT__layers = ROOT / "chip_build" / "x2_layer_e2e"


def layers_from_ir():
    from x2c.compiler.ir import build_ir_from_compiler_graph
    from x2c.frontend.sources import ReadOnlyRepo
    from x2c.frontend.bmsemi_models import compiler_v2_workload
    r = ReadOnlyRepo()
    g = build_ir_from_compiler_graph(r, compiler_v2_workload(r))
    return {n.name: {k: n.attrs[k] for k in ("K", "C", "R", "S", "groups")} for n in g.nodes if n.op in MATRIX_OPS}


def data(name, a, positions, weights=None):
    g, taps, outs = xp.layer_shape(a)
    rng = np.random.default_rng(zlib.crc32(name.encode()))
    W = weights[name] if weights is not None and name in weights.files else rng.integers(-128, 128, size=(a["K"], a["C"] // g, a["R"], a["S"]))
    X = rng.integers(0, 256, size=(positions, g, taps))
    return np.asarray(W, dtype=np.int64), X


def run_sim(pkg, X, cfg, layout, out, tag, repo):
    scripts, entries, costs, nacc = queues(pkg, X, layout)
    paths = []
    for b in (0, 1):
        p = out / f"{tag}_{layout}_b{b}.script"
        p.write_text(scripts[b])
        paths.append(p)
    vvp, log = out / f"{tag}.vvp", out / f"{tag}_{layout}.log"
    params = [f"-Px2_engine2_tb.{n}={v}" for n, v in zip(PARAMS, cfg.as_list())] + ["-Px2_engine2_tb.CELL_BITS=1"]
    from x2c.chip.flow import INPUT_FILES
    r = subprocess.run(["iverilog", "-g2012", "-o", str(vvp), *params, str(repo.path(INPUT_FILES["x2_behavioral"])),
                        *map(str, SOURCES__engine2)], capture_output=True, text=True)
    if r.returncode:
        raise SystemExit("iverilog failed:\n" + r.stderr[-2000:])
    log.unlink(missing_ok=True)
    subprocess.run(["vvp", "-n", str(vvp), f"+SCRIPT0={paths[0]}", f"+SCRIPT1={paths[1]}", f"+LOG={log}"],
                   capture_output=True, text=True, timeout=7200)
    return (log.read_text() if log.is_file() else ""), entries, costs, nacc


def main_layers(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_layers, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sim", action="store_true", help="run the 1-bit two-block engine in Icarus (Ubuntu)")
    ap.add_argument("--layer", action="append", help="layer name (repeat); default: every matrix layer up to --max-tiles")
    ap.add_argument("--shape", action="append", help="K,C,R,S,groups instead of the BMsemi graph (repeat)")
    ap.add_argument("--positions", type=int, default=2, help="output positions per layer (a slice of the layer)")
    ap.add_argument("--max-tiles", type=int, default=16, help="skip layers needing more 1-bit tiles in simulation")
    ap.add_argument("--weights", help=".npz with real weights, one array per layer name (K, C/groups, R, S)")
    ap.add_argument("--out", default=str(OUT__layers))
    a = ap.parse_args(argv)
    hw4 = load_hardware()
    hw1 = copy.deepcopy(hw4); hw1["x2"]["cell_bits"] = 1
    if a.shape:
        layers = {f"shape_{s.replace(',', '_')}": dict(zip(("K", "C", "R", "S", "groups"), map(int, s.split(",")))) for s in a.shape}
    else:
        layers = layers_from_ir()
        if a.layer:
            unknown = [n for n in a.layer if n not in layers]
            if unknown:
                raise SystemExit(f"unknown layer(s) {unknown}; matrix layers: {sorted(layers)}")
            layers = {n: layers[n] for n in a.layer}
    weights = np.load(a.weights) if a.weights else None
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    repo = before = None
    if a.sim:
        for tool in ("iverilog", "vvp"):
            if not shutil.which(tool):
                raise SystemExit(f"{tool} not on PATH (Ubuntu terminal, chip toolchain)")
        from x2c.chip.flow import ChipRepo
        repo = ChipRepo(); before = repo.tree_fingerprint()
    rows, ok = [], True
    print(f"{'layer':22s} {'K,C,R,S,g':>14s} {'4b tiles':>8s} {'4-bit exact':>11s} {'1b tiles':>8s} "
          f"{'one block':>10s} {'two blocks':>10s} {'cut':>6s} {'model err':>9s} {'sim exact':>9s}")
    for name, at in layers.items():
        W, X = data(name, at, a.positions, weights)
        ref = xp.reference(W, X, at)
        row = {"layer": name, "attrs": at, "positions": a.positions,
               "weights": "file" if weights is not None and name in weights.files else "random INT8 (seeded)"}
        p4 = xp.pack_layer(name, at, W, hw4)
        y4, _ = xp.run_layer(p4, X)
        row["bits4"] = {"tiles": p4.tiles, "exact": bool(np.array_equal(y4, ref)), "cell_rule": "ASSUMED sum(pwm*level)"}
        ok &= row["bits4"]["exact"]
        p1 = xp.pack_layer(name, at, W, hw1)
        row["bits1"] = {"tiles": p1.tiles}
        shape = ",".join(str(at[k]) for k in ("K", "C", "R", "S", "groups"))
        if p1.tiles > a.max_tiles:
            row["bits1"]["skipped"] = f"{p1.tiles} tiles > --max-tiles {a.max_tiles}"
            print(f"{name:22s} {shape:>14s} {p4.tiles:8d} {str(row['bits4']['exact']):>11s} {p1.tiles:8d}   skipped (--max-tiles)")
        elif a.sim:
            cfg = X2Config(tdc_time_out=p1.required_tdc_time_out)
            res = {}
            for layout in ("single", "alternate"):
                text, entries, costs, nacc = run_sim(p1, X, cfg, layout, out, name, repo)
                chk = check__engine2(p1, X, ref, text, nacc)
                chk["predicted"] = predicted(entries, costs)
                res[layout] = chk
            s, t = res["single"], res["alternate"]
            exact = s["pass"] and t["pass"]
            cut = round(100 * (1 - t["cycles"] / s["cycles"]), 1) if exact else None
            err = max(abs(r["predicted"] / r["cycles"] - 1) for r in res.values()) * 100 if exact else None
            row["bits1"].update(single=s, alternate=t, latency_cut_percent=cut, max_model_error_percent=None if err is None else round(err, 3))
            ok &= exact
            print(f"{name:22s} {shape:>14s} {p4.tiles:8d} {str(row['bits4']['exact']):>11s} {p1.tiles:8d} "
                  f"{s['cycles']:10d} {t['cycles']:10d} {str(cut) + ' %':>6s} {round(err, 3) if err is not None else '-':>8} % {str(exact):>9s}")
        else:
            print(f"{name:22s} {shape:>14s} {p4.tiles:8d} {str(row['bits4']['exact']):>11s} {p1.tiles:8d}   (add --sim to simulate)")
        rows.append(row)
    if a.sim:
        untouched = before == repo.tree_fingerprint()
        print(f"chip repo read-only: {untouched}")
        ok &= untouched
    (out / "report.json").write_text(json.dumps({"all_exact": ok, "rows": rows}, indent=2, default=str) + "\n")
    print(f"X2 LAYER END-TO-END: {'PASS' if ok else 'FAIL'}   (4-bit: Python, ASSUMED cell rule; 1-bit: RTL sim, BM X2; NOT silicon)")
    return 0 if ok else 1


# ====================================================================================================
# fabric: the engine's real bitstream on the chip's real fabric RTL (configured-fabric simulation)
# ====================================================================================================

_DOC_fabric = """The deployment engine as the CHIP would run it: its real bitstream loaded into the chip's real fabric RTL.

    x2c sim fabric --workload mnist                    # Ubuntu terminal: chip program replayed on the configured fabric
    x2c sim fabric --workload deepgate --positions 8 --faults 20

Steps: x2c package --sim --engine fabric (the model's chip program, replayed through the engine's 35 pins on
classic_fabric_reram configured with chip_build/x2_engine2/x2_engine2.bit, the chip team's behavioral X2 macros wired as
in src/fabric_wrapper.sv). Every READ must equal the packer's expected value, and the X2 settings that come out of the
fabric's configuration bits must equal the engine's.
--faults K: K corrupted copies of the bitstream (one configured bit turned off each); the same program must FAIL on
each, or the corruption is listed as not caught. This shows the check can tell a wrong bitstream from the right one.
--controls: two wrong bitstreams (an empty one, another design's) on a SHORT program (the first 2 output positions) that
the correct bitstream must answer exactly first. "No answer" means: none in 20 times the clocks the correct one needs
(chip clocks, not seconds of this computer: a slow simulation is never counted as a rejected bitstream).
Needs (once): FABulous for the tile Verilog (see verification/fabric_sim.py). Writes reports/fabric_sim.json.
Evidence: configured-fabric RTL simulation with the BM behavioral X2; not timing-annotated, not silicon."""


def main_fabric(argv=None):
    import argparse
    import json
    import time
    import numpy as np
    from x2c.commands import deploy as D
    from x2c.verification import fabric_sim as FS
    from x2c.compiler import program as cp
    ap = argparse.ArgumentParser(description=_DOC_fabric, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=["mnist", "deepgate", "mobilenetv2"], default="mnist")
    ap.add_argument("--positions", type=int, default=None, help="only the first N output positions of each layer")
    ap.add_argument("--faults", type=int, default=0, help="corrupted bitstreams to try (one bit each)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--controls", action="store_true",
                    help="also two bitstreams that must be rejected: an empty configuration and another design's (relu8)")
    ap.add_argument("--out", default="reports/fabric_sim.json")
    a = ap.parse_args(argv)
    t0 = time.time()
    out = ROOT / "chip_build" / "fabric_sim" / a.workload

    def replayed(folder, positions):
        """The chip program on the correct bitstream: (its manifest, None), or (None, why there is none)."""
        (folder / "manifest.json").unlink(missing_ok=True)      # an earlier run's result must never stand in for this one
        why = "no manifest was written"
        try:
            D.main_package(["--workload", a.workload, "--sim", "--engine", "fabric", "--out", str(folder)]
                           + (["--positions", str(positions)] if positions else []))
        except SystemExit as e:
            if e.code not in (0, None):
                why = str(e.code)
                print(f"(package ended with {why})")
        f = folder / "manifest.json"
        return (json.loads(f.read_text()), None) if f.is_file() else (None, why)

    def programs(folder, manifest):
        """[(layer, ops, the reads that must come back, the clocks the correct bitstream needed)]"""
        check = np.load(folder / "check.npz")
        return [(l["name"], cp.from_bytes((folder / l["file"]).read_bytes()), list(check[f"{l['name']}__expected_reads"]),
                 l["rtl"]["cycles"]) for l in manifest["layers"] if l.get("file")]

    def difference(replay, progs, limit):
        """How a bitstream differs from the correct one on these programs, or None. limit: times the correct one's clocks."""
        for name, ops, exp, clocks in progs:
            vals, used, bad = replay.run(name, ops, max_cycles=limit * clocks)
            if used is None and bad is None:                    # the simulator failed: that rejects nothing
                raise SystemExit(f"{name}: the simulation ended without a result, so nothing can be said about this bitstream")
            if bad and bad.startswith("NOANSWER"):
                return f"no answer in {limit * clocks} clocks (the correct bitstream needs {clocks})"
            if vals != exp:
                return f"wrong reads in {name}" if vals else f"no reads in {name}"
        return "X2 settings wrong" if replay.settings_ok is False else None

    def judge(folder, header, progs, limit, same=False):
        """The program on another configuration of the fabric (its emulation header). same: also tell a circuit that did
        not change. Returns (changed the circuit?, how it differs or None)."""
        folder.mkdir(parents=True, exist_ok=True)
        srcs = FS.prepare(cp.ENGINE_DESIGN, vh=header, out=folder, say=lambda s: None)
        changed = not (same and srcs[0].read_bytes() == (FS.WORK / cp.ENGINE_DESIGN / "configured_fabric.v").read_bytes())
        how = None
        if changed:
            (folder / "sim").mkdir(exist_ok=True)
            how = difference(D.Replay(folder / "sim", D.engine_x2_config(), engine="fabric", fabric_sources=srcs), progs, limit)
            shutil.rmtree(folder / "sim", ignore_errors=True)
        for big in ("configured_fabric.v", "bake.log", "x2_engine2_on_fabric.v"):     # keep the header only
            (folder / big).unlink(missing_ok=True)
        return changed, how

    m, why = replayed(out, a.positions)
    if m is None:
        rep = {"workload": a.workload, "design": cp.ENGINE_DESIGN, "evidence_level": FS.EVIDENCE, "ok": False, "error": why,
               "correct_bitstream": {"ok": False, "x2_settings_from_bitstream": None, "layers": []}, "controls": [],
               "faults": {"tried": 0, "changed_the_circuit": 0, "caught": 0, "by_kind": {}, "list": []},
               "seconds": round(time.time() - t0, 1)}
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rep, indent=1))
        print(f"CONFIGURED FABRIC NOT RUN: {why[-600:]}   -> {a.out}")
        return 1
    layers = [l for l in m["layers"] if l.get("file")]
    clean = {"ok": bool(m["ok"]), "x2_settings_from_bitstream": m.get("fabric_x2_settings_from_bitstream"),
             "layers": [{"name": l["name"], "reads": (l.get("rtl") or {}).get("reads"),
                         "exact": (l.get("rtl") or {}).get("reads_match"), "cycles": (l.get("rtl") or {}).get("cycles")}
                        for l in layers]}
    print(f"configured fabric, correct bitstream: {'EXACT' if clean['ok'] else 'NOT EXACT'}  "
          f"({sum(1 for l in clean['layers'] if l['exact'])}/{len(clean['layers'])} layers, X2 settings from the "
          f"bitstream {'ok' if clean['x2_settings_from_bitstream'] else 'WRONG'})")
    faults = []
    if a.faults and not clean["ok"]:
        print("  corrupted bitstreams not run: the correct one is not exact")
    elif a.faults:
        progs = programs(out, m)
        vh = FS.emulation_header(ROOT / "chip_build" / cp.ENGINE_DESIGN).read_text()
        names = FS.bit_names()

        def what(flipped):
            tile, bit = flipped[0]
            n = names.get((tile.removeprefix("Tile_"), bit), [])
            return FS.bit_kind(n), n[:3]
        for i in range(a.faults):
            text, flipped = FS.flip_config_bits(vh, 1, a.seed + i)
            fdir = FS.WORK / "faults" / f"f{i:02d}"
            fdir.mkdir(parents=True, exist_ok=True)
            (fdir / "corrupted.vh").write_text(text)
            changed, how = judge(fdir, fdir / "corrupted.vh", progs, 3, same=True)
            kind, feats = what(flipped)
            if not changed:
                faults.append({"flipped": [list(f) for f in flipped], "kind": kind, "features": feats, "caught": None,
                               "how": "no effect: the configured circuit is identical after optimisation"})
                print(f"  fault {i + 1:2d}: bit {flipped[0][1]:4d} of {flipped[0][0]:12s} -> no effect on the circuit")
                continue
            faults.append({"flipped": [list(f) for f in flipped], "kind": kind, "features": feats,
                           "caught": how is not None, "how": how})
            print(f"  fault {i + 1:2d}: bit {flipped[0][1]:4d} of {flipped[0][0]:12s} ({kind}: {', '.join(feats[:1])}) -> "
                  f"{'caught: ' + how if how else 'NOT caught (same results)'}")
    controls, short_ok = [], True
    if a.controls:
        folder = out.with_name(f"{a.workload}_short")
        short, why = replayed(folder, 2)
        short_ok = bool(short and short["ok"])                   # else nothing can be said about the wrong ones
        progs = programs(folder, short) if short_ok else []
        for i, (label, text) in enumerate(FS.wrong_bitstreams(cp.ENGINE_DESIGN) if short_ok else []):
            cdir = FS.WORK / "controls" / f"c{i}"
            cdir.mkdir(parents=True, exist_ok=True)
            (cdir / "control.vh").write_text(text)
            _, how = judge(cdir, cdir / "control.vh", progs, 20)
            controls.append({"bitstream": label, "failed_as_it_must": how is not None, "how": how})
            print(f"  control: {label} -> {'fails as it must: ' + how if how else 'DID NOT FAIL'}")
        if not short_ok:
            print(f"  controls not run: the correct bitstream did not pass the short program ({why or 'not exact'})")
    caught = sum(1 for f in faults if f["caught"])
    effective = [f for f in faults if f["caught"] is not None]
    by_kind = {}
    for f in effective:
        k = by_kind.setdefault(f["kind"], {"tried": 0, "caught": 0})
        k["tried"] += 1
        k["caught"] += bool(f["caught"])
    rep = {"workload": a.workload, "design": cp.ENGINE_DESIGN, "evidence_level": FS.EVIDENCE,
           "correct_bitstream": clean, "controls": controls, "faults": {"tried": len(faults), "changed_the_circuit": len(effective),
                                                   "caught": caught, "by_kind": by_kind, "list": faults},
           "ok": clean["ok"] and short_ok and all(c["failed_as_it_must"] for c in controls), "seconds": round(time.time() - t0, 1)}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=1))
    if faults:
        print(f"corrupted bitstreams: {len(faults)} tried, {len(effective)} changed the configured circuit, "
              f"{caught} caught by the replay")
        for k, v in sorted(by_kind.items()):
            print(f"  {k:22s} caught {v['caught']}/{v['tried']}")
    print(f"{'CONFIGURED FABRIC EXACT' if clean['ok'] else 'CONFIGURED FABRIC NOT EXACT'}   [{FS.EVIDENCE}]   -> {a.out}")
    return 0 if rep["ok"] else 1
