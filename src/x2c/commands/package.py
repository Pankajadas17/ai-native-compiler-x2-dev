"""
x2c package: the deployment package of a model, the exact bytes a host sends to the chip's X2 engine.

    x2c package --workload mnist                     # any terminal: bytes + Python check of the bytes
    x2c package --workload deepgate --synthetic
    x2c package --workload mnist --sim               # Ubuntu terminal: also replay the bytes on the engine RTL (Icarus)
    x2c package --workload mobilenetv2 --ir reports/ir_mobilenetv2.json --positions 4

Writes deploy/<workload>/chip_program/:
  manifest.json        the op format, how the host drives each pin, the engine design and its X2 settings, and per layer:
                       file, size, tiles and their X2 block, command counts, estimated cycles, check results
  <n>_<layer>.bin      the layer's program: 32-bit little-endian ops (compiler/chip_program.py), END last
  check.npz            per layer: the input patches used, every READ's expected int32, where each read goes in the output
  cells.npz            per layer and tile: the 1-bit cells and the placement. They do not depend on the input: with
                       host_program.json they are all `x2c run` needs to make the bytes for ANY input
Per layer, for the deploy's test input (the golden model's tensors): the bytes are run on a Python model of the engine
and two X2 blocks; every READ must equal the packer's model, and the host's rebuild must equal NumPy exactly. With --sim
the same bytes run on hardware/designs/x2_engine2.v + the chip repo's behavioral X2 (layers up to --max-sim-ops ops).
1-bit cells: the only cells the chip's commands can program (see compiler/chip_program.py).
Host steps (epilogue, adds, pool) are not in the bytes: they are host_program.json of the deploy bundle (x2c deploy).
Evidence: Python model of the bytes + RTL replay with the BM behavioral X2; NOT the configured fabric, NOT silicon.
"""
from x2c import paths
import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = paths.ROOT

from x2c.compiler import chip_program as cp  # noqa: E402
from x2c.compiler import int8_net as N  # noqa: E402
from x2c.compiler import x2_pack as xp  # noqa: E402
from x2c.compiler.partition import load_hardware  # noqa: E402

ENGINE_V = ROOT / "hardware" / "designs" / "x2_engine2.v"
SOURCES = [ROOT / "hardware" / "sim" / "RERAM_CIM_32x32_sim.v", ENGINE_V, ROOT / "hardware" / "sim" / "x2_engine2_replay_tb.v"]
EVIDENCE = ("Python model of the bytes (engine rules + X2 golden){}; NOT the configured fabric, NOT silicon")
X2_PARAMS = ("TARGET_SET1", "TARGET_SET2", "TARGET_RESET1", "TARGET_RESET2", "NO_OF_CLK_CYCLES", "COUNTER_VALUE",
             "TDC_TIME_OUT", "TDC_DEAD_TIME")


def engine_x2_config(path=ENGINE_V):
    """The X2 settings the engine bitstream holds: the parameter defaults of x2_engine2.v."""
    from x2c.chip.x2_golden import X2Config
    text = path.read_text(encoding="utf-8")
    vals = {}
    for name in X2_PARAMS:
        m = re.search(rf"\b{name}\s*=\s*(\d+)'([hd])([0-9A-Fa-f]+)", text)
        if not m:
            raise ValueError(f"{path.name}: no default for {name}")
        vals[name.lower()] = int(m.group(3), 16 if m.group(2) == "h" else 10)
    return X2Config(**vals)


def layer_inputs(net, x, gold):
    """[(layer, patches)] of every X2 layer for this input, in order (the run itself is checked against the golden)."""
    seen = []

    def mm(L, P):
        seen.append((L, np.asarray(P, dtype=np.int64)))
        return xp.reference(L.W, P, L.attrs)
    _, rows = N.run(net, x, mm, gold)
    if not all(r["exact"] for r in rows):
        raise SystemExit("the exact NumPy path does not reproduce the golden model: fix the model first (x2c deploy)")
    return seen


class Replay:
    """The engine RTL + the chip repo's behavioral X2, compiled once, replaying one program file per run."""

    def __init__(self, out, cfg):
        from x2c.chip.chip_repo import INPUT_FILES, ChipRepo
        for tool in ("iverilog", "vvp"):
            if not shutil.which(tool):
                raise SystemExit(f"--sim: {tool} not on PATH (Ubuntu terminal, chip toolchain)")
        self.out = out
        self.vvp = out / "replay.vvp"
        params = [f"-Px2_engine2_replay_tb.{n}={v}" for n, v in zip(X2_PARAMS, cfg.as_list())]
        r = subprocess.run(["iverilog", "-g2012", "-o", str(self.vvp), *params,
                            str(ChipRepo().path(INPUT_FILES["x2_behavioral"])), *map(str, SOURCES)],
                           capture_output=True, text=True)
        if r.returncode:
            raise SystemExit("iverilog failed:\n" + r.stderr[-2000:])

    def run(self, tag, ops):
        hexf, log = self.out / f"{tag}.hex", self.out / f"{tag}.log"
        hexf.write_text(cp.to_hex(ops))
        log.unlink(missing_ok=True)
        subprocess.run(["vvp", "-n", str(self.vvp), f"+OPS={hexf}", f"+LOG={log}"], capture_output=True, text=True,
                       timeout=7200)
        text = log.read_text() if log.is_file() else ""
        vals = [int(l.split()[2]) for l in text.splitlines() if l.startswith("R ")]
        done = next((l.split()[1:] for l in text.splitlines() if l.startswith("DONE ")), None)
        bad = next((l for l in text.splitlines() if l.startswith("BADOP")), None)
        return vals, (int(done[2]) if done else None), bad


def _say(s):
    print(s, flush=True)


def package(net, x, gold, out, positions=None, sim=False, max_sim_ops=300_000, say=_say):
    hw1 = copy.deepcopy(load_hardware())
    hw1["x2"]["cell_bits"] = 1
    cfg = engine_x2_config()
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob("*.bin"):
        old.unlink()
    replay = Replay(out / "sim", cfg) if sim and (out / "sim").mkdir(exist_ok=True) is None else None
    arrays, cells, layers = {}, {}, []
    for i, (L, P) in enumerate(layer_inputs(net, x, gold)):
        X = P if positions is None else P[:positions]
        attrs = {k: L.attrs[k] for k in ("K", "C", "R", "S", "groups")}
        row = {"name": L.name, "positions": int(X.shape[0]), "positions_in_layer": int(P.shape[0])}
        layers.append(row)
        try:
            pkg = xp.pack_layer(L.name, attrs, L.W, hw1)
        except ValueError as e:
            row.update(ok=False, error=str(e))
            say(f"  {L.name:24s} NOT PACKED: {e}")
            continue
        if pkg.required_tdc_time_out > cfg.tdc_time_out:
            row.update(ok=False, error=f"needs TDC_TIME_OUT >= {pkg.required_tdc_time_out}, the engine has {cfg.tdc_time_out}")
            say(f"  {L.name:24s} {row['error']}")
            continue
        prog = cp.layer_program(pkg, X)
        fname = f"{i:02d}_{re.sub(r'[^A-Za-z0-9_.-]', '_', L.name)}.bin"
        (out / fname).write_bytes(cp.to_bytes(prog.ops))
        got = cp.execute(cp.from_bytes((out / fname).read_bytes()), hw1, cfg)            # the bytes as written
        exp = cp.expected(pkg, X, prog)
        y_ok = bool(np.array_equal(cp.rebuild(pkg, X, prog, got), xp.reference(L.W, X, L.attrs)))
        for ti, c in enumerate(pkg.cells):
            cells[f"{L.name}__tile{ti}__cells"] = np.asarray(c, dtype=np.uint8)
        cells[f"{L.name}__placement"] = np.asarray(json.dumps(pkg.placement))
        row.update(file=fname, tiles=pkg.tiles, tile_blocks=prog.tile_blocks, counts=prog.counts, attrs=attrs,
                   input_split_bits=pkg.input_split_bits, required_tdc_time_out=pkg.required_tdc_time_out,
                   python={"reads_match_model": got == exp, "rebuild_equals_numpy": y_ok})
        rmap = cp.read_map(pkg, prog)
        arrays[f"{L.name}__patches"] = X.astype(np.uint8)
        arrays[f"{L.name}__expected_reads"] = np.asarray(exp, dtype=np.int64)
        arrays[f"{L.name}__read_to_output"] = np.asarray([m if m else [-1, -1] for m in rmap], dtype=np.int64)
        rtl = None
        if replay is not None:
            if len(prog.ops) > max_sim_ops:
                rtl = {"skipped": f"{len(prog.ops)} ops > --max-sim-ops {max_sim_ops}"}
            else:
                vals, cyc, bad = replay.run(f"{i:02d}", prog.ops)
                rtl = {"reads_match": vals == exp, "reads": len(vals), "cycles": cyc,
                       "estimated_cycles": prog.counts["estimated_cycles"], **({"bad_op": bad} if bad else {})}
        row["rtl"] = rtl
        row["ok"] = row["python"]["reads_match_model"] and y_ok and (rtl is None or "skipped" in rtl or rtl["reads_match"])
        r = rtl or {}
        say(f"  {L.name:24s} {pkg.tiles:4d} tiles {prog.counts['bytes']:9d} bytes  python {'exact' if got == exp and y_ok else 'WRONG'}"
            + (f"  rtl {'exact' if r.get('reads_match') else 'WRONG'} {r.get('cycles')} cycles (est. {r.get('estimated_cycles')})"
               if "reads_match" in r else f"  rtl {r['skipped']}" if r else ""))
    np.savez_compressed(out / "check.npz", **arrays)
    np.savez_compressed(out / "cells.npz", **cells)
    bit = ROOT / "chip_build" / cp.ENGINE_DESIGN / f"{cp.ENGINE_DESIGN}.bit"
    manifest = {
        "model": net.name, "input": "the deploy's test input (expected.npz of x2c deploy)",
        "positions": "all" if positions is None else f"the first {positions} output positions of each layer",
        "engine": {"design": cp.ENGINE_DESIGN, "verilog": "hardware/designs/x2_engine2.v", "cell_bits": 1, "read_reg": 0,
                   "bitstream": str(bit.relative_to(ROOT)) if bit.is_file() else None,
                   "build": None if bit.is_file() else "Ubuntu: x2c build --example x2_engine2",
                   "x2_config": {n.lower(): v for n, v in zip(X2_PARAMS, cfg.as_list())}},
        "hw": {"x2": {k: hw1["x2"][k] for k in ("rows", "cols", "cell_bits", "input_bits")}, "weights": hw1["weights"]},
        "op_format": {"word": "32-bit little-endian", "bits_31_28": cp.OP_NAMES,
                      "CMD": "bit 27 block, bit 26 input slice, bits 21..0 X2 command word",
                      "CLEAR": "bit 27 bank", "READ": "bit 27 bank, bits 26..24 accumulator",
                      "x2_command_word": "bits 1..0 mode, 6..2 row, 11..7 column, 19..12 pwm, 20 last, 21 all columns"},
        "host_protocol": cp.HOST_PROTOCOL,
        "host_steps": "not in the bytes: host_program.json of the deploy bundle (epilogue, adds, pool)",
        "layers": layers, "ok": bool(layers) and all(l["ok"] for l in layers),
        "evidence_level": EVIDENCE.format(" + RTL replay with the BM behavioral X2" if sim else "")}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    return manifest


def main(argv=None):
    from x2c.commands import deploy as D
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=D.WORKLOADS, required=True)
    ap.add_argument("--ir", help="IR JSON instead of reading BMsemi_Model")
    ap.add_argument("--synthetic", action="store_true", help="DeepGate/MNIST stand-in data (no BMsemi_Model)")
    ap.add_argument("--weights", help="mobilenetv2: .npz of real INT8 weights (as x2c deploy)")
    ap.add_argument("--positions", type=int, help="only the first N output positions of each layer (default: all)")
    ap.add_argument("--sim", action="store_true", help="also replay the bytes on the engine RTL (Ubuntu, Icarus)")
    ap.add_argument("--max-sim-ops", type=int, default=300_000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    out = Path(a.out or f"deploy/{a.workload}/chip_program")
    g = D.load_ir(a.workload, a.ir)
    net, x, info = D.build(a.workload, g, a.synthetic, a.weights)
    if a.workload == "mobilenetv2":
        N.calibrate(net, x)
    gold = N.golden(net, x)
    print(f"CHIP PROGRAM {a.workload} ({net.name}): engine {cp.ENGINE_DESIGN}, 1-bit cells")
    m = package(net, x, gold, out, a.positions, a.sim, a.max_sim_ops)
    m["package_args"] = ["package", *(sys.argv[1:] if argv is None else argv)]           # for repairs (agents/bundle_repair)
    (out / "manifest.json").write_text(json.dumps(m, indent=1, default=str))
    total = sum(l.get("counts", {}).get("bytes", 0) for l in m["layers"])
    rtl = [l for l in m["layers"] if (l.get("rtl") or {}).get("reads_match") is not None]
    print(f"  {len(m['layers'])} X2 layers, {total} bytes; RTL replay: "
          + (f"{sum(1 for l in rtl if l['rtl']['reads_match'])}/{len(rtl)} layers exact" if a.sim else "not run (--sim)"))
    print(f"  engine bitstream: {m['engine']['bitstream'] or 'not built yet (' + m['engine']['build'] + ')'}")
    print(f"  package: {out.as_posix()}/  (manifest.json, one .bin per layer, check.npz)   {round(time.time() - t0, 1)} s")
    print(f"CHIP PROGRAM {'VERIFIED' if m['ok'] else 'FAILED'}   [{m['evidence_level']}]")
    return 0 if m["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
