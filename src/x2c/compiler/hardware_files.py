"""The two files that go to the hardware (x2c flow --hardware), for a model placed by its mapping file:

  1_efpga_bitstream.bit    configures the eFPGA once, at power-up: the engine that drives the chip's two crossbars. The
                           same for every model (hardware/rtl/x2_engine2.v through Yosys, nextpnr and the chip's bit_gen)
  2_crossbar_program.bin   this model: 32-bit little-endian words, for every job of the mapping file in order: the cell
                           writes (CMD SET / RESET: 1-bit cells, only the cells that change), then RUN <job>; END last

RUN is an instruction to the host's loader, not to the chip: "crossbar b now holds job n; for every output position send
CLEAR, one COMPUTE beat per used row with the input bytes, and READ the sums". The inputs cannot be in the file: layer 2
needs layer 1's results, and YOLO26n's commands for one picture are about 6 GB. program_map.json says, per job, which
input feeds each row and which output each column belongs to. The chip has 2 crossbars, so the mapping file's PEs are
jobs that take turns on them (job n on crossbar n % 2); filters per PE and row folds stay exactly as in the file.

make() reads the .bin back FROM DISK, rebuilds the cells from its commands alone, computes every layer with them (against
TFLite), and runs the first jobs on the real bitstream in the chip's fabric RTL. NOT silicon."""
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import x2c.compiler.program as cp
import x2c.compiler.x2 as xp

BITSTREAM, PROGRAM, MAP = "1_efpga_bitstream.bit", "2_crossbar_program.bin", "program_map.json"
OP_RUN = 5                                   # bits 31..28; bit 27 crossbar, bits 23..0 job number
CROSSBARS = cp.BUILT_ENGINE_BLOCKS
SET, RESET = 3, 0
CLOCK_MHZ = 14                               # the project clock the engine's bitstream meets


def folds(L, Lm, hw):
    """The mapping file's jobs of one layer: (pe, fold, first filter, last filter + 1, input rows, LayerPackage)."""
    attrs, W = L["attrs"], L["w"]
    K, groups = attrs["K"], attrs["groups"]
    Kg, per, rf = K // groups, Lm["filters_per_pe"], Lm["row_fold"]
    if groups > 1:
        per = max(Kg, per // Kg * Kg)
    for p in range(math.ceil(K / per)):
        lo, hi = p * per, min(K, (p + 1) * per)
        if groups > 1:                       # depthwise: each filter its own channel, one fold
            a = {"K": hi - lo, "C": (hi - lo) // Kg * (attrs["C"] // groups), "R": attrs["R"], "S": attrs["S"], "groups": (hi - lo) // Kg}
            yield p, 0, lo, hi, None, xp.pack_layer(f"{Lm['name']}_PE{p}", a, W[lo:hi], hw)
            continue
        w = W[lo:hi].reshape(hi - lo, -1)
        for f in range(math.ceil(w.shape[1] / rf)):
            r = (f * rf, min(w.shape[1], (f + 1) * rf))
            a = {"K": hi - lo, "C": r[1] - r[0], "R": 1, "S": 1, "groups": 1}
            yield p, f, lo, hi, r, xp.pack_layer(f"{Lm['name']}_PE{p}_fold{f}", a, w[:, r[0]:r[1], None, None], hw)


def _inputs(u, lo, hi, rows, groups):
    return u[:, :, rows[0]:rows[1]] if rows else u[:, lo * groups[0] // groups[1]:hi * groups[0] // groups[1]]


def write(g, m, hw, folder, tdc_limit):
    """Write the program and its map. Returns the counts."""
    import x2c.verification.tflite as T
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # -1 = unknown: the first job of each crossbar writes all 1024 cells, so nothing is assumed about the chip at power-up
    state = [np.full((hw["x2"]["rows"], hw["x2"]["cols"]), -1, dtype=np.int64) for _ in range(CROSSBARS)]
    words, layers, job, at, clocks = [], [], 0, 0, 0
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    for n, (op, Lm) in enumerate(zip(ops, m["layers"]), 1):
        L = {"attrs": T.matrix_attrs(g, op), "w": T.matrix_weights(g, op)}
        rec = {"layer": n, "name": Lm["name"], "model_op": op.index, "attrs": L["attrs"], "first_job": job, "folds": []}
        for p, f, lo, hi, rows, pkg in folds(L, Lm, hw):
            if pkg.required_tdc_time_out > tdc_limit:
                raise ValueError(f"layer {n}: needs TDC_TIME_OUT {pkg.required_tdc_time_out}, the bitstream has {tdc_limit}")
            jobs = []
            for ti, cells in enumerate(pkg.cells):
                b = job % CROSSBARS
                cells = np.asarray(cells, dtype=np.int64)
                r, c = np.nonzero(cells != state[b])
                cmd = np.where(cells[r, c] > 0, SET, RESET) | r << 2 | c << 7 | cp.OP_CMD << 28 | b << 27
                words += [cmd.astype("<u4"), np.asarray([OP_RUN << 28 | b << 27 | job], dtype="<u4")]
                jobs.append([job, b, at, len(cmd), pkg.placement[ti]])
                at += len(cmd) + 1
                used = sum(e[5] for e in pkg.placement[ti])
                clocks += len(cmd) * xp.PROGRAM_CMD + T.positions(g, op) * (used * xp.BEAT + xp.MVM)
                state[b] = cells
                job += 1
            rec["folds"].append({"pe": p, "fold": f, "filters": [lo, hi - 1], "input_rows": rows, "attrs": pkg.attrs,
                                 "input_split_bits": pkg.input_split_bits, "tdc": pkg.required_tdc_time_out, "jobs": jobs})
        rec["jobs"] = job - rec["first_job"]
        layers.append(rec)
    words.append(np.asarray([cp.op_end()], dtype="<u4"))
    data = np.concatenate(words)
    (folder / PROGRAM).write_bytes(data.tobytes())
    info = {"file": PROGRAM, "word": "32-bit little-endian", "bytes": int(data.nbytes), "jobs": job, "cell_bits": 1,
            "crossbars": CROSSBARS, "cell_writes": at - job,
            "estimated_seconds_per_input": round(clocks / CROSSBARS / (CLOCK_MHZ * 1e6), 1), "clock_mhz": CLOCK_MHZ,
            "instructions": {"CMD": "bits 31..28 = 1, bit 27 crossbar, bits 21..0 the X2 command word (to the chip)",
                             "RUN": "bits 31..28 = 5, bit 27 crossbar, bits 23..0 job: for the host's loader (see how_to_run)",
                             "END": "bits 31..28 = 15"},
            "how_to_run": "RUN n: for every output position send CLEAR; one COMPUTE beat per used row r (last row: last = 1), "
                          "pwm = the uint8 input (int8 value + 128) that program_map gives row r; then READ accumulators 0 and 1. "
                          "Add the values of all jobs of a filter; zero-point correction, bias and requantization are the host's",
            "placement": "[group, first input, first output cell column, row, column, rows, columns] on the crossbar; "
                         "16 columns = one filter (8 positive digits, 8 negative)",
            "host_protocol": {k: v for k, v in cp.HOST_PROTOCOL.items() if k != "SELECT"},
            "job": "[job, crossbar, first word in the file, cell writes, placement]"}
    (folder / MAP).write_text(json.dumps({**info, "layers": layers}, separators=(",", ":"), default=int), encoding="utf-8")
    return {k: info[k] for k in ("bytes", "jobs", "cell_writes", "cell_bits", "crossbars", "estimated_seconds_per_input", "clock_mhz")}


def read(folder, hw):
    """The program from its files alone: (map, {job: cells the crossbar holds at its RUN})."""
    folder = Path(folder)
    pm = json.loads((folder / MAP).read_text(encoding="utf-8"))
    w = np.frombuffer((folder / PROGRAM).read_bytes(), dtype="<u4").astype(np.int64)
    if not len(w) or w[-1] != cp.op_end() or (w[:-1] >> 28 == cp.OP_END).any():
        raise ValueError("the program does not end with one END: the file is cut or damaged")
    state = np.zeros((CROSSBARS, hw["x2"]["rows"], hw["x2"]["cols"]), dtype=np.uint8)
    cells, start = {}, 0
    for i in np.nonzero(w >> 28 == OP_RUN)[0]:
        c = w[start:i]
        b = c >> 27 & 1
        if len(c) and not ((c >> 28 == cp.OP_CMD) & np.isin(c & 3, (SET, RESET))).all():
            raise ValueError(f"word {start}..{i}: not a cell write")
        state[b, c >> 2 & 31, c >> 7 & 31] = (c & 3) == SET
        cells[int(w[i] & 0xFFFFFF)] = state[w[i] >> 27 & 1].copy()
        start = i + 1
    return pm, cells


def layer_sums(rec, cells, u, hw):
    """One layer's sums (positions, K), computed with the cells read from the file."""
    a = rec["attrs"]
    y = np.zeros((u.shape[0], a["K"]), dtype=np.int64)
    for f in rec["folds"]:
        lo, hi = f["filters"][0], f["filters"][1] + 1
        pkg = xp.LayerPackage("file", f["attrs"], hw, f["input_split_bits"], [j[4] for j in f["jobs"]],
                              [cells[j[0]] for j in f["jobs"]], None, f["tdc"], 0)
        y[:, lo:hi] += xp.layer_sums(pkg, _inputs(u, lo, hi, f["input_rows"], (a["groups"], a["K"])))
    return y


def expand(folder, pm, u, hw, jobs, positions):
    """The first `jobs` jobs of the file (layer 1) as the exact words the chip gets: the file's own cell writes, each RUN
    replaced by its CLEAR / COMPUTE / READ for `positions` real input positions. Returns (words, expected reads)."""
    w = np.frombuffer((Path(folder) / PROGRAM).read_bytes(), dtype="<u4").astype(np.int64)
    rec = pm["layers"][0]
    cells = read(folder, hw)[1]
    out, want = [], []
    for f in rec["folds"]:
        lo, hi = f["filters"][0], f["filters"][1] + 1
        uu = _inputs(u, lo, hi, f["input_rows"], (rec["attrs"]["groups"], rec["attrs"]["K"]))[positions]
        for k, (job, b, first, n, place) in enumerate(f["jobs"]):
            if job >= jobs:
                return [*out, cp.op_end()], want
            pkg = xp.LayerPackage("file", f["attrs"], hw, f["input_split_bits"], [place], [cells[job].astype(np.int64)], None, f["tdc"], 0)
            out += [int(v) for v in w[first:first + n]]
            for x in uu:
                out.append(cp.op_clear(b))
                out += [cp.op_cmd(b, 0, cp.cmd_word(*c)) for c in xp.compute_beats(pkg, 0, x, 0)]
                out += [cp.op_read(b, 0), cp.op_read(b, 1)]
                row = np.zeros(hw["x2"]["rows"], dtype=np.int64)
                for grp, ro, co, r0, c0, nr, nc in place:
                    row[r0:r0 + nr] = x[grp][ro:ro + nr]
                digit = np.asarray([1 << i for i in range(8)] + [-(1 << i) for i in range(8)])
                cols = row @ cells[job].astype(np.int64)
                want += [int(cols[s:s + 16] @ digit) for s in (0, 16)]
    return [*out, cp.op_end()], want


def bitstream(folder, log):
    """Build the engine's bitstream (x2c build), audit it bit for bit, copy it. Returns its facts; "error" if not built."""
    from x2c import paths
    for tool in ("yosys", "nextpnr-generic"):
        if not shutil.which(tool):
            return {"error": f"{tool} is not on PATH (OSS CAD Suite)"}
    if not (paths.ROOT / "sky130-reram-fpga").is_dir():
        return {"error": "the chip repository sky130-reram-fpga is not cloned in the project folder"}
    with open(log, "w", encoding="utf-8") as f:
        subprocess.run([sys.executable, "-m", "x2c", "build", "--example", cp.ENGINE_DESIGN], cwd=paths.ROOT, stdout=f, stderr=f)
    d = paths.ROOT / "chip_build" / cp.ENGINE_DESIGN
    rep = json.loads((d / "flow_report.json").read_text(encoding="utf-8")) if (d / "flow_report.json").is_file() else {}
    a = rep.get("bitstream_audit") or {}
    if rep.get("status") != "ok" or not a.get("structural_ok") or a.get("missing") or a.get("unexplained"):
        return {"error": f"the bitstream build failed ({rep.get('failure') or rep.get('status') or 'no report'}); see {Path(log).name}"}
    shutil.copy2(d / f"{cp.ENGINE_DESIGN}.bit", Path(folder) / BITSTREAM)
    shutil.copy2(d / "design.pcf", Path(folder) / "pins.pcf")
    return {"bytes": rep["bitstream_bytes"], "audited_bits": f"{a['set_bits']}/{a['required_bits']}", "design": cp.ENGINE_DESIGN}


def replay(folder, pm, u, hw, cfg, work, jobs=12):
    """The first jobs of the program with real inputs, on the bitstream in the chip's fabric RTL (needs FABulous), else on
    the engine's RTL. Returns {"on", "ok", ...}."""
    from x2c.commands.deploy import Replay
    if not shutil.which("iverilog"):
        return {"on": None, "ok": None, "why": "iverilog is not on PATH"}
    words, want = expand(folder, pm, u, hw, jobs, sorted({0, u.shape[0] // 2, u.shape[0] - 1}))
    fabric = bool(os.environ.get("X2C_FABULOUS_PYTHON")) and (Path(folder) / BITSTREAM).is_file()
    work = Path(work)
    work.mkdir(parents=True, exist_ok=True)
    r = Replay(work, cfg, engine="fabric" if fabric else "rtl", say=lambda s: None, listen=True)
    got, clocks, bad = r.run("first_jobs", words)
    on = "the bitstream in the chip's fabric RTL" if fabric else "the engine's RTL (not the bitstream)"
    try:                                          # a record to look at must never stop the run
        from x2c.verification.dataflow import chip_page
        flow = chip_page(work / "first_jobs_trace.txt", work / "first_jobs.vcd", words, want, pm, on, work.parent / "dataflow")
    except Exception as e:
        flow = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    (work / "replay.vvp").unlink(missing_ok=True)       # the compiled simulator: 10 MB nobody reads
    return {"dataflow": flow, "on": "the bitstream in the chip's fabric RTL" if fabric else "the engine's RTL (not the bitstream)",
            "ok": got == want and not bad and r.settings_ok is not False, "jobs": min(jobs, pm["jobs"]), "reads": len(want),
            "reads_equal": sum(a == b for a, b in zip(got, want)), "clocks": clocks, "expected": want, "got": got}


README = """# The two files for the chip: {name}

| | File | What it is | When it is loaded |
|---|---|---|---|
| 1 | `{bit}` | configures the eFPGA: the engine that drives the 2 crossbars ({bits} bytes; the same for every model) | once, at power-up |
| 2 | `{prog}` | {name} on the crossbars, from its mapping file: {writes:,} cell writes in {jobs:,} jobs ({mb:.1f} MB, 1-bit cells) | sent by the host while the model runs |

Beside them, for the host's software: `program_map.json` (which input feeds each row, which output each column is; how to
run) and `pins.pcf` (signal -> chip pin).

Checked: {checked}

What the board still needs (not made here):
- **A host program** on the board that loads file 1, then walks file 2: it sends the cell writes, and at each RUN sends
  the input bytes and reads the sums. The picture cannot be inside file 2: each layer's input is the previous layer's result.
- The host also runs what is not a matrix product (requantization, SiLU, add, concat, ...), with the numbers in the .tflite.
- The chip has 2 crossbars, so the jobs take turns on them: about {sec:,.0f} s per input at {mhz} MHz (x2c's cost model, host time
  not included).

Not tested on silicon: there is no chip yet.
"""


def make(g, m, name, it, hw4, folder, logs):
    """Both files, checked. Returns {"ok", "summary", ...}; the reference tensors come from `it` (already run)."""
    import copy
    import x2c.verification.tflite as T
    from x2c.commands.deploy import engine_x2_config
    hw, cfg = copy.deepcopy(hw4), engine_x2_config()
    hw["x2"]["cell_bits"] = 1
    folder, logs = Path(folder), Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    prog = write(g, m, hw, folder, cfg.tdc_time_out)
    pm, cells = read(folder, hw)
    rows, first = [], None
    for op, rec in zip([o for o in g.ops if o.type in T.CONV_OPS], pm["layers"]):
        x = np.asarray(it.get_tensor(T.data_in(op)))
        ref = np.asarray(it.get_tensor(op.outputs[0]))
        batch = x.shape[0] if x.ndim == 4 and ref.ndim == 4 else 1
        differ = 0
        for b in range(batch):
            L = T.conv_layer(g, op, T.layer_x(op, x[b:b + 1] if batch > 1 else x), compute=False)
            first = L["u"] if first is None else first
            corr = L["bias"] - (128 + L["zp_in"]) * L["w"].reshape(L["attrs"]["K"], -1).sum(axis=1)
            y = T.requantize(L, layer_sums(rec, cells, L["u"], hw) + corr).astype(np.int8)
            differ += int((y.reshape(-1) != (ref[b] if batch > 1 else ref).reshape(-1)).sum())
        rows.append({"layer": rec["layer"], "name": rec["name"], "jobs": rec["jobs"], "values": int(ref.size), "differ": differ})
    exact = sum(r["differ"] == 0 for r in rows)
    bit = bitstream(folder, logs / "bitstream_build.txt")
    rep = replay(folder, pm, first, hw, cfg, logs / "replay") if "error" not in bit else {"on": None, "ok": None, "why": "no bitstream"}
    ok = exact == len(rows) and "error" not in bit and rep["ok"] is True
    checked = (f"{exact}/{len(rows)} layers computed from file 2 alone equal TFLite; "
               + (f"file 1 NOT BUILT: {bit['error']}" if "error" in bit else f"file 1 audited, {bit['audited_bits']} bits; "
                  + (f"first {rep['jobs']} jobs on {rep['on']}: {rep['reads_equal']}/{rep['reads']} reads right" if rep["on"] else f"no simulation: {rep['why']}")))
    (folder / "README.md").write_text(README.format(
        name=name, bit=BITSTREAM, prog=PROGRAM, bits=f"{bit['bytes']:,}" if "bytes" in bit else "NOT BUILT", writes=prog["cell_writes"],
        jobs=prog["jobs"], mb=prog["bytes"] / 1e6, checked=checked, sec=prog["estimated_seconds_per_input"], mhz=CLOCK_MHZ), encoding="utf-8")
    return {"ok": ok, "summary": f"{BITSTREAM} + {PROGRAM} ({prog['bytes'] / 1e6:.1f} MB, 1-bit cells): {checked}",
            "program": prog, "bitstream": bit, "replay": rep, "layers": rows, "folder": folder.as_posix()}
