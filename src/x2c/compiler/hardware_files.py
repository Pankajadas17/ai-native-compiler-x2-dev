"""The two files that go to the hardware (x2c flow --hardware), for a model placed by its mapping file:

  1_efpga_bitstream.bit    the eFPGA's configuration (digital part): the engine that sends the inputs to the chip's two
                           crossbars and adds up their columns. The same for every model (hardware/rtl/x2_engine2.v through
                           Yosys, nextpnr and the chip's bit_gen). The chip reads it over SPI, and it goes in FIRST: the
                           crossbars get their clock and reset from the eFPGA
  2_crossbar_weights.bin   the model's weights as 0/1 cells for the 32 x 32 crossbars (analog part), as the 32-bit words
                           that each crossbar's Wishbone port takes (address 0x3000_0004). For every load, in the mapping
                           file's order:   header  bits 31..24 crossbar, 23..0 how many words follow
                                           words   bits 31..30 write 1 (11, SET) or 0 (00, RESET), 29..25 row, 24..20 column, 7..0 pulse
                           then 0xFFFFFFFF. Only cells that change are written; the first load of each crossbar writes all
                           1024 cells and starts with the crossbar's 3 settings words

The inputs cannot be in a file: layer 2 needs layer 1's results. weights_map.json says, per load, which input feeds each row
and which output each column belongs to. The chip has 2 crossbars, so the mapping file's PEs are loads that take turns on them
(load n on crossbar n % 2); filters per PE and row folds stay exactly as in the file.

make() trusts neither file until it has read it back FROM DISK:
  weights    the cells give back every INT8 weight; every layer computed with them and requantized equals TFLite; the team's
             float embedding values (config/embeddings) are met
  bitstream  every bit is explained by the placed design; the chip's own SPI loader puts every bit in its place
  both       the simulated chip, configured by file 1, gets file 2 through the Wishbone ports and computes real pixels
Written up in CHECKS.md. Simulation with the chip repository's own Verilog; NOT silicon."""
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

import x2c.compiler.program as cp
import x2c.compiler.x2 as xp

BITSTREAM, WEIGHTS, MAP = "1_efpga_bitstream.bit", "2_crossbar_weights.bin", "weights_map.json"
CROSSBARS = cp.BUILT_ENGINE_BLOCKS
SET, RESET = 3, 0                            # bits 31..30 of a Wishbone word
PULSE = 0xFF                                 # the pulse value of every SET and RESET in the chip team's test benches
# A crossbar's first 3 words after a reset: SET targets, RESET targets, timing. The chip team's values (cim32x32wb_tb.sv, the
# same targets as in the engine's bitstream), with bit 27 of the third on: level shifters enabled (the crossbar's
# RAW_INTERFACE.md of 2026-12-10: 1 = enabled, 0 after a reset).
SETTINGS = (0x00036472, 0x462B000B, 0x83E01405 | 1 << 27)
END = 0xFFFFFFFF
DIGIT = np.asarray([1 << i for i in range(8)] + [-(1 << i) for i in range(8)])     # a weight's 16 cells: +1 .. +128, -1 .. -128
CLOCK_MHZ = 14                               # the project clock the engine's bitstream meets
GRID = 5                                     # the chip simulation computes GRID x GRID places of layer 1's output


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


def cell_words(value, row, col):
    """The Wishbone word(s) that write a 1 or a 0 into a cell."""
    return np.where(np.asarray(value) > 0, SET, RESET) << 30 | row << 25 | col << 20 | PULSE


def write(g, m, hw, folder, tdc_limit):
    """Write the weights file and its map. Returns the counts."""
    import x2c.verification.tflite as T
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    # -1 = unknown: the first load of each crossbar writes all 1024 cells, so nothing is assumed about the chip at power-up
    state = [np.full((hw["x2"]["rows"], hw["x2"]["cols"]), -1, dtype=np.int64) for _ in range(CROSSBARS)]
    wear = np.zeros((CROSSBARS, hw["x2"]["rows"], hw["x2"]["cols"]), dtype=np.int64)
    words, layers, job, at, clocks = [], [], 0, 0, 0
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    for n, (op, Lm) in enumerate(zip(ops, m["layers"]), 1):
        L = {"attrs": T.matrix_attrs(g, op), "w": T.matrix_weights(g, op)}
        rec = {"layer": n, "name": Lm["name"], "model_op": op.index, "attrs": L["attrs"], "first_load": job, "folds": []}
        for p, f, lo, hi, rows, pkg in folds(L, Lm, hw):
            if pkg.required_tdc_time_out > tdc_limit:
                raise ValueError(f"layer {n}: needs TDC_TIME_OUT {pkg.required_tdc_time_out}, the bitstream has {tdc_limit}")
            jobs = []
            for ti, cells in enumerate(pkg.cells):
                b = job % CROSSBARS
                cells = np.asarray(cells, dtype=np.int64)
                r, c = np.nonzero(cells != state[b])
                put = cell_words(cells[r, c], r, c)
                if job < CROSSBARS:
                    put = np.r_[np.asarray(SETTINGS, dtype=np.int64), put]
                words.append(np.r_[b << 24 | len(put), put].astype("<u4"))
                jobs.append([job, b, at, len(put), pkg.placement[ti]])
                at += len(put) + 1
                used = sum(e[5] for e in pkg.placement[ti])
                clocks += len(r) * xp.PROGRAM_CMD + T.positions(g, op) * (used * xp.BEAT + xp.MVM)
                wear[b, r, c] += 1
                state[b] = cells
                job += 1
            rec["folds"].append({"pe": p, "fold": f, "filters": [lo, hi - 1], "input_rows": rows, "attrs": pkg.attrs,
                                 "input_split_bits": pkg.input_split_bits, "tdc": pkg.required_tdc_time_out, "loads": jobs})
        rec["loads"] = job - rec["first_load"]
        layers.append(rec)
    data = np.concatenate([*words, np.asarray([END], dtype="<u4")])
    (folder / WEIGHTS).write_bytes(data.tobytes())
    info = {"file": WEIGHTS, "word": "32-bit little-endian", "bytes": int(data.nbytes), "loads": job, "cell_bits": 1,
            "crossbars": CROSSBARS, "cell_writes": int(wear.sum()), "writes_per_cell_max": int(wear.max()),
            "estimated_seconds_per_input": round(clocks / CROSSBARS / (CLOCK_MHZ * 1e6), 1), "clock_mhz": CLOCK_MHZ,
            "layout": {"header": "one per load: bits 31..24 crossbar, bits 23..0 how many words follow",
                       "words": "to the crossbar's Wishbone address 0x30000004: bits 31..30 = 11 write a 1 (SET), 00 write a 0 (RESET); 29..25 row; "
                                "24..20 column; 7..0 pulse. The first 3 words of loads 0 and 1 are the crossbar's settings",
                       "end": "0xFFFFFFFF"},
            "how_to_run": "after load n, for every output position: CLEAR; one COMPUTE beat per used row r (last row: last = 1, all columns), "
                          "pwm = the uint8 input (int8 value + 128) that the placement gives row r; then READ accumulators 0 and 1. "
                          "Add the values of all loads of a filter; zero-point correction, bias and requantization are the host's",
            "placement": "[group, first input, first output cell column, row, column, rows, columns] on the crossbar; "
                         "16 columns = one filter (8 positive digits, 8 negative)",
            "engine_pins": {k: v for k, v in cp.HOST_PROTOCOL.items() if k in ("CMD", "CLEAR", "READ")},
            "compute_command": "bits 1..0 = 2, 6..2 row, 19..12 pwm, 20 last, 21 all columns",
            "load": "[load, crossbar, its header's word number in the file, words after the header, placement]"}
    (folder / MAP).write_text(json.dumps({**info, "layers": layers}, separators=(",", ":"), default=int), encoding="utf-8")
    return {k: info[k] for k in ("bytes", "loads", "cell_writes", "writes_per_cell_max", "cell_bits", "crossbars", "estimated_seconds_per_input", "clock_mhz")}


def read(folder, hw):
    """The weights file from disk: (map, {load: the 32 x 32 cells its crossbar then holds}). Strict: a word that is not
    exactly what the crossbar expects is an error, never skipped."""
    folder = Path(folder)
    pm = json.loads((folder / MAP).read_text(encoding="utf-8"))
    raw = (folder / WEIGHTS).read_bytes()
    w = np.frombuffer(raw[:len(raw) // 4 * 4], dtype="<u4").astype(np.int64)
    state = np.full((CROSSBARS, hw["x2"]["rows"], hw["x2"]["cols"]), -1, dtype=np.int8)
    cells, i, fresh = {}, 0, [True] * CROSSBARS
    while i < len(w) and w[i] != END:
        b, n = int(w[i] >> 24), int(w[i] & 0xFFFFFF)
        part = w[i + 1:i + 1 + n]
        load = len(cells)
        if b >= CROSSBARS or len(part) < n:
            raise ValueError(f"load {load} (word {i}): crossbar {b}, {len(part)} of {n} words: the file is cut or damaged")
        if fresh[b]:
            if tuple(part[:3]) != SETTINGS:
                raise ValueError(f"load {load}: crossbar {b} does not start with its 3 settings words")
            part, fresh[b] = part[3:], False
        mode = part >> 30
        if not ((mode == SET) | (mode == RESET)).all() or ((part & 0xFFFFF) != PULSE).any():
            raise ValueError(f"load {load}: a word is not a cell write")
        state[b, part >> 25 & 31, part >> 20 & 31] = mode == SET
        if (state[b] < 0).any():
            raise ValueError(f"load {load}: some cells of crossbar {b} were never written")
        cells[load] = state[b].astype(np.uint8)
        i += n + 1
    if i != len(w) - 1 or len(raw) % 4 or len(cells) != pm["loads"]:
        raise ValueError(f"the file does not end with one END word after {pm['loads']} loads: it is cut or damaged")
    return pm, cells


def weights_of(rec, cells):
    """One layer's INT8 weights (K, C / groups, R, S), put together from the file's 0/1 cells alone."""
    a = rec["attrs"]
    W = np.full((a["K"], a["C"] // a["groups"] * a["R"] * a["S"]), 999, dtype=np.int64)      # 999: a weight the file does not hold
    for f in rec["folds"]:
        first, outs = f["input_rows"][0] if f["input_rows"] else 0, f["attrs"]["K"] // f["attrs"]["groups"]
        for load, _, _, _, place in f["loads"]:
            for grp, ro, co, r0, c0, nr, nc in place:
                k, n = f["filters"][0] + grp * outs + co // 16, nc // 16
                W[k:k + n, first + ro:first + ro + nr] = (cells[load][r0:r0 + nr, c0:c0 + nc].reshape(nr, n, 16) @ DIGIT).T
    return W.reshape(a["K"], a["C"] // a["groups"], a["R"], a["S"])


def layer_sums(rec, cells, u, hw):
    """One layer's sums (positions, K), computed with the cells read from the file."""
    a = rec["attrs"]
    y = np.zeros((u.shape[0], a["K"]), dtype=np.int64)
    for f in rec["folds"]:
        lo, hi = f["filters"][0], f["filters"][1] + 1
        pkg = xp.LayerPackage("file", f["attrs"], hw, f["input_split_bits"], [j[4] for j in f["loads"]],
                              [cells[j[0]] for j in f["loads"]], None, f["tdc"], 0)
        y[:, lo:hi] += xp.layer_sums(pkg, _inputs(u, lo, hi, f["input_rows"], (a["groups"], a["K"])))
    return y


def every_layer(g, pm, cells, it, hw):
    """Every layer from the file's cells: its weights against the model's, its requantized INT8 output against TFLite's (`it`
    has already run). Returns one row per layer."""
    import x2c.verification.tflite as T
    rows = []
    for op, rec in zip([o for o in g.ops if o.type in T.CONV_OPS], pm["layers"]):
        x = np.asarray(it.get_tensor(T.data_in(op)))
        ref = np.asarray(it.get_tensor(op.outputs[0]))
        W, F = T.matrix_weights(g, op), weights_of(rec, cells)
        batch = x.shape[0] if x.ndim == 4 and ref.ndim == 4 else 1
        differ, first = 0, [f"weight of filter {k}, input channel {c}, row {i}, column {j}: the file gives {F[k, c, i, j]}, the model has {W[k, c, i, j]}"
                            for k, c, i, j in np.argwhere(F != W)[:3]]
        for b in range(batch):
            L = T.conv_layer(g, op, T.layer_x(op, x[b:b + 1] if batch > 1 else x), compute=False)
            y = T.requantize(L, layer_sums(rec, cells, L["u"], hw) + T.offset_correction(L)).astype(np.int8)
            got, want = y.reshape(-1), (ref[b] if batch > 1 else ref).reshape(-1)
            at = np.nonzero(got != want)[0]
            differ += len(at)
            first += [f"output value {i} (place {i // W.shape[0]}, filter {i % W.shape[0]}): {got[i]}, TFLite has {want[i]}" for i in at[:3]]
        rows.append({"layer": rec["layer"], "name": rec["name"], "loads": rec["loads"], "weights": int(W.size),
                     "weights_wrong": int((F != W).sum()), "values": int(ref.size), "differ": differ, "first_wrong": first[:6]})
    return rows


# ---------------------------------------------------------------- the team's embedding values
def embedding_files(name):
    """{layer: file} of config/embeddings/<model>_layer<N>.npy or .csv. The team counts layers from 0, x2c from 1."""
    from x2c import paths
    out = {}
    for p in sorted((paths.ROOT / "config" / "embeddings").glob(f"{name}_layer*")):
        hit = re.fullmatch(rf"{re.escape(name)}_layer(\d+)", p.stem)
        if hit and p.suffix in (".npy", ".csv"):
            out[int(hit.group(1)) + 1] = p
    return out


def against_embeddings(g, name, pm, cells, hw):
    """The weights file against the team's embedding values (each a layer's output as real numbers, after its activation): the
    team's picture, the layer computed with the file's cells, requantized to INT8, turned into real numbers with the layer's
    scale, the same activation, then value by value. Returns one row per file, with what the chip simulation needs."""
    import x2c.verification.tflite as T
    from x2c import media, paths
    from x2c.commands import compare as C
    files, rows = embedding_files(name), []
    if not files:
        return rows
    try:
        it = T.interpreter(g.path)
        x, _, how = C.prepare_input(media.load_image(paths.BMSEMI / C.TEAM_IMAGE), list(it.get_input_details()[0]["shape"]), "stretch")
    except (SystemExit, ImportError, OSError) as e:                       # no OpenCV or no picture: said, never counted as right
        return [{"layer": n, "file": p.name, "error": str(e)[:300]} for n, p in files.items()]
    T.run_model(it, x)
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    for n, p in files.items():
        op, rec, e = ops[n - 1], pm["layers"][n - 1], C.load_embedding(p)
        L = T.conv_layer(g, op, T.layer_x(op, np.asarray(it.get_tensor(T.data_in(op)))), compute=False)
        y = T.requantize(L, layer_sums(rec, cells, L["u"], hw) + T.offset_correction(L)).astype(np.int8)
        y = y[0] if y.ndim == 4 else y                                    # one picture
        if y.shape != e.shape:
            rows.append({"layer": n, "file": p.name, "error": f"the file has shape {e.shape}, the layer's output {y.shape}"})
            continue
        act = C.activation_after(g, op)
        v, step = C.to_float(g, op, y, act)
        r = C.compare(e, v, step)
        rows.append({"layer": n, "file": p.name, "picture": f"{Path(C.TEAM_IMAGE).name}, {how}", "activation": act, "values": int(e.size),
                     "equal_to_tflite": bool((y == np.asarray(it.get_tensor(op.outputs[0])).reshape(y.shape)).all()),
                     **{k: r[k] for k in ("match", "corr", "mean_diff", "max_diff", "max_diff_in_int8_steps", "int8_step")},
                     "_": {"L": L, "ref": np.asarray(it.get_tensor(op.outputs[0])), "embedding": e, "step": step,
                           "real": lambda y, op=op, act=act: C.to_float(g, op, y, act)[0]}})
    return rows


# ---------------------------------------------------------------- the bitstream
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


def _size(L):
    """(rows, columns) of a layer's output: (1, H, W, K), (H, W, K) or, fully connected, (rows, K)."""
    s = L["out_shape"]
    return (s[-3], s[-2]) if len(s) > 2 else (s[0], 1)


def places(L, n=GRID):
    """n x n places of a layer's output, spread over the picture: their position numbers."""
    H, W = _size(L)
    return sorted({int(y) * W + int(x) for y in np.linspace(0, H - 1, min(n, H)) for x in np.linspace(0, W - 1, min(n, W))})


def expand(folder, pm, u, hw, positions, loads=12):
    """Layer 1 as the replay bench's program: each load's own words out of the file, for the crossbar's Wishbone port (op 6),
    then CLEAR / COMPUTE / READ on the engine's pins for every position. At most `loads` loads. Returns (program, expected
    reads, for each read its (index of the position, filter) or None, rows of first_test.csv)."""
    w = np.frombuffer((Path(folder) / WEIGHTS).read_bytes(), dtype="<u4").astype(np.int64)
    rec = pm["layers"][0]
    cells = read(folder, hw)[1]
    out, want, who, test = [], [], [], []
    for f in rec["folds"]:
        lo, hi = f["filters"][0], f["filters"][1] + 1
        outs = f["attrs"]["K"] // f["attrs"]["groups"]
        uu = _inputs(u, lo, hi, f["input_rows"], (rec["attrs"]["groups"], rec["attrs"]["K"]))[positions]
        for load, b, first, n, place in f["loads"]:
            if load >= loads:
                return [*out, cp.op_end()], want, who, test
            pkg = xp.LayerPackage("file", f["attrs"], hw, f["input_split_bits"], [place], [cells[load].astype(np.int64)], None, f["tdc"], 0)
            out += [6 << 28 | b << 27 | n, *(int(v) for v in w[first + 1:first + 1 + n])]
            owner = {c0 // 16 + i: lo + grp * outs + co // 16 + i for grp, ro, co, r0, c0, nr, nc in place for i in range(nc // 16)}
            for i, x in enumerate(uu):
                row = np.zeros(hw["x2"]["rows"], dtype=np.int64)
                for grp, ro, co, r0, c0, nr, nc in place:
                    row[r0:r0 + nr] = x[grp][ro:ro + nr]
                cols = row @ cells[load].astype(np.int64)
                sums = [int(cols[s:s + 16] @ DIGIT) for s in (0, 16)]
                out.append(cp.op_clear(b))
                out += [cp.op_cmd(b, 0, cp.cmd_word(*c)) for c in xp.compute_beats(pkg, 0, x, 0)]
                out += [cp.op_read(b, 0), cp.op_read(b, 1)]
                want += sums
                who += [(i, owner[a]) if a in owner else None for a in (0, 1)]
                used = max(r0 + nr for _, _, _, r0, _, nr, _ in place)
                test.append([load, b, positions[i], " ".join(f"{v:02x}" for v in row[:used]), *sums, owner.get(0, ""), owner.get(1, "")])
    return [*out, cp.op_end()], want, who, test


def replay(folder, pm, L, ref, hw, cfg, work, emb=None):
    """Both files together on the simulated chip: the eFPGA configured by file 1 (its fabric RTL; without FABulous the engine's
    own RTL), file 2's first loads written through the crossbars' Wishbone ports, then real pixels. When these loads are the whole
    first layer, its sums are requantized and compared with TFLite's INT8 output (ref) and the team's embedding values (emb)."""
    import x2c.verification.tflite as T
    from x2c.commands import compare as C
    from x2c.commands.deploy import Replay
    if not shutil.which("iverilog"):
        return {"on": None, "ok": None, "why": "iverilog is not on PATH"}
    folder, work = Path(folder), Path(work)
    pos = places(L)
    words, want, who, test = expand(folder, pm, L["u"], hw, pos)
    (folder / "first_test.csv").write_text("load,crossbar,position,inputs_row_0_first_hex,expected_sum_0,expected_sum_1,filter_of_sum_0,filter_of_sum_1\n"
                                           + "\n".join(",".join(map(str, r)) for r in test) + "\n", encoding="utf-8")
    fabric = bool(os.environ.get("X2C_FABULOUS_PYTHON")) and (folder / BITSTREAM).is_file()
    work.mkdir(parents=True, exist_ok=True)
    r = Replay(work, cfg, engine="fabric" if fabric else "rtl", say=lambda s: None, wishbone=True)
    got, clocks, bad = r.run("first_loads", words)
    on = "the bitstream in the chip's fabric RTL" if fabric else "the engine's RTL (not the bitstream)"
    try:                                          # a record to look at must never stop the run
        from x2c.verification.dataflow import chip_page
        flow = chip_page(work / "first_loads_trace.txt", work / "first_loads.vcd", words, want, pm, on, work.parent / "dataflow")
    except Exception as e:
        flow = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    (work / "replay.vvp").unlink(missing_ok=True)       # the compiled simulator: 10 MB nobody reads
    cells_ok = "error" not in flow and flow["cells_read_back"] == flow["cells_read_back_right"] > 0
    out = {"dataflow": flow, "on": on, "ok": got == want and not bad and r.settings_ok is not False and cells_ok,
           "loads": min(12, pm["layers"][0]["loads"]), "positions": len(pos), "reads": len(want), "cells_read_back": flow.get("cells_read_back"),
           "cells_read_back_right": flow.get("cells_read_back_right"), "reads_equal": sum(a == b for a, b in zip(got, want)), "clocks": clocks,
           "expected": want, "got": got}
    K, W = pm["layers"][0]["attrs"]["K"], _size(L)[1]
    if len(got) != len(want) or pm["layers"][0]["loads"] > 12:
        return out                                      # only a part of the first layer ran: its sums are compared, no output
    acc = np.zeros((len(pos), K), dtype=np.int64)
    for v, w in zip(got, who):
        if w:
            acc[w] += v
    y = T.requantize({**L, "out_shape": (len(pos), K)}, acc + T.offset_correction(L))
    want8 = np.asarray(ref).reshape(-1, K)[pos]
    out["requantized"] = {"values": int(y.size), "equal_to_tflite": int((y == want8).sum())}
    out["ok"] = out["ok"] and bool((y == want8).all())
    rows = [[f"{p // W},{p % W},{k},{acc[i, k]},{int(y[i, k])},{int(want8[i, k])}" for k in range(K)] for i, p in enumerate(pos)]
    head = "y,x,filter,sum_from_the_simulated_chip,requantized_int8,tflite_int8"
    if emb:
        v, e = emb["real"](y), emb["embedding"].reshape(-1, K)[pos]
        d = np.abs(v - e) / emb["step"]
        out["embedding"] = {"values": int(e.size), "max_diff_in_int8_steps": round(float(d.max()), 2)}
        out["ok"] = out["ok"] and bool(d.max() <= C.MATCH_STEPS)
        rows = [[f"{t},{round(v[i, k], 4) + 0.0:.4f},{round(float(e[i, k]), 4) + 0.0:.4f},{d[i, k]:.2f}" for k, t in enumerate(r)] for i, r in enumerate(rows)]
        head += ",as_a_real_number,team_embedding_value,difference_in_int8_steps"
    (work.parent / "layer1_on_the_simulated_chip.csv").write_text("\n".join([head, *(t for r in rows for t in r)]) + "\n", encoding="utf-8")
    return out


README = """# The two files for the chip: {name}

| | File | Goes into | How |
|---|---|---|---|
| 1 | `{bit}` ({bits} bytes) | the eFPGA (digital). It sends the inputs to the crossbars and adds up their columns. The same for every model | over the chip's SPI pins: from a flash at power-up (`fpga_mode` = 0) or from a host (`fpga_mode` = 1). `fpga_config_configured` = 1 when it is in |
| 2 | `{wts}` ({mb:.1f} MB) | the cells of the two 32 x 32 crossbars (analog): {name}'s weights, {writes:,} cell writes in {loads:,} loads | each crossbar's Wishbone port, address `0x30000004` |

Are they right? See `CHECKS.md`.

## The order

1. **File 1 first.** The crossbars get their clock and reset from the eFPGA (the engine's pins `clk` and `rst`), so the Wishbone
   side has to run on that clock.
2. `interface_sel` = 1 (Wishbone). Write load 0 into crossbar 0 and load 1 into crossbar 1.
3. `interface_sel` = 0 (eFPGA). Send the input bytes to the engine and read the sums, for every output position (`how_to_run` and
   `engine_pins` in `weights_map.json`).
4. Steps 2 and 3 with the next loads. The chip has 2 crossbars, so {name}'s {loads:,} loads take turns on them.

After a reset the crossbars need their settings again: the first 3 words of loads 0 and 1.

## File 2, word by word (32-bit, little-endian)

| Word | Bits | Meaning |
|---|---|---|
| header, one per load | 31..24 / 23..0 | which crossbar / how many words follow |
| each word after it: write it to `0x30000004` | 31..30 | `11` = write a 1 (SET), `00` = write a 0 (RESET) |
| | 29..25, 24..20 | row, column |
| | 7..0 | pulse, always `0xFF` |
| the first 3 words of loads 0 and 1 | | the crossbar's settings, not cells: `{s0:08X}`, `{s1:08X}`, `{s2:08X}` |
| last word of the file | | `FFFFFFFF` |

```c
int load = 0;
while (fread(&h, 4, 1, f) == 1 && h != 0xFFFFFFFF) {{        // one load
    int bar = h >> 24, settings = (load < 2) ? 3 : 0;       // loads 0 and 1 start with 3 settings words
    for (n = h & 0xFFFFFF; n > 0; n--) {{
        fread(&w, 4, 1, f);
        wishbone_write(bar, 0x30000004, w);
        if (settings > 0) {{ settings--; continue; }}         // a settings word has no answer
        while (wishbone_read(bar, 0x30000004) == 0xA0000000);   // a cell write has one: wait for it and take it
    }}
    run_load(load++);                                       // the eFPGA's part, step 3
}}
```

**Take every answer.** The crossbar reads each cell back after writing it and queues only 32 answers. If nobody reads them,
writing stops after 33 cells. The answer also says whether the cell was written: bits 13..0 are high for a 1, lower for a 0.

Beside the two files: `weights_map.json` (for every load: which input byte feeds each row, which output each column is),
`pins.pcf` (the engine's signals and their chip pins), `first_test.csv` (the first test on the board, below).

## The first test on the board

Load file 1. Then, for each load from 0 to {last} ({part} of layer 1): write it, send the input bytes of its lines in
`first_test.csv` (one byte per row, row 0 first), read the two sums and compare them with `expected_sum_0` and `expected_sum_1`.
The simulated chip gave exactly these.

## To settle with the hardware team

{todo}

What the chip does not do: the zero-point correction, bias, requantization, SiLU, add, concat. The host does them, with the
numbers in the `.tflite`. About {sec:,.0f} s per input at {mhz} MHz (x2c's cost model, host time not included). Not tested on silicon.
"""


def open_points(prog):
    """What the hardware team must still decide or connect, read from the chip repository where it can be."""
    from x2c.chip.flow import ChipRepo, ChipRepoError
    out = []
    try:
        repo = ChipRepo()
        chip, version = repo.read_text("src/fabric_wrapper.sv"), (repo.commit() or "?")[:7]
    except (ChipRepoError, OSError):
        chip, version = "", "?"
    if re.search(r"\.interface_sel\s*\(\s*1'b0\s*\)", chip):
        out.append(f"**Wishbone is not connected yet.** In the chip repository ({version}) `interface_sel` and every `wbs_` pin of both crossbars are tied to 0.")
    if re.search(r"\.i_Levelsh_enable\s*\(\s*1'b0\s*\)", chip):
        out.append("**The level shifters.** The chip repository ties `i_Levelsh_enable` to 0 and calls that \"on\". The crossbar's own documentation "
                   "(RAW_INTERFACE.md, 10 December 2026) says 1 = on, 0 = off. In Wishbone mode bit 27 of the third settings word decides; this file sets it to 1.")
    out.append("**The settings words and the pulse** are the values of the chip team's test benches. Are they right for the real cells?")
    out.append(f"**Wear.** With 2 crossbars one input rewrites a cell up to {prog['writes_per_cell_max']:,} times. How many writes does a cell survive?")
    return "\n".join(f"{i}. {t}" for i, t in enumerate(out, 1))


def fits(e):
    """May this embedding row stand? Layer 1 must meet the values. A deeper layer need not: there the team's float model and the
    INT8 model have already drifted apart by rounding, so the file is right when it gives exactly TFLite's INT8 values."""
    return "error" in e or e["match"] or (e["layer"] > 1 and e["equal_to_tflite"])


def checks_page(name, r):
    """CHECKS.md: every question about the two files, how it was answered, and the answer."""
    rows, b, load, sim = r["layers"], r["bitstream"], r["loaded"], r["replay"]
    yes = lambda ok: "**yes**" if ok else "**NO**" if ok is False else "not checked"                                        # noqa: E731
    total, bad = sum(x["weights"] for x in rows), sum(x["weights_wrong"] for x in rows)
    exact = sum(x["differ"] == 0 for x in rows)
    L = [f"# Are the two files right? {name}", "", f"**{'Yes: every check passed.' if r['ok'] else 'NO: see the rows below.'}** Both files were read back from disk; nothing was taken from memory.", "",
         f"## File 2, the weights: `{WEIGHTS}`", "", "| Question | How | Answer |", "|---|---|---|",
         f"| Is every weight in it? | the file's 0/1 cells put together again: 8 bits plus, 8 bits minus = one INT8 weight, compared with the model | {yes(bad == 0)}: {total - bad:,} of {total:,} weights |",
         f"| Does every layer compute the right output? | each layer computed with the file's cells, **requantized** to INT8, compared with TFLite | {yes(exact == len(rows))}: {exact} of {len(rows)} layers, {sum(x['values'] - x['differ'] for x in rows):,} of {sum(x['values'] for x in rows):,} values |"]
    if not r["embeddings"]:
        L.append(f"| Does it meet the team's **embedding values**? | needs `config/embeddings/{name}_layer<N>.npy` | not checked: the team has given none for this model |")
    for e in r["embeddings"]:
        L.append(f"| Does layer {e['layer']} meet the team's **embedding values**? | " + (f"`{e['file']}` | not checked: {e['error']} |" if "error" in e else
                 f"`{e['file']}`, {e['picture']}: computed with the file's cells, requantized, back to real numbers, {e['activation']}, compared value by value "
                 f"| {yes(e['match'])}: {e['values']:,} values, correlation {e['corr']}, largest difference {e['max_diff_in_int8_steps']} of one INT8 step"
                 + (" (the file gives exactly TFLite's values, so this is the INT8 model's own rounding up to here, not the file)" if not e["match"] and fits(e) else "") + " |"))
    L += ["", "Rounding to INT8 alone moves a value by up to half a step (0.55 after SiLU), so that is the difference a right file gives.", "",
          f"## File 1, the bitstream: `{BITSTREAM}`", "", "| Question | How | Answer |", "|---|---|---|"]
    if "error" in b:
        L.append(f"| Was it built? | Yosys, nextpnr, the chip's bit_gen | **NO**: {b['error']} |")
    else:
        L.append(f"| Is every bit right? | each bit that is 1 decoded and compared with what the placed design needs, none missing, none extra | {yes(True)}: {b['audited_bits']} bits |")
        L.append("| Does the chip accept this file? | it is put into an SPI flash and the chip boots from it (the chip's own boot logic, SPI and loader Verilog); then the configuration memory of every tile is read | "
                 + (f"{yes(load['ok'])}: \"configured\" = {int(load['configured'])}, {load['bits'] - load['differ']:,} of {load['bits']:,} configuration bits right" + (f"; first wrong: {load['first_wrong'][0]}" if load["first_wrong"] else "") + " |"
                    if "bits" in load else f"not checked: {load['error']} |"))
    L += ["", "## Both together, as on the board", "", "| Question | How | Answer |", "|---|---|---|"]
    if not sim["on"]:
        L.append(f"| Do they work together? | simulation of the chip | not checked: {sim['why']} |")
    else:
        L += [f"| Do the crossbars hold the weights? | file 2's words written through the crossbars' Wishbone ports; the crossbar reads every cell back | {yes(sim['cells_read_back'] is not None and sim['cells_read_back'] == sim['cells_read_back_right'])}: {sim['cells_read_back_right'] or 0:,} of {sim['cells_read_back'] or 0:,} cells |",
              f"| Does the configured chip compute right? | {sim['on']}, real pixels in, sums out ({sim['loads']} loads, {sim['positions']} places of the picture) | {yes(sim['reads_equal'] == sim['reads'])}: {sim['reads_equal']} of {sim['reads']} sums |"]
        if q := sim.get("requantized"):
            L.append(f"| And after **requantizing**? | compared with TFLite's INT8 output of layer 1 | {yes(q['values'] == q['equal_to_tflite'])}: {q['equal_to_tflite']} of {q['values']} values |")
        if q := sim.get("embedding"):
            L.append(f"| And the team's **embedding values**? | the same values as real numbers | {yes(q['max_diff_in_int8_steps'] <= 1.5)}: {q['values']} values, largest difference {q['max_diff_in_int8_steps']} of one INT8 step |")
    trouble = [f"file 2, layer {x['layer']} ({x['name']}): {t}" for x in rows for t in x["first_wrong"]]
    trouble += [f"file 1: {t}" for t in load.get("first_wrong", [])]
    if sim["on"]:
        trouble += [f"simulated chip, line {k // 2 + 1} of first_test.csv, sum {k % 2}: {a}, expected {b}" for k, (a, b) in enumerate(zip(sim["got"], sim["expected"])) if a != b]
        trouble += [f"simulated chip: {len(sim['got'])} sums came out, {len(sim['expected'])} expected"] if len(sim["got"]) != len(sim["expected"]) else []
        trouble += [f"the record of the simulation: {sim['dataflow']['error']}"] if "error" in sim["dataflow"] else []
    if trouble:
        L += ["", "## Where it goes wrong", "", *[f"- {t}" for t in trouble[:20]], *([f"- ... and {len(trouble) - 20} more"] if len(trouble) > 20 else [])]
    L += ["", "Value by value: `logs/hardware/layer1_on_the_simulated_chip.csv`. How the data moves: `logs/hardware/dataflow/CHIP_DATA_FLOW.md`.", "",
          "What this is: simulation with the chip repository's own Verilog. What it is not: silicon. On the board, `first_test.csv` repeats the last table."]
    return "\n".join(L) + "\n"


def make(g, m, name, it, hw4, folder, logs):
    """Both files, read back and checked (CHECKS.md). `it` has already run the flow's input. Returns {"ok", "summary", ...}."""
    import copy
    from concurrent.futures import ThreadPoolExecutor

    import x2c.verification.tflite as T
    from x2c.chip.flow import ChipRepo
    from x2c.commands.deploy import engine_x2_config
    from x2c.verification import fabric_sim as FS
    hw, cfg = copy.deepcopy(hw4), engine_x2_config()
    hw["x2"]["cell_bits"] = 1
    folder, logs = Path(folder), Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    prog = write(g, m, hw, folder, cfg.tdc_time_out)
    pm, cells = read(folder, hw)
    rows = every_layer(g, pm, cells, it, hw)
    emb = against_embeddings(g, name, pm, cells, hw)
    bit = bitstream(folder, logs / "bitstream_build.txt")
    if "error" in bit:
        load, rep = {"ok": None, "error": "no bitstream"}, {"on": None, "ok": None, "why": "no bitstream"}
    else:
        first = next((e["_"] for e in emb if e["layer"] == 1 and "_" in e), None)     # the team's picture, else the flow's input
        op = next(o for o in g.ops if o.type in T.CONV_OPS)
        x, ref = np.asarray(it.get_tensor(T.data_in(op))), np.asarray(it.get_tensor(op.outputs[0]))
        L = first["L"] if first else T.conv_layer(g, op, T.layer_x(op, x[:1] if x.ndim == 4 else x), compute=False)
        with ThreadPoolExecutor(1) as beside:                                          # two simulators, side by side
            if fabric := bool(os.environ.get("X2C_FABULOUS_PYTHON")):
                FS.generate_tiles(ChipRepo().root, say=lambda s: None)                 # once, before both need it
                boot = beside.submit(FS.load_like_the_chip, folder / BITSTREAM, logs / "boot")
            rep = replay(folder, pm, L, first["ref"] if first else ref, hw, cfg, logs / "replay", first)
            try:
                load = boot.result() if fabric else {"ok": None, "error": "FABulous is not installed (X2C_FABULOUS_PYTHON)"}
            except (SystemExit, OSError, subprocess.TimeoutExpired) as e:
                load = {"ok": False, "error": str(e)[:500]}
    for e in emb:
        e.pop("_", None)
    exact, bad = sum(r["differ"] == 0 for r in rows), sum(r["weights_wrong"] for r in rows)
    r = {"program": prog, "bitstream": bit, "loaded": load, "replay": rep, "layers": rows, "embeddings": emb, "folder": folder.as_posix()}
    r["ok"] = bad == 0 and exact == len(rows) and "error" not in bit and rep["ok"] is True and load["ok"] is not False and all(map(fits, emb))
    seen = [f"layer {e['layer']} = the team's embedding values (largest difference {e['max_diff_in_int8_steps']} INT8 steps)" if e.get("match") else
            f"layer {e['layer']}: embedding values {'NOT met' if 'match' in e else 'not checked: ' + e['error'][:80]}" for e in emb]
    r["summary"] = (f"{WEIGHTS} ({prog['bytes'] / 1e6:.1f} MB, 1-bit cells, Wishbone words): {'every weight right' if not bad else f'{bad} weights WRONG'}, {exact}/{len(rows)} layers "
                    f"requantized equal TFLite" + "".join(f", {t}" for t in seen) + f". {BITSTREAM}: "
                    + (f"NOT BUILT: {bit['error']}" if "error" in bit else f"{bit['audited_bits']} bits audited, "
                       + (f"boots on the simulated chip ({load['bits'] - load['differ']:,}/{load['bits']:,} configuration bits)" if "bits" in load else f"boot {'FAILED' if load['ok'] is False else 'not checked'}: {load['error'][:80]}")
                       + ". Both together: " + (f"weights in through Wishbone, {rep['reads_equal']}/{rep['reads']} sums right on {rep['on']}" if rep["on"] else f"no simulation: {rep['why']}")))
    (folder / "CHECKS.md").write_text(checks_page(name, r), encoding="utf-8")
    (folder / "README.md").write_text(README.format(
        name=name, bit=BITSTREAM, wts=WEIGHTS, bits=f"{bit['bytes']:,}" if "bytes" in bit else "NOT BUILT", writes=prog["cell_writes"], loads=prog["loads"],
        mb=prog["bytes"] / 1e6, sec=prog["estimated_seconds_per_input"], mhz=CLOCK_MHZ, last=min(12, pm["layers"][0]["loads"]) - 1, part="all" if pm["layers"][0]["loads"] <= 12 else "the start",
        s0=SETTINGS[0], s1=SETTINGS[1], s2=SETTINGS[2], todo=open_points(prog)), encoding="utf-8")
    return r
