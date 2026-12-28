"""The two files that go to the hardware (x2c flow --hardware), for a model placed by its mapping file:

  1_efpga_bitstream.bit    the eFPGA's configuration (digital part): it sends the inputs to the chip's two crossbars, adds up
                           their columns and computes everything that comes after them: parts of a split sum, bias,
                           requantization, SiLU, ADD, SUB, tables, maximum (hardware/rtl/x2_engine3.v through Yosys, nextpnr
                           and the chip's bit_gen). The same for every model. The chip reads it over SPI, and it goes in
                           FIRST: the crossbars get their clock and reset from the eFPGA
  2_crossbar_weights.bin   the model's weights as 0/1 cells for the 32 x 32 crossbars (analog part), as the 32-bit words
                           that each crossbar's Wishbone port takes (address 0x3000_0004). For every load, in the mapping
                           file's order:   header  bits 31..24 crossbar, 23..0 how many words follow
                                           words   bits 31..30 write 1 (11, SET) or 0 (00, RESET), 29..25 row, 24..20 column, 7..0 pulse
                           then 0xFFFFFFFF. Only cells that change are written; the first load of each crossbar writes all
                           1024 cells and starts with the crossbar's 3 settings words. Nobody had a format for this file: this
                           one is x2c's, and the hardware team's Wishbone tool is built to read it. wishbone_sample.bin and
                           .csv are a small file in it, with what the tool must send and what the crossbar answers

What moves while the model runs cannot be in a file: layer 2 needs layer 1's results. Two lists say how: weights_map.json (per
load: which input feeds each row, which output each column belongs to) and efpga_numbers.json (per operation: which command of
the eFPGA computes it, with which numbers; compiler/efpga.py). The chip has 2 crossbars, so the mapping file's PEs are loads that
take turns on them (load n on crossbar n % 2); filters per PE and row folds stay exactly as in the file.

make() trusts no file until it has read it back FROM DISK:
  weights    the cells give back every INT8 weight; every layer computed with them and finished with the numbers file, the way the
             eFPGA computes, equals TFLite; the team's float embedding values (config/embeddings) are met
  bitstream  every bit is explained by the placed design; it is fast enough; the chip's own SPI loader puts every bit in its place
  both       the simulated chip, configured by file 1, gets file 2 through the Wishbone ports, computes real pixels to the
             finished INT8 values, and runs every other operation of the model on real values (verification/chip_run: a sample, every
             event recorded). The whole model, every layer and every place of the picture, runs on a faster simulation of the same chip
             (verification/whole_model), which must give the same events at the same clocks as the first one
Written up in CHECKS.md. Simulation with the chip repository's own Verilog; NOT silicon."""
import json
import math
import os
import re
import shutil
import subprocess
import traceback
from pathlib import Path

import numpy as np

import x2c.compiler.efpga as F
import x2c.compiler.program as cp
import x2c.compiler.x2 as xp

BITSTREAM, WEIGHTS, MAP, NUMBERS = "1_efpga_bitstream.bit", "2_crossbar_weights.bin", "weights_map.json", "efpga_numbers.json"
SAMPLE, SAMPLE_LIST = "wishbone_sample.bin", "wishbone_sample.csv"
PROOF = "proof/PROOF.html"                   # the weights file against the team's embedding values, for people (verification/weights_proof.py)
CROSSBARS = cp.BUILT_ENGINE_BLOCKS
ADDRESS = 0x30000004                         # where the crossbar's Wishbone port takes its words and gives its answers (cim32x32.sv)
SET, RESET = 3, 0                            # bits 31..30 of a Wishbone word
PULSE = 0xFF                                 # the pulse value of every SET and RESET in the chip team's test benches
# A crossbar's first 3 words after a reset: SET targets, RESET targets, timing. The chip team's values (cim32x32wb_tb.sv, the
# same targets as in the engine's bitstream), with bit 27 of the third on: level shifters enabled (the crossbar's
# RAW_INTERFACE.md of 2026-12-10: 1 = enabled, 0 after a reset).
SETTINGS = (0x00036472, 0x462B000B, 0x83E01405 | 1 << 27)
END = 0xFFFFFFFF
DIGIT = np.asarray([1 << i for i in range(8)] + [-(1 << i) for i in range(8)])     # a weight's 16 cells: +1 .. +128, -1 .. -128
CLOCK_MHZ = 14                               # the project clock; the bitstream must be at least this fast
GRID = 3                                     # the chip simulation computes 3 x 3 places of a layer's output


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
                          "pwm = the uint8 input (int8 value + 128) that the placement gives row r. Then, for both filters: FIN gives the finished INT8 "
                          "value. A filter whose sum is split over several loads: SUM after every load but the last (the 4 bytes that come back go "
                          "into C for the next one), FIN after the last. The numbers for it: " + NUMBERS,
            "placement": "[group, first input, first output cell column, row, column, rows, columns] on the crossbar; "
                         "16 columns = one filter (8 positive digits, 8 negative)",
            "engine_pins": {k: v for k, v in cp.HOST_PROTOCOL.items() if k in ("CMD", "CLEAR", "READ")},
            "unit_pins": F.PINS,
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


def write_sample(folder, sent, loads=4):
    """A small file to build and test the Wishbone tool with: wishbone_sample.bin = the first loads of the weights file, a complete file
    in the same format, and wishbone_sample.csv = word by word what the tool must send, and the answer. sent: every (crossbar, word,
    answer) that went through the simulated chip's Wishbone ports, in order; a load is taken only if exactly its words were sent.
    Returns {"loads", "words", "cells"}; 0 loads = no sample."""
    folder = Path(folder)
    for f in (SAMPLE, SAMPLE_LIST):
        (folder / f).unlink(missing_ok=True)
    w = np.frombuffer((folder / WEIGHTS).read_bytes(), dtype="<u4")
    lines, i, k, load, cells, fresh = ["word_number,word,what_it_is,crossbar,send_to,row,column,cell_becomes,answer"], 0, 0, 0, 0, [True] * CROSSBARS
    while load < loads and w[i] != END:
        b, n = int(w[i]) >> 24, int(w[i]) & 0xFFFFFF
        part = sent[k:k + n]
        if [(at, v) for at, v, _ in part] != [(b, int(v)) for v in w[i + 1:i + 1 + n]]:
            break
        lines.append(f"{i},0x{w[i]:08X},header of load {load}: the next {n} words are for crossbar {b},{b},not sent,,,,")
        for j, (_, v, answer) in enumerate(part):
            to = f"{i + 1 + j},0x{v:08X},{{}},{b},0x{ADDRESS:08X}"
            if fresh[b] and j < len(SETTINGS):
                lines.append(to.format(f"settings word {j + 1}") + ",,,,none")
            else:
                lines.append(to.format("cell") + f",{v >> 25 & 31},{v >> 20 & 31},{int(v >> 30 == SET)},0x{answer:08X}")
                cells += 1
        fresh[b], i, k, load = False, i + 1 + n, k + n, load + 1
    if load:
        lines.append(f"{i},0x{END:08X},the end,,not sent,,,,")
        (folder / SAMPLE).write_bytes(np.r_[w[:i], np.asarray([END], dtype="<u4")].astype("<u4").tobytes())
        (folder / SAMPLE_LIST).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"loads": load, "words": i + 1 if load else 0, "cells": cells}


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


def programs(steps):
    """The text of the programs that the model needs (softmax, top-k, a byte from an index), as they ran on the simulated chip."""
    import inspect

    from x2c.compiler import efpga_programs as P
    need = [f for does, f in {"SOFTMAX": P.softmax, "TOPK": P.topk, "LOOKUP": P.lookup}.items() if any(p["does"] == does for s in steps if s["where"] == "efpga" for _, p in F.pieces(s))]
    if not need:
        return {}
    how = ("Python. u.TAB(argument, data), u.E(argument, data), u.LUT(argument), u.MAX1(argument), u.MAX(argument), u.SUB(data, argument), u.MAC1(data, argument) and "
           "u.MAC(data, argument) are one command each. u.C(k, i, data) and u.M(k, i, data): argument 4 k + i. u.FIN(k): argument k. u.SUM(k): argument 16 + k, 4 bytes "
           "come back. u.table(t): 256 TAB. u.load(u.C or u.M, k, bytes): 4 commands. four(v): v as 4 bytes, low byte first. Every byte is 0..255. "
           "p: the operation's entry below, its planes, pages and exp in the order of TAB's argument. Everything else is a list in the memory.")
    return {"how_to_read": how, "ZERO": P.ZERO, "ONE": P.ONE, "SAME": "table[i] = i", "FITS": "table[128] = ONE, every other entry ZERO",
            **{f.__name__: inspect.getsource(f).splitlines() for f in (P.setup, *need)}}


def write_numbers(g, folder):
    """efpga_numbers.json: for every operation of the model, in order, where it runs and the numbers the eFPGA needs for it."""
    steps = F.plan(g)
    (Path(folder) / NUMBERS).write_text(json.dumps({"file": NUMBERS, "for": BITSTREAM, "where": F.WHERE, "commands": F.COMMANDS, "pins": F.PINS, "programs": programs(steps),
                                                    "operations": F.to_json(steps)}, separators=(",", ":"), default=int), encoding="utf-8")


def read_numbers(folder):
    return F.from_json(json.loads((Path(folder) / NUMBERS).read_text(encoding="utf-8"))["operations"])


def every_layer(g, pm, cells, steps, it, hw):
    """Every layer from the files alone: its weights against the model's; its sums from the file's cells, finished with the numbers
    file the way the eFPGA computes, against TFLite's INT8 output after the activation (`it` has already run). One row per layer."""
    import x2c.verification.tflite as T
    rows, by_op = [], {s["op"]: s for s in steps}
    for op, rec in zip([o for o in g.ops if o.type in T.CONV_OPS], pm["layers"]):
        step = by_op[op.index]
        here = "why" not in step                                          # else: requantized outside the eFPGA, said in CHECKS.md
        x = np.asarray(it.get_tensor(T.data_in(op)))
        ref = np.asarray(it.get_tensor(step["out"] if here else op.outputs[0]))
        W, W_file = T.matrix_weights(g, op), weights_of(rec, cells)
        batch = x.shape[0] if x.ndim == 4 and ref.ndim == 4 else 1
        differ, first = 0, [f"weight of filter {k}, input channel {c}, row {i}, column {j}: the file gives {W_file[k, c, i, j]}, the model has {W[k, c, i, j]}"
                            for k, c, i, j in np.argwhere(W_file != W)[:3]]
        for b in range(batch):
            L = T.conv_layer(g, op, T.layer_x(op, x[b:b + 1] if batch > 1 else x), compute=False)
            sums = layer_sums(rec, cells, L["u"], hw)
            y = F.finish(sums, step) if here else T.requantize(L, sums + T.offset_correction(L)).astype(np.int8)
            got, want = y.reshape(-1), (ref[b] if batch > 1 else ref).reshape(-1)
            at = np.nonzero(got != want)[0]
            differ += len(at)
            first += [f"output value {i} (place {i // W.shape[0]}, filter {i % W.shape[0]}): {got[i]}, TFLite has {want[i]}" for i in at[:3]]
        rows.append({"layer": rec["layer"], "name": rec["name"], "loads": rec["loads"], "weights": int(W.size), "in_the_efpga": here, "why_not": step.get("why"),
                     "activation": step.get("activation"), "weights_wrong": int((W_file != W).sum()), "values": int(ref.size), "differ": differ, "first_wrong": first[:6]})
    return rows


def every_operation(g, steps, it):
    """Every operation that the eFPGA does without the crossbars, with the numbers file, on TFLite's own inputs. One row each. edges: softmax
    values that differ by 1 because TFLite's 32-bit real numbers round an exact half the other way (verification/tflite.rounding_edges)."""
    import x2c.verification.tflite as T
    rows, by_index, kept = [], {op.index: op for op in g.ops}, F.held(g, steps, it.get_tensor)
    for s in (s for s in steps if s["where"] == "efpga"):
        op = by_index[s["op"]]
        ins = [kept.get(i, v) for i, v in zip(op.inputs, T._inputs(g, op, it.get_tensor))]
        y, edges = F.run(s, ins), 0
        got = [(y, s["out"])] if s["does"] != "TOPK" else [(y[1], s["places"])] + [(y[0], s["out"])] * (g.tensors[s["out"]].dtype == "int8")
        values = differ = 0
        for v, t in got:
            ref = np.asarray(it.get_tensor(t))
            v = v.astype(np.uint8) if s.get("gives") == "indexes" else v                                 # they come out as bytes
            values, differ = values + ref.size, differ + int((v.reshape(ref.shape) != ref).sum())
        if s["does"] == "SOFTMAX" and differ and T.rounding_edges(g, op, ins, y, np.asarray(it.get_tensor(s["out"])))[0]:
            edges, differ = differ, 0
        rows.append({"op": s["op"], "type": s["type"], "does": s["does"], "needs": s.get("needs"), "values": int(values), "differ": differ, "edges": edges})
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


def against_embeddings(g, name, pm, cells, steps, hw):
    """The files against the team's embedding values (each a layer's output as real numbers, after its activation): the team's
    picture, the layer computed with the file's cells, requantized to INT8 the way the eFPGA does it, turned into real numbers with
    the layer's scale, the same activation, then value by value. Returns one row per embedding file, and the interpreter that ran
    the team's picture (None: no picture)."""
    import x2c.verification.tflite as T
    from x2c import media, paths
    from x2c.commands import compare as C
    files, rows = embedding_files(name), []
    if not files:
        return rows, None
    try:
        it = T.interpreter(g.path)
        x, _, how = C.prepare_input(media.load_image(paths.BMSEMI / C.TEAM_IMAGE), list(it.get_input_details()[0]["shape"]), "stretch")
    except (SystemExit, ImportError, OSError) as e:                       # no OpenCV or no picture: said, never counted as right
        return [{"layer": n, "file": p.name, "error": str(e)[:300]} for n, p in files.items()], None
    T.run_model(it, x)
    ops, by_op = [op for op in g.ops if op.type in T.CONV_OPS], {s["op"]: s for s in steps}
    for n, p in files.items():
        op, rec, e = ops[n - 1], pm["layers"][n - 1], C.load_embedding(p)
        step = by_op[op.index]
        L = T.conv_layer(g, op, T.layer_x(op, np.asarray(it.get_tensor(T.data_in(op)))), compute=False)
        sums = layer_sums(rec, cells, L["u"], hw)
        y = (F.output(F.one_pass(sums, step["c"], step["M"], step["e"], step["once"]), step, F.IDENTITY) if "why" not in step
             else T.requantize(L, sums + T.offset_correction(L)).astype(np.int8)).reshape(L["out_shape"])
        y = y[0] if y.ndim == 4 else y                                    # one picture
        if y.shape != e.shape:
            rows.append({"layer": n, "file": p.name, "error": f"the file has shape {e.shape}, the layer's output {y.shape}"})
            continue
        act = C.activation_after(g, op)
        v, unit = C.to_float(g, op, y, act)
        r = C.compare(e, v, unit)
        rows.append({"layer": n, "op": op.index, "done": step["out"], "file": p.name, "picture": f"{Path(C.TEAM_IMAGE).name}, {how}", "activation": act, "values": int(e.size),
                     "equal_to_tflite": bool((y == np.asarray(it.get_tensor(op.outputs[0])).reshape(y.shape)).all()), "_": e,
                     **{k: r[k] for k in ("match", "corr", "mean_diff", "max_diff", "max_diff_in_int8_steps", "int8_step")}})
    return rows, it


# ---------------------------------------------------------------- the bitstream
def swapped(design_dir):
    """Does the placed design use the chip's two crossbars the other way round? File 2 writes the weights of block b into the chip's
    crossbar b, so the engine's x2_b must sit at that crossbar's place. None: it cannot be read."""
    from x2c.verification.fabric_sim import X2_TILES
    try:
        placed = json.loads((Path(design_dir) / f"{Path(design_dir).name}_out.json").read_text(encoding="utf-8"))
        at = {n: c["attributes"]["NEXTPNR_BEL"].split("/")[0] for m in placed["modules"].values() for n, c in m.get("cells", {}).items() if c["type"] == "RERAM_CIM_32x32"}
        return any(not n.endswith("x2_" + X2_TILES["Tile_" + site][-1]) for n, site in at.items()) or len(at) != 2
    except (OSError, ValueError, KeyError):
        return None


def bitstream(folder, log, slot=None):
    """Build the eFPGA's bitstream (x2c build), audit it bit for bit, measure its speed, copy it. slot: agent A2's circuit for the
    matrix product; if the design is too big or too slow with it, the slot stays empty. Returns its facts; "error" if not built."""
    from x2c import paths
    for tool in ("yosys", "nextpnr-generic"):
        if not shutil.which(tool):
            return {"error": f"{tool} is not on PATH (OSS CAD Suite)"}
    if not (paths.ROOT / "sky130-reram-fpga").is_dir():
        return {"error": "the chip repository sky130-reram-fpga is not cloned in the project folder"}
    d, no = paths.ROOT / "chip_build" / F.DESIGN, None
    Path(log).write_text("", encoding="utf-8")
    for use in ([slot, None] if slot else [None]):
        rep, mhz, tries = F.build(F.DESIGN, F.DESIGN, F.sources(use, d.parent / "pinned"), d.parent, CLOCK_MHZ, log)
        a = rep.get("bitstream_audit") or {}
        bad = (f"the build failed ({rep.get('failure') or rep.get('status') or 'no report'})" if rep.get("status") != "ok" else
               "the audit of the bits failed" if not a.get("structural_ok") or a.get("missing") or a.get("unexplained") else
               "the placed design uses the chip's two crossbars the wrong way round" if swapped(d) is not False else
               f"it reaches only {max((t['mhz'] or 0 for t in tries), default=0)} MHz in {len(tries)} placements, the project clock is {CLOCK_MHZ}" if not mhz or mhz < CLOCK_MHZ else None)
        if not bad:
            break
        no = bad
    if bad:
        return {"error": f"{bad}; see {Path(log).name}"}
    shutil.copy2(d / f"{F.DESIGN}.bit", Path(folder) / BITSTREAM)
    shutil.copy2(d / "design.pcf", Path(folder) / "pins.pcf")
    used = {k: f"{v['used']}/{v['available']}" for k, v in rep["utilisation"].items() if v["used"]}
    return {"bytes": rep["bitstream_bytes"], "audited_bits": f"{a['set_bits']}/{a['required_bits']}", "design": F.DESIGN, "mhz": round(mhz, 2), "placements": tries, "used": used,
            "slot": use is not None, "slot_refused": no if slot and use is None else None}


README = """# The two files for the chip: {name}

**{state}**

| | File | Goes into | What it is |
|---|---|---|---|
| 1 | `{bit}` ({bits} bytes) | the eFPGA (digital), over the chip's SPI pins: from a flash at power-up (`fpga_mode` = 0) or from a host (`fpga_mode` = 1). `fpga_config_configured` = 1 when it is in | sends the inputs to the crossbars, adds up their columns and computes everything after them: bias, requantization, SiLU, ADD, tables, maximum{more}. The same for every model |
| 2 | `{wts}` ({mb:.1f} MB) | the cells of the two 32 x 32 crossbars (analog), with your Wishbone tool | {name}'s weights: {writes:,} cell writes in {loads:,} loads |

How they were checked: `CHECKS.md`.{whole}{proof} Made by {made}. A copy is complete when its SHA-256 is the same:

```text
{prints}
```

File 1 is made for one version of the chip: the chip repository's commit `{chip}`. If the chip team changes the FPGA after it, file 1 must be
made again.

## The order

1. **File 1 first.** The crossbars get their clock and reset from the eFPGA (the pins `clk` and `rst`).
2. File 2's next load goes into its crossbar (load 0 into crossbar 0, load 1 into crossbar 1, and so on in turn: the chip has 2).
3. The eFPGA computes with it: for every place of the layer's output, the input bytes go in and the finished INT8 values come out.
4. Steps 2 and 3 with the next loads.

What goes through the eFPGA's pins in step 3: `weights_map.json` (for every load: which input byte feeds each row, which output each
column is) and `efpga_numbers.json` (for every operation of the model: the eFPGA's command and its numbers; `programs` in it: the commands of
the operations that take many per value, like softmax). `pins.pcf` names the pins.

## File 2, the input of the Wishbone tool

There was no format for this file, so this page sets it: the tool is built to read it. The words are the ones that the crossbar's own
Wishbone port takes (`sky130_bmlabs_reram__cim32x32.sv`), so the tool passes them on as they are. Each word: 32 bits, little-endian.

| Word | Bits | Meaning |
|---|---|---|
| header, one per load (not sent) | 31..24 / 23..0 | which crossbar (0 or 1) / how many words follow |
| each word after it, for the crossbar's address `0x{addr:08X}` | 31..30 | `11` = write a 1 (SET), `00` = write a 0 (RESET) |
| | 29..25, 24..20 | row, column |
| | 7..0 | pulse, always `0xFF` |
| the first 3 words of loads 0 and 1 | | the crossbar's settings, not cells: `{s0:08X}`, `{s1:08X}`, `{s2:08X}` (again after every reset) |
| last word of the file (not sent) | | `FFFFFFFF` |

What the tool does with them. The simulated chip got its weights exactly like this:

```text
for every load:   read its header: crossbar, count
                  that crossbar's interface_sel = 1, wait 2 clocks          (it listens to Wishbone)
                  for each of the count words:
                      write it to 0x{addr:08X}, all 4 bytes (sel = F), wait for ack
                      if it is a cell: read 0x{addr:08X} until the answer is not A0000000
                  wait 8 clocks, interface_sel = 0                          (it listens to the eFPGA again)
                  the eFPGA computes with this load
FFFFFFFF:         done
```

- **The answer to a cell:** bits 20..19 = what was written (`11` a 1, `00` a 0), 18..14 = the column, 13..0 = the level it reads back, high for a 1
  and low for a 0. Take every answer: the crossbar keeps only 32, and when they are not read, writing stops after 33 cells.
- **Both crossbars have the same address.** Only `interface_sel` says which one listens.
- **The clock** of the Wishbone port is the crossbar's, and that comes out of the eFPGA (pin `clk`).
{sample}
## What the chip needs from outside

The eFPGA has 576 bytes of memory. The picture and the values between two layers (up to {between:.1f} MB) wait in a memory outside
the chip, and something has to hand them in through the eFPGA's 36 pins and take the results. It moves bytes; it computes nothing{but}.

## The first test on the board

Load file 1. Then write the loads in the file's order. `first_test.csv` has lines for loads {tested}: after each of them, send the input
bytes of its lines (one byte per row, row 0 first), and compare the two crossbar sums with `expected_sum_0` and `expected_sum_1`, and what the eFPGA makes of them (the
finished INT8 value, or the sum so far where a sum comes in parts) with `expected_result_0` and `expected_result_1`. The simulated
chip gave exactly these.

## To settle with the hardware team

{todo}

{long} Not tested on silicon.
"""


def fingerprints(folder):
    """The two files' SHA-256, one line each, as `sha256sum` prints them."""
    import hashlib
    return "\n".join(f"{hashlib.sha256((Path(folder) / n).read_bytes()).hexdigest()}  {n}" for n in (BITSTREAM, WEIGHTS) if (Path(folder) / n).is_file())


def open_points(prog):
    """What the hardware team must still decide or connect, read from the chip repository where it can be."""
    from x2c.chip.flow import ChipRepo, ChipRepoError
    out = ["**The eFPGA's pins.** What is connected to them, and does it have a few MB of memory for the picture and the values between layers?"]
    try:
        repo = ChipRepo()
        chip, version = repo.read_text("src/fabric_wrapper.sv"), (repo.commit() or "?")[:7]
    except (ChipRepoError, OSError):
        chip, version = "", "?"
    if re.search(r"\.interface_sel\s*\(\s*1'b0\s*\)", chip):
        out.append(f"**Wishbone is not connected yet.** In the chip repository ({version}) `interface_sel` and every `wbs_` pin of both crossbars are tied to 0. "
                   "No tool reaches the crossbars before that changes, and each crossbar needs its own `interface_sel`.")
    if re.search(r"\.i_Levelsh_enable\s*\(\s*1'b0\s*\)", chip):
        out.append("**The level shifters.** The chip repository ties `i_Levelsh_enable` to 0 and calls that \"on\". The crossbar's own documentation "
                   "(RAW_INTERFACE.md, 10 December 2026) says 1 = on, 0 = off. In Wishbone mode bit 27 of the third settings word decides; this file sets it to 1.")
    out.append("**The settings words and the pulse** are the values of the chip team's test benches. Are they right for the real cells?")
    out.append(f"**Wear.** With 2 crossbars one input rewrites a cell up to {prog['writes_per_cell_max']:,} times. How many writes does a cell survive?")
    return "\n".join(f"{i}. {t}" for i, t in enumerate(out, 1))


def verdict(r):
    """(may both files go to the hardware team?, why): final = every check passed, every operation of the model is in them, and the whole
    model ran on the simulated chip."""
    waits = sum(k for _, k, _ in r["missing"])
    if not r["ok"]:
        return False, "a check failed (see the rows below). Do not hand these files over"
    if waits:
        need = [why for *_, why in r["missing"]]
        return False, (f"every check passed, but {waits} of the model's {r['counts']['ops']} operations are not in the bitstream yet: "
                       + ("they wait for one circuit, `" + F.SLOT + "`, which agent A2 writes (run again with agents = openrouter). " if all(F.SLOT in why for why in need) else "see the list below. ")
                       + f"`{WEIGHTS}` will stay as it is; `{BITSTREAM}` will change")
    if r["whole"]["ok"] is not True:
        return False, f"every check that ran passed, but the whole model did not run on the simulated chip: {r['whole']['why']}"
    return True, f"every check passed, and all {r['counts']['ops']} operations of the model are in them"


def not_in_the_bitstream(steps, slot):
    """[(which operations, how many, why)] of the operations that compute something and have no circuit in the bitstream."""
    from collections import Counter, defaultdict
    out = defaultdict(Counter)
    for s in steps:
        if "needs" in s and not slot:
            out[f"its circuit `{F.SLOT}` is agent A2's work: the slot for it is in the design, but empty"][s["type"]] += 1
        elif s["where"] == "missing" or (s["where"] in ("crossbars", "efpga") and "why" in s):
            out[s["why"]][s["type"]] += 1
    return [(", ".join(t if n == 1 else f"{t} ({n})" for t, n in types.items()), sum(types.values()), why) for why, types in out.items()]


def fits(e):
    """May this embedding row stand? Layer 1 must meet the values. A deeper layer need not: there the team's float model and the
    INT8 model have already drifted apart by rounding, so the file is right when it gives exactly TFLite's INT8 values."""
    return "error" in e or (e["match"] and (e.get("proof") or {}).get("ok", True)) or (e["layer"] > 1 and e["equal_to_tflite"])


def embedding_answer(e):
    """One line for CHECKS.md: do the file's weights give the team's values of this layer?"""
    p = e.get("proof") or {}
    if "exact" not in p:
        return (f"{'**yes**' if e['match'] else '**NO**'}: {e['values']:,} values, correlation {e['corr']}, largest difference {e['max_diff_in_int8_steps']} of one INT8 step"
                + (f" (`{PROOF}` could not be made for this layer: {p['error']})" if "error" in p else ""))
    return (f"{'**yes**' if p['ok'] else '**NO**'}: {p['values']:,} values, as floats: largest difference **{p['exact']['largest']:.4f}** (the values go up to {p['largest_value']:.1f}), correlation {p['exact']['corr']:.6f}. "
            + (f"Each of the layer's {p['cells']:,} cells was made wrong once: noticed every time. " if p["every_cell"] else "")
            + f"With the sum rounded to INT8, as on the chip: {p['chip']['largest_in_steps']:.2f} of one INT8 step. The chip's finished values: {p['finished']['largest']:.2f}. **Proof: `{PROOF}`**")


def embedding_line(name, r):
    """Line 5 of CHECKS.md; START_HERE.md shows it, too."""
    asked, done = "Do the weights give the team's embedding values? ", [e for e in r["embeddings"] if "error" not in e]
    if not done:
        return asked + ("**NOT CHECKED:** " + "; ".join(e["error"] for e in r["embeddings"]) if r["embeddings"] else f"Not checked: the team has given none for {name}.")
    said = " and ".join(f"all {e['values']:,} values of layer {e['layer']}" + (f" (largest difference {e['proof']['exact']['largest']:.4f})" if "exact" in (e.get("proof") or {}) else "") for e in done)
    return asked + (f"**YES:** {said}." if all(map(fits, done)) else "**NO:** see below.") + (f" Every weight dequantized and every value compared, in one CSV: {tables(done)}. The proof to open in a browser: `{PROOF}`." if tables(done) else "")


def tables(embeddings):
    """The CSV files of weights_proof.table that were made, by name."""
    from x2c.verification.weights_proof import TABLE
    return ", ".join(f"`{TABLE.format(e['layer'])}`" for e in embeddings if "exact" in (e.get("proof") or {}))


def checks_page(name, r):
    """CHECKS.md: every question about the two files, how it was answered, and the answer."""
    from x2c.verification import whole_model as WM
    rows, b, load, sim, n = r["layers"], r["bitstream"], r["loaded"], r["replay"], r["counts"]
    yes = lambda ok: "**yes**" if ok else "**NO**" if ok is False else "not checked"                                        # noqa: E731
    total, bad = sum(x["weights"] for x in rows), sum(x["weights_wrong"] for x in rows)
    exact, here = sum(x["differ"] == 0 for x in rows), sum(x["in_the_efpga"] for x in rows)
    alone = [x for x in r["operations"] if b.get("slot") or not x["needs"]]
    final, why = verdict(r)
    L = [f"# Can the two files go to the hardware team? {name}", "", f"**{'YES, THEY ARE FINAL' if final else 'NOT FINAL YET' if r['ok'] else 'NO'}:** {why}.", "",
         embedding_line(name, r), "", WM.line(r["whole"]), "", "The files were read back from disk; nothing was taken from memory.", "",
         f"## File 1, the bitstream: `{BITSTREAM}`", "", "| Question | How | Answer |", "|---|---|---|",
         f"| What does it compute? | each of the model's {n['ops']} operations looked up (`{NUMBERS}`) | **{n['in_the_bitstream']}** operations with what the crossbars add up: bias, requantization, activation, "
         f"ADD, SUB, tables, maximum" + (", matrix products, softmax, top-k" if b.get("slot") else "") + f". {n['memory']} only move bytes. "
         + (f"**{sum(k for _, k, _ in r['missing'])}** are not in it yet: listed below |" if r["missing"] else "**None is missing** |"),
         f"| Does its arithmetic equal TFLite's? | every value of this run, computed the way the circuit does it | {yes(all(x['differ'] == 0 for x in alone))}: "
         f"{sum(x['differ'] == 0 for x in alone)} of {len(alone)} operations without crossbars, {sum(x['values'] - x['differ'] for x in alone):,} of {sum(x['values'] for x in alone):,} values"
         + (f" ({sum(x['edges'] for x in alone)} softmax value(s) lie on an exact half that TFLite's 32-bit real numbers round the other way)" if any(x["edges"] for x in alone) else "")
         + " (the layers: file 2 below) |"]
    if "error" in b:
        L.append(f"| Was it built? | Yosys, nextpnr, the chip's bit_gen | **NO**: {b['error']} |")
    else:
        L += [f"| Does it fit, and is it fast enough? | the chip's own build tools | {yes(True)}: {b['used'].get('FABULOUS_LC', '?').replace('/', ' of ')} logic cells, {b['used'].get('IOBUF', '?').replace('/', ' of ')} pins, {b['mhz']} MHz (it needs {CLOCK_MHZ}{'; placement ' + str(len(b['placements'])) + ' reached it' if len(b['placements']) > 1 else ''}) |",
              f"| Does each block of the design sit on its own crossbar? | read from the placed design: file 2 writes block 0's weights into the chip's crossbar 0 | {yes(True)} |",
              f"| Is every bit right? | each bit that is 1 decoded and compared with what the placed design needs, none missing, none extra | {yes(True)}: {b['audited_bits']} bits |",
              "| Does the chip accept this file? | it is put into an SPI flash and the chip boots from it (the chip's own boot logic, SPI and loader Verilog); then the configuration memory of every tile is read | "
              + (f"{yes(load['ok'])}: \"configured\" = {int(load['configured'])}, {load['bits'] - load['differ']:,} of {load['bits']:,} configuration bits right" + (f"; first wrong: {load['first_wrong'][0]}" if load["first_wrong"] else "") + " |"
                 if "bits" in load else f"not checked: {load['error']} |")]
    L += ["", f"## File 2, the weights: `{WEIGHTS}`", "", "| Question | How | Answer |", "|---|---|---|",
          f"| Is every weight in it? | the file's 0/1 cells put together again: 8 bits plus, 8 bits minus = one INT8 weight, compared with the model | {yes(bad == 0)}: {total - bad:,} of {total:,} weights |",
          f"| Does every layer compute the right output? | each layer computed with the file's cells, then **bias, requantization and activation as the eFPGA does them**, compared with TFLite | {yes(exact == len(rows))}: "
          f"{exact} of {len(rows)} layers, {sum(x['values'] - x['differ'] for x in rows):,} of {sum(x['values'] for x in rows):,} values" + ("" if here == len(rows) else f" ({len(rows) - here} layers are requantized outside the eFPGA)") + " |"]
    if not r["embeddings"]:
        L.append(f"| Does it meet the team's **embedding values**? | needs `config/embeddings/{name}_layer<N>.npy` | not checked: the team has given none for this model |")
    for e in r["embeddings"]:
        L.append(f"| Does layer {e['layer']} meet the team's **embedding values**? | " + (f"`{e['file']}` | not checked: {e['error']} |" if "error" in e else
                 f"`{e['file']}`, {e['picture']}: the file's weights turned back into floats, the layer computed with them, {e['activation']}, compared value by value "
                 f"| {embedding_answer(e)}"
                 + (" (the file gives exactly TFLite's values, so this is the INT8 model's own rounding up to here, not the file)" if not e["match"] and fits(e) else "") + " |"))
    L += ["", "Rounding to INT8 moves a value by up to half a step, so right files give about 0.5 of a step here. Below up to 1: there SiLU's own result is INT8, too.", "",
          "## The whole model on the simulated chip", "", "| Question | How | Answer |", "|---|---|---|", *WM.checks(r["whole"], yes), "",
          "## A sample of it, as on the board: every event recorded", "", "| Question | How | Answer |", "|---|---|---|"]
    if not sim["on"]:
        L.append(f"| Do they work together? | simulation of the chip | not checked: {sim['why']} |")
    else:
        q, parts, fin, ops = sim["sums"], sim["parts"], sim["finished"], sim["operations"]
        L += [f"| Do the crossbars hold the weights? | file 2's words written through the crossbars' Wishbone ports; the crossbar reads every cell back | {yes(sim['cells_read_back'] is not None and sim['cells_read_back'] == sim['cells_read_back_right'])}: {sim['cells_read_back_right'] or 0:,} of {sim['cells_read_back'] or 0:,} cells |",
              f"| Do the crossbars multiply and add right? | {sim['on']}: real pixels in, sums out ({sim['loads']} loads, {sim['places']} places of the picture) | {yes(q['right'] == q['values'])}: {q['right']} of {q['values']} sums |"]
        if parts["values"]:
            L.append(f"| Does the eFPGA put a split sum together? | a filter with more inputs than a crossbar has rows comes in parts | {yes(parts['right'] == parts['values'])}: {parts['right']} of {parts['values']} parts |")
        L.append("| Does the eFPGA finish the values? | bias, requantization and activation on the simulated chip, compared with TFLite | " + (f"{yes(fin['right'] == fin['values'])}: {fin['right']} of {fin['values']} finished values |" if fin["values"] else "not checked: none of these layers is finished in the eFPGA |"))
        q = sim["sample"]
        L.append(f"| Is the sample for the Wishbone tool right? | `{SAMPLE}` = the first loads of file 2; the simulation sent exactly these words, in this order | {yes(q['loads'] > 0)}: "
                 f"{q['loads']} loads, {q['words']:,} words |")
        if q := sim.get("embedding"):
            L.append(f"| Are they the team's **embedding values**? | the chip's finished values of layer 1 as real numbers | {yes(q['max_diff_in_int8_steps'] <= 1.5)}: {q['values']} values, largest difference {q['max_diff_in_int8_steps']} of one INT8 step |")
        if ops:
            L.append(f"| Does it do the other operations? | real values of every operation without crossbars through the eFPGA's pins, compared with TFLite | {yes(all(o['right'] == o['values'] for o in ops))}: "
                     f"{sum(o['right'] == o['values'] for o in ops)} of {len(ops)} operations, {sum(o['right'] for o in ops)} of {sum(o['values'] for o in ops)} values"
                     + (f", and {sim['steps']['right']:,} of {sim['steps']['values']:,} answers in between (softmax, top-k and index tables take many commands)" if sim["steps"]["values"] else "") + " |")
    trouble = [f"file 2, layer {x['layer']} ({x['name']}): {t}" for x in rows for t in x["first_wrong"]]
    trouble += [f"operation {x['op']} ({x['type']}): {x['differ']:,} of {x['values']:,} values differ from TFLite" for x in r["operations"] if x["differ"]]
    trouble += [f"file 1: {t}" for t in load.get("first_wrong", [])] + WM.trouble(r["whole"])
    if sim["on"]:
        trouble += [f"simulated chip, {'layer ' + str(w['layer']) + ', load ' + str(w['load']) + ', filter ' + str(w['filter']) if 'layer' in w else 'operation ' + str(w['op']) + ' (' + w['type'] + ')'}, "
                    f"place {w['place']}, {w['kind']}: {'no answer' if w['got'] is None else w['got']}, expected {w['expected']}" for w in sim["wrong"]]
        trouble += [f"simulated chip: stopped ({sim['stopped']})"] if sim["stopped"] else []
        trouble += [f"the record of the simulation: {sim['dataflow']['error']}"] if "error" in sim["dataflow"] else []
        trouble += [f"no `{SAMPLE}`: the simulation did not send the first words of file 2"] if not sim["sample"]["loads"] else []
    if trouble:
        L += ["", "## Where it goes wrong", "", *[f"- {t}" for t in trouble[:20]], *([f"- ... and {len(trouble) - 20} more"] if len(trouble) > 20 else [])]
    if r["missing"]:
        L += ["", "## Not in the bitstream yet", "", "| Operations | How many | Why |", "|---|---:|---|", *[f"| {t} | {k} | {why} |" for t, k, why in r["missing"]]]
        if b.get("slot_refused"):
            L += ["", f"A2's `{F.SLOT}` was tried in the slot: {b['slot_refused']}. The bitstream here is built without it."]
    L += ["", "The sample value by value: `logs/hardware/values_on_the_simulated_chip.csv`. How the data moves: `logs/hardware/dataflow/CHIP_DATA_FLOW.md`. "
          f"The whole model, every value: `logs/hardware/whole_model/{WM.VALUES}`.", "",
          "What this is: simulation with the chip repository's own Verilog. What it is not: silicon. On the board, `first_test.csv` repeats the last table."]
    return "\n".join(L) + "\n"


def efpga_seconds(g, pm, steps):
    """x2c's estimate of the eFPGA's own time for one input: every finished value, part of a split sum and element-wise value, one after
    the other (while the crossbars compute it could work ahead: this is the upper end)."""
    from x2c.verification import chip_run
    by_op, clocks = {s["op"]: s for s in steps}, 0
    for rec in pm["layers"]:
        s, places = by_op[rec["model_op"]], None
        if "why" in s:
            continue
        shape = g.tensors[s["out"]].shape
        places = int(np.prod(shape)) // rec["attrs"]["K"]
        for k, parts in chip_run.parts_of(rec).items():
            split = len(parts) > 1
            clocks += places * ((len(parts) - 1) * (8 + 1 + 5 + 4) + (8 if split else 0) + 1 + F.clocks(s["e"][k]))
    for s in steps:
        if s["where"] == "efpga":
            n = int(np.prod(g.tensors[s["out"]].shape))
            clocks += n * (2 + F.clocks(s["e"], 3) if s["does"] in ("ADD", "SUB") else 2 if s["does"] == "LUT" else 0)
            if s["does"] in ("SOFTMAX", "TOPK", "LOOKUP", "PARTS"):
                shape = g.tensors[s["in"][0]].shape
                clocks += sum(F.many_clocks(p, [p["to"] - p["from"] if cut and d == s["axis"] else v for d, v in enumerate(shape)]) for cut, p in F.pieces(s) if p["does"] in ("SOFTMAX", "TOPK", "LOOKUP"))
            elif s["does"] == "MAX":
                clocks += 2 * (n * int(np.prod(s["window"])) if "window" in s else int(np.prod(g.tensors[s["in"][0]].shape)))
            elif s["does"] == "MAC":
                a = g.tensors[s["in"][0]].shape
                clocks += n * (2 * (1 if s["type"] == "MUL" else int(a[-2] if s["adj_x"] else a[-1])) + F.clocks(s["e"]))
    return clocks / (CLOCK_MHZ * 1e6)


def make(g, m, name, it, hw4, folder, logs, slot=None, picture=None, say=lambda s: None):
    """Both files, read back and checked (CHECKS.md). `it` has already run the flow's input. slot: agent A2's circuit for the matrix
    product, already judged right (None: its slot stays empty). picture: (photo, how it was fitted into the input) of a detection model.
    say: hears about every step of the whole model's run. Returns {"ok", "summary", ...}."""
    import copy
    from concurrent.futures import ThreadPoolExecutor

    from x2c import paths
    from x2c.chip.flow import ChipRepo
    from x2c.commands.deploy import engine_x2_config
    from x2c.verification import chip_run
    from x2c.verification import fabric_sim as FS
    from x2c.verification import whole_chip as W
    from x2c.verification import whole_model as WM
    hw, cfg = copy.deepcopy(hw4), engine_x2_config()
    hw["x2"]["cell_bits"] = 1
    folder, logs = Path(folder), Path(logs)
    logs.mkdir(parents=True, exist_ok=True)
    prog = write(g, m, hw, folder, cfg.tdc_time_out)
    write_numbers(g, folder)
    (pm, cells), steps = read(folder, hw), read_numbers(folder)
    rows, operations = every_layer(g, pm, cells, steps, it, hw), every_operation(g, steps, it)
    emb, team_it = against_embeddings(g, name, pm, cells, steps, hw)
    run = os.environ.get("GITHUB_RUN_NUMBER") and f"GitHub run {os.environ['GITHUB_RUN_NUMBER']} with the code version `{os.environ.get('GITHUB_SHA', '?')[:7]}`"
    made = run or "a run outside GitHub"
    if team_it:                                                                        # a check of its own (Python and numpy only), and a page to show
        from x2c.verification import weights_proof
        proof = weights_proof.write(folder, g, name, [{**e, "op": next(op for op in g.ops if op.index == e["op"]), "team": e["_"]} for e in emb if "_" in e], team_it, rows, made.replace("`", ""),
                                    fingerprints(folder).splitlines()[-1].split()[0])
        for e in emb:
            e["proof"] = proof.get(e["layer"])
    bit = bitstream(folder, logs / "bitstream_build.txt", slot)
    if "error" in bit:
        load, rep, whole = {"ok": None, "error": "no bitstream"}, {"on": None, "ok": None, "why": "no bitstream"}, {"ok": None, "why": "there is no bitstream"}
    else:
        x, ref, team = np.array(it.get_tensor(g.inputs[0])), WM.references(g, steps, it), WM.team_values(g, steps, team_it, emb)      # read now: an interpreter serves one thread
        with ThreadPoolExecutor(2) as beside:                                          # three simulations, side by side
            if fabric := bool(os.environ.get("X2C_FABULOUS_PYTHON")):
                chip, _ = FS.prepare(F.DESIGN, ChipRepo().root, say=lambda s: None)    # once, before all three need it, and alone: it takes 4 GB
                boot = beside.submit(FS.load_like_the_chip, folder / BITSTREAM, logs / "boot", FS.emulation_header(paths.ROOT / "chip_build" / F.DESIGN))
                model = beside.submit(WM.run, folder, g, pm, cells, steps, x, ref, team, emb, hw, (cfg.tdc_dead_time, (cfg.tdc_time_out & 63) << 8 | 255), logs / "whole_model", chip,
                                      slot=bool(bit["slot"]), picture=picture, say=say)
            rep = chip_run.run(folder, pm, cells, steps, g, team_it or it, hw, cfg, logs / "replay", emb, slot if bit["slot"] else None)    # the team's picture if there is one
            try:
                load = boot.result() if fabric else {"ok": None, "error": "FABulous is not installed (X2C_FABULOUS_PYTHON)"}
            except (SystemExit, OSError, subprocess.TimeoutExpired) as e:
                load = {"ok": False, "error": str(e)[:500]}
            try:
                whole = model.result() if fabric else {"ok": None, "why": "FABulous is not installed (X2C_FABULOUS_PYTHON)"}
                chips, slow, fast = whole.pop("chips", None), rep.pop("recording", None), logs / "whole_model" / "recording.txt"
                if chips and slow:                                                     # one program on both simulations: may the fast one stand for the chip's Verilog?
                    answers, _ = chips.replay(rep.pop("program"), fast)
                    whole["same_as_slow"] = {**W.same_as_slow(slow, fast), "answers_right": answers == rep.pop("want")}
                    whole["ok"] = whole["ok"] and whole["same_as_slow"]["ok"] and (whole["same_as_slow"]["answers_right"] or not rep["ok"])
                    if whole["same_as_slow"]["ok"]:                                    # (the events are in dataflow/events.csv)
                        Path(slow).unlink()
                        fast.unlink()
            except Exception as e:                                                     # a chip that gives no answer, for example: a failed check, said in CHECKS.md. The others still count
                whole = {"ok": None, "stopped": True, "why": f"it stopped ({type(e).__name__}: {str(e)[:300]}); logs/hardware/whole_model/STOPPED.txt has all of it"}
                (logs / "whole_model").mkdir(parents=True, exist_ok=True)
                (logs / "whole_model" / "STOPPED.txt").write_text(traceback.format_exc(), encoding="utf-8")
    for k in ("recording", "program", "want"):
        rep.pop(k, None)
    for e in emb:
        e.pop("_", None)
    exact, bad = sum(r["differ"] == 0 for r in rows), sum(r["weights_wrong"] for r in rows)
    counts, missing = F.count(steps, bit.get("slot", False)), not_in_the_bitstream(steps, bit.get("slot", False))
    r = {"program": prog, "bitstream": bit, "loaded": load, "replay": rep, "whole": whole, "layers": rows, "operations": operations, "counts": counts, "missing": missing, "embeddings": emb, "folder": folder.as_posix()}
    r["ok"] = (bad == 0 and exact == len(rows) and all(x["differ"] == 0 for x in operations) and "error" not in bit and rep["ok"] is True and load["ok"] is not False and whole["ok"] is not False and not whole.get("stopped") and all(map(fits, emb)))
    seen = [f"layer {e['layer']} = the team's embedding values (largest difference " + (f"{e['proof']['exact']['largest']:.4f} as floats, " if "exact" in (e.get("proof") or {}) else "") + f"{e['max_diff_in_int8_steps']} INT8 steps after the rounding)" if e.get("match") else
            f"layer {e['layer']}: embedding values {'NOT met' if 'match' in e else 'not checked: ' + e['error'][:80]}" for e in emb]
    r["final"], why = verdict(r)
    r["summary"] = (("FINAL, ready for the hardware team. " if r["final"] else "NOT FINAL YET: " + why.replace("`", "") + ". " if r["ok"] else "")
                    + f"{WEIGHTS} ({prog['bytes'] / 1e6:.1f} MB): {'every weight right' if not bad else f'{bad} weights WRONG'}, {exact}/{len(rows)} layers equal TFLite"
                    + "".join(f", {t}" for t in seen) + f". {BITSTREAM}: "
                    + (f"NOT BUILT: {bit['error']}" if "error" in bit else f"{counts['in_the_bitstream']} of {counts['ops']} operations in it ({counts['memory']} only move bytes, {sum(k for _, k, _ in missing)} not yet), "
                       f"{bit['used'].get('FABULOUS_LC')} cells, {bit['mhz']} MHz, {bit['audited_bits']} bits audited, "
                       + (f"boots on the simulated chip ({load['bits'] - load['differ']:,}/{load['bits']:,} configuration bits)" if "bits" in load else f"boot {'FAILED' if load['ok'] is False else 'not checked'}: {load['error'][:80]}")
                       + (f". The whole model on the simulated chip: {n['layers_right']}/{n['layers']} layers, {n['others_right']}/{n['others']} other operations, {n['right']:,}/{n['values']:,} values right"
                          if whole["ok"] is not None and (n := WM.count(whole)) else f". The whole model on the simulated chip: NOT RUN, {whole['why']}")
                       + ". A sample, every event recorded: " + (f"{rep['reads_equal']}/{rep['reads']} answers right on {rep['on']}, {rep['finished']['right']}/{rep['finished']['values']} finished values = TFLite" if rep["on"] else f"no simulation: {rep['why']}")))
    (folder / "CHECKS.md").write_text(checks_page(name, r), encoding="utf-8")
    between = max((int(np.prod(g.tensors[s["out"]].shape)) for s in steps if g.tensors[s["out"]].dtype == "int8"), default=0)
    xsec, usec, wsec = prog["estimated_seconds_per_input"], efpga_seconds(g, pm, steps), prog["cell_writes"] * xp.PROGRAM_CMD / CROSSBARS / (CLOCK_MHZ * 1e6)
    if whole["ok"] is not None:
        WM.page(folder, name, made.replace("`", ""), fingerprints(folder), whole, wsec)
        long = (f"One input takes the chip about {(WM.seconds(whole['clocks']) + wsec) / 60:,.0f} minutes at {CLOCK_MHZ} MHz: {whole['clocks']:,} clocks to compute (counted in the simulation of the whole model), and at least "
                f"{wsec:,.0f} s to write the weights; how long that really takes, your tool decides." if WM.seconds(whole["clocks"]) + wsec >= 120 else
                f"One input takes the chip about {WM.seconds(whole['clocks']) + wsec:,.2g} s at {CLOCK_MHZ} MHz ({whole['clocks']:,} clocks counted in the simulation of the whole model, and writing the weights).")
    else:
        long = f"About {xsec + usec:,.0f} s per input at {CLOCK_MHZ} MHz (x2c's estimate: crossbars {xsec:,.0f} s, eFPGA {usec:,.0f} s if nothing overlaps)."
    (folder / "README.md").write_text(README.format(
        made=made, long=long, whole=f" The whole model ran on the simulated chip with them: `{WM.FOLDER}/{WM.PAGE}`." if whole["ok"] else "", proof=f" Proof that file 2's weights give the team's embedding values: `{PROOF}` (open it in a browser); every weight dequantized and every value compared: {tables(emb)}." if tables(emb) else "", prints=fingerprints(folder), chip=(ChipRepo().commit() or "?")[:7] if (paths.ROOT / "sky130-reram-fpga").is_dir() else "?", name=name, more=", matrix products, softmax, top-k" if bit.get("slot") else "", state="These are the final files for this model." if r["final"] else "NOT the final files: " + why + ".", bit=BITSTREAM, wts=WEIGHTS, bits=f"{bit['bytes']:,}" if "bytes" in bit else "NOT BUILT", writes=prog["cell_writes"], loads=prog["loads"],
        mb=prog["bytes"] / 1e6, tested=", ".join(map(str, sorted(load for _, loads in chip_run.chosen(pm, [s for s in steps if s["where"] == "crossbars"]) for load in loads))), between=between / 1e6,
        but=", except the operations that `CHECKS.md` lists as not in the bitstream yet" if missing else "",
        s0=SETTINGS[0], s1=SETTINGS[1], s2=SETTINGS[2], addr=ADDRESS, todo=open_points(prog), sample="" if not rep.get("sample", {}).get("loads") else
        f"\n**To test the tool before the real file:** `{SAMPLE}` is a small file in this format, the first {rep['sample']['loads']} loads of file 2. `{SAMPLE_LIST}` says for each of\n"
        f"its {rep['sample']['words']:,} words what the tool must send and what the simulated crossbar answered. A real cell gives another level (bits 13..0); the\n"
        "bits above it must be the same.\n"), encoding="utf-8")
    return r
