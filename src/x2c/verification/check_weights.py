"""Do the weights in 2_crossbar_weights.bin give the team's embedding values?

Plain Python and numpy: nothing of x2c is used, only the files of the download. In its folder flow/hardware/proof:

    python3 check_weights.py

1. The file's 32-bit words -> the 0/1 cells of the crossbars.
2. 16 cells -> one INT8 weight: 8 bits that count plus, 8 bits that count minus.
3. INT8 weight x its scale -> the weight as a float.
4. Inputs x weights, added up, plus the bias, then the activation: the layer's output as floats.
5. Every value is compared with the team's.
6. The same once more in INT8, as the chip does it: the sum is rounded to INT8, then the activation comes from a table of INT8 values.
7. Is that sharp enough? Every cell of the layer is made wrong once: would the comparison notice?
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
COUNTS = np.array([1, 2, 4, 8, 16, 32, 64, 128, -1, -2, -4, -8, -16, -32, -64, -128])      # what a 1 in each of a weight's 16 cells counts
MATCH_CORR, MATCH_STEPS = 0.99, 1.5          # after the rounding to INT8: no value may be off by more than so many steps, and the correlation needed
SMALL = 5000                                 # step 7 only for layers with so few weights


def read_cells(words, wanted):
    """Step 1. {load: (its crossbar's 32 x 32 cells, the number of the word that wrote each cell, which crossbar)} for the wanted loads."""
    cells, wrote, found, load, i = {}, {}, {}, 0, 0
    while load <= max(wanted):
        crossbar, n = int(words[i] >> 24), int(words[i] & 0xFFFFFF)                          # a load's header: which crossbar, how many words
        k = np.arange(i + 1, i + 1 + n)
        if crossbar not in cells:                                                            # its first 3 words are settings, not cells
            cells[crossbar], wrote[crossbar], k = np.zeros((32, 32), np.int64), np.zeros((32, 32), np.int64), k[3:]
        row, column, value = words[k] >> 25 & 31, words[k] >> 20 & 31, words[k] >> 31
        cells[crossbar][row, column], wrote[crossbar][row, column] = value, k
        if load in wanted:
            found[load] = cells[crossbar].copy(), wrote[crossbar].copy(), crossbar
        load, i = load + 1, i + 1 + n
    return found


def read_weights(words, layer):
    """Step 2. One layer's INT8 weights (filter, input), their cells (filter, input, 16), the words that wrote these cells, and where the 16 cells
    of a weight are: (filter, input, 4) = load, crossbar, row and first column."""
    a = layer["attrs"]
    shape = a["K"], a["C"] // a["groups"] * a["R"] * a["S"]
    bits, wrote, where = np.zeros((*shape, 16), np.int64), np.zeros((*shape, 16), np.int64), np.zeros((*shape, 4), np.int64)
    loads = read_cells(words, {entry[0] for job in layer["folds"] for entry in job["loads"]})
    for job in layer["folds"]:                                                               # a job: some filters, some of their inputs
        first = job["input_rows"][0] if job["input_rows"] else 0
        for load, _, _, _, places in job["loads"]:
            for group, inp, out, row, column, rows, columns in places:                       # where on the crossbar
                f = job["filters"][0] + group * (job["attrs"]["K"] // job["attrs"]["groups"]) + out // 16
                for k in range(columns // 16):
                    here = slice(row, row + rows), slice(column + 16 * k, column + 16 * k + 16)
                    to = f + k, slice(first + inp, first + inp + rows)
                    bits[to], wrote[to] = loads[load][0][here], loads[load][1][here]
                    where[to] = [(load, loads[load][2], r, column + 16 * k) for r in range(row, row + rows)]
    return bits @ COUNTS, bits, wrote, where


def inputs(x, zero, a, stride, pad, out):
    """The bytes (0..255) under the filter at every place of the output: (places, channels, rows x columns of the filter)."""
    x = x.astype(np.int64) + 128
    big = np.full((pad[0] + x.shape[0] + a["R"], pad[1] + x.shape[1] + a["S"], a["C"]), zero + 128)
    big[pad[0]:pad[0] + x.shape[0], pad[1]:pad[1] + x.shape[1]] = x
    under = [big[r:r + stride[0] * out[0]:stride[0], s:s + stride[1] * out[1]:stride[1]] for r in range(a["R"]) for s in range(a["S"])]
    return np.stack(under, -1).reshape(out[0] * out[1], a["C"], -1)


def multiply_add(u, w, groups):
    """What the crossbars do: every filter's weights times the inputs under it, added up. (places, filters)"""
    c, k = u.shape[1] // groups, w.shape[0] // groups
    return np.concatenate([u[:, g * c:(g + 1) * c].reshape(len(u), -1) @ w[g * k:(g + 1) * k].T for g in range(groups)], axis=1)


def activation(v, name):
    return v / (1 + np.exp(-v)) if name == "silu" else v


def to_int8(s, M, e, zero, once):
    """TFLite's requantization, as the eFPGA does it, in whole numbers: x M / 2^31 / 2^e, rounded; + zero point; limited to INT8."""
    r = s * M >> 31 if once else (s * M + (1 << 30)) >> 31
    half = np.where(e > 0, np.int64(1) << np.maximum(e - 1, 0), 0)
    return np.clip(np.where(e > 0, (r + half - ((r < 0) & (not once))) >> e, r) + zero, -128, 127)


def one_wrong_cell(v, team, u, bits, scale, act, every=10):
    """Step 7. The least that one wrong cell of each filter does: how far the worst value is then off (at every 10th place, so really at least this)."""
    v, team, u, least = v[::every], team[::every], u[::every].reshape(len(u[::every]), -1), np.full(bits.shape[0], np.inf)
    for f in range(bits.shape[0]):
        for i in range(bits.shape[1]):
            change = COUNTS * (1 - 2 * bits[f, i]) * scale[f]                                # a 0 becomes a 1, or a 1 a 0: 16 cells
            least[f] = min(least[f], np.abs(activation(v[:, f, None] + u[:, i, None] * change, act) - team[:, f, None]).max(0).min())
    return least


def compare(ours, team):
    d = np.abs(ours - team)
    return {"largest": float(d.max()), "mean": float(d.mean()), "corr": float(np.corrcoef(ours.ravel(), team.ravel())[0, 1])}


def check(data, folder=HERE.parent):
    """One layer. data: layer<N>_data.npz (the layer's input, the scales, the team's values). Returns (the facts, the arrays)."""
    layer = json.loads((folder / "weights_map.json").read_text(encoding="utf-8"))["layers"][int(data["layer"]) - 1]
    unit = next(o for o in json.loads((folder / "efpga_numbers.json").read_text(encoding="utf-8"))["operations"] if o["op"] == int(data["op"]))
    words = np.fromfile(folder / "2_crossbar_weights.bin", dtype="<u4").astype(np.int64)
    a, act, out, team = layer["attrs"], str(data["activation"]), tuple(data["out"]), data["team"].astype(float).reshape(-1, layer["attrs"]["K"])
    w8, bits, wrote, where = read_weights(words, layer)
    scale, c = data["weight_scale"].astype(float), np.array(unit["c"][:a["K"]])
    w = w8 * scale[:, None]                                                                  # step 3: the weights as floats
    u = inputs(data["input"], int(data["input_zero"]), a, tuple(data["stride"]), tuple(data["pad"]), out)
    x = u * float(data["input_scale"])                                                       # the inputs as floats: a pixel is 0 .. 1
    bias = c * float(data["input_scale"]) * scale
    before = multiply_add(x, w, a["groups"]) + bias                                          # step 4
    ours = activation(before, act)
    step, zero = float(data["output_scale"]), int(data["output_zero"])
    q = to_int8(multiply_add(u, w8, a["groups"]) + c, np.array(unit["M"][:a["K"]]), np.array(unit["e"][:a["K"]]), zero, unit["once"])
    rounded = activation((q - zero) * step, act)                                             # step 6: the sum in INT8, and back to a float
    done = np.frombuffer(bytes.fromhex(unit["table"]), dtype=np.int8)[q & 255].astype(np.int64)      # the activation from the chip's table (its address: the value's 8 bits)
    given = (done - int(data["finished_zero"])) * float(data["finished_scale"])
    exact, chip = compare(ours, team), compare(rounded, team)                                # step 5
    each = one_wrong_cell(before, team, x, bits, scale, act) if w8.size <= SMALL and a["groups"] == 1 else None
    least = None if each is None else float(each.min())
    every_cell = least is not None and exact["largest"] < least / 2                          # so sharp that no single wrong cell could hide
    fits = chip["corr"] >= MATCH_CORR and chip["largest"] <= MATCH_STEPS * step
    facts = {"layer": int(data["layer"]), "weights": int(w8.size), "cells": int(bits.size), "values": int(team.size), "largest_value": float(np.abs(team).max()),
             "exact": exact, "chip": {**chip, "largest_in_steps": chip["largest"] / step}, "finished": compare(given, team), "int8_step": step, "one_wrong_cell": least, "every_cell": every_cell,
             "ok": bool(fits and (every_cell or not data["every_cell"]))}                    # it was that sharp when the proof was made: it must be now
    return facts, {"shape": (a["C"] // a["groups"], a["R"], a["S"]), "weights_int8": w8, "bits": bits, "wrote": wrote, "where": where, "one_wrong_cell": each, "words": words, "weights": w, "bytes": u, "inputs": x, "bias": bias, "before": before, "ours": ours,
                   "int8": q, "rounded": rounded, "finished": done, "given": given, "team": team}


def main():
    ok = True
    for file in sorted(HERE.glob("layer*_data.npz")):
        f, _ = check(np.load(file))
        ok &= f["ok"]
        print(f"Layer {f['layer']}: {f['weights']:,} weights from the file, as floats -> {f['values']:,} values, compared with the team's (up to {f['largest_value']:.1f})\n"
              f"  largest difference          {f['exact']['largest']:.6f}   correlation {f['exact']['corr']:.7f}\n"
              f"  with the sum in INT8        {f['chip']['largest']:.6f}   = {f['chip']['largest_in_steps']:.2f} of one INT8 step ({f['int8_step']:.4f}), correlation {f['chip']['corr']:.7f}\n"
              f"  as the chip gives it        {f['finished']['largest']:.6f}   after its INT8 activation table, which rounds again")
        if f["every_cell"]:
            print(f"  one wrong cell of {f['cells']:,}     {f['one_wrong_cell']:.6f}   or more, whichever cell it is: every single one would be noticed")
        print("  " + ("RIGHT: the weights file gives the team's embedding values" if f["ok"] else "WRONG: these are not the team's embedding values"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
