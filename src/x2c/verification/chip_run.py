"""Both hardware files together on the simulated chip (compiler/hardware_files.make calls this last).

The eFPGA is configured by file 1 (its fabric RTL; without FABulous the design's own RTL). File 2's first loads are written through
the crossbars' Wishbone ports. Then real values go in through the engine's pins and finished INT8 values come out:
  sums         the crossbars' sums of layer 1, and of one filter pair of a later layer whose sum is split over several loads
  parts        SUM: a split sum put together in the eFPGA, part by part
  finished     FIN: bias, requantization and activation in the eFPGA, compared with TFLite and the team's embedding values
  operations   every operation without crossbars (ADD, SUB, tables, maximum, with agent A2's matmul8 also the matrix products,
               softmax and top-k), a few real values each, compared with TFLite
Written: first_test.csv (the same test for the board), wishbone_sample.bin and .csv (to test the Wishbone tool with),
values_on_the_simulated_chip.csv (every answer), dataflow/. Simulation with the chip repository's own Verilog; NOT silicon."""
import os
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np

import x2c.compiler.efpga as F
import x2c.compiler.efpga_programs as P
import x2c.compiler.hardware_files as HF
import x2c.compiler.program as cp
import x2c.compiler.x2 as xp

SHOW, TOPK_SHOW = 8, 40                      # real values of every operation without crossbars; of a list that is sorted


class Bench:
    """The replay bench's program, what every read must give, and what each read is."""

    def __init__(self):
        self.words, self.want, self.what, self.table, self.out = [], [], [], None, None

    def add(self, words):
        self.words += words

    def read(self, word, expected, **what):
        self.words.append(word)
        self.want.append(int(expected))
        self.what.append(what)

    def settings(self, step, table=None):
        """The layer's table, zero point and rounding, unless they are in already."""
        t = np.asarray(step["table"] if table is None else table, dtype=np.int8)
        if self.table is None or (t != self.table).any():
            self.add(F.load_table(t))
            self.table = t
        if "zo" in step and self.out != (step["zo"], step["once"]):
            self.add(F.load_output(step))
            self.out = (step["zo"], step["once"])


# ---------------------------------------------------------------- the loads of the weights file
def _size(shape):
    """(rows, columns) of a layer's output: (1, H, W, K), (H, W, K) or, fully connected, (rows, K)."""
    return (shape[-3], shape[-2]) if len(shape) > 2 else (shape[0], 1)


def places(shape, n):
    """n x n places of a layer's output, spread over the picture: their position numbers."""
    H, W = _size(shape)
    return sorted({int(y) * W + int(x) for y in np.linspace(0, H - 1, min(n, H)) for x in np.linspace(0, W - 1, min(n, W))})


def loads_of(rec):
    """A layer's loads in the file's order: (load, crossbar, header's word number, words, placement, fold, {accumulator: filter})."""
    for f in rec["folds"]:
        outs = f["attrs"]["K"] // f["attrs"]["groups"]
        for load, b, at, n, place in f["loads"]:
            yield load, b, at, n, place, f, {c0 // 16 + i: f["filters"][0] + grp * outs + co // 16 + i for grp, ro, co, r0, c0, nr, nc in place for i in range(nc // 16)}


def parts_of(rec):
    """{filter: its loads}: more than one = a split sum."""
    parts = defaultdict(list)
    for load, *_, owner in loads_of(rec):
        for k in owner.values():
            parts[k].append(load)
    return parts


def chosen(pm, steps):
    """[(layer record, [its loads to run])]: all of layer 1 (12 loads at most), then one filter of the next layers whose sum is split:
    the one with the fewest cells to write."""
    first = pm["layers"][0]
    out = [(first, [load for load, *_ in loads_of(first)][:12])]
    best = None
    for rec, step in list(zip(pm["layers"], steps))[1:12]:
        size = {load: sum(nr * nc for *_, nr, nc in place) for load, _, _, _, place, *_ in loads_of(rec)}
        for loads in list(parts_of(rec).values())[:1]:
            cost = sum(size[x] for x in loads)
            if len(loads) > 1 and "why" not in step and (best is None or cost < best[0]):
                best = (cost, rec, loads)
    if any(len(p) > 1 and p[-1] in out[0][1] for p in parts_of(first).values()) or not best or best[0] > 4096:
        return out
    return [*out, (best[1], best[2])]


def cells_to_write(now, cells):
    """The words that turn a crossbar from `now` into `cells` (the same words as in the file). now = None: nothing is in it yet."""
    r, c = np.nonzero(np.asarray(cells) != (-1 if now is None else now))
    return [*(HF.SETTINGS if now is None else ()), *(int(v) for v in HF.cell_words(np.asarray(cells)[r, c], r, c))]


def crossbar_layers(bench, folder, cells, picks, steps, inputs, refs, hw):
    """The chosen loads with everything after them. inputs, refs: {layer: the crossbars' inputs / TFLite's finished output}. The loads
    of layer 1 are the file's own words; a later load is what the file has put into the crossbar by then, as the words that lead there.
    Returns the rows of first_test.csv."""
    w = np.frombuffer((Path(folder) / HF.WEIGHTS).read_bytes(), dtype="<u4").astype(np.int64)
    test, state = [], {}
    for rec, wanted in picks:
        step = steps[rec["layer"] - 1]
        a, parts, so_far = rec["attrs"], parts_of(rec), {}
        shape, here = refs[rec["layer"]].shape, "why" not in step
        ref, W = refs[rec["layer"]].reshape(-1, a["K"]), _size(shape)[1]
        pos = places(shape, HF.GRID)
        for load, b, at, count, place, f, owner in loads_of(rec):
            if load not in wanted:
                continue
            uu = HF._inputs(inputs[rec["layer"]], f["filters"][0], f["filters"][1] + 1, f["input_rows"], (a["groups"], a["K"]))[pos]
            pkg = xp.LayerPackage("file", f["attrs"], hw, f["input_split_bits"], [place], [cells[load].astype(np.int64)], None, f["tdc"], 0)
            words = [int(v) for v in w[at + 1:at + 1 + count]] if load < 2 or rec["layer"] == 1 else cells_to_write(state.get(b), cells[load])
            bench.add([6 << 28 | b << 27 | len(words), *words])
            state[b] = np.asarray(cells[load])
            mine = {acc: k for acc, k in owner.items() if here and all(p in wanted for p in parts[k])}      # filters that get finished here
            bench.settings(step) if here else None
            for acc, k in mine.items():                             # their numbers, in channels 2b and 2b + 1
                if load == parts[k][-1]:
                    bench.add(F.load_filter(2 * b + acc, step["c"][k], step["M"][k], step["e"][k]))
                elif load == parts[k][0]:
                    bench.add(F.load_c(2 * b + acc, step["c"][k]))
            for i, x in enumerate(uu):
                row = np.zeros(hw["x2"]["rows"], dtype=np.int64)
                for grp, ro, co, r0, c0, nr, nc in place:
                    row[r0:r0 + nr] = x[grp][ro:ro + nr]
                cols = row @ cells[load].astype(np.int64)
                sums = [int(cols[s:s + 16] @ HF.DIGIT) for s in (0, 16)]
                at_yx = [pos[i] // W, pos[i] % W]
                bench.add([cp.op_clear(b), *(cp.op_cmd(b, 0, cp.cmd_word(*c)) for c in xp.compute_beats(pkg, 0, x, 0))])
                for acc in (0, 1):
                    bench.read(cp.op_read(b, acc), sums[acc], kind="sum", layer=rec["layer"], load=load, place=at_yx, filter=owner.get(acc))
                done = {}
                for acc, k in mine.items():
                    c = so_far.get((k, i), step["c"][k])
                    if load != parts[k][0]:
                        bench.add(F.load_c(2 * b + acc, c))
                    what = {"layer": rec["layer"], "load": load, "place": at_yx, "filter": k, "sum": sums[acc], "c": c, "part": parts[k].index(load) + 1, "parts": len(parts[k])}
                    if load == parts[k][-1]:
                        done[acc] = int(ref[pos[i], k])
                        bench.read(F.word(F.FIN, 2 * b + acc, acc=b << 3 | acc, read=F.ONE_BYTE), done[acc], kind="final", position=pos[i], **what)
                    else:
                        done[acc] = so_far[(k, i)] = int(F.wrap32(sums[acc] + c))
                        bench.read(F.word(F.SUM, 2 * b + acc, acc=b << 3 | acc, read=F.FOUR_BYTES), done[acc], kind="part", **what)
                used = max(r0 + nr for _, _, _, r0, _, nr, _ in place)
                test.append([rec["layer"], load, b, *at_yx, " ".join(f"{v:02x}" for v in row[:used]), *sums, owner.get(0, ""), owner.get(1, ""), done.get(0, ""), done.get(1, "")])
    return test


# ---------------------------------------------------------------- the operations without crossbars
def some(ref, n=SHOW, among=None):
    """Up to n flat places of a tensor: half spread over it, half with different values."""
    at = np.arange(ref.size) if among is None else np.asarray(among)
    v = ref.ravel()[at]
    _, first = np.unique(v, return_index=True)
    pick = np.unique(np.r_[np.linspace(0, len(at) - 1, min(n // 2, len(at))).astype(int), first[np.linspace(0, len(first) - 1, min(n - n // 2, len(first))).astype(int)]])
    return at[pick]


def program(bench, s, run, ref):
    """An operation that takes many commands (compiler/efpga_programs): run(unit) computes a part of it on the exact model, and every
    command goes to the chip with the answer it must give. ref: {number of the answer (-1: the last one): (TFLite's value, its place,
    what went in)}; the other answers are steps in between."""
    said = []
    unit = P.Unit(lambda word, answer: said.append((word, answer)))
    if "needs" in s:
        bench.add([cp.op_clear(0)])                                                           # FIN adds a crossbar's sum: 0 from here on
        P.setup(unit)
    run(unit)
    answers = sum(a is not None for _, a in said)
    ref, n = {k % answers: v for k, v in ref.items()}, 0
    for word, answer in said:
        if answer is None:
            bench.add([word])
            continue
        want, place, went_in = ref.get(n, (answer, [], []))
        bench.read(word, want, kind="op" if n in ref else "step", op=s["op"], type=s["type"], place=[int(v) for v in place], went_in=[int(v) for v in went_in])
        n += 1
    bench.table = bench.out = None                                                            # another table and zero point are in now


def operations(bench, g, steps, it, slot):
    """A few real values of every operation that the eFPGA does without the crossbars."""
    from x2c.verification import tflite as T
    by_index, kept = {op.index: op for op in g.ops}, F.held(g, steps, it.get_tensor)
    for s in steps:
        if s["where"] != "efpga" or ("needs" in s and not slot):
            continue
        ref = np.asarray(it.get_tensor(s["out"]))
        ins = [None if v is None else np.asarray(kept.get(i, v)) for i, v in zip(by_index[s["op"]].inputs, T._inputs(g, by_index[s["op"]], it.get_tensor))]
        if s.get("gives") == "indexes":
            ref = ref.astype(np.uint8).astype(np.int8)                                        # they come out as bytes
        flat, shape = ref.ravel(), ref.shape

        def read(word, i, went_in, s=s, flat=flat, shape=shape):
            bench.read(word, flat[i], kind="op", op=s["op"], type=s["type"], place=[int(v) for v in np.unravel_index(i, shape)], went_in=[int(v) for v in went_in])
        if s["does"] in ("ADD", "SUB"):
            bench.settings(s)
            for k in range(3):
                bench.add(F.load_filter(k, (*s["c"], 0)[k], s["M"][k], s["e"][k]))
            a, b = (np.broadcast_to(v, shape).ravel() for v in ins[:2])
            for i in some(ref):
                read(F.word(getattr(F, s["does"]), int(b[i]), int(a[i]), read=F.ONE_BYTE), i, (a[i], b[i]))
        elif s["does"] == "LUT":
            x = np.broadcast_to(ins[s["changes"]], shape).ravel()
            for v, t in zip(s["fixed"] or [None], s["tables"]):
                among = None if v is None else np.flatnonzero(np.broadcast_to(ins[1 - s["changes"]], shape).ravel() == v)
                bench.settings(s, t)
                for i in some(ref, SHOW if len(s["tables"]) == 1 else 4, among):
                    read(F.word(F.LUT, int(x[i]), read=F.ONE_BYTE), i, (x[i],) if v is None else (x[i], v))
        elif s["does"] == "MAX":
            bench.settings(s)
            for i in some(ref, 3):
                at = np.unravel_index(i, shape)
                if s["type"] == "MAX_POOL_2D":
                    v = F._windows(s, ins[0].astype(np.int64))[at].ravel()
                    v = v[v >= -128]                                                          # places outside the picture do not count
                elif s["type"] == "REDUCE_MAX":
                    v = ins[0].max(axis=tuple(s["axes"]), keepdims=True)                      # which values belong to this output
                    line = tuple(slice(None) if d in s["axes"] else int(np.unravel_index(i, v.shape)[d]) for d in range(v.ndim))
                    v = ins[0][line].ravel()
                else:
                    v = np.array([np.broadcast_to(q, shape)[at] for q in ins[:2]])
                bench.add([F.word(F.MAX if j else F.MAX1, int(q)) for j, q in enumerate(v[:-1])])
                read(F.word(F.MAX if len(v) > 1 else F.MAX1, int(v[-1]), read=F.ONE_BYTE), i, v)
        elif s["does"] == "SOFTMAX":                                                          # one whole row
            n, start = shape[-1], len(flat) // shape[-1] // 3
            whole = (F.run(s, ins).reshape(-1, n) == ref.reshape(-1, n)).all(-1)              # (not a row with a value on TFLite's rounding edge)
            row = (start + int(np.argmax(np.roll(whole, -start)))) % len(whole)
            x, y = ins[0].reshape(-1, n)[row], ref.reshape(-1, n)[row]
            program(bench, s, lambda u: P.softmax(u, [int(v) & 255 for v in x], s), {i - n: (y[i], (row, i), (x[i],)) for i in range(n)})
        elif s["does"] == "TOPK":                                                             # a piece of the list, around its first entry
            x = ins[0].reshape(-1, ins[0].shape[-1])[0]
            at = max(0, min(int(it.get_tensor(s["places"]).ravel()[0]) - 12, len(x) - TOPK_SHOW))
            x = x[at:at + TOPK_SHOW]
            order, levels = P.topk_run(x, len(x))[1].tolist(), sorted({int(v) + 128 for v in x} | {255}, reverse=True)
            found = {i: (order.index(i) + 1, (at + i,), (x[i],)) for i in range(len(x))}          # after a value is found the count is its place + 1
            program(bench, s, lambda u: P.topk(u, [int(v) & 255 for v in x], levels),
                    {2 * (len(x) * k + i) + 1: found[i] for k, v in enumerate(levels) for i in range(len(x)) if int(x[i]) + 128 == v})
        elif s["does"] in ("LOOKUP", "PARTS"):
            for cut, p in F.pieces(s):
                if p["does"] == "LOOKUP":                                                     # the tables of up to 4 high bytes
                    i, y = ins[0][cut].ravel().astype(np.int64), ref[cut].ravel()
                    pages = sorted({int(v) >> 8 for v in i})[:: max(1, len({int(v) >> 8 for v in i}) // 4)][:4]
                    show = [int(np.flatnonzero(i >> 8 == h)[0]) for h in pages]
                    program(bench, s, lambda u, p=p, i=i, show=show, pages=pages: P.lookup(u, [n << 8 | int(i[k]) & 255 for n, k in enumerate(show)], {"pages": [p["pages"][h] for h in pages]}),
                            {n * len(show) + n: (y[k], (k,), (i[k],)) for n, k in enumerate(show)})
                elif p["does"] == "LUT":
                    bench.settings(p, p["tables"][0])
                    x, y = ins[0][cut].ravel(), ref[cut].ravel()
                    for i in some(y):
                        bench.read(F.word(F.LUT, int(x[i]), read=F.ONE_BYTE), y[i], kind="op", op=s["op"], type=s["type"], place=[int(i)], went_in=[int(x[i])])
        else:                                                                                 # MAC: agent A2's circuit in the slot, then FIN
            bench.settings(s)
            bench.add([F.word(F.E, F.ZA, s["za"]), F.word(F.E, F.ZB, s["zb"]), *F.load_filter(0, 0, s["M"][0], s["e"][0])])
            for i in some(ref, SHOW if s["type"] == "MUL" else 2):
                at = np.unravel_index(i, shape)
                if s["type"] == "MUL":
                    a, b = (np.broadcast_to(v, shape)[at].reshape(1) for v in ins[:2])
                else:
                    A, B = np.swapaxes(ins[0], -1, -2) if s["adj_x"] else ins[0], np.swapaxes(ins[1], -1, -2) if s["adj_y"] else ins[1]
                    a, b = A[(*at[:-1], slice(None))], B[(*at[:-2], slice(None), at[-1])]
                bench.add([F.word(F.MAC if j else F.MAC1, int(q), int(p)) for j, (p, q) in enumerate(zip(a, b))])
                read(F.word(F.FIN, 16, read=F.ONE_BYTE), i, np.r_[a[:4], b[:4]])


# ---------------------------------------------------------------- the run
def run(folder, pm, cells, steps, g, it, hw, cfg, work, embeddings=(), slot=None):
    """it: an interpreter that has run the picture. Returns the facts for CHECKS.md."""
    import x2c.verification.tflite as T
    from x2c.commands import compare as C
    from x2c.commands.deploy import Replay
    if not shutil.which("iverilog"):
        return {"on": None, "ok": None, "why": "iverilog is not on PATH"}
    folder, work, bench = Path(folder), Path(work), Bench()
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    by_op = {s["op"]: s for s in steps}
    layer_steps = [by_op[op.index] for op in ops]
    inputs, refs, picks = {}, {}, chosen(pm, layer_steps)
    for rec, _ in picks:
        op, x = ops[rec["layer"] - 1], np.asarray(it.get_tensor(T.data_in(ops[rec["layer"] - 1])))
        inputs[rec["layer"]] = T.conv_layer(g, op, T.layer_x(op, x[:1] if x.ndim == 4 else x), compute=False)["u"]
        y = np.asarray(it.get_tensor(layer_steps[rec["layer"] - 1]["out"]))
        refs[rec["layer"]] = y[:1] if y.ndim == 4 else y
    test = crossbar_layers(bench, folder, cells, picks, layer_steps, inputs, refs, hw)
    (folder / "first_test.csv").write_text("layer,load,crossbar,y,x,inputs_row_0_first_hex,expected_sum_0,expected_sum_1,filter_of_sum_0,filter_of_sum_1,expected_result_0,expected_result_1\n"
                                           + "\n".join(",".join(map(str, r)) for r in test) + "\n", encoding="utf-8")
    operations(bench, g, steps, it, slot is not None)
    fabric = bool(os.environ.get("X2C_FABULOUS_PYTHON")) and (folder / HF.BITSTREAM).is_file()
    work.mkdir(parents=True, exist_ok=True)
    whole = [*bench.words, cp.op_end()]
    r = Replay(work, cfg, engine="fabric" if fabric else "rtl", say=lambda s: None, wishbone=True, unit=F.sources(slot))
    got, clocks, bad = r.run("first_loads", whole)
    if fabric:                                    # the same program will run on the fast simulation (verification/whole_chip.same_as_slow)
        shutil.copyfile(work / "first_loads_trace.txt", work / "recording.txt")
    on = "the bitstream in the chip's fabric RTL" if fabric else "the design's RTL (not the bitstream)"
    try:                                          # a record to look at must never stop the run
        from x2c.verification.dataflow import chip_page
        flow = chip_page(work / "first_loads_trace.txt", work / "first_loads.vcd", bench, layer_steps, pm, on, work.parent / "dataflow")
    except Exception as e:
        flow = {"error": f"{type(e).__name__}: {str(e)[:300]}"}
    sample = HF.write_sample(folder, flow.pop("wishbone", []))
    (work / "replay.vvp").unlink(missing_ok=True)       # the compiled simulator: 10 MB nobody reads
    rows = [(q, w, v) for q, w, v in zip(bench.what, bench.want, [*got, *[None] * len(bench.want)])]
    tally = lambda kind, **k: {"values": sum(q["kind"] == kind for q, *_ in rows), "right": sum(q["kind"] == kind and w == v for q, w, v in rows), **k}      # noqa: E731
    per_op = {}
    for q, w, v in rows:
        if q["kind"] == "op":
            o = per_op.setdefault(q["op"], {"op": q["op"], "type": q["type"], "values": 0, "right": 0})
            o["values"] += 1
            o["right"] += w == v
    out = {**({"recording": work / "recording.txt", "program": whole, "want": bench.want} if fabric else {}), "on": on, "dataflow": flow, "loads": len({t[1] for t in test}), "last_load": max(t[1] for t in test), "layers": sorted(refs), "clocks": clocks, "reads": len(bench.want), "reads_equal": sum(w == v for _, w, v in rows),
           "sums": tally("sum"), "parts": tally("part"), "finished": tally("final"), "steps": tally("step"), "operations": list(per_op.values()),
           "places": len({(t[0], t[3], t[4]) for t in test}), "cells_read_back": flow.get("cells_read_back"), "cells_read_back_right": flow.get("cells_read_back_right"),
           "sample": sample, "stopped": bad, "wrong": [{**q, "expected": w, "got": v} for q, w, v in rows if w != v][:20]}
    out["ok"] = (got == bench.want and not bad and r.settings_ok is not False and "error" not in flow and flow["cells_read_back"] == flow["cells_read_back_right"] > 0
                 and sample["loads"] > 0)
    team, worst = {e["layer"]: (e["_"], e["int8_step"]) for e in embeddings if "_" in e}, 0.0
    lines, compared = ["step,type,y_x,filter,went_in,from_the_simulated_chip,expected,same,as_a_real_number,team_embedding_value,difference_in_int8_steps"], 0
    for q, w, v in rows:
        layer = q.get("layer")
        tail = ",,"
        if q["kind"] == "final" and v is not None:
            t = g.tensors[layer_steps[layer - 1]["out"]]
            real = (v - int(t.zero_point[0])) * float(t.scale[0])
            tail = f"{real:.4f},,"
            if layer in team:
                values, unit = team[layer]                                # the unit of the whole comparison: one step of the requantized value
                e = float(values.reshape(-1, values.shape[-1])[q["position"], q["filter"]])
                off = abs(real - e) / unit
                worst, compared, tail = max(worst, off), compared + 1, f"{real:.4f},{e:.4f},{off:.2f}"
        name = {"sum": "crossbar sum", "part": f"SUM part {q.get('part')} of {q.get('parts')}", "final": "FIN: finished value", "step": f"a step of {q.get('type')}"}.get(q["kind"], q.get("type"))
        went = " ".join(map(str, q["went_in"][:80])) if q["kind"] in ("op", "step") else f"load {q['load']}" if q["kind"] == "sum" else f"sum {q['sum']} + {q['c']}"
        lines.append(f"{'layer ' + str(layer) if layer else 'operation ' + str(q['op'])},{name},{' '.join(map(str, q['place']))},{'' if q.get('filter') is None else q['filter']},{went},"
                     f"{'nothing' if v is None else v},{w},{'yes' if v == w else 'NO'},{tail}")
    (work.parent / "values_on_the_simulated_chip.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if compared:
        out["embedding"] = {"values": compared, "max_diff_in_int8_steps": round(worst, 2)}
        out["ok"] = out["ok"] and worst <= C.MATCH_STEPS
    return out
