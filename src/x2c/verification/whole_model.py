"""The whole model on the simulated chip (x2c flow --hardware): every layer at every place of the picture, and every operation after them.

The picture goes in, and every operation gets the values that came out of the simulated chip before it, up to the final output:
  crossbars   each load of the weights file on its crossbar, every place of the layer's output through the chip's pins; the eFPGA adds up the
              parts of split sums, adds the bias, requantizes and applies the activation (FIN, SUM)
  efpga       the operations without crossbars: ADD, SUB, tables, maximum, matrix products, softmax, top-k, as their commands
  memory      only moves bytes. That happens outside the chip, on the board and here
Every value is compared with TFLite's. After a step with wrong values the chain goes on with the right ones, so that each step is judged on its own.
The simulator: verification/whole_chip (the chip's fabric Verilog with the bitstream in it, 256 chips at once).

Written to hardware/simulation/: SIMULATION.html (the page to open), every_step.csv (one line per operation of the model), and for a detection
model result.png and detections.json, made from the values that came out of the simulated chip. To logs/hardware/whole_model/: all of these
values (values_from_the_simulated_chip.npz) and, for a step that went wrong, what went in, what came out and what should have
(wrong_op<N>.npz). Simulation of the digital design; NOT silicon."""
import base64
import csv
import html
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import x2c.compiler.efpga as F
import x2c.compiler.efpga_programs as P
from x2c.paths import ROOT
from x2c.verification import whole_chip as W

FOLDER, PAGE, TABLE, VALUES = "simulation", "SIMULATION.html", "every_step.csv", "values_from_the_simulated_chip.npz"
BUILT = ROOT / "chip_build" / "whole_chip"    # the two programs that simulate, compiled once
BIT = np.uint32(1) << np.arange(32, dtype=np.uint32)


# ---------------------------------------------------------------- a crossbar layer
def loads_of(rec, cells):
    """A layer's loads in the file's order, as whole_chip wants them: the cells, which input goes to which row, whose sum each accumulator holds."""
    from x2c.verification import chip_run
    a, parts, out = rec["attrs"], chip_run.parts_of(rec), []
    per_group, outs = a["C"] // a["groups"] * a["R"] * a["S"], a["K"] // a["groups"]
    for load, block, _, _, place, f, owner in chip_run.loads_of(rec):
        r = np.zeros((), dtype=W.LOAD)
        first = f["input_rows"][0] if f["input_rows"] else f["filters"][0] // outs * per_group                 # a fold of a sum, or the first group of a depthwise PE
        feeds = {r0 + i: first + grp * per_group + ro + i for grp, ro, _, r0, _, nr, _ in place for i in range(nr)}
        rows = sorted(feeds)
        r["block"], r["cells"], r["n_rows"], r["filter"] = block, (cells[load].astype(np.uint32) * BIT).sum(1), len(rows), -1
        r["row"][:len(rows)], r["input"][:len(rows)] = rows, [feeds[k] for k in rows]
        for acc, k in owner.items():
            r["filter"][acc], r["first"][acc], r["last"][acc] = k, parts[k][0] == load, parts[k][-1] == load
        out.append(r)
    return np.array(out, dtype=W.LOAD)


def layer(chips, g, op, rec, step, cells, x, pool=None):
    """One layer on the simulated chip from its input tensor. Returns (its finished INT8 values, clocks one chip needs, places)."""
    from x2c.verification import tflite as T
    L = T.conv_layer(g, op, T.layer_x(op, x), compute=False)
    places, K, here = len(L["u"]), rec["attrs"]["K"], "why" not in step
    y, clocks = chips.layer(loads_of(rec, cells), L["u"].reshape(places, -1).T.astype(np.uint8), K, step if here else None, pool)
    if not here:                                                              # this layer is requantized outside the eFPGA: said in CHECKS.md
        y = T.requantize(L, y.T.astype(np.int64) + T.offset_correction(L)).astype(np.int8).T
    return y.T.reshape(g.tensors[step["out"] if here else op.outputs[0]].shape), clocks, places


# ---------------------------------------------------------------- the operations without crossbars, as commands for the eFPGA
class Byte:
    """A byte that the program does not know when it is written: an input, or a byte of an earlier answer (at: whole_chip.COMMAND's arg_from)."""

    def __init__(self, at):
        self.at = at


class Program(P.Unit):
    """Writes down the commands that a program of compiler/efpga_programs (or the code below) gives, instead of computing them."""

    def __init__(self):
        self.list, self.answers = [], 0

    def add(self, op, arg=0, data=None, back=0):
        """back: how many bytes come back. Returns them."""
        (a, a_from), (d, d_from) = ((0, b.at) if isinstance(b, Byte) else (int(b or 0) & 255, 0) for b in (arg, data))
        self.list.append((op, back, a, d, data is not None, (0, 0, 0), a_from, d_from))
        self.answers += back > 0
        return [Byte(-1 - 4 * (self.answers - 1) - i) for i in range(back)]

    def done(self):
        return np.array(self.list, dtype=W.COMMAND)

    def TAB(self, at, byte):
        self.add(F.TAB, at, byte)

    def C(self, k, i, byte):
        self.add(F.C, k << 2 | i, byte)

    def M(self, k, i, byte):
        self.add(F.M, k << 2 | i, byte)

    def E(self, at, value):
        self.add(F.E, at, value)

    def FIN(self, k):
        return self.add(F.FIN, k, back=1)[0]

    def SUM(self, k):
        return self.add(F.SUM, k | 16, back=4)

    def SUB(self, a, b):
        return self.add(F.SUB, b, a, back=1)[0]

    def LUT(self, x):
        return self.add(F.LUT, x, back=1)[0]

    def MAX1(self, x):
        return self.add(F.MAX1, x, back=1)[0]

    def MAX(self, x):
        return self.add(F.MAX, x, back=1)[0]

    def MAC1(self, a, b):
        self.add(F.MAC1, b, a)

    def MAC(self, a, b):
        self.add(F.MAC, b, a)

    def settings(self, step, table=None):
        """A step's table, zero point and rounding."""
        self.table(np.roll(np.asarray(step["table"] if table is None else table, dtype=np.int8), 128).view(np.uint8))
        if "zo" in step:
            self.E(F.ZO, step["zo"])
            self.E(F.ONCE, int(step["once"]))

    def numbers(self, k, c, m, e):
        self.load(self.C, k, P.four(c))
        self.load(self.M, k, P.four(m))
        self.E(k, e)


INPUT = [Byte(i + 1) for i in range(1 << 12)]                                 # INPUT[i]: the byte that row i of an operation's inputs holds
_bytes = lambda *rows: np.stack([np.asarray(r).ravel() for r in rows]).astype(np.int64).astype(np.uint8)                          # noqa: E731


def operation(chips, step, ins, pool=None):
    """One operation without crossbars on the simulated chip. ins: as for efpga.run, whose result it must equal. Returns (result, clocks one chip needs)."""
    does, setup, body = step["does"], Program(), Program()
    a = np.asarray(ins[0])
    run = lambda x, want: chips.program(setup.done(), body.done(), x, want, body.answers, pool)                                 # noqa: E731
    if does in ("ADD", "SUB"):
        setup.settings(step)
        for k in range(3):
            setup.numbers(k, (*step["c"], 0)[k], step["M"][k], step["e"][k])
        body.add(getattr(F, does), INPUT[1], INPUT[0], back=1)
        a, b = np.broadcast_arrays(a, np.asarray(ins[1]))
        z, clocks = run(_bytes(a, b), [0])
        return z.reshape(a.shape).astype(np.int8), clocks
    if does == "LUT":
        x = np.asarray(ins[step["changes"]])
        which = np.broadcast_to(np.asarray(ins[1 - step["changes"]]), x.shape).ravel() if step["fixed"] else None
        y, clocks = np.zeros(x.size, dtype=np.int8), 0
        body.LUT(INPUT[0])
        for v, t in zip(step["fixed"] or [None], step["tables"]):
            at = slice(None) if v is None else np.flatnonzero(which == v)
            if v is not None and not len(at):
                continue
            setup = Program()
            setup.settings(step, t)
            z, more = chips.program(setup.done(), body.done(), _bytes(x.ravel()[at]), [0], 1, pool)
            y[at], clocks = z[0], clocks + more
        return y.reshape(x.shape), clocks
    if does == "MAX":
        if step["type"] == "MAX_POOL_2D":
            v = F._windows(step, a.astype(np.int64))
            shape, v = v.shape[:4], v.reshape(-1, v.shape[-2] * v.shape[-1])
            inside = v >= -128                                                # places outside the picture do not count: such a chip takes the first one again
            v = np.where(inside, v, np.take_along_axis(v, inside.argmax(1)[:, None], 1))
        elif step["type"] == "REDUCE_MAX":
            shape, n = a.max(axis=tuple(step["axes"]), keepdims=step["keep_dims"]).shape, len(step["axes"])
            v = np.moveaxis(a, step["axes"], range(-n, 0))
            v = v.reshape(-1, int(np.prod(v.shape[-n:])))
        else:
            pair = np.broadcast_arrays(a, np.asarray(ins[1]))
            shape, v = pair[0].shape, np.stack(pair, -1).reshape(-1, 2)
        setup.settings(step)
        for i in range(v.shape[1]):
            body.add(F.MAX if i else F.MAX1, INPUT[i], back=int(i == v.shape[1] - 1))
        z, clocks = run(v.T.astype(np.uint8), [0])
        return z.reshape(shape).astype(np.int8), clocks
    if does == "MAC":                                                         # agent A2's circuit in the slot adds up the products, FIN does the rest
        setup.settings(step)
        setup.E(F.ZA, step["za"])
        setup.E(F.ZB, step["zb"])
        setup.numbers(0, 0, step["M"][0], step["e"][0])
        if step["type"] == "MUL":
            left, right = (v.reshape(-1, 1) for v in np.broadcast_arrays(a, np.asarray(ins[1])))
            shape, pick = np.broadcast_shapes(a.shape, np.shape(ins[1])), lambda q: (left[q], right[q])
        else:
            A, B = np.swapaxes(a, -1, -2) if step["adj_x"] else a, np.asarray(ins[1]) if step["adj_y"] else np.swapaxes(ins[1], -1, -2)       # rows of A, columns of B
            many = np.broadcast_shapes(A.shape[:-2], B.shape[:-2])
            A, B = (np.broadcast_to(v, (*many, *v.shape[-2:])).reshape(-1, *v.shape[-2:]) for v in (A, B))
            shape, rows, cols = (*many, A.shape[1], B.shape[1]), A.shape[1], B.shape[1]
            pick = lambda q: (A[q // (rows * cols), q // cols % rows], B[q // (rows * cols), q % cols])                            # noqa: E731
        size, terms = int(np.prod(shape)), pick(np.zeros(1, dtype=np.int64))[0].shape[1]
        for i in range(terms):
            body.add(F.MAC if i else F.MAC1, Byte(terms + i + 1), Byte(i + 1))
        body.add(F.FIN, 16, back=1)
        y, clocks, step_ = np.zeros(size, dtype=np.int8), 0, max(W.LANES, (1 << 26) // (2 * terms) // W.LANES * W.LANES)           # 64 MB of inputs at a time
        for q in range(0, size, step_):
            left_, right_ = pick(np.arange(q, min(size, q + step_)))
            z, more = run(np.concatenate([left_, right_], axis=1).T.astype(np.uint8), [0])
            y[q:q + step_], clocks = z[0], clocks + more
        return y.reshape(shape), clocks
    if does == "SOFTMAX":                                                     # a chip per row
        n = a.shape[-1]
        P.setup(setup)
        out = P.softmax(body, [Byte(i + 1) for i in range(n)], step)
        z, clocks = run(a.reshape(-1, n).T.astype(np.uint8), [(-1 - b.at) // 4 for b in out])
        return z.T.reshape(a.shape).astype(np.int8), clocks
    if does == "TOPK":
        return topk(chips, a, step["k"], pool)
    if does == "LOOKUP":                                                      # a table for every value of the index' high byte; the high byte says which answer counts
        i, found, clocks = a.astype(np.int64).ravel(), [], 0
        body.LUT(INPUT[0])
        for page in step["pages"]:
            setup = Program()
            setup.table(page)
            z, more = chips.program(setup.done(), body.done(), _bytes(i & 255), [0], 1)
            found, clocks = [*found, z[0]], clocks + more
        return np.stack(found)[i >> 8, np.arange(len(i))].reshape(a.shape).astype(np.int8), clocks
    if does == "PARTS":
        out, clocks = [], 0
        for at, p in F.pieces(step):
            y, more = operation(chips, p, [a[at]])
            out, clocks = [*out, y], clocks + more
        return np.concatenate(out, axis=step["axis"]), clocks
    if does == "SAME":
        return a.astype(np.int8), 0
    raise NotImplementedError(f"no program for {does}")


def topk(chips, a, k, pool=None):
    """efpga_programs.topk for whole lists. The program goes through the list once for every value a byte can have, from the largest down, and
    counts. One chip does these 256 rounds one after the other; here every chip does one round, and it starts by bringing its sum to where the
    round before must end. If each round then really ends where the next one starts, it is the same as one after the other: checked below."""
    n, rows, clocks = a.shape[-1], a.reshape(-1, a.shape[-1]), 0
    levels = np.arange(255, -1, -1)
    setup = Program()
    P.setup(setup)
    setup.table([P.ZERO] * 256)
    steps = max(1, -(-(n + 1) // (255 * 255)))                                # products of at most 255 x 255 that bring the sum to a number up to n
    places = np.zeros((len(rows), n), dtype=np.int64)
    head = Program()
    for i in range(steps + 1):
        head.add(F.MAC if i else F.MAC1, Byte(2 * i + 2), Byte(2 * i + 1))
    head.TAB(Byte(2 * steps + 3), P.ONE)                                      # the table says 1 for this round's value only
    per_value = Program()
    per_value.MAC(per_value.LUT(0), P.ONE)
    per_value.SUM(0)
    one, first = per_value.done(), head.done()
    for r, x in enumerate(rows):
        body = np.concatenate([first, np.tile(one, n)])
        at = len(first) + 3 * np.arange(n)
        body["arg"][at] = x.astype(np.int64) & 255                            # LUT of the value
        body["data_from"][at + 1] = -1 - 8 * np.arange(n)                     # MAC takes that answer (answers: LUT, SUM, LUT, SUM, ...)
        before = np.array([(x.astype(np.int64) + 128 > v).sum() for v in levels])          # values above this round's: how far the count is when it starts
        start = np.zeros((2 * steps + 3, 256), dtype=np.int64)
        left = before.copy()
        for i in range(steps):
            big = np.minimum(left // 255, 255)
            start[2 * i], start[2 * i + 1], left = big ^ 128, 255 ^ 128, left - 255 * big
        start[2 * steps], start[2 * steps + 1], start[2 * steps + 2] = left ^ 128, 1 ^ 128, levels ^ 128
        z, more = chips.program(setup.done(), body, start.astype(np.uint8), 2 * np.arange(n) + 1, 2 * n, pool)       # z: the count after each value of the list, in each round
        clocks += more
        if (z[-1][:-1] != before[1:]).any() or z[-1][-1] != n:
            raise RuntimeError("top-k: a round does not end where the next one starts")
        was = np.concatenate([before[None], z[:-1]])
        for v in np.flatnonzero((z != was).any(0)):                           # the memory writes i at place `count`; what stays is the i that moved the count on
            i = np.flatnonzero(z[:, v] != was[:, v])
            places[r, was[i, v]] = i
    places = places.reshape(a.shape)[..., :k]
    return (np.take_along_axis(a, places, -1), places), clocks


# ---------------------------------------------------------------- the model, one operation after the other
def references(g, steps, it):
    """TFLite's values that the run is compared with. `it` has run the picture."""
    return {i: np.array(it.get_tensor(i)) for i in {*g.outputs, *(t for op, s in zip(g.ops, steps) if s["where"] in ("crossbars", "efpga", "missing") for t in (s["out"], s.get("places"), *(op.outputs if s["where"] == "missing" or "why" in s else ())) if t is not None)}}


def chain(chips, g, pm, cells, steps, x, ref, hw, slot=True, pool=None, say=lambda s: None):
    """The whole model from the picture x. Returns (one row per operation of the model, every tensor of the run, the tensors among them that are
    TFLite's own because an operation is not in the bitstream yet)."""
    import x2c.compiler.hardware_files as HF
    from x2c.verification import tflite as T
    t, rows, recs = {g.inputs[0]: np.asarray(x)}, [], {rec["model_op"]: rec for rec in pm["layers"]}
    off, lent = set(), set()                                                  # tensors that differ from TFLite's; tensors that are only borrowed from it
    for op, s in zip(g.ops, steps):
        row = {"op": op.index, "type": op.type, "where": s["where"], "into": s.get("into"), "values": 0, "wrong": 0, "clocks": 0}
        rows.append(row)
        if s["where"] == "fused":                                             # its work is in another operation: no values of its own
            continue
        inputs = [i for i in op.inputs if i is not None and i >= 0 and not g.tensors[i].constant]
        ins, began = T._inputs(g, op, t.get), time.time()
        if s["where"] == "memory":
            if all(i in t for i in inputs) and T.ours(g, op):                 # (else it moves numbers that only exist as the byte or the index they come from: efpga.held)
                for i, y in zip(op.outputs, T.execute(g, op, ins)):
                    t[i] = np.asarray(y)
                for kind in (off, lent):
                    kind |= set(op.outputs) if kind & set(inputs) else set()
            continue
        if s["where"] == "missing" or "needs" in s and not slot:              # not in the bitstream: CHECKS.md lists it. The run goes on with TFLite's values
            row["where"] = "missing"
            t.update({i: ref[i] for i in op.outputs if i in ref})
            lent |= set(op.outputs)
            continue
        own = not off & set(inputs)                                           # its inputs are TFLite's values: so must its output be
        out, how = s["out"], {}
        if s["where"] == "crossbars":
            rec = recs[op.index]
            got, row["clocks"], row["places"] = layer(chips, g, op, rec, s, cells, t[T.data_in(op)], pool)
            row.update(layer=rec["layer"], name=rec["name"], loads=rec["loads"], activation=s.get("activation"), runs=rec["loads"] * row["places"])
            if "why" in s:
                out = op.outputs[0]
                want = ref[out] if own and out in ref else np.asarray(T.execute(g, op, ins)[0])
            else:
                want = ref[out] if own else F.finish(HF.layer_sums(rec, cells, T.conv_layer(g, op, T.layer_x(op, t[T.data_in(op)]), compute=False)["u"], hw), s).reshape(got.shape)
            pairs = [(out, got, want)]
        else:
            kept = F.held(g, steps, t.get, until=op.index) if s.get("kept") else {}
            ins = [kept.get(i, v) for i, v in zip(op.inputs, ins)]
            y, row["clocks"] = operation(chips, s, ins, pool)
            exact = None if own else F.run(s, ins)
            row["does"] = s["does"]
            if s["does"] == "TOPK":                                           # the chip gives the places; the memory picks the values there
                k, places = s["places"], y[1]
                pairs = [(k, places.astype(ref[k].dtype), ref[k] if own else exact[1].astype(ref[k].dtype))]
                if g.tensors[out].dtype == "int8":
                    pairs.append((out, y[0], ref[out] if own else exact[0]))
                else:                                                         # real numbers: they are not compared, the byte that each comes from is (efpga.held)
                    t[out] = np.take_along_axis(np.asarray(t[op.inputs[0]]), places, -1)
                    off |= {out} if off & set(inputs) else set()
            else:
                y = y.astype(np.uint8).astype(ref[out].dtype) if s.get("gives") == "indexes" else y                      # they come out as bytes
                pairs = [(out, y.reshape(ref[out].shape), ref[out] if own else (exact.astype(np.uint8) if s.get("gives") == "indexes" else exact).astype(ref[out].dtype).reshape(ref[out].shape))]
        for i, got, want in pairs:
            wrong = got != want
            if s.get("does") == "SOFTMAX" and own and wrong.any() and T.rounding_edges(g, op, ins, got, want)[0]:
                row["edges"], wrong = int(wrong.sum()), np.zeros_like(wrong)                                             # TFLite's 32-bit real numbers round an exact half the other way
                off.add(i)
            row["values"], row["wrong"] = row["values"] + got.size, row["wrong"] + int(wrong.sum())
            row.setdefault("came_out", {})[("layer_%03d" % row["layer"] if "layer" in row else "operation_%03d_%s" % (op.index, op.type)) + ("_places" if i == s.get("places") else "")] = got
            t[i] = want if wrong.any() else got
            if wrong.any():
                how = {"tensor": i, "input": ins[0], "got": got, "expected": want}
                row["first_wrong"] = [f"{tuple(map(int, at))}: {got[tuple(at)]}, expected {want[tuple(at)]}" for at in np.argwhere(wrong)[:3]]
            elif not own and i in ref and (got != ref[i]).any():
                off.add(i)
        row["seconds"] = round(time.time() - began, 1)
        if how:
            row["_"] = how
        say(f"     {'layer ' + str(row['layer']) if 'layer' in row else 'operation ' + str(op.index):13} {row.get('name') or op.type:22} "
            + (f"{row['loads']:5,} loads x {row['places']:7,} places" if "layer" in row else " " * 28) + f"  {row['values'] - row['wrong']:9,} of {row['values']:9,} values right ({row['seconds']} s)")
    return rows, t, lent


def embeddings(chips, g, pm, cells, steps, team_it, given, pool=None):
    """The layers that the team gave float values for, on the team's picture, every value. given: hardware_files.against_embeddings' rows."""
    from x2c.verification import tflite as T
    ops, by_op, out = [op for op in g.ops if op.type in T.CONV_OPS], {s["op"]: s for s in steps}, []
    for e in given:
        op = ops[e["layer"] - 1]
        s = by_op[op.index]
        if "why" in s or "_" not in e:
            continue
        got = layer(chips, g, op, pm["layers"][e["layer"] - 1], s, cells, np.asarray(team_it[T.data_in(op)]), pool)[0]
        q = g.tensors[s["out"]]
        off = np.abs((got.astype(np.float64) - int(q.zero_point[0])) * float(q.scale[0]) - e["_"].reshape(got.shape))
        out.append({"layer": e["layer"], "file": e["file"], "values": int(got.size), "as_tflite": int((got == np.asarray(team_it[s["out"]])).sum()), "largest": float(off.max()), "largest_value": float(np.abs(e["_"]).max())})
    return out


def team_values(g, steps, team_it, given):
    """What embeddings() needs of the interpreter that ran the team's picture."""
    from x2c.verification import tflite as T
    ops, by_op = [op for op in g.ops if op.type in T.CONV_OPS], {s["op"]: s for s in steps}
    return {i: np.array(team_it.get_tensor(i)) for e in given if "_" in e for i in (T.data_in(ops[e["layer"] - 1]), by_op[ops[e["layer"] - 1].index]["out"])}


def _written(weights, cells):
    try:
        return W.written(weights, cells, BUILT / "crossbar_port")
    except W.CannotBuild as e:
        return {"ok": None, "why": str(e)}


def run(folder, g, pm, cells, steps, x, ref, team, given, hw, settings, work, fabric, design=F.DESIGN, slot=True, picture=None, say=lambda s: None):
    """Everything, from the two files in `folder`; fabric: the configured fabric of file 1 (fabric_sim.bake). ref, team: references() and team_values();
    picture: (the photo, how it was fitted into the input) of a detection model; work: the folder for its logs. Returns the facts for CHECKS.md and
    the page; {"ok": None, "why"} if it cannot run here. A chip that stops answering is an error (hardware_files.make: "stopped")."""
    from x2c import media
    from x2c.compiler import hardware_files as HF
    folder, work, began = Path(folder), Path(work), time.time()
    out = folder / FOLDER
    shutil.rmtree(out, ignore_errors=True)
    work.mkdir(parents=True, exist_ok=True)
    try:
        with ThreadPoolExecutor(1) as beside, ThreadPoolExecutor(W.THREADS) as pool:
            port = beside.submit(_written, folder / HF.WEIGHTS, cells)
            chips = W.build(design, fabric, BUILT / "chip", settings)
            say(f"     the whole model on the simulated chip: {chips.facts['gates']:,} gates, {chips.facts['registers']} registers, {chips.facts['memories']} memories, {W.LANES} chips at once")
            rows, t, lent = chain(chips, g, pm, cells, steps, x, ref, hw, slot, pool, say)
            emb = embeddings(chips, g, pm, cells, steps, team, given, pool)
            port = port.result()
    except W.CannotBuild as e:
        return {"ok": None, "why": str(e)}
    out.mkdir(parents=True)
    final, i = t.get(g.outputs[0]), g.outputs[0]
    r = {"rows": rows, "embeddings": emb, "port": port, "chips": chips, "made_of": chips.facts, "seconds": round(time.time() - began), "clocks": sum(q["clocks"] for q in rows),
         "output": None if final is None or i in lent else {"values": int(final.size), "as_tflite": int((final == ref[i]).sum())}}
    np.savez_compressed(work / VALUES, **{k: v for q in rows for k, v in q.pop("came_out", {}).items()})
    for q in rows:
        if "_" in q:
            np.savez_compressed(work / f"wrong_op{q['op']}.npz", **q.pop("_"))
    if picture is not None and r["output"]:
        dets = media.boxes(g, t.__getitem__, final, picture[1])
        media.save_json(dets, out / "detections.json")
        media.draw_detections(picture[0], dets, out / "result.png")
        r["detections"] = dets
    done = [q for q in rows if q["values"]]
    table(out / TABLE, rows)
    r["ok"] = bool(done) and not any(q["wrong"] for q in done) and port["ok"] is not False and all(e["as_tflite"] == e["values"] for e in emb) and (r["output"]["as_tflite"] == r["output"]["values"] or any(q.get("edges") for q in rows) if r["output"] else count(r)["missing"] > 0)
    return r


def count(r):
    """The numbers that the pages show."""
    layers, others = [q for q in r["rows"] if "layer" in q], [q for q in r["rows"] if "does" in q]
    good = lambda qs: sum(not q["wrong"] for q in qs)                                                                            # noqa: E731
    return {"layers": len(layers), "layers_right": good(layers), "others": len(others), "others_right": good(others), "values": sum(q["values"] for q in r["rows"]), "right": sum(q["values"] - q["wrong"] for q in r["rows"]),
            "runs": sum(q["runs"] for q in layers), "loads": sum(q["loads"] for q in layers), "layer_values": sum(q["values"] for q in layers), "missing": sum(q["where"] == "missing" for q in r["rows"])}


# ---------------------------------------------------------------- the files to look at
def seconds(clocks):
    from x2c.compiler.hardware_files import CLOCK_MHZ
    return clocks / (CLOCK_MHZ * 1e6)


def table(path, rows):
    """every_step.csv: every operation of the model in order, what computes it, and what came out."""
    where = {"crossbars": "crossbars + eFPGA", "efpga": "eFPGA", "memory": "only moves bytes (outside the chip)", "missing": "not in the bitstream yet"}
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["operation", "type", "layer", "name", "computed_by", "loads", "places_of_the_picture", "crossbar_computations", "values", "right", "wrong", "clocks_on_one_chip", "seconds_at_14_MHz"])
        for q in rows:
            n = [q["values"], q["values"] - q["wrong"], q["wrong"], q["clocks"], f"{seconds(q['clocks']):.3f}"] if q["values"] else [""] * 5
            w.writerow([q["op"], q["type"], q.get("layer", ""), q.get("name", ""), f"in operation {q['into']}" if q["where"] == "fused" else where[q["where"]], q.get("loads", ""), q.get("places", ""), q.get("runs", ""), *n])


def line(r):
    """Line 7 of CHECKS.md; START_HERE.md shows it, too."""
    asked = "Did the whole model run on the simulated chip? "
    if r["ok"] is None:
        return asked + f"**{'NO' if r.get('stopped') else 'NOT RUN'}:** {r['why']}."
    n = count(r)
    return asked + (f"**{'NO' if not r['ok'] else 'NOT ALL OF IT YET' if n['missing'] else 'YES'}:** {n['layers_right']} of {n['layers']} layers and {n['others_right']} of {n['others']} other operations right, every place of the picture, "
                    f"{n['right']:,} of {n['values']:,} values" + (f". {_absent(r)}" if n["missing"] else "") + f". The page to open in a browser: `{FOLDER}/{PAGE}`.")


def _absent(r):
    kinds = [q["type"] for q in r["rows"] if q["where"] == "missing"]
    return f"{len(kinds)} operation{'s are' if len(kinds) > 1 else ' is'} not in the bitstream yet ({', '.join(sorted(set(kinds)))}) and got TFLite's values"


def checks(r, yes):
    """The rows of CHECKS.md's section about it."""
    if r["ok"] is None:
        return [f"| Does the whole model run on the simulated chip? | every layer, every place of the picture | {yes(False) if r.get('stopped') else 'not checked'}: {r['why']} |"]
    n, p, same, o = count(r), r["port"], r.get("same_as_slow"), r["output"]
    rows = [f"| Does every layer give the right values? | file 1 in the chip's own FPGA Verilog, file 2's cells in the crossbars: every load, every place of the picture; each layer gets the values that came out before it | {yes(n['layers_right'] == n['layers'])}: "
            f"{n['layers_right']} of {n['layers']} layers, {n['layer_values'] - sum(q['wrong'] for q in r['rows'] if 'layer' in q):,} of {n['layer_values']:,} values |"]
    if n["others"]:
        rows.append(f"| And every other operation? | as the eFPGA's commands, every value | {yes(n['others_right'] == n['others'])}: {n['others_right']} of {n['others']} operations, {sum(q['values'] - q['wrong'] for q in r['rows'] if 'does' in q):,} of {n['values'] - n['layer_values']:,} values |")
    rows.append("| Does the right result come out at the end? | the model's final output, compared with TFLite's | " + (f"{yes(o['as_tflite'] == o['values'])}: {o['as_tflite']:,} of {o['values']:,} values" + (f"; {len(r['detections'])} detections: `{FOLDER}/result.png`" if "detections" in r else "")
                if o else f"not checked: {_absent(r)}") + " |")
    said = (f"not checked: {p['why']}" if p["ok"] is None else f"{yes(p['ok'])}: {p['words']:,} words, {p['loads_right']:,} of {p['loads']:,} loads right, {p['sums_right']:,} of {p['sums']:,} sums right"
            + (f"; first wrong: {p['first_wrong']}" if p["first_wrong"] else ""))
    rows.append(f"| Does every word of file 2 reach its cell? | the whole file through the Wishbone port of the chip team's own crossbar Verilog; after every load the crossbar's cells are read, and it computes once with random inputs | {said} |")
    rows += [f"| Does layer {e['layer']} give the team's **embedding values** there? | the team's picture through the simulated chip, every value | {yes(e['as_tflite'] == e['values'])}: {e['values']:,} values, largest difference {e['largest']:.2f} (they go up to {e['largest_value']:.1f}): only INT8's rounding |" for e in r["embeddings"]]
    if same:
        rows.append(f"| May this fast simulation stand for the chip's Verilog? | the program of the next section ran on both, the slow one is Icarus Verilog: every event at the pins and at the crossbars, its value and its clock | {yes(same['ok'])}: {same['same']:,} of {same['events']:,} events the same"
                    + (f"; first different: {same['first_different']}" if same["first_different"] else "") + " |")
    return rows


def trouble(r):
    """What went wrong, for CHECKS.md's list."""
    if r["ok"] is None:
        return [f"whole model: {r['why']}"] if r.get("stopped") else []
    return [f"whole model, {'layer ' + str(q['layer']) if 'layer' in q else 'operation ' + str(q['op'])} ({q['type']}): {q['wrong']:,} of {q['values']:,} values wrong; first at {t}" for q in r["rows"] if q["wrong"] for t in q.get("first_wrong", [])[:1]]


def page(folder, name, made, prints, r, write_seconds):
    """SIMULATION.html. prints: the SHA-256 lines of the two files; write_seconds: the least time that writing the weights takes on the chip."""
    from x2c.verification.weights_proof import CSS
    n, p, same, o, out = count(r), r["port"], r.get("same_as_slow") or {"same": 0, "events": 0, "ok": False}, r["output"], Path(folder) / FOLDER
    e_ = html.escape
    tile = lambda k, v: f'<div class="tile"><span>{k}</span><strong>{v}</strong></div>'                                             # noqa: E731
    mark = lambda ok: "✓" if ok else "✗"                                                                                            # noqa: E731
    compute = seconds(r["clocks"])
    minutes = (compute + write_seconds) / 60
    long = f"{minutes:.0f} min" if minutes >= 2 else f"{(compute + write_seconds):.2g} s"
    picture = ""
    if (out / "result.png").is_file():
        shown = base64.b64encode((out / "result.png").read_bytes()).decode()
        picture = (f'<h2>What came out at the end</h2><figure><img style="max-width:100%;display:block" src="data:image/png;base64,{shown}" alt="the picture with the boxes from the simulated chip">'
                   f"<figcaption>These {len(r['detections'])} boxes are made only from values that came out of the simulated chip" + (". The final output is the same as TFLite's." if o["as_tflite"] == o["values"] else f"; {o['values'] - o['as_tflite']} of the final output's {o['values']:,} values differ from TFLite's.") + "</figcaption></figure>")
    layers = "".join(f"<tr><td>{q['layer']} {e_(q['name'])}</td><td>{q['loads']:,}</td><td>{q['places']:,}</td><td>{q['runs']:,}</td><td>{q['values']:,}</td><td>{q['values'] - q['wrong']:,}</td><td>{mark(not q['wrong'])}</td><td>{seconds(q['clocks']):.1f} s</td></tr>" for q in r["rows"] if "layer" in q)
    others = "".join(f"<tr><td>{q['op']} {e_(q['type'])}</td><td>{q['values']:,}</td><td>{q['values'] - q['wrong']:,}</td><td>{mark(not q['wrong'])}</td><td>{seconds(q['clocks']):.1f} s</td></tr>" for q in r["rows"] if "does" in q)
    moved = sum(q["where"] == "memory" for q in r["rows"])
    emb = "".join(f"<li>{mark(e['as_tflite'] == e['values'])} <b>The team's embedding values.</b> The team's picture went through layer {e['layer']} on the simulated chip: all {e['values']:,} values, the largest difference is {e['largest']:.2f} (the values go up to {e['largest_value']:.1f}). It comes from INT8's rounding; <code>../proof/PROOF.html</code> explains it.</li>" for e in r["embeddings"])
    many = lambda k, what: f"all {k} {what}s" if k > 1 else f"the one {what}"                                                        # noqa: E731
    bad = " and ".join(f"{k} {what}{'s' * (k > 1)}" for k, what in ((n["layers"] - n["layers_right"], "layer"), (n["others"] - n["others_right"], "other operation")) if k)
    said = (f"Every value is right.</b> {many(n['layers'], 'layer').capitalize()}" + (f" and {many(n['others'], 'other operation')}" if n["others"] else "") + f" ran on the simulated chip, with the two files for the hardware team. {n['right']:,} of {n['values']:,} values are the same as TFLite's." + (f" {_absent(r)}." if n["missing"] else "") if r["ok"] else
            f"Not every value is right.</b> {n['values'] - n['right']:,} of {n['values']:,} values are wrong, in {bad} (✗ below)." if n["right"] != n["values"] else
            "The values are right, but another check below failed (✗).</b>")
    wrong = "".join(f"<li>{e_(t)}</li>" for t in trouble(r))
    (out / PAGE).write_text(
        "<!doctype html>\n" + f'<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Whole model on the simulated chip: {e_(name)}</title><style>{CSS}td:nth-last-child(2){{text-align:center}}</style></head><body><main>'
        f"<h1>The whole model on the simulated chip</h1>"
        f'<p class="sub">Model {e_(name)}. Made by {e_(made)}, with these two files (SHA-256):<br><code>{"<br>".join(map(e_, prints.splitlines()))}</code></p>'
        f'<p class="{"answer" if r["ok"] else "answer no"}"><b>{mark(r["ok"])} {said}</p>'
        '<div class="tiles">' + tile("Layers right", f"{n['layers_right']} of {n['layers']}") + (tile("Other operations right", f"{n['others_right']} of {n['others']}") if n["others"] else "") + tile("Values compared", f"{n['values']:,}")
        + tile("One picture on the real chip", f"about {long}") + "</div>"
        + (f"<h2>Where it goes wrong</h2><ul>{wrong}</ul>" if wrong else "") + picture
        + '<h2>What ran</h2><ol class="steps">'
        "<li><b>The bitstream.</b> The chip's own FPGA Verilog, configured by <code>1_efpga_bitstream.bit</code>.</li>"
        + ("<li><b>The weights.</b> Each load of <code>2_crossbar_weights.bin</code> was put into the crossbars' cells" + (f" (not through the Wishbone port: {e_(p['why'])}).</li>" if p["ok"] is None else
           f". Before that, all {p['words']:,} words of the file went through the Wishbone port of the chip team's own crossbar, and after each of the {p['loads']:,} loads its cells were read: "
           + ("every cell was right.</li>" if p["ok"] else f"<b>not all of them were right</b> ({e_(p['first_wrong'] or 'an answer was wrong')}).</li>")))
        + f"<li><b>The picture.</b> It went in through the chip's pins. The crossbars multiplied and added {n['runs']:,} times, at every place of every layer. The eFPGA did the rest: bias, requantization, activation, and the operations between the layers.</li>"
        f"<li><b>Layer after layer.</b> Each operation got the values that had come out of the simulated chip before it. {moved} operations of the model only move bytes; that happens outside the chip.</li>"
        "<li><b>The comparison.</b> Every value was compared with TFLite's.</li></ol>"
        '<h2>Can this simulation be trusted?</h2><ul>'
        f"<li>{mark(same['ok'])} <b>It does the same as the slow simulation of the original parts.</b> The slow one is the usual simulator, Icarus Verilog, with the chip's own FPGA Verilog and the chip team's own crossbar. One program ran on both: {same['same']:,} of {same['events']:,} events at the pins and at the crossbars had the same value at the same clock.</li>"
        + (f"<li>{mark(p['ok'])} <b>The crossbars.</b> The chip team's own crossbar also computed once after every load, with random inputs: {p['sums_right']:,} of {p['sums']:,} sums right.</li>" if p["ok"] is not None else "") + f"{emb}</ul>"
        "<h2>What it does not show</h2><p>This is a simulation of the digital design. It cannot show how real ReRAM cells behave (their levels, noise and wear), or if the board sends and takes the bytes in time. That takes the real chip.</p>"
        f"<p>The time is counted from the simulated clocks: {r['clocks']:,} clocks at 14 MHz are {compute / 60:.1f} minutes for computing, and writing the weights takes at least {write_seconds / 60:.1f} minutes more. It is that long because the chip has 2 crossbars and the weights are {n['loads']:,} loads, so they take turns.</p>"
        f'<h2>Every layer</h2><div class="wide"><table><tr><th>Layer</th><th>Loads of weights</th><th>Places</th><th>Crossbar computations</th><th>Values</th><th>Right</th><th></th><th>On the chip</th></tr>{layers}</table></div>'
        + (f'<h2>Every other operation</h2><div class="wide"><table><tr><th>Operation</th><th>Values</th><th>Right</th><th></th><th>On the chip</th></tr>{others}</table></div>' if others else "")
        + f'<p class="note">For Excel: <code>{TABLE}</code>, one line for each of the model\'s {len(r["rows"])} operations. All values that came out: <code>logs/hardware/whole_model/{VALUES}</code>.</p></main></body></html>\n', encoding="utf-8")
