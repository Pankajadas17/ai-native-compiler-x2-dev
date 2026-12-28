"""The whole model on the simulated chip (verification/whole_chip.py, whole_model.py). Here: the parts that need no chip tools, and the C++ of
made-up logic. The real thing, with the built bitstream, runs in test_flow.py::test_both_files_alone_compute_the_model."""
import copy
import shutil
import subprocess
from types import SimpleNamespace as NS

import numpy as np
import pytest

from x2c.compiler import efpga as F
from x2c.compiler import efpga_programs as P
from x2c.compiler.hardware_files import DIGIT
from x2c.verification import tflite as T
from x2c.verification import whole_chip as W
from x2c.verification import whole_model as WM

needs_gpp = pytest.mark.skipif(shutil.which("g++") is None, reason="needs a C++ compiler")


# ---------------------------------------------------------------- the fabric as C++
def made_up_logic(rng, gates=400, registers=40):
    """A Yosys netlist of random gates, registers and one memory with two read ports. Nets 3..22: the input pins; 3 lets the memory write; 2: the clock."""
    kinds, nets, cells = list(W.GATES), [*range(3, 23)], {}
    q = [*range(100, 100 + registers)]
    pool = lambda: [*nets, *q, "0", "1", "x"]                                 # noqa: E731
    pick = lambda n: [pool()[i] for i in rng.integers(0, len(pool()), n)]     # noqa: E731
    at = 1000
    for i in range(gates):
        if i == gates // 2:                                                   # both ports of the memory; gates after it use what it gives
            words = {"RD_ADDR": [int(b) for b in rng.integers(3, 23, 10)], "RD_DATA": [*range(500, 508)], "WR_CLK": [2]}
            nets += words["RD_DATA"]
        kind = kinds[i % len(kinds)]
        cells[f"g{i}"] = {"type": kind, "connections": {**{p: [v] for p, v in zip(W.GATES[kind][1], pick(3))}, "Y": [at]}}
        nets.append(at)
        at += 1
    parameters = {"RD_PORTS": 2, "WR_PORTS": 1, "RD_CLK_ENABLE": 0, "WR_CLK_ENABLE": 1, "WR_CLK_POLARITY": 1, "WIDTH": 4, "SIZE": 32}
    cells["memory"] = {"type": "$mem_v2", "parameters": {k: f"{v:032b}" for k, v in parameters.items()}, "connections": {**words, "WR_ADDR": pick(5), "WR_DATA": pick(4), "WR_EN": [3] * 4}}
    for i, r in enumerate(q):
        cells[f"r{i}"] = {"type": "$_DFF_P_", "connections": {"C": [2], "D": pick(1), "Q": [r]}}
    ports = {"clk": {"direction": "input", "bits": [2]}, "pins": {"direction": "input", "bits": [*range(3, 23)]}, "out": {"direction": "output", "bits": pick(60)}}
    return {"ports": ports, "cells": cells}


def by_hand(module, pins):
    """The same logic in Python, chip by chip. pins: [clock][pin][chip], 0 or 1. Returns [clock][output][chip]."""
    n, cells = pins.shape[2], module["cells"]
    memory = next(c["connections"] for c in cells.values() if c["type"] == "$mem_v2")
    regs = {c["connections"]["Q"][0]: np.zeros(n, dtype=bool) for c in cells.values() if c["type"] == "$_DFF_P_"}
    mem, out = np.zeros((n, 32, 4), dtype=bool), []
    rule = {"$_AND_": lambda a, b: a & b, "$_OR_": lambda a, b: a | b, "$_XOR_": lambda a, b: a ^ b, "$_NOT_": lambda a: ~a, "$_BUF_": lambda a: a, "$_ANDNOT_": lambda a, b: a & ~b, "$_ORNOT_": lambda a, b: a | ~b,
            "$_NAND_": lambda a, b: ~(a & b), "$_NOR_": lambda a, b: ~(a | b), "$_XNOR_": lambda a, b: a == b, "$_MUX_": lambda a, b, s: np.where(s, b, a)}
    for now in pins:
        v = {"0": np.zeros(n, dtype=bool), "x": np.zeros(n, dtype=bool), "1": np.ones(n, dtype=bool), **regs, **{b: now[i].astype(bool) for i, b in enumerate(module["ports"]["pins"]["bits"])}}
        address = lambda bits: sum(v[b].astype(int) << i for i, b in enumerate(bits))                                            # noqa: E731
        for c in cells.values():
            k = c["connections"]
            if c["type"] in rule:
                if any(b not in v for p, bs in k.items() if p != "Y" for b in bs):                                               # behind the memory
                    for port in (0, 1):
                        word = mem[np.arange(n), address(memory["RD_ADDR"][5 * port:5 * port + 5])]
                        v.update({b: word[:, i] for i, b in enumerate(memory["RD_DATA"][4 * port:4 * port + 4])})
                v[k["Y"][0]] = rule[c["type"]](*(v[k[p][0]] for p in W.GATES[c["type"]][1]))
        for port in (0, 1):
            word = mem[np.arange(n), address(memory["RD_ADDR"][5 * port:5 * port + 5])]
            v.update({b: word[:, i] for i, b in enumerate(memory["RD_DATA"][4 * port:4 * port + 4])})
        out.append(np.stack([v[b] for b in module["ports"]["out"]["bits"]]))
        regs = {c["connections"]["Q"][0]: v[c["connections"]["D"][0]] for c in cells.values() if c["type"] == "$_DFF_P_"}
        put, at = np.flatnonzero(v[memory["WR_EN"][0]]), address(memory["WR_ADDR"])
        mem[put, at[put]] = np.stack([v[b] for b in memory["WR_DATA"]], 1)[put]
    return np.stack(out)


@needs_gpp
@pytest.mark.parametrize("seed", range(4))
def test_gates_registers_and_memories_are_the_same_logic_in_cpp(tmp_path, seed):
    """Random logic, 256 chips with other inputs each, 40 clocks: the generated C++ against the same logic evaluated in Python. The pins
    stay for 4 clocks at a time: a memory that is read at the same address again must show what was written meanwhile. And in every other
    four nothing is written in any chip: it must be read again when only the address has changed."""
    rng = np.random.default_rng(seed)
    module = made_up_logic(rng)
    text, facts = W.to_cpp(module)
    assert facts == {"gates": 400, "registers": 40, "memories": 1}
    (tmp_path / "fabric.inc").write_text(text)
    (tmp_path / "main.cpp").write_text("""#include "fabric.inc"
#include <cstdio>
#include <cstdlib>
int main() { State* s = (State*)aligned_alloc(64, (sizeof(State) + 63) / 64 * 64); memset((void*)s, 0, sizeof *s); alignas(64) V in[N_IN], out[N_OUT];
  while (fread(in, sizeof(V), N_IN, stdin) == N_IN) { outputs(*s, in, out); fwrite(out, sizeof(V), N_OUT, stdout); edge(*s, in); } }""")
    r = subprocess.run(["g++", "-std=c++17", "-O1", f"-DLANES={W.LANES}", "-o", "logic", "main.cpp"], cwd=tmp_path, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:2000]
    pins = rng.integers(0, 2, (10, 20, W.LANES))
    pins[1::2, 0] = 0
    pins = np.repeat(pins, 4, axis=0)
    sent = np.packbits(np.concatenate([np.zeros((40, 1, W.LANES), dtype=np.uint8), pins.astype(np.uint8)], axis=1), axis=-1, bitorder="little")
    got = subprocess.run([str(tmp_path / "logic")], input=sent.tobytes(), capture_output=True).stdout
    got = np.unpackbits(np.frombuffer(got, dtype=np.uint8).reshape(40, 60, W.LANES // 8), axis=-1, bitorder="little").astype(bool)
    assert (got == by_hand(module, pins)).all()


def test_logic_that_the_simulation_does_not_know_is_refused():
    module = made_up_logic(np.random.default_rng(0))
    change = lambda name, **k: {**module, "cells": {**module["cells"], name: {**module["cells"][name], **k}}}                    # noqa: E731
    wrong = [(change("r0", connections={"C": [5], "D": ["0"], "Q": [100]}), "another clock"), (change("g0", type="$_DLATCH_P_"), "does not know it"),
             (change("g1", connections={"A": [1001], "B": ["1"], "Y": [1001]}), "loop"), (change("g0", connections={"A": [77777], "B": ["1"], "Y": [1000]}), "driven by nothing")]
    for broken, why in wrong:
        broken["ports"] = {**module["ports"], "out": {"direction": "output", "bits": [1000, 1001, 100]}}
        with pytest.raises(W.CannotBuild, match=why):
            W.to_cpp(broken)


# ---------------------------------------------------------------- a layer's work, shared out
@pytest.mark.parametrize("parts,places,count", [(1, 100, 8), (1, 102400, 8), (3, 1600, 16), (16, 400, 16), (7, 1, 4)])
def test_every_load_and_place_is_done_once_and_a_split_sum_stays_together(parts, places, count):
    loads = np.zeros(parts * 13, dtype=W.LOAD)
    for i in range(len(loads)):
        k, p = divmod(i, parts)
        loads[i]["filter"], loads[i]["first"], loads[i]["last"] = (2 * k, 2 * k + 1 if k % 3 else -1), p == 0, p == parts - 1
    done = np.zeros((len(loads), places), dtype=int)
    cuts = W.shares(loads, places, count)
    for a, b, first, last in cuts:
        assert a % parts == 0 and b % parts == 0 and first % W.LANES == 0
        done[a:b, first:last] += 1
    assert (done == 1).all() and len(cuts) <= 2 * count


# ---------------------------------------------------------------- the commands, on a model of the circuit
class ModelChips:
    """Stands in for whole_chip.Chips: the same calls, computed by the Python model of the operations unit, command by command. Item i
    goes to chip i % 256, as there: from item 256 on, a chip still holds what its item before has left. And it starts with
    anything in it, as after power-on."""

    def program(self, setup, body, x, want, answers, pool=None):
        out, first = np.zeros((len(want), x.shape[1]), dtype=np.int64), P.Unit()
        some = lambda *n: np.random.default_rng(9).integers(0, 256, n).tolist()                                                  # noqa: E731
        first.mem, first.c, first.m, first.e, first.x, first.total = some(256), some(16, 4), some(16, 4), [v & 31 for v in some(32)], *some(2)
        self.commands(first, setup, x[:, 0])
        units = [copy.deepcopy(first) for _ in range(min(W.LANES, x.shape[1]))]
        for item in range(x.shape[1]):
            given = self.commands(units[item % W.LANES], body, x[:, item])
            out[:, item] = [F.wrap32(sum(b << 8 * i for i, b in enumerate(given[k]))) for k in want]
            assert len(given) == answers
        return out, sum(u.clocks for u in units)

    def commands(self, u, part, x):
        given = []
        for c in part:
            byte = lambda at, value: int(value) if at == 0 else int(x[at - 1]) if at > 0 else given[(-1 - at) // 4][(-1 - at) % 4]                     # noqa: E731
            y = self.one(u, int(c["op"]), byte(c["arg_from"], c["arg"]), byte(c["data_from"], c["data"]))
            if c["bytes"]:
                given.append(y if isinstance(y, list) else [y] + [255 * (y > 127)] * 3)                                          # (a byte comes back as a signed number)
                assert len(y if isinstance(y, list) else [y]) == c["bytes"]
        return given

    def one(self, u, op, a, d):
        if op == F.FIN:
            return u._out(u._pass(u.total if a & 16 else 0, a & 15))
        if op in (F.ADD, F.SUB):
            t0, t1 = u._pass(P._signed(d) << 20, 0), u._pass(P._signed(a) << 20, 1)
            return u._out(u._pass(-t1 if op == F.SUB else t1, 2, t0))
        return {F.TAB: lambda: u.TAB(a, d), F.C: lambda: u.C(a >> 2, a & 3, d), F.M: lambda: u.M(a >> 2, a & 3, d), F.E: lambda: u.E(a, d), F.SUM: lambda: u.SUM(a & 15), F.LUT: lambda: u.LUT(a),
                F.MAX1: lambda: u.MAX1(a), F.MAX: lambda: u.MAX(a), F.MAC1: lambda: u.MAC1(d, a), F.MAC: lambda: u.MAC(d, a)}[op]()

    def layer(self, loads, u, filters, numbers=None, pool=None):
        """The crossbars' sums from the LOAD records alone, then the eFPGA's arithmetic."""
        sums, seen = np.zeros((filters, u.shape[1]), dtype=np.int64), {}
        for r in loads:
            cells = (r["cells"][:, None] >> np.arange(32) & 1).astype(np.int64)
            row = np.zeros((32, u.shape[1]), dtype=np.int64)
            row[r["row"][:r["n_rows"]]] = u[r["input"][:r["n_rows"]]]
            for acc in (0, 1):
                k = int(r["filter"][acc])
                if k >= 0:
                    assert (k not in seen) == bool(r["first"][acc]) and seen.get(k) != "done"
                    seen[k] = "done" if r["last"][acc] else "begun"
                    sums[k] += (cells[:, 16 * acc:16 * acc + 16] @ DIGIT) @ row
        assert sorted(seen) == list(range(filters)) and set(seen.values()) == {"done"}
        return (F.finish(sums.T, numbers).T if numbers else sums), 0


def _numbers(rng, n):
    real = rng.uniform(1e-3, 0.99, n)
    return zip(*((m, -s) for m, s in map(T.quantize_multiplier, real)))


def test_the_commands_of_every_operation_compute_what_tflite_does():
    """The commands that go to the simulated chip, run on the Python model of the circuit, against efpga.run (which equals TFLite)."""
    rng, chips = np.random.default_rng(5), ModelChips()
    q = lambda *shape: rng.integers(-128, 128, shape).astype(np.int8)         # noqa: E731
    table = lambda: q(256)                                                    # noqa: E731
    M, e = _numbers(rng, 3)
    add = {"c": [-(3 << 20), 7 << 20], "M": list(M), "e": list(e), "zo": -11, "once": False, "table": F.IDENTITY}
    mac = {"does": "MAC", "za": -5, "zb": 9, "c": [0], "M": [1 << 30], "e": [6], "zo": 3, "once": False, "table": F.IDENTITY}
    steps = [({"does": "ADD", "type": "ADD", **add}, [q(2, 5, 3), q(3)]), ({"does": "SUB", "type": "SUB", **add}, [q(1, 4, 2), q(1, 4, 2)]),
             ({"does": "LUT", "type": "LOGISTIC", "changes": 0, "fixed": [], "tables": [table()]}, [q(3, 7)]),
             ({"does": "LUT", "type": "MUL", "changes": 1, "fixed": [-3, 5], "tables": [table(), table()]}, [np.array([[-3], [5], [5]], dtype=np.int8), q(3, 6)]),
             ({"does": "MAX", "type": "MAX_POOL_2D", "window": [3, 3], "stride": [2, 2], "pad": [1, 1], "out_hw": [3, 3], "table": table()}, [q(1, 6, 6, 2)]),
             ({"does": "MAX", "type": "REDUCE_MAX", "axes": [1, 3], "keep_dims": True, "table": F.IDENTITY}, [q(2, 3, 4, 5)]),
             ({"does": "MAX", "type": "REDUCE_MAX", "axes": [2], "keep_dims": False, "table": F.IDENTITY}, [q(2, 150, 4)]),
             ({"does": "MAX", "type": "MAXIMUM", "table": F.IDENTITY}, [q(2, 5), q(1, 5)]),
             ({"type": "MUL", "adj_x": False, "adj_y": False, **mac}, [q(2, 4), q(4)]),
             *(({"type": "BATCH_MATMUL", "adj_x": x, "adj_y": y, **mac}, [q(1, 2, *((6, 13) if x else (13, 6))), q(1, 2, *((11, 6) if y else (6, 11)))]) for x in (False, True) for y in (False, True)),
             ({"does": "SOFTMAX", "type": "SOFTMAX", **P.softmax_numbers(0.21, 12)}, [q(2, 3, 12)]),
             ({"does": "LOOKUP", "type": "QUANTIZE", **P.lookup_numbers(q(700))}, [rng.integers(0, 700, (1, 30))]),
             ({"does": "SAME", "type": "QUANTIZE"}, [q(4)])]
    parts = {"does": "PARTS", "type": "QUANTIZE", "axis": 2, "parts": [{"from": 0, "to": 2, **steps[2][0]}, {"from": 2, "to": 3, "does": "SAME"}]}
    for step, ins in [*steps, (parts, [q(1, 4, 3)])]:
        got, clocks = WM.operation(chips, step, ins)
        want = F.run(step, ins)
        assert got.shape == want.shape and got.dtype == np.int8 and (got == want).all(), step["type"]
        assert clocks > 0 or step["does"] == "SAME"


@pytest.mark.parametrize("x,k", [([5, -3, 5, 127, -128, 5, 0, -128], 5), ([7] * 6, 6), ([-128, 127], 1)])
def test_top_k_counts_like_one_chip_after_the_other(x, k):
    step = {"does": "TOPK", "type": "TOPK_V2", "k": k}
    a = np.array([x, x[::-1]], dtype=np.int8)
    (values, places), _ = WM.operation(ModelChips(), step, [a])
    want = F.run(step, [a])
    assert (values == want[0]).all() and (places == want[1]).all()


def test_the_loads_of_a_layer_say_which_input_goes_to_which_row():
    """Plain, split and depthwise layers of a real model through the LOAD records, against TFLite."""
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    from tests.test_flow import MOBILENET, _hw
    from x2c.compiler import hardware_files as H
    from x2c.compiler import mapping_writer as MW
    import tempfile
    g, hw = S.load(MOBILENET), _hw()
    m = M.parse(MW.write(g, "net", hw)["text"])
    it = T.interpreter(str(MOBILENET))
    T.run_model(it, T.model_input(it, seed=1))
    hw["x2"]["cell_bits"] = 1
    with tempfile.TemporaryDirectory() as d:
        H.write(g, {"layers": m["layers"][:9]}, hw, d, 63)
        pm, cells = H.read(d, hw)
    by_op, ops = {s["op"]: s for s in F.plan(g)}, [op for op in g.ops if op.type in T.CONV_OPS]
    kinds = set()
    for rec, op in zip(pm["layers"], ops):
        s = by_op[op.index]
        y, _, places = WM.layer(ModelChips(), g, op, rec, s, cells, np.asarray(it.get_tensor(T.data_in(op))))
        assert (y == np.asarray(it.get_tensor(s["out"]))).all() and places * rec["attrs"]["K"] == y.size
        kinds.add((op.type, any(len(p) > 1 for p in WM_parts(rec).values())))
    assert {("CONV_2D", False), ("DEPTHWISE_CONV_2D", False), ("CONV_2D", True)} <= kinds


def WM_parts(rec):
    from x2c.verification.chip_run import parts_of
    return parts_of(rec)


# ---------------------------------------------------------------- may the fast one stand for the slow one?
SLOW = """U 100 0 5 7 0
W 200 0 3238002943 12
W 210 0 3239051519 12
H 300 0 2097154
X 300 0 2 0 0 0 0
Y 760 0 1048581
R 771 0 5
"""


def test_two_recordings_are_compared_event_by_event(tmp_path):
    slow, fast = tmp_path / "slow.txt", tmp_path / "fast.txt"
    slow.write_text(SLOW)
    moved = "U 3 0 5 7 0\nW 9 0\nX 40 0 2 0 0 0 0\nH 40 0 2097154\nY 500 0 1048581\nR 511 0 5\n"                 # writing takes other clocks; events of one clock in any order
    for text, same, why in ((moved, 5, None), (moved.replace("Y 500", "Y 501"), 3, "slow (460, 'Y', 0, 1048581), fast (461, 'Y', 0, 1048581)"),
                            (moved.replace("1048581", "1048582"), 3, "1048582"), (moved.replace("R 511 0 5\n", ""), 4, "fast nothing"), (moved + "R 600 0 9\n", 5, "slow nothing"), ("", 0, "fast nothing")):
        fast.write_text(text)
        r = W.same_as_slow(slow, fast)
        assert r["events"] == 5 and r["same"] == same and r["ok"] == (why is None) and (why is None or why in r["first_different"]), r


# ---------------------------------------------------------------- what the pages say
def _result(**k):
    rows = [{"op": 0, "type": "CONV_2D", "where": "crossbars", "into": None, "layer": 1, "name": "first", "loads": 4, "places": 9, "runs": 36, "values": 90, "wrong": 0, "clocks": 14_000_000},
            {"op": 1, "type": "RELU", "where": "fused", "into": 0, "values": 0, "wrong": 0, "clocks": 0}, {"op": 2, "type": "ADD", "where": "efpga", "does": "ADD", "into": None, "values": 10, "wrong": 0, "clocks": 700},
            {"op": 3, "type": "RESHAPE", "where": "memory", "into": None, "values": 0, "wrong": 0, "clocks": 0}]
    port = {"ok": True, "words": 5000, "cells": 4994, "answers_right": 4994, "loads": 4, "loads_right": 4, "sums": 128, "sums_right": 128, "first_wrong": None}
    return {"ok": True, "rows": rows, "embeddings": [], "port": port, "output": {"values": 10, "as_tflite": 10}, "clocks": 14_000_700, "same_as_slow": {"ok": True, "events": 7, "same": 7, "first_different": None}, **k}


def test_the_pages_say_what_ran_and_what_went_wrong(tmp_path):
    yes = lambda ok: "**yes**" if ok else "**NO**"                            # noqa: E731
    (tmp_path / WM.FOLDER).mkdir()

    def said(r):
        WM.page(tmp_path, "net", "a test", "abc  1.bit\ndef  2.bin", r, 1.0)
        return WM.line(r), "\n".join(WM.checks(r, yes)), (tmp_path / WM.FOLDER / WM.PAGE).read_text()
    line, checks, page = said(_result())
    assert "**YES:** 1 of 1 layers and 1 of 1 other operations right, every place of the picture, 100 of 100 values" in line and "**NO**" not in checks and "7 of 7 events the same" in checks
    assert "Every value is right.</b> The one layer and the one other operation ran" in page and "✗" not in page and 'class="answer"' in page and "about 2 s" in page
    bad = _result(ok=False)
    bad["rows"][0].update(wrong=3, first_wrong=["(0, 1, 2, 0): 5, expected 7"])
    line, checks, page = said(bad)
    assert "**NO:** 0 of 1 layers" in line and "**NO**: 0 of 1 layers, 87 of 90 values" in checks and WM.trouble(bad) == ["whole model, layer 1 (CONV_2D): 3 of 90 values wrong; first at (0, 1, 2, 0): 5, expected 7"]
    assert "3 of 100 values are wrong, in 1 layer (✗ below)" in page and "5, expected 7" in page and 'class="answer no"' in page
    waits = _result(output=None)
    waits["rows"][2]["where"] = "missing"
    waits["rows"][2].pop("does")
    line, checks, page = said(waits)
    assert "**NOT ALL OF IT YET:**" in line and "1 operation is not in the bitstream yet (ADD) and got TFLite's values" in line and "not checked: 1 operation is not" in checks
    late = _result(ok=False, same_as_slow={"ok": False, "events": 7, "same": 5, "first_different": "after 0 loads, event 6: ..."})
    line, checks, page = said(late)
    assert "**NO:**" in line and "**NO**: 5 of 7 events the same; first different" in checks and "another check below failed" in page
    port = said(_result(port={"ok": None, "why": "verilator is not on PATH"}))
    assert "not checked: verilator is not on PATH" in port[1] and "not through the Wishbone port: verilator" in port[2]
    none = {"ok": None, "why": "no C++ compiler (g++) is on PATH"}
    assert WM.line(none).endswith("**NOT RUN:** no C++ compiler (g++) is on PATH.") and "not checked: no C++" in WM.checks(none, yes)[0] and WM.trouble(none) == []
    hangs = {"ok": None, "stopped": True, "why": "it stopped (no answer)"}                                                         # a chip that hangs is a failed check, not a missing one
    assert WM.line(hangs).endswith("**NO:** it stopped (no answer).") and "**NO**: it stopped" in WM.checks(hangs, yes)[0] and WM.trouble(hangs) == ["whole model: it stopped (no answer)"]


def test_every_operation_has_its_line_in_the_table(tmp_path):
    import csv
    WM.table(tmp_path / "t.csv", _result()["rows"])
    rows = list(csv.DictReader(open(tmp_path / "t.csv", encoding="utf-8")))
    assert [r["computed_by"] for r in rows] == ["crossbars + eFPGA", "in operation 0", "eFPGA", "only moves bytes (outside the chip)"]
    assert rows[0]["right"] == "90" and rows[0]["seconds_at_14_MHz"] == "1.000" and rows[1]["values"] == ""


def test_a_chain_goes_on_with_the_right_values_and_never_counts_borrowed_ones(monkeypatch):
    """A wrong step is counted once: the steps after it get the right values. An operation without a circuit lends TFLite's values, said as such."""
    t = lambda shape, dtype="int8": NS(shape=shape, dtype=dtype, constant=False, scale=[1.0], zero_point=[0])                     # noqa: E731
    g = NS(inputs=[0], outputs=[4], tensors=[t((4,))] * 5, ops=[NS(index=i, type=k, inputs=[i], outputs=[i + 1]) for i, k in enumerate(("RELU", "LOGISTIC", "MEAN", "RESHAPE"))])
    up = {"does": "LUT", "changes": 0, "fixed": [], "tables": [np.roll(F.IDENTITY, -1)]}
    steps = [{"op": 0, "type": "RELU", "where": "efpga", "out": 1, **up}, {"op": 1, "type": "LOGISTIC", "where": "efpga", "out": 2, **up}, {"op": 2, "type": "MEAN", "where": "missing", "out": 3}, {"op": 3, "type": "RESHAPE", "where": "memory", "out": 4}]
    x = np.array([1, 2, 3, 4], dtype=np.int8)
    ref = {1: x + 1, 2: x + 2, 3: x * 9, 4: x * 9}
    monkeypatch.setattr(T, "ours", lambda g, op: True)
    monkeypatch.setattr(T, "execute", lambda g, op, ins: [ins[0].copy()])
    rows, own, lent = WM.chain(ModelChips(), g, {"layers": []}, {}, steps, x, ref, None)
    assert [r["wrong"] for r in rows] == [0, 0, 0, 0] and [r["values"] for r in rows] == [4, 4, 0, 0] and lent == {3, 4} and (own[4] == x * 9).all()
    broken = ModelChips()
    broken.program = lambda *a, **k: tuple(np.where(np.arange(v.shape[1]) == 2, 99, v) if i == 0 and a[2][0, 0] == 1 else v for i, v in enumerate(ModelChips.program(broken, *a, **k)))      # only the first operation is broken
    rows, own, lent = WM.chain(broken, g, {"layers": []}, {}, steps, x, ref, None)
    assert [r["wrong"] for r in rows] == [1, 0, 0, 0] and rows[0]["first_wrong"] == ["(2,): 99, expected 4"] and (own[2] == x + 2).all() and (rows[0]["came_out"]["operation_000_RELU"] == [2, 3, 99, 5]).all()
