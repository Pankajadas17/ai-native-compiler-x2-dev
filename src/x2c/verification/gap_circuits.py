"""The circuits that agent A2 writes for the eFPGA design (hardware/rtl/x2_engine3.v), and how its answer is checked (x2c flow,
step circuits). compiler/efpga.py says which operations of a model need them. Each entry of GAPS is the job description of ONE
circuit that serves every model: a layer's own numbers are loaded or come in as inputs.

  table8    the 256-byte table: SiLU and every other operation with one input that changes
  matmul8   the design's slot: adds up (a - za) x (b - zb): the matrix product (BATCH_MATMUL) and the MUL of two inputs. Softmax and
            top-k use it, too, to add up and to count (compiler/efpga_programs.py)

There is no reference Verilog for them anywhere in x2c: A2 writes it, code only judges it.
  1. check_bench (verification/rtl): Yosys against the golden function here, many made-up cycles
  2. run_table / run_products: Icarus Verilog, with a REAL operation's numbers, for every possible input (256 bytes / 65,536
     pairs). The result is the circuit's full answer table; the flow computes the operation from it, so that operation's values
     come from the simulated circuit, and are compared with TFLite like all others.
A circuit that passes is built into the bitstream (compiler/hardware_files), which must still fit and reach the clock.
Evidence: RTL simulation here; the bitstream is checked there; NOT silicon.
"""
import functools
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from x2c.compiler import efpga as F

TABLE, MATMUL = "table8", F.SLOT


# ---------------------------------------------------------------- table8: y = table[x], the table is loaded
def golden_table(i):
    cyc, lanes = i["we"].shape
    mem = np.zeros((lanes, 256), dtype=np.int64)
    known = np.zeros((lanes, 256), dtype=bool)
    out, care = np.zeros((cyc, lanes), dtype=np.int64), np.zeros((cyc, lanes), dtype=bool)
    L = np.arange(lanes)
    for t in range(cyc):
        out[t], care[t] = mem[L, i["x"][t]], known[L, i["x"][t]]     # the value before this edge's write
        w = i["we"][t] == 1
        mem[L[w], i["waddr"][t][w]] = i["wdata"][t][w]
        known[L[w], i["waddr"][t][w]] = True
    return {"y": out}, {"y": care}


def stim_table(rng, cycles=48, lanes=96):
    pool = rng.integers(0, 256, (lanes, 6))                          # few addresses per lane, so written ones are read
    pool[:, 0] = rng.choice([0, 127, 128, 255], lanes)
    pick = lambda: np.take_along_axis(pool, rng.integers(0, 6, (lanes, cycles)), axis=1).T        # noqa: E731
    return {"we": (rng.random((cycles, lanes)) < 0.5).astype(np.int64), "waddr": pick(),
            "wdata": rng.integers(0, 256, (cycles, lanes)), "x": pick()}


TABLE_TEXT = (
    "A 256-entry lookup table of bytes that is loaded before use. On each rising edge of clk: y becomes table[x], where x is "
    "an address 0..255 (the value stored BEFORE this edge); and if we is 1, table[waddr] becomes wdata. Both happen on the "
    "same edge; reading and writing the same address on one edge gives the OLD value. There is no reset. The value of y is "
    "not checked for an address that was never written. The chip has small RAM blocks but few flip-flops, so store the table "
    "in one memory array (a reg array of 256 bytes) with one write and one read, not in 2048 separate registers.")
TABLE_TIMING = ("Test protocol, every cycle: the inputs are applied, the clock rises, then y is compared (the inputs still "
                "applied): y is a register, so x of a cycle shows its table value right after that cycle's edge.")


# ---------------------------------------------------------------- matmul8: adds up products, two clocks deep
def golden_products(i):
    cyc, lanes = i["en"].shape
    total, known = np.zeros(lanes, dtype=np.int64), np.zeros(lanes, dtype=bool)
    late = None                                                      # what the edge before took: (en, first, product)
    out, care = np.zeros((cyc, lanes), dtype=np.int64), np.zeros((cyc, lanes), dtype=bool)
    for t in range(cyc):
        if late is not None:
            en, first, p = late
            total = np.where(en, F.wrap32(np.where(first, 0, total) + p), total)
            known = known | (en & first)
        out[t], care[t] = total, known
        late = (i["en"][t] == 1, i["first"][t] == 1, (i["a"][t] - i["za"][t]) * (i["b"][t] - i["zb"][t]))
    return {"sum": out}, {"sum": care}


def stim_products(rng, cycles=64, lanes=96):
    byte = lambda: np.where(rng.random((cycles, lanes)) < 0.4, rng.choice([-128, -127, -1, 0, 1, 126, 127], (cycles, lanes)), rng.integers(-128, 128, (cycles, lanes)))   # noqa: E731
    v = {"a": byte(), "b": byte(), "za": byte()[:1].repeat(cycles, 0), "zb": byte()[:1].repeat(cycles, 0),
         "en": (rng.random((cycles, lanes)) < 0.75).astype(np.int64), "first": (rng.random((cycles, lanes)) < 0.12).astype(np.int64)}
    v["en"][0] = v["first"][0] = 1
    far = slice(0, lanes // 4)                                       # the largest products, all of one sign: the sum needs its high bits
    v["a"][:, far], v["za"][:, far], v["zb"][:, far], v["first"][1:, far] = 127, -128, -128, 0
    v["b"][:, far] = np.where(np.arange(lanes // 4) % 2, 127, v["b"][:, far])
    return v


MATMUL_TEXT = (
    "It adds up products of INT8 numbers, one product per clock: one row times one column of a matrix product. a, b, za, zb are signed "
    "8-bit, sum is signed 32-bit. On a rising edge of clk with en = 1 the circuit takes a, b, za, zb and first, and p = (a - za) * (b - zb), "
    "exactly: each difference is a signed 9-bit number (-255 .. 255), p is a signed 18-bit number. ONE rising edge later, always exactly one, "
    "sum becomes p if the taken first was 1 (a new sum starts), else sum + p (32 bits, it wraps). An edge with en = 0 takes nothing, and one edge "
    "later sum stays as it is. A new product may come on every clock, so the circuit has two stages: the first edge stores p, en and first in "
    "registers; the second edge adds. There is no reset; sum is not checked before the first sum has started. The clock is 14 MHz on a slow "
    "FPGA: the multiplication and the 32-bit addition must be in different stages. The chip has multiplier blocks of 8 x 8 bits.")
MATMUL_TIMING = ("Test protocol, every cycle: the inputs are applied, the clock rises, then sum is compared (the inputs still applied). So the product "
                 "of cycle t is in the sum that is compared in cycle t + 1, not in cycle t.")

GAPS = {                                      # the job descriptions, in the format of verification.rtl's BENCH_OPS
    TABLE: {"kind": "bench", "top": TABLE, "clocked": True, "timing": TABLE_TIMING,
            "inputs": {"clk": (1, False), "we": (1, False), "waddr": (8, False), "wdata": (8, False), "x": (8, False)},
            "outputs": {"y": (8, False)}, "text": TABLE_TEXT, "golden": golden_table, "stimulus": stim_table},
    MATMUL: {"kind": "bench", "top": MATMUL, "clocked": True, "timing": MATMUL_TIMING,
             "inputs": {"clk": (1, False), "en": (1, False), "first": (1, False), **{k: (8, True) for k in ("a", "b", "za", "zb")}},
             "outputs": {"sum": (32, True)}, "text": MATMUL_TEXT, "golden": golden_products, "stimulus": stim_products},
}


# ---------------------------------------------------------------- a real operation of the model
def _icarus(verilog, tb, files, undefined=1 << 20):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        raise RuntimeError("needs Icarus Verilog (iverilog, vvp): the OSS CAD Suite has it")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "dut.v").write_text(verilog, encoding="utf-8")
        (d / "tb.v").write_text(tb, encoding="utf-8")
        for f, words in files.items():
            (d / f).write_text("\n".join(words) + "\n")
        r = subprocess.run(["iverilog", "-g2012", "-s", "tb", "-o", "s.vvp", "tb.v", "dut.v"], cwd=d, capture_output=True, text=True, timeout=120)
        if r.returncode:
            raise RuntimeError("Icarus cannot read the circuit: " + r.stderr.strip()[:300])
        r = subprocess.run(["vvp", "-n", "s.vvp"], cwd=d, capture_output=True, text=True, timeout=600)
    got = re.findall(r"^R ([0-9a-fxzXZ]+)$", r.stdout, re.M)
    return np.array([int(v, 16) if re.fullmatch("[0-9a-f]+", v) else undefined for v in got], dtype=np.int64)   # x/z: never equal


def run_cycles(block, verilog, cycles):
    """Any circuit of GAPS, clock by clock: cycles = {input: values, one per clock}; the output after every rising edge (1 << 40: undefined)."""
    spec = GAPS[block]
    ins, (out, (width, signed)) = {k: v for k, v in spec["inputs"].items() if k != "clk"}, next(iter(spec["outputs"].items()))
    n, pack, rows = len(next(iter(cycles.values()))), sum(w for w, _ in ins.values()), None
    for k, (w, _) in ins.items():
        v = np.asarray(cycles[k], dtype=np.int64) & ((1 << w) - 1)
        rows = v if rows is None else rows << w | v
    regs = " ".join(f"reg {'signed ' if sg else ''}[{w - 1}:0] {k} = 0;" for k, (w, sg) in ins.items())
    tb = (f"module tb; reg clk = 0; {regs} wire {'signed ' if signed else ''}[{width - 1}:0] {out}; reg [{pack - 1}:0] v [0:{n - 1}]; integer i;\n"
          f"  {spec['top']} dut(.clk(clk), {', '.join(f'.{k}({k})' for k in [*ins, out])});\n"
          f"  initial begin $readmemh(\"v.hex\", v);\n    for (i = 0; i < {n}; i = i + 1) begin {{{', '.join(ins)}}} = v[i]; #1 clk = 1; #1 $display(\"R %h\", {out}); clk = 0; end\n"
          "    $finish; end\nendmodule\n")
    y = _icarus(verilog, tb, {"v.hex": [f"{int(r):x}" for r in rows]}, undefined=1 << 40)
    if len(y) != n:
        raise RuntimeError(f"the simulation gave {len(y)} of {n} results")
    return np.where((y < 1 << 40) & (y >> (width - 1) == 1) & signed, y - (1 << width), y)


@functools.lru_cache(maxsize=16)
def run_products(verilog, za, zb, seed=0):
    """The slot's circuit with a layer's zero points: (its product for every pair, [256, 256], index = value + 128; how many of the
    running sums of long rows of extreme and random values are wrong; how many were tried)."""
    A, B = (v.ravel() for v in np.meshgrid(np.arange(-128, 128), np.arange(-128, 128), indexing="ij"))
    r = np.random.default_rng(seed)
    long = r.integers(-128, 128, (2, 4096))
    long[:, :1024] = np.array([[-128 if za > 0 else 127], [-128 if zb > 0 else 127]])                         # as far from zero as it gets
    n = len(A)
    c = {"a": np.r_[A, long[0], 0], "b": np.r_[B, long[1], 0], "za": np.full(n + 4097, za), "zb": np.full(n + 4097, zb),
         "en": np.r_[np.ones(n + 4096, np.int64), 0], "first": np.r_[np.ones(n, np.int64), (np.arange(4096) % 2048 == 0).astype(np.int64), 0]}
    y = run_cycles(MATMUL, verilog, c)
    want = golden_products({k: v[:, None] for k, v in c.items()})[0]["sum"][:, 0]
    return y[1:n + 1].reshape(256, 256), int((y[n + 1:] != want[n + 1:]).sum()), 4096


def run_table(verilog, table):
    """Load the 256 bytes, then read every address: the circuit's answers, index = unsigned byte."""
    tb = (f"module tb; reg clk = 0, we = 0; reg [7:0] waddr = 0, wdata = 0, x = 0; wire [7:0] y; reg [7:0] t [0:255]; integer i;\n"
          f"  {TABLE} dut(.clk(clk), .we(we), .waddr(waddr), .wdata(wdata), .x(x), .y(y));\n"
          "  initial begin $readmemh(\"t.hex\", t);\n"
          "    for (i = 0; i < 256; i = i + 1) begin we = 1; waddr = i; wdata = t[i]; #1 clk = 1; #1 clk = 0; end we = 0;\n"
          "    for (i = 0; i < 256; i = i + 1) begin x = i; #1 clk = 1; #1 $display(\"R %h\", y); clk = 0; end $finish; end\nendmodule\n")
    y = _icarus(verilog, tb, {"t.hex": [f"{int(v) & 0xFF:02x}" for v in table]})
    if len(y) != 256:
        raise RuntimeError(f"the simulation gave {len(y)} of 256 results")
    return np.where(y > 255, y, np.where(y > 127, y - 256, y))


def run_op(block, verilog, g, op, step):
    """The circuit on one real operation (its numbers: a step of compiler/efpga.plan), every possible input. Returns (row,
    function(inputs) -> [output] or None): the operation computed with the circuit's own answers (None also for an operation that has
    more to it than the circuit: softmax, top-k, a table for an index; the simulated chip runs those with the circuit in the design)."""
    row = {"op": int(op.index), "type": op.type, "circuit": block}
    out = g.tensors[op.outputs[0]].shape
    if block == TABLE:
        at = np.arange(256) - 128                                    # the circuit is addressed by the byte itself: 0..127, then -128..-1
        got = [np.roll(run_table(verilog, np.roll(np.asarray(t, dtype=np.int64), -128)), 128) for t in step["tables"]]
        wrong = [(k, int(x)) for k, (y, t) in enumerate(zip(got, step["tables"])) for x in at[y != np.asarray(t, dtype=np.int64)]]
        row.update(numbers={"table_bytes": 256 * len(got), "fixed_input": step["fixed"]}, inputs_tested=256 * len(got), wrong=len(wrong), ok=not wrong)
        if wrong:
            k, x = wrong[0]
            row["why"] = f"{len(wrong)} of {256 * len(got)} inputs wrong, first at x = {x}: expected {int(step['tables'][k][x + 128])}, got {int(got[k][x + 128])}"
            return row, None
        return row, None if step.get("kept") else lambda ins: [F.run({**step, "tables": got}, ins).reshape(out)]
    za, zb = step.get("za", -128), step.get("zb", -128)              # (the programs' zero points)
    P, bad, tried = run_products(verilog, za, zb)
    want = np.subtract.outer(np.arange(-128, 128), za) [:, None] * (np.arange(-128, 128) - zb)[None, :]
    wrong = np.argwhere(P != want)
    row.update(numbers={"za": za, "zb": zb, **{k: step[k] for k in ("M", "e", "zo") if k in step}}, inputs_tested=65536 + tried, wrong=len(wrong) + bad, ok=not len(wrong) and not bad)
    if len(wrong):
        i, j = wrong[0]
        row["why"] = f"{len(wrong)} of 65536 products wrong, first a = {i - 128}, b = {j - 128}: expected {want[i, j]}, got {P[i, j] if P[i, j] < 1 << 40 else 'undefined'}"
        return row, None
    if bad:
        row["why"] = f"every single product is right, but {bad} of {tried} running sums of long rows are wrong"
        return row, None
    if step["does"] != "MAC":
        return row, None

    def compute(ins):
        a, b = (np.asarray(v, dtype=np.int64) + 128 for v in ins[:2])
        if op.type == "MUL":
            total = P[tuple(np.broadcast_arrays(a, b))]
        else:
            a, b = np.swapaxes(a, -1, -2) if step["adj_x"] else a, np.swapaxes(b, -1, -2) if step["adj_y"] else b
            total = sum(P[a[..., :, k, None], b[..., None, k, :]] for k in range(a.shape[-1]))
        return [F.output(F.one_pass(total, step["c"], step["M"], step["e"]), step).reshape(out)]
    return row, compute


def work_list(steps):
    """{circuit: [steps of compiler/efpga.plan that it computes]}."""
    jobs = {}
    for s in steps:
        block = TABLE if s.get("does") == "LUT" else s.get("needs")
        if block:
            jobs.setdefault(block, []).append(s)
    return jobs


def _judge(block, text, g, steps):
    """The circuit on each of the model's real operations: (rows, {op index: function})."""
    rows, use, by_index = [], {}, {op.index: op for op in g.ops}
    for s in steps:
        op = by_index[s["op"]]
        try:
            r, fn = run_op(block, text, g, op, s)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            r, fn = {"op": int(op.index), "ok": False, "why": str(e)[:400]}, None
        rows.append(r)
        if fn:
            use[op.index] = fn
    return rows, use


def stored_unfit(block):
    """Why a stored circuit that is right cannot go into the bitstream, as the design team measured it: slower than the chip's clock, or
    the chip build failed with it. Else None."""
    from x2c.agents import store
    from x2c.agents.circuit_team import CLOCK_MHZ, too_slow
    size = (store.load("a2", f"{block}.json") or {}).get("size") or {}
    if too_slow(size):
        return f"too slow, {size['mhz']} MHz, the chip's clock is {CLOCK_MHZ}"
    return size["error"][:200] if str(size.get("error")).startswith("the chip build") else None


def for_the_slot(rows, folder):
    """The circuit for the design's slot: the one that this run judged right, else a stored one that passes the checker (then this
    model does not need it, but the bitstream stays the same for every model). None: nobody has written it yet, or it is unfit."""
    from x2c.agents import store
    from x2c.verification.rtl import check_bench
    row = next((r for r in rows if r["circuit"] == MATMUL), None)
    if stored_unfit(MATMUL):
        return None
    if row:
        return Path(folder) / f"{MATMUL}.v" if row["ok"] else None
    text = store.load("a2", f"{MATMUL}.v")
    return store.file("a2", f"{MATMUL}.v") if text and check_bench(MATMUL, text)["status"] == "pass" else None


def provide(g, out, models=(), log_path=None, crew=None, improve=False, say=lambda s: None):
    """Every circuit the model still needs: the stored one (agents/store) when it is right for this model, else A2 writes
    it now. models: functions that make a REAL model, tried in turn (none: not written). A circuit counts only when it is
    right for every possible input of the model's own operations. Returns (rows, {op index: function}).
    crew: function(circuit, stored text) -> the design team's agents (agents/circuit_team), used instead of `models` for a missing
    circuit and for a stored one that is unfit for the chip or not right for this model; improve=True: the team works on every stored
    one. A stored circuit is replaced only by a right and better version."""
    from x2c.agents import store
    out, rows, use = Path(out), [], {}
    for block, ops in work_list(F.plan(g)).items():
        row = {"circuit": block, "ops": [s["op"] for s in ops], "source": None, "ok": False, "tries": []}
        rows.append(row)
        best = {}

        def accept(text, source):
            res, fns = _judge(block, text, g, ops)
            good = sum(r["ok"] for r in res)
            if good > best.get("good", 0):
                best.update(text=text, fns=fns, good=good)
                row.update(source=source, on_real_operations=res)
            row["ok"] = row["ok"] or good == len(ops)
            return None if good == len(ops) else f"right on {good} of {len(ops)} operations: " + next(r["why"] for r in res if not r["ok"])

        stored = store.load("a2", f"{block}.v")
        again = crew and (improve or not stored or stored_unfit(block) or not all(r["ok"] for r in _judge(block, stored, g, ops)[0]))
        team = crew(block, stored) if again else None
        if team:
            from x2c.agents import circuit_team as CT
            say(f"     the team works on {block}" + (" (improves the stored circuit)" if stored else ""))
            row["team"] = r = CT.design(block, g, ops, team, Path(log_path) / "team" / block, stored, say=lambda s: say(f"       {s}"))
            text = r.pop("verilog")
            if text:
                kept = bool(stored) and r["best"] == "v0_stored"
                why = accept(text, "the circuit from an earlier run (the team found nothing better)" if kept else f"designed by the team in this run ({r['by']})")
                if row["ok"] and not kept and r["by"] != "stand-in":
                    store.save("a2", f"{block}.v", text)
                    store.save("a2", f"{block}.json", {"by": r["by"], "size": r["judge"]["size"], "inputs_tried": r["judge"]["inputs_tried"],
                                                       "team_cost_usd": r["cost_usd"], "versions_tried": len(r["versions"])})
            else:
                why = "the team made no right version (stopped by " + r["stopped_because"] + ")"
            if why:
                row["why"] = why
        elif stored:
            why = accept(stored, "A2's circuit from an earlier run")
            if why:
                row["why"] = f"the stored circuit is {why}"
        elif not models:
            row["why"] = "not written yet: only A2 with a real model writes it (agents = openrouter)"
        for k, make in enumerate(models):
            if row["ok"]:
                break
            from x2c.agents.rtl_agent import run_rtl_agent
            tag = f"a2_{block}" + (f"_try{k + 1}" if k else "")
            row["tries"].append({"log": f"{tag}.jsonl"})
            try:
                a2 = run_rtl_agent(make(), block, out_dir=Path(log_path) / "a2_passed", max_steps=24, log_path=str(Path(log_path) / f"{tag}.jsonl"),
                                   failed_dir=str(Path(log_path) / "a2_failed"), full_log=True)
            except Exception as e:                                # a model that is down must not stop the flow
                row["why"] = f"A2 stopped: {type(e).__name__}: {str(e)[:300]}"
                row["tries"][-1]["why"] = row["why"]
                continue
            row["tries"][-1].update({n: a2.get(n) for n in ("verified", "model", "cost_usd", "attempts", "draft_tests", "vectors", "last_stage",
                                                            "last_errors", "last_mismatches", "failed_attempt_path", "llm_error")})
            if a2["verified"]:
                text = Path(a2["verilog_path"]).read_text(encoding="utf-8")
                why = accept(text, f"written by A2 in this run ({a2['model'] or 'model unknown'})")
                if row["ok"]:
                    store.save("a2", f"{block}.v", text)
            else:
                why = "refused by the checker: " + ("; ".join(map(str, a2["last_errors"])) or a2["llm_error"] or "nothing submitted")
            if why:
                row["why"] = row["tries"][-1]["why"] = f"A2's circuit is {why}"
        if row["ok"]:
            row.pop("why", None)
            if no := stored_unfit(block):
                row["unfit"] = f"{no}: not in the bitstream"
        if best:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{block}.v").write_text(best["text"], encoding="utf-8")
            use.update(best["fns"])
    return rows, use
