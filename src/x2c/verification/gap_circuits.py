"""The circuits a model still needs: what A2 is asked to write, and how its answer is checked (x2c flow, step circuits).

x2c coverage finds the INT8 operations on the host that an eFPGA circuit could compute. Each entry of GAPS is the job description of ONE circuit
that serves every such operation of every model: the layer's own numbers are inputs (mul8_rescale) or loaded (table8).
There is no reference Verilog for them anywhere in x2c: A2 writes it, code only judges it.

  1. check_rtl / check_bench (verification/rtl): Yosys against the golden function here, many made-up layers
  2. run_mul / run_table: Icarus Verilog, with a REAL operation's numbers, for every possible input (65,536 pairs / 256).
     The result is the circuit's full answer table; the flow computes the operation from it, so that operation's values
     come from the simulated circuit, and are compared with TFLite like all others.
Evidence: RTL simulation; NOT a chip build (pins, timing, room beside the engine), NOT silicon.
What they are for: they show that A2 can write a circuit nobody has written, judged on every input. They do not make a
model faster on this chip: the inputs are on the host, and moving them costs more than computing there (docs/guide.md).
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

MUL, TABLE = "mul8_rescale", "table8"


# ---------------------------------------------------------------- mul8_rescale: TFLite's INT8 MUL
def golden_mul(v):
    """TFLite's integer arithmetic, the same helpers as x2c's kernel. za..hi may differ per element."""
    from x2c.verification.tflite import _rounding_divide_by_pot, _srdhm
    v = {k: np.asarray(x, dtype=np.int64) for k, x in v.items()}
    prod = (v["a"] - v["za"]) * (v["b"] - v["zb"])
    return np.clip(v["zo"] + _rounding_divide_by_pot(_srdhm(prod, v["m"]), v["rs"]), v["lo"], v["hi"])


def mul_vectors(seed=0, n=700):
    """Made-up layers: corners, random numbers, and small shifts with small products, where the two roundings decide."""
    r = np.random.default_rng(seed + 11)
    i8 = lambda k: r.integers(-128, 128, k)                                                      # noqa: E731
    v = {"a": i8(n), "b": i8(n), "za": i8(n), "zb": i8(n), "zo": i8(n), "m": r.integers(1 << 30, 1 << 31, n),
         "rs": r.integers(0, 13, n), "lo": np.full(n, -128), "hi": np.full(n, 127)}
    e = n // 4
    for k in ("a", "b", "za", "zb"):
        v[k][:e] = r.choice([-128, -127, -1, 0, 1, 126, 127], e)
    v["m"][:e] = r.choice([1 << 30, (1 << 30) + 1, (1 << 31) - 1], e)
    v["rs"][e:2 * e] = r.integers(6, 32, e)
    t = slice(2 * e, 3 * e)                                          # exact halves: a multiplier of one half, and ties of rs
    v["m"][t], v["rs"][t], v["zo"][t] = 1 << 30, r.integers(0, 6, e), r.integers(-20, 21, e)
    v["za"][t], v["zb"][t] = r.integers(-4, 5, e), r.integers(-4, 5, e)
    v["a"][t], v["b"][t] = r.integers(-14, 15, e), r.integers(-14, 15, e)
    u = slice(3 * e, 3 * e + e // 3)                                 # an activation's range instead of -128..127
    v["lo"][u], v["hi"][u] = r.integers(-128, 0, e // 3), r.integers(0, 128, e // 3)
    return {k: np.asarray(x, dtype=np.int64) for k, x in v.items()}


MUL_TEXT = (
    "The INT8 multiply of TensorFlow Lite. All ports are signed 8-bit except m (unsigned 31-bit, 2^30 <= m < 2^31) and rs "
    "(unsigned 5-bit). Exact integers, in this order: "
    "(1) p = (a - za) * (b - zb), a signed 18-bit product. "
    "(2) n = p*m + 2^30 if p*m >= 0, else p*m + 1 - 2^30. "
    "(3) h = n / 2^31 rounded TOWARD ZERO (as C integer division does, not an arithmetic shift, which rounds down). "
    "(4) q = floor(h / 2^rs), plus 1 if the remainder (h modulo 2^rs, always 0 .. 2^rs - 1) is greater than "
    "floor((2^rs - 1) / 2) + (1 if h < 0 else 0). For rs = 0, q = h. "
    "(5) y = zo + q, limited to lo at the bottom and hi at the top. "
    "a, b are the data; za, zb, zo, m, rs, lo, hi are one layer's numbers and stay constant while the layer runs.")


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

_I8 = ("a", "b", "za", "zb", "zo", "lo", "hi")
GAPS = {                                      # the job descriptions, in the format of verification.rtl's OPS / BENCH_OPS
    MUL: {"kind": "fabric", "top": MUL, "inputs": {**{k: 8 for k in _I8}, "m": 31, "rs": 5}, "output": ("y", 8),
          "unsigned": ("m", "rs"), "text": MUL_TEXT, "golden": golden_mul, "vectors": mul_vectors},
    TABLE: {"kind": "bench", "top": TABLE, "clocked": True, "timing": TABLE_TIMING,
            "inputs": {"clk": (1, False), "we": (1, False), "waddr": (8, False), "wdata": (8, False), "x": (8, False)},
            "outputs": {"y": (8, False)}, "text": TABLE_TEXT, "golden": golden_table, "stimulus": stim_table},
}


# ---------------------------------------------------------------- a real operation of the model
def mul_numbers(g, op):
    """One INT8 MUL's numbers for the circuit, or a string: why the circuit cannot take it."""
    from x2c.verification import tflite as T
    o = op.outputs[0]
    (sa, za), (sb, zb), (so, zo) = T._q(g, op.inputs[0]), T._q(g, op.inputs[1]), T._q(g, o)
    m, s = T.quantize_multiplier(np.float64(sa) * np.float64(sb) / np.float64(so))
    lo, hi = T._act_range(g, o, op.options.get("activation"))
    if not -31 <= s <= 0 or not 1 << 30 <= m < 1 << 31:
        return f"its scale factor (multiplier {m}, shift {s}) is outside the circuit's range"
    return {"za": int(za), "zb": int(zb), "zo": int(zo), "m": int(m), "rs": -int(s), "lo": int(lo), "hi": int(hi)}


def table_numbers(g, op):
    """The 256 output bytes of a one-input INT8 operation, from x2c's exact kernel: entry [x as unsigned byte]."""
    from x2c.verification import tflite as T
    shape = g.tensors[op.inputs[0]].shape
    n = int(np.prod(shape)) or 1
    vals, out = np.arange(-128, 128), []
    for i in range(0, 256, n):
        part = np.resize(vals[i:i + n], n).astype(np.int8).reshape(shape)
        out.append(np.asarray(T.execute(g, op, [part])[0]).ravel()[:min(n, 256 - i)])
    t = np.concatenate(out).astype(np.int8)
    return np.roll(t, -128)                                          # index 0..255 = bytes 0..127, then -128..-1


def _icarus(verilog, tb, files):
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
    return np.array([int(v, 16) if re.fullmatch("[0-9a-f]+", v) else 1 << 20 for v in got], dtype=np.int64)   # x/z: never equal


def run_mul(verilog, p):
    """The circuit's answer for every (a, b) with this layer's numbers: int array [256, 256], index = value + 128."""
    lit = lambda w, v: f"{w}'h{v & ((1 << w) - 1):x}"                                             # noqa: E731
    ports = ", ".join(f".{k}({lit(GAPS[MUL]['inputs'][k], p[k])})" for k in ("za", "zb", "zo", "m", "rs", "lo", "hi"))
    tb = (f"module tb; reg signed [7:0] a, b; wire signed [7:0] y; integer i, j;\n  {MUL} dut(.a(a), .b(b), .y(y), {ports});\n"
          "  initial begin for (i = -128; i < 128; i = i + 1) for (j = -128; j < 128; j = j + 1) begin\n"
          "    a = i; b = j; #1; $display(\"R %h\", y); end $finish; end\nendmodule\n")
    y = _icarus(verilog, tb, {})
    if len(y) != 65536:
        raise RuntimeError(f"the simulation gave {len(y)} of 65536 results")
    return np.where(y > 255, y, np.where(y > 127, y - 256, y)).reshape(256, 256)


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


def run_op(block, verilog, g, op):
    """The circuit on one real operation, every possible input. Returns (row, function(inputs) -> [output] or None)."""
    row = {"op": int(op.index), "type": op.type, "circuit": block}
    out = g.tensors[op.outputs[0]].shape
    if block == MUL:
        p = mul_numbers(g, op)
        if isinstance(p, str):
            return {**row, "ok": False, "why": p}, None
        A, B = np.meshgrid(np.arange(-128, 128), np.arange(-128, 128), indexing="ij")
        want, got = golden_mul({"a": A, "b": B, **p}), run_mul(verilog, p)
        fn = lambda ins: [got[np.asarray(ins[0], np.int64) + 128, np.asarray(ins[1], np.int64) + 128].astype(np.int8).reshape(out)]  # noqa: E731
    else:
        want = table_numbers(g, op).astype(np.int64)
        got = run_table(verilog, want)
        fn = lambda ins: [got[np.asarray(ins[0], np.int64) & 0xFF].astype(np.int8).reshape(out)]                                     # noqa: E731
        p = {"table_bytes": 256}
    bad = int((want != got).sum())
    row.update(numbers=p, inputs_tested=int(want.size), wrong=bad, ok=bad == 0)
    if bad:
        at = tuple(int(v[0]) for v in np.nonzero(want != got))
        row["why"] = f"{bad} of {want.size} inputs wrong, first at index {at}: expected {int(want[at])}, got {int(got[at])}"
    return row, (fn if bad == 0 else None)


def work_list(g):
    """{circuit: [ops of the model it could compute]}, from x2c coverage, for the circuits described in GAPS."""
    from x2c.commands.coverage import analyse
    by_index, jobs = {op.index: op for op in g.ops}, {}
    for r in analyse(g)["rows"]:
        if r["could"] in GAPS and not cannot_judge(r["could"], g, by_index[r["op"]]):
            jobs.setdefault(r["could"], []).append(by_index[r["op"]])
    return jobs


def cannot_judge(block, g, op):
    """Why code cannot say what the right answers of this operation are (then it is no work for A2: it stays in software
    and no model is paid for it), or None."""
    try:
        n = mul_numbers(g, op) if block == MUL else table_numbers(g, op)
    except (NotImplementedError, KeyError, ValueError, IndexError) as e:
        return str(e) or type(e).__name__
    return n if isinstance(n, str) else None


def _judge(block, text, g, ops):
    """The circuit on each of the model's real operations: (rows, {op index: function})."""
    rows, use = [], {}
    for op in ops:
        try:
            r, fn = run_op(block, text, g, op)
        except (RuntimeError, subprocess.TimeoutExpired) as e:
            r, fn = {"op": int(op.index), "ok": False, "why": str(e)[:400]}, None
        rows.append(r)
        if fn:
            use[op.index] = fn
    return rows, use


def not_described(g):
    """{circuit: ops} the model could use but that have no job description here (they run in software)."""
    from x2c.commands.coverage import analyse
    from x2c.verification.rtl import OPS
    return {b["block"]: b["ops"] for b in analyse(g)["blocks"] if b["block"] not in GAPS and b["block"] not in OPS}


def provide(g, out, models=(), log_path=None, crew=None, improve=False, say=lambda s: None):
    """Every circuit the model still needs: the stored one (agents/store) when it is right for this model, else A2 writes
    it now. models: functions that make a REAL model, tried in turn (none: not written). A circuit counts only when it is
    right for every possible input of the model's own operations. Returns (rows, {op index: function}).
    crew: function(circuit, stored text) -> the design team's agents (agents/circuit_team), used instead of `models` for a missing
    circuit; improve=True: the team also works on a stored one, which is replaced only by a right and smaller version."""
    from x2c.agents import store
    out, rows, use = Path(out), [], {}
    for block, ops in work_list(g).items():
        row = {"circuit": block, "ops": [int(o.index) for o in ops], "source": None, "ok": False, "tries": []}
        rows.append(row)
        best = {}

        def accept(text, source):
            res, fns = _judge(block, text, g, ops)
            good = sum(r["ok"] for r in res)
            if good and good > len(best.get("fns", {})):
                best.update(text=text, fns=fns)
                row.update(source=source, on_real_operations=res)
            row["ok"] = row["ok"] or good == len(ops)
            return None if good == len(ops) else f"right on {good} of {len(ops)} operations: " + next(r["why"] for r in res if not r["ok"])

        stored = store.load("a2", f"{block}.v")
        team = crew(block, stored) if crew and (improve or not stored) else None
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
        if best:
            out.mkdir(parents=True, exist_ok=True)
            (out / f"{block}.v").write_text(best["text"], encoding="utf-8")
            use.update(best["fns"])
    return rows, use
