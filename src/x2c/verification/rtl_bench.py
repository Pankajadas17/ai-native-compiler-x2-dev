"""
A2 benchmark designs: bigger, real-world style blocks, including CLOCKED ones (registers, memory), checked by code.
(Review: "small scale: 4 small Verilog blocks".) The 4 fabric operators in rtl_check.OPS stay as they are; these
designs are a separate suite (x2c agent a2 --suite bench) and are not used by the compiler pipeline.

  alu8      8-bit ALU, 8 operations (combinational)
  mac8      signed 8x8 multiply-accumulate into 32 bits, with enable, clear and synchronous reset (clocked)
  fifo4x8   4-deep, 8-bit FIFO with push/pop, empty/full flags and a count (clocked, holds data)

How a design is checked (same stages as rtl_check):
  1. screen     no `include / file / system tasks
  2. structure  Yosys parses it; the top module and ports match exactly; it lowers to gates and rising-edge flops on
                'clk' only (no latches, no other clock, no loops); `check -assert` is clean
  3. function   the gate netlist is simulated cycle by cycle (verification/netsim.py) on many test sequences at once and
                compared with a Python golden model. Flops start at RANDOM values, so a missing reset is caught.
                Clocked designs: each cycle, apply the inputs, the clock rises, then read the outputs (inputs still applied).
Evidence level: Yosys gate netlist simulated in Python vs a Python golden model (NOT nextpnr, NOT silicon).
"""
import re
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from x2c.verification.netsim import LOWER, Netlist, NetlistError
from x2c.verification.rtl_check import BANNED, MAX_VERILOG_CHARS, YOSYS_TIMEOUT_S, _yosys, fix_hints

EVIDENCE_LEVEL = "yosys_gate_netlist_simulated_in_python_vs_python_golden (NOT nextpnr, NOT silicon)"
LANES, CYCLES = 96, 48
MAX_MISMATCHES = 8          # shown to the model: every wrong output at least once, then more examples of each


def _s(v, w):
    """Two's-complement value of a w-bit pattern."""
    v = np.asarray(v, dtype=np.int64) & ((1 << w) - 1)
    return np.where(v >> (w - 1), v - (1 << w), v)


# ------------------------------------------------------------------ alu8 (combinational)
ALU_OPS = ("add", "sub", "and", "or", "xor", "slt", "shl", "sra")


def golden_alu8(i):
    a, b, op = _s(i["a"], 8), _s(i["b"], 8), i["op"]
    sh = i["b"] & 7
    y = np.select([op == 0, op == 1, op == 2, op == 3, op == 4, op == 5, op == 6, op == 7],
                  [a + b, a - b, a & b, a | b, a ^ b, (a < b).astype(np.int64), a << sh, a >> sh])
    return {"y": y & 0xFF}, {"y": np.ones_like(y, dtype=bool)}


def stim_alu8(rng):
    edge = np.array([-128, -127, -1, 0, 1, 2, 7, 8, 63, 64, 126, 127])
    a, b, op = np.meshgrid(edge, edge, np.arange(8), indexing="ij")
    n = 600
    return {"a": np.concatenate([a.ravel(), rng.integers(-128, 128, n)]) & 0xFF,
            "b": np.concatenate([b.ravel(), rng.integers(-128, 128, n)]) & 0xFF,
            "op": np.concatenate([op.ravel(), rng.integers(0, 8, n)])}


# ------------------------------------------------------------------ mac8 (clocked)
def golden_mac8(i):
    cyc, lanes = i["rst"].shape
    acc = np.zeros(lanes, dtype=np.int64)
    out = np.zeros((cyc, lanes), dtype=np.int64)
    for t in range(cyc):
        prod = _s(i["a"][t], 8) * _s(i["b"][t], 8)
        nxt = np.where(i["en"][t] == 1, acc + prod, acc)
        nxt = np.where((i["rst"][t] == 1) | (i["clr"][t] == 1), 0, nxt)
        acc = _s(nxt, 32)
        out[t] = acc & 0xFFFFFFFF
    return {"acc": out}, {"acc": np.ones_like(out, dtype=bool)}


def stim_mac8(rng, cycles=CYCLES, lanes=LANES):
    rst = (rng.random((cycles, lanes)) < 0.03).astype(np.int64)
    rst[0] = 1
    a = rng.integers(-128, 128, (cycles, lanes))
    b = rng.integers(-128, 128, (cycles, lanes))
    a[:, :8], b[:, :8] = -128, -128                           # largest products: the accumulator must be wide
    a[:, 8:12], b[:, 8:12] = -128, 127
    return {"rst": rst, "en": (rng.random((cycles, lanes)) < 0.8).astype(np.int64),
            "clr": (rng.random((cycles, lanes)) < 0.06).astype(np.int64), "a": a & 0xFF, "b": b & 0xFF}


# ------------------------------------------------------------------ fifo4x8 (clocked, stores data)
DEPTH = 4


def golden_fifo4x8(i):
    cyc, lanes = i["rst"].shape
    out = {k: np.zeros((cyc, lanes), dtype=np.int64) for k in ("dout", "empty", "full", "count")}
    care = {k: np.ones((cyc, lanes), dtype=bool) for k in out}
    queues = [[] for _ in range(lanes)]
    for t in range(cyc):
        for l in range(lanes):
            q = queues[l]
            if i["rst"][t, l]:
                q.clear()
            else:
                do_pop = i["pop"][t, l] and len(q) > 0
                do_push = i["push"][t, l] and (len(q) < DEPTH or do_pop)
                if do_pop:
                    q.pop(0)
                if do_push:
                    q.append(int(i["din"][t, l]))
            out["count"][t, l] = len(q)
            out["empty"][t, l] = int(len(q) == 0)
            out["full"][t, l] = int(len(q) == DEPTH)
            out["dout"][t, l] = q[0] if q else 0
            care["dout"][t, l] = bool(q)                       # dout is "don't care" while the FIFO is empty
    return out, care


def stim_fifo4x8(rng, cycles=CYCLES, lanes=LANES):
    rst = (rng.random((cycles, lanes)) < 0.02).astype(np.int64)
    rst[0] = 1
    phase = (np.arange(cycles)[:, None] // 8) % 2              # alternate push-heavy and pop-heavy phases: full and empty
    p_push = np.where(phase == 0, 0.85, 0.25)
    p_pop = np.where(phase == 0, 0.2, 0.8)
    return {"rst": rst, "push": (rng.random((cycles, lanes)) < p_push).astype(np.int64),
            "pop": (rng.random((cycles, lanes)) < p_pop).astype(np.int64), "din": rng.integers(0, 256, (cycles, lanes))}


# ------------------------------------------------------------------ the suite
BENCH_OPS = {
    "alu8": {"top": "alu8", "clocked": False,
             "inputs": {"a": (8, True), "b": (8, True), "op": (3, False)}, "outputs": {"y": (8, True)},
             "text": ("8-bit ALU, combinational. a and b are signed 8-bit. op selects: 0 add (a+b), 1 sub (a-b), 2 and, "
                      "3 or, 4 xor, 5 slt (1 if a < b as signed numbers, else 0), 6 shl (a << b[2:0]), "
                      "7 sra (a >>> b[2:0], arithmetic shift right). Results wrap to 8 bits."),
             "golden": golden_alu8, "stimulus": stim_alu8},
    "mac8": {"top": "mac8", "clocked": True,
             "inputs": {"clk": (1, False), "rst": (1, False), "en": (1, False), "clr": (1, False),
                        "a": (8, True), "b": (8, True)}, "outputs": {"acc": (32, True)},
             "text": ("Signed multiply-accumulate. On each rising edge of clk: if rst or clr, acc becomes 0; otherwise if "
                      "en, acc becomes acc + a*b (a, b signed 8-bit, product 16-bit signed, acc signed 32-bit, wraps); "
                      "otherwise acc keeps its value. rst is synchronous and active high. acc is a register output."),
             "golden": golden_mac8, "stimulus": stim_mac8},
    "fifo4x8": {"top": "fifo4x8", "clocked": True,
                "inputs": {"clk": (1, False), "rst": (1, False), "push": (1, False), "pop": (1, False),
                           "din": (8, False)},
                "outputs": {"dout": (8, False), "empty": (1, False), "full": (1, False), "count": (3, False)},
                "text": ("4-entry FIFO of 8-bit values, first in first out. On each rising edge of clk: if rst "
                         "(synchronous, active high) the FIFO becomes empty. Otherwise a pop happens if pop is 1 and the "
                         "FIFO is not empty, and a push of din happens if push is 1 and the FIFO is not full OR a pop "
                         "happens in the same cycle; both may happen together. Outputs (from the current contents, not "
                         "registered separately): count = number of entries (0-4), empty = (count == 0), "
                         "full = (count == 4), dout = the oldest entry (its value is not checked while empty). It is a "
                         "first-word fall-through (show-ahead) FIFO: dout shows the oldest entry immediately, with no "
                         "read latency, so right after a push into an empty FIFO dout already equals that value."),
                "golden": golden_fifo4x8, "stimulus": stim_fifo4x8},
}


def describe_bench(op):
    s = BENCH_OPS[op]
    ports = [{"name": n, "dir": "input", "width": w, "signed": sg} for n, (w, sg) in s["inputs"].items()]
    ports += [{"name": n, "dir": "output", "width": w, "signed": sg} for n, (w, sg) in s["outputs"].items()]
    return {"op": op, "top_module": s["top"], "behaviour": s["text"], "clocked": s["clocked"], "ports": ports,
            "timing": (TIMING if s["clocked"] else "combinational only: no clock, registers or latches")}


TIMING = ("Registers change only on the rising edge of clk; rst is synchronous and active high; registers start at random "
          "values, so reset everything the outputs depend on. Test protocol, every cycle: the inputs are applied, the "
          "clock rises, then the outputs are compared (that cycle's inputs still applied). So an output that depends "
          "only on registers must already show the effect of this cycle's push/pop/en/clr.")


def _yosys_run(args, cwd):
    return subprocess.run([_yosys(), *args], cwd=cwd, capture_output=True, text=True, timeout=YOSYS_TIMEOUT_S)


def check_bench(op, verilog, seed=0):
    """Returns {status: pass|fail, stage: screen|structure|function, errors: [...], ...}. Never raises on bad Verilog."""
    if op not in BENCH_OPS:
        return {"status": "fail", "stage": "screen", "errors": [f"unknown design '{op}'; known: {sorted(BENCH_OPS)}"]}
    if not isinstance(verilog, str) or not verilog.strip():
        return {"status": "fail", "stage": "screen", "errors": ["verilog must be a non-empty string"]}
    if len(verilog) > MAX_VERILOG_CHARS or BANNED.search(verilog):
        return {"status": "fail", "stage": "screen", "errors": ["verilog rejected: too long or uses include/file/system constructs"]}
    s = BENCH_OPS[op]
    with tempfile.TemporaryDirectory() as d:
        Path(d, "dut.v").write_text(verilog, encoding="utf-8")
        try:
            # check -assert right after proc: later optimisation silently "resolves" a signal with two drivers
            r = _yosys_run(["-p", f"read_verilog -sv dut.v; hierarchy -check -top {s['top']}; proc; check -assert; "
                                  f"{LOWER}; check -assert; write_json net.json"], d)
        except subprocess.TimeoutExpired:
            return {"status": "fail", "stage": "structure", "errors": ["yosys timed out"]}
        if r.returncode != 0:
            errs = [l.strip() for l in (r.stdout + r.stderr).splitlines() if re.search(r"ERROR|Warning: .*(driver|loop)|syntax", l)]
            out = {"status": "fail", "stage": "structure", "errors": (errs or ["yosys failed"])[:6]}
            hints = fix_hints(out["errors"], verilog)
            return {**out, "hints": hints} if hints else out
        net = Path(d, "net.json").read_text()
    import json
    mod = json.loads(net)["modules"].get(s["top"])
    if mod is None:
        return {"status": "fail", "stage": "structure", "errors": [f"top module '{s['top']}' not found"]}
    want = {**{n: ("input", w) for n, (w, _) in s["inputs"].items()}, **{n: ("output", w) for n, (w, _) in s["outputs"].items()}}
    got = {n: (p["direction"], len(p["bits"])) for n, p in mod["ports"].items()}
    if got != want:
        return {"status": "fail", "stage": "structure", "errors": [f"ports must be exactly {want}, got {got}"]}
    try:
        nl = Netlist(net, s["top"])
    except NetlistError as e:
        return {"status": "fail", "stage": "structure", "errors": [str(e)]}
    if not s["clocked"] and nl.flops:
        return {"status": "fail", "stage": "structure", "errors": [f"combinational module expected; found {len(nl.flops)} flip-flops"]}

    rng = np.random.default_rng(seed)
    stim = s["stimulus"](rng)
    if s["clocked"]:
        cycles, lanes = next(iter(stim.values())).shape
        got_out = nl.run(stim, cycles, lanes, init_seed=seed + 1)
    else:
        lanes = len(next(iter(stim.values())))
        got_out = {k: v for k, v in nl.run({k: v[None, :] for k, v in stim.items()}, 1, lanes, clocked=False).items()}
        stim = {k: v[None, :] for k, v in stim.items()}
    want_out, care = s["golden"](stim)
    checked, wrong_per_output, cands = 0, {}, {}
    for name, (w, sg) in s["outputs"].items():
        exp, act, m = want_out[name] & ((1 << w) - 1), got_out[name], care[name]
        checked += int(m.sum())
        diff = (exp != act) & m
        if diff.any():
            wrong_per_output[name] = int(diff.sum())
            conv = (lambda v, w=w: int(_s(v, w))) if sg else int
            cands[name] = [(name, int(t), int(l), conv(exp[t, l]), conv(act[t, l]))
                           for t, l in list(zip(*np.nonzero(diff)))[:MAX_MISMATCHES]]
    bad = []
    while len(bad) < MAX_MISMATCHES and any(cands.values()):   # round robin: every wrong output shown, then more of each
        for name in list(cands):
            if cands[name] and len(bad) < MAX_MISMATCHES:
                name, t, l, e, g = cands[name].pop(0)
                row = {"cycle": t, "output": name, "expected": e, "got": g,
                       "inputs_this_cycle": {k: int(v[t, l]) for k, v in stim.items() if k != "clk"}}
                if s["clocked"] and t:
                    row["earlier_cycles"] = [{"cycle": u, **{k: int(v[u, l]) for k, v in stim.items() if k != "clk"}}
                                             for u in range(max(0, t - 3), t)]
                bad.append(row)
    n_wrong = int(sum(((want_out[n] & ((1 << w) - 1)) != got_out[n])[care[n]].sum() for n, (w, _) in s["outputs"].items()))
    if n_wrong:
        out = {"status": "fail", "stage": "function",
               "errors": [f"{n_wrong}/{checked} checked output values differ from the golden model"],
               "wrong_per_output": wrong_per_output, "mismatches": bad, "evidence_level": EVIDENCE_LEVEL}
        if s["clocked"]:
            out["how_to_read"] = ("cycle = test cycle (0 = first); inputs_this_cycle were applied, then the clock rose, "
                                  "then the output was read; earlier_cycles = the inputs of up to 3 cycles before it in "
                                  "the same test sequence; wrong_per_output = how many values of each output are wrong")
        return out
    return {"status": "pass", "stage": "function", "errors": [], "vectors": checked,
            "flip_flops": len(nl.flops), "gates": len(nl.gates), "evidence_level": EVIDENCE_LEVEL}


# Reference solutions: used ONLY by the mock stand-in and by tests (never shown to a real model).
REFERENCE_BENCH = {
    "alu8": """module alu8(input signed [7:0] a, input signed [7:0] b, input [2:0] op, output reg signed [7:0] y);
  always @(*) begin
    case (op)
      3'd0: y = a + b;
      3'd1: y = a - b;
      3'd2: y = a & b;
      3'd3: y = a | b;
      3'd4: y = a ^ b;
      3'd5: y = (a < b) ? 8'sd1 : 8'sd0;
      3'd6: y = a << b[2:0];
      default: y = a >>> b[2:0];
    endcase
  end
endmodule
""",
    "mac8": """module mac8(input clk, input rst, input en, input clr, input signed [7:0] a, input signed [7:0] b,
            output reg signed [31:0] acc);
  always @(posedge clk) begin
    if (rst || clr) acc <= 32'sd0;
    else if (en) acc <= acc + a * b;
  end
endmodule
""",
    "fifo4x8": """module fifo4x8(input clk, input rst, input push, input pop, input [7:0] din,
               output [7:0] dout, output empty, output full, output [2:0] count);
  reg [7:0] mem [0:3];
  reg [1:0] rd, wr;
  reg [2:0] n;
  wire do_pop = pop && (n != 3'd0);
  wire do_push = push && ((n != 3'd4) || do_pop);
  always @(posedge clk) begin
    if (rst) begin
      rd <= 2'd0; wr <= 2'd0; n <= 3'd0;
    end else begin
      if (do_push) begin mem[wr] <= din; wr <= wr + 2'd1; end
      if (do_pop) rd <= rd + 2'd1;
      n <= n + (do_push ? 3'd1 : 3'd0) - (do_pop ? 3'd1 : 3'd0);
    end
  end
  assign dout = mem[rd];
  assign count = n;
  assign empty = (n == 3'd0);
  assign full = (n == 3'd4);
endmodule
""",
}
