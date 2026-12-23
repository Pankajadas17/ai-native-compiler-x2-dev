"""How data moves through a circuit A2 wrote: the simulation shown value by value (x2c flow, step circuits).

For each operation of the model, real values of this run (the operation's own inputs) are sent through the circuit in
Icarus Verilog. Two files per operation, in flow/circuits/dataflow/:
  <circuit>_op<N>.md    readable: the settings, then one line per value: time, what goes in, what comes out, TFLite's answer
  <circuit>_op<N>.vcd   the waveform of every signal, the inner ones too (open with GTKWave or https://app.surfer-project.org)
DATA_FLOW.md puts them together. A circuit the checks refused is shown too, marked REFUSED: where its data goes wrong.
This is to look at; the judging is done in gap_circuits (every possible input). RTL simulation, NOT the chip.
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from x2c.verification import gap_circuits as G

SHOW = 24                                     # real values shown per operation
STEP = 10                                     # ns between two values (the simulation's own clock, not the chip's speed)


def _run(verilog, tb, vcd, files=None):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        raise RuntimeError("needs Icarus Verilog (iverilog, vvp)")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        (d / "dut.v").write_text(verilog, encoding="utf-8")
        (d / "tb.v").write_text("`timescale 1ns/1ns\n" + tb, encoding="utf-8")
        for f, text in (files or {}).items():
            (d / f).write_text(text)
        r = subprocess.run(["iverilog", "-g2012", "-s", "tb", "-o", "s.vvp", "tb.v", "dut.v"], cwd=d, capture_output=True, text=True, timeout=120)
        if r.returncode:
            raise RuntimeError("Icarus cannot read the circuit: " + r.stderr.strip()[:300])
        r = subprocess.run(["vvp", "-n", "s.vvp"], cwd=d, capture_output=True, text=True, timeout=120)
        if (d / "w.vcd").is_file():
            shutil.copy2(d / "w.vcd", vcd)
    return [(int(t), None if re.search("[xz]", v, re.I) else int(v)) for t, v in re.findall(r"^V (\d+) (-?\w+)$", r.stdout, re.M)]


def _pick(g, op, get):
    """Up to SHOW real values of the operation, half spread over the tensor, half with different answers: ([input arrays], TFLite's outputs, positions)."""
    ref = np.asarray(get(op.outputs[0]))
    ins = [(g.data(i).reshape(g.tensors[i].shape) if g.tensors[i].constant else np.asarray(get(i))) for i in op.inputs[:2 if op.type == "MUL" else 1]]
    ins = [np.broadcast_to(v, ref.shape).ravel() for v in ins]
    spread = np.linspace(0, ref.size - 1, min(SHOW // 2, ref.size)).astype(int)
    _, first = np.unique(ref, return_index=True)                # and places with different answers, smallest to largest
    varied = first[np.linspace(0, len(first) - 1, min(SHOW // 2, len(first))).astype(int)]
    at = np.unique(np.r_[spread, varied])
    return [v[at].astype(int) for v in ins], ref.ravel()[at].astype(int), [tuple(int(k) for k in np.unravel_index(i, ref.shape)) for i in at]


def _real(g, t, v):
    s, z = float(np.ravel(g.tensors[t].scale)[0]), int(np.ravel(g.tensors[t].zero_point)[0])
    return f"{(v - z) * s:.4g}"


def trace(block, verilog, g, op, get, folder, refused=None):
    """Simulate one operation on real values and write its .md and .vcd. Returns a row for DATA_FLOW.md."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{block}_op{op.index}" + ("_REFUSED" if refused else "")
    ins, ref, pos = _pick(g, op, get)
    n = len(ref)
    if block == G.MUL:
        p = G.mul_numbers(g, op)
        lit = lambda w, v: f"{w}'h{v & ((1 << w) - 1):x}"                                          # noqa: E731
        width = G.GAPS[block]["inputs"]
        ports = ", ".join(f".{k}({lit(width[k], p[k])})" for k in ("za", "zb", "zo", "m", "rs", "lo", "hi"))
        feed = "\n".join(f"    a = {int(a)}; b = {int(b)}; #{STEP - 1} $display(\"V %0d %0d\", $time, y); #1;" for a, b in zip(*ins))
        got = _run(verilog, f"module tb; reg signed [7:0] a, b; wire signed [7:0] y;\n  {block} dut(.a(a), .b(b), .y(y), {ports});\n"
                   f"  initial begin $dumpfile(\"w.vcd\"); $dumpvars(0, tb);\n{feed}\n    $finish; end\nendmodule\n", folder / f"{stem}.vcd")
        settings = ["The layer's settings stay on their ports the whole time:", "",
                    "| Port | Value | Meaning |", "|---|---:|---|",
                    f"| za, zb | {p['za']}, {p['zb']} | the stored numbers that mean 0 in a and in b |",
                    f"| m, rs | {p['m']}, {p['rs']} | the scale: multiply by m, then divide by 2^{31 + p['rs']} (= {p['m'] / 2 ** (31 + p['rs']):.6g}) |",
                    f"| zo | {p['zo']} | the stored number that means 0 in y |", f"| lo, hi | {p['lo']}, {p['hi']} | y is limited to this range |"]
        how = "no clock: a and b go in together, and y follows from them directly"
        picture = f"a ---> [ a - za ] --\\\n                      [ x ] --> [ * m, / 2^{31 + p['rs']}, round ] --> [ + zo, limit ] ---> y\nb ---> [ b - zb ] --/"
        head, start = "| a (in) | b (in) |", 0
        inside = lambda i: f"({ins[0][i] - p['za']}) x ({ins[1][i] - p['zb']}) = {(ins[0][i] - p['za']) * (ins[1][i] - p['zb'])}"   # noqa: E731
        cells = lambda i: f"| {ins[0][i]} | {ins[1][i]} |"                                          # noqa: E731
        shown = "expected inside: (a - za) x (b - zb)"
    else:
        table = G.table_numbers(g, op).astype(int)
        feed = "\n".join(f"    x = {int(v) & 255}; #{STEP // 2} clk = 1; #{STEP // 2 - 1} $display(\"V %0d %0d\", $time, y); #1 clk = 0;" for v in ins[0])
        got = _run(verilog, "module tb; reg clk = 0, we = 0; reg [7:0] waddr = 0, wdata = 0, x = 0; wire signed [7:0] y; reg [7:0] t [0:255]; integer i;\n"
                   f"  {block} dut(.clk(clk), .we(we), .waddr(waddr), .wdata(wdata), .x(x), .y(y));\n"
                   "  initial begin $dumpfile(\"w.vcd\"); $dumpvars(0, tb); $readmemh(\"t.hex\", t);\n"
                   f"    for (i = 0; i < 256; i = i + 1) begin we = 1; waddr = i; wdata = t[i]; #{STEP // 2} clk = 1; #{STEP // 2} clk = 0; end we = 0;\n"
                   f"{feed}\n    $finish; end\nendmodule\n", folder / f"{stem}.vcd", {"t.hex": "\n".join(f"{v & 255:02x}" for v in table) + "\n"})
        settings = [f"**Phase 1, load (0 to {256 * STEP} ns):** the layer's 256 answers go in, one per clock tick (we = 1). First and last:", "",
                    "| Time | waddr (in) | wdata (in) |", "|---:|---:|---:|",
                    *[f"| {i * STEP + STEP // 2} ns | {i} | {table[i]} |" for i in (0, 1, 2, 253, 254, 255)], "",
                    f"**Phase 2, use (from {256 * STEP} ns):** we = 0; each value goes in as an address, its answer comes out after the next clock tick:"]
        how = "on the clock: x goes in, and y comes out at the next clock tick"
        picture = "load:  waddr, wdata ---> [ 256-byte memory ]\nuse:   x --------------> [ 256-byte memory ] --clock--> y"
        head = "| value (in) | x = address |"
        inside = lambda i: f"memory[{int(ins[0][i]) & 255}]"                                       # noqa: E731
        cells = lambda i: f"| {ins[0][i]} | {int(ins[0][i]) & 255} |"                               # noqa: E731
        shown = "expected inside"
    right = sum(y == r for (_, y), r in zip(got, ref))
    rows = [f"| {t} ns | {pos[i]} {cells(i)} {inside(i)} | {'undefined' if y is None else y} | {ref[i]} | {'yes' if y == ref[i] else '**NO**'} "
            f"| {'-' if y is None else _real(g, op.outputs[0], y)} |" for i, (t, y) in enumerate(got)]
    L = [f"# {block} on operation {op.index} ({op.type})" + (" - REFUSED circuit" if refused else ""), ""]
    if refused:
        L += [f"The checks refused this circuit ({refused}). It is NOT used; this shows where its data goes wrong.", ""]
    L += [f"{n} real values of this run, picked from the operation's {int(np.prod(g.tensors[op.outputs[0]].shape)):,}. {right} of {n} right. How it works: {how}.",
          "", "```text", picture, "```", "", *settings, "",
          f"| Time | Position {head} {shown} | y (out) | TFLite | Same? | y as a real number |", "|---:|---|---:|---:|---|---:|---:|---|---:|", *rows, "",
          f"Every signal over time, the inner ones too: `{stem}.vcd`"]
    (folder / f"{stem}.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"circuit": block, "op": int(op.index), "type": op.type, "file": f"{stem}.md", "wave": f"{stem}.vcd", "values": n, "right": int(right),
            "refused": bool(refused)}


def write(rows, g, get, out):
    """Every circuit of gap_circuits.provide: each operation it runs, or the refused attempt on its first operation."""
    folder, done, by_index = Path(out) / "dataflow", [], {op.index: op for op in g.ops}
    for r in rows:
        v = Path(out) / f"{r['circuit']}.v"
        if r["source"] and v.is_file():
            todo = [(v, by_index[i], None) for i in r["ops"]]
        else:
            todo = [(Path(x["failed_attempt_path"]), by_index[r["ops"][0]], x.get("why") or "refused") for x in r["tries"] if x.get("failed_attempt_path")][-1:]
        for path, op, refused in todo:
            try:
                done.append(trace(r["circuit"], path.read_text(encoding="utf-8"), g, op, get, folder, refused))
            except Exception as e:                            # a picture must never stop the run
                done.append({"circuit": r["circuit"], "op": int(op.index), "type": op.type, "error": f"{type(e).__name__}: {str(e)[:300]}"})
    if done:
        folder.mkdir(parents=True, exist_ok=True)
        L = ["# How data moves through A2's circuits", "",
             "Real values of this run go into each circuit in simulation. Open a file to see every value: when it goes in, what comes out, TFLite's answer.", "",
             "| Circuit | Operation | Values shown | Right | Readable | Waveform |", "|---|---|---:|---:|---|---|"]
        for d in done:
            L.append(f"| {d['circuit']} | {d['op']} {d['type']} | " + (f"- | - | not simulated: {d['error']} | - |" if "error" in d else
                     f"{d['values']} | {d['right']} | [{d['file']}]({d['file']}){' (REFUSED, not used)' if d['refused'] else ''} | `{d['wave']}` |").replace("\n", " "))
        L += ["", "Waveforms (.vcd): open with GTKWave, or drop the file on https://app.surfer-project.org",
              "The times are the simulation's own clock (10 ns per value), not the chip's speed. RTL simulation, not the chip."]
        (folder / "DATA_FLOW.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return done
