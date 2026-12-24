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
        head = "| a (in) | b (in) |"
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


# ---- the chip simulation: host <-> engine (the eFPGA's Verilog) <-> crossbars ------------------------------------

MODES = {0: "RESET", 1: "READ", 2: "COMPUTE", 3: "SET"}


def listener(engine):
    """A Verilog module that only watches the replay testbench's wires (it drives nothing). One line per event in +TRACE:
    H host command, C clear, X command taken by a crossbar, Y result from a crossbar, R sum read by the host; and from
    x2c_wishbone (fabric_sim): W word written into a crossbar through its Wishbone port, with the crossbar's answer. +WAVE:
    the waveform of the first input position (from its CLEAR to its last READ)."""
    tb = "x2_engine2_replay_tb"
    macro = [f"{tb}.dut.reram_{b}" if engine == "fabric" else f"{tb}.dut.x2_{b}.macro" for b in (0, 1)]
    L = ["`timescale 1ns/1ps", "// written by x2c (verification/dataflow.py): watches, never drives", "module x2c_listener;",
         "  reg [8*256-1:0] tn, wn; integer f = 0, wave = 0; reg [11:0] lo = 0;",
         '  initial begin if ($value$plusargs("TRACE=%s", tn)) f = $fopen(tn, "w"); if ($value$plusargs("WAVE=%s", wn)) wave = 1; end',
         f"  always @(posedge {tb}.clk) if (f != 0 && !{tb}.rst) begin",
         f"    if ({tb}.cmd_strobe && !{tb}.cmd_hi) lo = {tb}.cmd_data;",
         f'    if ({tb}.cmd_strobe && {tb}.cmd_hi) $fdisplay(f, "H %0d %0d %0d", {tb}.cycles, {tb}.cmd_data[11], {{{tb}.cmd_data[9:0], lo}});',
         f'    if ({tb}.acc_clear) begin $fdisplay(f, "C %0d %0d", {tb}.cycles, {tb}.acc_sel[3]);',
         f"      if (wave == 1) begin wave = 2; $dumpfile(wn); $dumpvars(1, {tb}); $dumpvars(1, {macro[0]}); $dumpvars(1, {macro[1]}); end end",
         "  end",
         f'  always @({tb}.reads) if (f != 0 && {tb}.reads > 0) begin $fdisplay(f, "R %0d %0d %0d", {tb}.cycles, {tb}.acc_sel, $signed({tb}.val));',
         f"    if (wave == 2 && {tb}.reads == 2) begin wave = 3; #400 $dumpoff; end end"]
    for b, m in enumerate(macro):             # the crossbar side is stable at the falling edge: what the next rising edge takes
        L += [f"  always @(negedge {tb}.clk) if (f != 0 && !{tb}.rst) begin",
              f"    if ({m}.i_cmd_valid === 1'b1 && {m}.o_cmd_ready === 1'b1) $fdisplay(f, \"X %0d {b} %0d %0d %0d %0d %0d\", {tb}.cycles, {m}.i_mode, "
              f"{m}.i_row_index, {m}.i_col_index, {m}.i_pwm_data, {m}.i_compute_last);",
              f"    if ({m}.o_result_valid === 1'b1 && {m}.i_result_ready === 1'b1) $fdisplay(f, \"Y %0d {b} %0d\", {tb}.cycles, {m}.o_result_data);",
              "  end"]
    return "\n".join([*L, "endmodule"]) + "\n"


def chip_page(trace_file, wave, words, want, pm, on, folder):
    """CHIP_DATA_FLOW.md (the first position step by step, then every job), events.csv (every event), first_position.vcd."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ev = [(x[0], *map(int, x[1:])) for x in (l.split() for l in Path(trace_file).read_text().splitlines()) if x]
    if not ev:
        raise RuntimeError("the simulation recorded nothing")
    csv, runs, writes, cur = ["clock,from,to,what,crossbar,row,column,value"], [], [], {}
    pending = back = back_ok = 0
    from x2c.compiler.hardware_files import SETTINGS, WEIGHTS
    middle = sum((v & 0xFFFF) + (v >> 16) for v in SETTINGS[:2]) // 4 + 0xFF     # between the levels of a written 1 and a written 0
    settings = {0: 0, 1: 0}
    for e in ev:
        k, t, b = e[0], e[1], e[2]
        if k == "W" and settings[b] < 3:                         # a crossbar's first 3 words
            settings[b] += 1
            csv.append(f"{t},host (Wishbone),crossbar,settings word {settings[b]},{b},,,{e[3]:08X}")
        elif k == "W":
            w, ans = e[3], e[4]
            mode, row, col, count = w >> 30, w >> 25 & 31, w >> 20 & 31, ans & 0x3FFF
            back += 1
            back_ok += (ans >> 19, ans >> 14 & 31) == (mode, col) and (count > middle) == (mode == 3)
            csv += [f"{t},host (Wishbone),crossbar,{MODES[mode]},{b},{row},{col},{int(mode == 3)}", f"{t},crossbar,host (Wishbone),reads the cell back,{b},{row},{col},{count}"]
            writes.append((t, b, w, row, col, count))
            pending += 1
        elif k == "H":
            w = e[3]
            mode, row, col, pwm = w & 3, w >> 2 & 31, w >> 7 & 31, w >> 12 & 255
            csv.append(f"{t},host,engine,{MODES[mode]},{b},{row},{'' if mode == 2 else col},{pwm if mode == 2 else int(mode == 3)}")
            if mode == 2 and b in cur:
                cur[b]["host"].append((t, row, pwm))
            elif mode != 2:
                pending += 1
        elif k == "C":
            cur[b] = {"bank": b, "clear": t, "host": [], "beats": [], "cols": [], "reads": [], "writes": pending}
            runs.append(cur[b])
            pending = 0
            csv.append(f"{t},host,engine,CLEAR,{b},,,")
        elif k == "X":
            _, _, _, mode, row, col, pwm, last = e
            csv.append(f"{t},engine,crossbar,{MODES[mode]},{b},{row},{'' if mode == 2 else col},{pwm if mode == 2 else int(mode == 3)}")
            if mode == 2 and b in cur:
                cur[b]["beats"].append((t, row, pwm))
        elif k == "Y":
            mode, col, count = e[3] >> 19 & 3, e[3] >> 14 & 31, e[3] & 0x3FFF
            csv.append(f"{t},crossbar,engine,{MODES[mode]} result,{b},,{col},{count}")
            if mode == 2 and b in cur:
                cur[b]["cols"].append((t, col, count))
        elif k == "R":
            bank, acc, val = b >> 3, b & 7, e[3]
            csv.append(f"{t},engine,host,SUM {acc},{bank},,,{val}")
            cur[bank]["reads"].append((t, acc, val))
    (folder / "events.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    if Path(wave).is_file():
        shutil.move(str(wave), folder / "first_position.vcd")
    Path(trace_file).unlink()
    part = lambda col, n: n * (1 << col % 16 % 8) * (-1 if col % 16 >= 8 else 1)                     # noqa: E731  (the engine's column rule)
    got = [v for r in runs for _, _, v in r["reads"]]
    sums_ok = sum(sum(part(c, n) for _, c, n in r["cols"] if c // 16 == a) == v for r in runs for _, a, v in r["reads"])
    r0, first = runs[0], [w for w in writes if w[0] < runs[0]["clear"]]
    b0 = r0["bank"]
    layer = pm["layers"][0]
    L = ["# How data moves on the simulated chip", "",
         f"Ran on: **{on}**. The start of `{WEIGHTS}` ({layer['name']}) goes in through the crossbars' Wishbone ports, then real input values follow.",
         f"{len(runs)} input positions, {len(got)} sums read, {sum(a == b for a, b in zip(got, want))} equal to the expected ones; "
         f"{sums_ok} of {len(got)} are exactly what the crossbars' column results below add up to.", "",
         "```text", "host --(Wishbone: the weights, once per load)---------------------------------------> CROSSBAR",
         "host --(12 pins: commands)--> ENGINE, Verilog on the eFPGA --(row, input value)--> CROSSBAR",
         "host <--(8 pins: sums)------- ENGINE, adds the columns up    <--(32 column counts)---- CROSSBAR", "```", "",
         "## The first load, step by step", "", f"### 1. The weights go in through Wishbone: {len(first):,} cell writes", "",
         f"The crossbar reads every cell back right after writing it. {back_ok:,} of {back:,} cells of this simulation read back as written "
         f"(a 1 reads above {middle:,}, a 0 below).", "",
         "| Clock | Crossbar | Wishbone word | Row | Column | Written | Reads back |", "|---:|---:|---|---:|---:|---|---:|",
         *[f"| {t:,} | {b} | `{w:08X}` | {r} | {c} | {'1 (SET)' if w >> 30 == 3 else '0 (RESET)'} | {n:,} |" for t, b, w, r, c, n in first[:6]],
         f"| ... | | | | | | {max(0, len(first) - 6):,} more in events.csv |", "",
         f"### 2. The host clears the sums of crossbar {b0} (clock {r0['clear']:,}) and sends the input values, one per row", "",
         "| Row | Input value (0..255) | Host -> engine, clock | Engine -> crossbar, clock |", "|---:|---:|---:|---:|",
         *[f"| {r} | {v} | {h[0]:,} | {t:,} |" for h, (t, r, v) in zip(r0["host"], r0["beats"])], "",
         "### 3. The crossbar answers: one count per column; the engine gives each its weight and adds", "",
         "Columns 0-7 are +1, +2, +4 ... +128, columns 8-15 the same with minus; 16-31 repeat it for the second filter.", "",
         "| Clock | Column | Count from the crossbar | Weight | Adds | Filter | Running sum |", "|---:|---:|---:|---:|---:|---:|---:|"]
    run = [0, 0]
    for t, c, n in r0["cols"]:
        run[c // 16] += part(c, n)
        L.append(f"| {t:,} | {c} | {n} | {part(c, 1):+d} | {part(c, n):+,} | {c // 16} | {run[c // 16]:,} |")
    L += ["", "### 4. The host reads the sums", "", "| Clock | Filter | Sum (out) | Added up from step 3 | Expected | Same? |", "|---:|---:|---:|---:|---:|---|"]
    for (t, a, v), exp in zip(r0["reads"], want):
        L.append(f"| {t:,} | {a} | {v:,} | {run[a]:,} | {exp:,} | {'yes' if v == run[a] == exp else '**NO**'} |")
    L += ["", "## Every input position", "", "| # | Crossbar | Cell writes before | Inputs sent | Columns back | Sums out | Expected | Same? |", "|---:|---:|---:|---:|---:|---|---|---|"]
    k = 0
    for i, r in enumerate(runs):
        vals = [v for _, _, v in r["reads"]]
        exp = want[k:k + len(vals)]
        k += len(vals)
        L.append(f"| {i + 1} | {r['bank']} | {r['writes']:,} | {len(r['beats'])} | {len(r['cols'])} | {', '.join(map(str, vals))} | {', '.join(map(str, exp))} | {'yes' if vals == exp else '**NO**'} |")
    L += ["", f"Every one of the {len(csv) - 1:,} events, in order: `events.csv`. The waveform of the first position: `first_position.vcd` "
          "(GTKWave, or https://app.surfer-project.org).", "Simulation of the configured chip with the chip team's crossbar model. Not silicon."]
    (folder / "CHIP_DATA_FLOW.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"file": "logs/hardware/dataflow/CHIP_DATA_FLOW.md", "events": len(csv) - 1, "positions": len(runs), "sums_equal_columns": sums_ok, "sums": len(got),
            "cells_read_back": back, "cells_read_back_right": back_ok}
