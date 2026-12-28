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


def _pick(g, op, step, get):
    """Up to SHOW real values of a table operation, half spread over the tensor, half with different answers: (inputs, TFLite's
    outputs, positions). An operation with a table per fixed value: only places of the first one."""
    ref = np.asarray(get(op.outputs[0]))
    ins = [(g.data(i).reshape(g.tensors[i].shape) if g.tensors[i].constant else np.asarray(get(i))) for i in op.inputs[:2]]
    x = np.broadcast_to(ins[step["changes"]], ref.shape).ravel()
    among = np.flatnonzero(np.broadcast_to(ins[1 - step["changes"]], ref.shape).ravel() == step["fixed"][0]) if step["fixed"] else np.arange(ref.size)
    spread = np.linspace(0, len(among) - 1, min(SHOW // 2, len(among))).astype(int)
    _, first = np.unique(ref.ravel()[among], return_index=True)  # and places with different answers, smallest to largest
    varied = first[np.linspace(0, len(first) - 1, min(SHOW // 2, len(first))).astype(int)]
    at = among[np.unique(np.r_[spread, varied])]
    return x[at].astype(int), ref.ravel()[at].astype(int), [tuple(int(k) for k in np.unravel_index(i, ref.shape)) for i in at]


def _real(g, t, v):
    s, z = float(np.ravel(g.tensors[t].scale)[0]), int(np.ravel(g.tensors[t].zero_point)[0])
    return f"{(v - z) * s:.4g}"


def _table_trace(verilog, g, op, step, get, wave):
    x, ref, pos = _pick(g, op, step, get)
    table = np.roll(np.asarray(step["tables"][0]).astype(int), 128)                # as the circuit is addressed: 0..127, then -128..-1
    feed = "\n".join(f"    x = {int(v) & 255}; #{STEP // 2} clk = 1; #{STEP // 2 - 1} $display(\"V %0d %0d\", $time, y); #1 clk = 0;" for v in x)
    got = _run(verilog, "module tb; reg clk = 0, we = 0; reg [7:0] waddr = 0, wdata = 0, x = 0; wire signed [7:0] y; reg [7:0] t [0:255]; integer i;\n"
               f"  {G.TABLE} dut(.clk(clk), .we(we), .waddr(waddr), .wdata(wdata), .x(x), .y(y));\n"
               "  initial begin $dumpfile(\"w.vcd\"); $dumpvars(0, tb); $readmemh(\"t.hex\", t);\n"
               f"    for (i = 0; i < 256; i = i + 1) begin we = 1; waddr = i; wdata = t[i]; #{STEP // 2} clk = 1; #{STEP // 2} clk = 0; end we = 0;\n"
               f"{feed}\n    $finish; end\nendmodule\n", wave, {"t.hex": "\n".join(f"{v & 255:02x}" for v in table) + "\n"})
    right = sum(y == r for (_, y), r in zip(got, ref))
    L = [f"{len(ref)} real values of this run, picked from the operation's {int(np.prod(g.tensors[op.outputs[0]].shape)):,}. {right} of {len(ref)} right. "
         "How it works: on the clock: x goes in, and y comes out at the next clock tick."
         + (f" This operation has a table for each value of its fixed input ({', '.join(map(str, step['fixed']))}); shown: the first." if len(step["tables"]) > 1 else ""),
         "", "```text", "load:  waddr, wdata ---> [ 256-byte memory ]", "use:   x --------------> [ 256-byte memory ] --clock--> y", "```", "",
         f"**Phase 1, load (0 to {256 * STEP} ns):** the layer's 256 answers go in, one per clock tick (we = 1). First and last:", "",
         "| Time | waddr (in) | wdata (in) |", "|---:|---:|---:|", *[f"| {i * STEP + STEP // 2} ns | {i} | {table[i]} |" for i in (0, 1, 2, 253, 254, 255)], "",
         f"**Phase 2, use (from {256 * STEP} ns):** we = 0; each value goes in as an address, its answer comes out after the next clock tick:", "",
         "| Time | Position | value (in) | x = address | expected inside | y (out) | TFLite | Same? | y as a real number |", "|---:|---|---:|---:|---|---:|---:|---|---:|",
         *[f"| {t} ns | {pos[i]} | {x[i]} | {int(x[i]) & 255} | memory[{int(x[i]) & 255}] | {'undefined' if y is None else y} | {ref[i]} | {'yes' if y == ref[i] else '**NO**'} "
           f"| {'-' if y is None else _real(g, op.outputs[0], y)} |" for i, (t, y) in enumerate(got)]]
    return L, len(ref), right


def _product_trace(verilog, g, op, step, get, wave):
    """One output of a matrix product (or of a MUL): its row and column go in, product by product; the unit finishes the sum."""
    from x2c.compiler import efpga as F
    ref = np.asarray(get(op.outputs[0]))
    ins = [(g.data(i).reshape(g.tensors[i].shape) if g.tensors[i].constant else np.asarray(get(i))) for i in op.inputs[:2]]
    flat = np.argsort(ref.ravel(), kind="stable")
    at = np.unravel_index(int(flat[len(flat) * 9 // 10]), ref.shape)                      # not the middle: a place with something to see
    if op.type == "MUL":
        a, b = (np.broadcast_to(v, ref.shape)[at].reshape(1) for v in ins)
    else:
        A, B = np.swapaxes(ins[0], -1, -2) if step["adj_x"] else ins[0], np.swapaxes(ins[1], -1, -2) if step["adj_y"] else ins[1]
        a, b = A[(*at[:-1], slice(None))], B[(*at[:-2], slice(None), at[-1])]
    a, b, za, zb = a.astype(int), b.astype(int), step["za"], step["zb"]
    want = np.cumsum((a - za) * (b - zb))
    feed = "\n".join(f"    en = 1; first = {int(i == 0)}; a = {p}; b = {q}; #{STEP // 2} clk = 1; #{STEP // 2 - 1} $display(\"V %0d %0d\", $time, sum); #1 clk = 0;" for i, (p, q) in enumerate(zip(a, b)))
    got = _run(verilog, f"module tb; reg clk = 0, en = 0, first = 0; reg signed [7:0] a = 0, b = 0, za = {za}, zb = {zb}; wire signed [31:0] sum;\n"
               f"  {G.MATMUL} dut(.clk(clk), .en(en), .first(first), .a(a), .b(b), .za(za), .zb(zb), .sum(sum));\n"
               f"  initial begin $dumpfile(\"w.vcd\"); $dumpvars(0, tb);\n{feed}\n    en = 0; #{STEP // 2} clk = 1; #{STEP // 2 - 1} $display(\"V %0d %0d\", $time, sum); #1 clk = 0;\n"
               "    $finish; end\nendmodule\n", wave)[1:]                                 # a product is in the sum one clock after it went in
    n, right = len(a), sum(y == w for (_, y), w in zip(got, want))
    end = got[-1][1]
    y = None if end is None else int(F.output(F.one_pass(end, 0, step["M"][0], step["e"][0]), step))
    show = [*range(min(n, SHOW - 4)), *range(max(min(n, SHOW - 4), n - 4), n)]
    rows = []
    for k, i in enumerate(show):
        if k and i != show[k - 1] + 1:
            rows.append(f"| ... | ... | | | | {i - show[k - 1] - 1} more | | |")
        t, s = got[i]
        rows.append(f"| {t} ns | {i} | {a[i]} | {b[i]} | ({a[i] - za}) x ({b[i] - zb}) = {(a[i] - za) * (b[i] - zb)} | {'undefined' if s is None else f'{s:,}'} | {want[i]:,} | {'yes' if s == want[i] else '**NO**'} |")
    L = [f"One value of this operation's output, position {tuple(int(v) for v in at)}: {'one product' if n == 1 else f'a row of {n} numbers times a column of {n} numbers'}. "
         f"{right} of {n} running sums right. How it works: a and b go in at one clock tick, their product is in the sum one clock tick later.", "",
         "```text", "a ---> [ a - za ] --\\", "                      [ x ] --clock--> [ + sum so far ] --clock--> sum", "b ---> [ b - zb ] --/", "```", "",
         f"za = {za}, zb = {zb}: the stored numbers that mean 0 in a and in b.", "",
         "| Time | # | a (in) | b (in) | expected inside: (a - za) x (b - zb) | sum (out) | expected | Same? |", "|---:|---:|---:|---:|---|---:|---:|---|", *rows, "",
         f"Then the eFPGA's unit finishes it: {'undefined' if end is None else f'{end:,}'} x {step['M'][0] / 2.0 ** (31 + step['e'][0]):.6g}, + zero point {step['zo']} = "
         f"**{y}** ({'-' if y is None else _real(g, op.outputs[0], y)} as a real number). TFLite: {int(ref[at])}. {'Same.' if y == int(ref[at]) else '**NOT the same.**'}"]
    return L, n, right


def trace(block, verilog, g, op, step, get, folder, refused=None):
    """Simulate one operation on real values and write its .md and .vcd. Returns a row for DATA_FLOW.md."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    stem = f"{block}_op{op.index}" + ("_REFUSED" if refused else "")
    L, n, right = (_table_trace if block == G.TABLE else _product_trace)(verilog, g, op, step, get, folder / f"{stem}.vcd")
    head = [f"# {block} on operation {op.index} ({op.type})" + (" - REFUSED circuit" if refused else ""), ""]
    if refused:
        head += [f"The checks refused this circuit ({refused}). It is NOT used; this shows where its data goes wrong.", ""]
    (folder / f"{stem}.md").write_text("\n".join([*head, *L, "", f"Every signal over time, the inner ones too: `{stem}.vcd`"]) + "\n", encoding="utf-8")
    return {"circuit": block, "op": int(op.index), "type": op.type, "file": f"{stem}.md", "wave": f"{stem}.vcd", "values": n, "right": int(right),
            "refused": bool(refused)}


def write(rows, g, get, out):
    """Every circuit of gap_circuits.provide: each operation it runs, or the refused attempt on its first operation."""
    from x2c.compiler import efpga as F
    folder, done, by_index, steps = Path(out) / "dataflow", [], {op.index: op for op in g.ops}, {s["op"]: s for s in F.plan(g)}
    for r in rows:
        v = Path(out) / f"{r['circuit']}.v"
        if r["source"] and v.is_file():
            todo = [(v, by_index[i], None) for i in r["ops"] if steps[i]["does"] in ("LUT", "MAC") and "kept" not in steps[i]]      # the others: CHIP_DATA_FLOW.md
        else:
            todo = [(Path(x["failed_attempt_path"]), by_index[r["ops"][0]], x.get("why") or "refused") for x in r["tries"] if x.get("failed_attempt_path")][-1:]
        for path, op, refused in todo:
            try:
                done.append(trace(r["circuit"], path.read_text(encoding="utf-8"), g, op, steps[op.index], get, folder, refused))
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


# ---- the chip simulation: outside <-> eFPGA (our Verilog) <-> crossbars ---------------------------------------------

MODES = {0: "RESET", 1: "READ", 2: "COMPUTE", 3: "SET"}


def listener(engine, unit=False):
    """A Verilog module that only watches the replay testbench's wires (it drives nothing). One line per event in +TRACE:
    H host command, C clear, X command taken by a crossbar, Y result from a crossbar, R sum read by the host; and from
    x2c_wishbone (fabric_sim): W word written into a crossbar through its Wishbone port, with the crossbar's answer. The second
    word is the clock: how many rising edges came before (H, C, U happen at an edge: that one is not counted). With the
    operations unit (x2_engine3): U command to it (operation, argument, last data byte, accumulator), V its result. +WAVE:
    the waveform of the first input position (from its CLEAR to its last READ)."""
    tb = "x2_engine2_replay_tb"
    inside = "dut.engine" if unit else "dut"
    macro = [f"{tb}.dut.reram_{b}" if engine == "fabric" else f"{tb}.{inside}.x2_{b}.macro" for b in (0, 1)]
    mine, his = (f" && !{tb}.op_sel", f" && !{tb}.read_unit") if unit else ("", "")
    now = "$time / 100"                       # at a rising edge {tb}.cycles is just being counted up: read there, it is the old or the new number
    L = ["`timescale 1ns/1ps", "// written by x2c (verification/dataflow.py): watches, never drives", "module x2c_listener;",
         "  reg [8*256-1:0] tn, wn; integer f = 0, wave = 0; reg [11:0] lo = 0;",
         '  initial begin if ($value$plusargs("TRACE=%s", tn)) f = $fopen(tn, "w"); if ($value$plusargs("WAVE=%s", wn)) wave = 1; end',
         f"  always @(posedge {tb}.clk) if (f != 0 && !{tb}.rst) begin",
         f"    if ({tb}.cmd_strobe && !{tb}.cmd_hi) lo = {tb}.cmd_data;",
         *([f'    if ({tb}.cmd_strobe && {tb}.cmd_hi && {tb}.op_sel) $fdisplay(f, "U %0d %0d %0d %0d %0d", {now}, {tb}.cmd_data[11:8], '
            f'{tb}.cmd_data[7:0], lo[7:0], {tb}.acc_sel);'] if unit else []),
         f'    if ({tb}.cmd_strobe && {tb}.cmd_hi{mine}) $fdisplay(f, "H %0d %0d %0d", {now}, {tb}.cmd_data[11], {{{tb}.cmd_data[9:0], lo}});',
         f'    if ({tb}.acc_clear) begin $fdisplay(f, "C %0d %0d", {now}, {tb}.acc_sel[3]);',
         f"      if (wave == 1) begin wave = 2; $dumpfile(wn); $dumpvars(1, {tb}); $dumpvars(1, {macro[0]}); $dumpvars(1, {macro[1]}); end end",
         "  end",
         *([f'  always @({tb}.reads) if (f != 0 && {tb}.reads > 0 && {tb}.read_unit) $fdisplay(f, "V %0d %0d", {tb}.cycles, $signed({tb}.val));'] if unit else []),
         f'  always @({tb}.reads) if (f != 0 && {tb}.reads > 0{his}) begin $fdisplay(f, "R %0d %0d %0d", {tb}.cycles, {tb}.read_acc, $signed({tb}.val));',
         f"    if (wave == 2 && {tb}.reads == 2) begin wave = 3; #400 $dumpoff; end end"]
    for b, m in enumerate(macro):             # the crossbar side is stable at the falling edge: what the next rising edge takes
        L += [f"  always @(negedge {tb}.clk) if (f != 0 && !{tb}.rst) begin",
              f"    if ({m}.i_cmd_valid === 1'b1 && {m}.o_cmd_ready === 1'b1) $fdisplay(f, \"X %0d {b} %0d %0d %0d %0d %0d\", {tb}.cycles, {m}.i_mode, "
              f"{m}.i_row_index, {m}.i_col_index, {m}.i_pwm_data, {m}.i_compute_last);",
              f"    if ({m}.o_result_valid === 1'b1 && {m}.i_result_ready === 1'b1) $fdisplay(f, \"Y %0d {b} %0d\", {tb}.cycles, {m}.o_result_data);",
              "  end"]
    return "\n".join([*L, "endmodule"]) + "\n"


def chip_page(trace_file, wave, bench, steps, pm, on, folder):
    """CHIP_DATA_FLOW.md (the first position step by step, a split sum, every position, the other operations), events.csv (every
    event), first_position.vcd. bench: verification/chip_run.Bench, steps: the numbers of each layer (compiler/efpga)."""
    from x2c.compiler import efpga as F
    from x2c.compiler.hardware_files import SETTINGS, WEIGHTS
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    ev = [(x[0], *map(int, x[1:])) for x in (l.split() for l in Path(trace_file).read_text().splitlines()) if x]
    if not ev:
        raise RuntimeError("the simulation recorded nothing")
    csv, runs, writes, cur, other = ["clock,from,to,what,crossbar,row,column,value"], [], [], {}, []
    pending = back = back_ok = 0
    middle = sum((v & 0xFFFF) + (v >> 16) for v in SETTINGS[:2]) // 4 + 0xFF     # between the levels of a written 1 and a written 0
    settings, meant = {0: 0, 1: 0}, iter(zip(bench.what, bench.want))
    names = {int(k.split()[0]): k.split()[1] for k in F.COMMANDS}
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
            csv.append(f"{t},host,eFPGA,{MODES[mode]},{b},{row},{'' if mode == 2 else col},{pwm if mode == 2 else int(mode == 3)}")
            if mode == 2 and b in cur:
                cur[b]["host"].append((t, row, pwm))
            elif mode != 2:
                pending += 1
        elif k == "C":
            cur[b] = {"bank": b, "clear": t, "host": [], "beats": [], "cols": [], "reads": [], "done": [], "writes": pending}
            runs.append(cur[b])
            pending = 0
            csv.append(f"{t},host,eFPGA,CLEAR,{b},,,")
        elif k == "X":
            _, _, _, mode, row, col, pwm, last = e
            csv.append(f"{t},eFPGA,crossbar,{MODES[mode]},{b},{row},{'' if mode == 2 else col},{pwm if mode == 2 else int(mode == 3)}")
            if mode == 2 and b in cur:
                cur[b]["beats"].append((t, row, pwm))
        elif k == "Y":
            mode, col, count = e[3] >> 19 & 3, e[3] >> 14 & 31, e[3] & 0x3FFF
            csv.append(f"{t},crossbar,eFPGA,{MODES[mode]} result,{b},,{col},{count}")
            if mode == 2 and b in cur:
                cur[b]["cols"].append((t, col, count))
        elif k == "R":
            bank, acc, val = b >> 3, b & 7, e[3]
            csv.append(f"{t},eFPGA,host,SUM {acc},{bank},,,{val}")
            cur[bank]["reads"].append((t, acc, val, *next(meant)))
        elif k == "U":
            code, arg, data, acc = e[2:6]
            csv.append(f"{t},host,eFPGA unit,{names.get(code, code)},{acc >> 3 if code in (F.FIN, F.SUM) else ''},,,{data if code <= F.E else ''} -> {arg}")
        elif k == "V":
            csv.append(f"{t},eFPGA unit,host,result,,,,{b}")
            what, want = next(meant)
            (runs[-1]["done"] if what["kind"] in ("final", "part") else other).append((t, b, what, want))
    (folder / "events.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    if Path(wave).is_file():
        shutil.move(str(wave), folder / "first_position.vcd")
    Path(trace_file).unlink()
    part = lambda col, n: n * (1 << col % 16 % 8) * (-1 if col % 16 >= 8 else 1)                     # noqa: E731  (the engine's column rule)
    sums = [(v, want) for r in runs for _, _, v, _, want in r["reads"]]
    sums_ok = sum(sum(part(c, n) for _, c, n in r["cols"] if c // 16 == a) == v for r in runs for _, a, v, *_ in r["reads"])
    done = [(v, q, want) for r in runs for _, v, q, want in r["done"]]
    same = lambda ok: "yes" if ok else "**NO**"                                                       # noqa: E731
    runs = [r for r in runs if r["host"] or r["reads"]]                                               # (a CLEAR before a softmax is no input position)
    r0, first = runs[0], [w for w in writes if w[0] < runs[0]["clear"]]
    b0 = r0["bank"]
    L = ["# How data moves on the simulated chip", "",
         f"Ran on: **{on}**. The start of `{WEIGHTS}` goes in through the crossbars' Wishbone ports, then real input values follow.", "",
         f"- {len(runs)} input positions: {sum(a == b for a, b in sums)} of {len(sums)} crossbar sums as expected ({sums_ok} are exactly what the column results below add up to)",
         f"- {sum(v == w for v, q, w in done if q['kind'] == 'final')} of {sum(q['kind'] == 'final' for _, q, _ in done)} values finished in the eFPGA equal TFLite's",
         f"- {sum(v == w for _, v, q, w in other if q['kind'] == 'op')} of {sum(q['kind'] == 'op' for _, _, q, _ in other)} values of the operations without crossbars equal TFLite's", "",
         "```text", "weights --(Wishbone, once per load)---------------------------------------> CROSSBARS",
         "inputs ---> eFPGA --(row by row)------------------------------------------> CROSSBARS: multiply and add",
         "            eFPGA <--(32 column counts)------------------------------------ CROSSBARS",
         "            eFPGA: adds the columns up, + bias, x scale, + zero point, activation table ---> finished INT8 value", "```", "",
         "## The first load, step by step", "", f"### 1. The weights go in through Wishbone: {len(first):,} cell writes", "",
         f"The crossbar reads every cell back right after writing it. {back_ok:,} of {back:,} cells of this simulation read back as written "
         f"(a 1 reads above {middle:,}, a 0 below).", "",
         "| Clock | Crossbar | Wishbone word | Row | Column | Written | Reads back |", "|---:|---:|---|---:|---:|---|---:|",
         *[f"| {t:,} | {b} | `{w:08X}` | {r} | {c} | {'1 (SET)' if w >> 30 == 3 else '0 (RESET)'} | {n:,} |" for t, b, w, r, c, n in first[:6]],
         f"| ... | | | | | | {max(0, len(first) - 6):,} more in events.csv |", "",
         f"### 2. The sums of crossbar {b0} are cleared (clock {r0['clear']:,}), then the input values go in, one per row", "",
         "| Row | Input value (0..255) | Host -> eFPGA, clock | eFPGA -> crossbar, clock |", "|---:|---:|---:|---:|",
         *[f"| {r} | {v} | {h[0]:,} | {t:,} |" for h, (t, r, v) in zip(r0["host"], r0["beats"])], "",
         "### 3. The crossbar answers: one count per column; the eFPGA gives each its weight and adds", "",
         "Columns 0-7 are +1, +2, +4 ... +128, columns 8-15 the same with minus; 16-31 repeat it for the second filter.", "",
         "| Clock | Column | Count from the crossbar | Weight | Adds | Filter | Running sum |", "|---:|---:|---:|---:|---:|---:|---:|"]
    run = [0, 0]
    for t, c, n in r0["cols"]:
        run[c // 16] += part(c, n)
        L.append(f"| {t:,} | {c} | {n} | {part(c, 1):+d} | {part(c, n):+,} | {c // 16} | {run[c // 16]:,} |")
    L += ["", "### 4. The crossbar sums", "", "| Clock | Filter | Sum | Added up from step 3 | Expected | Same? |", "|---:|---:|---:|---:|---:|---|"]
    for t, a, v, _, exp in r0["reads"]:
        L.append(f"| {t:,} | {a} | {v:,} | {run[a]:,} | {exp:,} | {same(v == run[a] == exp)} |")

    def finishing(rows):
        """How the eFPGA gets from a sum to the finished value, number by number (the inner numbers: compiler/efpga.py)."""
        out = ["| Clock | Filter | Sum | + bias and zero points (or the sum so far) | = | x scale (M / 2^(31+e)) | + zero point, limited to INT8 | activation table = **out** | TFLite | Same? |",
               "|---:|---:|---:|---:|---:|---|---:|---:|---:|---|"]
        for t, v, q, want in rows:
            s, k = steps[q["layer"] - 1], q["filter"]
            r = int(F.one_pass(q["sum"], q["c"], s["M"][k], s["e"][k], s["once"]))
            out.append(f"| {t:,} | {k} | {q['sum']:,} | {q['c']:,} | {int(F.wrap32(q['sum'] + q['c'])):,} | x {s['M'][k] / 2.0 ** (31 + s['e'][k]):.6g} = {r:,} "
                       f"| {int(np.clip(s['zo'] + r, -128, 127))} | {s['activation']}: **{v}** | {want} | {same(v == want)} |")
        return out
    finals = [x for x in r0["done"] if x[2]["kind"] == "final"]
    if finals:
        L += ["", "### 5. The eFPGA finishes the values", "", *finishing(finals)]
    split = next((q for _, q, _ in done if q["kind"] == "part"), None)
    if split:
        key = lambda q: (q["layer"], q["filter"], q["place"])                                         # noqa: E731
        chain = [x for r in runs for x in r["done"] if key(x[2]) == key(split)]
        a = pm["layers"][split["layer"] - 1]["attrs"]
        L += ["", f"## A sum in parts: layer {split['layer']}, filter {split['filter']}, row {split['place'][0]}, column {split['place'][1]}", "",
              f"The mapping file gives this filter's {a['C'] // a['groups'] * a['R'] * a['S']} inputs to the crossbar in {split['parts']} loads, so its sum comes in {split['parts']} parts. "
              "The eFPGA adds each part to the ones before it; in between, the 4 bytes wait outside the chip.", "",
              "| Clock | Load | Part | Crossbar sum | + so far (first: bias and zero points) | = | Out of the eFPGA | Same? |", "|---:|---:|---:|---:|---:|---:|---|---|"]
        for t, v, q, want in chain:
            L.append(f"| {t:,} | {q['load']} | {q['part']} of {q['parts']} | {q['sum']:,} | {q['c']:,} | {int(F.wrap32(q['sum'] + q['c'])):,} | "
                     + (f"{v:,} (the sum so far)" if q["kind"] == "part" else f"**{v}** (finished; TFLite {want})") + f" | {same(v == want)} |")
        if chain[-1][2]["kind"] == "final":
            L += ["", "The last line in detail:", "", *finishing(chain[-1:])]
    if other:
        L += ["", "## The operations without crossbars", "",
              "Softmax and top-k take many commands per value: the answers in between are steps (every one is in events.csv).", "",
              "| Operation | One example: in | Out of the eFPGA | TFLite | Values tried | Right | Steps in between | Right |", "|---|---|---:|---:|---:|---:|---:|---:|"]
        for op in dict.fromkeys(q["op"] for _, _, q, _ in other):
            mine, steps_of = ([(v, q, want) for _, v, q, want in other if q["op"] == op and q["kind"] == kind] for kind in ("op", "step"))
            v, q, want = next((x for x in mine if x[0] != x[2]), mine[len(mine) // 2])
            went = ", ".join(map(str, q["went_in"][:6])) + (f", ... ({len(q['went_in'])} values)" if len(q["went_in"]) > 6 else "")
            L.append(f"| {op} {q['type']} | {went} | {v} | {want} | {len(mine)} | {sum(x[0] == x[2] for x in mine)} | {len(steps_of) or '-'} | {sum(x[0] == x[2] for x in steps_of) if steps_of else '-'} |")
    L += ["", "## Every input position", "", "| # | Layer | Load | Crossbar | Cell writes before | Inputs sent | Columns back | Sums | Out of the eFPGA | Expected | Same? |",
          "|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|"]
    for i, r in enumerate(runs):
        q = r["reads"][0][3] if r["reads"] else {}
        vals, exp = [x[2] for x in r["reads"]] + [x[1] for x in r["done"]], [x[4] for x in r["reads"]] + [x[3] for x in r["done"]]
        L.append(f"| {i + 1} | {q.get('layer', '')} | {q.get('load', '')} | {r['bank']} | {r['writes']:,} | {len(r['beats'])} | {len(r['cols'])} | {', '.join(str(x[2]) for x in r['reads'])} "
                 f"| {', '.join(str(x[1]) for x in r['done'])} | {', '.join(map(str, exp))} | {same(vals == exp)} |")
    L += ["", f"Every one of the {len(csv) - 1:,} events, in order: `events.csv`. The waveform of the first position: `first_position.vcd` "
          "(GTKWave, or https://app.surfer-project.org).", "Simulation of the configured chip with the chip team's crossbar model. Not silicon."]
    (folder / "CHIP_DATA_FLOW.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    return {"file": "logs/hardware/dataflow/CHIP_DATA_FLOW.md", "events": len(csv) - 1, "positions": len(runs), "sums_equal_columns": sums_ok, "sums": len(sums),
            "cells_read_back": back, "cells_read_back_right": back_ok, "wishbone": [e[2:5] for e in ev if e[0] == "W"]}      # (crossbar, word, answer)
