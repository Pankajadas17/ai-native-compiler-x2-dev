# Internals

How the project works: the X2 path, the chip, the agents and the verification.
How to use it is in [guide.md](guide.md#user-guide); the measured numbers are in [results.md](results.md).


## The X2 path

The X2 golden model, weight packing, recombiner, bridge, the one- and two-block engines, real layers, and the X2 facts and clock.

- [X2 golden model: `x2c sim x2`](#x2-golden-model-x2c-sim-x2)
- [Weight packing: `x2c sim pack`](#weight-packing-x2c-sim-pack)
- [Recombiner: `x2c sim recombine`](#recombiner-x2c-sim-recombine)
- [Host bridge (retired)](#host-bridge-retired)
- [One-block engine (retired)](#one-block-engine-retired)
- [Two-block engine: `x2c sim engine2`](#two-block-engine-x2c-sim-engine2)
- [The conv epilogue on the chip: `x2_engine2_epi`](#the-conv-epilogue-on-the-chip-x2_engine2_epi)
- [Real layers end to end: `x2c sim layers`](#real-layers-end-to-end-x2c-sim-layers)
- [X2 facts and the project clock](#x2-facts-and-the-project-clock)

### X2 golden model: `x2c sim x2`

`src/x2c/chip/x2.py` is a Python model of ONE X2 block (`sky130_bmlabs_reram__cim32x32`), written
from the BM Labs behavioral model in the chip repo and checked against it in Icarus Verilog.
It models what the block returns (mode, column, count, last), not cycle timing.

#### What the X2 computes (from the behavioral model)
| Command | Result |
|---|---|
| COMPUTE (one beat per row, last beat has `compute_last`) | per column: `sum(pwm[row] for selected rows where cell(row, col) is SET)`, clamped |
| READ | `cell level + pwm`, clamped |
| SET / RESET | cell state 1 / 0, level = `((t1 + t2) >> 1) + pwm` (mod 2^14); returns `level + pwm of the previous READ`, clamped |

* Clamp ceiling = `(TDC_TIME_OUT[5:0] << 8) | 0xFF`.
* COMPUTE columns: all 32 with `compute_all_columns`, otherwise the set of beat columns; emitted
  in ascending order, `last` on the highest.
* Same row twice in one stream: the later pwm wins. A non-COMPUTE command cancels an unfinished stream.

#### Consequences for the compiler (findings, not assumptions)
1. **Weights are binary.** COMPUTE uses only the SET/RESET state; the 14-bit level does not enter
   COMPUTE. A multi-bit (e.g. INT8) weight therefore needs several cells or several passes
   (bit slicing), plus a scheme for signs. How the team wants this done is a team decision.
2. **Inputs are unsigned 8-bit** (pwm 0..255).
3. **Saturation:** a full 32-row sum is at most 32 x 255 = 8160. It fits only if
   `TDC_TIME_OUT >= 31` (ceiling 8191). With all parameters 0 (as in the chip repo's
   `reram_cim_32x32` example design) the ceiling is 255.

#### Check
`x2c sim x2 --sim` (Linux) writes 5 scenarios to `chip_build/x2_check/`, simulates the
behavioral model with `hardware/verify/x2_vector_tb.sv`, and compares every result with the golden model.

| Scenario | Covers |
|---|---|
| directed | each rule once |
| binary_matmul_32x32 | full array, 0/1 weights, `y = x @ W` for 4 vectors (also checked with plain Python) |
| zero_parameters | all parameters 0: ceiling 255, saturation |
| random_mixed | 120 random operations with random parameters (53 saturated results) |
| wishbone_noise | 120 random operations while random, mostly well-formed Wishbone writes hit the X2's data address (`+WBNOISE=1`). Since IP 950101a the X2 has two interfaces; in direct mode (`interface_sel = 0`) the results must not change. A copy of the bench that lets the X2 listen to Wishbone for 20 µs changes 24 results, so the check can fail |

The X2 IP 950101a (chip 7afd1c3) added `interface_sel`, `i_Levelsh_enable`, a Wishbone port and `VCC_SNEAK`. Every harness that instantiates the X2 (`x2_vector_tb.sv`, `RERAM_CIM_32x32_sim.v`, the configured-fabric wrapper) ties them as the chip's `src/fabric_wrapper.sv` does: direct mode, level shifters enabled, Wishbone idle. Only the check of the two chip files drives the Wishbone pins (`x2c_wishbone`, written by `wishbone_host` in `verification/fabric_sim.py`): it writes the weights the way the board will. With `interface_sel` left open the X2 accepts no command (`F timeout waiting for cmd_ready`); A3's build triage names this cause (`x2_interface_not_selected`).

`tests/test_x2.py` replays bundled simulator logs (`x2_check/` in `tests/fixtures.zip`) so it runs
without Icarus, and plants 9 bugs in the golden model to show the logs catch each of them.
`test_fixture_was_recorded_from_this_model_version` fails if the chip repo's model changes.

#### Not covered
* Timing (delays, dead time) and error codes; the checker compares values and order only.
* Analog behavior (the behavioral model does not simulate it).
* The X2 inside the configured fabric: see [the configured fabric](#the-configured-fabric-x2c-sim-fabric).

### Weight packing: `x2c sim pack`

`src/x2c/compiler/x2.py` turns one matrix layer into what the X2 receives and rebuilds the layer output from the
X2's 14-bit column counts. `x2c sim pack` checks it end to end.

| Part | What it does |
|---|---|
| `weight_columns` | signed INT8 -> positive/negative banks (BMsemi deep_gate `Crossbar_array.py` l.29-30), each split into `cell_bits` digits (l.127, 165): 4 cells per weight with 4-bit cells, 16 with 1-bit |
| `pack_layer` | places blocks exactly like the partition (`x2.place_groups`), fills each 32 x 32 tile, and refuses a layer whose worst-case COMPUTE could pass the 14-bit cap (16383) |
| inputs | each 8-bit input is sent as 4-bit slices (two COMPUTE passes) with 4-bit cells: 32 x 15 x 15 = 7200 fits; one 8-bit pass would reach 122400 |
| `program_commands` | the commands that change the block's cells into a tile's cells (only changed cells). 1-bit: SET / RESET, the chip's own commands. 4-bit: `WRITE_LEVEL`, which is NOT a chip command (the chip repo's X2 stores 1 bit) |
| `compute_beats` | one COMPUTE beat per used row, pwm = that row's input slice, `compute_all_columns` |
| `recombine` | `y = sum(2^(p*4) * sign * 2^(d*cell_bits) * count)`, adding row folds of the same columns |
| `required_tdc` | smallest TDC_TIME_OUT whose ceiling `(t << 8) | 0xFF` covers the layer's worst count (data dependent; 28 covers any full 32-row tile with 4-bit cells and 4-bit slices) |

Execution: 4-bit streams run on `MultiLevelX2` (a model of the 4-bit decision, checked against NumPy only).
1-bit streams run on `x2c.chip.x2_golden.X2Golden` and, with `--sim`, on the BM Labs X2 behavioral model in Icarus.

Evidence: conv, depthwise, pointwise and linear layers with random INT8 weights, both cell sizes:
outputs equal NumPy exactly; the 1-bit streams on the BM Labs X2 model (Icarus) also equal NumPy exactly.

ASSUMED: patch order c-r-s. Not covered yet: stride/padding im2col (the packing works on patch vectors), and the
fabric side that sends these commands is the [host bridge](#host-bridge-x2c-sim-bridge).

### Recombiner: `x2c sim recombine`

The X2 returns 14-bit column counts. To get a layer's real output, the eFPGA adds them back up:
`acc += (neg ? -1 : +1) * (count << shift)`, one step per (input slice, sign bank, weight digit, row fold).
`src/x2c/compiler/x2.py recombine_steps()` produces the step list from a packed layer.

| Piece | File | Check |
|---|---|---|
| operator `x2_acc_step` (one step, combinational) | `src/x2c/verification/rtl.py` OPS, reference in `src/x2c/agents/rtl_agent.py` | Yosys eval vs NumPy, 636 vectors (edges incl. 32-bit wrap); A2 can be asked to write it |
| design `x2_recombiner` (clocked, 32-bit acc, read 1 byte at a time) | `hardware/rtl/x2_recombiner.v` | Icarus: X2 counts -> outputs == NumPy for conv, depthwise, pointwise, linear |
| on the chip | `x2c build --example x2_recombiner` | 32/36 pins, 227/2160 logic cells, V0 audit exact (5392/5392 bits); nextpnr estimate 21-26 MHz (delay model, not silicon) |

The 1-bit cases use counts produced by the BM Labs X2 behavioral model (the packing logs), so
BM X2 model -> recombiner RTL -> NumPy is checked end to end.

Found while building it: `rtl_check` only read Yosys results printed as `<width>'<bits>`. For 32-bit outputs Yosys
prints fully defined values as plain decimals (`= 2147483647.`), so 337 of 636 results were lost.
`parse_eval_results` reads both forms.

#### The other eFPGA operators in the tiny MobileNetV2 graph
| Graph node(s) | Count | Operator | Status |
|---|---|---|---|
| after every X2 layer | 17 | `x2_acc_step` / `x2_recombiner` | built |
| requantise the 32-bit result to INT8 | 17 | `requant_i32_i8` | exists; scale 19/2^10 is ASSUMED, real per-layer scales are not in compiler_graph.json |
| `add` (residual) | 3 | `add8_sat` | exists; saturating INT8 is ASSUMED |
| `flatten` | 1 | none | no logic: only the order of values |
| `pool` | 1 | not built | kind and size are not recorded in compiler_graph.json |
| `shape_preserving` | 27 | not built | kinds are not recorded in compiler_graph.json (in MobileNetV2 usually BatchNorm / ReLU6, unconfirmed) |

### Host bridge (retired)

History: this stand-alone design and its `x2c sim bridge` check were removed in G63; the two-block engine
(`x2_engine2.v`) contains the same host protocol. The findings below still hold.

#### Why a bridge
The fabric's memory is 36 x RAM_32x4 = 4608 bits; one 4-bit-cell tile is 4096 bits of weights. The command stream
from `src/x2c/compiler/x2.py` therefore comes from a host through the pins, and `hardware/rtl/x2_bridge.v`
hands it to the X2 block (`RERAM_CIM_32x32`, the chip's own primitive) and returns its results.

| Host pins (30 of 36) | Meaning |
|---|---|
| `cmd_data[11:0]`, `cmd_hi`, `cmd_strobe` | 22-bit command `{all_cols, last, pwm, col, row, mode}` loaded as two 12-bit halves; the second half sends it |
| `cmd_ready` | the previous command was accepted by the X2 |
| `res_valid`, `res_sel[1:0]`, `res_byte[7:0]`, `res_last` | the X2's 21-bit result `{mode, column, count}`, read one byte at a time |
| `res_pop` | consume the result (drives the X2's `RESULT_READY`) |
| `clk`, `rst` | |

X2 settings (`TDC_TIME_OUT`, targets, ...) are parameters of the bridge, i.e. bitstream settings.

#### Checks
| Check | Result |
|---|---|
| bridge connects all 58 ports of `RERAM_CIM_32x32` | yes |
| simulation stand-in `hardware/verify/RERAM_CIM_32x32_sim.v` connects the BM Labs macro like `sky130-reram-fpga/src/fabric_wrapper.sv` (l.259-312, 566-624) | same 44 connections |
| host -> bridge pins -> X2 model, the packed conv / depthwise / pointwise / linear layers | every result = X2 golden model; identical line for line to the direct X2 run; rebuilt outputs = NumPy |
| cost of the bridge | conv: 376,514 cycles vs 375,082 direct (+0.4%); programming dominates |
| on the chip (`x2c build --example x2_bridge`) | ok: 30/36 pins, 42 logic cells, 1 of 2 X2 blocks (X20Y6), V0 audit exact (1813/1813 bits, X2 settings included); nextpnr estimate 80-85 MHz (not silicon) |

#### Limits
* Only 1-bit cells can be programmed with the chip's commands (SET/RESET). The 4-bit `WRITE_LEVEL` stream has no
  chip command, so it cannot go through the bridge.
* The bridge and the recombiner are separate designs; the engines below join them.
* The host is the testbench here.

#### Finding
`sky130-reram-fpga/src/fabric_wrapper.sv` wires a 3-bit X2 error code into the fabric (`EXT_ERROR0..2`, l.259-261), but the Yosys
primitive user designs see declares only `ERROR0`, `ERROR1` (`RERAM_CIM_32x32.v` l.60-61): error bit 2 cannot be read
from fabric logic.

### One-block engine (retired)

History: `x2_engine.v`, its 4-bit wrapper and `x2c sim engine1` were removed in G63; the two-block engine below
has the same column rule. Its recorded runs still check the engine's Python model (`tests/test_x2.py`).

With the bridge alone, every X2 COMPUTE result goes back to the host, which does the shift/sign/add. The engine does
that on the fabric. `hardware/rtl/x2_engine.v` takes the packed command stream through the same 12-bit host
port as the bridge, and every COMPUTE count goes straight into an on-fabric 32-bit accumulator (`acc +/- count << shift`,
the recombiner's `x2_acc_step` arithmetic). The host only reads finished partial outputs. Only row folds (layers with more
than 32 inputs per output) are still added on the host.

#### How a column finds its accumulator
The packing (src/x2c/compiler/x2.py, x2.place_groups) starts every block on a multiple of CPW columns, so the
column number alone decides everything:

| | formula | 4-bit cells | 1-bit cells |
|---|---|---|---|
| CPW (cells per weight) | 2 * ceil(8 / CELL_BITS) | 4 | 16 |
| accumulators per tile | 32 / CPW | 8 | 2 |
| accumulator | col / CPW | | |
| negative bank | col % CPW >= CPW/2 | | |
| shift | (col % (CPW/2)) * CELL_BITS + slice * SPLIT | SPLIT 4 | SPLIT 8 |

`x2c.commands.sim_engine1.engine_layout` refuses any placement that breaks the alignment.

#### Host pins (33 of 36)
clk, rst, cmd_data[11:0], cmd_hi, cmd_strobe, cmd_ready (as in the bridge), slice, acc_clear, idle,
acc_sel[2:0], byte_sel[1:0], acc_byte[7:0]. Host loop per (position, tile): `acc_clear`, then for each input slice set
`slice` and stream the COMPUTE beats, wait for `idle`, read the accumulators byte by byte.

#### Results
Simulation (1-bit cells, BM behavioral X2 wired like the chip, 2 positions, seed 2026):

| layer | tiles | reads | cycles | = engine model | output = NumPy |
|---|---|---|---|---|---|
| conv | 4 | 16 | 374493 | yes | yes |
| dw | 4 | 16 | 135202 | yes | yes |
| pw | 8 | 32 | 238518 | yes | yes |
| fc | 5 | 20 | 309281 | yes | yes |

Also PASS with seeds 11, 222, 3333 and 3 positions.

Chip builds (FABulous flow, 12 MHz target, nextpnr estimate):

| design | logic cells | RERAM blocks | Fmax | V0 audit |
|---|---|---|---|---|
| x2_engine (1-bit) | 390 | 1 of 2 | 17.5 MHz | 9592/9592 |
| x2_engine_4bit | 894 | 1 of 2 | 11.2–12.4 MHz (borderline, varies by placement seed) | 22335/22335 |

4-bit is checked for size and timing, and in Python (engine rule rebuilds NumPy exactly), but cannot be simulated
on the chip: the chip's X2 commands only SET/RESET 1-bit cells.

#### Finding: clock-to-output race in simulation
The BM behavioral model updates its outputs with blocking assignments at the rising edge. Fabric logic that samples
at the same edge raced it and sometimes missed a result (the pw layer failed). The real macro has a clock-to-output
delay, so `hardware/verify/RERAM_CIM_32x32_sim.v` passes all 32 outputs through `assign #1`. Bridge results are unchanged by it
(identical to the recorded bridge runs).


### Two-block engine: `x2c sim engine2`

A1's fastest schedules program one X2 block while the other computes, but the one-block engine drives only one block.
`hardware/rtl/x2_engine2.v` drives both. It has the same column rule, the same command format, and per-block
accumulator banks.

#### Pins (35 of 36)
- `clk`, `rst`, `cmd_data[11:0]`, `cmd_hi`, `cmd_strobe`, `acc_clear`
- `cmd_ready[1:0]` and `idle[1:0]`: one each per block, so the host feeds one block while the other is busy
- `acc_sel[3:0]`: bit 3 picks the block's bank for reading and clearing
- `byte_sel[1:0]` and `acc_byte[7:0]`

The high command beat carries the block (`cmd_data[11]`) and the input slice (`cmd_data[10]`) in bits that were unused,
so the old `slice` pin is gone.

#### Correctness points
- **Results** from the two blocks can arrive in the same clock. A round-robin arbiter grants one and holds the other
  with `RESULT_READY`. The BM model keeps a result stable until it is accepted (behavioral `.sv` l.365, l.690).
- **Slice of a result:** the slice of the command its block accepted last. The model takes no command while a result
  is pending (`o_ready = !busy && !result_valid`, l.533).
- **Accumulate pipeline:** decode+shift, read, add+write. A result for the accumulator being written in the same clock
  is forwarded; neighbouring columns share an accumulator.

#### Measured (BM behavioral X2, 1-bit cells; `x2c sim engine2 --sim`)

| layer | tiles | one block | two blocks | latency cut | predicted cut | model error |
|---|---|---|---|---|---|---|
| conv | 4 | 374,437 | 172,450 | 53.9 % | 53.9 % | ≤ 0.01 % |
| dw | 4 | 135,146 | 68,315 | 49.5 % | 49.5 % | ≤ 0.03 % |
| pw | 8 | 238,406 | 122,496 | 48.6 % | 48.6 % | ≤ 0.04 % |
| fc | 5 | 309,211 | 174,880 | 43.4 % | 43.4 % | ≤ 0.02 % |

- Both layouts reproduce every accumulator (the engine rule) and NumPy exactly.
- "Predicted" is `x2c.compiler.x2_schedule.simulate`, the model A1 uses, fed with each run's exact command counts.
- So A1's two-block assumption is a measured result, not an assumption.

#### Chip builds (`x2c build --example x2_engine2` / `x2_engine2_4bit`)

| design | logic cells | X2 | Fmax (nextpnr, 12 MHz target) | V0 audit |
|---|---|---|---|---|
| x2_engine2 (1-bit, the deployment engine) | 710 / 2160 | 2 / 2 | 16.7 MHz (chip e0790eb); 17.1 MHz (chip 7afd1c3) | 18177/18177; 18220/18220 |
| x2_engine2_4bit (software setting) | 1790 / 2160 | 2 / 2 | 15.3 MHz (chip e0790eb); 15.2 MHz (chip 7afd1c3) | 47451/47451; 47582/47582 |

The first version failed 4-bit timing at 7.8 MHz: an accumulator multiplexer and a 32-bit adder in one clock. The read
stage with forwarding fixed it. 4-bit is size- and timing-checked only, because the chip's X2 model computes 1-bit cells.

### The design that goes to the chip: `x2_engine3`

`hardware/rtl/x2_engine3.v` = the engine above (1-bit cells) + one **operations unit** (`x2_unit`) for everything after the crossbars.
Python model and plan: `src/x2c/compiler/efpga.py`. Everything runs through one multiplier in **passes**:

    acc = s + c[k]                         32 bits, wraps                       s: a crossbar sum, a byte << 20, or the slot's sum
    r   = (acc x M[k] + 2^30) >> 31        TFLite's first rounding              4 steps of 32 x 8 bits
    t   = (r + 2^(e-1) - [r < 0]) >> e     TFLite's second rounding             e = e[k]; FULLY_CONNECTED (once = 1): one rounding
    y   = table[limit(zo + t)]             zero point, INT8 limits, activation

| Command | What it computes | Clocks |
|---|---|---:|
| FIN | a crossbar sum to the finished value: one pass | 19 + shift |
| SUM | a crossbar sum + c[k]: a part of a split sum added to the parts before it; 4 bytes come back and go into c[k] for the next part | 5 |
| ADD, SUB | three passes: both inputs to a common scale, then their sum to the output's scale | about 60 |
| LUT | y = table[x]: every operation with one input that changes (a MUL by a fixed number, too) | 1 |
| MAX1, MAX | the largest value so far | 1 |
| MAC1, MAC | the slot: adds up (a - za) x (b - zb); FIN with argument 16 finishes that sum | 1 |

(shift = (e-1) / 4 + (e-1) mod 4 clocks.) A command is one or two strobes on the engine's own pins with `op_sel` = 1, the 36th pin;
the header of the Verilog file lists them. The numbers of 16 filters (c, M, e), the table and the zero points are memories that the
host fills, so the bitstream is the same for every model.

Inside are two circuits that agent A2 wrote (`agent_store/a2`): the table memory `table8`, and in the **slot** `matmul8`. Without it
`matmul8_blank.v` keeps its place and synthesis removes it.

**Softmax, top-k and the end of a detection model have no circuit of their own.** They are programs of the commands above
(`src/x2c/compiler/efpga_programs.py`; their text is in `efpga_numbers.json`). The memory outside only sends bytes and keeps answers; the
commands are the same whatever the values are.

| Program | Steps | Clocks |
|---|---|---:|
| `softmax` (a row of n) | the largest value (MAX); d = how far each value is below it (SUB); exp(-d) as 31-bit whole numbers, one byte at a time from a table, added up (LUT, MAC, SUM) = S; 1/S bit by bit: try a bit of M, FIN says if S x M still fits (31 rounds); the answer for each of the 256 possible d (FIN); one LUT per value | 46,636 for n = 400 |
| `topk` | one round for every value a byte can have, 127 down to -128: the table says 1 for it, MAC counts, the count is the place in the list. Equal values keep their order, as in TFLite | 2,816 per value |
| `lookup` | a byte from an index: one table for every value of its high byte | 2 per value and table |

Indexes and real numbers stay what they come from: DEQUANTIZE is the same byte, and an index is an index. What the model computes from
one of them (a remainder, a scale, a comparison) is a function of that one value, so `efpga.Numbers` works it out for every value it can
have and the eFPGA reads it from a table when a byte is needed again. Index arithmetic that gives every index back unchanged
((i + n) mod n) is nothing to do.

| Check | Result |
|---|---|
| the arithmetic vs TFLite, all of YOLO26n's values | 102 layers (17,505,600) and 45 operations (5,544,800): 0 differ |
| Verilog vs the Python model: random layers, exact halves in both roundings, INT32 extremes, the clock count of every command, the three programs (`tests/test_efpga.py`) | exact; 5 planted bugs each caught |
| chip build, slot empty | 1,521 of 2,160 cells, 26 of 36 RAM, 4 of 18 multipliers, 36 of 36 pins, 16.9 MHz (needs 14) |
| chip build, A2's `matmul8` in the slot | 1,708 cells, 5 multipliers, 14.39 MHz at the first placement (its first version needed 8; `efpga.build` takes the first that reaches 14) |
| A2's `matmul8`: a formal proof against the rule in one sentence | right for every input and every sequence of clocks; a planted bug for one single pair of numbers is caught |
| the real bitstream on the simulated chip (`x2c flow --hardware`), a sample | 7,437 of 7,437 answers right, softmax and top-k with every step in between |
| the real bitstream on the simulated chip, [all of YOLO26n](#the-whole-model-on-the-simulated-chip) | 102 layers and 45 operations, 23,050,400 of 23,050,400 values right |

**The two crossbars are not interchangeable.** To nextpnr they are the same kind of block, and in the first build it put the design's
crossbar 0 on the chip's crossbar 1. The engine alone cannot notice (it writes and computes on the same one), but the weights come in
from outside, by the crossbar's own port: every sum was 0. The simulated chip caught it. The chip build now holds each at its own
place (`BEL`, `efpga.sources`), and `hardware_files.swapped` reads the placed design.

### The conv epilogue on the chip: `x2_engine2_epi`

(The first step towards the design above; it finishes only sums that come from one tile. Kept as a verified reference.)


After a conv the host finishes every X2 sum: add the offset and bias, TFLite's per-channel requant, then SiLU. The
epilogue does this on the eFPGA, so the host reads **one finished INT8 byte per output instead of a 4-byte sum**.

**Only where one tile holds the whole sum.** An output's sum is split over ceil(C/groups x R x S / 32) tiles ("row
folds", added by the host in `chip_program.rebuild`). With more than one fold the chip never holds the complete sum,
and storing partial sums on the chip is not possible: YOLO26n has up to about 100,000 output positions per layer, and
the 36 RAM blocks hold 144 INT32 values. YOLO26n (`x2c eval epilogue`): 16 of 102 convs fit, 11 of them followed by
SiLU, 25.1 % of all conv output values (the big early layers). The small MobileNetV2: all 17 layers fit.

**The arithmetic** (`src/x2c/compiler/program.py`):

| step | operation | why it is cheap |
|---|---|---|
| add | acc = sum + c[k]; c = -(128 + zp_in) x sum(w) + bias | 8-bit adder, one byte per clock as the sum's bytes arrive |
| requant | r = (acc x M + 2^30) >> 31, then (r + 2^(e-1) - [r < 0]) >> e | TFLite's double rounding without branches; the multiply is 32 x 8 per clock (multiplier blocks), the shift one bit per clock |
| element-wise op | y = table[x + 128] | after requant, SiLU (TFLite's LOGISTIC then MUL) depends on x alone: 256 bytes per layer, made by running the model's own two ops on every input; ReLU, ReLU6 or no activation are tables too |

The add-and-shift requant equals TFLite's C code. It is proved for every 64-bit product and every shift 0..31 (Yosys
SAT, `hardware/verify/epilogue_requant_equiv.v`, in `x2c formal`, where a broken copy must give a counterexample), and
also tested on 3,020,706 cases.

**The hardware.** `hardware/rtl/x2_epilogue.v` takes about 24 + e clocks per value (at most one carry chain per clock). Its settings are inferred
memories that the chip flow maps to RAM_32x4_2R_1W blocks: the table (256 x 8), c and M (16 accumulators x 4 bytes
each), e (16 x 5) and zo. They are loaded per layer (table, zo) and per tile (c, M, e of its 16 accumulators).
`hardware/rtl/x2_engine2_epi.v` puts it behind the 4-bit two-block engine with 36 of 36 pins:

| op_sel | strobes | does |
|---|---|---|
| 0 | any | the engine, unchanged |
| 1 | yes | a load: low beat = data, high beat = field (cmd_data[11:10]) and address; the engine sees no strobe |
| 1 | no | reads accumulator acc_sel itself and runs the epilogue for it; cmd_ready[0] = finished, acc_byte = the value |

**Checks:**

| check | result |
|---|---|
| the operator's arithmetic vs TFLite: conv then LOGISTIC + MUL, conv with no activation, ReLU (fake layers) | exact |
| Verilog vs the Python model in Icarus: random multipliers, both rounding stages exactly half-way (both signs), values just past INT8, INT32 extremes, gaps between bytes | 5136/5136 values; 9 planted bugs each caught (409-3874 values differ) |
| the combined design through its 36 pins (engine stand-in): loads, finished reads in any order, the same accumulator twice, raw reads | exact; it caught a stale "finished" flag in the first clock of op_sel (fixed) |
| YOLO26n's 16 fitting convs vs TFLite (`x2c eval epilogue`, bus image) | 16/16 layers exact, 4,392,000 values |
| the add-and-shift requant, every input (`x2c formal --part spec`) | proved; the broken copy gives a counterexample |
| Verilator lint of both new designs | clean |
| chip build, 4-bit engine + epilogue (`x2c build --example x2_engine2_epi`) | **does not fit**: 2419/2160 logic cells (RAM 26/36, multipliers 4/18, pins 36/36) |
| chip build, 1-bit engine + epilogue (`x2c build --example x2_engine2_epi1`) | **fits, 17.36 MHz**: 1378/2160 logic cells, RAM 26/36, multipliers 4/18, pins 36/36, V0 audit 37602/37602 bits |

**Timing, found in three builds.** The first build of the 1-bit design ran at 9.97 MHz. Splitting the multiply,
the rounding add and the clamp into a clock each gave only 10.45 MHz, because the slow path was elsewhere. nextpnr's
report showed it starting at the byte counter `j`: `a[8*j +: 8] <= ...` makes Yosys build the offset 8 x j as a 32-bit
sum, giving a 33-bit carry chain and 7 levels of write decode, just to pick one of 4 bytes. A `case` on j fixed it:
17.36 MHz, and 154 fewer cells. The 4-bit build went from 2601 to 2419 cells with the fix: still over 2160.

**Finding: by itself the epilogue saves little for a YOLO-size model** (`x2_engine3` therefore also adds the parts of split sums):
1. Beside the 4-bit deployment engine (1790 of 2160 cells) it does not fit (2419 cells); beside the 1-bit engine it does (1378
   cells, 17.36 MHz).
2. It cuts YOLO26n's read-back per image by only **3.8 %** (351.0 MB to 337.8 MB). Read-back is dominated by the big
   convs whose sums are split over 2 to 72 tiles; each tile's partial sum must come back as 4 bytes, and the epilogue
   cannot help there. (An earlier estimate of about 19 % counted values, not row folds, and was wrong.)

Where it does pay: a model whose layers fit one tile, like the small MobileNetV2 (all 17 layers). There every output
comes back as 1 finished byte instead of 4, and the host does no requant or activation work. A crossbar with more rows,
or on-chip storage for partial sums, would let it reach the big convs too.

### Real layers end to end: `x2c sim layers`

For each matrix layer of the real tiny MobileNetV2 (shapes from the compiler's IR), it runs IR layer → pack → two-block schedule →
engine → NumPy:
- **4-bit (project setting):** packed and run in Python with the ASSUMED 4-bit cell rule (`count = Σ pwm × level`), then
  compared exactly with NumPy. That rule is the `cell_compute_4bit` entry in `src/x2c/chip/x2.py`, still `missing`,
  because the chip's X2 model has no 4-bit cells.
- **1-bit (what the chip's X2 model computes):** simulated in Icarus on `x2_engine2.v`, all tiles on one block and then
  alternating over both blocks. Every output is compared with NumPy, and measured cycles with the schedule model.
- **Weights:** random INT8, seeded by layer name, because the compiler artifact gives shapes, not trained weights.
  `--weights file.npz` swaps in real ones.
- **Inputs:** random UINT8 patches for `--positions` output positions (a slice of the layer, default 2).
- **Size limit:** layers needing more than `--max-tiles` 1-bit tiles (default 16) are listed as skipped, never silently left out.

#### Results on shapes like tiny MobileNetV2 layers

| shape K,C,R,S,g | 4-bit tiles | 4-bit exact | 1-bit tiles | one block | two blocks | cut | model error |
|---|---|---|---|---|---|---|---|
| 16,3,3,3,1 | 2 | yes | 8 | 791,563 | 375,909 | 52.5 % | 0.013 % |
| 16,16,3,3,16 | 6 | yes | 8 | 272,101 | 135,156 | 50.3 % | 0.038 % |
| 24,16,1,1,1 | 3 | yes | 12 | 720,257 | 350,108 | 51.4 % | 0.023 % |
| 10,32,1,1,1 | 2 | yes | 5 | 579,061 | 317,516 | 45.2 % | 0.010 % |

All 1-bit outputs are exact in both layouts.

#### Real tiny MobileNetV2: all 17 layers (`x2c sim layers --sim`, needs BMsemi_Model)

| layer | K,C,R,S,g | 4-bit tiles | 4-bit exact | 1-bit tiles | one block | two blocks | cut | model error | sim exact |
|---|---|---|---|---|---|---|---|---|---|
| features_0_0 | 8,1,3,3,1 | 1 | yes | 4 | 127,265 | 60,176 | 52.7 % | 0.035 % | yes |
| features_1_conv_0_0 | 8,8,3,3,8 | 3 | yes | 4 | 124,561 | 63,204 | 49.3 % | 0.035 % | yes |
| features_1_conv_1 | 8,8,1,1,1 | 1 | yes | 4 | 115,926 | 55,416 | 52.2 % | 0.038 % | yes |
| features_2_conv_0_0 | 16,8,1,1,1 | 2 | yes | 8 | 250,086 | 123,594 | 50.6 % | 0.042 % | yes |
| features_2_conv_1_0 | 16,16,3,3,16 | 6 | yes | 8 | 261,881 | 135,157 | 48.4 % | 0.040 % | yes |
| features_2_conv_2 | 12,16,1,1,1 | 2 | yes | 6 | 343,164 | 179,992 | 47.5 % | 0.022 % | yes |
| features_3_conv_0_0 | 24,12,1,1,1 | 3 | yes | 12 | 559,369 | 279,875 | 50.0 % | 0.029 % | yes |
| features_3_conv_1_0 | 24,24,3,3,24 | 8 | yes | 12 | 421,466 | 209,239 | 50.4 % | 0.119 % | yes |
| features_3_conv_2 | 12,24,1,1,1 | 2 | yes | 6 | 529,237 | 251,675 | 52.4 % | 0.014 % | yes |
| features_4_conv_0_0 | 24,12,1,1,1 | 3 | yes | 12 | 537,834 | 274,400 | 49.0 % | 0.030 % | yes |
| features_4_conv_1_0 | 24,24,3,3,24 | 8 | yes | 12 | 420,006 | 203,099 | 51.6 % | 0.039 % | yes |
| features_4_conv_2 | 16,24,1,1,1 | 2 | yes | 8 | 698,709 | 353,937 | 49.3 % | 0.015 % | yes |
| features_5_conv_0_0 | 32,16,1,1,1 | 4 | yes | 16 | 983,454 | 498,683 | 49.3 % | 0.023 % | yes |
| features_5_conv_1_0 | 32,32,3,3,32 | 11 | yes | 16 | 574,481 | 285,265 | 50.3 % | 0.039 % | yes |
| features_5_conv_2 | 16,32,1,1,1 | 2 | yes | 8 | 952,038 | 470,920 | 50.5 % | 0.011 % | yes |
| features_6_0 | 32,16,1,1,1 | 4 | yes | 16 | 937,099 | 498,831 | 46.8 % | 0.024 % | yes |
| classifier | 10,32,1,1,1 | 2 | yes | 5 | 589,646 | 318,125 | 46.0 % | 0.069 % | yes |

- 2 output positions per layer.
- Weights are random INT8 (seeded); 4-bit uses the ASSUMED cell rule.
- The 1-bit runs use the BM behavioral X2. None of this is silicon.

### X2 facts and the project clock

#### Every X2 and chip number that silicon has not confirmed: `src/x2c/chip/x2.py`
| fact | value | status | used by |
|---|---|---|---|
| cell_bits | 4 | decision (project, 2026-11-13) | hardware_config, cells per weight |
| clock_mhz | 14.0 | decision (below) | chain timing check, schedule µs |
| program_cycles_per_cell | 365 | measured (engine sim fit) | schedule costs |
| mvm_cycles / beat_cycles | 511 / 3 | measured (same fit) | schedule costs |
| blocks | 2 | model (bel.txt) | hardware_config |
| cell_compute_4bit | — | **missing**: the chip's X2 model has no 4-bit cells | 4-bit packing, 4-bit engines |
| silicon_variation | — | **missing** | (a noise model would go in src/x2c/chip/x2.py) |
| error_bits_exposed | 2 | model (primitive has ERROR0/1 only) | — |

**To add a number later,** put it in `config/x2_overrides.json`; there's no code to edit:
```json
{"program_cycles_per_cell": {"value": 410, "status": "measured", "source": "bench test, chip #3"}}
```
- Every consumer reads `x2_facts.value()`, so the override is used at once, and reports list it as `overridden_by`.
- A malformed file, an unknown name, or a missing status or source is rejected, never ignored.
- A `missing` fact raises `FactMissing`, naming the file to fill in, if anything tries to use it.
- A brand-new kind of fact is one entry in `FACTS`.

#### The project clock: 14.0 MHz
This is the highest clock every chip design meets, with a little margin. The repo's nextpnr recipe sets no target of its
own (it only compares against nextpnr's built-in 12 MHz), so the project clock is ours to choose.

| design | nextpnr Fmax |
|---|---|
| x2_engine2_4bit | 15.31 MHz (sets the clock) |
| x2_engine2 | 16.67 |
| x2_engine | 17.51 |
| add8_sat | 42.19 |
| relu8 | 151.52 |

- requant_i32_i8 has no register-to-register path through its hard multiplier, so nextpnr gives it no Fmax.
- The chip chain judges timing against 14.0 MHz, not nextpnr's 12 MHz. A design at 13.9 MHz is UNVERIFIED even
  though nextpnr prints PASS.
- A1's schedules report `latency_us` at this clock: tiny MobileNetV2 is about 3,557,161 cycles ≈ 254 ms per inference
  with the best schedule (an upper bound on programming).
- A faster clock needs the 4-bit two-block engine pipelined further; then change `clock_mhz` (or override it).

#### The chip toolchain: `src/x2c/chip/flow.py`
An older Yosys earlier on `PATH` (for example 0.66) fails on the chip's synthesis options (`synth: syntax_error`). So:
- `run_flow` puts the folder of the Python running x2c (the project's `.venv`, with fasm) and
  `~/tools/chip/oss-cad-suite/bin` first on `PATH`, when they exist. `CHIP_PY` and `CHIP_CAD` override them.
- It refuses a Yosys older than 0.70 with a clear message.
- With the suite in `~/tools/chip/oss-cad-suite` (or `CHIP_CAD` pointing at it), no `export PATH=...` line is needed
  before `x2c build`.

## The chip: profile, flow and bitstream audit

Where every chip number comes from, how a design becomes a bitstream, how the bitstream is audited, and the signed-multiplier fix.

- [Chip profile: `x2c chip profile`](#chip-profile-x2c-chip-profile)
- [Chip flow: `x2c build`](#chip-flow-x2c-build)
- [V0 bitstream audit: `x2c audit`](#v0-bitstream-audit-x2c-audit)
- [Signed multiplies on the hard multipliers](#signed-multiplies-on-the-hard-multipliers)
- [The FABulous demo fabric (before the chip repo)](#the-fabulous-demo-fabric-before-the-chip-repo)

### Chip profile: `x2c chip profile`

`config/chip_profile.json` describes the real BM Labs chip, derived from the chip repo `sky130-reram-fpga`
(cloned inside the project folder, with submodules). No chip number is typed by hand. `x2c chip config` turns the
profile into `config/hardware_config.json` for A1 ([deploy.md](guide.md#the-partition-on-the-chip)).

#### Rules
- The chip repo is a read-only input, like `BMsemi_Model`. Code only opens its files with `"rb"`.
- `x2c chip profile` fingerprints every file in the repo (path, size, mtime) before and after
  the run and fails if anything changed.
- Text is LF-normalised before hashing, so Windows (CRLF) and Linux (LF) checkouts of the
  same commit give the same `input_digest` and the same JSON.
- Builds of chip designs go to `chip_build/<design>/`, never inside the repo.

#### Where each number comes from
| Profile field | Source file in the chip repo |
|---|---|
| `fabric.grid`, `fabric.resources`, X2 sites, IOBUF sites | `user_designs/fabrics/classic_fabric_reram/macro/sky130A/fabulous/.FABulous/bel.txt` |
| `x2.config_bits_per_block`, `x2.config_fields` | same folder, `bel.v2.txt` (CFG entries of the X2 BEL) |
| `io.*` pins | `user_designs/fabrics/classic_fabric_reram/constraints.pcf` |
| `x2.buses`, `x2.parameters`, `x2.rows/cols` (= 2^width of ROW/COL_INDEX) | `ip/extra-tiles/primitives/RERAM_CIM_32x32/yosys/primitives/RERAM_CIM_32x32.v` |
| `x2.behavioral_model` (modes, delays, result format) | `ip/sky130_bmlabs_reram/verilog/behavioral/sky130_bmlabs_reram__cim32x32.sv` |

#### Cross-checks (the build fails if the repo disagrees with itself)
- X2 count = number of X2 sites.
- Bitstream config fields and widths = the primitive's parameters and widths (93 bits = 16+16+16+16+10+10+7+2).
- Behavioral-model result format width (2+5+14) = primitive `RESULT_DATA` width (21).
- Every pin in `constraints.pcf` sits on an IOBUF site.

#### Not in the repo (still a team answer)
- How INT8 activations/weights map to the 8-bit PWM input, and the 14-bit count back to an output value.
- What values to choose for the eight X2 parameters.
- Analog effects (the behavioral model does not simulate them).

#### Commands
```console
x2c chip profile           # write the profile
x2c chip profile --check   # exit 1 if it is stale
uv run pytest -q tests/test_chip.py
```

### Chip flow: `x2c build`

`x2c build` builds any Verilog design for the real chip (`classic_fabric_reram`) with the chip
repo's own recipe (`user_designs/makefile.include`, unchanged), in `chip_build/<name>/`, and writes
`flow_report.json`. It is the hard check behind A1's choices and the source of real failures for A3.

#### Steps
1. Copy the RTL to `chip_build/<name>/rtl/`, write a Makefile that includes the repo recipe.
2. `make synth`, then read the top module's ports from the netlist.
3. **Pin budget**: one IOBUF site per port bit; the fabric has **36**. (The `all[...]` names (36 since chip 7afd1c3, 28 before) in
   the repo's `constraints.pcf` are example assignments only, as the team confirmed.) Over budget
   -> stop with `pin_budget_exceeded`: the operator needs a narrower transfer protocol
   (serialised or multiplexed), which costs extra transfers.
4. Write `design.pcf` (port bits -> IOBUF sites in site order), `make pnr bitstream hex`.
5. Checks: device utilisation (used/available per primitive), every pin really constrained,
   FASM not empty, bitstream size = what the frame layout implies (35,304 bytes).

#### Failure causes (for A3)
`failure = {stage, cause, evidence}`; `cause` comes from fixed rules and is `unknown` when no rule
matches (never guessed). `RULE_EVIDENCE` in `src/x2c/chip/flow.py` records which rules were checked on
real tool output: all except `routing_failed` and `bitstream_size_mismatch`.

Two real tool behaviours found while calibrating:
* nextpnr places a pin that has no constraint by itself and still exits 0. The pin then sits on a
  site nobody chose, so the runner treats it as a failure (`unconstrained_io`).
* Over capacity shows up both in the utilisation table (`MACC_8x8_20: 20/18`) and as
  `no BELs remaining to implement cell type ...`.

#### Examples (`hardware/rtl/` and the small test designs in `commands/chip.py`; `x2c build --examples` checks each gives the expected result)
| Example | Expected | Why |
|---|---|---|
| repo_counter (counter.v from the repo) | ok | 11 pins, 9 logic cells |
| bitslice_acc_mux | ok | shift-and-add accumulator for bit-sliced X2 weights, result read 1 byte at a time: 30 pins |
| bitslice_acc_parallel | pin_budget_exceeded | same accumulator, 22-bit result in parallel: 42 pins |
| bitslice_acc_bad | syntax_error | deliberately broken |
| missing_mod | unknown_module | instantiates a module that does not exist |
| macc_over | over_capacity | 20 multipliers, 18 MACC blocks |

The bit-slice accumulator is an example operator that illustrates the pin trade-off; it is not a
decided design.

### V0 bitstream audit: `x2c audit`

`src/x2c/chip/flow.py` runs the existing audit (`src/x2c/verification/bitstream_audit.py`) with a profile
derived from the chip repo, and the chip flow runs it as its last stage. A build is `ok` only if
the bitstream passes both audit levels.

#### Profile (every value from a repo file, cross-checked)
| Value | Chip | Source | Demo-fabric default it replaces |
|---|---|---|---|
| rows per frame | 20 | `sky130-reram-fpga/src/chip_core.sv` FABRIC_NUM_ROWS | fabric.csv rows - 2 border rows (gave 18: wrong here) |
| first row word | Y19 (`rows - 1 - Y`) | spec `ArchSpecs.IncludeBorderRows = True` | `rows - Y` |
| exact size | 35,304 bytes | `chip_core.sv` BITSTREAM_LENGTH_WORDS = 0x227A words (the chip's SPI loader) | 16,384 (simulation default) |
| frames, bits/row, header, desync | 20, 32, sync header, bit 20 | spec `ArchSpecs`, checked against `chip_core.sv` | same values |

#### Evidence
7 real chip bitstreams (counter, bitslice_acc_mux, reram_cim_32x32, x2_vendor_cfg, macc_8x8_20,
ram_32x4_2r_1w, register_file): every FASM-required bit set, no other bit set, 0 unparsed lines.
With the demo layout, the same bitstreams miss 40-90% of their bits.

Tests (`tests/test_chip.py`) flip one `TDC_TIME_OUT` bit in a real bitstream: the
structural level still passes (known limit), the decode level reports exactly 1 missing bit and names
`TDC_TIME_OUT`. A stray extra bit is reported as unexplained.

#### Safety
`bitStreamSpec.bin` is a pickle. It is loaded with an unpickler that refuses every class or function
reference, so only plain data can come out of it (checked: the file contains none).

### Signed multiplies on the hard multipliers

#### The problem
The chip has 18 hard multiplier blocks (MACC_8x8_20). Each one multiplies two **unsigned** 8-bit numbers and adds a 20-bit
`C` (tile RTL `ip/fabulous-tiles/primitives/MACC_8x8_20/fabulous/MACC_8x8_20.v`: `product = OPA * OPB`,
`sum = product + C`).

Yosys splits a wider multiply into 8x8 pieces and marks the pieces that hold a sign bit "signed". The adapter between
Yosys and the block, `ip/fabulous-tiles/primitives/MACC_8x8_20/yosys/techmap/MACC_8x8_20_map.v` (mole99/fabulous-tiles @
0651993f), ignores that mark. So a negative piece is read as a large positive number, like
`np.int8(-3).view(np.uint8) == 253`. It also wires bits 7..0 even when a piece is narrower, which leaves undefined bits.

#### The fix
`hardware/rtl/MACC_8x8_20_map_signed.v` is a copy of that adapter with two changes:
1. The operands are zero-extended to 8 bits (no undefined bits).
2. Signed pieces get a correction through the block's own `C` input. A W-bit operand with sign bit m is
   `unsigned - m*2^W`, so
   `a*b = a_u*b_u - am*(b_u << AW) - bm*(a_u << BW) + am*bm*2^(AW+BW)`.
   The block still computes `a_u*b_u + C`; the correction is `C`. For unsigned pieces `C = 0`, as in the original.

`src/x2c/chip/flow.py` puts it into the Makefile it generates in `chip_build/<design>/`. That file is ours; the line comes
after the repo recipe is included, so it wins:
```make
MULTIPLIER_MAP_PATH := -multiplier-map <project>/hardware/rtl/MACC_8x8_20_map_signed.v 8 8 2 2 12
```
Before each build, `chip_flow` checks that `user_designs/makefile.include` still has exactly
`MULTIPLIER_MAP_PATH = -multiplier-map ../../../../ip/fabulous-tiles/primitives/MACC_8x8_20/yosys/techmap/MACC_8x8_20_map.v 8 8 2 2 12`.
If the repo changes it, the build stops with "re-check ... before building", so nothing is overridden silently.
Each `flow_report.json` records `multiplier_map` (which file, what it replaces, why).

#### Evidence

| check | repo map | corrected map |
|---|---|---|
| the adapter alone, every width 1..8, both signednesses, 3 result widths (3,121,200 products), on the **real tile RTL** | 2,674,222 wrong | **0** |
| synthesized netlist, 16x8 unsigned (453,632) | 0 | 0 |
| synthesized netlist, 16x8 signed (453,632) | 339,210 | **0** |
| synthesized netlist, 8x16 signed (409,344) | 306,017 | **0** |
| synthesized netlist, 16x16 signed (196,572 incl. edge rows), 4 blocks both | 114,404 | **0** |
| requant through the chip chain (485 vectors) | 219 wrong, FAIL | **PASS**, 134 LC, 4 MACC, V0 3549/3549 |
| all 15 chip examples: status, LC, MACC, V0 bits | | **identical** to before |

The fix costs no extra logic cells for requant: the correction terms fold into the block's `C` input. Timing through a
hard multiplier is not reported: nextpnr found no register-to-register path in requant.

**Upstream:** checked on 2026-11-17, the latest `mole99/fabulous-tiles` (`4fcdd52`) still has the same map file, unchanged
since it was added; Yosys only passes the map through (`synth_fabulous -multiplier-map`), and FABulous ships no map of its
own for this block. The corrected adapter is the fix the upstream map needs; once it is fixed upstream, the override can be removed.

### Before the chip repo: the FABulous demo fabric

Before the chip repo was the target, the chain ran on FABulous's own demo fabric (FABulous 2.2.0, OSS CAD Suite 2026-06-25).
That flow and its commands were removed once the chip flow covered it; the V0 decoder's tests still use the recorded demo
bitstream (`fabulous_demo/` in `tests/fixtures.zip`).

## The agents

A1 (mapping and schedule), A3 (failure diagnosis) and A4 (verification) on the chip. The LLM proposes; code decides.

- [How the agents run](#how-the-agents-run)
- [A1: the X2 schedule](#a1-the-x2-schedule)
- [A3: chip failures](#a3-chip-failures)
- [A4: the verification agent on the chip](#a4-the-verification-agent-on-the-chip)

### How the agents run

The agents run on OpenAI's [Agents SDK](https://github.com/openai/openai-agents-python). The models are reached through
[OpenRouter](https://openrouter.ai): one key, an OpenAI-compatible API, many models (`qwen/qwen3-coder` by default).
`src/x2c/agents/llm.py` is the only file that imports the SDK.
- The SDK runs the loop (model, tool calls, model ...). Each agent gives it a system prompt, its tools (our JSON tool
  schemas, the same ones Groq and the stand-ins use) and an **end-of-turn check**.
- Only the agent's own tools are offered. The SDK's tracing, which would send each run to OpenAI's trace dashboard, is
  switched off.
- **End-of-turn check:** when the agent ends its turn with a final answer, code decides whether it may stop. If not, the
  agent gets the reason as the next message and must continue. The checks:
  - A3: it read the evidence first, answered with one JSON object with every key, and chose a cause from the menu
    (at most 2 send-backs). Whether that cause is supported by the evidence is still decided by code after the run.
  - A2 (test before submitting: `test_verilog` compiles a draft and shows expected vs got on inputs A2 chooses,
    or on a default set drawn with another seed than the checker's; free, up to 10, never a submission): the Yosys-vs-NumPy checker passed one of its submissions, or no submission is left (at most 3 send-backs). The
    Verilog is saved only after a checker pass; what the model says about its own design is never evidence.
    For mistakes models make again and again the checker adds a fix hint (`rtl_check.FIX_HINTS`), shown only when both
    the Yosys error and the submitted code match, for example `8'sd-128` (a minus after the base: write `-8'sd128`).
    A hint is advice in the send-back; it never changes the verdict. `--suite bench` gives A2 bigger blocks with
    registers and memory (ALU, multiply-accumulate, FIFO), checked by simulating the Yosys gate netlist cycle by cycle
    (see [verification.md](internals.md#clocked-designs-the-bench-suite-x2c-agent-a2---suite-bench)).
    When A2 fails a design, its last attempt is kept in `reports/a2_failed/<op>.v` (marked NOT VERIFIED, never in the
    output folder) and the first mismatches are in the report, so a model mistake can be told from an unclear spec.
    First diagnosis (2026-11-24, qwen/qwen3-coder, fifo4x8 failed in 4 of 4 runs): its design (1) drove `empty`/`full`
    from two places, which Yosys's optimisation had silently "resolved" (the strict check now runs right after `proc`,
    with a hint); (2) made `count` go UP on a push and a pop in the same cycle (two nonblocking assignments, the last
    wins); (3) registered `dout`, one cycle late, although the spec asked for the oldest entry at once (the spec now
    names this "first-word fall-through"). The feedback now shows up to 8 mismatches, round robin over the wrong outputs
    (every wrong output at least once), with the 3 cycles before each. (A first version showed only 2 per output, which
    cut the one-output ALU's feedback from 6 examples to 2; Qwen then failed alu8 in 2 of 3 runs, so it was changed.)
    The spec is frozen after these changes: it is not tuned further to make a model pass.
  - A1: the validator accepted its last assignment (`validate_partition`) and, on the chip, its last schedule
    (`validate_schedule`) (at most 2 send-backs). Code still keeps the LLM's plan only if it is legal, and its schedule
    only if it is at least as fast as code's best.
  - A4 (verification agent): the full standard suite ran (default arguments, never fewer tests) and, if it failed,
    `get_failures` was read (at most 2 send-backs). The facts in the result are still recomputed from the reports.
  - A4 (test planner): `coverage_gaps` was called first, at least one spec was accepted and no coverage class is left
    open (at most 2 send-backs). The Python oracle and the replay against every bug are code, as before.
- Models: OpenRouter names, `BM_LLM_MODEL` or `--model` (default `qwen/qwen3-coder`), then `BM_LLM_FALLBACKS`
  (none by default; for example `deepseek/deepseek-v3.2`). The next model is tried when one is busy (5xx) or rate limited
  (429); a model that does not exist (404) is skipped for the rest of the run. A wrong or missing key is raised, not hidden.
- **Content-filter refusals (403 "blocked by content filter"):** OpenRouter sends each request to one of several hosts
  of the model, and some hosts filter content. The error names the host (`error.metadata.provider_name`) and why
  (`reasons`, `flagged_input`); both go to the agent's log. The request is retried once with that host skipped
  (`provider.ignore` in the request body, OpenRouter's provider routing), and the host stays skipped for the rest of the
  process. `BM_LLM_IGNORE_PROVIDERS` (comma-separated host names; on GitHub a repository variable) skips hosts from the
  first request. When OpenRouter names no host, the model's hosts are read from OpenRouter (`GET
  /models/{model}/endpoints`, free) and tried one at a time (`provider.only` with `allow_fallbacks: false`, at most
  `BM_LLM_MAX_HOSTS`, default 4); the host that answers is printed. Only if every host refuses does the next model, then
  the agent's code, take over. Every refusal prints OpenRouter's own message, host, reasons and flagged text, or that it
  gave none. A2 writes numbers longer than 6 digits in hex (`32'sh7FFF_FFFF`, test input `"0x7FFFFFFF"`): long digit
  runs look like phone or card numbers to some filters (a likely cause of the refusals on the 32-bit operators). A refusal is
  counted like an outage in `x2c eval agents`, never as a wrong answer. Seen in GitHub run #33 (A2 stopped; before G69).
- **Cost:** each task has a spending cap, `BM_LLM_MAX_USD` (default 1.00 US dollar), checked after every model call.
  Each run prints its tokens and an estimated cost from the model's price in OpenRouter's price list (read once per
  run, no cost; a model with no known price is costed high so the cap still protects); the exact amount is on
  openrouter.ai/activity. Each request asks for at most `BM_LLM_MAX_TOKENS` output tokens (default 8000), because
  OpenRouter reserves credit for the maximum. When the credit is used up (402) or the key's own spending limit is reached
  (403), the run goes straight to the last fallback.
- **Last fallback, Groq:** when no OpenRouter model is left and `GROQ_API_KEY` is set, the task runs once more on Groq
  (`BM_GROQ_MODEL`, default `openai/gpt-oss-120b`) through `harness.plain_loop`, a small loop of ours with the same
  tools and the same end-of-turn check. With no model at all, the agent's code decides alone (A3 rules, A1 baseline,
  A2 "not verified", A4 facts from the reports).
- **No-model stand-ins:** `--llm mock` (and the pipeline) use fixed, rule-based behaviour per agent (`MockRTLLLM`
  submits the reference Verilog through the checker, `MockMappingLLM` proposes the baseline plan, ...). They are not
  models and are labelled as such; they also run through `plain_loop`.
- Key: `OPENROUTER_API_KEY` in your environment, never in a project file (it is a paid API: keep only a small
  prepaid credit in the account).
- Install: `uv sync --extra agents`. The tests use an offline stand-in for OpenRouter (`tests/helpers.py`): no key,
  no network, no cost.

Commands: A3 (`x2c agent a3 --llm openrouter`, `x2c eval a3 --llm openrouter`), A2 (`x2c agent a2 --llm openrouter`),
A1 (`x2c agent a1 --llm openrouter`) and A4 (`x2c agent a4 --llm openrouter`, `x2c eval a4 --llm openrouter`).
`--llm mock` needs no key, costs nothing and is not a real model.

**All four in one command:** `x2c eval agents --llm openrouter` runs A1, A2, A2 on the bench designs (row A2B),
`eval a3 --unseen --holdout` and `eval a4`
one after another with the same model, then prints one table with each result, its time and cost, and the total
(also saved to `reports/agents/REPORT.md`). `--model` picks the model, `--skip a3,a4` leaves agents out, and without
`--llm` it runs the no-model stand-ins for free. The Verilog it writes goes to `reports/agents/operators/`, never to
`hardware/rtl/`.

**Repeated runs:** a model can answer differently each run (A2 has scored 3/4 and 2/4 with the same model), so one run
is weak evidence. `--repeat N` (1-10) runs everything N times and adds a table with, per agent, the score that depends on
the model in every run, the total, the rate and the range: A1 legal plan, A2 operators verified, A3 the model's own
correct causes, A4 bugs caught by the generated tests. A run where an agent failed is shown as `-`. **A service outage
is not a wrong answer:** a task the model never finished because OpenRouter could not reach it (busy, unreachable, no
model left) is left out of the total and the rate, and counted in the `down` column; a run with no answer at all shows
`down`. Setting `BM_LLM_FALLBACKS` (for example `deepseek/deepseek-v3.2`) makes outages rarer. It costs N times one run. Every report is also copied to `reports/agents/history/` (date, time and model in the name), so a later
run never overwrites an earlier one.

### A1: the X2 schedule

#### The problem in one paragraph
The chip has 2 X2 blocks, and a layer needs more tiles than that (tiny MobileNetV2: 64 tiles on the chip). So tiles are
programmed, used, and replaced. Programming a tile is far slower than using it: per weight cell about 365 cycles, while an
MVM takes about 511 + 3 per row. The schedule decides which layers stay programmed, which block takes each tile, and in
what order; that decides the latency. A simple plan keeps the layer that saves the most programming resident and adds
the cycles up as if one block did everything in turn. Using both blocks, so that one programs while the other computes, can
hide much of the work. It's like prefetching the next batch while the GPU runs this one.

#### Cost model, checked against real simulations
The four one-block engine simulations ([x2.md](internals.md#the-x2-path)) fit one formula within 1.6 cycles:
`cycles = 365 x (SET + RESET commands) + 511 x MVMs + 3.1 x input beats`.
`tests/test_x2.py` re-fits it from the recorded logs on every run.
- **Programming:** every weight cell of a tile programmed once. This is an upper bound: the real count depends on the
  values, and the calibration runs used 21–29 % of it.
- **Not modelled** (listed in every result):
  - eFPGA operators between X2 layers;
  - host transfers.
- **Both blocks at once is built and measured:** `x2_engine2.v` ([x2.md](internals.md#two-block-engine-x2c-sim-engine2)) cut the latency of the 4 engine
  layers by 43–54 %, and `simulate()` predicted every run within 0.05 %. A schedule says `runs_on_built_x2_engine: true`
  only if it fits the one-block `x2_engine.v`.

#### How A1 decides
1. The LLM picks a target (X2 or fabric) for each operator. Then it may call `describe_schedule`: per-tile program and compute cycles, the
   dependencies, the legal resident sets, the policies and the baseline latency. It does not see code's own best answer.
2. The LLM calls `propose_schedule` with a resident list and a policy (`earliest_free`, `round_robin`, `single_block`),
   or an explicit `[[layer, tile, block], ...]` list.
3. `validate_schedule` decides legality and computes the cycles. It rejects:
   - a tile scheduled twice, a missing tile, or a block that doesn't exist;
   - a resident block that is also used for streaming;
   - resident tiles that fill every block while layers still stream;
   - a tile issued before the layers it depends on (dependencies are traced through the graph, so residual adds count);
   - a resident set different from the plan's.
4. `best_schedule` tries every legal resident set with every policy. The system keeps the LLM's schedule only if it is
   legal and at least as fast as code's; otherwise code's, and the report says why (for example "llm schedule legal but 89.8 % slower").
5. The final plan's `chip.resident` follows the chosen schedule, and the final plan is re-validated by `validate_partition`.

#### The fabric budget and the 36 pins (`chip/fabric.py`)
The target is frozen: `classic_fabric_reram` from mole99/sky130-reram-fpga (SKY130), at the commit in
`config/chip_profile.json`. Budget: 2160 LUT4+FF cells, 36 I/O, 36 RAM 32x4, 18 MACC 8x8/20, 2 ReRAM 32x32,
4 global buffers, 1 system reset. `check_profile` proves the numbers parsed from the chip repo are the same.

Every A1 plan carries `plan["efpga"]`, and `validate_partition` recomputes it and rejects a plan over any budget:
- **blocks:** each X2 layer needs the X2 engine and requant; an add needs `add`, a ReLU `relu`. Their resources are
  measured per block on real chip builds and summed (an estimate until the combined design is built).
- **pins by role:** parsed from the Verilog of the design that holds the blocks. The engine alone
  (`x2_engine2_4bit.v`): clock 1, reset 1, control 7, select 6, data in 12, data out 8 = 35 of 36. The engine with
  the operators (`x2_engine2_ops.v`, below): + `op_sel` = **36 of 36**. The `all[...]` entries in
  `constraints.pcf` (36 since chip 7afd1c3, 28 before) are example assignments; the capacity is the 36 IOBUF sites. Operators without the engine keep their own measured
  pins, so they add up (ReLU 17 + add 25 = 42: does not fit).
- **how data crosses the pins:** commands are **serialized** (22 bits in 2 beats over the 12-bit `cmd_data`); results
  are **multiplexed** (`acc_sel` + `byte_sel` pick one of 64 byte positions on the 8-bit `acc_byte`). The widths are
  checked against the engine's ports, so a changed engine is noticed.
- **not costed:** eFPGA nodes no measured block implements (pooling, a norm/activation whose kind the artifact does
  not record) are listed in `uncosted_nodes`, never guessed.

Matrix ops still go only to X2: no eFPGA design for them on the MACC blocks has been built and measured yet.

**The combined design (`hardware/rtl/x2_engine2_ops.v`, `x2c build --example x2_engine2_ops`).** The engine with
requant, ReLU and add on its result path, in one design, so the chip flow measures them together instead of summing
separate builds. One more pin, `op_sel`: with `op_sel = 1` the design reads the 4 bytes of the chosen accumulator
itself (an internal sequencer drives the engine's `byte_sel`), and `acc_byte` carries one INT8 result 7 clocks later;
the external `byte_sel` pins then choose the operation (bit 0: ReLU after requant, bit 1: + the residual, which is the
result of the last read held for at least 8 clocks). A first version with a second adder for the residual did not
route: after 52 minutes nextpnr's router still had about 30 unrouted connections, going up and down instead of to 0.
**The one-adder version routes** (2026-11-26, after about 28 minutes of routing): pins 36/36, FABULOUS_LC 2013/2160,
MACC 4/18, RERAM_CIM_32x32 2/2, GBUF 1/4, V0 audit 52621/52621 bits. So engine + requant + ReLU + add fit the chip
together. Its fmax was 11.05 MHz, under the 14 MHz clock (the engine alone: 14.45): requant's multiply, the clamp, ReLU,
the add and the output mux were one path. Requant is now registered (G26: 2025/2160 cells, 11.67 MHz). nextpnr's critical path then ran from an engine accumulator through the read mux to the `word` collector on the far side of the chip (about 24 ns of it just wire), so the engine's byte is registered too (G27, `raw_r`: 2000/2160 cells, 13.87 MHz). The slowest path then ended at `raw_r`: the engine's 16-to-1 accumulator mux plus the byte mux in one clock. G28 adds `READ_REG` to `x2_engine2.v` (off by default, so the engine and every other design are unchanged): the chosen accumulator is registered before the byte mux. 7 clocks per result; in raw mode a new `acc_sel` shows one clock later. A plan whose operators a
built combined design holds uses that design's measured numbers. With `op_sel = 0` it is exactly the engine. Checked as a gate netlist (Yosys,
`verification/rtl.py`) with a stand-in for the engine on 400 random read sequences: requant, ReLU, the residual add
and raw reads all exact. Once built, `x2c chip costs` stores its measured cells, MACC and pins, and every A1 plan with
operators uses those numbers (`basis: MEASURED`) instead of the sum of the separate builds.

#### Real model files: YOLO26n from its .tflite (`frontend/sources.py`, `compiler/ir.py`)
A `.tflite` file is read without running it (the `tflite` package: the flatbuffer schema in plain Python). Every op
becomes an IR node: CONV_2D and DEPTHWISE_CONV_2D are matrix ops (X2); a PAD in front of a stride-2 conv is folded into
its padding; LOGISTIC + MUL(x, sigmoid(x)) is one SiLU node; ADD of two activations is `add`; MAX_POOL_2D is `pool`; every
other op (CONCATENATION, SLICE, RESHAPE, TRANSPOSE, RESIZE, SOFTMAX, BATCH_MATMUL, ...) is an `other` node with the
TFLite op name, its shape taken from the file. Node names carry the TFLite op index (`conv2`, `silu4`, ...).

BMsemi's `Yolo26_INT8_mac/yolo26n_int8.tflite` (workload `bm_yolo26n_int8`): 413 TFLite ops -> 321 IR nodes, 0 IR
errors; 102 matrix layers (94 conv, 8 depthwise) with INT8 weights and per-channel scales. Its activations are float
(weight-only INT8). Each conv layer is compared with BMsemi's own `Yolo26n_full_model_spec.m`, matched by the TFLite op
index the spec names ("Parsed from CONV_2D op 2"). On the chip (A1, 4-bit cells, both X2 blocks):

| | |
|---|---|
| X2 tiles | 9,710 on 2 blocks: almost everything is reprogrammed every image |
| A1 schedule | no resident layer, round robin: 5.17e9 cycles = about 369 s per image at 14 MHz (one block: 736 s) |
| eFPGA blocks | engine + requant + add: 1961/2160 cells, 35/36 pins: fits |
| not costed | 196 nodes: 87 SiLU, 26 SLICE, 23 CONCATENATION, 22 RESHAPE, 19 TRANSPOSE, 4 BATCH_MATMUL, ... |

Programming counts every cell once (the behavioral model). On silicon each 4-bit cell takes 2.665 program-and-verify
pulses on average (the team's INT4 study), so the schedule also reports `silicon_estimate` with programming scaled by
that. Transfers between X2 and the fabric are not modelled (41 MB per image cross between them if activations are INT8);
the host link is still open (for their ZCU106 board the team found JTAG too slow and plans DMA with a descriptor ring).
For comparison, the team's ZCU106 YOLO26n run needs 99,168 launches and about 35.8 s per image at 100 MHz; its 2,458
INT8 weight tiles are about 9,830 tiles at 4 cells per weight, consistent with the 9,710 here.

**Layer 0 on the X2 (`verification/tflite.py`; now covered by `x2c eval yolo-int8`).** The input of YOLO26n is pixel / 255, so
the pixel byte is the quantised activation (scale 1/255, zero point 0) and layer 0 is an exact INT8 x INT8 layer:
`acc = sum(pixel * w)`, `out = acc * w_scale / 255 + bias`. With BMsemi's bus image (bus_R/G/B_channel_640x640.txt)
and the real weights (16 x 3x3x3), the X2 simulator computes a sample of the 320 x 320 outputs (all 16 channels) with
signed inputs (pixel - 128, corrected with 128 x the column sums, as BMsemi's README does). Checks:
- X2 vs an independent NumPy integer conv: must be equal (0 different values);
- the float layer vs TFLite's own interpreter (`--with ai-edge-litert`): max difference about 1e-5;
- BMsemi's `layer0_weights.txt` (the INT8 weights) and `bias.txt` (int32 = round(bias x 255 / w_scale));
- BMsemi's saved `yolo26n_layer0_output.txt` is reported, not required to match: at the first output it says
  1.468755 where TFLite gives 16.602795 (their crossbar simulation, probably with ADC effects).

**Every conv of the FULLY INT8 model on the X2 (`x2c eval yolo-int8`, `verification/tflite.py`).** BMsemi's
`Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite` has INT8 weights AND activations (411 of 443 activation tensors
INT8 with a scale; input INT8, scale 1/255, zero point -128; output (1, 300, 6): the 300 final boxes, box selection
inside the graph). Its 96 CONV_2D and 6 DEPTHWISE_CONV_2D layers (two CONV_2D are grouped, 128 groups) are checked on
the TFLite interpreter's own input tensor of each layer:
- **the integer formula vs TFLite:** `acc = sum((x - zp_in) * w) + bias`, then TFLite's `MultiplyByQuantizedMultiplier`
  (double rounding) per channel, `+ zp_out`, clamp: **102/102 layers, all 17,505,600 INT8 outputs equal** (random input);
- **the X2 path with 4-bit cells** (inputs `u = x + 128`, `acc = sum(u * w) - (128 + zp_in) * sum(w) + bias`):
  102/102 layers exact at the sampled positions;
- **the 1-bit chip bytes** (x2c package's format) on the engine model: 102/102 exact; `--rtl 4` also replays 4 layers'
  bytes on the engine RTL with the chip repo's X2, all exact (including op 1, the first conv: 8 tiles, 352,697 cycles).
The target is TFLite's **reference** kernels. Its optimized and XNNPACK kernels round some outputs differently by 1
(97 and 9 of the 102 layers have at least one such value), so TFLite's own backends disagree with each other there.

**The whole model on our own code (`verification/tflite.py`, part of `x2c eval yolo-int8`).** All 440 ops, the
338 that are not convolutions written as TFLite's reference kernels compute them in integers: MUL and BATCH_MATMUL
(`(a - zp_a)(b - zp_b)` requantized), ADD and SUB (both inputs `<< 20`, each scaled, summed, scaled), QUANTIZE
int8->int8, LOGISTIC (a 256-entry float32 table), SOFTMAX (a float32 exp table), and the data movement and index ops
(PAD with the zero point, STRIDED_SLICE, CONCATENATION, RESHAPE, TRANSPOSE, MAX_POOL_2D, RESIZE_NEAREST_NEIGHBOR,
REDUCE_MAX, TOPK_V2, GATHER, GATHER_ND, TILE, CAST, FLOOR_MOD, LESS). Results (random inputs):
- **op by op on TFLite's own inputs: every op exact**, except SOFTMAX now and then: TFLite computes it in float32,
  and how its sum rounds depends on how TFLite was compiled, so a value within 1e-4 of x.5 can round the other way.
  Measured on 24 runs of both SOFTMAX ops: 2 of 7,680,000 values, each off by 1 at such an edge (BMsemi's bus image:
  1 of 320,000). The check accepts a SOFTMAX difference only if it is +-1 AND at a rounding edge; anything else fails;
- **chained from the input with the 2 SOFTMAX outputs taken from TFLite (`anchor`): all 440 ops exact**, so every
  other op is proven end to end;
- the same with the 12 smallest conv layers computed WHOLE by the 1-bit chip bytes (or by the 4-bit X2 model):
  every tensor equal (`--chain-x2 N`, default 4);
- fully our own (our SOFTMAX too): the run reports how many of the 300 x 6 output values differ and whether the
  detections are the same (with the bus image one SOFTMAX edge value moves later tensors, so this is reported, not
  required).
Work split: X2 = the 102 convolutions; host = 338 ops (88 LOGISTIC + 92 MUL are the SiLUs, then the slicing,
concatenation, attention and box selection). The file's last QUANTIZE puts the boxes (0..1 coordinates), the scores
(0..1) and the class ids (0..79) on ONE scale (0.306), so its INT8 output keeps only about 4 levels of each box
coordinate and score: a property of this export, not of the chip.
Since G35/G36 this is deployed and run like any model: `x2c deploy --tflite` (every conv on the fast X2 model, the
chip bytes checked per layer), `x2c run` on new inputs and pictures ([deploy.md](guide.md#any-int8-tflite-model-x2c-deploy---tflite-file-commandsdeploy_tflitepy)).
Still open: move the cheap host ops (SiLU table, ADD, requant) onto the eFPGA operators.

#### Results (graphs built with `compiler.ir`)

| graph | baseline (resident + one streaming block) | chosen | latency cut |
|---|---|---|---|
| mini (5 layers, 16 tiles, no 1-tile layer) | 4,487,870 cycles | no resident, earliest_free | 47.3 % |
| with a 1-tile first layer (like features_0_0) | 1,802,066 (c0 resident) | no resident, round_robin | 27.5 % |

In the second case code chooses MORE programming per inference (887,680 vs 730,000 cycles) for LESS latency,
because the two blocks overlap it. The team's real tiny MobileNetV2 graph is tested by `test_real_tiny_mobilenetv2`
(needs BMsemi_Model): it checks legality and that the result is no slower than the baseline, not exact numbers. On that
graph A1's schedule gives about 254 ms per inference at 14 MHz, 46 % below a single block.

### A3: chip failures

A chip run that does not pass gets the same diagnosis as a demo run:
- the chain prints `likely cause [...]`, `fix:` and the second-opinion command, from the rules, with no LLM;
- `x2c agent a3 --target chip` asks the LLM, and code keeps its answer only if the rules support it.

#### How it decides
1. **Evidence:** `collect_chip_evidence` reads only facts. Sources:
   - the stage results;
   - `chip_build/chain_<op>/flow_report.json` (failure stage and cause) and its `Makefile` (is the corrected multiplier map in use?);
   - `reports/chip_jobs/<op>/flow_console.log` error lines;
   - the netlist simulation log (mismatches, undefined outputs, whether every wrong vector has a negative input);
   - the number of MACC blocks in the netlist;
   - the timing facts.
2. **Rules:** `chip_rule_candidates` lists the causes those facts support.
3. **LLM:** picks from the chip menu. `decide()` accepts its answer only if the rules support it; otherwise
   the rules answer; if the rules know nothing, the answer is `unknown`.

#### Chip causes
- **Real runs:**
  - `chip_python_module_missing`: every operator failed at `bitstream`.
  - `chip_signed_multiplier`: requant, 219 of 485 vectors wrong.
  - `chip_timing_not_met`: x2_engine_4bit at 11.2 MHz.
- **Real logs from chip examples:** `chip_pins_exceeded`, `chip_over_capacity`, `chip_synth_error`.
- **Real runs in a test environment:** `chip_tools_missing`, `chip_netlist_outputs_undefined`, `chip_sim_not_finished`.
- **From the chain's own messages and checks:** `chip_multiplier_setting_changed`, `chip_bitstream_audit_failed`,
  `chip_flow_crashed`, `chip_flow_tool_error`, `chip_wrapper_check_failed`, `chip_netlist_differs`, `chip_repo_modified`.
- **Shared with the demo:** `yosys_missing`, `llm_key_missing`, `rtl_not_verified`, `ubuntu_not_answering`.

Each cause's `seen` field says which of these applies.

The tests use four REAL chip-chain failures, recorded by breaking one thing at a time in a test environment
(`chip_debug/` in `tests/fixtures.zip`):

| case | what was broken | named as |
|---|---|---|
| env_tools_missing | the chip Python without fasm | chip_tools_missing |
| flow_python_missing | the Makefile's python3 without fasm | chip_python_module_missing |
| sim_signed_multiplier | the repo's unsigned multiplier map | chip_signed_multiplier |
| sim_outputs_undefined | the repo's IOBUF sim model | chip_netlist_outputs_undefined |

#### Automatic repair: `x2c chain --repair N` (`agents/repair.py`)
The feedback lane, closed where the fix is mechanical. After a run that does not pass, A3 names the cause (the agent
with `--a3-llm`, default the rule stand-in: free; its answer counts only if the evidence rules support it). Then:

| cause | repair | runs again from |
|---|---|---|
| `rtl_not_verified` | A2 writes new Verilog (`regen_rtl`), judged by the same checks | rtl |
| `ubuntu_died_during_run` | run the stage that was cut short again | that stage |
| `bitstream_not_loaded` | rebuild and copy the bitstream | flow |
| `chip_flow_crashed` | run the chip flow again | flow |
| `chip_sim_not_finished` | run the netlist simulation again | sim |
| `timing_not_met`, `chip_timing_not_met` | none: the clock target is a design decision | - |
| every other cause, and `unknown` | none: it prints the known fix for a person | - |

Guards: at most N repairs per operator (0..5; the pipeline uses 2); the same repair for the same cause never runs
twice (if the cause came back, the repair did not help); a repair never edits a check, the golden model or a test.
The report keeps every attempt (`results[].repair`: cause, who named it, action, verdict after). With
`--llm openrouter` the `regen_rtl` repair calls the paid model for A2, the same as `--regen-rtl`.

#### Self-repair of deployed bundles: `x2c run --repair N` (`agents/repair.py`)
The same lane for the stages after deploy (on by default, N = 2; `--repair 0` turns it off). A failed run is
diagnosed from its evidence (the bundle's files, the error, `run_report.json`) and only a mechanical cause is fixed:

| cause | evidence | repair |
|---|---|---|
| `package_missing` | `chip_program/cells.npz` absent | `x2c package` with the arguments the bundle recorded |
| `bundle_incomplete` | a bundle file absent | `x2c deploy` again, recorded arguments |
| `model_file_changed` | the `.tflite` SHA-256 differs from the deploy's | `x2c deploy --tflite` again |
| `engine_sim_not_finished` | the RTL replay wrote no result | the run again |
| `bundle_format_old`, `model_file_missing`, `tool_missing` | no recorded arguments / the file moved / Pillow, TFLite or Icarus absent | stops with the exact command |
| `numbers_wrong` | the run finished and a step is not exact | stops: the first wrong step, and `x2c fix` for a code bug on the X2 path |

Every bundle now records how it was made (`deploy_args` in `report.json` / `manifest.json`, `package_args` in
`chip_program/manifest.json`, `bundle_format` 2), so a repair re-runs exactly the original command. The guards of the
chain repairs apply: at most N repairs, never the same repair twice for the same cause, and nothing that judges a
result is edited. Tested by breaking bundles on purpose (cells deleted, `host_program.json` deleted, a wrong engine,
a missing tool, a changed model file, an old bundle): the first two are repaired and end exact; the others stop.

#### A3 in `x2c deploy` (`verification/debug.py`)
When a deploy step is not exact (the X2 result differs from `expected.npz`), A3 runs by itself (`--a3-llm`, default
the rule stand-in: free) and the deploy prints the root cause and its known fix. Nothing is changed or re-run.
- **Which layer:** every X2 layer is re-run on its GOLDEN input, in order, up to the first wrong output; the first one
  whose X2 sums are wrong is the one A3 looks at. Requantisation can hide an error (a +7 offset is rounded away in
  DeepGate's first layers and shows only at fc2): the report then says so.
- **Where:** X2 sums wrong -> the X2 path (packing, adapter, simulator, mapping); sums right but the INT8 output wrong
  -> the epilogue (bias, shift, clamp); a host step (add, pool) -> its own output.
- **Evidence:** `reports/deploy_debug_report.json`, in the format A3's tools read: expected and actual matrices
  (channels x positions), so the same failure classifier names the pattern.
- **Checked** with bugs injected into the X2 path of DeepGate: a flipped sign, a constant offset and a scale are each
  named (`output_sign_inverted`, `constant_offset`, `output_scaled`); one dropped channel is honestly `unknown`
  (the evidence names the channel).
These are code bugs: the fix agent below proposes the code change on a branch, and a person merges it.

**Known limit.** A3 runs when a step of the 4-bit X2 path is not exact. A bug that every layer's requantization
rounds away passes those steps and is caught only by the bundle replay: the deploy then says DEPLOYMENT FAILED with no
named cause. On the team's DeepGate graph the `offset` demo bug reaches a step and A3 names `constant_offset`.

#### The fix agent: `x2c fix` (`agents/repair.py`)
The last step of the feedback lane, for code bugs. It runs the deploy in a separate git worktree (`.x2c_fix/`, branch
`fix/<workload>-<time>`), takes A3's cause and evidence, and lets a model read the code and edit **only the X2 path**
(`compiler/x2.py`, `verification/x2_checks.py`). Code, not the model, decides:
1. after the run, `git diff` may name only those files (the golden model `int8_net.py`, the checkers, the agents and
   the tests can never be changed: a fix that makes a check pass by changing the check is impossible);
2. the deploy of the failing workload must be VERIFIED again, and the X2-path tests must pass, both run in the worktree;
3. only then is the fix committed (the message names the cause and the checks) and the branch pushed; you open the
   pull request and merge it. A fix that fails any check is thrown away with its worktree.

| command | model | cost |
|---|---|---|
| `x2c fix --workload deepgate --demo-bug sign` | stand-in that knows only the demo bugs | free |
| `x2c fix --workload deepgate --demo-bug sign --llm openrouter` | real model on a known bug (never pushed) | paid, capped |
| `x2c fix --workload deepgate --llm openrouter` | real model on a real failing deploy | paid, capped |

`--demo-bug sign|offset` puts a known bug into the worktree only (a flipped sign or +7 in `x2_pack.recombine`) and
never pushes, so the whole loop can be watched without breaking anything. Tested on throw-away clones: both demo bugs
are named by A3 and undone; a real committed bug is fixed and pushed to its own branch while main stays untouched; edits
to tests or the golden model, paths with `..` and reads outside the allowed folders are refused; an exact deploy needs
no fix.

### A4: the verification agent on the chip

The verification agent reports the chip work, the same way it reports the benchmark. The LLM chooses tools;
code does the work and computes every number.

| tool | what it does | runs anything? |
|---|---|---|
| `chip_status` | chain verdicts; each chip design's build (logic cells, X2 blocks, pins, V0 audit, nextpnr Fmax vs the 14 MHz project clock); the two-block engine check; real-layer end-to-end results; X2 facts and which are still missing | no, reads reports; a missing report is shown with the command that makes it |
| `chip_schedule` | the baseline vs the best X2 schedule for the real tiny MobileNetV2, in cycles and µs | Python only, about a second |
| `run_chip_layers` | the 4-bit end-to-end check of all 17 real layers in Python (assumed cell rule); `positions` 1–16 | Python only; writes `reports/chip_layer_e2e/report.json` |

When any chip tool was used, `run_agent` adds `verified_chip_facts`. That block is `chip_status()` recomputed by code at
the end, so an LLM that overclaims ("verified on silicon") can't change it.

## Verification

Formal proofs and lint, mutation testing of the RTL checker, the operator chain on the chip, and the BMsemi benchmark
stage table.

- [Mutation testing of the RTL checker: `x2c eval mutation`](#mutation-testing-of-the-rtl-checker-x2c-eval-mutation)
- [Mutation testing of the compiler's Python: `x2c eval code-mutants`](#mutation-testing-of-the-compilers-python-x2c-eval-code-mutants)
- [A4 on bugs nobody picked: `x2c eval a4-mutants`](#a4-on-bugs-nobody-picked-x2c-eval-a4-mutants)
- [Formal proofs and lint: `x2c formal`](#formal-proofs-and-lint-x2c-formal)
- [Operators on the chip: `x2c chain --target chip`](#operators-on-the-chip-x2c-chain---target-chip)

### Mutation testing of the RTL checker: `x2c eval mutation`

The RTL checker decides whether A2's Verilog is correct, so its test vectors must catch wrong designs. The bugs used to
test it should not be chosen by us. `x2c eval mutation` (free, about 1 minute, needs Yosys) makes every single small
change a rule can make to the reference Verilog of each A2 design: the 4 fabric operators and the 3 bench designs
(`src/x2c/verification/mutation.py`: `+`/`-`, `*`, comparisons, shifts, constants +/-1, bit and part selects, inverted
conditions, signedness, `&&`/`||`, `==`/`!=`, an `if` that is never taken) and classifies each mutant by code:

| class | meaning | counted |
|---|---|---|
| killed | the checker's vectors find a wrong output | yes, caught |
| missed | the vectors pass, but Yosys SAT finds an input where the mutant differs (shown) | yes, a test gap |
| unproven | the vectors pass and SAT gives no verdict | yes, as missed |
| equivalent | SAT proves the mutant equals the reference for every input (clocked designs: every input sequence for 10 cycles from reset, a bounded proof) | no, not a bug |
| invalid | does not compile or changes the ports | no, not a behaviour bug |

Score = killed / (killed + missed + unproven). Result (2026-11-24): 122 mutants (55 on the fabric operators, 67 on the
bench designs), 107 killed, 15 equivalent, 0 missed: **100%**.

**Finding:** the first run scored 95%. One mutant, `acc * 48'sd19 + 48'sd511` (rounding constant 511 instead of 512),
passed all 485 requant vectors, and SAT gave the input where it is wrong: acc = 6656, where the exact value is 123.5 and
"round half up" gives 124 (the mutant gives 123). No vector hit such a rounding tie. The checker now adds the 16 tie
inputs `acc = 512 + 1024k` (`rtl_check.checker_vectors`), which kill that mutant. `vectors_for` is unchanged, because
the recorded chip-chain and fabric simulations replay exactly those 485 vectors.

Evidence level: Yosys RTL evaluation / gate-netlist simulation and Yosys SAT on the A2 designs (bounded for clocked
designs; NOT nextpnr, NOT silicon). The mutants are single changes to our seven reference designs; this measures how
well the checkers' vectors catch small bugs, not every possible bug.

### Mutation testing of the compiler's Python: `x2c eval code-mutants`

The same idea for the new Python that turns a model into chip bytes and checks it: plant one small bug, do the tests
notice? `x2c eval code-mutants` (free, no network; about 1 hour for all modules on 2 cores, `--module M` for one) makes
every single change a rule can make inside the functions of a module (`src/x2c/verification/mutation.py`: `+`/`-`,
`*`/`//`, comparisons, shifts, constants +/-1, a dropped minus or `not`, a negated condition, `and`/`or`), writes each
into a throwaway copy of the project and runs that module's tests there (`src/x2c/verification/mutation.py`).

| class | meaning | counted |
|---|---|---|
| caught | a test fails | yes |
| explained | the tests pass, and `tests/mutation_equivalent.json` says why the change cannot alter a result (a branch that cannot run, a one-element list where `[-1]` is `[0]`, progress text, timing) | no |
| survived | the tests pass and nothing explains it: a missing test | yes, a gap |

Score = caught / (mutants - explained). An explanation names the rule, the column and the line's code, not its line
number, so it stays valid when code above it moves. `--strict` exits 1 if anything survived.

Result (2026-11-27, `x2c eval code-mutants`, all seven modules):

| module | what it is | mutants | caught | explained | survived | score | first run |
|---|---|---|---|---|---|---|---|
| `x2_fast` | fast engine model | 109 | 83 | 26 | 0 | **100%** | 78% |
| `chip_program` | the chip's bytes, their engine model | 359 | 326 | 33 | 0 | **100%** | 84% |
| `tflite_exec` | INT8 executor, 23 op types | 424 | 375 | 49 | 0 | **100%** | 45% |
| `tflite_int8` | INT8 convs + requantization | 353 | 286 | 67 | 0 | **100%** | 48% |
| `bundle_repair` | self-repair of deployed bundles | 79 | 75 | 4 | 0 | **100%** | 95% |
| `media` | images and audio out, pictures / JSON / WAV | 181 | 160 | 21 | 0 | **100%** | 45% |
| `epilogue` | the conv epilogue's arithmetic (requant + table) | 98 | 90 | 8 | 0 | **100%** | 87% |
| **total** | | **1603** | **1395** | **208** | **0** | **100%** | |

"First run" is before the tests below were added (and with the bytecode fault of finding 1, so only roughly right).
The 208 explained mutants are listed with their reason in `tests/mutation_equivalent.json`; the commonest reasons are
`[-1]` for `[0]` on a one-element list, a branch that cannot run (e.g. the saturation case needs a negative
multiplier), padding past the last row that no window reads, the host-time estimate that only orders the two blocks'
ops, progress text and timing.

**Findings.**
1. *Our own tool lied at first.* Python reuses a module's cached bytecode (`.pyc`) when the file's size and modification
   second match. A one-character mutant often has the size of the one before it, so a copy could run the PREVIOUS
   mutant's code: some bugs were reported caught or survived for the wrong mutant. The copies now never write bytecode
   (`PYTHONDONTWRITEBYTECODE=1`), and `tests/test_agents.py` checks that.
2. *The strongest test hid gaps.* The INT8 executor and convolution code were mainly checked by the real-YOLO test,
   which needs the TFLite runtime and the model file; without them it is skipped. The first scores were 45-48%. Each op
   now also has a test against an independent scalar copy of TFLite's reference kernel on fake tensors
   (`tests/test_tflite.py`: ADD/SUB on all 65,536 INT8 pairs, MUL, BATCH_MATMUL with transposes, QUANTIZE,
   DEQUANTIZE, LOGISTIC and SOFTMAX tables bit for bit, PAD, CONCATENATION, MAX_POOL, all four resize modes, CAST,
   GATHER, TOPK, convs on every X2 path, `check_ops` evidence files), so they run everywhere.
3. *Rounding ties.* Random accumulators almost never land exactly half-way. New tests use multipliers that make every
   odd accumulator a tie (M = 2^30), powers of two for the final divide, the negative-nudge boundary acc x M = -(2^30+1),
   multipliers above 1 (a left shift) and the mantissa that rounds up to 2^31.
4. *Small real defects found:* the image-size error printed `np.int64(2)` instead of `2` (`tflite_int8.model_input`).

Evidence level: the project's pytest suites on mutated copies; a high score means small bugs in these modules are
noticed, NOT that the code is proven correct.

### A4 on bugs nobody picked: `x2c eval a4-mutants`

`x2c eval a4` scores A4 on 13 bugs we wrote (`src/x2c/verification/x2_checks.py`). `x2c eval a4-mutants` (free with the default
`--llm mock`) instead mutates the **X2 simulator's own Python code** (default `BMsemi_Model.bm_models.core.pe`,
function `simulate`; `src/x2c/verification/mutation.py`). Rules change one thing at a time inside a function
(`+`/`-`, `<<`/`>>`, `&`/`|`, comparisons, `and`/`or`, integer constants +/-1, a negated `if`/`while`, a dropped
unary minus); each mutant is loaded **in memory** (the read-only BMsemi files are never touched) and run through:

| step | what it does |
|---|---|
| battery | 160 independent matrices (shapes 1..12, full INT8 range, edge values) vs the unchanged simulator: does the mutant change any output? (strong evidence, not a proof) |
| fixed suite | the 25 fixed matmul tests |
| generated tests | A4's specs, planned once against the healthy simulator |

Classes: invalid (does not load), no output change (left out), and for real bugs: caught by both, by the fixed suite
only, by the generated tests only, or **missed by both** (shown with the battery case where it differs). The unchanged
simulator must pass the battery and both suites, or the run stops. At most `--max` mutants (default 150, spread evenly
over the module) are run.

Each mutant runs in its own process, one per CPU core at a time (`--jobs`). A mutant still running after `--timeout`
seconds (default: 4x the healthy run, at least 10 s) is killed and counted as caught, since a hang fails every test; a
mutant that crashes the test run is counted the same way. Both are listed as "stopped" in the report. Before this, a
60 s alarm ran inside the same process, and code that catches `Exception` swallowed it, so one hanging mutant could
stop the whole run.

Which code: `pe.py` is mostly input checks, timing and energy; the arithmetic is in the vendored chip model it imports
(`bm_models/vendor/neuromorphic_x1/neuromorphic_x2.py`, class `NeuromorphicX2`). `--module compute` mutates that
module and still calls `pe.simulate` (`--entry`): a fresh in-memory copy of `pe.py` is executed while `sys.modules`
points at the mutant, so its `from ..vendor... import NeuromorphicX2` picks up the mutated code; `sys.modules` is
restored afterwards.

First run on BMsemi's `pe.py` (2026-11-25, mock planner): 110 mutants, 84 with no output change (timing, energy,
unreachable checks), 26 real bugs; fixed suite 26/26, A4's generated tests 24/26, missed by both 0. The 2 caught only by
the fixed suite reject 1-row weight matrices (K = 1): the baseline A4 plan has no K = 1 test. Most of those 26 are
broken input checks that crash on valid input, so the arithmetic itself is tested with `--module compute`.

Checked on `tests/stubs/pe.py` (a stand-in with the same interface that computes like a crossbar: two 4-bit cells per
weight, bit-serial inputs): 44 mutants, 41 real bugs, 41 caught by both suites, 3 with no output change (they only
change the cycle count or an error check). Two hand-made subtle mutants land where they should: a bug only for the
weight -128 is caught only by A4's generated tests, and a bug only when K = 11 is reported as missed by both.
The numbers for the real BMsemi simulator come from running the command where BMsemi_Model is installed.

Evidence level: Python behavioral simulation (NOT RTL, NOT silicon).

### Clocked designs: the bench suite (`x2c agent a2 --suite bench`)

The 4 fabric operators are combinational. To test A2 on bigger, real-world style blocks with registers and memory,
`src/x2c/verification/rtl.py` adds a separate suite (not used by the compiler pipeline):

| design | what it is | clocked | checked values |
|---|---|---|---|
| `alu8` | 8-bit ALU: add, sub, and, or, xor, signed less-than, shift left, arithmetic shift right | no | 1,752 |
| `mac8` | signed 8x8 multiply-accumulate into 32 bits, with enable, clear, synchronous reset | yes | 4,608 |
| `fifo4x8` | 4-entry 8-bit FIFO: push/pop, empty/full, count, first in first out | yes (holds data) | 17,474 |

How a clocked design is checked, with Yosys only: Yosys lowers it to single-bit gates and rising-edge flip-flops
(`proc; flatten; memory; async2sync; techmap; dffunmap`), and `src/x2c/verification/rtl.py` simulates that netlist
cycle by cycle on 96 test sequences at once, against a Python golden model. Each cycle: apply the inputs, the clock
rises, then read the outputs. Flip-flops start at **random** values, so a design that forgets its reset fails. Latches,
a falling-edge clock, a second clock and combinational loops are rejected at the structure stage. The simulator was
cross-checked on the 4 fabric operators: 1,877 vectors, 0 differences from their golden models.

### Formal proofs and lint: `x2c formal`

Simulation checks the vectors it is given. These checks are proofs for **all** inputs, or for all X2 behaviours within
a bound. All the tools are already in the chip OSS CAD Suite: Yosys SAT, SymbiYosys with bitwuzla, and Verilator.

| part | what is proved | result (Yosys 0.70+368) |
|---|---|---|
| spec | each A2 operator (`hardware/rtl/*.v`) equals an **independently written** spec (different constructions: `x < 0` vs `x[7]`; truncating division with a floor fix vs `>>>`) for every input. A broken copy of each must give a counterexample | relu8, add8_sat, requant_i32_i8 proved in < 0.2 s; all 3 broken copies caught, with the failing input |
| netlist | each operator synthesized by **the chip's own synthesis** (generated Makefile → the repo's `makefile.include`, techmaps, our signed multiplier map) equals its RTL for every input. Pad cells are removed and every LUT, carry and MACC uses the **repo's primitive models** | all 3 proved |
| netlist (repo map) | the same, with the repo's original `MACC_8x8_20_map.v` | **counterexample: acc = -2147483648 gives +127 instead of -128**. This is the signed-multiply bug that the corrected map fixes, found by a proof rather than by chance (see [chip.md](internals.md#signed-multiplies-on-the-hard-multipliers)) |
| lint | Verilator `-Wall` on the operators, recombiner, the two-block engine (1- and 4-bit), the epilogue engine and the vendor config. Fails on errors or serious classes (UNDRIVEN, MULTIDRIVEN, LATCH, BLKSEQ, CASEINCOMPLETE, …) | 8 designs clean. Remaining warnings are WIDTH* (32-bit `localparam` arithmetic assigned to narrow wires: intended) and one unused `x2_res_last` in the one-block engine |
| engine | SymbiYosys BMC of `x2_engine2` (CELL_BITS 1 and 4) against `hardware/verify/RERAM_CIM_32x32_formal.v`, an X2 whose outputs are **free** apart from the handshake rules the BM model keeps | P1-P3 hold for 10 clocks after reset (33 s / 63 s). A copy **without the forwarding path fails P3** in 3 s |

Engine properties (`hardware/verify/x2_engine2_props.vh`):
- **P1:** the arbiter never grants both blocks in one clock.
- **P2:** a pending command stays unchanged until its block takes it.
- **P3:** whenever both blocks are idle, the solver's chosen accumulator equals a shadow that adds every granted COMPUTE result exactly once. That rules out lost, doubled or misrouted results, and covers the 3-stage pipeline and its forwarding.

The host contract is assumed: start in reset, and clear a bank only while it is idle.

**Bounded** means the solver checked every behaviour up to 10 clocks after reset. That is enough for a run of results
through the 3-stage pipeline. It is not an unbounded proof. Use `--depth` for more, but run time grows quickly: depth 13
takes several minutes.

### The configured fabric: `x2c sim fabric`

The engine's real bitstream on the chip's real fabric RTL (`src/x2c/verification/fabric_sim.py`):

| step | how | why this way |
|---|---|---|
| tiles | FABulous (the revision `librelane_plugin_fabulous` 1.15.1 pins) generates each tile's switch matrix, configuration memory and tile Verilog into `chip_build/fabric_sim/src/` | the chip repository keeps only the fabric's top-level netlist; the tile Verilog is generated by its build plugin |
| bake | Yosys reads the fabric with `EMULATION` and the bitstream's emulation header (`<design>.vh`, written by the chip's bitstream generator with the `.bit`), keeps each tile as its own module, flattens and optimises inside it | loading the bitstream through the frame interface into the full fabric needs more than 6 GB in Icarus; with the configuration as constants each tile shrinks to the logic the design uses |
| wrap | `x2_engine2_on_fabric.v`: a module with the engine's ports and name; each port is the fabric pad `design.pcf` names (`OUT_top` drives the fabric, `IN_top` is read); both X2 tiles (X20Y6, X20Y14) wired to `sky130_bmlabs_reram__cim32x32` as `src/fabric_wrapper.sv` does, with the 1 ns clock-to-output delay of the engine RTL replay | the same replay testbench then runs unchanged |
| check | the program's READs against the packer's expected values; the X2 settings from the configuration bits against the engine's parameters (`FABRIC_X2_SETTINGS_OK`) | |
| controls | an all-zero configuration and another design's bitstream (relu8) must be rejected, on a short program that the correct bitstream answers first; "no answer" = none in 20 times its clocks | a check that passes everything would show up here; counted in chip clocks, because a limit in seconds calls a slow simulation rejected |

The bake is cached by the sha256 of the header, the fabric top and the tile sources. `--faults K` turns one configured
bit off in K copies of the header and names each bit from the chip's `bitStreamSpec.bin` (routing bit, LUT truth-table
bit, cell setting). Many single-bit corruptions sit in logic a given program never exercises, so that run measures
coverage of the configuration, not the check itself.

### The whole model on the simulated chip

`x2c flow --hardware` runs the model from the picture to the final output on the simulated chip (`src/x2c/verification/whole_model.py`). The
simulation above computes about a thousand clocks per second and one picture takes the chip 22.4 billion, so `src/x2c/verification/whole_chip.py`
computes the same chip in another way (`hardware/verify/whole_chip.cpp`):

| part | how | why it is fast |
|---|---|---|
| fabric | the configured fabric from `x2c sim fabric` (the bitstream's bits are constants in it). Yosys flattens it into about 6,300 gates of one bit, 784 registers and 26 memories with one clock; a small generator writes them as C++, one line per gate. It refuses what it does not know: another clock, a loop, a latch | a gate works on one bit and a processor register has 256: every signal holds the bits of 256 chips, which get the same commands with other data. A clock in which no register and no memory changed needs no computing |
| crossbars | a copy of the crossbar as the eFPGA sees it: the START and DONE handshake with its real 450 ns, 32 inputs of 8 bits, 32 columns | a column's sum is a count of bits |
| board | the host's steps at the 36 pins: as in the replay testbench (`x2_engine2_replay_tb.v`) | |

Every chip starts with random bits in its registers and memories, as after power-on, so a result that depends on a "0 at the start" shows.
About 4 microseconds per clock of 256 chips on one processor core.

What stands for what, in a run:

| in the run | on the board | checked by |
|---|---|---|
| the places of a layer's output go to 256 chips side by side | one chip computes them one after the other | the engine clears its sums before each place; the bench's program does many places on one chip |
| a crossbar's cells change at once where the file has a load | the Wishbone tool writes them, cell by cell | `crossbar_port`: the whole weights file goes word by word through the port of the chip team's own `sky130_bmlabs_reram__cim32x32.sv` (Verilator); after each load the 1,024 cells must be those that the simulation computes with, and one COMPUTE with random inputs must give their sums |
| top-k's 256 rounds run on 256 chips | one after the other | each round must end with the count that the next one starts from |
| the values between two operations wait in the program's memory | in a memory outside the chip | |

`same_as_slow` compares the two simulations on the sample program: every event at the pins and at the crossbars (operation, value, clock; times
count from the end of the last weight writing, because the slow one writes through Wishbone). One difference anywhere, and the files are not
final. A wrong value goes into `logs/hardware/whole_model/wrong_op<N>.npz` with its inputs, what came out and what was expected, and the run
goes on with TFLite's values, so every step is judged by itself.

`tests/test_whole_model.py` tests the generator with random logic against the same logic in Python, and every operation's commands on the Python
model of the unit; `tests/test_flow.py` runs MNIST and MobileNet with the built bitstream and plants a wrong cell and a late crossbar.

### Operators on the chip: `x2c chain --target chip`

The operator chain runs six stages and gives one verdict per operator. `--target chip` runs them on the chip in
sky130-reram-fpga (the only target; the earlier FABulous demo fabric was removed).

| stage | demo fabric | chip (`src/x2c/verification/chain.py`) |
|---|---|---|
| rtl | A2 Verilog, Yosys vs NumPy | the same function |
| prep | io_in/io_out/io_oeb wrapper, 28 pins | wrapper with named ports on the chip's 36 pins, checked in Yosys vs NumPy |
| env | FABulous + demo project | OSS CAD Suite (`~/tools/chip/oss-cad-suite` or `CHIP_CAD`), the project's Python with fasm, chip repo, chip profile |
| flow | FABulous `run_fab_flow.sh` | `x2c build` (repo techmaps, nextpnr, 35,304-byte bitstream, V0 audit) |
| sim | FABulous fabric simulation | the **synthesized netlist** in Icarus with the repo's primitive models, driven through the pins |
| check | demo flow check | flow report + nextpnr timing (last line per clock) + netlist simulation |

Jobs go to `reports/chip_jobs/<op>/`, builds to `chip_build/chain_<op>/`, and the report to
`reports/chip_chain_report.json`. The stage scripts set up their own `PATH`, so the terminal's setup does not matter;
`CHIP_CAD` and `CHIP_PY` override the tool locations. A run that does not pass gets a diagnosis from A3's rules
([agents.md](internals.md#a3-chip-failures)).

#### Which operators fit 36 pins (one is clk)
- `relu8`: 17 pins, direct.
- `add8_sat`: 25 pins, direct.
- `requant_i32_i8`: 26 pins, two-step load. `sel=0` loads the low 16 bits and `sel=1` the high 16; this protocol is
  ours (ASSUMED), as on the demo.
- `x2_acc_step`: 84 pins, does not fit. On the chip it runs inside the X2 engine ([x2.md](internals.md#the-x2-path)).

The direct wrapper registers the operands as well as the result, so the core sits between two registers. nextpnr only
times register-to-register paths (it printed "No Fmax available; no interior timing paths" without this).

#### Results

With the corrected multiplier map (used by every build), all three operators PASS:

| op | prep | flow | netlist sim | timing (nextpnr model) | verdict |
|---|---|---|---|---|---|
| relu8 | 256 vectors | 15 LC, V0 345/345 | 256/256 | 151.5 MHz | PASS |
| add8_sat | 500 vectors | 35 LC, V0 744/744 | 500/500 | 42.2 MHz | PASS |
| requant_i32_i8 | 485 vectors | 134 LC, 4 MACC | 485/485 | no reg-to-reg path | PASS |

With the repo's original multiplier map, requant got **219 of 485 vectors wrong**, every one with a negative input. That
run found the first finding below.

#### Finding 1: signed multiplies on the hard multiplier are wrong (real chip issue)
- The repo's synthesis maps multiplies onto `MACC_8x8_20` blocks (`-multiplier-map MACC_8x8_20_map.v 8 8 2 2 12`).
- The map configures every block unsigned (`SIGN_EXT=0`, no `A_SIGNED`/`B_SIGNED` branch).
- A signed multiply wider than 8 bits is split over several blocks, and the result is wrong whenever an operand is
  negative.

The same check with unsigned operands, or with the multiplier map removed, is correct:

| test (repo synthesis options, netlist simulated) | wrong |
|---|---|
| requant (signed 32 x 19) with the multiplier map | 219/485, all negative inputs |
| requant without the multiplier map (LUTs only) | 0/485 |
| 16x8 unsigned | 0 |
| 16x8 signed | 129,326/173,056, every one with a negative operand |
| 8x8 signed and unsigned (one block) | 0/65,536 |

Any operator with a signed multiply wider than 8 bits would get a wrong bitstream that passes the flow and the V0
audit. The chain's `sim` stage catches it and names the cause (`explain_mismatch`, a rule, not an LLM). The corrected
map is described in [chip.md](internals.md#signed-multiplies-on-the-hard-multipliers).

#### Finding 2: the repo's IOBUF simulation model has the enable inverted (simulation only)
`primitives/IOBUF/yosys/primitives/IOBUF.v` drives the pad when `EN=0`. The techmap ties `EN=1` on outputs, and the chip
passes EN out as `fabric_io_oe_o` with `gpio_oeb = ~oe` (`sky130-reram-fpga/src/double_wide_openframe_project_wrapper.v` l.122). So on
the chip, `EN=1` drives. With the repo model every output of a synthesized design floats.
`hardware/verify/IOBUF_chip_sim.v` has the chip's polarity; the repo is not edited.

#### Finding 3: `prims.v` LUTFF_SSE uses an undeclared `R` (l.173)
Icarus treats every unused module as a top and stops on it. The chain selects the testbench with `-s`, so that cell
is never elaborated.

Also: the repo Makefile runs nextpnr with `--timing-allow-fail`, so a design that misses 12 MHz still gets a bitstream
(the 4-bit engine did). The chain's check reports timing itself: if timing is not met, the verdict is UNVERIFIED,
never PASS.

#### The Makefile's `python3`
The repo Makefile runs `python3 bit_gen.py` with the first `python3` on `PATH`, and `bit_gen.py` needs `fasm`. OSS CAD
Suite ships its own `python3` without `fasm`. So the stage scripts put the project's Python first
(`export PATH="$(dirname "$PY"):$CAD/bin:$PATH"`), and the preflight checks the Makefile's `python3`
(`FOUND make python3` or `MISSING fasm or numpy in the Makefile's python3 (...)`), so `env` blocks before `flow` if it
is wrong. A flow that still fails this way is named `python_module_missing` (a real make log is in
`chip_flow/python_missing.bitstream.log` in `tests/fixtures.zip`).

#### Evidence level
Covered:
- Yosys RTL evaluation.
- The real chip flow: repo techmaps, nextpnr, bitstream, V0 audit.
- Simulation of the synthesized netlist against NumPy.

Not covered:
- The operators on the configured fabric (the engine is: [the configured fabric](#the-configured-fabric-x2c-sim-fabric)).
- Timing-annotated simulation.
- Silicon.

### BMsemi benchmark stages (`verification/x2_checks.py`, used by the A3/A4 tools)

`src/x2c/verification/x2_checks.py` STAGE_STATUS says, for each stage of the project, whether it exists. The benchmark run
itself executes S02–S04; the other stages run from their own commands. Each row has:
- `where`: the files that implement it; `tests/test_bmsemi.py` checks they exist.
- `missing`: what a partial stage still lacks; required for every stage that isn't `implemented`.

The stage table is not part of the result digest.

| stage | status | still missing |
|---|---|---|
| S01 model input / selection | implemented | |
| S02 golden math / PE validation | implemented | |
| S03 typed IR / graph validation | partial | module kinds are not recorded in the artifact |
| S04 mapping and X2 package | partial | the partitioner does not estimate fabric budgets per IR node (the chip flow measures built operators) |
| S05 Verilog generation | partial | not generated from a workload's IR; the operators are a fixed list |
| S06 lint / assertions / equivalence | partial | the engine properties are bounded (10 clocks); the other X2 designs have no assertions |
| S07–S09 Yosys / nextpnr / bitstream | partial | built per operator and per X2 design, not yet for a whole workload |
| S10 V0 audit | implemented | |
| S11 configured fabric + X2 | partial | no timing-annotated simulation; the 4-bit engine on the configured fabric needs a 4-bit X2 model |
| S12 silicon | not implemented | hardware |
