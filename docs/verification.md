# Verification

Formal proofs and lint, mutation testing of the RTL checker, the operator chain on the chip, and the BMsemi benchmark
stage table.

- [Mutation testing of the RTL checker: `x2c eval mutation`](#mutation-testing-of-the-rtl-checker-x2c-eval-mutation)
- [Mutation testing of the compiler's Python: `x2c eval code-mutants`](#mutation-testing-of-the-compilers-python-x2c-eval-code-mutants)
- [A4 on bugs nobody picked: `x2c eval a4-mutants`](#a4-on-bugs-nobody-picked-x2c-eval-a4-mutants)
- [Formal proofs and lint: `x2c formal`](#formal-proofs-and-lint-x2c-formal)
- [Operators on the chip: `x2c chain --target chip`](#operators-on-the-chip-x2c-chain---target-chip)
- [BMsemi benchmark stages: `x2c bmsemi benchmark`](#bmsemi-benchmark-stages-x2c-bmsemi-benchmark)

## Mutation testing of the RTL checker: `x2c eval mutation`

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

## Mutation testing of the compiler's Python: `x2c eval code-mutants`

The same idea for the new Python that turns a model into chip bytes and checks it: plant one small bug, do the tests
notice? `x2c eval code-mutants` (free, no network; about 1 hour for all modules on 2 cores, `--module M` for one) makes
every single change a rule can make inside the functions of a module (`src/x2c/verification/pymutation.py`: `+`/`-`,
`*`/`//`, comparisons, shifts, constants +/-1, a dropped minus or `not`, a negated condition, `and`/`or`), writes each
into a throwaway copy of the project and runs that module's tests there (`src/x2c/verification/module_mutation.py`).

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
   (`PYTHONDONTWRITEBYTECODE=1`), and `tests/test_module_mutation.py` checks that.
2. *The strongest test hid gaps.* The INT8 executor and convolution code were mainly checked by the real-YOLO test,
   which needs the TFLite runtime and the model file; without them it is skipped. The first scores were 45-48%. Each op
   now also has a test against an independent scalar copy of TFLite's reference kernel on fake tensors
   (`tests/test_tflite_exec_ops.py`: ADD/SUB on all 65,536 INT8 pairs, MUL, BATCH_MATMUL with transposes, QUANTIZE,
   DEQUANTIZE, LOGISTIC and SOFTMAX tables bit for bit, PAD, CONCATENATION, MAX_POOL, all four resize modes, CAST,
   GATHER, TOPK, convs on every X2 path, `check_ops` evidence files), so they run everywhere.
3. *Rounding ties.* Random accumulators almost never land exactly half-way. New tests use multipliers that make every
   odd accumulator a tie (M = 2^30), powers of two for the final divide, the negative-nudge boundary acc x M = -(2^30+1),
   multipliers above 1 (a left shift) and the mantissa that rounds up to 2^31.
4. *Small real defects found:* the image-size error printed `np.int64(2)` instead of `2` (`tflite_int8.model_input`).

Evidence level: the project's pytest suites on mutated copies; a high score means small bugs in these modules are
noticed, NOT that the code is proven correct.

## A4 on bugs nobody picked: `x2c eval a4-mutants`

`x2c eval a4` scores A4 on 13 bugs we wrote (`tests/faults.py`). `x2c eval a4-mutants` (free with the default
`--llm mock`) instead mutates the **X2 simulator's own Python code** (default `BMsemi_Model.bm_models.core.pe`,
function `simulate`; `src/x2c/verification/pymutation.py`). Rules change one thing at a time inside a function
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

Checked on `tests/toy_pe.py` (a stand-in with the same interface that computes like a crossbar: two 4-bit cells per
weight, bit-serial inputs): 44 mutants, 41 real bugs, 41 caught by both suites, 3 with no output change (they only
change the cycle count or an error check). Two hand-made subtle mutants land where they should: a bug only for the
weight -128 is caught only by A4's generated tests, and a bug only when K = 11 is reported as missed by both.
The numbers for the real BMsemi simulator come from running the command where BMsemi_Model is installed.

Evidence level: Python behavioral simulation (NOT RTL, NOT silicon).

## Clocked designs: the bench suite (`x2c agent a2 --suite bench`)

The 4 fabric operators are combinational. To test A2 on bigger, real-world style blocks with registers and memory,
`src/x2c/verification/rtl_bench.py` adds a separate suite (not used by the compiler pipeline):

| design | what it is | clocked | checked values |
|---|---|---|---|
| `alu8` | 8-bit ALU: add, sub, and, or, xor, signed less-than, shift left, arithmetic shift right | no | 1,752 |
| `mac8` | signed 8x8 multiply-accumulate into 32 bits, with enable, clear, synchronous reset | yes | 4,608 |
| `fifo4x8` | 4-entry 8-bit FIFO: push/pop, empty/full, count, first in first out | yes (holds data) | 17,474 |

How a clocked design is checked, with Yosys only: Yosys lowers it to single-bit gates and rising-edge flip-flops
(`proc; flatten; memory; async2sync; techmap; dffunmap`), and `src/x2c/verification/netsim.py` simulates that netlist
cycle by cycle on 96 test sequences at once, against a Python golden model. Each cycle: apply the inputs, the clock
rises, then read the outputs. Flip-flops start at **random** values, so a design that forgets its reset fails. Latches,
a falling-edge clock, a second clock and combinational loops are rejected at the structure stage. The simulator was
cross-checked on the 4 fabric operators: 1,877 vectors, 0 differences from their golden models.

## Formal proofs and lint: `x2c formal`

Simulation checks the vectors it is given. These checks are proofs for **all** inputs, or for all X2 behaviours within
a bound. All the tools are already in the chip OSS CAD Suite: Yosys SAT, SymbiYosys with bitwuzla, and Verilator.

| part | what is proved | result (Yosys 0.70+368) |
|---|---|---|
| spec | each A2 operator (`hardware/operators/*.v`) equals an **independently written** spec (different constructions: `x < 0` vs `x[7]`; truncating division with a floor fix vs `>>>`) for every input. A broken copy of each must give a counterexample | relu8, add8_sat, requant_i32_i8 proved in < 0.2 s; all 3 broken copies caught, with the failing input |
| netlist | each operator synthesized by **the chip's own synthesis** (generated Makefile → the repo's `makefile.include`, techmaps, our signed multiplier map) equals its RTL for every input. Pad cells are removed and every LUT, carry and MACC uses the **repo's primitive models** | all 3 proved |
| netlist (repo map) | the same, with the repo's original `MACC_8x8_20_map.v` | **counterexample: acc = -2147483648 gives +127 instead of -128**. This is the signed-multiply bug that the corrected map fixes, found by a proof rather than by chance (see [chip.md](chip.md#signed-multiplies-on-the-hard-multipliers)) |
| lint | Verilator `-Wall` on the operators, recombiner, bridge, both engines and the vendor config. Fails on errors or serious classes (UNDRIVEN, MULTIDRIVEN, LATCH, BLKSEQ, CASEINCOMPLETE, …) | 8 designs clean. Remaining warnings are WIDTH* (32-bit `localparam` arithmetic assigned to narrow wires: intended) and one unused `x2_res_last` in the one-block engine |
| engine | SymbiYosys BMC of `x2_engine2` (CELL_BITS 1 and 4) against `hardware/formal/RERAM_CIM_32x32_formal.v`, an X2 whose outputs are **free** apart from the handshake rules the BM model keeps | P1-P3 hold for 10 clocks after reset (33 s / 63 s). A copy **without the forwarding path fails P3** in 3 s |

Engine properties (`hardware/formal/x2_engine2_props.vh`):
- **P1:** the arbiter never grants both blocks in one clock.
- **P2:** a pending command stays unchanged until its block takes it.
- **P3:** whenever both blocks are idle, the solver's chosen accumulator equals a shadow that adds every granted COMPUTE result exactly once. That rules out lost, doubled or misrouted results, and covers the 3-stage pipeline and its forwarding.

The host contract is assumed: start in reset, and clear a bank only while it is idle.

**Bounded** means the solver checked every behaviour up to 10 clocks after reset. That is enough for a run of results
through the 3-stage pipeline. It is not an unbounded proof. Use `--depth` for more, but run time grows quickly: depth 13
takes several minutes.

## Operators on the chip: `x2c chain --target chip`

The operator chain runs six stages and gives one verdict per operator. `--target chip` runs them on the chip in
sky130-reram-fpga; the default, `--target demo`, runs them on the earlier FABulous demo fabric.

| stage | demo fabric | chip (`src/x2c/verification/chip_chain.py`) |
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
([agents.md](agents.md#a3-chip-failures)).

### Which operators fit 36 pins (one is clk)
- `relu8`: 17 pins, direct.
- `add8_sat`: 25 pins, direct.
- `requant_i32_i8`: 26 pins, two-step load. `sel=0` loads the low 16 bits and `sel=1` the high 16; this protocol is
  ours (ASSUMED), as on the demo.
- `x2_acc_step`: 84 pins, does not fit. On the chip it runs inside the X2 engine ([x2.md](x2.md)).

The direct wrapper registers the operands as well as the result, so the core sits between two registers. nextpnr only
times register-to-register paths (it printed "No Fmax available; no interior timing paths" without this).

### Results

With the corrected multiplier map (used by every build), all three operators PASS:

| op | prep | flow | netlist sim | timing (nextpnr model) | verdict |
|---|---|---|---|---|---|
| relu8 | 256 vectors | 15 LC, V0 345/345 | 256/256 | 151.5 MHz | PASS |
| add8_sat | 500 vectors | 35 LC, V0 744/744 | 500/500 | 42.2 MHz | PASS |
| requant_i32_i8 | 485 vectors | 134 LC, 4 MACC | 485/485 | no reg-to-reg path | PASS |

With the repo's original multiplier map, requant got **219 of 485 vectors wrong**, every one with a negative input. That
run found the first finding below.

### Finding 1: signed multiplies on the hard multiplier are wrong (real chip issue)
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
map is described in [chip.md](chip.md#signed-multiplies-on-the-hard-multipliers).

### Finding 2: the repo's IOBUF simulation model has the enable inverted (simulation only)
`primitives/IOBUF/yosys/primitives/IOBUF.v` drives the pad when `EN=0`. The techmap ties `EN=1` on outputs, and the chip
passes EN out as `fabric_io_oe_o` with `gpio_oeb = ~oe` (`sky130-reram-fpga/src/double_wide_openframe_project_wrapper.v` l.122). So on
the chip, `EN=1` drives. With the repo model every output of a synthesized design floats.
`hardware/sim/IOBUF_chip_sim.v` has the chip's polarity; the repo is not edited.

### Finding 3: `prims.v` LUTFF_SSE uses an undeclared `R` (l.173)
Icarus treats every unused module as a top and stops on it. The chain selects the testbench with `-s`, so that cell
is never elaborated.

Also: the repo Makefile runs nextpnr with `--timing-allow-fail`, so a design that misses 12 MHz still gets a bitstream
(the 4-bit engine did). The chain's check reports timing itself: if timing is not met, the verdict is UNVERIFIED,
never PASS.

### The Makefile's `python3`
The repo Makefile runs `python3 bit_gen.py` with the first `python3` on `PATH`, and `bit_gen.py` needs `fasm`. OSS CAD
Suite ships its own `python3` without `fasm`. So the stage scripts put the project's Python first
(`export PATH="$(dirname "$PY"):$CAD/bin:$PATH"`), and the preflight checks the Makefile's `python3`
(`FOUND make python3` or `MISSING fasm or numpy in the Makefile's python3 (...)`), so `env` blocks before `flow` if it
is wrong. A flow that still fails this way is named `python_module_missing` (a real make log is in
`tests/fixtures/chip_flow/python_missing.bitstream.log`).

### Evidence level
Covered:
- Yosys RTL evaluation.
- The real chip flow: repo techmaps, nextpnr, bitstream, V0 audit.
- Simulation of the synthesized netlist against NumPy.

Not covered:
- The configured fabric (tile RTL loaded with the bitstream).
- Timing-annotated simulation.
- Silicon.

## BMsemi benchmark stages: `x2c bmsemi benchmark`

`src/x2c/bmsemi/benchmark.py` STAGE_STATUS says, for each stage of the project, whether it exists. The benchmark run
itself executes S02–S04; the other stages run from their own commands. Each row has:
- `where`: the files that implement it; `tests/test_benchmark.py` checks they exist.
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
| S11 configured fabric + X2 | partial | the configured fabric (tile RTL + bitstream) is not simulated; no timing-annotated simulation |
| S12 silicon | not implemented | hardware |

