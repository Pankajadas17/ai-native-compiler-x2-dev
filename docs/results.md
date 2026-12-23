# Results

Every number on this page comes from a run of a command in this repository; the command is named so the number can be
reproduced. "Exact" means every value equal, not close. Each result also states how far its evidence goes: the X2 is
the chip repo's behavioral model; the engine runs as RTL in simulation and, for MNIST, as its real bitstream on the
configured fabric RTL; nothing on silicon yet ([what is not proven](#not-proven-yet)).

- [At a glance](#at-a-glance)
- [A real detector, fully INT8: YOLO26n](#a-real-detector-fully-int8-yolo26n)
- [Three models deployed and run](#three-models-deployed-and-run)
- [The 1-bit hardware path and the new X2 IP](#the-1-bit-hardware-path-and-the-new-x2-ip)
- [The engine: two X2 blocks](#the-engine-two-x2-blocks)
- [The engine's bitstream on the configured fabric](#the-engines-bitstream-on-the-configured-fabric)
- [Chip builds](#chip-builds)
- [The conv epilogue on the chip](#the-conv-epilogue-on-the-chip)
- [Formal proofs](#formal-proofs)
- [The agents with a real model](#the-agents-with-a-real-model)
- [Are the tests strong enough? Mutation testing](#are-the-tests-strong-enough-mutation-testing)
- [Findings for the chip team](#findings-for-the-chip-team)
- [Not proven yet](#not-proven-yet)

## At a glance

| | result | command |
|---|---|---|
| YOLO26n (fully INT8, 640 x 640) | all 102 convs exact on the X2 path; all 440 ops exact chained; new images: 0 of 1800 output values differ from TFLite | `x2c eval yolo-int8`, `x2c deploy --tflite`, `x2c run` |
| Deployment | MobileNetV2 17/17 layers exact on the engine RTL; MNIST, DeepGate exact | `x2c deploy --sim` |
| Engine (1-bit, the deployment engine) | 710/2160 logic cells, 35/36 pins, both X2, 17.1 MHz on chip 7afd1c3; two blocks cut latency 43-54 %; cycle model within 0.04 % | `x2c build --example x2_engine2`, `x2c sim engine2 --sim` |
| 1-bit = 4-bit | every tensor of the 1-bit chip program identical to the 4-bit model on a new input (3 models) | `x2c run --random 1` |
| Formal | 23/23 proofs and checks | `x2c formal` |
| Configured fabric | MNIST's whole chip program exact with the engine's real bitstream in the chip's fabric RTL (1568 reads, 515,441 cycles); X2 settings come out of the bitstream; 2/2 wrong bitstreams rejected | `x2c sim fabric --controls` |
| Pipeline | 12/12 stages | `x2c pipeline` |
| Test strength | planted bugs: RTL checkers 107/107 caught, compiler Python 1395/1395 caught (harmless ones explained) | `x2c eval mutation`, `x2c eval code-mutants` |

## A real detector, fully INT8: YOLO26n

BMsemi's `yolo26n_full_integer_quant.tflite`: weights and activations INT8, input 640 x 640 x 3, output the 300 final
boxes (box selection inside the graph). The target is TFLite's reference kernels.

| check | result |
|---|---|
| every conv's integer formula vs TFLite (96 CONV_2D + 6 depthwise) | 102/102 layers, all 17,505,600 INT8 outputs equal |
| the X2 path, 4-bit cells | 102/102 layers exact at the sampled positions |
| the exact chip bytes (1-bit cells) on the engine model | 102/102 layers exact; 4 layers also replayed on the engine RTL, exact |
| the whole model on our own code, op by op on TFLite's inputs | every op exact, except TFLite's float32 SOFTMAX: 2 of 7,680,000 values off by 1, each at a rounding edge |
| the whole model chained from the input (SOFTMAX values from TFLite) | 440/440 ops exact |
| deployed and run on new inputs | every conv whole on the fast X2 model; 0 of 1800 output values differ from TFLite; about 1 minute per image |

The work split is 102 convolutions on the X2 and 338 ops on the host (SiLU, slicing, attention, box selection).

**Size, the finding that matters most:** 38,034 X2 tiles (1-bit cells), 43.9 M matrix-vector products and about
5.9 GB of host bytes per image; A1's schedule gives about 369 s per image at 14 MHz. A detector this size on two
32 x 32 crossbars means every weight is reprogrammed for every image, so ReRAM programming time and the host link
decide whether it is practical.

**A limit of the file itself:** its INT8 output puts box coordinates, scores and class ids on one scale (0.306), so
each box edge can take only about 4 positions and class ids above 78 cannot be represented.

## Three models deployed and run

`x2c deploy --sim`, then `x2c run` on a new random input (seed 5); each input is checked against a second, independent
route (the 4-bit replay of the same bundle).

| model | X2 layers | 4-bit path | engine RTL (1-bit) | new input | A1 latency |
|---|---|---|---|---|---|
| MobileNetV2 (real graph, seeded weights) | 17 | all exact | 17/17 exact; 4,295,897 cycles measured vs 4,296,056 predicted (0.004 %) | exact (RTL, 27 s) | 254 ms, 46 % below one block |
| MNIST edge filter | 1 | exact | full 28 x 28 exact, 461,564 cycles | exact (RTL, 7 s) | 32.8 ms |
| DeepGate | 10 | all exact | 2 small layers simulated; 8 stay on the 4-bit path (640 1-bit tiles each) | exact (Python engine) | 13.8 s: the weights cannot stay resident |

## The 1-bit hardware path and the new X2 IP

The chip's X2 stores one bit per cell, so the hardware gets the 1-bit form of every model: 16 cells per INT8 weight
(two signed banks of 8 binary digits), the engine adding the digit results with their place values. Since G68 the
pipeline's deployment engine is the 1-bit `x2_engine2`, and every bundle carries its bitstream (`engine/x2_engine2.bit`).

Chip `sky130-reram-fpga` 7afd1c3 with X2 IP `sky130_bmlabs_reram` 950101a (the version the chip uses since 2026-11-26):

| check | result | command |
|---|---|---|
| Python X2 golden == the new X2 model | 5/5 scenarios exact, including `wishbone_noise`: direct mode ignores random Wishbone writes to the X2's address (a bench copy that lets the X2 listen for 20 µs changes 24 results) | `x2c sim x2 --sim` |
| 1-bit engine bitstream | 710/2160 cells, 35/36 pins, both X2, V0 audit 18220/18220, 17.09 MHz (OSS CAD Suite 2026-11-18, as in CI; 17.86 MHz with the 2026-11-28 nightly) | `x2c build --example x2_engine2` |
| the engine's real bitstream on the new configured fabric | MNIST's whole chip program exact (1568 reads, 515,441 cycles), X2 settings from the bitstream, 2/2 wrong bitstreams rejected | `x2c sim fabric --workload mnist --controls` |
| 1-bit chip program == 4-bit model | new random input, every tensor identical: MobileNetV2 21/21, MNIST 2/2 (engine RTL), DeepGate 10/10 | `x2c run deploy/<m> --random 1` |
| deployments | MobileNetV2 17/17 layers exact on the engine RTL; MNIST, DeepGate exact; all bundles replay | `x2c pipeline` |

Latency, A1's plan scheduled over both blocks at 14 MHz (`latency_1bit` in each deploy report):

| model | 1-bit cells (the chip) | 4-bit cells (software setting) |
|---|---|---|
| MobileNetV2 | 963 ms | 254 ms |
| MNIST edge filter | 32.8 ms | 32.8 ms (its weights are already 0/1) |
| DeepGate | 55.2 s | 13.8 s |

1-bit needs 4x the cells of 4-bit, so programming takes about 4x longer; compute is unchanged.

The new X2 IP has a second interface (Wishbone) chosen by `interface_sel`. The harnesses now tie the new pins as the
chip's `src/fabric_wrapper.sv` does. Left open, the X2 accepts no command: the old bench on the new model logs
`F timeout waiting for cmd_ready` on every beat; A3's build triage names it `x2_interface_not_selected`.

## The engine: two X2 blocks


| layer | tiles | one block | two blocks | cut | predicted cut | model error |
|---|---|---|---|---|---|---|
| conv | 4 | 374,437 | 172,450 | 53.9 % | 53.9 % | ≤ 0.01 % |
| depthwise | 4 | 135,146 | 68,315 | 49.5 % | 49.5 % | ≤ 0.03 % |
| pointwise | 8 | 238,406 | 122,496 | 48.6 % | 48.6 % | ≤ 0.04 % |
| fully connected | 5 | 309,211 | 174,880 | 43.4 % | 43.4 % | ≤ 0.02 % |

One block programs while the other computes. A1 assumed this; the RTL measurement confirms it, and A1's cost model
predicts every cut. Source: `x2c sim engine2 --sim` (BM behavioral X2, 1-bit cells).

## The engine's bitstream on the configured fabric

`x2c sim fabric --workload mnist --controls` (pipeline stage 10). The chip's fabric RTL (`classic_fabric_reram`: its
tiles generated with the same FABulous revision as the chip's build plugin) is configured with the 1-bit engine's real
bitstream (`chip_build/x2_engine2`, 710/2160 logic cells, 35 pins) and wired to the chip team's behavioral X2 macro as
`src/fabric_wrapper.sv` wires the real one. MNIST's chip program is replayed through the 35 pins.

| check | result |
|---|---|
| MNIST edge filter, whole image | exact: 1568 of 1568 reads equal the packer's expected values; 515,441 cycles (estimate 492,596) |
| X2 settings (TARGET_SET/RESET, cycles, TDC) | come out of the fabric's configuration bits equal to the engine's |
| empty configuration | rejected: no answer in 174,100 clocks to a short program that the correct bitstream answers in 8,705 |
| another design's bitstream (relu8 operator) | rejected: no answer in 174,100 clocks to the same program |
| baked fabric size | 11,906 cells after the configuration constants are propagated; small enough for Icarus, where loading the bitstream into the full fabric needs more than 6 GB |

Evidence: configured-fabric RTL simulation with the chip team's behavioral X2; not timing-annotated, not silicon.
The 4-bit cell mode cannot be run this way: the chip team's X2 model is 1-bit.

## Chip builds

| design | logic cells | pins | X2 | Fmax | V0 bitstream audit |
|---|---|---|---|---|---|
| `x2_engine2` (1-bit, the deployment engine) | 710 / 2160 | 35 / 36 | 2 / 2 | 17.1 MHz (chip 7afd1c3) | 18220/18220 bits |
| `x2_engine2_4bit` (4-bit software setting) | 1790 / 2160 | 35 / 36 | 2 / 2 | 15.2 MHz (chip 7afd1c3) | 47582/47582 bits |
| A2's operators (`relu8`, `add8_sat`, `requant_i32_i8`) | per operator | ≤ 36 | — | ≥ 14 MHz | complete; netlist simulation = NumPy |

The first 4-bit engine reached only 7.8 MHz (an accumulator multiplexer and a 32-bit adder in one clock); a registered
read stage with forwarding fixed it. Source: `x2c build --example x2_engine2_4bit`, [chip.md](internals.md#the-chip-profile-flow-and-bitstream-audit).

Timing depends on the tool build: fmax is nextpnr's estimate, and placement changes between nightly builds. The
numbers here come from OSS CAD Suite 2026-11-18 (CI pins it). The same 4-bit engine source gives 15.17 MHz with that
build and 12.29 MHz with the 2026-11-28 nightly (chip 7afd1c3), so its margin above 14 MHz is not guaranteed across tool versions.

## The conv epilogue on the chip

The chip finishing a conv itself (TFLite-exact requant, then SiLU as a 256-entry table) so the host reads 1 byte
per output instead of a 4-byte sum ([x2.md](internals.md#the-conv-epilogue-on-the-chip-x2_engine2_epi)).

| check | result |
|---|---|
| YOLO26n convs whose whole sum fits one tile | 16 of 102 (11 followed by SiLU), 25.1 % of the conv output values |
| those 16 finished the operator's way vs TFLite | 16/16 exact, 4,392,000 values |
| requant as adds and shifts vs TFLite's C code | proved for every input (Yosys SAT) |
| Verilog vs model in simulation | 5,136/5,136 values; 9 planted bugs caught |
| 4-bit engine + epilogue on the chip | does not fit: 2419/2160 logic cells |
| 1-bit engine + epilogue on the chip | fits: 1378/2160 logic cells, 26/36 RAM, 4/18 multipliers, 36/36 pins, 17.36 MHz, audit 37602/37602 bits |
| YOLO26n read-back saved | 3.8 % (351.0 to 337.8 MB per image) |

The finding is negative, and measured. Read-back is dominated by the convs whose sums are split over several tiles,
which the epilogue cannot reach, so for a YOLO-size model it is not worth its cells (beside the 4-bit engine it does not fit
at all). It does pay for models
whose layers fit one tile (the small MobileNetV2: all 17 layers), and a bigger crossbar or on-chip partial-sum storage
would extend it to the big convs.

## Formal proofs

23/23 (`x2c formal`): the operators and the epilogue's requant equal independent specifications for **all** inputs (Yosys SAT), the
chip-synthesized netlists equal their RTL, Verilator lint is clean, the engine handshake passes a bounded check, and
deliberately broken copies are caught. The proof found a real bug in the chip's stock signed-multiply map (below).

## The agents with a real model

`qwen/qwen3-coder` through OpenRouter, 3 runs, about US$0.05 per full run (`x2c eval agents --llm openrouter
--repeat 3`). The model proposes; a validator, checker or oracle decides.

| agent | over 3 runs | note |
|---|---|---|
| A1 | legal plan 3/3 | the small MobileNetV2 has one legal plan: this shows rule-following, not choice |
| A2 | 11/12 operators; 20/20 after a fix hint | the failures were one Verilog mistake (`8'sd-128`), now explained by a hint |
| A2 bench (clocked) | 5/9: MAC 3/3, ALU 2/3, FIFO 0/3 | clocked designs are a real step up |
| A3 | the model alone 34/36 causes; with the evidence checks 36/36 | its 2 wrong guesses were rejected by the evidence |
| A4 | 13/13 planted bugs caught every run | 3 were caught only by the model's own generated tests |

GPT and Claude models are not measured yet (the OpenRouter key in use is refused by them).

GitHub run #33 (`full`, `llm = openrouter`, 2026-12-02, US$0.09 in all): A1 legal plan 1/1; A2 relu8 and add8_sat
verified, then OpenRouter refused one request with a 403 "blocked by content filter" and A2 stopped before requant
(since G69/G70 the host that refused is named, the request is retried without it, and only then the next model or the agent's code); A2 bench 2/3 (FIFO failed
again: 4465/17474 output values differ); A3 the model alone 10/12, with the evidence check 12/12 (both wrong guesses
were on bugs it had never seen, and were rejected); A4 13/13.

## Are the tests strong enough? Mutation testing

A test suite is only worth what it catches, so bugs are planted on purpose, one small change at a time (a flipped
comparison, `+` for `-`, a constant off by one), and the tests must fail. A change that cannot alter any result is
proven harmless (RTL: by Yosys SAT) or explained with a written reason (Python), and not counted.


| suite | mutants | caught | harmless | missed |
|---|---|---|---|---|
| RTL checkers: 7 reference designs (`x2c eval mutation`) | 122 | 107 | 15 (SAT-proven) | 0 |
| compiler Python: 7 modules (`x2c eval code-mutants`) | 1603 | 1395 | 208 (each explained) | 0 |

The first runs did miss bugs, and each one led to a fix:
- no test hit a rounding tie, so the 16 tie inputs were added;
- the INT8 code was only checked by a test that is skipped without TFLite, so per-op tests were added;
- the tool itself ran stale cached code, which is now fixed.

Details: [verification.md](internals.md#verification).

## Findings for the chip team

1. **Signed multiplies on the hard multiplier are wrong in the chip's stock map**: acc = -2³¹ gives +127 instead
   of -128. A corrected map is used here without editing the chip repo; the latest upstream still has the original
   ([chip.md](internals.md#signed-multiplies-on-the-hard-multipliers)).
2. The repo's IOBUF simulation model has the enable inverted (simulation only), and `prims.v` LUTFF_SSE uses an
   undeclared `R` ([verification.md](internals.md#operators-on-the-chip-x2c-chain---target-chip)).
3. A 640 x 640 detector needs every weight reprogrammed per image and about 5.9 GB of host traffic per image (above).
4. Finishing conv outputs on the chip (requant + SiLU) reaches only the convs whose sum fits one 32-row tile: 16 of
   YOLO26n's 102, 3.8 % of its read-back. More crossbar rows, or partial-sum storage next to the engine, would change
   that.
5. The 4-bit engine's timing margin depends on the nextpnr build: 15.17 MHz with OSS CAD Suite 2026-11-18, 12.29 MHz
   with the 2026-11-28 nightly (needs 14). The 1-bit deployment engine keeps its margin with both (17.09 / 17.86 MHz). Real silicon timing needs the chip's own timing data.
6. Still needed from the team: the 4-bit cell programming commands and cell rule, ReRAM programming time, what drives
   the pins on a real board, and how INT8 values become PWM.

## Not proven yet

- the configured fabric with timing (it is simulated without delays), and the operators on the configured fabric;
- timing-annotated simulation, and timing across nextpnr versions (see the chip builds above);
- silicon;
- the 4-bit cell rule, which is assumed; 4-bit is a software setting (the chip's X2 stores 1 bit; all 1-bit results are computed);
- the engine beyond 10 clocks in the bounded check;
- the agents with more than one model, and on designs or bugs from real users.
