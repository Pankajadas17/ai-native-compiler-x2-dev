# ai-native-compiler-x2

[![ci](https://github.com/Pankajadas17/ai-native-compiler-x2/actions/workflows/ci.yml/badge.svg)](https://github.com/Pankajadas17/ai-native-compiler-x2/actions/workflows/ci.yml)

AI agents and a verification framework that compile INT8 neural networks onto the **sky130 ReRAM FPGA**
([mole99/sky130-reram-fpga](https://github.com/mole99/sky130-reram-fpga), fabric `classic_fabric_reram`): two 32 x 32
ReRAM compute-in-memory crossbars (X2) and a FABulous eFPGA. Any fully INT8 `.tflite` model goes in; out come a plan,
the X2 cell contents, the exact bytes a host sends to the chip, and a run on your own input or picture. Every stage is
checked against an independent reference, and that check, not an agent, decides PASS.

## Results

| | |
|---|---|
| **YOLO26n, fully INT8** | all 102 convolutions exact on the X2 path, all 440 ops exact chained against TFLite, new images 0 of 1800 output values different |
| **Deployment** | MobileNetV2: 17/17 layers exact on the engine RTL, 4.30 M cycles measured, A1's prediction within 0.004 % |
| **Engine** | 1790/2160 logic cells, 35/36 pins, both X2 crossbars, 15.3 MHz, bitstream audited bit for bit; two X2 blocks cut latency 43-54 % |
| **Formal** | 25/25; the proof found a signed-multiply bug in the chip's stock hard-multiplier map |
| **Test strength** | planted bugs: RTL checkers 107/107 caught, compiler Python 1395/1395 caught (harmless changes proven or explained) |

The size of a real detector is a finding in itself: YOLO26n needs 38,034 X2 tiles and about 5.9 GB of host bytes per
image, so ReRAM programming time and the host link decide whether it is practical. All numbers, figures, sources and
evidence levels are on the **[results page](docs/results.md)**.

## How it works

| agent | job | decided by |
|:-----:|-----|------------|
| A1 | partition the model (matrix ops → X2, the rest → eFPGA/host) and schedule tiles over both X2 blocks | a validator and a cycle model fitted to simulation |
| A2 | write eFPGA operators in Verilog (`relu8`, `add8_sat`, `requant_i32_i8`, ...) | Yosys evaluation vs NumPy, the chip build, a formal proof |
| A3 | name the cause of a failed run from its logs, and repair mechanical causes | rules first; an LLM answer must match the evidence |
| A4 | generate tests and report the chip status | the Python oracle |

The agents run on OpenAI's Agents SDK with models through OpenRouter (`qwen/qwen3-coder` by default), or on free no-model
stand-ins. Around them, the compiler packs weights into X2 tiles, writes the chip program (32-bit host ops per layer),
and runs it on a Python model of the engine or on the engine RTL with the chip repo's behavioral X2. The non-matrix ops
of a `.tflite` model run on the host, written as TFLite's reference kernels.

The chip's resources and what the deployment engine uses:

| primitive | available | used | role |
|:---:|:---:|:---:|---|
| RERAM_CIM_32x32 | 2 | 2 | the X2 crossbars: matrix-vector products |
| FABULOUS_LC | 2160 | 1790 | command sequencer, read pipeline, accumulator banks |
| IOBUF | 36 | 35 | host interface: clock, reset, command beats, results |
| MACC_8x8_20 | 18 | 0 | used by the requantize operator |
| GBUF | 4 | 1 | clock |

The engine bitstream is the same for every model; a model is deployed by programming the X2 cells and running a host
program.

## Quick start

Linux or WSL. [uv](https://docs.astral.sh/uv/), and for the chip commands the
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) (Yosys 0.70+, nextpnr, Icarus, SymbiYosys, Verilator); the results were measured with the 2026-11-18 release, which CI pins.

```console
git clone https://github.com/Pankajadas17/ai-native-compiler-x2 && cd ai-native-compiler-x2
git clone https://github.com/mole99/sky130-reram-fpga                      # the chip: only read, never modified
git -C sky130-reram-fpga checkout e0790eb11a1e95914f2beb8f175396a0924144ed
git -C sky130-reram-fpga submodule update --init --recursive
uv sync --all-extras
```

```console
uv run x2c pipeline --model mnist                       # one model end to end: deploy, run on a new input, report
uv run --with ai-edge-litert --with pillow x2c pipeline --model your_model.tflite --image photo.jpg
uv run x2c pipeline                                     # the whole system, 11 stages (chip tools), about 10 minutes
```

```text
[4/11] Deployment engine bitstream ... PASS
      1790/2160 cells, 35/36 pins, both X2, V0 audit 47451/47451, 15.31 MHz >= 14
        saved here: chip_build/x2_engine2_4bit/x2_engine2_4bit.bit
        ...
PIPELINE PASS: 11/11 stages
summary saved here: reports/pipeline/REPORT.md
```

`uv run x2c` lists every command; `x2c <command> --help` explains one. The **[user guide](docs/guide.md)** walks
through deploying your own model, running it on pictures, reading the reports, self-repair, and checking the system.
Everything above is free; only the agents with a real model use a paid API key ([guide, section 8](docs/guide.md#8-the-agents-with-a-real-model-paid)).

## Not proven yet

The X2 is the chip repo's behavioral model and the engine runs as RTL in simulation. Not yet covered: the configured
fabric (the chip's tile RTL loaded with the bitstream), timing-annotated simulation, silicon, and the 4-bit cell rule,
which is assumed (the chip's X2 model is 1-bit; every 1-bit result is computed). Every report states its evidence level.

## Documentation

| | |
|---|---|
| [docs/guide.md](docs/guide.md) | **start here**: set up, deploy, run, read the results, when something fails |
| [docs/results.md](docs/results.md) | every result with its command, figures, findings for the chip team |
| [docs/pipeline.md](docs/pipeline.md) | every pipeline stage, its output, replaying a bundle |
| [docs/deploy.md](docs/deploy.md) | from a model to a verified bundle, the chip program, the host runner, `.tflite` models |
| [docs/chip.md](docs/chip.md) | chip profile, chip flow, bitstream audit, the signed-multiplier fix |
| [docs/x2.md](docs/x2.md) | X2 golden model, packing, recombiner, bridge, engines, real layers |
| [docs/agents.md](docs/agents.md) | the agents, their models and cost caps, A1's schedule, A3's diagnosis and repair, A4 |
| [docs/verification.md](docs/verification.md) | mutation testing, formal proofs and lint, operators on the chip, benchmark stages |
| [docs/development.md](docs/development.md) | layout, public mode, CI, maintainer tools, keeping the code clean |

## Repository layout

```
src/x2c/          the package: cli.py (the x2c command), commands/, agents/, compiler/, chip/, verification/,
                  inputs/, media.py (pictures in and out), bmsemi/ (bridges to the private model repository)
hardware/         designs/ (X2 recombiner, bridge, engines), operators/ (A2's verified operators),
                  formal/, sim/ (testbenches), test_designs/ (small designs for the flow tests)
specifications/   chip profile, hardware config, fabric costs, pinned repos
tests/            the test suite (1100+ tests) and its fixtures
docs/             the guide, results and the pages above; figures/ (made by tools/make_figures.py)
tools/            maintainer scripts: pre-push check, public export, fixtures, figures
```

## Public mode

The development team also uses a private model repository with its own trained models. Without it, everything above
still runs: deployment uses the public stand-in graphs in `tests/fixtures/ir_public/`, the tests that need the private
repository are not collected, and the reports say "PUBLIC mode". The CI badge runs exactly this.

## Feedback

Issues are welcome: anything unclear, unconvincing or wrong in the verification approach, the agents' role, the
evidence, or the code.

## License

No license has been chosen yet. The code is visible for review and feedback, but is not yet licensed for reuse.
