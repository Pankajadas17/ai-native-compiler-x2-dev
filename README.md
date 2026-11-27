# ai-native-compiler-x2

[![ci](https://github.com/Pankajadas17/ai-native-compiler-x2/actions/workflows/ci.yml/badge.svg)](https://github.com/Pankajadas17/ai-native-compiler-x2/actions/workflows/ci.yml)

AI agents and a verification framework that compile INT8 neural networks onto the **sky130 ReRAM FPGA**
([mole99/sky130-reram-fpga](https://github.com/mole99/sky130-reram-fpga), fabric `classic_fabric_reram`). One command
takes a model through partitioning, scheduling, Verilog, bitstream and simulation. Every stage is checked against an
independent reference, and that check, not an agent, decides PASS.

The chip's resources and what the deployment engine uses of them:

|    Primitive    | Available | Used by the engine |                       Role here                        |
|:---------------:|:---------:|:------------------:|:------------------------------------------------------:|
| RERAM_CIM_32x32 | 2         | 2                  | the X2 crossbars: matrix-vector products, 4-bit cells   |
| FABULOUS_LC     | 2160      | 1792               | command sequencer, read pipeline, accumulator banks    |
| IOBUF           | 36        | 35                 | host interface: clock, reset, command beats, results   |
| MACC_8x8_20     | 18        | 0                  | used by the requantize operator (4)                    |
| GBUF            | 4         | 1                  | clock                                                  |

The engine bitstream is the same for every model. A model is deployed by programming the X2 cells and running a host
program.

## The agents

| Agent | Job | Decided by |
|:-----:|-----|------------|
| A1 | partition the model (matrix ops → X2, the rest → fabric/host) and schedule tiles over both X2 blocks | a validator and a cycle model fitted to simulation |
| A2 | write fabric operators in Verilog (`relu8`, `add8_sat`, `requant_i32_i8`, `x2_acc_step`); `--suite bench`: an ALU, a multiply-accumulate and a FIFO (clocked) | Yosys evaluation vs NumPy (bench: the Yosys gate netlist simulated cycle by cycle vs a golden model), chip build, formal proof |
| A3 | name the cause of a failed run from its logs | rules first; LLM answers are checked against the evidence |
| A4 | generate tests and report the chip status | the Python oracle |

Agents run on OpenAI's Agents SDK with models through OpenRouter (`qwen/qwen3-coder` by default; Groq as the last fallback), or with a fixed no-model stand-in;
an end-of-turn check makes each agent continue until a checker or validator accepts its work, and code decides the result.

## The pipeline

| # | Stage | What PASS means |
|:-:|-------|-----------------|
| 1 | Environment | tool versions recorded, chip repo found and fingerprinted |
| 2 | Fabric operators | each A2 operator through the chip flow: bitstream, V0 audit (every required bit decoded), netlist simulation = NumPy, timing ≥ 14 MHz |
| 3 | Formal | operators equal independent specs for **all** inputs; chip-synthesized netlists equal their RTL; Verilator lint clean; engine handshake bounded-checked |
| 4 | Engine bitstream | `x2_engine2_4bit`: built (or reused if unchanged), audited, meets 14 MHz |
| 5 | X2 model | the Python X2 model equals the X2 developer's Verilog model on the same commands |
| 6 | Engine simulation | the two-block engine is exact; measured cycles match A1's cost model |
| 7 | Deploy | MobileNetV2-style CNN, MLP chain, edge filter: every tensor bit-exact, layers run on the engine RTL |
| 8 | Replay | each deployment bundle reproduces its results from its own files |
| 9 | Status | chip repo unchanged; open X2 facts listed |

## Setup

> [!NOTE]
> Linux, or WSL on Windows. Clone the chip repository **inside this one**, with submodules, at the pinned commit in
> `specifications/external_repos.json`. It is only read, never modified:
>
> ```console
> git clone https://github.com/Pankajadas17/ai-native-compiler-x2 && cd ai-native-compiler-x2
> git clone https://github.com/mole99/sky130-reram-fpga
> git -C sky130-reram-fpga checkout e0790eb11a1e95914f2beb8f175396a0924144ed
> git -C sky130-reram-fpga submodule update --init --recursive
> ```

- [uv](https://docs.astral.sh/uv/), then `uv sync --all-extras`. This installs everything from `pyproject.toml` and
  `uv.lock`, including `fasm` for the chip's bitstream generator.
- [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) with Yosys 0.70 or newer (nextpnr, Icarus,
  SymbiYosys and Verilator included). Put it on `PATH`, unpack it to `~/tools/chip/oss-cad-suite`, or set `CHIP_CAD`.

## Run the whole pipeline

```console
uv run x2c pipeline
```

```text
[4/11] Deployment engine bitstream ... PASS
      1792/2160 cells, 35/36 pins, both X2, V0 audit 47236/47236, 14.45 MHz >= 14
        saved here: chip_build/x2_engine2_4bit/x2_engine2_4bit.bit
        ...
PIPELINE PASS: 11/11 stages in about 8 min
summary saved here: reports/pipeline/REPORT.md
```

Each stage prints PASS or FAIL and where its results are saved. `reports/pipeline/REPORT.md` collects all of it, plus
what the run does not prove. Add `--rebuild` to rebuild the engine bitstream, `--with-tests` to also run the test suite,
and `--only`/`--skip` to pick stages.

## Run single steps

`uv run x2c` lists every command, grouped. `x2c <command> --help` shows its options. (With `.venv` activated, plain
`x2c` works too.)

#### Build the engine bitstream

```console
uv run x2c build --example x2_engine2_4bit
```

The bitstream, pin map (`design.pcf`), audit and timing log go to `chip_build/x2_engine2_4bit/`.

#### Run the A2 operators on the chip

```console
uv run x2c chain --op all --target chip --runner native
```

#### Formal proofs and lint

```console
uv run x2c formal                # or --part spec,netlist,lint,engine and --depth N
```

#### Deploy a model and replay its bundle

```console
uv run x2c deploy --workload mobilenetv2 --ir tests/fixtures/ir_public/invres_net.json --sim
uv run x2c replay deploy/mobilenetv2
```

The bundle in `deploy/<model>/` holds `plan.json`, `host_program.json`, `x2_program.npz` (cell levels per tile),
`expected.npz` and `report.json`. `--weights file.npz` loads real INT8 weights.

The bytes a host sends to the chip (1-bit cells), checked in Python and, with `--sim`, replayed on the engine RTL:

```console
uv run x2c package --workload mnist --sim        # deploy/mnist/chip_program/: manifest.json + one .bin per layer
```

Run a deployed model on any input: the bytes are made for that input at run time and sent to the engine:

```console
uv run x2c run deploy/mnist --random 5                # a new input; checked against the independent 4-bit replay
uv run x2c run deploy/mnist --input image.npy --engine rtl   # your own input, on the engine RTL (Ubuntu)
```

#### Simulate the X2 path

```console
uv run x2c sim x2 --sim          # Python X2 model == the X2 developer's Verilog model
uv run x2c sim engine2 --sim     # the two-block engine, cycles vs A1's cost model
```

#### Run all four agents with a real model

```console
uv run x2c eval agents                        # the no-model stand-ins: free
uv run x2c eval agents --llm openrouter       # a real model (OPENROUTER_API_KEY; paid, capped per task)
uv run x2c eval agents --llm openrouter --repeat 3   # 3 runs: scores, total, rate, range (3x the cost)
uv run --with yowasp-yosys x2c eval mutation          # free: auto-generated bugs vs the RTL checkers' tests
uv run x2c eval a4-mutants --module compute           # free: auto-generated bugs in the X2 chip model vs A4's tests
uv run x2c agent a2 --suite bench --llm openrouter    # A2 on an ALU, a multiply-accumulate and a FIFO (clocked)
```

#### Plan a real model file (.tflite)

```console
uv sync --all-extras                                  # once: adds the 'tflite' reader (pure Python, no TensorFlow)
uv run x2c agent a1 --workload bm_yolo26n_int8        # BMsemi's YOLO26n INT8: whole graph, checked against their spec
uv run x2c agent a1 --tflite path/to/model.tflite     # any .tflite file
uv run --with ai-edge-litert x2c eval yolo-layer0     # YOLO26n layer 0 on the X2 simulator: exact vs NumPy, vs TFLite
```

#### When a deploy is not exact: A3, then the fix agent

```console
uv run x2c fix --workload deepgate --demo-bug sign    # free demo: a known bug in a throw-away copy, found and undone
uv run x2c fix --workload deepgate --llm openrouter   # real model: fixes the X2 path on a branch you review and merge
```

#### When a chain run fails: A3 + automatic repair

```console
uv run x2c chain --op all --target chip --runner native --repair 2   # A3 names the cause; a mechanical fix runs (at most 2)
```

The default model is `qwen/qwen3-coder` (about US$0.06 for a whole run); pick another with `--model`.

One table at the end: each agent's result, time and cost, and the total (`reports/agents/REPORT.md`; every run is also
kept in `reports/agents/history/`).
See [docs/agents.md](docs/agents.md) for the models, the cost cap and the end-of-turn checks.

#### Tests

```console
uv run pytest -q
```

## Results

| | |
|---|---|
| Pipeline | 11/11 stages (the chip program and the host runner added 2026-11-27); before that 9/9 in about 5 minutes |
| Formal | 21/21. The proof finds a signed-multiply bug in the chip's stock `MACC_8x8_20` multiplier map (acc = −2³¹ gives +127, not −128); a corrected map in `src/x2c/chip/techmap/` is used without editing the chip repo. The latest upstream fabulous-tiles still has the original map |
| Engine | 1792/2160 cells, 35/36 pins, 14.45 MHz; two X2 blocks give 43–54 % lower latency than one; cycle model within 0.04 % |
| Deployment | MobileNetV2: 17/17 layers exact on the engine RTL, 4.30 M cycles (model error 0.004 %) |

### Agents with a real model

`qwen/qwen3-coder` through OpenRouter, 2026-11-24, `x2c eval agents --repeat 3` (about US$0.05 per full run). The
model only proposes; the column "decided by" in [The agents](#the-agents) says what decides.

| Agent | Over 3 runs | Note |
|:-----:|-------------|------|
| A1 | legal plan 3/3 | the tiny MobileNetV2 has exactly one legal plan, so this shows rule-following, not choice |
| A2 | 11/12 operators; 20/20 finished in the 6 runs after the fix hint | every earlier failure was one Verilog mistake (`8'sd-128`); a hint now explains it. 4 operators were cut off by an OpenRouter outage, which is counted apart, not as a failure |
| A2 bench | 5/9: `mac8` 3/3, `alu8` 2/3, `fifo4x8` 0/3 | clocked designs are a real step up; Qwen never got the FIFO's storage and same-cycle push + pop right in 4 attempts ([diagnosis](docs/agents.md)) |
| A3 | model alone 34/36 causes; system 36/36 | the model's 2 wrong guesses (on bugs outside its list) were rejected by the evidence checks |
| A4 | 13/13 planted bugs caught in every run | 3 hidden bugs were caught only by the model's generated tests, never by the fixed suite |

The OpenRouter key in use is refused by OpenAI and Anthropic models (HTTP 403), so GPT and Claude are not measured yet.

### Mutation testing of the RTL checkers

`x2c eval mutation` (free): every single small change a rule can make to the 7 reference designs, labelled by Yosys
SAT. **122 mutants: 107 caught, 15 proven harmless, 0 missed (100 %).** The first run found a real gap: no test hit a
rounding tie, so `acc * 19 + 511` (instead of `+ 512`) passed all 485 requant vectors; 16 tie inputs were added.
See [docs/verification.md](docs/verification.md#mutation-testing-of-the-rtl-checker-x2c-eval-mutation).

**Not proven yet:**
- the configured fabric (the chip's tile RTL loaded with the bitstream) in simulation;
- timing-annotated simulation;
- silicon;
- the 4-bit cell rule, which is assumed (the chip's X2 model is 1-bit);
- the engine beyond 10 clocks in the bounded check;
- the agents with more than one model, and on designs or bugs from real users (A3/A4 bugs are still our own catalogue).

## Repository layout

```
src/x2c/          the package: cli.py (the x2c command), commands/, agents/, compiler/, chip/, verification/,
                  inputs/, bmsemi/ (bridges to the private model repository)
hardware/         designs/ (X2 recombiner, bridge, engines), operators/ (A2's verified operators),
                  formal/, sim/ (testbenches), test_designs/ (small designs for the flow tests)
specifications/   chip profile, hardware config, fabric costs, pinned repos
tests/            the test suite and its fixtures
docs/             pipeline, deploy, chip, x2, agents, verification, development
tools/            maintainer scripts: pre-push check, public export, fixtures
```

## Public mode

The development team also uses a private model repository with its own trained models. Without it, everything above
still runs. Deployment uses the public stand-in graphs in `tests/fixtures/ir_public/`, and the tests that need the
private repository are not collected; the test header and the pipeline report say "PUBLIC mode". The CI badge runs
exactly this.

## Documentation

| | |
|---|---|
| [docs/pipeline.md](docs/pipeline.md) | every pipeline stage, its output, and replaying a bundle |
| [docs/deploy.md](docs/deploy.md) | from a model to a verified bundle; how layers map onto the chip |
| [docs/chip.md](docs/chip.md) | chip profile, chip flow, bitstream audit, the signed-multiplier fix |
| [docs/x2.md](docs/x2.md) | X2 golden model, packing, recombiner, bridge, engines, real layers, X2 facts and clock |
| [docs/agents.md](docs/agents.md) | A1's schedule, A3's chip diagnosis, A4 on the chip |
| [docs/verification.md](docs/verification.md) | formal proofs and lint, operators on the chip, benchmark stages |
| [docs/development.md](docs/development.md) | setup, layout, public mode, maintainer tools, fabric costs |

## Feedback

Issues are welcome. Report anything unclear, unconvincing or wrong in the verification approach, the agents' role,
the evidence, or the code.

## License

No license has been chosen yet. The code is visible for review and feedback, but is not yet licensed for reuse.
