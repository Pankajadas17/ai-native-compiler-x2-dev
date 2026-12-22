# AI-Native Compiler for the sky130 ReRAM FPGA

A compiler and verification framework that deploys INT8 neural networks onto the
[sky130 ReRAM FPGA](https://github.com/mole99/sky130-reram-fpga) (fabric `classic_fabric_reram`): a FABulous eFPGA
with two BM Labs ReRAM compute-in-memory crossbars (X2).

AI agents assist with mapping, hardware operators and failure diagnosis. Every result is accepted or rejected by a
deterministic, bit-exact check against an independent reference (TensorFlow Lite, or the model owner's own code).

The deployment engine uses the following primitives of the fabric:

|    Primitive    | Available | Used |                              Role                              |
|:---------------:|:---------:|:----:|:--------------------------------------------------------------:|
| RERAM_CIM_32x32 | 2         | 2    | Matrix-vector products (convolutions, fully connected layers). |
| FABULOUS_LC     | 2160      | 710  | Command sequencer, read pipeline, accumulator banks.           |
| IOBUF           | 36        | 35   | Host interface: clock, reset, command beats, results.          |
| MACC_8x8_20     | 18        | 0    | Used by the requantization operator.                           |
| GBUF            | 4         | 1    | Clock.                                                         |

The engine bitstream is the same for every model. A model is deployed by programming the X2 cells and running a host
program; matrix operations run on the X2, all other operators on the host.

The X2 stores one bit per cell, so the hardware path uses **1-bit cells**: each INT8 weight becomes 16 cells (a positive
and a negative bank, 8 binary digits each), and the engine adds the digit results with their place values. The compiler
also keeps a 4-bit cell setting (4 cells per weight) for software studies. The pipeline proves on every run that the
1-bit chip program produces exactly the same tensors as the 4-bit model.

The compilation flow:

1. **Convert**: `.onnx` / `.keras` / SavedModel are quantized to a fully INT8 `.tflite` (`x2c convert`).
2. **Frontend**: the model is lowered to a common IR (operators, weights, quantization parameters).
3. **Partition (A1)**: matrix operators are assigned to the X2 and tiles are scheduled across both crossbars.
4. **Pack**: weights are encoded into 32x32 X2 tiles; inputs are applied bit-serially.
5. **Generate**: the host program and the engine command stream are emitted per layer.
6. **Verify**: the X2 path is executed on the engine model, the engine RTL, and the engine's real bitstream loaded into
   the chip's fabric RTL, and compared element-wise with the reference.
7. **Deploy**: everything is written to a self-contained bundle in `deploy/<model>/`.
8. **Run**: the bundle executes on new inputs, verified again; failures are diagnosed by A3 and repaired.

## Requirements

> [!NOTE]
> The chip repository is a read-only dependency. Clone it, with submodules, into the project folder:
>
> ```console
> git clone https://github.com/mole99/sky130-reram-fpga
> git -C sky130-reram-fpga checkout 7afd1c3b3b51393a5444c4319ae74d97c1106ab1
> git -C sky130-reram-fpga submodule update --init --recursive
> ```

The project uses [uv](https://docs.astral.sh/uv/) on Linux or WSL:

```console
uv sync --all-extras
```

The hardware steps (bitstream, simulation, formal proofs) also need the
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) on `PATH`. The results were measured with release
2026-11-18.

The team's models are read from [BMsemi_Model](https://github.com/BMsemi/BMsemi_Model) at the commit pinned in
`config/external_repos.json`.

## Deploy a Model

To deploy one of the team's models, use its name (`yolo26n`, `mobilenetv2`, `deepgate`, `mnist`, `tcam`):

```console
uv run x2c deploy mnist
```

To deploy your own fully INT8 `.tflite` model:

```console
uv run --with ai-edge-litert==2.4.1 x2c deploy model.tflite
```

ONNX and Keras models are converted first. Provide a few sample inputs for calibration:

```console
uv run --with tensorflow-cpu==2.21.0 --with ai-edge-litert==2.4.1 x2c deploy model.keras --calib images/
```

The bundle is written to `deploy/<model>/` and `report.json` states whether the deployment is `VERIFIED`.
PyTorch `.pt` files are not opened; export them to ONNX.

## Run a Deployed Model

To run a deployed model on a picture or an `.npy` input:

```console
uv run --with pillow x2c run deploy/yolo26n --image photo.jpg
```

Depending on the model, the output is `result.png` (detections), `top5.json` (classes), `edge_map.png` (MNIST) or
`output.npy`. Add `--engine rtl` to execute on the engine RTL in simulation, and `--repair N` to let the flow repair
mechanical failures.

## Run the Pipeline

To deploy and run a single model in one step:

```console
uv run --with ai-edge-litert==2.4.1 --with pillow x2c pipeline --model model.tflite --image photo.jpg
```

To run the complete system (operators, formal proofs, engine bitstream, simulation, three model deployments,
replay, the configured fabric, inference and status), run:

```console
uv run x2c pipeline
```

The summary is written to `reports/pipeline/REPORT.md`. `reports/pipeline/build.json` records the same run for
automation: every tool probed (command, version, exit code), every stage with its log, and the sha256 of every file it
saved. `x2c agent a3 --build` reads it and names the cause of the first failing stage.

The configured-fabric stage needs FABulous, in its own environment, to generate the fabric's tile Verilog once:

```console
python3 -m venv ~/.fabenv
~/.fabenv/bin/pip install "git+https://github.com/FPGA-Research/FABulous@9e2c46bfbd211f5492d71ab286cc89216f4e5697"
export X2C_FABULOUS_PYTHON=~/.fabenv/bin/python
```

## Run on GitHub

All of the above runs in GitHub Actions without a local setup. Each workflow is its own entry in the **Actions** tab
(**Actions → name → Run workflow**) and offers only the options it uses:

| Workflow | What it runs | Options |
|:--|:--|:--|
| `full` | Everything normal in one run: pipeline, demo steps, optionally a mapped or compare operation, models, tests; optionally the agent proof afterwards, as its own job | all of them |
| `pipeline` | `pipeline` (13 stages), `demo` (+ YOLO26n, MNIST, TCAM, a Keras model) or `model` (`all`, one, or a `file`) | model, model file, input, calibration, BMsemi revision |
| `mapped` | A model's layers on the X2 crossbars as its mapping file says (`mapped`), or one layer against a reference's embedding values (`compare`) | operation, model, model file, input, layers, embedding, resize, BMsemi revision |
| `e2e` | `x2c flow`: a model + its mapping file run on the X2 crossbars, chained to the final output, in order: inputs → mapping (team file; none: x2c writes one, A1 may improve it, code checks every choice) → check → TFLite reference → A4 tests of the file's risky spots → every layer on the crossbars + host ops → output vs TFLite (YOLO: boxes) → **the two files for the chip** in `flow/hardware/`: `1_efpga_bitstream.bit` and `2_crossbar_program.bin` (1-bit cells), checked from disk and in the fabric simulation → A3 only on a failure (repair: the fix agent tries in a copy, patch in the download, never merged). Every step logged (`flow/logs`). `none`/`mock` free, `openrouter` paid only when an agent runs | model or .tflite, mapping, input, layers, agents, repair, A4, hardware files |
| `agents` | The proof that A1-A4 work, on planted bugs: free stand-ins (`mock`) or a hosted model (`openrouter`, paid) | provider, LLM model, repeat, BMsemi revision |
| `llm_benchmark` | The same A1-A4 tasks for several models, to choose a model per agent (see `benchmarks/README.md`) | mode, model, provider, agents, repeat, spending cap, BMsemi revision |
| `test` | The test suite | BMsemi revision |

Set the BMsemi revision to `latest` to use the team's newest model weights instead of the pinned commit. The results
appear on the run's summary page and in the `results-…` artifact.

### Artifacts

Each run uploads `results-<run>-<n>`: `summary.md` (the report shown on the run's page), `summary.json` (the same in
machine-readable form) and every output, grouped by area. Paths inside the artifact mirror the repository with an area
prefix: `models/deploy/…` corresponds to `deploy/…`, and `efpga/chip_build/…` to `chip_build/…`. After the run summary,
the table follows the order in which the pipeline produces the artifacts.

|      Artifact       |                              Path                               |                                    Purpose                                    |
|:-------------------:|:---------------------------------------------------------------:|:-----------------------------------------------------------------------------:|
| Run summary         | `summary.json`                                                  | Verdicts, metrics and tool versions; compare runs to detect regressions.      |
| Operator bitstreams | `efpga/chip_build/chain_<op>/<op>_chip.bit`                     | Verified eFPGA operators (`relu8`, `add8_sat`, `requant_i32_i8`).             |
| Engine bitstream    | `efpga/chip_build/x2_engine2/x2_engine2.bit`                    | Loaded once onto the eFPGA (1-bit cells); `bitstream_audit.json` beside it records the bit-level audit. |
| X2 test vectors     | `x2/chip_build/x2_check/`                                       | Directed and matrix vectors with expected results for the X2 model.           |
| Deployment bundle   | `models/deploy/<model>/`                                        | Plan, X2 cell program and host program; re-runnable with `x2c replay`.        |
| Reference outputs   | `models/deploy/<model>/expected.npz`                            | Expected per-layer results, for testing on hardware.                          |
| Chip program        | `models/deploy/<model>/chip_program/`                           | Per-layer host byte streams (`.bin`), cell layout (`cells.npz`), expected reads (`check.npz`) and a `manifest.json`. |
| Configured fabric   | `fabric/chip_build/fabric_sim/x2_engine2/configured_fabric.v`   | The fabric RTL with the engine bitstream applied, for further simulation.     |

A passing `full` run on the pinned commits is the regression baseline for changes to the chip repository, the X2 model
or the toolchain. GitHub keeps artifacts for 90 days.

## Verification

Every stage is checked against an independent reference:

|          Check           |                                      Result                                      |
|:------------------------:|:--------------------------------------------------------------------------------:|
| YOLO26n (full INT8)      | 102/102 convolutions and 440/440 operators bit-exact against TFLite.             |
| Other `.tflite` models   | MobileNetV2/V3, EfficientNet-B0, MLP, CNNs, 1-D audio: bit-exact.                |
| TCAM                     | Every search identical to the team's reference implementation.                  |
| Deployment on the RTL    | MobileNetV2: 17/17 layers bit-exact, 4.30 M cycles, A1 estimate within 0.004 %. |
| Engine bitstream (1-bit) | 710/2160 cells, 35/36 pins, 17.1 MHz, audited bit for bit.                      |
| 1-bit = 4-bit            | Every tensor of the 1-bit chip program identical to the 4-bit model, new inputs. |
| X2 interfaces            | Direct mode ignores random Wishbone traffic (the X2 IP's second interface).     |
| Configured fabric        | MNIST's chip program bit-exact with the engine's bitstream in the chip's fabric RTL. |
| Formal proofs            | 23/23; found a signed-multiply bug in the stock multiplier techmap.             |
| Mutation testing         | Injected bugs caught: RTL checkers 107/107, compiler 1395/1395.                  |

Not yet covered: timing-annotated simulation and silicon. The 4-bit cell mode is a software setting only: the chip's X2
stores 1 bit. YOLO26n's full-integer `.tflite` stores boxes, scores and class indices in one INT8 output
(scale 0.306), so its boxes are coarse; x2c reproduces TFLite exactly, and the float-output `yolo26n_int8.tflite`
does not have this limitation. See [docs/results.md](docs/results.md) for every result and its evidence level.

## Agents

Four agents take part in the flow. Each one is a language model with a fixed set of tools, and each one has a
deterministic checker that decides whether its output is accepted. **The model proposes; code decides.** A wrong answer
from the model is rejected and never reaches the chip or the results.

| Agent | Role in the flow | Input | Output | Accepted by | Without a model |
|:-----:|---|---|---|---|---|
| A1 | Mapping and schedule | the model's IR, `config/hardware_config.json` | `plan.json`: which operators run on the X2, which tiles stay resident, which block runs each tile | `validate_partition` and `validate_schedule` (legality, fabric budget, 36 pins); kept only if at least as fast as code's best schedule | baseline plan + code's best schedule |
| A2 | Hardware operators | an operator spec (`add8_sat`, `relu8`, `requant_i32_i8`, ...) | Verilog for the eFPGA | Yosys netlist vs NumPy on every input, then the chip build and a formal proof | operator marked NOT VERIFIED |
| A3 | Failure diagnosis | logs and reports of a failed run (`--build`: `reports/pipeline/build.json`) | one cause from a fixed menu, with its evidence | the cause must be supported by the log evidence (rule base) | rule base alone |
| A4 | Verification | the chip reports and the X2 simulator | generated tests and the chip status | the Python reference model (oracle) and a replay against planted bugs | facts from the reports |

**Repair.** When A3 names a cause, the repair loop re-runs the failed stage with the fix for that cause (at most two
attempts, never the same fix twice). For a deployment that is not exact, `x2c fix` hands A3's cause to the fix agent,
which may edit only the X2 path (`compiler/x2.py`, `verification/x2_checks.py`) on a branch for review.

### How the agents run

| Part | Implementation |
|---|---|
| Agent loop | OpenAI Agents SDK; models through OpenRouter, one per agent by default (A1/A2/A3 `openai/gpt-oss-120b`, A4 `qwen/qwen3-coder`; `AGENT_MODELS`). `src/x2c/agents/llm.py` is the only file that imports the SDK. |
| Tools | each agent sees only its own tools (JSON schemas), e.g. A2's `test_verilog` to try a draft before submitting. |
| End-of-turn check | an agent may stop only when code agrees (A3 read the evidence and chose from the menu; A2 passed the checker; A1's plan is legal). Otherwise it gets the reason and continues, with a few send-backs at most. |
| Fallbacks | next OpenRouter model on 429/5xx (`BM_LLM_FALLBACKS`), then Groq (`GROQ_API_KEY`), then the agent's code alone. A request blocked by a host's content filter (403) is retried once without that host (OpenRouter `provider.ignore`); the host is skipped for the rest of the run, and `BM_LLM_IGNORE_PROVIDERS` skips hosts from the start. When no host is named, the model's hosts are tried one at a time. |
| Cost control | a spending cap per task (`BM_LLM_MAX_USD`, default US$1.00), checked after every call; tokens and cost printed per run. |
| Free stand-ins | `--llm mock`: rule-based, no key, no network. Used by the pipeline and the tests; labelled as not a model. |

### Commands

```console
uv run x2c eval agents                          # A1-A4 with the free stand-ins (one table, saved to reports/agents/)
uv run x2c agent a3 --build                     # name the cause of the first failing pipeline stage (free, rules)
uv run x2c fix --workload deepgate --demo-bug sign   # A3 + the fix agent on a planted bug (free demo)
uv run x2c eval agents --llm openrouter         # A1-A4 with a real model: uses OPENROUTER_API_KEY, about US$0.05
uv run x2c eval agents --llm openrouter --repeat 3   # three runs, to measure how stable the model is
```

### Results with a real model

`qwen/qwen3-coder`, three runs (`x2c eval agents --llm openrouter --repeat 3`):

| Agent | Result | Note |
|:-----:|---|---|
| A1 | legal plan 3/3 | |
| A2 | 11/12 operators; 20/20 after a fix hint | the failures were one Verilog mistake, now explained by a hint |
| A2 (clocked: ALU, MAC, FIFO) | 5/9 | the FIFO is not yet solved by the model |
| A3 | 34/36 causes by the model; 36/36 with the evidence check | the evidence check rejected its 2 wrong guesses |
| A4 | 13/13 planted bugs caught every run | 3 caught only by the model's own generated tests |

With the free stand-ins, the evaluation scores 33/33 in every CI run; that checks the agents' code and checkers, not a
model. Details: [docs/internals.md](docs/internals.md#the-agents) and [docs/results.md](docs/results.md#the-agents-with-a-real-model).

## Repository Structure

```
src/x2c/          the x2c package: frontend/, compiler/, verification/, agents/, chip/, commands/
hardware/rtl/     synthesizable Verilog: X2 engines, eFPGA operators, corrected multiplier techmap
hardware/verify/  testbenches, simulation models, formal properties
config/           chip profile, hardware configuration, fabric costs, pinned external repositories
tests/            the test suite and recorded fixtures
docs/             guide, internals, results
tools/            CI summary and pre-push checks
```

## Documentation

- [docs/guide.md](docs/guide.md): installation, deployment, inference, reports, repair and the pipeline in detail.
- [docs/internals.md](docs/internals.md): the X2 data path, the engine, the chip flow and the verification methods.
- [docs/results.md](docs/results.md): every result with its command and evidence.

## License

No license has been chosen yet. The code is published for review and is not yet licensed for reuse.
