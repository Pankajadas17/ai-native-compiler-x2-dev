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
| FABULOUS_LC     | 2160      | 1790 | Command sequencer, read pipeline, accumulator banks.           |
| IOBUF           | 36        | 35   | Host interface: clock, reset, command beats, results.          |
| MACC_8x8_20     | 18        | 0    | Used by the requantization operator.                           |
| GBUF            | 4         | 1    | Clock.                                                         |

The engine bitstream is the same for every model. A model is deployed by programming the X2 cells and running a host
program; matrix operations run on the X2, all other operators on the host.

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
> git -C sky130-reram-fpga checkout e0790eb11a1e95914f2beb8f175396a0924144ed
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

All of the above runs in GitHub Actions without a local setup. Go to **Actions → team → Run workflow** and select:

|    run     |                                           Description                                           |
|:----------:|:-----------------------------------------------------------------------------------------------:|
| `model`    | Deploy and run `all` models, one of them, or a `file` from the repository on an optional input. |
| `demo`     | The pipeline, then YOLO26n, MNIST, TCAM and a converted Keras model on sample inputs.           |
| `pipeline` | The complete pipeline.                                                                          |
| `tests`    | The test suite.                                                                                 |
| `agents`   | The agent evaluation, with free stand-ins (`mock`) or a hosted model (`openrouter`, paid).      |

Set `bmsemi` to `latest` to use the team's newest model weights instead of the pinned commit. The results appear on
the run's summary page and in the `results-…` artifact.

## Verification

Every stage is checked against an independent reference:

|          Check           |                                      Result                                      |
|:------------------------:|:--------------------------------------------------------------------------------:|
| YOLO26n (full INT8)      | 102/102 convolutions and 440/440 operators bit-exact against TFLite.             |
| Other `.tflite` models   | MobileNetV2/V3, EfficientNet-B0, MLP, CNNs, 1-D audio: bit-exact.                |
| TCAM                     | Every search identical to the team's reference implementation.                  |
| Deployment on the RTL    | MobileNetV2: 17/17 layers bit-exact, 4.30 M cycles, A1 estimate within 0.004 %. |
| Engine bitstream         | 1790/2160 cells, 35/36 pins, 15.3 MHz, audited bit for bit.                     |
| Configured fabric        | MNIST's chip program bit-exact with the engine's bitstream in the chip's fabric RTL. |
| Formal proofs            | 23/23; found a signed-multiply bug in the stock multiplier techmap.             |
| Mutation testing         | Injected bugs caught: RTL checkers 107/107, compiler 1395/1395.                  |

Not yet covered: timing-annotated simulation, silicon, and the 4-bit cell mode (assumed; the chip team's X2 model is
1-bit, so the configured-fabric check runs the 1-bit engine). See [docs/results.md](docs/results.md) for every result and its evidence level.

## Agents

| Agent |                    Task                    |                 Accepted by                  |
|:-----:|:------------------------------------------:|:--------------------------------------------:|
| A1    | Partition the model and schedule X2 tiles. | Plan validator and calibrated cycle model.   |
| A2    | Write eFPGA operators in Verilog.          | NumPy equivalence, chip build, formal proof. |
| A3    | Diagnose and repair failed runs.           | Rule base and log evidence.                  |
| A4    | Generate tests and report the chip status. | Python reference model.                      |

The agents use the OpenAI Agents SDK with models through OpenRouter, or free deterministic stand-ins. The complete
flow works with the stand-ins.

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
