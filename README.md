# ai-native-compiler-x2


AI agents and a verification framework that compile INT8 neural networks onto the **sky130 ReRAM FPGA**
([mole99/sky130-reram-fpga](https://github.com/mole99/sky130-reram-fpga), fabric `classic_fabric_reram`): two 32 x 32
ReRAM compute-in-memory crossbars (X2) and a FABulous eFPGA. Any fully INT8 `.tflite` model goes in; out come a plan,
the X2 cell contents, the exact bytes a host sends to the chip, and a run on your own input or picture. Every stage is
checked against an independent reference, and that check, not an agent, decides PASS.

## Results

| | |
|---|---|
| **YOLO26n, fully INT8** | all 102 convolutions exact on the X2 path, all 440 ops exact chained against TFLite, new images 0 of 1800 output values different |
| **Any INT8 `.tflite`** | MobileNetV2, MobileNetV3-Small, EfficientNet-B0, an MLP, CNNs, a 1D audio model: every op exact against TFLite, every matrix op on the X2 |
| **The team's TCAM** | 32 keys on the two X2 blocks, every search equal to the team's own search code and to their ZCU106 run on bus.jpg |
| **Deployment** | MobileNetV2: 17/17 layers exact on the engine RTL, 4.30 M cycles measured, A1's prediction within 0.004 % |
| **Engine** | 1790/2160 logic cells, 35/36 pins, both X2 crossbars, 15.3 MHz, bitstream audited bit for bit; two X2 blocks cut latency 43-54 % |
| **Formal** | 23/23; the proof found a signed-multiply bug in the chip's stock hard-multiplier map |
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
of a `.tflite` model run on the host, written as TFLite's reference kernels (see [which models work](#which-models-work)).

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
git clone git@github.com:Pankajadas17/ai-native-compiler-x2-dev.git && cd ai-native-compiler-x2-dev
git clone https://github.com/mole99/sky130-reram-fpga                      # the chip: only read, never modified
git -C sky130-reram-fpga checkout e0790eb11a1e95914f2beb8f175396a0924144ed
git -C sky130-reram-fpga submodule update --init --recursive
uv sync --all-extras
```

```console
uv run x2c pipeline --model mnist                       # one model end to end: deploy, run on a new input, report
uv run --with ai-edge-litert==2.4.1 --with pillow x2c pipeline --model your_model.tflite --image photo.jpg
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

### Which models work

One command for every model: `x2c deploy MODEL` (or `x2c pipeline --model MODEL` for deploy + run + report).

| model | where it comes from | how it is read | checked against |
|---|---|---|---|
| `yolo26n` | team repo: `Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite` | as any INT8 `.tflite` | TFLite |
| `mobilenetv2` | team repo: `Neuromorphic_compiler_V2/artifacts/compiler_graph.json` | the team compiler's graph | the team's graph rules |
| `deepgate` | team repo: `bm_models/models/deepgate.py` + its weights | the team's code, exact integer rescaling kept | the team's DeepGate code |
| `mnist` | team repo: `bm_models/models/mnist.py` | the team's code, its filter kernels | the team's MNIST code |
| `tcam` | team repo: `bm_models/models/tcam.py` | its own path (a search, not a network) | the team's TCAM search |
| any `.tflite` | your file, fully INT8 | read directly | TFLite |
| `.onnx`, `.keras`, `.h5`, SavedModel | your file | `x2c convert` to INT8 `.tflite` first (reused when unchanged) | TFLite, plus an accuracy report against the original |

The team's models are read live from `BMsemi_Model`, at the commit pinned in `specifications/external_repos.json`, or
the team's newest one on GitHub (`bmsemi = latest`, below). They are not converted: TFLite cannot hold DeepGate's
31-bit integer rescaling or MNIST's raw counts exactly. A pickled PyTorch `.pt` is never opened (loading one can run
any code): export it to ONNX. Every reader feeds the same pipeline: A1 plan, X2 packing, verification against the
reference above, bundle, run, outputs (`result.png`, `top5.json`, `edge_map.png`, `output.png`, `output.npy`).

**On the X2**: every matrix op: `CONV_2D` (also dilated, grouped, strided, any padding), `DEPTHWISE_CONV_2D` (also with
a depth multiplier), `FULLY_CONNECTED`, `TRANSPOSE_CONV`. **On the host, our own code, exact against TFLite's reference
kernels**: ADD, SUB, MUL, MEAN, SUM, MAX/AVERAGE_POOL_2D, RELU, RELU6, LEAKY_RELU, PRELU, HARD_SWISH, LOGISTIC, TANH,
ELU, SOFTMAX, CONCATENATION, SPLIT(_V), SLICE, STRIDED_SLICE, PACK, UNPACK, RESHAPE, SQUEEZE, EXPAND_DIMS, TRANSPOSE,
PAD, MIRROR_PAD, RESIZE_NEAREST/BILINEAR, DEPTH_TO_SPACE, SPACE_TO_DEPTH, SPACE_TO_BATCH_ND, BATCH_TO_SPACE_ND,
GATHER(_ND), TILE, ARG_MAX/MIN, MAXIMUM, MINIMUM, REDUCE_MAX/MIN/PROD, TOPK_V2, QUANTIZE, DEQUANTIZE, CAST, SHAPE,
BATCH_MATMUL, LESS, FLOOR_MOD. **Anything else** (or an op left in float32): the host runs TFLite's own kernel for
it, named in the report, still compared with TFLite. Not handled yet: models with more than one input.

```console
uv run --with ai-edge-litert==2.4.1 --with pillow x2c pipeline --model yolo26n            # a team model by name
uv run --with ai-edge-litert==2.4.1 --with pillow x2c pipeline --model your_model.tflite --image photo.jpg
uv run --with tensorflow-cpu==2.21.0 --with ai-edge-litert==2.4.1 x2c deploy your_model.keras --calib pictures/
uv run x2c bmsemi status                                  # pinned commit vs the team's newest
```

### On GitHub

Actions → team → Run workflow: **run** = `tests`, `pipeline`, `demo`, `agents`, or `model`. With `model`, pick
**model** (`all`, `yolo26n`, `mobilenetv2`, `deepgate`, `mnist`, `tcam`, or `file` + **model_file**, a path in this
repository), an optional **input** (picture or `.npy`), and **bmsemi**: `pinned` (repeatable; use for results you
present) or `latest` (the team's newest weights). Every summary names the BMsemi_Model commit it used. After a good
`latest` run, `x2c bmsemi pin latest` and a push make that commit the pinned one. A nightly `latest` run is in
`team.yml`, commented out (it uses Actions minutes).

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
| [docs/guide.md](docs/guide.md) | **start here**: set up, deploy, run, read the results, the pipeline, the deployment bundle, development |
| [docs/internals.md](docs/internals.md) | how it works: the X2 path and engines, the chip flow and audit, the agents, the verification |
| [docs/results.md](docs/results.md) | every result with its command, figures, findings for the chip team |

## Repository layout

```
src/x2c/                 the Python package (the x2c command)
  cli.py                 the x2c command: every command, grouped
  paths.py               where the project folder is
  media.py               pictures in (letterbox, model inputs) and out (boxes, edge maps, JSON)
  commands/              one file per command group: deploy, convert, tcam, pipeline, chip, sim, agents, evals, doctor
  inputs/                READING only: any model file (sources.py), the team's models (bmsemi_models.py)
  compiler/              ir (graph), partition (A1's plan), x2 (placement, packing, schedule, fast model),
                         program (chip bytes, epilogue), int8_net (INT8 network and its golden model)
  chip/                  the real chip: flow (repo, build, bitstream), fabric (profile, costs, budget), x2 (X2 facts,
                         golden model)
  agents/                A1 mapping_agent, A2 rtl_agent, A3 debug, A4 verification_agent; llm (client, harness);
                         repair (chain repair, bundle repair, fix agent)
  verification/          the checks: tflite (INT8 executor), x2_checks, rtl (Yosys, formal), chain (operator chain),
                         bitstream_audit, debug (failure rules), mutation, agent_tools
hardware/
  rtl/                   what goes on the chip: the X2 engines, recombiner, vendor config, A2's operators, epilogue,
                         and the corrected signed multiplier map
  verify/                only for checking: testbenches, simulation models of the X2 and IOBUF, formal properties
specifications/          chip profile, hardware config, fabric costs, pinned repos
tests/                   one file per area (agents, bmsemi, chip, deploy, tflite, x2), helpers.py, toys/ (stand-ins for
                         the mutation tests), fixtures.zip (recorded runs, unpacked automatically)
docs/                    guide.md (start here), internals.md, results.md
tools/                   collect_results.py (the GitHub summary), prepush_check.py
```
Rule: `inputs/` reads, `compiler/` builds, `verification/` checks, `commands/` runs.

## Feedback

Issues are welcome: anything unclear, unconvincing or wrong in the verification approach, the agents' role, the
evidence, or the code.

## License

No license has been chosen yet. The code is visible for review and feedback, but is not yet licensed for reuse.
