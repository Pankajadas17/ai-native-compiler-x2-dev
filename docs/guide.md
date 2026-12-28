# User guide

How to use the project: set up, deploy and run a model, the pipeline, the deployment bundle, and development.
How it works is in [internals.md](internals.md); the measured numbers are in [results.md](results.md).


## Using it

From a fresh clone to a model running on the chip path, and how to read what comes out. Each step names the command,
what it writes and what PASS means. The other pages go deeper: [pipeline](guide.md#the-pipeline-and-the-deployment-bundle), [deploy](guide.md#deploying-a-model),
[chip](internals.md#the-chip-profile-flow-and-bitstream-audit), [X2](internals.md#the-x2-path), [agents](internals.md#the-agents), [verification](internals.md#verification), [development](guide.md#development);
the measured numbers are on the [results page](results.md).

- [1. Set up](#1-set-up)
- [2. Check the setup](#2-check-the-setup)
- [3. Deploy a model](#3-deploy-a-model)
- [4. Run it on an input](#4-run-it-on-an-input)
- [5. Read the results](#5-read-the-results)
- [6. When something fails](#6-when-something-fails)
- [7. Check the whole system](#7-check-the-whole-system)
- [8. The agents with a real model (paid)](#8-the-agents-with-a-real-model-paid)
- [9. Where everything is saved](#9-where-everything-is-saved)
- [10. What a PASS does and does not mean](#10-what-a-pass-does-and-does-not-mean)

### 1. Set up

Linux, or WSL on Windows. Commands marked *chip tools* need the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build)
(Yosys 0.70 or newer, nextpnr, Icarus, SymbiYosys, Verilator; the documented timing comes from the 2026-11-18 release); everything else is Python only.

```console
git clone git@github.com:Pankajadas17/ai-native-compiler-x2-dev.git && cd ai-native-compiler-x2-dev
git clone https://github.com/mole99/sky130-reram-fpga                      # the chip: only read, never modified
git -C sky130-reram-fpga checkout 7afd1c3b3b51393a5444c4319ae74d97c1106ab1
git -C sky130-reram-fpga submodule update --init --recursive
uv sync --all-extras
```

Put the CAD suite on `PATH`, unpack it to `~/tools/chip/oss-cad-suite`, or set `CHIP_CAD`. Extra Python packages are
added per command with `uv run --with ...`: `ai-edge-litert` (TFLite, to compare against), `pillow` (pictures),
`yowasp-yosys` (Yosys from pip, for the tests). Details: [development.md](guide.md#setup).

### 2. Check the setup

```console
uv run x2c doctor env          # Python, packages, the chip repo and the X2 model in use
uv run x2c doctor llm          # only if you will use a paid model (section 8)
```

`uv run x2c` lists every command, grouped; `uv run x2c <command> --help` shows its options.

### 3. Deploy a model

Deploying means: A1 splits the model (matrix work to the two X2 crossbars, the rest to the host or eFPGA) and schedules
it, the compiler packs every weight into X2 tiles, and the whole model is run once on the chip path and compared with
an independent reference. The engine bitstream is the same for every model; only the cells and the host program change.

**One command, one model, end to end** (deploy, then a run on a new input, one report):

```console
uv run x2c pipeline --model mnist                       # or deepgate, mobilenetv2 (built-in)
uv run --with ai-edge-litert==2.4.1 --with pillow x2c pipeline --model path/to/model.tflite --image photo.jpg
```

The report is `reports/pipeline/<model>/REPORT.md`. The same steps one at a time:

**Any fully INT8 `.tflite` file** (weights and activations INT8, such as YOLO26n `full_integer_quant`):

```console
uv run --with ai-edge-litert==2.4.1 x2c deploy --tflite path/to/model.tflite --name mynet
```

Every op is checked first: the matrix ops (convolutions, depthwise, fully connected, transpose convolutions) go to
the X2, about 50 other op types run on the host, written as TFLite's reference kernels (list:
[README, which models work](../README.md#which-models-work)). An op with no kernel here runs TFLite's own kernel on
the host and is named in the report; a model that is not fully INT8 stops with how to quantize it. Shapes the file
leaves dynamic are taken from TFLite's own run. The file is read in place: the
bundle keeps its path and SHA-256, never a copy. Verified against TFLite's interpreter, every tensor (YOLO26n: about
3 minutes on a laptop).

**A built-in model:**

```console
uv run x2c deploy --workload mobilenetv2               # plan + 4-bit X2 path + bundle
uv run x2c deploy --workload mobilenetv2 --sim         # chip tools: also every layer on the engine RTL
uv run x2c package --workload mobilenetv2              # the exact bytes the host sends to the chip
```


### 4. Run it on an input

```console
uv run x2c run deploy/mnist                            # the bundle's own test input
uv run x2c run deploy/mnist --random 5                 # a new random input
uv run x2c run deploy/mnist --input x.npy              # your input (.npy, the test input's shape)
uv run --with pillow x2c run deploy/mnist --image digit.png
uv run x2c run deploy/mnist --random 5 --engine rtl    # chip tools: the engine RTL instead of its Python model
uv run --with ai-edge-litert==2.4.1 --with pillow x2c run deploy/mynet --image photo.jpg   # a .tflite bundle
uv run --with ai-edge-litert==2.4.1 x2c run deploy/myaudio --input clip.npy --wav --sample-rate 16000   # audio out
```

For each X2 layer the host makes the bytes for *this* input at run time, sends them to the engine, reads the results
back and finishes the layer. Every run is checked: the bundle's test input against its stored expected output, a new
input against a second, independent route (the 4-bit replay of the bundle), a `.tflite` bundle against TFLite.

| `--image` with | the picture is turned into | written to `<bundle>/run/` |
|---|---|---|
| a detector `.tflite` (output (1, N, 6), e.g. YOLO26n) | letterboxed to the model's size (grey padding) | `result.png` (boxes and COCO names on your picture), `detections.json` |
| MNIST edge filter | 28 x 28, binary | `edge_map.png` |
| a classifier `.tflite` (output (1, K)) | resized to the input (gray or RGB), pixel - 128 | `top5.json` (class, value, dequantized score) |
| an image-to-image `.tflite` (output (1, H, W, 1 or 3)) | resized, pixel - 128 | `output.png` |
| a classic bundle's classifier | resized, scaled into the input's range | `top5.json` |

With `--wav` (any bundle) the output is also written as `run/output.wav`: 16-bit PCM, mono for an output shaped
(N,) or (1, N), up to 8 channels for (N, C). An INT8 output is converted with its own scale and zero point, as TFLite
defines it; floats are clipped to -1..1; other integers are divided by their peak. The sample rate is not in a
`.tflite` file, so give it with `--sample-rate` (default 16000). An output that is not audio-shaped is refused with a
message, never written as a broken file.

Every run also writes `output.npy` and `run_report.json`.

### 5. Read the results

Every command prints one line per step, PASS or FAIL, and where its files are. The files:

| file | what to look at |
|---|---|
| `deploy/<m>/report.json` | `exact` per tensor, the A1 schedule (latency), what is ASSUMED, the evidence level |
| `deploy/<m>/run/run_report.json` | the input, the engine used, `matches` (against what), seconds |
| `deploy/<m>/chip_program/manifest.json` | per layer: bytes, tiles, X2 block, command counts, check result |
| `reports/pipeline/REPORT.md` | the whole pipeline: a stage table, saved files, what the run does NOT prove |

A line saying `exact` means every value was equal, not close. Where a value is allowed to differ (only TFLite's
float32 SOFTMAX, by 1, at a rounding edge) the report says so and counts it.

### 6. When something fails

| what failed | what to run | what happens |
|---|---|---|
| `x2c run` on a bundle | `x2c run <bundle> --repair 2` (on by default: 2) | mechanical causes are fixed automatically: package missing, bundle incomplete, the model file changed, an unfinished simulation; anything else stops with the exact next step |
| a chain run on the chip | `x2c chain --op all --target chip --runner native --repair 2` | A3 names the cause from the logs; a mechanical fix runs, at most 2 |
| a deploy that is not exact | `x2c fix --workload deepgate --demo-bug sign` (free demo) | A3 finds the cause, the fix agent repairs a throw-away copy; with `--llm openrouter` (paid) it fixes the X2 path on a branch you review |
| any pipeline stage | `x2c agent a3 --build` | A3 reads `reports/pipeline/build.json`: the first failing stage, the end of its log, the missing tools, and the cause the rules support (`reports/build_triage.json`) |

A3 always shows its evidence. A cause it cannot back with a log line is not accepted.

### 7. Check the whole system

```console
uv run x2c pipeline                                       # chip tools + FABulous: all 13 stages, about 25 minutes
uv run x2c formal                                         # chip tools: proofs for all inputs, lint, engine check
uv run --with pillow --with yowasp-yosys pytest -q        # the test suite, about 6 minutes
uv run --with yowasp-yosys x2c eval mutation              # planted bugs vs the RTL checkers' tests
uv run --with pillow x2c eval code-mutants --module x2_fast   # planted bugs vs the Python tests (all modules: ~1 h)
uv run --with ai-edge-litert==2.4.1 x2c eval yolo-int8           # every YOLO26n conv on the X2 path vs TFLite
```

**On GitHub, no install:** Actions → **demo** → Run workflow runs the pipeline with the real team models, YOLO26n on
the team's `bus.jpg`, MNIST on its sample digit and the fix agent's demo (free, about 30 minutes); the run's summary page
shows the results and `demo-results` holds `result.png`, `edge_map.png` and the reports.

All of these are free. The pipeline stages: environment, eFPGA operators on the chip, formal, engine bitstream, X2 model
vs the X2 developer's model, engine simulation, deploy (3 models), replay, chip program, the engine bitstream on the
configured fabric, run on a new input, chip status
([pipeline.md](guide.md#the-pipeline-and-the-deployment-bundle)).

### 8. The agents with a real model (paid)

By default the agents run on free no-model stand-ins. With a real model (OpenRouter; by default each agent uses its own model, `AGENT_MODELS` in `src/x2c/agents/llm.py`: A2 nemotron-3-ultra, A1/A3/A4 gpt-oss-120b; `--model` or `BM_LLM_MODEL` sets one model for all, `BM_LLM_MODEL_A2` etc. one agent)
they propose and code decides. These commands use your API key and cost money:

```console
uv run x2c eval agents --llm openrouter                 # A1-A4 once: about US$0.10-0.15
uv run x2c eval agents --llm openrouter --repeat 3      # 3 runs: each agent's rate and range, about US$0.30-0.45
uv run x2c agent a2 --suite bench --llm openrouter      # A2 on an ALU, a MAC and a FIFO
```

What each agent is measured on (G82: every number says what the model adds, not only what the compiler gets):

| agent | benchmark | the compiler gets | the model's own score |
|---|---|---|---|
| A1 | `x2c eval a1`: every team graph (MobileNetV2, DeepGate, MNIST, YOLO26n) | a legal plan for each | its X2 schedule vs code's best (beats / matches / slower / rejected) |
| A2 | 5 fabric operators, incl. `max8` (the building block of max pooling) | Verilog equal to NumPy on every test vector | the same, plus a Yosys **proof** that its design equals the hand-written block for every input |
| A3 | 12 injected bugs + the real failures confirmed in the casebook | the checked cause | its own answers, and what it adds **beyond the rules** (helped / hurt) |
| A4 | 29 planted bugs (13 + 16 hardware-style ones); tests may now fill a whole 32-row X2 tile | bugs caught by fixed + generated tests | bugs only its generated tests catch |

Real failures make A3's benchmark: every failing deploy check is saved to `reports/a3_inbox/` with what the rules said and
what A3 suggested. Confirm the true cause once and it joins the benchmark (`tests/data/a3_cases/`, commit it):

```console
uv run x2c casebook                                              # the inbox and the confirmed cases
uv run x2c casebook confirm <id> --cause output_sign_inverted    # or --cause unknown
```

Comparing models (each run is saved in `reports/agents/history/`; the comparison itself costs nothing):

```console
uv run x2c eval agents --llm openrouter --model qwen/qwen3-coder --repeat 3
uv run x2c eval agents --llm openrouter --model <another model> --repeat 3
uv run x2c eval compare                                          # one line per model -> reports/agents/compare.md
```

The keys (`OPENROUTER_API_KEY`, `GROQ_API_KEY`) are environment variables: keep them in `~/.config/x2c/keys.env`
(chmod 600), load them with `. ~/.config/x2c/keys.env`, and never put them in the repository. Every run
has a cost cap per task and reports its cost ([agents.md](internals.md#the-agents)).

### 9. Where everything is saved

| folder | holds | in git |
|---|---|---|
| `deploy/<model>/` | the deployment bundle: plan, host program, cells, expected outputs, reports, `chip_program/`, `run/` | no (rebuild it) |
| `chip_build/` | bitstreams, pin maps, audits, timing logs | no |
| `reports/` | every command's report; `reports/pipeline/REPORT.md` first | no |
| `hardware/` | the Verilog: `rtl/` (on the chip), `verify/` (testbenches, models, proofs) | yes |
| `config/` | the chip profile and hardware config A1 uses, measured fabric costs, pinned repos | yes |

### 10. What a PASS does and does not mean

A PASS means the chip path equals an independent reference on every value checked: the X2 model and the engine RTL
(with the chip repo's behavioral X2) against NumPy or TFLite, the bitstream audited bit for bit, the operators proved
for all inputs. It is **not** yet:

- timing-annotated simulation (the configured fabric is simulated without delays);
- silicon;
- the 4-bit cell rule, which is assumed (the chip's X2 model is 1-bit; every 1-bit result is computed, not assumed), so
  the configured-fabric check runs the 1-bit engine.

Every report carries its evidence level in words, so a result cannot be read as more than it is.

## The pipeline and the deployment bundle

How `x2c pipeline` runs every stage in order, what each stage checks, and how a deployment bundle is replayed from
its own files.

- [The pipeline: `x2c pipeline`](#the-pipeline-x2c-pipeline)
- [Replaying a bundle: `x2c replay`](#replaying-a-bundle-x2c-replay)

### The pipeline: `x2c pipeline`

Runs on Linux (or WSL), because stages 2–6 need the chip tools.

| # | key | runs | PASS means |
|---|---|---|---|
| 1 | `environment` | tool versions, chip repo (fingerprint taken), BMsemi_Model, X2 model in use | everything the later stages need is present |
| 2 | `operators` | `x2c chain --op all --target chip --runner native` | relu8, add8_sat and requant all PASS: Yosys vs NumPy, chip flow, bitstream, V0 audit, netlist simulation, timing ≥ 14 MHz. On a failure, A3's rule diagnosis appears in the row |
| 3 | `formal` | `x2c formal` | 23/23: operators proved for all inputs, chip netlists equivalent, lint clean, engine bounded check, broken copies caught |
| 4 | `engine` | reuses `chip_build/x2_engine2` (the 1-bit deployment engine) if its source is unchanged (the `FORMAL` block is ignored), else `x2c build --example x2_engine2` | flow ok, V0 audit complete, fmax ≥ 14 MHz |
| 5 | `x2-model` | `x2c sim x2 --sim` | Python X2 golden == the X2 developer's Verilog model |
| 6 | `engine-sim` | `x2c sim engine2 --sim` | two-block engine exact on all layer kinds; cost-model error reported |
| 7 | `deploy` | `x2c deploy --workload <m> --sim` for mobilenetv2, mnist, deepgate | every tensor exact (4-bit path + engine RTL), bundle replays, golden == repo results |
| 8 | `replay` | `x2c replay deploy/*` | each bundle reproduces every tensor from its files alone |
| 9 | `package` | `x2c package --workload <m>` for the 3 models (`--sim` for MNIST and MobileNetV2, 2 positions per layer) | the exact host bytes per X2 layer: every READ equals the packer's model, the rebuild equals NumPy; on the engine RTL too |
| 10 | `fabric` | `x2c sim fabric --workload mnist --controls` | MNIST's whole chip program, replayed through the engine's pins on the chip's fabric RTL configured with the engine's real bitstream (`chip_build/x2_engine2`), equals the packer's expected values; the X2 settings that come out of the configuration bits equal the engine's; two wrong bitstreams (empty, another design's) are rejected |
| 11 | `run` | `x2c run deploy/<m> --random N` | **1-bit chip program = 4-bit model**: each model on a NEW input, its 1-bit bytes made at run time and run on the engine, every tensor identical to the independent 4-bit replay (MNIST on the engine RTL) |
| 12 | `status` | A4's `chip_status()` + the chip repo fingerprint again | chip repo unchanged; missing X2 facts listed |
| (13) | `tests` | `pytest -q` (only with `--with-tests`) | all pass |

Options: `--rebuild` rebuilds the engine bitstream, `--with-tests` adds the test suite, and `--only`/`--skip` take a
comma list of stage keys (for example `--only environment,operators`).

**Output:** each stage prints PASS or FAIL and where its results are:
- `saved here: <file>` for a file written by this run;
- `reused from <date>: <file>` for a file kept from an earlier run, such as the engine bitstream when its source is
  unchanged;
- `NOT FOUND: <file>` for a file the stage should have produced.

The summary goes to `reports/pipeline/REPORT.md`:
- a table with each stage's result, what it found, and its log;
- the saved files per stage;
- the list of what the run does **not** prove;
- the facts each stage reported.

`report.json` holds the same data for machines. A failed stage does not stop the rest. The verdict is PASS, FAIL, or
PARTIAL when `--only` or `--skip` was used.

**Build record for automation** (`reports/pipeline/build.json`, also written by `x2c pipeline --model M`): what a
build service or CI page needs, in one file (schema `x2c-build/1`):

| field | holds |
|---|---|
| `command`, `verdict`, `seconds`, `generated` | the run |
| `source` | this repository's commit and whether it had uncommitted changes |
| `inputs` | the chip repository's commit and the pinned commits (BMsemi_Model, chip repo) |
| `tools` | every tool probed: the exact command, version line, exit code, path; a missing tool is `MISSING`, never a pass |
| `stages` | per stage: status, passed, seconds, summary, first error, log and its sha256, every saved file with its sha256, files expected but missing |
| `first_failing_stage` | where to look first; `x2c agent a3 --build` reads it and names the cause |

### The configured fabric: `x2c sim fabric`

Every other engine check runs the engine's Verilog. This one runs what the chip becomes after configuration:

1. **tiles**: the fabric's tile Verilog (switch matrices, configuration memory, tiles) is generated with FABulous, with
   the same calls and revision as the chip's own build plugin (`verification/fabric_sim.py`, once, into
   `chip_build/fabric_sim/src/`; the chip repository is only read).
2. **bake**: Yosys reads the fabric with the engine bitstream's emulation header (`chip_build/x2_engine2/x2_engine2.vh`,
   written by the chip's bitstream generator), so every configuration bit is a constant, and optimises each tile.
3. **wrap**: a module with the engine's 35 pins, each the fabric pad `design.pcf` names; both X2 tiles are wired to the
   chip team's behavioral X2 macro exactly as `src/fabric_wrapper.sv` wires the real ones.
4. **run**: the same replay testbench as `x2c package --sim` drives the model's chip program through the pins.

```console
uv run x2c sim fabric --workload mnist                 # MNIST's whole chip program
uv run x2c sim fabric --workload mnist --controls      # + two wrong bitstreams that must be rejected
uv run x2c package --workload deepgate --sim --engine fabric --positions 8
```

PASS: every READ equals the packer's expected value and the X2 settings from the configuration bits equal the
engine's. `--controls` also runs two bitstreams that must be rejected, an empty configuration and another design's
(the relu8 operator), so a check that passes everything would show up. They get a short program (the first 2 output
positions) that the correct bitstream must answer first; "no answer" means none in 20 times the clocks it needed. (Until
G102 the limit was 120 seconds for the whole program, which the correct bitstream itself needs about 2 minutes for: a
circuit that was only not finished yet would have been called rejected.) `--faults K` (optional, slow) turns one
configured bit off in K copies; each flipped bit is named from the chip's bitstream specification. A bit in logic the
program never uses cannot change a result, so this measures how much of the configuration a program exercises, not
whether the check works. Report: `reports/fabric_sim.json`.

### One model end to end: `x2c pipeline --model M`

`M` is a fully INT8 `.tflite` file or one of the built-in models (`mnist`, `deepgate`, `mobilenetv2`). Three stages,
each stopping the rest if it fails, and one report in `reports/pipeline/<model>/REPORT.md`:

| stage | what it does |
|---|---|
| model-env | the model file and the Python packages its stages need (no chip tools are used here) |
| model-deploy | `.tflite`: `x2c deploy --tflite` (A1 plan, X2 tiles, verified against TFLite); a built-in model: `x2c deploy` + `x2c package` |
| model-run | `x2c run` on a new input (`--random 1`), or on `--image FILE` (a picture in, `result.png` / `edge_map.png` out), with self-repair |

```console
uv run x2c pipeline --model mnist
uv run --with ai-edge-litert==2.4.1 --with pillow x2c pipeline --model BMsemi_Model/projects/3_example_models/Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite --image photo.jpg
```

YOLO26n in one command (a laptop, about 3 minutes): deploy chained EXACT with every conv on the X2 model, the chip
bytes equal to the X2 model on 102/102 layers, then the picture run equal to TFLite, and `result.png`.

### Replaying a bundle: `x2c replay`

`x2c replay deploy/<model>` re-runs a deployment bundle from its own files: `host_program.json`, `x2_program.npz` and
`expected.npz`. No compiler, agent or model source is involved.

- It programs the stored cell levels into the 4-bit X2 model, runs every step, and compares every tensor with
  `expected.npz`. The result goes to `replay_report.json`.
- The input-offset correction reads the weight sums **back from the cells** (an all-ones input), not from the model.
- Every `x2c deploy` replays its own bundle before it reports PASS (`bundle_replays_exactly` in `report.json`).
- Requantization is stored as data (`epilogue.requant` in `host_program.json`), not as code. `x2c deploy` finds which
  integer formula reproduces the model's own requantization **exactly**, on the layer's real accumulators plus 64
  random ones: `floor`, `round_half_up`, `float_round_even`, `float_round_away` or `gemmlowp`. If none matches, the
  bundle names the BMsemi `fwd` function instead, and the replay refuses to run without BMsemi_Model rather than guess.
- For DeepGate, the real BMsemi `fwd` matches `gemmlowp` (TFLite-style SaturatingRoundingDoublingHighMul +
  RoundingDivideByPOT) on every layer, so DeepGate bundles replay without BMsemi_Model.

Tests (`tests/test_x2.py`):
- all three models replay exactly;
- **one cell programmed one level too low** is caught at its layer;
- a changed expected tensor is caught;
- requant specs and formula matching work;
- a bundle that cannot be replayed is refused.

## Deploying a model

How a model becomes a verified deployment bundle, and how the partition maps layers onto the chip.

- [Deploying a model: `x2c deploy`](#deploying-a-model-x2c-deploy)
- [The partition on the chip](#the-partition-on-the-chip)

### Deploying a model: `x2c deploy`

One command takes a model from its IR to a verified deployment bundle for the BM Labs chip
(sky130-reram-fpga: 2 × X2 32×32 crossbars + FABulous eFPGA). It runs at 4-bit cells and a 14 MHz clock.

```
x2c deploy --workload mobilenetv2
x2c deploy --workload deepgate          # real INT8 weights + requant from BMsemi_Model
x2c deploy --workload mnist
x2c deploy --workload mobilenetv2 --sim   # Linux (Icarus): every layer also on the 1-bit engine RTL
```

The team's TCAM search (BMsemi `models.tcam.search`) is a binary 32×32 matrix-vector product per block, so it runs on
the two X2 blocks as it is:

```
uv run --with pillow --with opencv-python-headless x2c tcam          # demo entries, bus.jpg + test queries
uv run --with pillow --with opencv-python-headless x2c tcam --sim    # Linux: also on the chip repo's Verilog X2
```

It checks the cells against the team's encoder and every match of every query against the team's own search, and
writes `deploy/tcam/` (`results.json`, `results.txt`, `report.json`). Install OpenCV as shown: the team's image
fingerprint gives bus.jpg 0x36C8 (their ZCU106 run) with OpenCV but 0x36CC with its Pillow fallback.

Each 4-bit deploy report also has `programming_accuracy` (cells on levels 14/15, which the team's INT4 programming
study lands only 36 % / 5 % of the time) and `a1.silicon_estimate` (programming × 2.665 mean verify pulses per cell).

#### What the agents do

| step | who | what |
|---|---|---|
| 1 | inputs | IR from BMsemi (compiler-V2 graph / chain workload), or `--ir file.json` |
| 2 | A1 | partition (matrix ops → X2) + X2 tile schedule over both blocks; LLM proposals only if validated (`--llm none` = baseline + code schedule) |
| 3 | `src/x2c/compiler/int8_net.py` | INT8 network. Module kinds are INFERRED from structure: BN after a matrix op, ReLU6 after BN, which gives 16 + 11 on the real graph. BN is folded into the bias, ReLU6 becomes a clamp to [0,127], residual add saturates, global average pool |
| 4 | executors | every tensor is compared with an independent nested-loop golden model. 4-bit X2 Python model; `--sim`: 1-bit two-block engine in Icarus |
| 5 | A4 tools | chip status, engine bitstream, missing X2 facts |
| 6 | bundle | `deploy/<workload>/` |

How a model reaches the X2: the X2 takes only uint8 inputs. A signed tensor goes in as x+128, and the host subtracts
(128 + model zero point)·ΣW. This is exact integer arithmetic, and padding uses the same zero point.

#### The bundle

| file | contents |
|---|---|
| `plan.json` | A1's partition and schedule (resident layers, policy, latency) |
| `host_program.json` | the ordered steps: X2 layers (input tensor, offsets, epilogue bias/shift/clamp or the repo's requant), adds, pool |
| `x2_program.npz` | per layer and tile: the 32×32 cell levels (0..15) and the placement |
| `expected.npz` | every intermediate tensor from the golden model (input → output) |
| `engine/` | `x2_engine2.bit` (1-bit cells, the chip's X2) + `design.pcf` (pin map) + audit. The **same bitstream for every model**; a model is deployed by programming the cells and running the host program |
| `report.json` | checks, A1 schedule (4-bit) and `latency_1bit` (the same plan with 1-bit cells, the hardware), 1-bit cycles, missing facts, evidence level |

#### Results

| workload | X2 layers | 4-bit exact | 1-bit engine RTL | A1 schedule |
|---|---|---|---|---|
| MobileNetV2 (real graph, seeded weights) | 17 (21 steps) | all 21 | all 17 layers exact, 4,295,897 cycles measured vs 4,296,056 predicted | 254 ms, 46 % below single-block |
| MNIST edge filter (stand-in data) | 1 | yes | full 28×28 exact, 461,564 cycles | 32.8 ms |
| DeepGate (stand-in data) | 10 | all | 2 small layers simulated; 8 over `--max-tiles` (640 1-bit tiles each) stay on the 4-bit path | 13.8 s: weights cannot stay resident, so reprogramming dominates |

With BMsemi_Model, the DeepGate check also requires our golden chain to equal the repo's own `fwd` chain, and MNIST requires
it to equal the repo's `edge_filter` map.

#### The chip program: `x2c package` (`compiler/program.py`)

The bundle says *what* to compute; the chip program is the **exact bytes a host sends** to the engine's pins. Per X2
layer, one file of 32-bit little-endian ops:

| op (bits 31..28) | fields | what the host does on the pins |
|---|---|---|
| 1 `CMD` | bit 27 block, bit 26 input slice, bits 21..0 the X2 command word | wait `cmd_ready[block]`; two strobed beats: `cmd_data = word[11:0]`, then `{block, slice, word[21:12]}` with `cmd_hi = 1` |
| 2 `CLEAR` | bit 27 bank | wait `idle[bank]` for 8 clocks; `acc_sel = {bank, 000}`, `acc_clear` for one clock |
| 3 `READ` | bit 27 bank, bits 26..24 accumulator | wait `idle[bank]` for 8 clocks; `acc_sel = {bank, acc}`; 4 bytes with `byte_sel = 0..3` = the int32 |
| 15 `END` | | stop |

The X2 command word is the engine's: bits 1..0 mode, 6..2 row, 11..7 column, 19..12 pwm, 20 last, 21 all columns.
Tiles alternate over the two X2 blocks; the two blocks' ops are merged into one stream so one block is programmed while
the other computes (each block keeps its own order, so any merge gives the same results; only the time differs).

```console
uv run x2c package --workload mnist                 # bytes + Python check of the bytes
uv run x2c package --workload deepgate --sim        # Ubuntu: also replay the bytes on the engine RTL
```

`deploy/<model>/chip_program/` holds `manifest.json` (format, pin protocol, engine and its X2 settings, per layer: file,
tiles and their block, counts, estimated cycles, checks), one `.bin` per layer, and `check.npz` (input patches, expected
reads, where each read goes in the output). Each layer is checked three ways: the bytes as written run on a Python model
of the engine and two X2 blocks; every read equals the packer's own model; the host's rebuild equals NumPy. `--sim`
replays the same bytes on `hardware/rtl/x2_engine2.v` with the chip repo's behavioral X2
(`hardware/verify/x2_engine2_replay_tb.v`), with the X2 settings the bitstream holds (the Verilog defaults).

| workload | X2 layers | bytes | Python check | engine RTL replay |
|---|---|---|---|---|
| MNIST edge filter (stand-in data, all 784 positions) | 1 | 87,904 | exact | exact, 516,551 cycles (estimate 493,691) |
| MobileNetV2 (real graph, seeded weights, first 2 positions per layer: `--positions 2`) | 17 | 105,492 | all exact | 17/17 exact, every layer within 1.6 % of the estimate |
| DeepGate (stand-in data) | 10 | 6,108,228 | all exact | 8/8 exact (about 16 M cycles each, estimate within 1.4 %); the 2 layers of 1280 tiles are over `--max-sim-ops` |

Limits: **1-bit cells only.** Writing a 4-bit level is not a chip command (`x2_pack.WRITE_LEVEL`), so the 4-bit plan has no
byte program yet. The engine is `x2_engine2` (1-bit). The compute beats carry the layer's input, so a `.bin` is for the
bundle's test input; the programming ops do not depend on the input. Host steps (epilogue, adds, pool) are not bytes:
they are `host_program.json`.

#### Running a deployed model on any input: `x2c run` (the host runner)

A `.bin` of `x2c package` holds one test input. `x2c run` is the host's side for **any** input: per X2 layer it cuts the
input into patches, **makes the bytes for this input at run time**, sends them to an engine backend, reads the results
back, adds the row folds and finishes the layer (offset correction, the stored epilogue); host steps (adds, pool) run on
the host. It reads files only: `host_program.json` (x2c deploy) and `chip_program/cells.npz` + `manifest.json` (x2c
package: the 1-bit cells of every tile, which do not depend on the input). The weight sums for the offset correction are
**measured on the engine** with an all-ones input, so the host never needs the weights.

```console
uv run x2c run deploy/mnist                      # the test input: every tensor vs expected.npz
uv run x2c run deploy/mobilenetv2 --random 5     # a new input: every tensor vs the 4-bit replay of the bundle
uv run x2c run deploy/mnist --input x.npy --engine rtl   # Ubuntu: the engine RTL + the chip repo's X2 in Icarus
```

Engine backends: `python` (the bytes on a Python model of the engine and two X2 blocks) and `rtl`. A real chip board
is a third backend with the same `run(tag, ops) -> reads` method, once the team says what drives the pins.
A new input is checked against a second, independent route: the 4-bit Python replay of the same bundle (other cells,
other packing, other executor). Results (public stand-in graphs, random input, seed 5): MNIST, MobileNetV2 and DeepGate
all exact on the Python engine; MNIST (7 s) and MobileNetV2 (27 s) exact on the engine RTL. Writes `<bundle>/run/`.

#### Any INT8 `.tflite` model: `x2c deploy --tflite FILE` (`commands/deploy.py`)

For a fully INT8 `.tflite` file (weights AND activations INT8, like BMsemi's `yolo26n_full_integer_quant.tflite`):
1. every op is checked: CONV_2D / DEPTHWISE_CONV_2D / FULLY_CONNECTED / TRANSPOSE_CONV go to the X2; the other ops
   run on the host, written as TFLite's reference kernels (`verification/tflite.py`); an op with no kernel there runs
   TFLite's own kernel on the host and is named; a non-INT8 model stops. TFLite's reference FULLY_CONNECTED rounds the
   requantization once, its convolutions twice (ai-edge-litert 2.4.1, pinned): the host code does the same. If the
   reference kernels cannot run a model (seen on random-weight Keras MobileNets), the check uses TFLite's optimized
   integer kernels and the report says so;
2. A1 plans and schedules the graph; every conv is packed into X2 tiles (1-bit cells: what the chip's commands
   program) and saved in `cells.npz`;
3. verified on a test input against TFLite's interpreter: every conv WHOLE on the **fast engine model**
   (`compiler/x2.py`: the X2's COMPUTE and the engine's adding rule as matrix products over the programmed cells,
   the same arithmetic as the bytes) inside the chained model, with the float op (SOFTMAX) anchored to TFLite's values:
   every tensor must be equal; each conv's fast model must equal the exact chip bytes at sampled positions; the
   fully-our-own chain is reported. The offset correction's weight sums are measured on the cells (an all-ones input).

`x2c run deploy/<name> --random 5` runs such a bundle on a new input: the X2 part from the bundle's cells, the host part
from the model file (the bundle stores its path and SHA-256, never a copy), the chip bytes made for sampled positions
of every conv and checked, and the result compared with TFLite when it is installed.

| YOLO26n (BMsemi, fully INT8, 640 x 640) | |
|---|---|
| ops | 440: 102 convs on the X2, 338 on the host (23 op types) |
| X2 tiles | 38,034 (1-bit cells) |
| per image | 43.9 M MVMs, 1.35 G compute beats, about 5.9 GB of host bytes: the host makes them on the fly, layer by layer |
| A1 schedule | about 369 s per image at 14 MHz (4-bit plan, both X2 blocks) |
| deploy check | 440/440 ops exact chained (all convs whole on the X2 model, SOFTMAX anchored); fast model == chip bytes on 102/102 layers |
| run on new inputs | 0/1800 output values differ from TFLite; about 1 minute per image on a laptop |

The size is the real finding: a 640 x 640 detector on two 32 x 32 crossbars means every weight is reprogrammed for
every image and the host link carries gigabytes per image. That is for the team: ReRAM programming time and the host
link decide whether this is practical.

#### Real files in and out: `x2c run ... --image FILE` (`src/x2c/media.py`, needs `--with pillow`)

| bundle | `--image` in | out (in `<bundle>/run/`) |
|---|---|---|
| a detector (`.tflite`, square RGB input, output (1, N, 6)) such as YOLO26n | PNG / JPG, or BMsemi's `bus_R_channel_640x640.txt` (the G and B files next to it are read too); letterboxed like Ultralytics (grey 114 padding) | `result.png`: boxes and COCO names on the ORIGINAL picture; `detections.json`: class, name, score, box in the original's pixels (score >= 0.25) |
| MNIST edge filter | any picture -> 28 x 28, binary | `edge_map.png` (small maps enlarged, pixels kept sharp) |
| a classifier (input (3, H, W)) | any picture, resized, scaled into the test input's range | `top5.json` |

The picture is made from the exact output tensor that the run checked (against TFLite, or the bundle's replay), so
it shows what the chip path computes. With YOLO26n note the model file's own limit: its INT8 output puts boxes,
scores and class ids on one scale (0.306), so each box edge can only be at 0, 0.31, 0.61 or 0.92 of the frame and
class ids above 78 cannot be represented: the boxes in `result.png` are as coarse as that file makes them.

#### Still assumed or missing (reported in every `report.json`)

- `cell_compute_4bit`: the 4-bit cell rule sum(pwm·level) is ASSUMED. The chip's X2 model is 1-bit only. Fill it in via `config/x2_overrides.json`.
- 4-bit cell programming commands (WRITE_LEVEL) are not in the chip's command set. `x2_program.npz` therefore stores levels, not commands.
- `silicon_variation`: unknown. Every check is exact digital simulation.
- MobileNetV2 uses the team's trained checkpoint (`checkpoints/tiny_mobilenetv2_digits_best.pt`), read without PyTorch (`frontend/checkpoint.py`), BatchNorm folded, INT8 per layer, scales tracked; the test input is the team's sample digit. The report's `checkpoint_check` shows the team's float model reproducing its own logged result (class 5, 0.855) and our INT8 network's class on the same digit (5, 0.733). On the team's 360 test digits the INT8 network scores 80.0 % against the float model's 90.3 % (measured once with scikit-learn's digits; not part of the deploy). `--weights seeded` gives the earlier random weights; `--weights file.npz` or `file.pt` other ones. The cycle numbers above were measured with the seeded weights.
- Evidence: Python X2 model + RTL simulation with the BM behavioral X2. NOT the configured fabric, NOT silicon.

### The partition on the chip

`config/hardware_config.json` v1.0 is generated by `x2c chip config` from `chip_profile.json`.

**512 crossbars (G87).** The hardware design has 512 X2 crossbars (32 x 32), so the compiler, the X2 schedule and A1 plan
onto 512 (`chip/x2.py` fact `blocks`, `hardware_config.json` `x2.blocks`). The chip repo's FABulous fabric still
instantiates 2 (`x2.fabric_bels`): the built engine (`x2_engine2.v`), its bitstream and the chip program's 1-bit block
field drive those 2; how 512 are addressed and fed is not modelled yet. Which layers stay programmed is an exact
knapsack, and a few shares of the crossbars left for streaming are tried (every subset only when there are 8 or fewer).

**One setting (G88).** The crossbar count is one setting: `x2c chip config --crossbars N` saves it in
`config/x2_overrides.json` and rewrites `hardware_config.json`; the compiler, the schedule, A1, the mapping checks and
the chip program all read it (`--crossbars 512`, the fact's own value, removes the override). The chip program puts tile
*i* of a layer on crossbar *i* mod N. A crossbar *b* is addressed as pair *b* >> 1 by a new op, `SELECT` (op 4, sent only
when the pair changes), and *b* & 1 by the block bit of `CMD`/`CLEAR`/`READ`, as before: a program on crossbars 0 and 1
has no `SELECT` and is byte for byte the built engine's. The built engine (`x2_engine2.v`) drives 2, so RTL replays
(`x2c package --sim`, `x2c run --engine rtl`) use the same cells on those 2. With one serial host stream about one op in
four is a `SELECT` when hundreds of crossbars work at once; a wider crossbar field in the hardware's interface removes
them. `chip_program/manifest.json` records `crossbars` (hardware, built engine, used).

**Every model's mapping file (G90).** Each model comes with a mapping file in the team's MAESTRO format: per layer the
shape and the dataflow (filters per PE, row fold, C folds and waves, cluster). x2c finds it at `config/mappings/<model>.m`
(or `<model>_*.m`), next to the model's `.tflite`, or with `--mapping FILE`. `x2c mapping --model M` checks it: every
derived number, layer *i* = the model's matrix op *i* (conv, depthwise, fully connected, transposed conv), and every
layer's crossbars at once within the hardware's (512: a PE takes ceil(row fold / 32) crossbars of 32 x 32). `x2c mapped
M` runs the layers as the file says: per filter group, the input rows in folds of `row fold` rows, `cluster` folds at
once on their own crossbars, the rest as C waves on the same crossbars, partial sums added; every position through the X2
model; each layer compared with TFLite's. A depthwise or grouped PE needs more crossbars than the file counts (each
filter reads its own inputs: 8 filters x 9 taps = 72 rows); the report lists those layers. `x2c deploy` of a .tflite
with a mapping file writes it as `plan.json` instead of A1's plan.

**PEs are jobs; the fabricated chip has 2 crossbars (G92).** A PE in a mapping file is a unit of work (a filter group
x a fold of the inputs), planned for 512 PEs, not a piece of silicon: the chip sent for fabrication has 2 ReRAM
crossbars, so every PE job takes its turn on them. `x2c mapped` reports, per layer, the PEs at once (as the file
plans), the PE jobs (filter groups x C folds) and the rounds on the fabricated crossbars (`x2.fabric_bels`, 2; counted
in x2c's 32 x 32 units until the fabricated size is confirmed). The results do not depend on this: every job runs as
the file says, in turn, and stays exact.

**Checking against the team's float embeddings (G91).** The team maps models in its own tools and saves, per mapped
layer, the layer's output in float after its activation ("embedding values": a CSV `y,x,c0,c1,...` or an `.npy` of
shape H x W x K). `x2c compare M --embedding FILE` runs that layer as x2c does (the model's mapping file as it is, the
X2 crossbar model, exact against TFLite in INT8), turns the INT8 result into float with the layer's scale and zero
point, applies the same activation (SiLU when the model follows the layer with LOGISTIC and MUL) and compares value by
value: correlation, mean and largest difference, per channel. **MATCH** = correlation at least 0.999 and the largest
difference within 1.5 INT8 steps (the reference keeps decimals that INT8 rounds). The input must be prepared as the
reference's: `--resize stretch` (default; OpenCV bilinear, as the team's layer-0 script) or `letterbox`; `--image`
(default: `Yolo26_INT8_mac/bus.jpg`, the picture that script used); `--layer N` (default: the layer whose output shape
matches). YOLO26n layer 1 vs the team's `yolo26n_layer0_embedding_values.csv`: MATCH, correlation 0.99949, mean
difference 0.093, largest 0.31 (0.55 INT8 steps). Writes `deploy/<model>/compare/layer<N>.json`. A DIFFERENT result
almost always means another model file, picture, resize or layer: check those first.

**YOLO26n's mapping comes from the team's file** `config/mappings/yolo26n_auto_full_mapping.m` (MAESTRO style), not
from A1. `x2c mapping --model yolo26n` reads it, recomputes every number it derives, checks that every layer's PEs fit
the crossbars and that layer *i* is YOLO26n's convolution *i*, and writes `reports/mapping_check.json`. `x2c deploy
yolo26n` writes it as `deploy/yolo26n/plan.json`; `x2c eval a1` reports it for YOLO26n instead of running A1.

#### Two views of every plan
| View | Geometry | Purpose |
|---|---|---|
| compiler (`plan.totals`, `x2_tiles`) | 64-row PE, `hw["compiler_v2"]` (BMsemi `core/mapping.py` PEGeometry default, the "YOLO26 / FP4LLM" PE) | proves the compiler artifact is read correctly: still must equal `compiler_expected_tiles` (24 for tiny MobileNetV2) |
| chip (`plan.chip`) | 32 x 32 X2, 4-bit cells (1-bit on the chip), **512 crossbars** (`hw.x2.blocks`) | what the real X2 needs |

#### Chip numbers and where they come from
| Field | Value | Source |
|---|---|---|
| `x2.rows/cols` | 32 x 32 | `RERAM_CIM_32x32.v` ROW_INDEX0-4 / COL_INDEX0-4; `cim32x32.sv` l.484 `array_state [0:31]` |
| `x2.blocks` | 2 | `.FABulous/bel.txt` l.899 (X20Y6), l.2068 (X20Y14) |
| `x2.cell_bits` | **4 (decision, 2026-11-13)** | follows BMsemi `deep_gate/Crossbar_array.py` l.127, 165 (4-bit banks). The chip repo's model computes with 1 bit (`cim32x32.sv` l.802, 847-848); `x2c chip config --cell-bits 1` models that |
| `x2.timing_cycles` | read 160, program 360, compute 450 | `cim32x32.sv` l.14-16 (behavioral model, not silicon) |
| `weights` | signed INT8, 2 sign banks x 2 four-bit banks = 4 cells (16 with 1-bit cells) | BMsemi `deep_gate/Crossbar_array.py` l.29-30, 127, 165 |
| `efpga` | 2160 LC, 18 MACC, 36 RAM32x4, 4 GBUF, 36 pins | `bel.txt` BEL counts; team: all[0..27] are example pins |

The silicon cell is 4-bit: the team's INT4 ReRAM programming study (BMsemi_Model, TCAM_Search_FPGA README) programs
16 conductance levels (5-95 uS), about 81 % of cells landing on the requested level (codes 14 and 15: 36 % and 5 %), with
2.665 verify pulses per cell on average (max 8). The chip's behavioral X2 is binary, so 4-bit plans still cannot be
checked in its simulation; the tests run every chip check with both cell sizes.

#### How layers map onto the X2
* taps `(C/groups)*R*S` -> rows; outputs x 16 cells -> columns (bit planes and sign banks are separate columns,
  combined afterwards by shift-and-add).
* Grouped and depthwise convs: each group has its own inputs, so groups share a tile only on separate rows AND
  separate columns (block-diagonal; unused cells stay RESET = 0).
* The planner writes the exact placement (`plan.chip.layers.<layer>.placement`). `validate_partition` checks any
  placement independently (inside 32 x 32, no shared rows or columns within a tile, every weight cell exactly once)
  and recomputes every chip total from it.

#### Schedule and cost
* More tiles than blocks: layers are either **resident** (programmed once) or **streamed** (reprogrammed every
  inference). If anything is streamed, one block must stay free to stream into, so 1 block can be resident.
* The baseline picks the resident set that saves the most programming (`x2.best_resident_set`). A1 can propose
  another resident set and schedule, which code validates (see [agents.md](internals.md#a1-the-x2-schedule)).
* Cycles: compute = per MVM 32 beats + COMPUTE_DELAY + 32 results (lower bound); programming = every weight cell
  SET once at PROGRAM_DELAY (upper bound; the true count depends on weight values).

## Development

Setting up, the repository layout, GitHub Actions, the maintainer tools, and measured fabric costs.

- [Setup](#setup)
- [Repository layout](#repository-layout)
- [GitHub Actions](#github-actions)
- [Maintainer tools](#maintainer-tools)
- [Using a newer X2 model](#using-a-newer-x2-model)
- [Measured fabric costs](#measured-fabric-costs)

### Setup

Linux, or WSL on Windows.

1. Clone this repository, and inside it the chip repository at the pinned commit in
   `config/external_repos.json`, with its submodules. The chip repository is only read, never modified.
2. Install [uv](https://docs.astral.sh/uv/), then run `uv sync --all-extras`. This makes `.venv` from `pyproject.toml`
   and `uv.lock`:
   - `numpy` always;
   - `fasm` (extra `chip`), which the chip repo's `bit_gen.py` needs;
   - `openai-agents` (OpenAI's Agents SDK) and `groq` (the last fallback), extra `agents`, only needed for
     runs with a real model;
   - `pytest` (group `dev`).
3. Install the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) with Yosys 0.70 or newer. Put it on
   `PATH`, unpack it to `~/tools/chip/oss-cad-suite`, or set `CHIP_CAD`.

Run commands with `uv run x2c …`, or activate `.venv` and run `x2c …`. `uv run x2c` lists every command, and
`uv run pytest -q` runs the tests.

The chip flow runs the chip repo's Makefile, which calls `bit_gen.py` with the first `python3` on `PATH`. x2c puts the
Python it runs with (the project's `.venv`, which has `fasm`) first. `CHIP_PY` overrides this with another Python.

### Repository layout

```
src/x2c/                 the Python package (the x2c command)
  cli.py                 the x2c command: every command, grouped
  paths.py               where the project folder is
  media.py               pictures in (letterbox, model inputs) and out (boxes, edge maps, JSON)
  commands/              one file per command group: deploy, convert, tcam, pipeline, chip, sim, agents, evals, doctor
  frontend/              READING only: any model file (sources.py), the team's models (bmsemi_models.py)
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
config/                  chip profile, hardware config, fabric costs, pinned repos
tests/                   one file per area (agents, bmsemi, chip, deploy, tflite, x2), helpers.py, stubs/ (stand-ins for
                         the mutation tests), fixtures.zip (recorded runs, unpacked automatically)
docs/                    guide.md (start here), internals.md, results.md
tools/                   collect_results.py (the GitHub summary), prepush_check.py
```
Rule: `frontend/` reads, `compiler/` builds, `verification/` checks, `commands/` runs.

Generated output goes to `chip_build/`, `deploy/` and `reports/`, which git ignores.

### GitHub Actions

Five workflows, each run by hand (**Actions → name → Run workflow**) and each offering only the options it uses. The
steps themselves live once, in `.github/workflows/_run.yml`, which the others call.

| Workflow | When to use it | Choices |
|:--|:--|:--|
| **1 · Quick check (tests)** | After any change: the whole test suite, free, about 10 minutes | none |
| **2 · Full check (before merging)** | Before merging into main: the pipeline (13 stages), the demos, every team model end to end, and the whole test suite in four parts, all at the same time on separate machines. Free | agents (also prove the agents on planted bugs: no / mock / openrouter, paid), bmsemi (pinned / latest) |
| **3 · Run a model** | One model, one task: `flow` (model + mapping file → every layer on the X2 crossbars → final output and the two chip files; agents only on a failure), `mapped` (every layer vs TFLite), `compare` (one layer vs the team's float values), `deploy` (deploy and run), `coverage` (where every operation runs: crossbars, eFPGA, memory, or no circuit yet). Free unless agents = openrouter | task, model, model_file (only for "my file"), input, layers, embedding (compare), agents (flow), chip_files (flow) |
| **4 · Agents proof (planted bugs)** | Measure A1-A4 on planted bugs, separate from every normal run | llm (mock free / openrouter paid), repeat |
| **5 · Compare LLMs (benchmark)** | The same A1-A4 tasks for several hosted models, to choose a model per agent (see `benchmarks/README.md`) | mode, from_run (logs), confirm (paid), model, agents, repeat, max_usd |

A field that a task does not use is ignored. The team's models are read at the pinned commit; only **2 · Full check**
offers `latest`. Paid runs never overlap each other.

**Real failures vs planted bugs.** The normal runs never plant a bug. Debugging is triggered only by a real failure: an operator that fails the chip chain gets A3 and up to 2 repairs (`x2c chain --repair 2`), and a deploy whose X2 result differs from the reference gets A3's diagnosis and is saved to `reports/a3_inbox/` (the casebook: `x2c casebook` to confirm it). `summary.md` starts with a **Real failures** table, or says none were found. Planted bugs exist only in `proof`, to measure the agents. A `proof` download also has `PROOF.md`: bug by bug, what was planted, what A3 said (rules alone, the model, the final answer), which of our tests and A4's tests caught it, and the fix agent's plant, diagnosis, repair (as a diff) and check.

BMsemi_Model is fetched read-only at the commit pinned in `config/external_repos.json`, or, with **bmsemi** =
`latest`, at the team's newest commit (their models are still being tuned). The summary names the commit used; present
results from `pinned` runs. To make a good `latest` commit the pinned one: `x2c bmsemi pin latest`, commit, push
(`x2c bmsemi status` compares the two). A nightly `latest` run can be added to `full.yml` with a `schedule:` trigger. Paid runs (`agents`,
`llm_benchmark`, the proof job of `full`, and `model` with paid agents) never overlap; each other workflow queues behind its own earlier run.
The secret `OPENROUTER_API_KEY` (Settings → Secrets and variables → Actions) is needed only for the proof with
`openrouter` and for `llm_benchmark` (all three hosted models default to OpenRouter; `DASHSCOPE_API_KEY` / `GROQ_API_KEY` only for provider overrides, set in the repository variable `BM_BENCH_PROVIDER`); use a key with a small spending limit.

GitHub never shows a secret again and hides it in the logs, but anyone with **write** access to the repository can run
the workflow and could change it to read a secret: give write access only to people you trust.

### Maintainer tools

| tool | what it does |
|---|---|
| `tools/prepush_check.py` | run before every push. It refuses API keys, `.env` files, the cloned repos, environments and generated folders. It warns about third-party imports that `pyproject.toml` does not list, large files and documents. `--pin` records the commits of the two cloned repos in `config/external_repos.json` |

### Using a newer X2 model

Set `BM_X2_REPO` to an X2 repository (or straight to its `.sv` file). `ChipRepo.path()` in `src/x2c/chip/flow.py`
then hands that file to every reader: simulations, chip profile, hardware config and the chain. Reports record which
model was used. `x2c recheck` re-runs everything that depends on the X2 model, in order: profile, hardware config,
golden vs model, packing, engine, deploys.

### The team's software X2 (Neuromorphic_X1)

Two different X2s matter, and x2c keeps them apart:

| | where | what x2c does with it |
|---|---|---|
| hardware X2 | `sky130_bmlabs_reram` (chip repo submodule) | the chip program, the bitstream and every simulation target this X2; a newer model plugs in with `BM_X2_REPO` (above) |
| software X2 | `BMsemi/Neuromorphic_X1`, `Benchmarking/PE/Crossbar_array.py` (still being improved by the team) | one of the "backends" that answer *what should the X2 give for this layer?* |

`src/x2c/chip/backends.py` puts every software model behind one contract,
`layer_sums(weights (K, C/groups, R, S) INT8, attrs, patches (positions, groups, taps) uint8) -> (positions, K) int64`:
`reference` (NumPy), `x2c` (our model of the sky130 X2, 4-bit and 1-bit cells) and `team`. The team's model is
**off** until `BM_X1_REPO` points at a Neuromorphic_X1 checkout (or `BM_X1_CROSSBAR` at a `Crossbar_array.py`). It is
read-only, only its public API is used (`CrossbarArray()`, `input_size`, `output_size`, `program_weights`, `compute`),
every hardware effect stays off, and its geometry is read from the class (64 x 32 signed in `Benchmarking/PE`, 32 x 16 in
`Deep_gate`), so the layer is tiled to whatever size the team uses. Swapping the model never changes the compiler, the
chip program or the bitstream: those always follow the sky130 chip.

```bash
x2c backend                                   # ours (4-bit, 1-bit) and, if set, the team's: each vs exact NumPy
export BM_X1_REPO=~/nx1 && x2c backend --backend team
```

The report is `reports/x2_backends.json` (file, sha256 and commit of the team's model). The pipeline runs it as the
stage `x2-backends`; without `BM_X1_REPO` the team's model is listed as "not available" and the stage still passes.
Two styles of `CrossbarArray` exist and both plug in: **signed** (`program_weights` takes `(input_size, output_size // 2)`
integers, differential columns, 4-bit banks: `Benchmarking/PE`, `Yolo26_INT8_mac`, `Deep_gate`) and the older
**unsigned** one (`(input_size, output_size)` values >= 0: `Benchmarking/Neuromorphic_complier`), which x2c runs as a
positive and a negative pass. The style is found by trying both. Checked on 2026-12-04 against every copy in the team's three
branches (commits 8c3934f, newest, 2026-12-01; e720239, 2026-06-25; 91c4e43, 2026-05-14): all exact.
`tests/stubs/team_crossbar.py` and `team_crossbar_unsigned.py` stand in for them in the tests.

### Measured fabric costs

`x2c chip costs` reads the costs per block from the chip builds (`chip_build/*/flow_report.json` and `pnr.log`) into
`config/fabric_costs.json`. `estimate(blocks)` sums them against the chip's budget. Missing builds are
reported, never guessed.

| block | design | logic cells | pins | MACC | fmax |
|---|---|---|---|---|---|
| x2_engine | x2_engine2_4bit | 1,792 | 35 | 0 | 14.45 MHz |
| relu | chain_relu8 | 15 | 17 | 0 | 151.5 MHz |
| add | chain_add8_sat | 35 | 25 | 0 | 42.2 MHz |
| requant | chain_requant_i32_i8 | 134 | 26 | 4 | combinational |

Engine + relu + add + requant in one design would need about **1,976 / 2,160 cells, 4 / 18 MACC, 35 pins**, so it would
fit. This is a sum of measurements, not a build. Building that combined design is the real test.

### Keeping the code clean

```console
uvx ruff check src tests          # unused / undefined / redefined names, syntax errors, two bug-prone patterns
uv run pytest -q tests/test_deploy.py -k help   # every x2c command explains itself (--help), also without BMsemi_Model
```

The lint rules are in `pyproject.toml` (`[tool.ruff.lint]`); the code passes them with no exceptions except pytest
fixtures imported by name. A command may need BMsemi_Model, the chip tools or an API key to run, never to show its
help: modules that use BMsemi import it when a function is first called (`verification/x2_checks.py`,
`frontend/bmsemi_models.py`), still with no silent fallback.


## Replay cache for the agents (G94)

A real model costs money and answers a little differently every time. With the replay cache, every answer from the
model provider (OpenRouter or Groq) is saved on disk, keyed by the exact request (model, prompt, tools, settings). The
same request later gets the saved answer: no cost, no network, an identical result. Off unless you set it.

    export BM_LLM_REPLAY=record      # call the model and save every answer (uses the API key)
    export BM_LLM_REPLAY=replay      # saved answers only; a new request stops with a clear error, never calls (no key needed)
    export BM_LLM_REPLAY=auto        # saved answer if there is one, else call and save
    export BM_LLM_REPLAY_DIR=reports/llm_replay   # where the answers are kept (the default)

The API key is never saved, and an error answer (429, 5xx) is never saved, so it is retried next time.


## A3 proves causes the rule menu lacks (G97)

When no rule explains a failure, A3 (or, without a model, code's own search) tries **experiments**: precise claims
such as "the outputs are clipped to [-20, 20]", "columns 0 and 1 are swapped", "the outputs wrap in an 8-bit register",
"the last row is always 0", "each row also carries the previous rows". Code checks the claim on **every test of the
report**. The cause is accepted as `proven:<experiment>` (with its settings in `proof`) only if it explains every
failing test, contradicts no passing test, changes at least one result, and no other experiment fits too. Otherwise the
answer stays `unknown`. A model's proof is always checked again by code.

    x2c eval a3 --llm mock --unseen --holdout     # free: 12/12, the 5 unseen bugs proven by code's search

Experiments: clipped(lo, hi), wrapped(bits), swapped_columns(i, j), swapped_rows(i, j), zeroed_row(row),
zeroed_column(col), running_sum(axis), rows_late(by) (`src/x2c/verification/experiments.py`).
Evidence level: the report's numbers from the Python X2 model; NOT RTL, NOT silicon.


## The two files for the chip, and how they are checked

`x2c flow --hardware` (workflow **3 · Run a model**, `chip_files`) writes them into `hardware/`
(`src/x2c/compiler/hardware_files.py`):

| File | Goes into | What it does |
|---|---|---|
| `1_efpga_bitstream.bit` | the eFPGA (digital), over the chip's SPI pins, first: the crossbars get their clock from the eFPGA | sends the inputs to the crossbars, adds up their columns and computes **everything that comes after them**: parts of a split sum, bias, requantization, SiLU, ADD, SUB, tables, maximum; with agent A2's circuit also matrix products, softmax and top-k. The same for every model |
| `2_crossbar_weights.bin` | the 32 x 32 crossbars' cells (analog), with the hardware team's Wishbone tool | the model's weights as 0 and 1, as the words that the crossbar's port takes |

The crossbars multiply and add; every other calculation is the eFPGA's. The design is `hardware/rtl/x2_engine3.v`: the engine
for the two crossbars and one **operations unit**. A layer's own numbers (bias, multipliers, shifts, tables) are data that the unit
loads: `efpga_numbers.json` has them for every operation of the model ([how it works](internals.md#the-design-that-goes-to-the-chip-x2_engine3)).

`hardware/README.md` explains the files to the hardware team. Nobody had a format for the weights file, so it sets one: the words of the
crossbar's own Wishbone port, load by load, and the steps the tool does with them. `wishbone_sample.bin` is a small file in this format, to
build and test the tool with; `wishbone_sample.csv` says word by word what the tool must send and what the simulated crossbar answered.

**Can they go to the hardware team?** The first line of `hardware/CHECKS.md`, of `START_HERE.md` in the download and of the hardware team's
README says it: **FINAL** = every check passed, every operation of the model is in the files, and the whole model ran on the simulated chip.
**NOT FINAL YET** = every check passed, but something is missing: operations that still wait for a circuit, or the run of the whole model
(which, and what to do, stands there). NO = a check failed. That README also has the SHA-256 of the two files, to see that a copy is complete.

Every run reads the two files back from disk and answers these questions in `hardware/CHECKS.md`:

| About | Question | How it is answered |
|---|---|---|
| bitstream | What does it compute, and what is missing? | every operation of the model is looked up: in the bitstream, only moves bytes, or no circuit yet |
| bitstream | Does its arithmetic equal TFLite's? | every value of every operation without crossbars, computed the way the circuit does it |
| bitstream | Does it fit, is it fast enough? | the chip's own build tools: cells, pins, MHz (the clock is 14) |
| bitstream | Does each block sit on its own crossbar? | read from the placed design; the placer once swapped the two, and the simulated chip caught it |
| bitstream | Is every bit right? | every bit decoded and compared with the placed design (`x2c audit`) |
| bitstream | Does the chip accept this very file? | it is put into an SPI flash and the chip boots from it, with the chip repository's own boot logic, SPI, loader and flash Verilog; then every tile's configuration latches are read (`load_like_the_chip` in `verification/fabric_sim.py`) |
| weights | Is every weight in it? | the file's cells put together to INT8 weights again, compared with the model |
| weights | Does every layer compute the right output? | computed with the file's cells, then bias, requantization and activation as the eFPGA does them, compared with TFLite |
| weights | Does it meet the team's embedding values? | the file's weights turned back into floats, the layer computed with them, compared value by value with `config/embeddings/<model>_layer<N>.npy` or `.csv` (N from 0); a new file there is checked by itself. The page to show: `hardware/proof/PROOF.html` |
| both | Does the whole model run on them? | on the simulated chip: every layer at every place of the picture, and every other operation. Each one gets the values that came out of the one before; all are compared with TFLite. The page to show: `hardware/simulation/SIMULATION.html` |
| both | Do they work together as on the board? | a sample with every event recorded: the chip configured by file 1 gets the first loads of file 2 through the crossbars' ports and every cell is read back; then real pixels go in and finished INT8 values come out (`verification/chip_run.py`): layer 1, a sum in parts, and a few real values of every other operation, all compared with TFLite |

YOLO26n, December 2026: **FINAL**. 325 of 440 operations are in the bitstream, 115 only move bytes, none is
missing. 1,708 of 2,160 cells, 36 of 36 pins, 14.39 MHz. 2,400,160 weights, 102 of 102 layers (17,505,600 values) and all 45 other
operations (5,544,800 values) equal TFLite, by calculation and on the simulated chip; layer 1 meets the team's 1,638,400 embedding values
(largest difference 0.55 of an INT8 step, what rounding alone gives). In the sample with every event: 4,003 cells written and read back,
7,437 of 7,437 answers right. Another computer makes the same two files, byte for byte.

**The whole model on the simulated chip**, `hardware/simulation/`: `SIMULATION.html` (open it in a browser) lists every step of the model
with what came out of the chip and how much of it equals TFLite, and shows the final boxes; `every_step.csv` is the same list for Excel.
Every value that came out is in `logs/hardware/whole_model/values_from_the_simulated_chip.npz`. YOLO26n: 23,050,400 of 23,050,400 values
right, and the same 5 boxes as TFLite.

One picture takes the chip 22.4 billion clocks, and the usual simulation (Icarus Verilog) computes about a thousand per second: 8 months.
So there is a second, fast simulation of the same chip. It computes the same gates, for 256 chips at once
([how](internals.md#the-whole-model-on-the-simulated-chip)). Every run checks whether it may stand for the chip:

| Check | How | YOLO26n |
|---|---|---|
| Is it the same chip? | one program on both simulations: everything that happens at the chip's pins and at the crossbars must be the same, at the same clock | 41,206 of 41,206 events |
| Do the weights get into the crossbars? | the whole weights file, word by word, through the Wishbone port of the chip team's own crossbar Verilog; after each of the 52,918 loads the cells are read, and the crossbar computes once | 9,552,097 of 9,552,097 cells and 1,693,376 of 1,693,376 sums right |

It takes about 5 minutes and needs FABulous, Yosys and `g++` (without them CHECKS.md says NOT RUN, and the files are not called final) and
Verilator for the second check; on GitHub all are there. If something goes wrong, the page says in which layer and at which place, and
`logs/hardware/whole_model/` keeps it: `wrong_op<N>.npz` = what went in, what came out, what should have; `STOPPED.txt` if the simulated chip
gave no answer. It is a simulation of the digital design: it says nothing about the analog cells or the timing on silicon.

**The weights file against the team's embedding values, in one table**: `hardware/layer1_weights_vs_embedding_values.csv`, for Excel. Its columns
`c0` to `c15` are the layer's 16 filters, as in the team's own file, and the steps go down:

| Rows (`step`) | What they show |
|---|---|
| `RESULT …` | for each filter: how many values were compared, the largest difference, what a single wrong bit would give at least, match yes or NO |
| `1 …` | each of the 432 weights: where its 16 cells are in the weights file, the bits (plus - minus), the INT8 weight they make |
| `2 …` | dequantized: the filter's scale, and INT8 x scale = the float weight |
| `3 …` | the layer computed, for one place of the picture: weight x pixel, all added up, bias, SiLU |
| `4 …` | the team's embedding value there, and the difference |
| after `PART 2` | the same three rows for all 102,400 places: from the weights, embedding value, difference |

In Excel, filter the column `step`: `3 from weights (after SiLU)` alone gives a table with the same rows as the team's file. It has 307,402 rows
(Excel can take 1,048,576) and 55 MB, so it opens slowly. In Python: `t = pd.read_csv(file, dtype=str); t[t.step == "4 difference"]`.

**The proof as a page**, `hardware/proof/`: `PROOF.html` (open it in a browser) follows one value from the file's bits to the float and shows all
of them against the team's. It is made by `check_weights.py`, a copy of `src/x2c/verification/check_weights.py`, which needs only Python and
numpy (`layer1_data.npz` has the numbers it starts from): anyone can repeat it in that folder with `python3 check_weights.py`. YOLO26n, layer 1: 1,638,400 values, largest difference 0.0004 (they go up to 61.9), before the
rounding to INT8 that the chip does; after it 0.55 of an INT8 step. That is sharp enough to see every single wrong cell of the layer (6,912 were
tried). The team gave layer 1's values only, 432 of the file's 2,400,160 weights; the others are compared with the model file and with TFLite.

**The bitstream belongs to one version of the chip's FPGA.** These files are built for the chip repository's commit 7afd1c3 (27 November
2026). On 26 December they were also tried with its newest one, bb11ea4 (2 December: new names for some crossbar pins, FABulous 2.3.1), and with
the crossbar's newest version, ecbf9af (10 December): the same files come out, byte for byte, and every check passes. If the chip team
changes the FPGA itself (its tiles, its size, its pins), the bitstream must be made again.

A check is worth what it catches, so the tests damage the files: one wrong cell, one wrong bit in the `.bit`, a cut file, a
missing pulse, weights in the wrong row, a wrong multiplier, bias or table, a crossbar that answers one clock late (`tests/test_flow.py`),
five bugs in the unit's Verilog (`tests/test_efpga.py`); `x2c sim fabric --faults K --controls` runs wrong bitstreams.

On the board, `hardware/first_test.csv` repeats the last check. What no simulation here says: whether the analog cells take the
pulses, and the timing on silicon.

**What the eFPGA cannot do: keep the data.** It has 576 bytes of memory. The picture and the values between two layers (up to 1.7 MB)
wait in a memory outside the chip; something there must hand them in through the 36 pins and take the results.

## Where a model runs: x2c coverage

| Where | What goes there | YOLO26n |
|---|---|---:|
| crossbars, then eFPGA | the layers (CONV_2D, DEPTHWISE_CONV_2D, FULLY_CONNECTED, TRANSPOSE_CONV): the crossbars add up, the eFPGA adds bias, requantizes and applies the activation | 102 |
| eFPGA, in another step | SiLU (LOGISTIC and MUL) or RELU right after a layer; index arithmetic that a table does along with the next operation | 178 |
| eFPGA alone | ADD, SUB, QUANTIZE, LOGISTIC, a MUL by a fixed number, MAX_POOL, REDUCE_MAX, a byte or an index computed from an index; with A2's `matmul8` the matrix product of two changing inputs (4), softmax (2), top-k (2) | 45 |
| memory outside the chip | reshape, concat, pad, slice, ...: bytes that only move; DEQUANTIZE (the same byte, read as a real number) | 115 |
| not yet | | 0 |

    x2c coverage yolo26n
    x2c coverage path/to/model.tflite

On GitHub: **3 · Run a model**, task = `coverage`. Report: `reports/coverage/<model>/COVERAGE.md`, one line per operation. The plan
behind it is `src/x2c/compiler/efpga.py`; what the bitstream really computes is checked by `x2c flow --hardware`.


## The rescaling ADD (G99 to G102)

An INT8 ADD's two inputs usually have different scales, so TFLite brings both to a common scale, adds, and rescales. It was first
built as a block of its own, one per layer (`src/x2c/compiler/add8_rescale.py`) and one shared by all layers
(`hardware/rtl/add8_rescale_shared.v`: 768 cells, 90 clocks per value, right for all 65,536 input pairs of YOLO26n's 21 ops). Beside
the engine that block left no room for the rest, so the design that goes to the chip does the ADD with the operations unit's own
multiplier, in three passes (about 60 clocks per value). The separate blocks stay as a verified reference:

    x2c block yolo26n                  # the per-layer Verilog: reports/blocks/yolo26n/
    x2c block yolo26n --verify         # each on all 65,536 input pairs with Yosys (about 1 min each)
    x2c block yolo26n --shared         # the shared block with each layer's numbers, in Icarus Verilog

**Time.** One YOLO26n picture on the chip takes about 29 minutes at 14 MHz: 22,368,877,850 clocks to compute (26.6 minutes, counted in the
simulation of the whole model) and at least 2 minutes to write the weights, because 52,918 loads take turns on 2 crossbars. x2c's estimate
before the simulation existed: 1,459 s in the crossbars and 212 s in the eFPGA, 157 s of them adding the parts of split sums, 5 s softmax,
7 s top-k (the longest case: nothing overlaps). Only more crossbars or a faster multiply change that.


## The circuit design team (A1-A4 on one circuit)

`src/x2c/agents/circuit_team.py`. It works when a model needs a circuit that nobody has written, or when the stored one is wrong for
this model, too slow, or does not fit (`--llm openrouter`), and with `--team` (workflow "3 · Run a model": agents = `openrouter + improve circuits`) it also tries to make the stored circuits smaller.

| Step | Who | What |
|---|---|---|
| 1 | A1 | sets a budget of logic cells; code keeps it inside the chip's free room (639 cells beside the design) |
| 2 | A2 | two designers, nemotron-3-ultra and gpt-oss-120b, each write a version |
| 3 | code | right for every input of the model's own operations and for thousands of made-up clock cycles? Then the real chip build gives cells, RAM and speed |
| 4 | A4 | looks for inputs that break a right version; code runs them, and every later version must stand them, too |
| 5 | A3 | says what is wrong or what takes the room |
| 6 | A2 | improves the best version with that advice; steps 3 to 6 repeat |
| 7 | code | keeps the smallest right version that is fast enough in `agent_store/a2`; a wrong or bigger one never replaces it |

The circuits (`src/x2c/verification/gap_circuits.py`), both part of the design that goes to the chip:

| Circuit | What it does | State |
|---|---|---|
| `table8` | the 256-byte table: SiLU and every operation with one changing input | written by A2 on 2026-12-23; in the bitstream |
| `matmul8` | adds up (a - za) x (b - zb): the matrix product, and the MUL of two changing inputs; softmax and top-k add up and count with it | designed by the team on 2026-12-26 (4 versions, all right; the smallest is nemotron-3-ultra's; $0.04); in the bitstream. Proved right for every possible input (`tests/test_efpga.py`) |

`matmul8` is measured in its slot of the whole design, because its speed there decides: a design below 14 MHz is not delivered, and
the slot stays empty (CHECKS.md says so). The placer starts from a random place, and with the same circuit it reached 13.5 to 15.2 MHz,
so the build tries up to 8 placements and takes the first that reaches the clock (it gives up after 3 that are all far below). Four other
right ways to write it reached 14.3 to 17.5 MHz at the first placement.

Limits: 2 rounds and $1.50 per circuit; it stops early when a round saves less than 3 %. An agent that is down is replaced by
a default. Logs: `logs/agents/team/<circuit>/TEAM.md`, every version (`.v`) and every full talk (`.jsonl`). With a new circuit
TEAM.md also compares A2's first version alone with what the team delivered.

    x2c flow yolo26n --llm mock --team          # free rehearsal: stand-ins hand in the stored circuit, so nothing improves
    x2c flow yolo26n --llm openrouter --team    # the real agents (paid)

Evidence: RTL simulation and a real chip build. Whether a circuit is in the bitstream: `hardware/CHECKS.md`.

## Example chip builds are reused while nothing in them changed (G102)

`test_live_examples` builds 17 designs with the real chip flow. Two crowded ones (`x2_engine2_ops`, `x2_engine2_4bit`)
take most of an hour to route, and the test was 52 of the 88 minutes of a full check (run #3), although no input had
changed. The flow is repeatable: the same inputs gave the same bitstream, byte for byte, on two machines. So:

    x2c build --examples --jobs 4 --reuse chip_examples

builds 4 designs at once and keeps each result with a hash of **every** input: the RTL, the chip repository's content, the
flow's code, the pin sites, the tool versions and the makefile's environment variables. A design is reused only when that
hash is equal, and the output says `REUSED`, with the date it was built. Any change builds it again, and an unexpected
result is never kept. The full check keeps the results in GitHub's cache (deleted after 7 days without use); to force a
rebuild, delete the `chip-examples-...` entries under **Actions → Caches**. Every design's result and time is in the
download: `results-tests-chip-<n>/tests/reports/tests/chip_examples.txt`.


## A full check runs its parts at the same time (G102)

Run #3 took 88 minutes, one part after another: 17 for the pipeline, the demos and the models, 70 for the tests. The parts
do not need each other's files, so each now has its own machine, and the longest one decides how long the check takes:

| Part | What runs |
|---|---|
| Pipeline and models | the 13 stages, the demos, the 5 team models |
| Tests (chip) | `test_chip.py`: the chip flow, with the 17 example chips and the configured fabric |
| Tests (flow) | `test_flow.py`, `test_efpga.py`, `test_whole_model.py`: whole models on the crossbars, both chip files, the eFPGA's operations, whole models on the simulated chip |
| Tests (x2) | `test_x2.py`, `test_tflite.py`, `test_compare.py` |
| Tests (agents) | `test_agents.py`, `test_bmsemi.py`, `test_deploy.py` |

Inside a part the tests still run one after another: some of them rebuild or rewrite the same files (`chip_build/`,
`reports/`), so running them side by side in one folder could fail by chance. A new test file must be added to one of the
parts in `.github/workflows/full.yml`; a test fails until it is.
