# ai-native-compiler-x2

A compiler that takes a trained neural network and makes it run on one particular chip, the **sky130 ReRAM FPGA**
([mole99/sky130-reram-fpga](https://github.com/mole99/sky130-reram-fpga)). AI agents help at each step. A check
written in code, never an agent, decides whether a step is correct.

This page goes in order: what the chip is, what goes in, what happens to it step by step, what comes out, how the
whole thing is checked, and how to run it.

---

## 1. The idea in one paragraph

A neural network is mostly matrix multiplications: inputs times weights, layer after layer. On a normal computer the
weights sit in memory and travel to the processor for every multiplication. This chip instead does the multiplication
**inside the memory**: the weights are stored in ReRAM cells, the inputs are applied as signals, and the cells add up
the products directly. That is called compute-in-memory. The job of this repository is to take a model, cut it into
pieces that fit those memory blocks, produce the exact bytes the chip needs, and prove the chip would give exactly the
same answer as the original model.

## 2. The chip

| part | what it is | software analogy | what it does here |
|---|---|---|---|
| **X2** (2 blocks) | a 32 x 32 grid of ReRAM cells | a tiny, fixed-size matrix-multiply unit (like a GPU tensor core) | every matrix operation of the model |
| **eFPGA** | programmable logic: 2160 small logic cells, 36 pins | code you "compile into wires" instead of instructions | the engine that feeds the X2 blocks and collects results, plus small operators (ReLU, add, requantize) |
| **host** | the computer connected to the chip | the CPU in a CPU + GPU setup | sends the bytes, and runs the operations that are not matrix multiplications |

A 32 x 32 block is small, so one layer usually needs many **tiles** (32 x 32 pieces of its weight matrix), loaded one
after another. The eFPGA design (the **engine**) is built once and is the same for every model; a model is deployed
by writing its weights into the X2 cells and running a host program.

There is no physical chip yet. The X2 is the chip team's own simulation model, and the engine runs as Verilog in a
simulator (section 9 says exactly what is and is not proven).

## 3. Words used on this page

| word | meaning |
|---|---|
| **INT8** | numbers stored as 8-bit integers (-128 to 127) instead of floats. The chip works in integers |
| **quantization** | turning a float model into an INT8 model, with a scale per tensor so the integers still mean the right values |
| **`.tflite`** | TensorFlow Lite's model file. A *fully INT8* `.tflite` already holds the integer weights and scales |
| **IR** | the compiler's own graph of the model (nodes = operations, edges = tensors), the same for every input format |
| **cell** | one ReRAM memory cell of the X2; a weight is spread over several cells |
| **bitstream** | the file that configures the eFPGA (what an executable is to a CPU) |
| **RTL / Verilog** | the hardware description of the engine; simulating it shows what the real circuit would do |
| **reference** | an independent way to compute the right answer (TFLite itself, or the team's own code). Everything is compared against it |
| **bundle** | the folder a deployed model ends up in: plan, cell contents, host program, expected outputs, reports |

## 4. From input to output, step by step

```
 model file ──► [0 convert] ──► [1 read] ──► [2 plan: A1] ──► [3 pack weights] ──► [4 chip program]
                                                                                        │
 your picture ──► [7 run] ◄── deploy/<model>/ bundle ◄── [6 save] ◄── [5 verify against the reference]
                     │
                     ▼
   result.png / top5.json / edge_map.png / output.npy  +  report   (if it is not exact: [8 repair])
```

### Step 0. Where the model comes from (and conversion)

| input | where it is | what happens |
|---|---|---|
| the team's models: `yolo26n`, `mobilenetv2`, `deepgate`, `mnist`, `tcam` | the team's repository **BMsemi_Model**, fetched read-only | read directly by name (step 1) |
| any fully INT8 `.tflite` | your file | read directly |
| `.onnx`, `.keras`, `.h5`, TensorFlow SavedModel | your file | **`x2c convert`** first turns it into a fully INT8 `.tflite`, using sample inputs (`--calib pictures/`) to choose the scales, and reports how close the INT8 version stays to the original |
| PyTorch `.pt` / `.pth` | — | refused: opening one can run any code. Export it to ONNX first |

BMsemi_Model is read at the commit pinned in `specifications/external_repos.json`, or at the team's newest commit
(`bmsemi = latest`), because the team is still tuning its weights. Every report names the commit it used.

The team's DeepGate and MNIST are read from the team's own Python code rather than converted, because TFLite cannot
hold their exact integer arithmetic. TCAM is a search table, not a network, so it has its own short path (`x2c tcam`).

**Code:** `src/x2c/commands/convert.py` (conversion), `src/x2c/inputs/` (reading).

### Step 1. Read the model into one common graph

Whatever the format, the model becomes the compiler's **IR graph**: each operation (convolution, add, pooling, ...)
with its weights, scales and tensor shapes. From here on, every model is handled the same way.

**Code:** `src/x2c/inputs/sources.py`, `src/x2c/inputs/bmsemi_models.py`, `src/x2c/compiler/ir.py`.

### Step 2. Plan: what runs where (agent A1)

A1 decides, for every operation:
- **matrix operations** (convolutions, fully connected layers) go to the **X2**;
- everything else (ReLU, add, pooling, softmax, reshapes, ...) goes to the **host**, or to an **eFPGA operator**.

It also schedules the tiles over the two X2 blocks: which layers stay loaded, which are streamed in, and in what
order, so that both blocks work at the same time. A validator checks the plan (every operation placed once, sizes
fit, nothing missing) and a cycle model, fitted to simulation, predicts how long it will take. If A1 proposes
something invalid, the validator rejects it; without an AI model, a built-in baseline makes the plan.

**Output:** `plan.json`. **Code:** `src/x2c/compiler/partition.py`, `src/x2c/agents/mapping_agent.py`.

### Step 3. Pack the weights into X2 cells

Each matrix operation is cut into 32 x 32 tiles. Each INT8 weight is split over several cells (a sign part and
magnitude parts), and the inputs are sent one bit at a time. The packing also writes the recipe for putting the
partial results back together into the real output (the **recombination**).

**Output:** `x2_program.npz` / `cells.npz` (what each cell must hold). **Code:** `src/x2c/compiler/x2.py`.

### Step 4. Write the chip program

The host talks to the engine in 32-bit commands: program these cells, send these input bits, read these results.
This step writes those exact bytes for every X2 layer, plus the host program for the operations the host runs.

**Output:** `chip_program/`, `host_program.json`. **Code:** `src/x2c/compiler/program.py`.

### Step 5. Verify: is it exactly right?

The model is run twice on the same input:
1. **the chip's way**: cells, bit-by-bit inputs and recombination, on a Python model of the engine, and for the team
   models also on the engine's Verilog in a simulator with the chip team's X2 model;
2. **the reference way**: TFLite itself, or the team's own code.

Every output value must be identical. A difference of one in one value is a FAIL. For operations that run on the
host, the repository has its own INT8 implementation of each one, checked against TFLite's reference kernels; an
operation it does not know yet is run by TFLite's own kernel and named in the report.

**Output:** `report.json` with VERIFIED or NOT VERIFIED. **Code:** `src/x2c/verification/`.

### Step 6. Save the bundle

Everything a later run needs goes into one folder, `deploy/<model>/`: the plan, the cell contents, the chip program,
the host program, the expected outputs and the reports. A bundle can be **replayed** from its files alone
(`x2c replay`): if one cell or one expected value was changed, the replay fails.

### Step 7. Run it on a new input

`x2c run deploy/<model> --image photo.jpg` (or `--input data.npy`) prepares the input the way the model expects
(resize, letterbox, INT8), runs it through the bundle, and checks it against the reference again. What you get:

| model | output |
|---|---|
| YOLO26n (detector) | `result.png`: the picture with boxes and labels, plus the detections as JSON |
| classifiers (MobileNet, ...) | `top5.json`: the five most likely classes |
| MNIST | `edge_map.png`: the team's filter output |
| TCAM | `results.txt`: which stored entry each search matched |
| anything else | `output.npy` (and `output.png` if it looks like an image) |

### Step 8. When something is not exact: repair

- **Agent A3** reads the logs of a failed run and names the cause. Rules come first; an AI answer is only accepted if
  it matches the evidence in the logs.
- Mechanical causes (a stale file, a step to rerun) are repaired automatically (`x2c run --repair N`).
- A real bug in the compiler's X2 code goes to the **fix agent**, which tries a change on a separate git branch. The
  change is kept only if the deploy becomes exact again and the tests pass, and you review and merge it yourself.

## 5. The hardware side

Steps 0-8 are about a model. The chip also needs its hardware built and checked once:

| what | how it is checked |
|---|---|
| **the engine** (`hardware/rtl/x2_engine2_4bit.v`): the eFPGA design that drives both X2 blocks | built with the chip repository's own tools into a bitstream: 1790 of 2160 logic cells, 35 of 36 pins, 15.3 MHz; the bitstream is audited bit for bit |
| **eFPGA operators** (`relu8`, `add8_sat`, `requant_i32_i8`), written by **agent A2** | each one compared with NumPy on many inputs, built for the chip, and formally proved |
| **formal proofs** | Yosys and SymbiYosys prove the operators correct for *every* possible input, and check the engine's control logic; this found a signed-multiply bug in the chip's stock multiplier map |
| **the X2 model itself** | the Python X2 model is compared with the chip team's Verilog X2 model on recorded runs |

## 6. The pipeline: all of it in one command

`x2c pipeline` runs the whole system in order and writes one report, `reports/pipeline/REPORT.md`:

| # | stage | in plain words |
|:-:|---|---|
| 1 | Environment and inputs | the tools are installed, the chip repository and BMsemi_Model are found, nothing is modified |
| 2 | eFPGA operators on the chip | A2's operators are checked, built for the chip and simulated |
| 3 | Formal proofs and lint | the proofs from section 5 |
| 4 | Deployment engine bitstream | the engine is built for the chip and its bitstream audited |
| 5 | X2 golden vs the X2 developer's model | the Python X2 model agrees with the chip team's X2 model |
| 6 | Two-block engine in simulation | the engine's Verilog runs real layers on both X2 blocks; A1's timing prediction is compared with it |
| 7 | Model deployment (3 models) | steps 1-6 for MobileNetV2, MNIST and DeepGate, verified on the engine's Verilog |
| 8 | Bundles replayed from their files | step 6's replay |
| 9 | Chip program | the host bytes of every X2 layer, replayed on the engine's Verilog |
| 10 | Deployed models on a new input | step 7 |
| 11 | Chip status and read-only check | agent A4's summary, and proof that the chip repository was not changed |

For a single model, `x2c pipeline --model M` runs only the model part: check the file → convert if needed (step 0) →
deploy (steps 1-6) → run (step 7).

## 7. Who does what: agents and checks

| agent | job | what decides if it is right |
|:-:|---|---|
| A1 | plan and schedule (step 2) | the plan validator and the cycle model |
| A2 | write eFPGA operators in Verilog (section 5) | comparison with NumPy, the chip build, a formal proof |
| A3 | find the cause of a failure (step 8) | rules, and the evidence in the logs |
| A4 | generate tests and report the chip status | the Python reference |

The agents use OpenAI's Agents SDK with models through OpenRouter (paid), or free stand-ins that need no AI model.
**Everything works with the free stand-ins**; only `x2c eval agents --llm openrouter` and the fix agent with a real
model use an API key.

The checks themselves are tested too: bugs are planted on purpose in the checkers and the compiler code, and the tests
must catch them (RTL checkers 107/107, compiler Python 1395/1395, harmless changes explained).

## 8. Results

| | |
|---|---|
| **YOLO26n, fully INT8** | all 102 convolutions exact on the X2 path, all 440 operations exact against TFLite; on new images 0 of 1800 output values differ |
| **Other INT8 `.tflite` models** | MobileNetV2, MobileNetV3-Small, EfficientNet-B0, an MLP, CNNs, a 1D audio model: every operation exact against TFLite |
| **The team's TCAM** | 32 entries on the two X2 blocks; every search equals the team's own search code |
| **Deployment** | MobileNetV2: 17/17 layers exact on the engine's Verilog, 4.30 M cycles measured, A1's prediction within 0.004 % |
| **Engine** | 1790/2160 logic cells, 35/36 pins, both X2 blocks, 15.3 MHz; using two X2 blocks cuts latency by 43-54 % |
| **Formal** | 23/23 checks |

A finding in itself: YOLO26n needs 38,034 X2 tiles and about 5.9 GB of host bytes per image, so ReRAM programming time
and the host link decide whether a detector that size is practical. Every number, its command and its evidence level
is on the **[results page](docs/results.md)**.

## 9. What is not proven yet

Proven: the arithmetic, value for value, on the chip team's X2 simulation model and on the engine's Verilog in a
simulator; the engine bitstream builds and fits. Not yet: the eFPGA configured with that bitstream in simulation,
timing-annotated simulation, real silicon, and the 4-bit cell mode, which is assumed (the chip team's X2 model is
1-bit; every 1-bit result is computed, not assumed). Every report states its evidence level.

## 10. How to run it

### On GitHub (nothing to install)

**Actions → team → Run workflow**, then choose **run**:

| run | what it does |
|---|---|
| `model` | one or all models through steps 0-7. Pick **model** (`all`, `yolo26n`, `mobilenetv2`, `deepgate`, `mnist`, `tcam`, or `file` + **model_file**, a `.tflite`/`.onnx`/`.keras` in this repository), an optional **input** picture or `.npy`, and **bmsemi** (`pinned` or `latest`) |
| `demo` | the pipeline, then YOLO26n on a street photo, MNIST on a digit, TCAM, a converted Keras model |
| `pipeline` | the 11 stages of section 6 |
| `tests` | the whole test suite |
| `agents` | the four agents, free stand-ins (`llm = mock`) or a real model (`openrouter`, paid) |

The run's **summary page** shows a ✅/❌ headline, what failed, a table per model, the chip numbers and the agents.
Every file is in the `results-…` download at the bottom of the run.

### On your own machine

Linux or WSL, [uv](https://docs.astral.sh/uv/), and for the chip stages the
[OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build) (the results used the 2026-11-18 release).

```console
git clone git@github.com:Pankajadas17/ai-native-compiler-x2-dev.git && cd ai-native-compiler-x2-dev
git clone https://github.com/mole99/sky130-reram-fpga                      # the chip: only read, never modified
git -C sky130-reram-fpga checkout e0790eb11a1e95914f2beb8f175396a0924144ed
git -C sky130-reram-fpga submodule update --init --recursive
uv sync --all-extras
```

```console
uv run x2c pipeline --model mnist                                    # one team model, steps 0-7
uv run --with ai-edge-litert==2.4.1 --with pillow x2c pipeline --model your_model.tflite --image photo.jpg
uv run --with tensorflow-cpu==2.21.0 --with ai-edge-litert==2.4.1 x2c deploy your_model.keras --calib pictures/
uv run x2c pipeline                                                  # the whole system, 11 stages
uv run x2c                                                           # every command; x2c <command> --help explains one
```

### Operations the compiler handles

- **On the X2:** `CONV_2D` (also dilated, grouped, strided, any padding), `DEPTHWISE_CONV_2D`, `FULLY_CONNECTED`,
  `TRANSPOSE_CONV`.
- **On the host, own INT8 code, exact against TFLite:** ADD, SUB, MUL, MEAN, SUM, pooling, RELU, RELU6, LEAKY_RELU,
  PRELU, HARD_SWISH, LOGISTIC, TANH, ELU, SOFTMAX, CONCATENATION, SPLIT, SLICE, STRIDED_SLICE, PACK, UNPACK, RESHAPE,
  SQUEEZE, EXPAND_DIMS, TRANSPOSE, PAD, MIRROR_PAD, RESIZE, DEPTH_TO_SPACE, SPACE_TO_DEPTH, SPACE_TO_BATCH_ND,
  BATCH_TO_SPACE_ND, GATHER, TILE, ARG_MAX/MIN, MAXIMUM, MINIMUM, REDUCE_MAX/MIN/PROD, TOPK_V2, QUANTIZE, DEQUANTIZE,
  CAST, SHAPE, BATCH_MATMUL, LESS, FLOOR_MOD.
- **Anything else:** TFLite's own kernel runs it on the host, named in the report, still compared with TFLite.
- **Not yet:** models with more than one input.

## 11. Where things are

```
src/x2c/                 the Python package (the x2c command)
  inputs/                step 0-1: reading model files and the team's models
  commands/convert.py    step 0: ONNX / Keras -> INT8 .tflite
  compiler/              steps 1-4: ir (graph), partition (A1's plan), x2 (packing, schedule), program (chip bytes),
                         int8_net (INT8 network and its golden model)
  verification/          step 5 and section 5: tflite (INT8 executor), x2_checks, rtl (Yosys, formal),
                         chain (operators on the chip), bitstream_audit, debug (failure rules), mutation
  agents/                A1-A4, the AI client, repair and the fix agent (step 8)
  chip/                  the real chip: build flow, fabric profile and costs, X2 facts and golden model
  commands/              what x2c runs: deploy, run, tcam, pipeline, chip, sim, agents, evals, doctor
  media.py               pictures in and out (step 7)
hardware/
  rtl/                   what goes on the chip: the engines, A2's operators, the corrected multiplier map
  verify/                only for checking: testbenches, simulation models, formal properties
specifications/          chip profile, hardware config, fabric costs, pinned versions of the two outside repositories
tests/                   one file per area (agents, bmsemi, chip, deploy, tflite, x2) and recorded runs (fixtures.zip)
docs/                    guide.md, internals.md, results.md
tools/                   collect_results.py (the GitHub summary page), prepush_check.py
```

Output goes to `deploy/` (bundles), `chip_build/` (bitstreams, logs) and `reports/`, which git ignores.

## 12. More documentation

| | |
|---|---|
| [docs/guide.md](docs/guide.md) | how to use it: deploying your own model, running it on pictures, reading the reports, repair, the pipeline |
| [docs/internals.md](docs/internals.md) | how it works inside: the X2 path, the engine, the chip flow and audit, the agents, the verification |
| [docs/results.md](docs/results.md) | every result with its command and evidence, and findings for the chip team |

## Feedback

Issues are welcome: anything unclear, unconvincing or wrong in the approach, the agents' role, the evidence, or the
code.

## License

No license has been chosen yet. The code is visible for review and feedback, but is not yet licensed for reuse.
