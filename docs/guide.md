# User guide

From a fresh clone to a model running on the chip path, and how to read what comes out. Each step names the command,
what it writes and what PASS means. The other pages go deeper: [pipeline](pipeline.md), [deploy](deploy.md),
[chip](chip.md), [X2](x2.md), [agents](agents.md), [verification](verification.md), [development](development.md);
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

## 1. Set up

Linux, or WSL on Windows. Commands marked *chip tools* need the [OSS CAD Suite](https://github.com/YosysHQ/oss-cad-suite-build)
(Yosys 0.70 or newer, nextpnr, Icarus, SymbiYosys, Verilator; the documented timing comes from the 2026-11-18 release); everything else is Python only.

```console
git clone https://github.com/Pankajadas17/ai-native-compiler-x2 && cd ai-native-compiler-x2
git clone https://github.com/mole99/sky130-reram-fpga                      # the chip: only read, never modified
git -C sky130-reram-fpga checkout e0790eb11a1e95914f2beb8f175396a0924144ed
git -C sky130-reram-fpga submodule update --init --recursive
uv sync --all-extras
```

Put the CAD suite on `PATH`, unpack it to `~/tools/chip/oss-cad-suite`, or set `CHIP_CAD`. Extra Python packages are
added per command with `uv run --with ...`: `ai-edge-litert` (TFLite, to compare against), `pillow` (pictures),
`yowasp-yosys` (Yosys from pip, for the tests). Details: [development.md](development.md#setup).

## 2. Check the setup

```console
uv run x2c doctor env          # Python, packages, the chip repo and the X2 model in use
uv run x2c doctor llm          # only if you will use a paid model (section 8)
```

`uv run x2c` lists every command, grouped; `uv run x2c <command> --help` shows its options.

## 3. Deploy a model

Deploying means: A1 splits the model (matrix work to the two X2 crossbars, the rest to the host or eFPGA) and schedules
it, the compiler packs every weight into X2 tiles, and the whole model is run once on the chip path and compared with
an independent reference. The engine bitstream is the same for every model; only the cells and the host program change.

**One command, one model, end to end** (deploy, then a run on a new input, one report):

```console
uv run x2c pipeline --model mnist                       # or deepgate, mobilenetv2 (built-in)
uv run --with ai-edge-litert --with pillow x2c pipeline --model path/to/model.tflite --image photo.jpg
```

The report is `reports/pipeline/<model>/REPORT.md`. The same steps one at a time:

**Any fully INT8 `.tflite` file** (weights and activations INT8, such as YOLO26n `full_integer_quant`):

```console
uv run --with ai-edge-litert x2c deploy --tflite path/to/model.tflite --name mynet
```

Every op is checked first: convolutions go to the X2, 23 other op types run on the host, written as TFLite's
reference kernels. An op the compiler does not handle is listed and the deploy stops. The file is read in place: the
bundle keeps its path and SHA-256, never a copy. Verified against TFLite's interpreter, every tensor (YOLO26n: about
3 minutes on a laptop).

**A built-in model:**

```console
uv run x2c deploy --workload mobilenetv2               # plan + 4-bit X2 path + bundle
uv run x2c deploy --workload mobilenetv2 --sim         # chip tools: also every layer on the engine RTL
uv run x2c package --workload mobilenetv2              # the exact bytes the host sends to the chip
```

Without the private model repository use the public stand-ins: `--ir tests/fixtures/ir_public/invres_net.json` for
MobileNetV2, `--synthetic` for MNIST and DeepGate ([public mode](development.md#public-mode)).

## 4. Run it on an input

```console
uv run x2c run deploy/mnist                            # the bundle's own test input
uv run x2c run deploy/mnist --random 5                 # a new random input
uv run x2c run deploy/mnist --input x.npy              # your input (.npy, the test input's shape)
uv run --with pillow x2c run deploy/mnist --image digit.png
uv run x2c run deploy/mnist --random 5 --engine rtl    # chip tools: the engine RTL instead of its Python model
uv run --with ai-edge-litert --with pillow x2c run deploy/mynet --image photo.jpg   # a .tflite bundle
uv run --with ai-edge-litert x2c run deploy/myaudio --input clip.npy --wav --sample-rate 16000   # audio out
```

For each X2 layer the host makes the bytes for *this* input at run time, sends them to the engine, reads the results
back and finishes the layer. Every run is checked: the bundle's test input against its stored expected output, a new
input against a second, independent route (the 4-bit replay of the bundle), a `.tflite` bundle against TFLite.

| `--image` with | the picture is turned into | written to `<bundle>/run/` |
|---|---|---|
| a detector `.tflite` (output (1, N, 6), e.g. YOLO26n) | letterboxed to the model's size (grey padding) | `result.png` (boxes and COCO names on your picture), `detections.json` |
| MNIST edge filter | 28 x 28, binary | `edge_map.png` |
| a classifier | resized, scaled into the input's range | `top5.json` |

With `--wav` (any bundle) the output is also written as `run/output.wav`: 16-bit PCM, mono for an output shaped
(N,) or (1, N), up to 8 channels for (N, C). An INT8 output is converted with its own scale and zero point, as TFLite
defines it; floats are clipped to -1..1; other integers are divided by their peak. The sample rate is not in a
`.tflite` file, so give it with `--sample-rate` (default 16000). An output that is not audio-shaped is refused with a
message, never written as a broken file.

Every run also writes `output.npy` and `run_report.json`.

## 5. Read the results

Every command prints one line per step, PASS or FAIL, and where its files are. The files:

| file | what to look at |
|---|---|
| `deploy/<m>/report.json` | `exact` per tensor, the A1 schedule (latency), what is ASSUMED, the evidence level |
| `deploy/<m>/run/run_report.json` | the input, the engine used, `matches` (against what), seconds |
| `deploy/<m>/chip_program/manifest.json` | per layer: bytes, tiles, X2 block, command counts, check result |
| `reports/pipeline/REPORT.md` | the whole pipeline: a stage table, saved files, what the run does NOT prove |

A line saying `exact` means every value was equal, not close. Where a value is allowed to differ (only TFLite's
float32 SOFTMAX, by 1, at a rounding edge) the report says so and counts it.

## 6. When something fails

| what failed | what to run | what happens |
|---|---|---|
| `x2c run` on a bundle | `x2c run <bundle> --repair 2` (on by default: 2) | mechanical causes are fixed automatically: package missing, bundle incomplete, the model file changed, an unfinished simulation; anything else stops with the exact next step |
| a chain run on the chip | `x2c chain --op all --target chip --runner native --repair 2` | A3 names the cause from the logs; a mechanical fix runs, at most 2 |
| a deploy that is not exact | `x2c fix --workload deepgate --demo-bug sign` (free demo) | A3 finds the cause, the fix agent repairs a throw-away copy; with `--llm openrouter` (paid) it fixes the X2 path on a branch you review |

A3 always shows its evidence. A cause it cannot back with a log line is not accepted.

## 7. Check the whole system

```console
uv run x2c pipeline                                       # chip tools: all 11 stages, about 10 minutes
uv run x2c formal                                         # chip tools: proofs for all inputs, lint, engine check
uv run --with pillow --with yowasp-yosys pytest -q        # the test suite, about 6 minutes
uv run --with yowasp-yosys x2c eval mutation              # planted bugs vs the RTL checkers' tests
uv run --with pillow x2c eval code-mutants --module x2_fast   # planted bugs vs the Python tests (all modules: ~1 h)
uv run --with ai-edge-litert x2c eval yolo-int8           # every YOLO26n conv on the X2 path vs TFLite
```

**On GitHub, no install:** Actions → **demo** → Run workflow runs the pipeline with the real team models, YOLO26n on
the team's `bus.jpg`, MNIST on its sample digit and the fix agent's demo (free, about 30 minutes); the run's summary page
shows the results and `demo-results` holds `result.png`, `edge_map.png` and the reports.

All of these are free. The pipeline stages: environment, eFPGA operators on the chip, formal, engine bitstream, X2 model
vs the X2 developer's model, engine simulation, deploy (3 models), replay, chip program, run on a new input, chip status
([pipeline.md](pipeline.md)).

## 8. The agents with a real model (paid)

By default the agents run on free no-model stand-ins. With a real model (OpenRouter, `qwen/qwen3-coder` by default)
they propose and code decides. These commands use your API key and cost money:

```console
uv run x2c eval agents --llm openrouter                 # A1-A4 once: about US$0.05-0.06
uv run x2c agent a2 --suite bench --llm openrouter      # A2 on an ALU, a MAC and a FIFO
```

The keys (`OPENROUTER_API_KEY`, `GROQ_API_KEY`) are environment variables: keep them in `~/.config/x2c/keys.env`
(chmod 600), load them with `. ~/.config/x2c/keys.env`, and never put them in the repository. Every run
has a cost cap per task and reports its cost ([agents.md](agents.md)).

## 9. Where everything is saved

| folder | holds | in git |
|---|---|---|
| `deploy/<model>/` | the deployment bundle: plan, host program, cells, expected outputs, reports, `chip_program/`, `run/` | no (rebuild it) |
| `chip_build/` | bitstreams, pin maps, audits, timing logs | no |
| `reports/` | every command's report; `reports/pipeline/REPORT.md` first | no |
| `hardware/` | the Verilog: engines, bridge, recombiner, A2's operators, testbenches | yes |
| `specifications/` | the chip profile and hardware config A1 uses, measured fabric costs, pinned repos | yes |

## 10. What a PASS does and does not mean

A PASS means the chip path equals an independent reference on every value checked: the X2 model and the engine RTL
(with the chip repo's behavioral X2) against NumPy or TFLite, the bitstream audited bit for bit, the operators proved
for all inputs. It is **not** yet:

- the configured fabric (the chip's tile RTL loaded with our bitstream) in simulation, or timing-annotated simulation;
- silicon;
- the 4-bit cell rule, which is assumed (the chip's X2 model is 1-bit; every 1-bit result is computed, not assumed).

Every report carries its evidence level in words, so a result cannot be read as more than it is.
