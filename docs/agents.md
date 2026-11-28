# The agents

A1 (mapping and schedule), A3 (failure diagnosis) and A4 (verification) on the chip. The LLM proposes; code decides.

- [How the agents run](#how-the-agents-run)
- [A1: the X2 schedule](#a1-the-x2-schedule)
- [A3: chip failures](#a3-chip-failures)
- [A4: the verification agent on the chip](#a4-the-verification-agent-on-the-chip)

## How the agents run

The agents run on OpenAI's [Agents SDK](https://github.com/openai/openai-agents-python). The models are reached through
[OpenRouter](https://openrouter.ai): one key, an OpenAI-compatible API, many models (`qwen/qwen3-coder` by default).
`src/x2c/agents/harness.py` is the only file that imports the SDK.
- The SDK runs the loop (model, tool calls, model ...). Each agent gives it a system prompt, its tools (our JSON tool
  schemas, the same ones Groq and the stand-ins use) and an **end-of-turn check**.
- Only the agent's own tools are offered. The SDK's tracing, which would send each run to OpenAI's trace dashboard, is
  switched off.
- **End-of-turn check:** when the agent ends its turn with a final answer, code decides whether it may stop. If not, the
  agent gets the reason as the next message and must continue. The checks:
  - A3: it read the evidence first, answered with one JSON object with every key, and chose a cause from the menu
    (at most 2 send-backs). Whether that cause is supported by the evidence is still decided by code after the run.
  - A2 (test before submitting: `test_verilog` compiles a draft and shows expected vs got on inputs A2 chooses,
    or on a default set drawn with another seed than the checker's; free, up to 10, never a submission): the Yosys-vs-NumPy checker passed one of its submissions, or no submission is left (at most 3 send-backs). The
    Verilog is saved only after a checker pass; what the model says about its own design is never evidence.
    For mistakes models make again and again the checker adds a fix hint (`rtl_check.FIX_HINTS`), shown only when both
    the Yosys error and the submitted code match, for example `8'sd-128` (a minus after the base: write `-8'sd128`).
    A hint is advice in the send-back; it never changes the verdict. `--suite bench` gives A2 bigger blocks with
    registers and memory (ALU, multiply-accumulate, FIFO), checked by simulating the Yosys gate netlist cycle by cycle
    (see [verification.md](verification.md#clocked-designs-the-bench-suite-x2c-agent-a2---suite-bench)).
    When A2 fails a design, its last attempt is kept in `reports/a2_failed/<op>.v` (marked NOT VERIFIED, never in the
    output folder) and the first mismatches are in the report, so a model mistake can be told from an unclear spec.
    First diagnosis (2026-11-24, qwen/qwen3-coder, fifo4x8 failed in 4 of 4 runs): its design (1) drove `empty`/`full`
    from two places, which Yosys's optimisation had silently "resolved" (the strict check now runs right after `proc`,
    with a hint); (2) made `count` go UP on a push and a pop in the same cycle (two nonblocking assignments, the last
    wins); (3) registered `dout`, one cycle late, although the spec asked for the oldest entry at once (the spec now
    names this "first-word fall-through"). The feedback now shows up to 8 mismatches, round robin over the wrong outputs
    (every wrong output at least once), with the 3 cycles before each. (A first version showed only 2 per output, which
    cut the one-output ALU's feedback from 6 examples to 2; Qwen then failed alu8 in 2 of 3 runs, so it was changed.)
    The spec is frozen after these changes: it is not tuned further to make a model pass.
  - A1: the validator accepted its last assignment (`validate_partition`) and, on the chip, its last schedule
    (`validate_schedule`) (at most 2 send-backs). Code still keeps the LLM's plan only if it is legal, and its schedule
    only if it is at least as fast as code's best.
  - A4 (verification agent): the full standard suite ran (default arguments, never fewer tests) and, if it failed,
    `get_failures` was read (at most 2 send-backs). The facts in the result are still recomputed from the reports.
  - A4 (test planner): `coverage_gaps` was called first, at least one spec was accepted and no coverage class is left
    open (at most 2 send-backs). The Python oracle and the replay against every bug are code, as before.
- Models: OpenRouter names, `BM_LLM_MODEL` or `--model` (default `qwen/qwen3-coder`), then `BM_LLM_FALLBACKS`
  (none by default; for example `deepseek/deepseek-v3.2`). The next model is tried when one is busy (5xx) or rate limited
  (429); a model that does not exist (404) is skipped for the rest of the run. A wrong or missing key is raised, not hidden.
- **Cost:** each task has a spending cap, `BM_LLM_MAX_USD` (default 1.00 US dollar), checked after every model call.
  Each run prints its tokens and an estimated cost from the model's price in OpenRouter's price list (read once per
  run, no cost; a model with no known price is costed high so the cap still protects); the exact amount is on
  openrouter.ai/activity. Each request asks for at most `BM_LLM_MAX_TOKENS` output tokens (default 8000), because
  OpenRouter reserves credit for the maximum. When the credit is used up (402) or the key's own spending limit is reached
  (403), the run goes straight to the last fallback.
- **Last fallback, Groq:** when no OpenRouter model is left and `GROQ_API_KEY` is set, the task runs once more on Groq
  (`BM_GROQ_MODEL`, default `openai/gpt-oss-120b`) through `harness.plain_loop`, a small loop of ours with the same
  tools and the same end-of-turn check. With no model at all, the agent's code decides alone (A3 rules, A1 baseline,
  A2 "not verified", A4 facts from the reports).
- **No-model stand-ins:** `--llm mock` (and the pipeline) use fixed, rule-based behaviour per agent (`MockRTLLLM`
  submits the reference Verilog through the checker, `MockMappingLLM` proposes the baseline plan, ...). They are not
  models and are labelled as such; they also run through `plain_loop`.
- Key: `OPENROUTER_API_KEY` in your environment, never in a project file (it is a paid API: keep only a small
  prepaid credit in the account).
- Install: `uv sync --extra agents`. The tests use an offline stand-in for OpenRouter (`tests/fake_model.py`): no key,
  no network, no cost.

Commands: A3 (`x2c agent a3 --llm openrouter`, `x2c eval a3 --llm openrouter`), A2 (`x2c agent a2 --llm openrouter`),
A1 (`x2c agent a1 --llm openrouter`) and A4 (`x2c agent a4 --llm openrouter`, `x2c eval a4 --llm openrouter`).
`--llm mock` needs no key, costs nothing and is not a real model.

**All four in one command:** `x2c eval agents --llm openrouter` runs A1, A2, A2 on the bench designs (row A2B),
`eval a3 --unseen --holdout` and `eval a4`
one after another with the same model, then prints one table with each result, its time and cost, and the total
(also saved to `reports/agents/REPORT.md`). `--model` picks the model, `--skip a3,a4` leaves agents out, and without
`--llm` it runs the no-model stand-ins for free. The Verilog it writes goes to `reports/agents/operators/`, never to
`hardware/operators/`.

**Repeated runs:** a model can answer differently each run (A2 has scored 3/4 and 2/4 with the same model), so one run
is weak evidence. `--repeat N` (1-10) runs everything N times and adds a table with, per agent, the score that depends on
the model in every run, the total, the rate and the range: A1 legal plan, A2 operators verified, A3 the model's own
correct causes, A4 bugs caught by the generated tests. A run where an agent failed is shown as `-`. **A service outage
is not a wrong answer:** a task the model never finished because OpenRouter could not reach it (busy, unreachable, no
model left) is left out of the total and the rate, and counted in the `down` column; a run with no answer at all shows
`down`. Setting `BM_LLM_FALLBACKS` (for example `deepseek/deepseek-v3.2`) makes outages rarer. It costs N times one run. Every report is also copied to `reports/agents/history/` (date, time and model in the name), so a later
run never overwrites an earlier one.

## A1: the X2 schedule

### The problem in one paragraph
The chip has 2 X2 blocks, and a layer needs more tiles than that (tiny MobileNetV2: 64 tiles on the chip). So tiles are
programmed, used, and replaced. Programming a tile is far slower than using it: per weight cell about 365 cycles, while an
MVM takes about 511 + 3 per row. The schedule decides which layers stay programmed, which block takes each tile, and in
what order; that decides the latency. A simple plan keeps the layer that saves the most programming resident and adds
the cycles up as if one block did everything in turn. Using both blocks, so that one programs while the other computes, can
hide much of the work. It's like prefetching the next batch while the GPU runs this one.

### Cost model, checked against real simulations
The four one-block engine simulations ([x2.md](x2.md)) fit one formula within 1.6 cycles:
`cycles = 365 x (SET + RESET commands) + 511 x MVMs + 3.1 x input beats`.
`tests/test_x2_schedule.py` re-fits it from the recorded logs on every run.
- **Programming:** every weight cell of a tile programmed once. This is an upper bound: the real count depends on the
  values, and the calibration runs used 21–29 % of it.
- **Not modelled** (listed in every result):
  - eFPGA operators between X2 layers;
  - host transfers.
- **Both blocks at once is built and measured:** `x2_engine2.v` ([x2.md](x2.md#two-block-engine-x2c-sim-engine2)) cut the latency of the 4 engine
  layers by 43–54 %, and `simulate()` predicted every run within 0.05 %. A schedule says `runs_on_built_x2_engine: true`
  only if it fits the one-block `x2_engine.v`.

### How A1 decides
1. The LLM picks a target (X2 or fabric) for each operator. Then it may call `describe_schedule`: per-tile program and compute cycles, the
   dependencies, the legal resident sets, the policies and the baseline latency. It does not see code's own best answer.
2. The LLM calls `propose_schedule` with a resident list and a policy (`earliest_free`, `round_robin`, `single_block`),
   or an explicit `[[layer, tile, block], ...]` list.
3. `validate_schedule` decides legality and computes the cycles. It rejects:
   - a tile scheduled twice, a missing tile, or a block that doesn't exist;
   - a resident block that is also used for streaming;
   - resident tiles that fill every block while layers still stream;
   - a tile issued before the layers it depends on (dependencies are traced through the graph, so residual adds count);
   - a resident set different from the plan's.
4. `best_schedule` tries every legal resident set with every policy. The system keeps the LLM's schedule only if it is
   legal and at least as fast as code's; otherwise code's, and the report says why (for example "llm schedule legal but 89.8 % slower").
5. The final plan's `chip.resident` follows the chosen schedule, and the final plan is re-validated by `validate_partition`.

### The fabric budget and the 36 pins (`chip/fabric_budget.py`)
The target is frozen: `classic_fabric_reram` from mole99/sky130-reram-fpga (SKY130), at the commit in
`specifications/chip_profile.json`. Budget: 2160 LUT4+FF cells, 36 I/O, 36 RAM 32x4, 18 MACC 8x8/20, 2 ReRAM 32x32,
4 global buffers, 1 system reset. `check_profile` proves the numbers parsed from the chip repo are the same.

Every A1 plan carries `plan["efpga"]`, and `validate_partition` recomputes it and rejects a plan over any budget:
- **blocks:** each X2 layer needs the X2 engine and requant; an add needs `add`, a ReLU `relu`. Their resources are
  measured per block on real chip builds and summed (an estimate until the combined design is built).
- **pins by role:** parsed from the Verilog of the design that holds the blocks. The engine alone
  (`x2_engine2_4bit.v`): clock 1, reset 1, control 7, select 6, data in 12, data out 8 = 35 of 36. The engine with
  the operators (`x2_engine2_ops.v`, below): + `op_sel` = **36 of 36**. The 28 `all[...]` entries in
  `constraints.pcf` are example assignments, not the capacity. Operators without the engine keep their own measured
  pins, so they add up (ReLU 17 + add 25 = 42: does not fit).
- **how data crosses the pins:** commands are **serialized** (22 bits in 2 beats over the 12-bit `cmd_data`); results
  are **multiplexed** (`acc_sel` + `byte_sel` pick one of 64 byte positions on the 8-bit `acc_byte`). The widths are
  checked against the engine's ports, so a changed engine is noticed.
- **not costed:** eFPGA nodes no measured block implements (pooling, a norm/activation whose kind the artifact does
  not record) are listed in `uncosted_nodes`, never guessed.

Matrix ops still go only to X2: no eFPGA design for them on the MACC blocks has been built and measured yet.

**The combined design (`hardware/designs/x2_engine2_ops.v`, `x2c build --example x2_engine2_ops`).** The engine with
requant, ReLU and add on its result path, in one design, so the chip flow measures them together instead of summing
separate builds. One more pin, `op_sel`: with `op_sel = 1` the design reads the 4 bytes of the chosen accumulator
itself (an internal sequencer drives the engine's `byte_sel`), and `acc_byte` carries one INT8 result 7 clocks later;
the external `byte_sel` pins then choose the operation (bit 0: ReLU after requant, bit 1: + the residual, which is the
result of the last read held for at least 8 clocks). A first version with a second adder for the residual did not
route: after 52 minutes nextpnr's router still had about 30 unrouted connections, going up and down instead of to 0.
**The one-adder version routes** (2026-11-26, after about 28 minutes of routing): pins 36/36, FABULOUS_LC 2013/2160,
MACC 4/18, RERAM_CIM_32x32 2/2, GBUF 1/4, V0 audit 52621/52621 bits. So engine + requant + ReLU + add fit the chip
together. Its fmax was 11.05 MHz, under the 14 MHz clock (the engine alone: 14.45): requant's multiply, the clamp, ReLU,
the add and the output mux were one path. Requant is now registered (G26: 2025/2160 cells, 11.67 MHz). nextpnr's critical path then ran from an engine accumulator through the read mux to the `word` collector on the far side of the chip (about 24 ns of it just wire), so the engine's byte is registered too (G27, `raw_r`: 2000/2160 cells, 13.87 MHz). The slowest path then ended at `raw_r`: the engine's 16-to-1 accumulator mux plus the byte mux in one clock. G28 adds `READ_REG` to `x2_engine2.v` (off by default, so the engine and every other design are unchanged): the chosen accumulator is registered before the byte mux. 7 clocks per result; in raw mode a new `acc_sel` shows one clock later. `x2_engine2_rqrelu.v` (the same without the adder) is kept as a smaller variant. A plan whose operators a
built combined design holds uses that design's measured numbers. With `op_sel = 0` it is exactly the engine. Checked as a gate netlist (Yosys,
`verification/netsim.py`) with a stand-in for the engine on 400 random read sequences: requant, ReLU, the residual add
and raw reads all exact. Once built, `x2c chip costs` stores its measured cells, MACC and pins, and every A1 plan with
operators uses those numbers (`basis: MEASURED`) instead of the sum of the separate builds.

### Real model files: YOLO26n from its .tflite (`inputs/tflite_model.py`, `compiler/ir_from_tflite.py`)
A `.tflite` file is read without running it (the `tflite` package: the flatbuffer schema in plain Python). Every op
becomes an IR node: CONV_2D and DEPTHWISE_CONV_2D are matrix ops (X2); a PAD in front of a stride-2 conv is folded into
its padding; LOGISTIC + MUL(x, sigmoid(x)) is one SiLU node; ADD of two activations is `add`; MAX_POOL_2D is `pool`; every
other op (CONCATENATION, SLICE, RESHAPE, TRANSPOSE, RESIZE, SOFTMAX, BATCH_MATMUL, ...) is an `other` node with the
TFLite op name, its shape taken from the file. Node names carry the TFLite op index (`conv2`, `silu4`, ...).

BMsemi's `Yolo26_INT8_mac/yolo26n_int8.tflite` (workload `bm_yolo26n_int8`): 413 TFLite ops -> 321 IR nodes, 0 IR
errors; 102 matrix layers (94 conv, 8 depthwise) with INT8 weights and per-channel scales. Its activations are float
(weight-only INT8). Each conv layer is compared with BMsemi's own `Yolo26n_full_model_spec.m`, matched by the TFLite op
index the spec names ("Parsed from CONV_2D op 2"). On the chip (A1, 4-bit cells, both X2 blocks):

| | |
|---|---|
| X2 tiles | 9,710 on 2 blocks: almost everything is reprogrammed every image |
| A1 schedule | no resident layer, round robin: 5.17e9 cycles = about 369 s per image at 14 MHz (one block: 736 s) |
| eFPGA blocks | engine + requant + add: 1961/2160 cells, 35/36 pins: fits |
| not costed | 196 nodes: 87 SiLU, 26 SLICE, 23 CONCATENATION, 22 RESHAPE, 19 TRANSPOSE, 4 BATCH_MATMUL, ... |

Programming is an upper bound (every cell once) and transfers between X2 and the fabric are not modelled (41 MB per
image cross between them if activations are INT8), so the real time depends on the ReRAM programming time and the host
link, both still open questions.

**Layer 0 on the X2 (`x2c eval yolo-layer0`, `verification/tflite_conv.py`).** The input of YOLO26n is pixel / 255, so
the pixel byte is the quantised activation (scale 1/255, zero point 0) and layer 0 is an exact INT8 x INT8 layer:
`acc = sum(pixel * w)`, `out = acc * w_scale / 255 + bias`. With BMsemi's bus image (bus_R/G/B_channel_640x640.txt)
and the real weights (16 x 3x3x3), the X2 simulator computes a sample of the 320 x 320 outputs (all 16 channels) with
signed inputs (pixel - 128, corrected with 128 x the column sums, as BMsemi's README does). Checks:
- X2 vs an independent NumPy integer conv: must be equal (0 different values);
- the float layer vs TFLite's own interpreter (`--with ai-edge-litert`): max difference about 1e-5;
- BMsemi's `layer0_weights.txt` (the INT8 weights) and `bias.txt` (int32 = round(bias x 255 / w_scale));
- BMsemi's saved `yolo26n_layer0_output.txt` is reported, not required to match: at the first output it says
  1.468755 where TFLite gives 16.602795 (their crossbar simulation, probably with ADC effects).

**Every conv of the FULLY INT8 model on the X2 (`x2c eval yolo-int8`, `verification/tflite_int8.py`).** BMsemi's
`Yolo26_INT8_mac/yolo26n_full_integer_quant.tflite` has INT8 weights AND activations (411 of 443 activation tensors
INT8 with a scale; input INT8, scale 1/255, zero point -128; output (1, 300, 6): the 300 final boxes, box selection
inside the graph). Its 96 CONV_2D and 6 DEPTHWISE_CONV_2D layers (two CONV_2D are grouped, 128 groups) are checked on
the TFLite interpreter's own input tensor of each layer:
- **the integer formula vs TFLite:** `acc = sum((x - zp_in) * w) + bias`, then TFLite's `MultiplyByQuantizedMultiplier`
  (double rounding) per channel, `+ zp_out`, clamp: **102/102 layers, all 17,505,600 INT8 outputs equal** (random input);
- **the X2 path with 4-bit cells** (inputs `u = x + 128`, `acc = sum(u * w) - (128 + zp_in) * sum(w) + bias`):
  102/102 layers exact at the sampled positions;
- **the 1-bit chip bytes** (x2c package's format) on the engine model: 102/102 exact; `--rtl 4` also replays 4 layers'
  bytes on the engine RTL with the chip repo's X2, all exact (including op 1, the first conv: 8 tiles, 352,697 cycles).
The target is TFLite's **reference** kernels. Its optimized and XNNPACK kernels round some outputs differently by 1
(97 and 9 of the 102 layers have at least one such value), so TFLite's own backends disagree with each other there.

**The whole model on our own code (`verification/tflite_exec.py`, part of `x2c eval yolo-int8`).** All 440 ops, the
338 that are not convolutions written as TFLite's reference kernels compute them in integers: MUL and BATCH_MATMUL
(`(a - zp_a)(b - zp_b)` requantized), ADD and SUB (both inputs `<< 20`, each scaled, summed, scaled), QUANTIZE
int8->int8, LOGISTIC (a 256-entry float32 table), SOFTMAX (a float32 exp table), and the data movement and index ops
(PAD with the zero point, STRIDED_SLICE, CONCATENATION, RESHAPE, TRANSPOSE, MAX_POOL_2D, RESIZE_NEAREST_NEIGHBOR,
REDUCE_MAX, TOPK_V2, GATHER, GATHER_ND, TILE, CAST, FLOOR_MOD, LESS). Results (random inputs):
- **op by op on TFLite's own inputs: every op exact**, except SOFTMAX now and then: TFLite computes it in float32,
  and how its sum rounds depends on how TFLite was compiled, so a value within 1e-4 of x.5 can round the other way.
  Measured on 24 runs of both SOFTMAX ops: 2 of 7,680,000 values, each off by 1 at such an edge (BMsemi's bus image:
  1 of 320,000). The check accepts a SOFTMAX difference only if it is +-1 AND at a rounding edge; anything else fails;
- **chained from the input with the 2 SOFTMAX outputs taken from TFLite (`anchor`): all 440 ops exact**, so every
  other op is proven end to end;
- the same with the 12 smallest conv layers computed WHOLE by the 1-bit chip bytes (or by the 4-bit X2 model):
  every tensor equal (`--chain-x2 N`, default 4);
- fully our own (our SOFTMAX too): the run reports how many of the 300 x 6 output values differ and whether the
  detections are the same (with the bus image one SOFTMAX edge value moves later tensors, so this is reported, not
  required).
Work split: X2 = the 102 convolutions; host = 338 ops (88 LOGISTIC + 92 MUL are the SiLUs, then the slicing,
concatenation, attention and box selection). The file's last QUANTIZE puts the boxes (0..1 coordinates), the scores
(0..1) and the class ids (0..79) on ONE scale (0.306), so its INT8 output keeps only about 4 levels of each box
coordinate and score: a property of this export, not of the chip.
Since G35/G36 this is deployed and run like any model: `x2c deploy --tflite` (every conv on the fast X2 model, the
chip bytes checked per layer), `x2c run` on new inputs and pictures ([deploy.md](deploy.md#any-int8-tflite-model-x2c-deploy---tflite-file-commandsdeploy_tflitepy)).
Still open: move the cheap host ops (SiLU table, ADD, requant) onto the eFPGA operators.

### Results (graphs built with `compiler.ir`)

| graph | baseline (resident + one streaming block) | chosen | latency cut |
|---|---|---|---|
| mini (5 layers, 16 tiles, no 1-tile layer) | 4,487,870 cycles | no resident, earliest_free | 47.3 % |
| with a 1-tile first layer (like features_0_0) | 1,802,066 (c0 resident) | no resident, round_robin | 27.5 % |

In the second case code chooses MORE programming per inference (887,680 vs 730,000 cycles) for LESS latency,
because the two blocks overlap it. The team's real tiny MobileNetV2 graph is tested by `test_real_tiny_mobilenetv2`
(needs BMsemi_Model): it checks legality and that the result is no slower than the baseline, not exact numbers. On that
graph A1's schedule gives about 254 ms per inference at 14 MHz, 46 % below a single block.

## A3: chip failures

A chip run that does not pass gets the same diagnosis as a demo run:
- the chain prints `likely cause [...]`, `fix:` and the second-opinion command, from the rules, with no LLM;
- `x2c agent a3 --target chip` asks the LLM, and code keeps its answer only if the rules support it.

### How it decides
1. **Evidence:** `collect_chip_evidence` reads only facts. Sources:
   - the stage results;
   - `chip_build/chain_<op>/flow_report.json` (failure stage and cause) and its `Makefile` (is the corrected multiplier map in use?);
   - `reports/chip_jobs/<op>/flow_console.log` error lines;
   - the netlist simulation log (mismatches, undefined outputs, whether every wrong vector has a negative input);
   - the number of MACC blocks in the netlist;
   - the timing facts.
2. **Rules:** `chip_rule_candidates` lists the causes those facts support.
3. **LLM:** picks from the chip menu. `decide()` accepts its answer only if the rules support it; otherwise
   the rules answer; if the rules know nothing, the answer is `unknown`.

### Chip causes
- **Real runs:**
  - `chip_python_module_missing`: every operator failed at `bitstream`.
  - `chip_signed_multiplier`: requant, 219 of 485 vectors wrong.
  - `chip_timing_not_met`: x2_engine_4bit at 11.2 MHz.
- **Real logs from chip examples:** `chip_pins_exceeded`, `chip_over_capacity`, `chip_synth_error`.
- **Real runs in a test environment:** `chip_tools_missing`, `chip_netlist_outputs_undefined`, `chip_sim_not_finished`.
- **From the chain's own messages and checks:** `chip_multiplier_setting_changed`, `chip_bitstream_audit_failed`,
  `chip_flow_crashed`, `chip_flow_tool_error`, `chip_wrapper_check_failed`, `chip_netlist_differs`, `chip_repo_modified`.
- **Shared with the demo:** `yosys_missing`, `llm_key_missing`, `rtl_not_verified`, `ubuntu_not_answering`.

Each cause's `seen` field says which of these applies.

The tests use four REAL chip-chain failures, recorded by breaking one thing at a time in a test environment
(`tests/fixtures/chip_debug/`):

| case | what was broken | named as |
|---|---|---|
| env_tools_missing | the chip Python without fasm | chip_tools_missing |
| flow_python_missing | the Makefile's python3 without fasm | chip_python_module_missing |
| sim_signed_multiplier | the repo's unsigned multiplier map | chip_signed_multiplier |
| sim_outputs_undefined | the repo's IOBUF sim model | chip_netlist_outputs_undefined |

### Automatic repair: `x2c chain --repair N` (`agents/repair.py`)
The feedback lane, closed where the fix is mechanical. After a run that does not pass, A3 names the cause (the agent
with `--a3-llm`, default the rule stand-in: free; its answer counts only if the evidence rules support it). Then:

| cause | repair | runs again from |
|---|---|---|
| `rtl_not_verified` | A2 writes new Verilog (`regen_rtl`), judged by the same checks | rtl |
| `ubuntu_died_during_run` | run the stage that was cut short again | that stage |
| `bitstream_not_loaded` | rebuild and copy the bitstream | flow |
| `chip_flow_crashed` | run the chip flow again | flow |
| `chip_sim_not_finished` | run the netlist simulation again | sim |
| `timing_not_met`, `chip_timing_not_met` | none: the clock target is a design decision | - |
| every other cause, and `unknown` | none: it prints the known fix for a person | - |

Guards: at most N repairs per operator (0..5; the pipeline uses 2); the same repair for the same cause never runs
twice (if the cause came back, the repair did not help); a repair never edits a check, the golden model or a test.
The report keeps every attempt (`results[].repair`: cause, who named it, action, verdict after). With
`--llm openrouter` the `regen_rtl` repair calls the paid model for A2, the same as `--regen-rtl`.

### Self-repair of deployed bundles: `x2c run --repair N` (`agents/bundle_repair.py`)
The same lane for the stages after deploy (on by default, N = 2; `--repair 0` turns it off). A failed run is
diagnosed from its evidence (the bundle's files, the error, `run_report.json`) and only a mechanical cause is fixed:

| cause | evidence | repair |
|---|---|---|
| `package_missing` | `chip_program/cells.npz` absent | `x2c package` with the arguments the bundle recorded |
| `bundle_incomplete` | a bundle file absent | `x2c deploy` again, recorded arguments |
| `model_file_changed` | the `.tflite` SHA-256 differs from the deploy's | `x2c deploy --tflite` again |
| `engine_sim_not_finished` | the RTL replay wrote no result | the run again |
| `bundle_format_old`, `model_file_missing`, `tool_missing` | no recorded arguments / the file moved / Pillow, TFLite or Icarus absent | stops with the exact command |
| `numbers_wrong` | the run finished and a step is not exact | stops: the first wrong step, and `x2c fix` for a code bug on the X2 path |

Every bundle now records how it was made (`deploy_args` in `report.json` / `manifest.json`, `package_args` in
`chip_program/manifest.json`, `bundle_format` 2), so a repair re-runs exactly the original command. The guards of the
chain repairs apply: at most N repairs, never the same repair twice for the same cause, and nothing that judges a
result is edited. Tested by breaking bundles on purpose (cells deleted, `host_program.json` deleted, a wrong engine,
a missing tool, a changed model file, an old bundle): the first two are repaired and end exact; the others stop.

### A3 in `x2c deploy` (`verification/deploy_debug.py`)
When a deploy step is not exact (the X2 result differs from `expected.npz`), A3 runs by itself (`--a3-llm`, default
the rule stand-in: free) and the deploy prints the root cause and its known fix. Nothing is changed or re-run.
- **Which layer:** every X2 layer is re-run on its GOLDEN input, in order, up to the first wrong output; the first one
  whose X2 sums are wrong is the one A3 looks at. Requantisation can hide an error (a +7 offset is rounded away in
  DeepGate's first layers and shows only at fc2): the report then says so.
- **Where:** X2 sums wrong -> the X2 path (packing, adapter, simulator, mapping); sums right but the INT8 output wrong
  -> the epilogue (bias, shift, clamp); a host step (add, pool) -> its own output.
- **Evidence:** `reports/deploy_debug_report.json`, in the format A3's tools read: expected and actual matrices
  (channels x positions), so the same failure classifier names the pattern.
- **Checked** with bugs injected into the X2 path of DeepGate: a flipped sign, a constant offset and a scale are each
  named (`output_sign_inverted`, `constant_offset`, `output_scaled`); one dropped channel is honestly `unknown`
  (the evidence names the channel).
These are code bugs: the fix agent below proposes the code change on a branch, and a person merges it.

**Known limit.** A3 runs when a step of the 4-bit X2 path is not exact. A bug that every layer's requantization
rounds away passes those steps and is caught only by the bundle replay: the deploy then says DEPLOYMENT FAILED with no
named cause. Example: the `offset` demo bug on the public DeepGate stand-in (`tests/fixtures/ir_public/mlp_chain.json`);
on the team's DeepGate graph the same bug reaches a step and A3 names `constant_offset`.

### The fix agent: `x2c fix` (`agents/fix_agent.py`)
The last step of the feedback lane, for code bugs. It runs the deploy in a separate git worktree (`.x2c_fix/`, branch
`fix/<workload>-<time>`), takes A3's cause and evidence, and lets a model read the code and edit **only the X2 path**
(`x2_pack.py`, `chip_x2.py`, `x2_adapter.py`). Code, not the model, decides:
1. after the run, `git diff` may name only those files (the golden model `int8_net.py`, the checkers, the agents and
   the tests can never be changed: a fix that makes a check pass by changing the check is impossible);
2. the deploy of the failing workload must be VERIFIED again, and the X2-path tests must pass, both run in the worktree;
3. only then is the fix committed (the message names the cause and the checks) and the branch pushed; you open the
   pull request and merge it. A fix that fails any check is thrown away with its worktree.

| command | model | cost |
|---|---|---|
| `x2c fix --workload deepgate --demo-bug sign` | stand-in that knows only the demo bugs | free |
| `x2c fix --workload deepgate --demo-bug sign --llm openrouter` | real model on a known bug (never pushed) | paid, capped |
| `x2c fix --workload deepgate --llm openrouter` | real model on a real failing deploy | paid, capped |

`--demo-bug sign|offset` puts a known bug into the worktree only (a flipped sign or +7 in `x2_pack.recombine`) and
never pushes, so the whole loop can be watched without breaking anything. Tested on throw-away clones: both demo bugs
are named by A3 and undone; a real committed bug is fixed and pushed to its own branch while main stays untouched; edits
to tests or the golden model, paths with `..` and reads outside the allowed folders are refused; an exact deploy needs
no fix.

## A4: the verification agent on the chip

The verification agent reports the chip work, the same way it reports the benchmark. The LLM chooses tools;
code does the work and computes every number.

| tool | what it does | runs anything? |
|---|---|---|
| `chip_status` | chain verdicts; each chip design's build (logic cells, X2 blocks, pins, V0 audit, nextpnr Fmax vs the 14 MHz project clock); the two-block engine check; real-layer end-to-end results; X2 facts and which are still missing | no, reads reports; a missing report is shown with the command that makes it |
| `chip_schedule` | the baseline vs the best X2 schedule for the real tiny MobileNetV2, in cycles and µs | Python only, about a second |
| `run_chip_layers` | the 4-bit end-to-end check of all 17 real layers in Python (assumed cell rule); `positions` 1–16 | Python only; writes `reports/chip_layer_e2e/report.json` |

When any chip tool was used, `run_agent` adds `verified_chip_facts`. That block is `chip_status()` recomputed by code at
the end, so an LLM that overclaims ("verified on silicon") can't change it.
