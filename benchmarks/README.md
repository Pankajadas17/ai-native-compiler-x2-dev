# A1-A4 model benchmark

Six models, the same 67 tasks, graded by code (golden models, Yosys, Icarus). Simulation only, not silicon.

| Model | Where | Provider |
|---|---|---|
| Nemotron 3 Ultra | GitHub Actions | OpenRouter |
| GPT-OSS-120B | GitHub Actions | OpenRouter (or Groq) |
| Qwen3-Coder-30B | GitHub Actions | OpenRouter (or Alibaba DashScope) |
| CodeV-R1-7B, SiliconMind-V1 Qwen3-8B, GPT-OSS-20B (experimental) | Colab T4 | llama.cpp, 4-bit (Q4_K_M) |

## Tasks

| Agent | Tasks |
|---|---|
| A1 | tile arithmetic (4), YOLO26n layer 1 read from the team's mapping file (1), mapping plans of the team workloads (3) |
| A2 | RTL with tools (8), RTL as plain text (8) |
| A3 | repair with tools (8), repair as plain text (8), name the bug class (8), diagnose a failing X2 report (8) |
| A4 | test plan (1), test inputs (3), Verilog testbench (4), assertions (3) |

- **Compile**: Yosys (or Icarus for testbenches) accepts it. **Sim**: matches the golden model. **Formal**: Yosys SAT
  proves it equal to the reference for all inputs (combinational operators only).
- Assertions are *immediate* assertions. Concurrent SystemVerilog assertions are not supported by open-source Yosys.
- Tool-based tasks need a model that can call tools. Compare the Verilog-specialised models mainly on plain-text tasks.

## GitHub Actions (workflow `llm_benchmark`)

Secret: `OPENROUTER_API_KEY` (all three hosted models use it by default). Optional: `DASHSCOPE_API_KEY` (provider
`qwen3-coder-30b=dashscope`; for another region set the repository variable `DASHSCOPE_BASE_URL`) and `GROQ_API_KEY`
(`gpt-oss-120b=groq`).

1. `mode = mock`: free, checks the harness.
2. `mode = preflight`: free, checks keys and model IDs and prints the cost estimate. It does not try inference.
3. `mode = paid`, `confirm = APPROVE`: real calls. Total cap $3 (estimate based), $1 per model.

## Colab

Open `benchmarks/colab_benchmark.ipynb` in Colab, choose a T4 GPU, run the cells. Results go to Google Drive and a
re-run resumes. Set `COMMIT` to the GitHub run's commit, or the results cannot be merged.

## Merge

Download the Actions artifact and the three Drive folders, then:

    uv run --all-extras python benchmarks/agent_benchmark.py --merge ART DRIVE/codev-r1-7b \
        DRIVE/siliconmind-v1-qwen3-8b DRIVE/gpt-oss-20b --out merged

The merge refuses runs whose code, tasks or settings differ. `merged/summary.md` is the comparison.

## Result files

`summary.md`, `results.csv` (model x agent), `results.json` and `task_results/` (one record per task: model, model_id,
provider, environment, compile, sim, formal, score, seconds, tokens, cost, status), `metrics.json`, `run_config.json`,
`environment.txt`, `raw_logs/`, and for Colab `local_run.json` (GPU memory, quantization, revisions).

`failures/` holds one readable log for every task that did not pass (any agent, any model, any repeat), with
`failures/INDEX.md` listing them with the reason. Each log has the prompt, every model reply and tool call, the
code that was graded, and the checker verdict (for RTL: each wrong value with expected, got and the inputs that
led to it). Merged runs (`--merge`) get the same folder. For a run made before this folder existed, start
llm_benchmark with mode = logs and from_run = that run's ID (free, no model calls).

## Reproducibility limits

Temperature is 0, but hosted providers do not promise identical output, and OpenRouter may pick different hosts.
