"""Commands: doctor_env, doctor_llm (one function per command: main_<name>)."""
import argparse
import os
import sys
import time
from x2c.agents.llm import GroqLLM
from x2c.agents.llm import LLMUnavailable
from x2c.script_help import help_requested


# ====================================================================================================
# x2c doctor_env
# ====================================================================================================
_DOC_env = "Run this FIRST. It proves you are talking to the real X2 simulator (not a stand-in)."

def main_env(argv=None):
    help_requested(_DOC_env)
    from x2c import paths
    import sys
    root = paths.ROOT
    print("Python:", sys.version.split()[0])
    if (root / "bm_models").exists():
        print("PROBLEM: a local 'bm_models' folder exists next to this file. Rename/delete it."); sys.exit(1)
    if not (root / "BMsemi_Model" / "bm_models" / "core" / "pe.py").exists():
        print("PROBLEM: BMsemi_Model folder not found inside the project folder. Clone it (see README)."); sys.exit(1)
    import numpy as np
    from x2c.bmsemi.x2_adapter import x2_matmul_report
    import BMsemi_Model.bm_models.core.pe as pe
    print("Simulator file:", pe.__file__)
    r = x2_matmul_report(np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]]))
    print("2x2 output   :", r["output"].tolist(), "(expected [[19, 22], [43, 50]])")
    print("cycles       :", r["total_cycles"], "(the real simulator reports ~492 per pass; a stand-in would show 8)")
    print("backend      :", r["backend"], "| physical_hardware:", r["physical_hardware"])
    ok = r["output"].tolist() == [[19.0, 22.0], [43.0, 50.0]] and r["total_cycles"] > 100
    print("ENVIRONMENT OK" if ok else "ENVIRONMENT PROBLEM"); sys.exit(0 if ok else 1)


# ====================================================================================================
# x2c doctor_llm
# ====================================================================================================
_DOC_llm = "Quick connectivity check (a few seconds): does the LLM answer, with which model, how fast?\n   x2c doctor llm [--llm openrouter|groq] [--model NAME]\nopenrouter goes through OpenAI's Agents SDK (the agents' main path) and costs one small request."

def main_llm(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm", choices=["openrouter", "groq"], default="openrouter")
    ap.add_argument("--model", default=None)
    a = ap.parse_args(argv)
    key = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}[a.llm]
    if not os.environ.get(key):
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(key, mock=False))
    t = time.time()
    if a.llm == "openrouter":
        import x2c.agents.llm as harness
        spec = harness.OpenRouter(model=a.model, groq_fallback=False)
        print("config:", spec.describe(), flush=True)
        print("asking ...", flush=True)
        run = harness.converse(spec, "You are a connectivity check.", "Reply with the single word OK.", [], None, max_model_calls=2)
        if run["llm_error"]:
            sys.exit(f"FAILED after {time.time() - t:.0f}s: {run['llm_error']}")
        print(f"answered by {run['model']} in {time.time() - t:.1f}s -> {run['text'][:60]!r}"
              + (f" (cost ${run['cost_usd']:.4f})" if run.get("cost_usd") else ""))
        sys.exit(0)
    llm = GroqLLM(model=a.model)
    llm.time_budget_s = 40
    print("config:", llm.describe(), flush=True)
    print("asking ...", flush=True)
    try:
        act = llm.start("Reply with the single word OK.", [{"name": "noop", "description": "unused", "input_schema": {"type": "object", "properties": {}}}])
    except LLMUnavailable as e:
        sys.exit(f"FAILED after {time.time() - t:.0f}s: {e}")
    print(f"answered by {llm.model_used} in {time.time() - t:.1f}s -> {act.kind}: {act.text[:60]!r}")
