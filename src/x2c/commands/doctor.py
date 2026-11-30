"""Commands: doctor_env, doctor_llm (one function per command: main_<name>)."""
import argparse
import os
import sys
import time
from x2c.agents.llm import GroqLLM
from x2c.agents.llm import LLMUnavailable


def help_requested(doc):
    """`x2c doctor env --help` prints the text and stops before anything runs."""
    if any(a in ("-h", "--help") for a in sys.argv[1:]):
        print((doc or "").strip())
        sys.exit(0)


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
    if not (paths.BMSEMI / "bm_models" / "core" / "pe.py").exists():
        print("PROBLEM: BMsemi_Model folder not found inside the project folder. Clone it (see README)."); sys.exit(1)
    import numpy as np
    from x2c.verification.x2_checks import x2_matmul_report__x2_adapter as x2_matmul_report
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


# ====================================================================================================
# x2c bmsemi: which commit of the team's repository is used, and moving the pin
# ====================================================================================================
_DOC_bmsemi = """x2c bmsemi status | pin latest | pin COMMIT

  status       the pinned commit (specifications/external_repos.json), the clone's commit, the team's newest commit
  pin latest   pin the team's newest commit (do this after a GitHub run with bmsemi = latest passed)
  pin COMMIT   pin that commit (full 40-character id)
Pinned results can be repeated exactly; GitHub's Run workflow form can also use the newest commit (bmsemi = latest)
without changing the pin. Every report records the BMsemi_Model commit it used."""


def _git(*args):
    import subprocess
    r = subprocess.run(["git", *args], capture_output=True, text=True)
    return r.stdout.strip() if r.returncode == 0 else None


def bmsemi_commits():
    """{pinned, clone, latest, remote}: latest needs the network (None without it)."""
    import json
    from x2c import paths
    spec = json.loads(paths.EXTERNAL_REPOS.read_text())["BMsemi_Model"]
    clone = _git("-C", str(paths.BMSEMI), "rev-parse", "HEAD") if paths.BMSEMI.is_dir() else None
    remote = _git("ls-remote", spec["remote"], "HEAD")
    return {"pinned": spec["commit"], "clone": clone, "latest": remote.split()[0] if remote else None, "remote": spec["remote"]}


def main_bmsemi(argv=None):
    import json
    import re
    from x2c import paths
    ap = argparse.ArgumentParser(prog="x2c bmsemi", description=_DOC_bmsemi, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("action", choices=["status", "pin"])
    ap.add_argument("commit", nargs="?", help="pin: 'latest' or a 40-character commit id")
    a = ap.parse_args(argv)
    c = bmsemi_commits()
    if a.action == "status":
        print(f"pinned : {c['pinned']}  (specifications/external_repos.json)")
        print(f"clone  : {c['clone'] or 'no BMsemi_Model folder here'}" + ("" if c["clone"] in (None, c["pinned"]) else "   <- differs from the pin"))
        print(f"latest : {c['latest'] or 'unknown (no network)'}" + ("   <- newer than the pin" if c["latest"] and c["latest"] != c["pinned"] else ""))
        return 0
    want = c["latest"] if a.commit == "latest" else a.commit
    if not want or not re.fullmatch(r"[0-9a-f]{40}", want):
        raise SystemExit("pin: give 'latest' (needs the network) or a full 40-character commit id")
    data = json.loads(paths.EXTERNAL_REPOS.read_text())
    old = data["BMsemi_Model"]["commit"]
    data["BMsemi_Model"]["commit"] = want
    paths.EXTERNAL_REPOS.write_text(json.dumps(data, indent=1) + "\n")
    print(f"BMsemi_Model pin: {old} -> {want}" + ("  (unchanged)" if old == want else ""))
    print("next: commit and push specifications/external_repos.json; GitHub runs then use this commit. Your own clone: "
          f"git -C BMsemi_Model fetch origin {want} && git -C BMsemi_Model checkout {want}")
    return 0
