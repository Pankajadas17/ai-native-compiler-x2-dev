"""
The fix agent: when a deploy is not exact, change the X2-path code until it is, on a new branch you review and merge.

    x2c fix --workload deepgate --llm openrouter         # real model: it writes the fix (PAID, capped per task)
    x2c fix --workload deepgate --demo-bug sign          # free: put a known bug in a throw-away workspace and watch
                                                         #       the stand-in find and undo it (never pushed)
    x2c fix --workload deepgate --demo-bug sign --llm openrouter   # the same demo with the real model (PAID)

Steps (agents/fix_agent.py): a git worktree of HEAD on branch fix/<workload>-<time> in .x2c_fix/ -> the deploy runs
there -> A3 names the cause -> the agent reads the code and edits ONLY the X2 path (x2_pack.py, chip_x2.py,
x2_adapter.py) -> code checks: only allowed files changed, the deploy is VERIFIED again, the X2-path tests pass ->
commit + push the branch (--no-push keeps it local) -> you open the pull request and merge it. Nothing reaches main
by itself, and a fix that does not pass every check is thrown away.
Report: reports/fix_report.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

from x2c import paths
from x2c.agents import fix_agent as fa

KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload", choices=["deepgate", "mnist", "mobilenetv2"], required=True)
    ap.add_argument("--llm", choices=["mock", "groq", "openrouter"], default="mock",
                    help="who writes the fix (mock = a stand-in that knows only the demo bugs: free)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--demo-bug", choices=sorted(fa.DEMO_BUGS), default=None,
                    help="put this known bug into the workspace first (demo; never pushed)")
    ap.add_argument("--no-push", action="store_true", help="commit the fix on its branch but do not push it")
    ap.add_argument("--keep", action="store_true", help="keep the workspace folder (.x2c_fix/...) afterwards")
    ap.add_argument("--max-checks", type=int, default=3, help="how often the agent may run the checks")
    ap.add_argument("--ir", default=None, help="deploy with this IR file (no BMsemi_Model)")
    ap.add_argument("--synthetic", action="store_true", help="deploy with stand-in data (no BMsemi_Model)")
    a = ap.parse_args(argv)
    if a.llm in KEYS and not os.environ.get(KEYS[a.llm]):
        from x2c.agents.llm_client import key_missing
        sys.exit(key_missing(KEYS[a.llm]))
    if a.llm == "mock" and not a.demo_bug:
        print("note: --llm mock knows only the demo bugs; for a real bug use --llm openrouter (paid)")
    if a.llm == "openrouter":
        from x2c.agents.harness import OpenRouter
        llm = OpenRouter(model=a.model)
    elif a.llm == "groq":
        from x2c.agents.llm_client import GroqLLM
        llm = GroqLLM(model=a.model)
    else:
        llm = fa.MockFixLLM()
    extra = (["--ir", str(Path(a.ir).resolve())] if a.ir else []) + (["--synthetic"] if a.synthetic else [])
    print(f"FIX AGENT  workload={a.workload}  llm={a.llm}" + (" (stand-in: NOT a real model)" if a.llm == "mock" else "")
          + (f"  demo bug={a.demo_bug}" if a.demo_bug else ""))
    rec = fa.fix(a.workload, llm, demo_bug=a.demo_bug, deploy_extra=extra, push=not a.no_push,
                 max_checks=a.max_checks, keep=a.keep)
    ag = rec.get("agent") or {}
    if ag:
        print(f"  agent: {ag.get('stopped')} after {ag.get('steps')} tool calls, {rec.get('checks_used')} check run(s)"
              + (f" | model {ag['model']}" if ag.get("model") else "") + (f" | cost ${ag['cost_usd']:.3f}" if ag.get("cost_usd") else "")
              + (f" | llm error: {ag['llm_error'][:120]}" if ag.get("llm_error") else ""))
        if (ag.get("answer") or {}).get("summary"):
            print(f"  agent says (checked by code above, wording unchecked): {ag['answer']['summary'][:300]}")
    for e in rec.get("edits", []):
        print(f"  edit {e['path']}:\n    - {e['old'].strip()[:160]}\n    + {e['new'].strip()[:160]}")
    print(f"RESULT: {rec.get('status')}")
    out = paths.ROOT / "reports"
    out.mkdir(exist_ok=True)
    (out / "fix_report.json").write_text(json.dumps(rec, indent=2, default=str), encoding="utf-8")
    print("report: reports/fix_report.json")
    return 0 if rec.get("status") in ("fixed_pushed", "fixed_local", "fixed_demo", "nothing_to_fix") else 1


if __name__ == "__main__":
    sys.exit(main())
