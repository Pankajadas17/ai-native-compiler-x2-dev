"""Print the FIFO evidence from a benchmark artifact: what each model wrote and what the checker said.
    python3 benchmarks/fifo_logs.py <unzipped artifact folder>"""
import json, sys
from pathlib import Path

root = Path(sys.argv[1])
for f in sorted((root / "raw_logs").glob("*fifo*.json")):
    res = json.loads((root / "task_results" / (f.stem + "__r0.json")).read_text())
    print(f"\n{'=' * 100}\n{res['model']}  {res['task']}  status={res['status']}  passed={res['passed']}  detail={res['detail']}")
    for e in json.loads(f.read_text()):
        if "tool" in e and e["tool"] in ("submit_verilog", "check_verilog"):
            print(f"--- model called {e['tool']}; checker answered: {json.dumps(e['result'], default=str)[:1500]}")
        if "checker_verdict" in e:
            print(f"--- checker verdict: {json.dumps(e['checker_verdict'], default=str)[:2500]}")
        if "graded_code" in e:
            print("--- code that was graded:\n" + e["graded_code"][:3000])
