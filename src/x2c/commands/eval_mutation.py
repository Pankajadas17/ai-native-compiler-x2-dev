"""
Mutation testing of the RTL checker: bugs nobody picked.   x2c eval mutation [--op OP] [--no-prove]

Every single small change a rule can make to the reference Verilog of each A2 design (the 4 fabric operators and the
bench designs alu8, mac8, fifo4x8: an operator, a constant, a bit index, a condition, signedness, an if that is never
taken) is generated automatically and judged by code:
  killed      the checker's test vectors catch it                       -> good
  missed      the vectors pass, but Yosys SAT finds an input where it is wrong   -> a gap in OUR tests (shown with that input)
  equivalent  SAT proves it behaves the same for every input             -> not a bug, left out
              (clocked designs: every input sequence for 10 cycles from reset: a BOUNDED proof)
  invalid     does not compile / wrong ports                            -> not a behaviour bug, left out
  unproven    vectors pass, SAT gave no verdict                         -> counted as missed
score = killed / (killed + missed + unproven). Free: no model, no key. Exit code 1 when anything is missed.
Report: reports/mutation_report.json and reports/mutation_report.md
"""
import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

from x2c.verification import mutation as mu
from x2c.verification.rtl_bench import BENCH_OPS
from x2c.verification.rtl_check import OPS

CLASSES = ("killed", "missed", "unproven", "equivalent", "invalid")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--op", choices=sorted(OPS) + sorted(BENCH_OPS), action="append",
                    help="only this operator or design (repeatable)")
    ap.add_argument("--no-prove", action="store_true", help="skip the SAT step (survivors then count as unproven)")
    a = ap.parse_args(argv)
    t0 = time.time()

    def progress(op, i, row):
        print(f"  {op:15} #{i:<3} {row['class']:10} {row['rule']:24} {row['line'][:70]}", flush=True)
    print("mutation testing of the RTL checker (free: no model)")
    res = mu.run(ops=a.op, prove=not a.no_prove, progress=progress)

    lines = [f"{'design':15}  {'mutants':>7}  " + "  ".join(f"{c:>10}" for c in CLASSES) + f"  {'score':>6}"]
    total = Counter()
    for op, rows in res.items():
        c = Counter(r["class"] for r in rows)
        total.update(c)
        sc = mu.score(rows)
        lines.append(f"{op:15}  {len(rows):>7}  " + "  ".join(f"{c[k]:>10}" for k in CLASSES)
                     + f"  {(f'{sc:.0%}' if sc is not None else '-'):>6}")
    all_rows = [r for rows in res.values() for r in rows]
    sc = mu.score(all_rows)
    lines.append(f"{'TOTAL':15}  {len(all_rows):>7}  " + "  ".join(f"{total[k]:>10}" for k in CLASSES)
                 + f"  {(f'{sc:.0%}' if sc is not None else '-'):>6}")
    print("\n" + "\n".join(lines))
    gaps = [(op, r) for op, rows in res.items() for r in rows if r["class"] in ("missed", "unproven")]
    if gaps:
        print("\nbugs the test vectors MISSED (add a vector for each):")
        for op, r in gaps:
            print(f"  {op}: {r['line']}  -> {r.get('counterexample') or r['why']}")
    else:
        print("\nevery mutant that changes behaviour was caught by the test vectors")
    print(f"[evidence level: {mu.EVIDENCE_LEVEL}] {time.time() - t0:.0f}s")

    out = Path("reports")
    out.mkdir(exist_ok=True)
    summary = {"score": sc, "counts": dict(total), "mutants": len(all_rows), "evidence_level": mu.EVIDENCE_LEVEL,
               "per_operator": {op: {"score": mu.score(rows), "counts": dict(Counter(r["class"] for r in rows)),
                                     "mutants": rows} for op, rows in res.items()}}
    (out / "mutation_report.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    (out / "mutation_report.md").write_text(
        "# Mutation testing of the RTL checker\n\n```text\n" + "\n".join(lines) + "\n```\n\n"
        + ("Missed:\n" + "".join(f"- {op}: `{r['line']}` -> {r.get('counterexample') or r['why']}\n" for op, r in gaps)
           if gaps else "Every mutant that changes behaviour was caught.\n")
        + f"\nEvidence level: {mu.EVIDENCE_LEVEL}\n", encoding="utf-8")
    print("report: reports/mutation_report.md")
    return 1 if gaps else 0


if __name__ == "__main__":
    sys.exit(main())
