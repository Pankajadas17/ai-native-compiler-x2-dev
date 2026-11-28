"""
Mutation testing of the compiler's own Python: plant one small bug at a time, do the tests notice?

    uv run --with pillow x2c eval code-mutants                      # all modules (about 1 h on 2 cores)
    uv run --with pillow x2c eval code-mutants --module x2_fast     # one module (repeat --module for more)
    uv run --with pillow x2c eval code-mutants --strict             # exit 1 if any bug is neither caught nor explained

For each module below, every single-change mutant (verification/pymutation.py: a flipped comparison, + for -, a
constant +-1, a dropped minus, a negated condition, ...) is written into a throwaway copy of the project and that
module's tests run there. A failing test = the bug is CAUGHT. A mutant the tests miss must be EXPLAINED in
tests/mutation_equivalent.json (why the change cannot alter a result: a branch that cannot be reached, progress text,
a timing estimate, ...); anything else is a SURVIVOR, i.e. a missing test.
Score = caught / (mutants - explained). Free: no API key, no network. Report: reports/code_mutants/report.json
Modules: x2_fast (fast engine model), chip_program (chip bytes), tflite_exec (INT8 executor), tflite_int8 (INT8 convs),
bundle_repair (self-repair of deployed bundles), media (images in, pictures out), epilogue (the conv epilogue's
arithmetic: requant + table).
"""
import argparse
import json
import sys
import time

from x2c import paths
from x2c.verification import module_mutation as mm

OUT = paths.ROOT / "reports" / "code_mutants"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", action="append", choices=sorted(mm.MODULES), help="default: all")
    ap.add_argument("--jobs", type=int, default=None, help="copies tested in parallel (default: cores, at most 8)")
    ap.add_argument("--max", type=int, default=None, help="only the first N mutants per module (a quick look)")
    ap.add_argument("--strict", action="store_true", help="exit 1 if any mutant survived")
    ap.add_argument("--out", default=str(OUT / "report.json"))
    a = ap.parse_args(argv)
    mods = a.module or list(mm.MODULES)
    t0 = time.time()
    rows = {}
    for m in mods:
        print(f"{m}:", flush=True)
        rows[m] = mm.run(m, jobs=a.jobs, max_mutants=a.max, say=lambda s: print(s, flush=True))
    print(f"\n{'module':14s} {'mutants':>7s} {'caught':>7s} {'explained':>9s} {'survived':>8s} {'score':>7s}")
    for m, r in rows.items():
        print(f"{m:14s} {r['mutants']:7d} {r['caught']:7d} {r['explained']:9d} {r['survived']:8d} {r['score_percent']:6.1f}%")
        for s in r["survivors"][:20]:
            print(f"    survived  {s['key'][:110]}")
        if len(r["survivors"]) > 20:
            print(f"    ... {len(r['survivors']) - 20} more in the report")
    total = {k: sum(r[k] for r in rows.values()) for k in ("mutants", "caught", "explained", "survived")}
    total["score_percent"] = round(100 * total["caught"] / max(1, total["mutants"] - total["explained"]), 1)
    rep = {"modules": rows, "total": total, "seconds": round(time.time() - t0, 1),
           "evidence": "the project's own pytest suites on mutated copies of the source; NOT a proof of correctness"}
    from pathlib import Path
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\ntotal: {total['caught']} of {total['mutants'] - total['explained']} caught ({total['score_percent']}%), "
          f"{total['explained']} explained, {total['survived']} survived  ->  {out}")
    return 1 if a.strict and total["survived"] else 0


if __name__ == "__main__":
    sys.exit(main())
