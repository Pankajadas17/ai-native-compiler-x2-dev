"""x2c block: generate (and check) the eFPGA block for each ADD / SUB of a model that needs rescaling.

A verified reference, NOT connected to the engine: the host does these ADDs about 100 times faster (docs/guide.md).

    x2c block yolo26n                      # write the Verilog of every such ADD / SUB (fast, no check)
    x2c block yolo26n --verify             # also check each one on all 65,536 input pairs with Yosys (about 1 min each)
    x2c block yolo26n --op 18 --verify     # one op
    x2c block path/to/model.tflite
    x2c block yolo26n --shared             # G100: ONE shared block (hardware/rtl/add8_rescale_shared.v), each layer's
                                           #   numbers loaded as data, simulated on all 65,536 pairs (Icarus, ~7 s each)

Why: an INT8 ADD's inputs usually have different scales, so a plain saturating add is wrong; the
host does it as TFLite does. The block is TFLite's own integer arithmetic with that layer's numbers baked in
(src/x2c/compiler/add8_rescale.py). --verify: Yosys evaluates the Verilog on every input pair against TFLite's
arithmetic, a complete check for that layer's numbers.
Output: reports/blocks/<model>/add8_rescale_op<N>.v, and summary.json (with --verify: each op's result).
"""
import argparse
import json
import time
from pathlib import Path


def rescaling_adds(g):
    from x2c.verification import tflite as T
    out = []
    for op in g.ops:
        if op.type not in ("ADD", "SUB") or g.tensors[op.outputs[0]].dtype != "int8":
            continue
        q = [T._q(g, i) if len(g.tensors[i].scale or []) else None for i in list(op.inputs[:2]) + [op.outputs[0]]]
        if None not in q and len(set(q)) > 1:
            out.append(op)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(prog="x2c block", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a team model name (yolo26n) or a fully INT8 .tflite path")
    ap.add_argument("--op", type=int, default=None, help="only this op number (as in x2c coverage)")
    ap.add_argument("--verify", action="store_true", help="check every block on all 65,536 input pairs (Yosys)")
    ap.add_argument("--shared", action="store_true", help="simulate the ONE shared block with each layer's numbers "
                    "loaded (all 65,536 pairs, needs Icarus Verilog); writes each layer's 21 load bytes")
    ap.add_argument("--out", default=None, help="folder (default reports/blocks/<model>)")
    a = ap.parse_args(argv)
    from x2c.commands.coverage import _resolve
    import x2c.frontend.sources as tflite_model
    from x2c.compiler import add8_rescale as R
    path, name = _resolve(a.model)
    g = tflite_model.load(str(path))
    ops = rescaling_adds(g)
    if a.op is not None:
        ops = [o for o in ops if o.index == a.op]
        if not ops:
            raise SystemExit(f"op {a.op} is not an INT8 ADD / SUB that needs rescaling (see x2c coverage {a.model})")
    out = Path(a.out or f"reports/blocks/{name}")
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for op in ops:
        p = R.params_from_op(g, op)
        f = out / f"add8_rescale_op{op.index}.v"
        f.write_text(R.verilog(p))
        row = {"op": op.index, "type": op.type, "file": f.name, "params": p}
        if a.shared:
            why = R.shared_unsupported(p)
            if why:
                row.update(shared="unsupported", shared_why=why)
            else:
                s = R.simulate_shared(p)
                row.update(shared=s["status"], shared_load_bytes=R.shared_load_bytes(p), shared_max_clocks=s["max_clocks"],
                           shared_mismatches=s["mismatches"])
        if a.verify:
            t = time.time()
            r = R.verify(p)
            row.update(status=r["status"], vectors=r.get("vectors"), errors=r.get("errors"), seconds=round(time.time() - t))
        rows.append(row)
        print(f"op {op.index:4} {op.type}: {f}" + (f"  {row['status'].upper()} on {row['vectors']} input pairs" if a.verify else "")
              + (f"  shared block: {row['shared'].upper()}" + (f" ({row['shared_max_clocks']} clocks max)" if row.get('shared_max_clocks') else
                 f" ({row.get('shared_why')})" if row.get('shared_why') else "") if a.shared else ""), flush=True)
    summary = {"model": name, "blocks": len(rows), "verified": a.verify,
               "all_pass": all(r.get("status") == "pass" for r in rows) if a.verify else None,
               "shared_all_pass": all(r.get("shared") == "pass" for r in rows) if a.shared else None, "ops": rows,
               "evidence": "Yosys evaluation of every input pair vs TFLite's integer ADD (with --verify); NOT size, "
                           "timing, the configured fabric or silicon"}
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"{len(rows)} block(s) in {out}" + (f": {'ALL PASS' if summary['all_pass'] else 'SOME FAILED'}" if a.verify else "")
          + (f"; shared block: {'ALL PASS' if summary['shared_all_pass'] else 'NOT ALL'}" if a.shared else ""))
    ok = (not a.verify or summary["all_pass"]) and (not a.shared or summary["shared_all_pass"])
    return 0 if ok else 1
