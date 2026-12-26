"""x2c coverage: where every operation of an INT8 .tflite model runs on the BM Labs chip.

    x2c coverage yolo26n                    # a team model (in the BMsemi_Model clone)
    x2c coverage path/to/model.tflite       # any fully INT8 .tflite

The crossbars multiply and add. Everything else that computes is the eFPGA's (hardware/rtl/x2_engine3.v), as compiler/efpga.py
plans it; the report shows that plan and what is still missing:
  crossbars  the layers: the crossbars give the sums, the eFPGA adds the parts of a split sum, bias, requantizes, applies the
             activation that follows (fused: the SiLU of the layer before, already in its table)
  efpga      the eFPGA alone: ADD, SUB, tables, maximum; with agent A2's circuit matmul8 also the matrix product, softmax, top-k
  memory     only moves or re-labels bytes: they wait in a memory outside the chip
  missing    no circuit computes it yet
No model calls, free. Report: reports/coverage/<model>/coverage.json and COVERAGE.md.
Evidence: the model file's graph and quantization numbers; what the design really computes is checked by x2c flow --hardware.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

from x2c.compiler import efpga as F


def analyse(g, slot=False):
    """slot: agent A2's matmul8 is there."""
    steps = F.plan(g)
    rows = [{"op": s["op"], "type": s["type"], "where": s["where"], "does": s.get("does"), "needs": s.get("needs"), "into": s.get("into"),
             "activation": s.get("activation"), "why": s.get("why"), "note": s.get("note")} for s in steps]
    return {"ops": len(rows), "design": F.DESIGN, "slot": bool(slot), "where": F.count(steps, slot), "rows": rows}


def _what(r, slot):
    if r["where"] == "crossbars":
        return "crossbars, then eFPGA" if not r["why"] else "crossbars only", (f"sums, then bias, requantization, activation: {r['activation']}" if not r["why"] else r["why"])
    if r["where"] == "fused":
        return "eFPGA", f"in the step of operation {r['into']}: nothing left to do"
    if r["where"] == "efpga":
        if r["needs"] and not slot:
            return "**not yet**", f"waits for agent A2's circuit `{r['needs']}`"
        return "eFPGA", {"LUT": "a 256-byte table", "MAX": "a comparison, value by value", "MAC": "adds up products, then requantizes", "SOFTMAX": "a program: maximum, tables, sums, a division",
                         "TOPK": "a program: one round for every value a byte can have", "LOOKUP": "a table for every high byte of the index",
                         "PARTS": "a table for one part, the others are the same bytes"}.get(r["does"], "with rescaling, as TFLite")
    return ("memory", r.get("note") or "only moves or re-labels bytes") if r["where"] == "memory" else ("**not yet**", r["why"])


def _markdown(name, rep):
    rows, slot, n = rep["rows"], rep["slot"], rep["where"]
    kinds = lambda rs: ", ".join(f"{t} {k}" for t, k in Counter(r["type"] for r in rs).most_common())                        # noqa: E731
    pick = lambda *w: [r for r in rows if r["where"] in w]                                                                  # noqa: E731
    alone = [r for r in pick("efpga") if slot or not r["needs"]]
    waits = [r for r in pick("efpga") if r["needs"] and not slot]
    L = [f"# Where {name} runs", "",
         f"{rep['ops']} operations on the design `{rep['design']}`. The crossbars multiply and add; everything else that computes is the eFPGA's.", "",
         "| Where | Operations | Which |", "|---|---:|---|",
         f"| crossbars, then eFPGA | {n['crossbars']} | the layers: the eFPGA adds bias, requantizes and applies the activation |",
         f"| eFPGA, in another step | {len(pick('fused'))} | {kinds(pick('fused')) or '-'}: the activation after a layer, what a table does along with the next operation |",
         f"| eFPGA alone | {len(alone)} | {kinds(alone) or '-'} |",
         f"| memory outside the chip | {n['memory']} | {kinds(pick('memory')) or '-'}: bytes that only move |"]
    if waits:
        L.append(f"| **not yet:** agent A2 writes the circuit | {len(waits)} | {kinds(waits)} |")
    for why in dict.fromkeys(r["why"] for r in pick("missing")):
        mine = [r for r in pick("missing") if r["why"] == why]
        L.append(f"| **not yet** | {len(mine)} | {kinds(mine)}: {why} |")
    L += ["", "## Every operation", "", "| # | Operation | Where | How |", "|---:|---|---|---|"]
    L += [f"| {r['op']} | {r['type']} | {w} | {how} |" for r in rows for w, how in [_what(r, slot)]]
    return "\n".join([*L, "", "From the model file's graph and numbers. What the bitstream really computes: `x2c flow --hardware`, CHECKS.md."]) + "\n"


def _resolve(model):
    if Path(model).suffix == ".tflite":
        return Path(model), Path(model).stem
    from x2c.frontend.bmsemi_models import TEAM_TFLITE, team_tflite
    if model not in TEAM_TFLITE:
        raise SystemExit(f"{model}: give a .tflite path, or a team model with a .tflite file: {', '.join(TEAM_TFLITE)}")
    return team_tflite(model), model


def main(argv=None):
    ap = argparse.ArgumentParser(prog="x2c coverage", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model", help="a team model name (yolo26n) or a fully INT8 .tflite path")
    ap.add_argument("--out", default=None, help="folder for the report (default reports/coverage/<model>)")
    a = ap.parse_args(argv)
    path, name = _resolve(a.model)
    if not path.is_file():
        raise SystemExit(f"model file not found: {path}")
    import x2c.frontend.sources as tflite_model
    from x2c.verification import gap_circuits as GC
    rep = {"model": name, "file": str(path), **analyse(tflite_model.load(str(path)), GC.for_the_slot([], ".") is not None)}
    out = Path(a.out or f"reports/coverage/{name}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "coverage.json").write_text(json.dumps(rep, indent=1))
    (out / "COVERAGE.md").write_text(_markdown(name, rep), encoding="utf-8")
    n = rep["where"]
    print(f"COVERAGE {name}: {n['ops']} operations, {n['in_the_bitstream']} computed on the chip ({n['crossbars']} layers on the crossbars, all the rest in the eFPGA), "
          f"{n['memory']} only move bytes, {n['ops'] - n['in_the_bitstream'] - n['memory']} have no circuit yet   [design {rep['design']}]")
    print(f"report: {out / 'COVERAGE.md'}")
    return 0
