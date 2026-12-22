"""A mapping file for a model that has none yet, in the team's MAESTRO-style format (config/mappings/*.m), and A1's
suggestions for one that has.

Why: x2c flow runs a model on the X2 crossbars exactly as its mapping file says. The team writes those files (YOLO26n's
today); until a model has one, x2c writes one here so the model can run, clearly marked as written by x2c, and it is
replaced by the team's file when that arrives. Code decides: every layer's choice is checked (compiler/maestro.check,
.match) and the cost is x2c's own estimate; A1 (an LLM) may only propose choices, which code accepts when they are legal.

Per layer (a matrix op of the model, in model order) three choices, as the team's files have them:
  filters_per_pe  filters a PE holds (SpatialMap(n,n) K)
  row_fold        input rows a PE takes per fold (C x R x S taps in folds of row_fold)
  cluster         PEs a layer's C folds are spread over at once (Cluster(n,P)); c_folds = c_waves x cluster
"""
import json
import math
from pathlib import Path

import numpy as np

EVIDENCE = "written by x2c (baseline or A1, checked by compiler/maestro); cost = x2c's estimate, NOT the team's optimizer"
TYPE = {"CONV_2D": "Conv", "DEPTHWISE_CONV_2D": "DepthwiseConv", "FULLY_CONNECTED": "FC", "TRANSPOSE_CONV": "TransposeConv"}


def layers_of(g):
    """The model's matrix ops as the mapping file's layers: name, type, K, C (per group), R, S, Y, X, stride, op index."""
    import x2c.verification.tflite as T
    out = []
    for i, op in enumerate([op for op in g.ops if op.type in T.CONV_OPS]):
        a = T.matrix_attrs(g, op)
        stride = int((op.options or {}).get("stride", [1])[0]) if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D") else 1
        if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D", "TRANSPOSE_CONV"):
            oshape = g.tensors[op.outputs[0]].shape
            Y, X = int(oshape[1]) * stride, int(oshape[2]) * stride
        else:
            Y = X = 1
        out.append({"index": i + 1, "name": f"L{i + 1}_{TYPE[op.type]}", "type": TYPE[op.type], "op": op.type,
                    "model_op": op.index, "K": int(a["K"]), "C": int(a["C"] // a["groups"]), "R": int(a["R"]),
                    "S": int(a["S"]), "Y": Y, "X": X, "stride": stride, "depthwise": a["groups"] > 1})
    return out


def _cells(hw):
    from x2c.compiler.x2 import cells_per_weight
    return cells_per_weight(hw)


def evaluate(L, choice, hw):
    """The full layer entry for a choice, or {"error"}: legal on hw's crossbars (as compiler/maestro.check sees it)."""
    import x2c.compiler.maestro as M
    rows, cols, blocks = hw["x2"]["rows"], hw["x2"]["cols"], hw["x2"]["blocks"]
    try:
        per, rf, cl = int(choice["filters_per_pe"]), int(choice["row_fold"]), int(choice.get("cluster", 1))
    except (KeyError, TypeError, ValueError):
        return {"error": "give integers filters_per_pe, row_fold, cluster"}
    taps = L["C"] * L["R"] * L["S"]
    if not 1 <= per <= L["K"]:
        return {"error": f"filters_per_pe must be 1..{L['K']}"}
    if not 1 <= rf <= taps:
        return {"error": f"row_fold must be 1..{taps} (C x R x S)"}
    c_folds = math.ceil(taps / rf)
    if cl < 1 or c_folds % cl:
        return {"error": f"cluster must divide the {c_folds} C folds"}
    x = {**{k: L[k] for k in ("name", "type", "K", "C", "R", "S", "Y", "X", "stride")}, "filters_per_pe": per,
         "k_groups": math.ceil(L["K"] / per), "c_folds": c_folds, "c_waves": c_folds // cl, "row_fold": rf, "cluster": cl}
    x["cost_cycles"] = cost(x, hw)
    errs, _, _ = M.check({"layers": [dict(x)], "claimed": {}}, blocks, rows, cols, _cells(hw))
    if errs:
        return {"error": errs[0], **x}
    x["crossbars_at_once"] = M.pes_at_once(x) * M.crossbars_per_pe(x, rows, cols, _cells(hw))
    return x


def cost(x, hw):
    """x2c's estimate in X2 cycles: output positions x filter groups x C waves x crossbar rounds of one PE x input passes.
    (The team's files carry their own optimizer's cost; the two are compared only within one writer.)"""
    import x2c.compiler.maestro as M
    rows, cols = hw["x2"]["rows"], hw["x2"]["cols"]
    positions = math.ceil(x["Y"] / x["stride"]) * math.ceil(x["X"] / x["stride"])
    split = int(hw["x2"].get("input_split_bits") or 1)
    passes = -(-8 // split)
    return positions * x["k_groups"] * x["c_waves"] * M.crossbars_per_pe(x, rows, cols, _cells(hw)) * passes


def baseline(L, hw):
    """A legal default: filters for one crossbar's columns, folds of whole R x S windows up to one crossbar's rows, and
    as many C folds at once as fit on the crossbars."""
    rows, cols, blocks = hw["x2"]["rows"], hw["x2"]["cols"], hw["x2"]["blocks"]
    taps = L["C"] * L["R"] * L["S"]
    per = max(1, min(L["K"], cols // _cells(hw)))
    rs = L["R"] * L["S"]
    rf = taps if taps <= rows else (rows // rs * rs if rs <= rows else rows)
    c_folds = math.ceil(taps / rf)
    best = None
    for cl in sorted((d for d in range(1, c_folds + 1) if c_folds % d == 0), reverse=True):
        x = evaluate(L, {"filters_per_pe": per, "row_fold": rf, "cluster": cl}, hw)
        if "error" not in x:
            best = x
            break
    if best is None:                       # one filter per PE, one crossbar's rows: always fits
        best = evaluate(L, {"filters_per_pe": 1, "row_fold": min(taps, rows), "cluster": 1}, hw)
    return best


def write_m(network, layers, note=""):
    """The team's .m text (the parser in compiler/maestro reads it back)."""
    out = [f"// {note}" if note else "// written by x2c", f"// {EVIDENCE}", f"Network {network} {{"]
    for x in layers:
        out += [f"    Layer {x['name']} {{", f"        Type: {x['type']}", f"        Stride {{ X: {x['stride']}, Y: {x['stride']} }}",
                f"        Dimensions {{ K: {x['K']}, C: {x['C']}, R: {x['R']}, S: {x['S']}, Y: {x['Y']}, X: {x['X']} }}",
                "        Dataflow {", f"            // Optimized cost: {x['cost_cycles']} cycles; loop order K->C->RSYX.",
                f"            // K groups={x['k_groups']}, C folds={x['c_folds']}, C waves={x['c_waves']}, row fold={x['row_fold']}.",
                f"            SpatialMap({x['filters_per_pe']},{x['filters_per_pe']}) K;",
                f"            TemporalMap({x['C']},{x['C']}) C;", f"            TemporalMap({x['R']},{x['R']}) R;",
                f"            TemporalMap({x['S']},{x['S']}) S;"]
        if x["cluster"] > 1:
            out += ["", f"            // Cluster C folds across {x['cluster']} PEs.", f"            Cluster({x['cluster']},P);"]
        out += ["        }", "    }", ""]
    return "\n".join(out + ["}", ""])


# ---------------------------------------------------------------- A1: the LLM proposes, code accepts what is legal
PROMPT = """You are A1, the mapping agent of a compiler onto the X2 compute-in-memory crossbars (32 x 32 cells each).
A model has no mapping file from the hardware team yet; x2c wrote a legal baseline for every layer. Your job: propose,
for layers where you can, a choice with a LOWER cost than the baseline, by the code's own cost (call evaluate).
Per layer: filters_per_pe (filters one PE holds), row_fold (input rows per fold, out of C x R x S), cluster (PEs the C
folds run on at once; it must divide the number of folds). More filters per PE or bigger folds use more crossbars per
PE; a bigger cluster uses more PEs at once. Rules:
1. Call layers first. Only evaluate decides whether a choice is legal and what it costs; never claim a cost yourself.
2. Propose only choices evaluate returned without an error. A layer you do not propose keeps the baseline.
3. Final answer: ONLY a JSON object {"choices": {"<layer index>": {"filters_per_pe": n, "row_fold": n, "cluster": n}},
   "summary": "one sentence"}, as your reply text (no tool call)."""

SCHEMAS = [
    {"name": "layers", "description": "Every layer: shape, the baseline choice, its cost and crossbars at once.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "evaluate", "description": "Check one choice for one layer: legal or the reason, its cost and crossbars.",
     "input_schema": {"type": "object", "properties": {"layer": {"type": "integer"}, "filters_per_pe": {"type": "integer"},
                                                       "row_fold": {"type": "integer"}, "cluster": {"type": "integer"}},
                      "required": ["layer", "filters_per_pe", "row_fold", "cluster"]}},
]


class _Session:
    def __init__(self, layers, base, hw):
        self.layers, self.base, self.hw, self.tried = layers, base, hw, []

    def call(self, name, args):
        if name == "layers":
            return {"crossbars": self.hw["x2"]["blocks"], "rows": self.hw["x2"]["rows"], "cols": self.hw["x2"]["cols"],
                    "layers": [{"layer": L["index"], "type": L["type"], "K": L["K"], "C": L["C"], "R": L["R"], "S": L["S"],
                                "out": [math.ceil(L["Y"] / L["stride"]), math.ceil(L["X"] / L["stride"])],
                                "baseline": {k: b[k] for k in ("filters_per_pe", "row_fold", "cluster")},
                                "baseline_cost": b["cost_cycles"], "baseline_crossbars": b["crossbars_at_once"]}
                               for L, b in zip(self.layers, self.base)]}
        if name == "evaluate":
            i = int((args or {}).get("layer") or 0)
            if not 1 <= i <= len(self.layers):
                return {"error": f"layer must be 1..{len(self.layers)}"}
            x = evaluate(self.layers[i - 1], args, self.hw)
            self.tried.append({"layer": i, **{k: args.get(k) for k in ("filters_per_pe", "row_fold", "cluster")},
                               "legal": "error" not in x})
            if "error" in x:
                return {"legal": False, "why": x["error"]}
            return {"legal": True, "cost": x["cost_cycles"], "baseline_cost": self.base[i - 1]["cost_cycles"],
                    "crossbars_at_once": x["crossbars_at_once"]}
        return {"error": f"unknown tool {name}"}


class MockMappingWriterLLM:
    """Stand-in (NOT a model): reads the layers and keeps the baseline everywhere."""
    def start(self, goal, tool_schemas, system_prompt=None):
        from x2c.agents.llm import Action
        return Action("tool_calls", calls=[("layers", {})])

    def send_tool_results(self, results, force_final=False):
        from x2c.agents.llm import Action
        return Action("final", text=json.dumps({"choices": {}, "summary": "[stand-in] baseline kept for every layer"}))


def write(g, name, hw, llm=None, log_path=None):
    """{"text": the .m file, "layers": entries, "a1": what A1 proposed and what code accepted, "cost": totals}.
    llm=None: the baseline only (no agent)."""
    import x2c.compiler.maestro as M
    layers = layers_of(g)
    base = [baseline(L, hw) for L in layers]
    chosen, a1 = list(base), None
    if llm is not None:
        from x2c.agents import llm as h
        s = _Session(layers, base, hw)
        log = h.jsonl_logger(log_path, full=True) if log_path else None
        run = h.run(llm, PROMPT, f"Propose cheaper legal mappings for the {len(layers)} layers of {name}.",
                    tools=dict(schemas=SCHEMAS, call=s.call), max_steps=12, max_model_calls=30, log=log,
                    end_check=lambda text, used: (None if "layers" in used and h.parse_json_object(text) is not None
                                                  else "Call layers first, then answer with ONLY the JSON object."))
        ans = h.parse_json_object(run["text"]) or {}
        accepted, rejected = {}, {}
        for k, c in (ans.get("choices") or {}).items():
            try:
                i = int(k)
                x = evaluate(layers[i - 1], c, hw)
            except (ValueError, IndexError, TypeError, AttributeError):
                rejected[str(k)] = "not a layer index with a choice"
                continue
            if "error" in x:
                rejected[str(i)] = x["error"]
            elif x["cost_cycles"] >= base[i - 1]["cost_cycles"]:
                rejected[str(i)] = f"cost {x['cost_cycles']} is not below the baseline {base[i - 1]['cost_cycles']}"
            else:
                chosen[i - 1] = x
                accepted[str(i)] = {k2: x[k2] for k2 in ("filters_per_pe", "row_fold", "cluster", "cost_cycles")}
        a1 = {"model": run.get("model"), "stopped": run["stopped"], "llm_error": run["llm_error"],
              "cost_usd": run.get("cost_usd"), "summary": ans.get("summary"), "evaluated": s.tried,
              "accepted": accepted, "rejected": rejected}
    note = f"{name}: written by x2c ({'A1 + code check' if a1 else 'baseline'}); replace with the team's file when it arrives"
    text = write_m(name, chosen, note)
    m = M.parse(text)
    errs, totals, _ = M.check(m, hw["x2"]["blocks"], hw["x2"]["rows"], hw["x2"]["cols"], _cells(hw))
    mism = M.match(g, m["layers"])
    if errs or mism:                       # code wrote it: a failure here is a bug in this module
        raise RuntimeError(f"the written mapping does not check: {(errs + mism)[:3]}")
    return {"text": text, "layers": chosen, "a1": a1, "totals": totals,
            "cost": {"baseline": sum(b["cost_cycles"] for b in base), "chosen": sum(x["cost_cycles"] for x in chosen)}}


def suggest(g, m, name, hw, llm=None, log_path=None):
    """A1 on a model that HAS a team file: per layer x2c's estimate of the team's choice vs x2c's best legal one
    (baseline or A1's). A report for the team: the team's file is still the one that runs."""
    layers = layers_of(g)
    w = write(g, name, hw, llm, log_path)
    rows = []
    for L, t, x in zip(layers, m["layers"], w["layers"]):
        tc = evaluate(L, {"filters_per_pe": t["filters_per_pe"], "row_fold": t["row_fold"], "cluster": t["cluster"]}, hw)
        team_cost = tc.get("cost_cycles")
        rows.append({"layer": L["index"], "name": t["name"], "team": {k: t[k] for k in ("filters_per_pe", "row_fold", "cluster")},
                     "team_cost_x2c_estimate": team_cost, "team_legal_here": "error" not in tc,
                     "x2c": {k: x[k] for k in ("filters_per_pe", "row_fold", "cluster")}, "x2c_cost": x["cost_cycles"],
                     "cheaper_by_x2c_estimate": bool(team_cost and x["cost_cycles"] < team_cost)})
    return {"layers": rows, "a1": w["a1"], "cheaper_layers": [r["layer"] for r in rows if r["cheaper_by_x2c_estimate"]],
            "evidence_level": "x2c's cost estimate for both; the team's optimizer may weigh other things (energy, "
                              "buffers): suggestions only, the team's file stays the one that runs"}


def save(path, text):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(text, encoding="utf-8")
    return Path(path)


__all__ = ["layers_of", "evaluate", "baseline", "write_m", "write", "suggest", "MockMappingWriterLLM", "np"]
