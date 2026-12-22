"""A4 on a mapping file: tests aimed at where a mapping can go wrong, run on the X2 crossbar model as the file places
each layer, checked against exact integers by code.

Why: one picture through the model exercises each layer with one kind of input. The risky spots of a mapping are
specific: the last fold of a layer that is only partly full, a PE with fewer filters than the others, folds with more
than 16 input rows, PEs spread over several crossbars, depthwise layers, stride-2 and padding edges, extreme values.
A4 (an LLM, or the code stand-in) picks which layers and inputs to test; code builds each test, runs it through the
crossbar model (x2c.commands.mapped.run_layer) and compares the accumulators and the INT8 output with exact integer
arithmetic. A4's tests count only if they pass on the healthy model; their worth is how many planted X2 bugs they catch
(the 29 of x2c eval a4, applied inside the mapped layers).
"""
import json
import math
import time

import numpy as np

INPUTS = ("random", "max", "min", "zero", "alternating", "ramp")
MAX_TESTS = 20
MAX_SIDE = 12                                   # test inputs are at most 12 x 12 pixels: every position is checked
EVIDENCE = "tests on x2c's X2 crossbar model per the mapping file vs exact integers; NOT silicon"


def features(g, m, hw):
    """Per layer of the file: the risky spots a test should reach."""
    import x2c.verification.tflite as T
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    out = []
    for i, (op, L) in enumerate(zip(ops, m["layers"])):
        taps = L["C"] * L["R"] * L["S"]
        f = []
        if taps % L["row_fold"]:
            f.append("last_fold_partial")
        if L["K"] % L["filters_per_pe"]:
            f.append("last_pe_partial")
        if L["row_fold"] > 16:
            f.append("rows_over_16")
        if L["row_fold"] > hw["x2"]["rows"] or L["filters_per_pe"] * 4 > hw["x2"]["cols"]:
            f.append("pe_spans_crossbars")
        if op.type == "DEPTHWISE_CONV_2D":
            f.append("depthwise")
        if L["stride"] > 1:
            f.append("stride_2")
        if L["R"] > 1:
            f.append("padding_edges")
        if L["cluster"] > 1:
            f.append("cluster")
        out.append({"layer": i + 1, "name": L["name"], "op": op.type, "K": L["K"], "C": L["C"], "R": L["R"], "S": L["S"],
                    "filters_per_pe": L["filters_per_pe"], "row_fold": L["row_fold"], "c_folds": L["c_folds"],
                    "cluster": L["cluster"], "features": f})
    return out


def test_input(g, op, kind, seed, side):
    """An INT8 input for the layer, (side, side, C), of the kind asked."""
    import x2c.verification.tflite as T
    src = op.inputs[2] if op.type == "TRANSPOSE_CONV" else op.inputs[0]
    shape = list(g.tensors[src].shape)
    C = int(shape[-1])
    if op.type == "FULLY_CONNECTED":
        shp = [1, C]
    else:
        side = max(1, min(int(side), MAX_SIDE, int(shape[1]) if len(shape) == 4 else MAX_SIDE))
        shp = [side, side, C]
    rng = np.random.default_rng(seed)
    n = int(np.prod(shp))
    v = {"random": lambda: rng.integers(-128, 128, n), "max": lambda: np.full(n, 127), "min": lambda: np.full(n, -128),
         "zero": lambda: np.zeros(n), "alternating": lambda: np.where(np.arange(n) % 2, 127, -128),
         "ramp": lambda: (np.arange(n) % 256) - 128}[kind]()
    del T
    return np.asarray(v, dtype=np.int8).reshape(shp)


def run_test(g, op, L, hw, spec, fault=None):
    """One test: (passed, details). Passed = crossbar accumulators == exact integers and the INT8 output too."""
    from x2c.commands.mapped import run_layer
    x = test_input(g, op, spec["input"], int(spec.get("seed") or 0), int(spec.get("side") or 8))
    keep = {}
    row, y, _ = run_layer(g, op, L, None, hw, "fast", x_in=x, fault=fault, keep=keep)
    bad_acc = int((keep["acc"] != keep["golden_acc"]).sum())
    return bad_acc == 0 and row["exact"], {"accumulators_differ": bad_acc, "outputs_differ": row["differs_from_tflite"],
                                            "positions": row["positions"], "input_shape": list(x.shape)}


def run_tests(g, m, hw, specs, fault=None):
    import x2c.verification.tflite as T
    ops = [op for op in g.ops if op.type in T.CONV_OPS]
    rows = []
    for s in specs[:MAX_TESTS]:
        try:
            i = int(s.get("layer") or 0)
        except (TypeError, ValueError):
            i = 0
        if not 1 <= i <= len(ops) or s.get("input") not in INPUTS:
            rows.append({**s, "error": f"layer must be 1..{len(ops)} and input one of {', '.join(INPUTS)}"})
            continue
        try:
            ok, d = run_test(g, ops[i - 1], m["layers"][i - 1], hw, s, fault)
        except (TypeError, ValueError) as e:              # a malformed test (seed, side): reported, never a crash
            rows.append({**s, "error": f"{type(e).__name__}: {e}"})
            continue
        rows.append({**s, "passed": ok, **d})
    return rows


def stand_in_plan(feats):
    """The code stand-in (no model): for each risky feature, the first layer that has it, with random and extreme inputs."""
    specs, seen = [], set()
    for f in feats:
        for k in f["features"]:
            if k not in seen:
                seen.add(k)
                specs.append({"layer": f["layer"], "input": "random", "seed": len(specs), "side": 8, "why": k})
    big = max(feats, key=lambda f: f["C"] * f["R"] * f["S"])
    specs += [{"layer": big["layer"], "input": "max", "side": 6, "why": "largest layer, extreme values"},
              {"layer": big["layer"], "input": "min", "side": 6, "why": "largest layer, extreme values"}]
    return specs[:MAX_TESTS]


PROMPT = f"""You are A4, the verification agent of a compiler onto the X2 crossbars. A model's mapping file places each
layer on crossbars (filters per PE, input rows per fold, folds spread over PEs). Design up to {MAX_TESTS} tests that would
catch a mapping or crossbar bug: aim at the risky spots (a last fold that is only partly full, a last PE with fewer
filters, folds of more than 16 rows, PEs spanning several crossbars, depthwise layers, stride 2, padding edges) and use
inputs that stress the arithmetic (inputs: {', '.join(INPUTS)}; side: 1..{MAX_SIDE} pixels; seed: any integer).
Rules:
1. Call mapping_layers first. Then call run_tests with your tests; code runs them and says which pass.
2. Every test must pass on the healthy design; pass/fail is decided by run_tests, never by you.
3. Final answer: ONLY a JSON object {{"tests": [{{"layer": n, "input": "...", "seed": n, "side": n, "why": "..."}}],
   "summary": "one sentence"}}, as your reply text (no tool call)."""

SCHEMAS = [
    {"name": "mapping_layers", "description": "Every layer of the mapping file with its risky features.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "run_tests", "description": "Run tests on the crossbar model vs exact integers; returns pass/fail per test.",
     "input_schema": {"type": "object", "properties": {"tests": {"type": "array", "items": {"type": "object"}}},
                      "required": ["tests"]}},
]


class MockMappingTestLLM:
    """Stand-in (NOT a model): the code's own plan (stand_in_plan)."""
    def __init__(self):
        self.feats = None

    def start(self, goal, tool_schemas, system_prompt=None):
        from x2c.agents.llm import Action
        return Action("tool_calls", calls=[("mapping_layers", {})])

    def send_tool_results(self, results, force_final=False):
        from x2c.agents.llm import Action
        name, res = results[0]
        if name == "mapping_layers":
            self.plan = stand_in_plan(res["layers"])
            return Action("tool_calls", calls=[("run_tests", {"tests": self.plan})])
        return Action("final", text=json.dumps({"tests": self.plan, "summary": "[stand-in] one test per risky feature"}))


def plan(llm, g, m, hw, log_path=None):
    """A4 designs the tests (llm None: the stand-in plan, no agent). Returns {"tests", "results", "agent"}."""
    feats = features(g, m, hw)
    if llm is None:
        specs = stand_in_plan(feats)
        return {"tests": specs, "results": run_tests(g, m, hw, specs), "agent": None, "features": feats}
    from x2c.agents import llm as h
    calls = []

    def call(name, args):
        if name == "mapping_layers":
            return {"layers": feats}
        if name == "run_tests":
            t = (args or {}).get("tests") or []
            r = run_tests(g, m, hw, t)
            calls.append(r)
            return {"results": [{k: v for k, v in x.items() if k != "why"} for x in r]}
        return {"error": f"unknown tool {name}"}

    log = h.jsonl_logger(log_path, full=True) if log_path else None
    run = h.run(llm, PROMPT, "Design tests for this mapping file.", tools=dict(schemas=SCHEMAS, call=call),
                max_steps=8, max_model_calls=20, log=log,
                end_check=lambda text, used: (None if "run_tests" in used and h.parse_json_object(text) is not None
                                              else "Call mapping_layers and run_tests, then answer with ONLY the JSON object."))
    ans = h.parse_json_object(run["text"]) or {}
    specs = [t for t in (ans.get("tests") or []) if isinstance(t, dict)][:MAX_TESTS] or (calls[-1] if calls else [])
    specs = [{k: t.get(k) for k in ("layer", "input", "seed", "side", "why")} for t in specs]
    return {"tests": specs, "results": run_tests(g, m, hw, specs), "features": feats,
            "agent": {"model": run.get("model"), "stopped": run["stopped"], "llm_error": run["llm_error"],
                      "cost_usd": run.get("cost_usd"), "summary": ans.get("summary"), "tool_rounds": len(calls)}}


def self_check(g, m, hw, specs):
    """A4's tests against the planted X2 bugs of x2c eval a4 (29), applied inside the mapped layers. A test set is
    worth the bugs it catches; it must pass on the healthy model first."""
    from x2c.commands.agents import a4_catalogue
    t0 = time.time()
    healthy = run_tests(g, m, hw, specs)
    ok = bool(healthy) and all(r.get("passed") for r in healthy)
    caught, missed = [], []
    if ok:
        for label, fn, family in a4_catalogue():
            r = run_tests(g, m, hw, specs, fault=fn)
            (caught if any(not x.get("passed") for x in r) else missed).append(label)
    n = len(caught) + len(missed)
    return {"healthy_all_pass": ok, "caught": caught, "missed": missed,
            "caught_count": f"{len(caught)}/{n}" if n else "-", "seconds": round(time.time() - t0, 1),
            "evidence_level": EVIDENCE}


__all__ = ["features", "plan", "run_tests", "self_check", "stand_in_plan", "MockMappingTestLLM", "math"]
