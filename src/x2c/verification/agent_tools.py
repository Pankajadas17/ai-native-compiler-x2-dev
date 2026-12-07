"""Merged modules: tools, chip_tools, test_planner."""
import json
import json as json__chip_tools
import numpy as np
import numpy as np__test_planner
import time
from pathlib import Path
from pathlib import Path as Path__chip_tools
from x2c import paths
from x2c.verification.debug import classify_failure
from x2c.verification.x2_checks import make_cases
from x2c.verification.x2_checks import run_all
from x2c.verification.x2_checks import run_one
from x2c.verification.x2_checks import x2_matmul_report__x2_adapter as x2_matmul_report


# ====================================================================================================
# tools: Agent-facing tools. Every function takes plain Python/JSON values and returns a
# ====================================================================================================

DEFAULT_REPORT = "reports/report.json"
WORKLOAD_REPORT = "reports/workload_report.json"
MODEL_WORKLOAD_REPORT = "reports/model_workload_report.json"
GENERATED_REPORT = "reports/generated_report.json"
BENCHMARK_REPORT = "reports/benchmark_report.json"
_GENERATED = []     # test specs accepted so far (state used by coverage_gaps)
_BACKEND = {"fn": x2_matmul_report}


def set_x2_backend(fn=None):
    """Choose which X2 implementation the tools use (default: the real simulator adapter).
    Used by tests / demos to plug in a deliberately broken X2. NOT exposed to the LLM."""
    _BACKEND["fn"] = fn or x2_matmul_report


def run_suite(seed: int = 0, n_random: int = 20, report_path: str = DEFAULT_REPORT, x2_fn=None):
    """Run the whole golden-vs-X2 suite. Returns counts and the failing test names."""
    s = run_all(x2_fn=x2_fn or _BACKEND["fn"], seed=seed, n_random=n_random, report_path=report_path)
    failed = [r["test"] for r in s["results"] if not r["passed"]]
    return {"level": s["level"], "total": s["total"], "passed": s["passed"],
            "failed": failed, "report_path": report_path}


def run_case(name: str = None, A=None, B=None, x2_fn=None):
    """Run ONE case: a named built-in case, or custom matrices A (MxK) and B (KxN)."""
    if A is None:
        known = {n: (a, b) for n, a, b in make_cases(n_random=50)}
        if name not in known:
            return {"error": f"unknown case '{name}'", "known_cases": sorted(known)}
        A, B = known[name]
    else:
        name = name or "custom"
        A, B = np.asarray(A, dtype=float), np.asarray(B, dtype=float)
    r = run_one(name, A, B, x2_fn or _BACKEND["fn"])
    r["diagnosis"] = classify_failure(r)
    return r


def run_workloads(report_path: str = WORKLOAD_REPORT, mapping_transform=None):
    """Run conv-layer workloads executed in tiles on the X2 simulator vs an independent direct convolution."""
    from x2c.verification.x2_checks import run_workload_suite
    from x2c.verification.x2_checks import write_report
    s = write_report(run_workload_suite(mapping_transform), path=report_path)
    return {"level": s["level"], "total": s["total"], "passed": s["passed"],
            "failed": [r["test"] for r in s["results"] if not r["passed"]], "report_path": report_path}


def run_model_workloads(report_path: str = MODEL_WORKLOAD_REPORT, mapping_transform=None, vecmat=None, full=False):
    """Run workloads taken from real BMsemi_Model operations (MNIST edge filter, DeepGate INT8 autoencoder)
    on the X2 simulator and compare with the repository's own operation output."""
    import x2c.verification.x2_checks as mw
    from x2c.verification.x2_checks import write_report
    from x2c.verification.x2_checks import x2_vecmat
    if not mw.data_available():
        return {"error": "BMsemi_Model example data not found (projects/2_building_blocks, projects/3_example_models)"}
    res = mw.run_model_workload_suite(mapping_transform=mapping_transform, vecmat=vecmat or x2_vecmat, full=full)
    s = write_report(res, path=report_path)
    return {"level": s["level"], "total": s["total"], "passed": s["passed"],
            "failed": [r["test"] for r in s["results"] if not r["passed"]], "report_path": report_path}


def list_workloads():
    """Workloads discovered in the read-only BMsemi_Model repository, normalised to the local schema, plus the stage table."""
    from x2c.frontend.sources import ReadOnlyRepo
    from x2c.frontend.sources import discover
    from x2c.frontend.bmsemi_models import all_workloads
    from x2c.verification.x2_checks import STAGE_STATUS
    repo = ReadOnlyRepo()
    cat = discover(repo)
    return {"repo_commit": cat["repo_commit"], "operations": len(cat["operations"]), "assets": len(cat["assets"]),
            "workloads": [{"id": w.id, "title": w.title, "data_source": w.data_source, "layers": len(w.layers),
                           "loader": w.loader, "stages": w.stages} for w in all_workloads(repo)],
            "stage_status": [{k: x[k] for k in ("id", "status")} for x in STAGE_STATUS]}


def run_benchmark(workload_id: str = None, report_path: str = BENCHMARK_REPORT, vecmat=None, mapping_transform=None):
    """Run real BMsemi workloads (read-only source) through the verification pipeline. workload_id: one id from
    list_workloads, or omit for all. Returns counts, failing test names, findings and the result digest."""
    from x2c.verification.x2_checks import run_benchmark as _run
    from x2c.verification.x2_checks import x2_vecmat
    try:
        rep = _run(workload_ids=[workload_id] if workload_id else None, vecmat=vecmat or x2_vecmat,
                   mapping_transform=mapping_transform, report_path=report_path)
    except ValueError as e:
        return {"error": str(e)}
    return {"level": rep["level"], "total": rep["total"], "passed": rep["passed"],
            "failed": [r["test"] for r in rep["results"] if not r["passed"]][:20], "report_path": report_path,
            "findings": [f["id"] for f in rep["findings"]], "result_digest_sha256": rep["result_digest_sha256"],
            "repo_read_only_check": rep["repo_read_only_check"]}


def reset_generated():
    _GENERATED.clear()


def get_generated_specs():
    return list(_GENERATED)


def coverage_gaps():
    """Which input classes (shapes, value patterns, INT8 extremes...) are NOT yet exercised by the fixed suite
    plus any generated tests so far. Also returns the spec format for run_generated_tests."""
    g = coverage_gaps__test_planner(_GENERATED)
    g["spec_fields"] = SPEC_HELP
    g["max_specs_per_call"] = MAX_SPECS
    return g


def run_generated_tests(specs=None, report_path: str = GENERATED_REPORT, x2_fn=None):
    """Run proposed test specs. Code validates each spec and builds the matrices; the Python ORACLE computes the
    expected results (a spec cannot contain expected values). Returns pass/fail counts and remaining coverage gaps."""
    from x2c.verification.x2_checks import write_report
    acc, rej = validate_plan(specs)
    if not acc:
        return {"error": "no valid specs", "rejected": rej}
    results = []
    for sp in acc:
        A, B = materialize(sp)
        r = run_one(sp["name"], A, B, x2_fn or _BACKEND["fn"])
        r["spec"] = sp
        r["coverage_classes"] = sorted(classify(A, B))
        results.append(r)
    rep = write_report(results, path=report_path)
    known = {x["name"] for x in _GENERATED}
    _GENERATED.extend(sp for sp in acc if sp["name"] not in known)
    return {"level": rep["level"], "total": rep["total"], "passed": rep["passed"],
            "failed": [r["test"] for r in results if not r["passed"]], "report_path": report_path,
            "rejected_specs": rej, "coverage_still_missing": coverage_gaps__test_planner(_GENERATED)["missing"]}


def get_failures(report_path: str = DEFAULT_REPORT):
    """List failing tests from a saved report, each with a deterministic diagnosis."""
    rep = json.loads(Path(report_path).read_text())
    fails = [dict(r, diagnosis=classify_failure(r)) for r in rep["results"] if not r["passed"]]
    return {"total": rep["total"], "failed_count": len(fails), "failures": fails}


def summarize_report(report_path: str = DEFAULT_REPORT):
    """Counts and failure categories computed from the report (numbers never come from an LLM)."""
    g = get_failures(report_path)
    cats = {}
    for f in g["failures"]:
        c = f["diagnosis"]["category"]; cats[c] = cats.get(c, 0) + 1
    return {"total": g["total"], "passed": g["total"] - g["failed_count"],
            "failed": g["failed_count"], "failure_categories": cats,
            "evidence_level": "python_behavioral_simulation (NOT RTL, NOT silicon)"}


def chip_status():
    """BM Labs chip: chain verdicts, chip designs (logic cells, X2 blocks, Fmax vs the project clock), two-block engine,
    real-layer end-to-end results, X2 facts and what is still missing. Reads reports only; runs nothing."""
    return chip_status__chip_tools()


def chip_schedule():
    """BM Labs chip: today's vs the best X2 tile schedule for the real tiny MobileNetV2 (cycles and microseconds)."""
    return chip_schedule__chip_tools()


def run_chip_layers(positions: int = 2):
    """BM Labs chip: 4-bit end-to-end check of every real layer in Python (ASSUMED 4-bit cell rule)."""
    return run_chip_layers__chip_tools(positions=positions)


TOOLS = {"chip_status": chip_status, "chip_schedule": chip_schedule, "run_chip_layers": run_chip_layers,
         "list_workloads": list_workloads, "run_benchmark": run_benchmark, "coverage_gaps": coverage_gaps, "run_generated_tests": run_generated_tests, "run_suite": run_suite, "run_workloads": run_workloads, "run_model_workloads": run_model_workloads, "run_case": run_case,
         "get_failures": get_failures, "summarize_report": summarize_report}

TOOL_SCHEMAS = [
    {"name": "chip_status", "description": "BM Labs chip: what has been verified (chain verdicts, chip builds with logic cells and Fmax vs the project clock, two-block X2 engine, real-layer end-to-end results, X2 facts and what is still missing). Reads reports; runs nothing.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "chip_schedule", "description": "BM Labs chip: today's vs the best X2 tile schedule for the real tiny MobileNetV2, in cycles and microseconds.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "run_chip_layers", "description": "BM Labs chip: run the 4-bit end-to-end check of every real layer in Python (assumed 4-bit cell rule) and return the summary.",
     "input_schema": {"type": "object", "properties": {"positions": {"type": "integer", "minimum": 1, "maximum": 16}}}},
    {"name": "run_suite", "description": "Run the full golden-vs-X2 verification suite and return pass/fail counts.",
     "input_schema": {"type": "object", "properties": {
         "seed": {"type": "integer"}, "n_random": {"type": "integer", "minimum": 0, "maximum": 500}}}},
    {"name": "run_workloads", "description": "Run convolution-layer workloads, tiled onto the PE array and executed on the X2 simulator, against an independent reference.",
     "input_schema": {"type": "object", "properties": {"report_path": {"type": "string"}}}},
    {"name": "run_model_workloads", "description": "Run workloads from real BMsemi models (MNIST edge filter, DeepGate INT8 autoencoder) on the X2 simulator and compare with the repository's own operation output.",
     "input_schema": {"type": "object", "properties": {"report_path": {"type": "string"}}}},
    {"name": "list_workloads", "description": "List the real workloads found in the read-only BMsemi_Model repository (normalised to the local schema) and which pipeline stages exist.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "run_benchmark", "description": "Run real BMsemi workloads through graph validation, mapping consistency and golden-vs-X2 checks. Pass workload_id from list_workloads, or omit for all.",
     "input_schema": {"type": "object", "properties": {"workload_id": {"type": "string"}, "report_path": {"type": "string"}}}},
    {"name": "coverage_gaps", "description": "List input classes (shapes, value patterns, INT8 extremes) not yet covered by the fixed suite plus generated tests, and the spec format for run_generated_tests.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "run_generated_tests", "description": "Run proposed test specs (shape + value pattern + seed). Code builds the matrices and the Python oracle computes expected results; specs cannot contain expected values.",
     "input_schema": {"type": "object", "properties": {"specs": {"type": "array", "items": {"type": "object", "properties": {"name": {"type": "string"}, "m": {"type": "integer"}, "k": {"type": "integer"}, "n": {"type": "integer"},
                          "a_pattern": {"type": "string"}, "b_pattern": {"type": "string"},
                          "lo": {"type": "integer"}, "hi": {"type": "integer"}, "seed": {"type": "integer"}}}},
                                                         "report_path": {"type": "string"}}}},
    {"name": "run_case", "description": "Run one named case, or custom matrices A (MxK) and B (KxN).",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string"},
         "A": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}},
         "B": {"type": "array", "items": {"type": "array", "items": {"type": "number"}}}}}},
    {"name": "get_failures", "description": "List failed tests from the latest report with deterministic diagnoses.",
     "input_schema": {"type": "object", "properties": {"report_path": {"type": "string"}}}},
    {"name": "summarize_report", "description": "Counts and failure categories from the latest report.",
     "input_schema": {"type": "object", "properties": {"report_path": {"type": "string"}}}},
]


def _safe_report_path(p):
    """LLM-supplied paths may only point to a .json file inside the reports/ folder."""
    from x2c.verification.debug import safe_report_path
    return safe_report_path(p)


def call_tool(name: str, arguments: dict):
    """Single entry point an agent loop uses. The LLM is UNTRUSTED input:
    unknown tools, unknown arguments, out-of-range values and paths outside reports/ are rejected."""
    if name not in TOOLS:
        return {"error": f"unknown tool '{name}'", "available": sorted(TOOLS)}
    schema = next(x for x in TOOL_SCHEMAS if x["name"] == name)["input_schema"]["properties"]
    args = dict(arguments or {})
    unknown = set(args) - set(schema)
    if unknown:
        return {"error": f"unknown arguments {sorted(unknown)}; allowed: {sorted(schema)}"}
    try:
        if "n_random" in args:
            args["n_random"] = int(args["n_random"])
            if not 0 <= args["n_random"] <= 500:
                return {"error": "n_random must be between 0 and 500"}
        if "seed" in args:
            args["seed"] = int(args["seed"])
        if "positions" in args:
            args["positions"] = int(args["positions"])
            if not 1 <= args["positions"] <= 16:
                return {"error": "positions must be between 1 and 16"}
        if "report_path" in args:
            args["report_path"] = _safe_report_path(args["report_path"])
        return TOOLS[name](**args)
    except (TypeError, ValueError, FileNotFoundError, ImportError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ====================================================================================================
# chip_tools: Chip facts for the verification agent (A4): what the BM Labs chip work has verified, read from the reports by code.
# ====================================================================================================

ROOT = paths.ROOT
CHAIN_REPORT = "reports/chip_chain_report.json"
DESIGNS = ("x2_engine2", "x2_engine2_4bit")
ENGINE2_REPORT = "chip_build/x2_engine2_sim/report.json"
LAYERS_SIM_REPORT = "chip_build/x2_layer_e2e/report.json"
LAYERS_PY_REPORT = "reports/chip_layer_e2e/report.json"
HOW = {"chain": "x2c chain --op all --target chip   (VS Code terminal)",
       "design": "x2c build --example {name}   (Ubuntu terminal)",
       "engine2": "x2c sim engine2 --sim   (Ubuntu terminal)",
       "layers_sim": "x2c sim layers --sim   (Ubuntu terminal)",
       "layers_py": "the run_chip_layers tool, or x2c sim layers --out reports/chip_layer_e2e"}
EVIDENCE = ("reading of chip reports written by the chip flow, the chain and the simulations; the 4-bit results use the "
            "ASSUMED 4-bit cell rule; NOT the configured fabric, NOT silicon")


def _json(rel, root):
    p = Path__chip_tools(root) / rel
    try:
        return json__chip_tools.loads(p.read_text(encoding="utf-8")), time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))
    except (OSError, ValueError):
        return None, None


def _design(name, root, clock):
    from x2c.verification.chain import final_timing
    rep, when = _json(f"chip_build/{name}/flow_report.json", root)
    if rep is None:
        return {"status": "not run", "how": HOW["design"].format(name=name)}
    u = rep.get("utilisation") or {}
    pnr = Path__chip_tools(root) / "chip_build" / name / "pnr.log"
    t = final_timing(pnr.read_text(errors="replace")) if pnr.is_file() else {}
    fmax = min((v["fmax_mhz"] for v in t.values()), default=None)
    audit = rep.get("bitstream_audit") or {}
    return {"status": rep.get("status"), "when": when,
            "logic_cells": (u.get("FABULOUS_LC") or {}).get("used"), "x2_blocks": (u.get("RERAM_CIM_32x32") or {}).get("used"),
            "pins": (rep.get("pins") or {}).get("needed"),
            "v0_audit": f"{audit.get('set_bits')}/{audit.get('required_bits')}" if audit else None,
            "fmax_mhz": fmax, "meets_project_clock": None if fmax is None else fmax >= clock}


def chip_status__chip_tools(root=ROOT):
    import x2c.chip.x2 as x2_facts
    clock = x2_facts.value("clock_mhz")
    out = {"project_clock_mhz": clock, "evidence_level": EVIDENCE}
    chain, when = _json(CHAIN_REPORT, root)
    out["chain"] = ({"when": when, "verdicts": {r["op"]: r["verdict"] for r in chain.get("results", [])},
                     "all_pass": all(str(r["verdict"]).startswith("PASS") for r in chain.get("results", []))}
                    if chain else {"status": "not run", "how": HOW["chain"]})
    out["designs"] = {n: _design(n, root, clock) for n in DESIGNS}
    e2, when = _json(ENGINE2_REPORT, root)
    if e2:
        alt = [r for r in e2["rows"] if r.get("layout") == "alternate" and r.get("measured_cut_percent") is not None]
        out["two_block_engine"] = {"when": when, "all_pass": e2["all_pass"],
                                   "latency_cut_percent": {r["layer"]: r["measured_cut_percent"] for r in alt},
                                   "max_model_error_percent": max((abs(r["model_error_percent"]) for r in e2["rows"]
                                                                   if r.get("model_error_percent") is not None), default=None)}
    else:
        out["two_block_engine"] = {"status": "not run", "how": HOW["engine2"]}
    for key, rel, how in (("layers_simulated", LAYERS_SIM_REPORT, HOW["layers_sim"]), ("layers_4bit_python", LAYERS_PY_REPORT, HOW["layers_py"])):
        rep, when = _json(rel, root)
        out[key] = _layers(rep, when) if rep else {"status": "not run", "how": how}
    f = x2_facts.facts()
    out["x2_facts"] = {k: {"value": v["value"], "status": v["status"]} for k, v in f.items()}
    out["x2_facts_missing"] = sorted(k for k, v in f.items() if v["status"] == "missing")
    return out


def _layers(rep, when):
    rows = rep.get("rows", [])
    sim = [r for r in rows if "alternate" in r.get("bits1", {})]
    cuts = [r["bits1"]["latency_cut_percent"] for r in sim if r["bits1"].get("latency_cut_percent") is not None]
    errs = [r["bits1"]["max_model_error_percent"] for r in sim if r["bits1"].get("max_model_error_percent") is not None]
    return {"when": when, "all_exact": rep.get("all_exact"), "layers": len(rows),
            "4bit_exact": sum(1 for r in rows if r.get("bits4", {}).get("exact")),
            "1bit_simulated": len(sim), "1bit_skipped": sum(1 for r in rows if "skipped" in r.get("bits1", {})),
            "latency_cut_percent_range": [min(cuts), max(cuts)] if cuts else None,
            "max_model_error_percent": max(errs) if errs else None,
            "cell_rule_4bit": "ASSUMED sum(pwm*level) (chip/x2.py cell_compute_4bit is missing)"}


def chip_schedule__chip_tools():
    """Best X2 schedule for the real tiny MobileNetV2 (code's own search) vs today's (resident + one streaming block)."""
    import x2c.compiler.x2 as xp
    from x2c.compiler.ir import build_ir_from_compiler_graph
    from x2c.compiler.partition import load_hardware, propose_partition_baseline
    from x2c.frontend.sources import ReadOnlyRepo
    from x2c.frontend.bmsemi_models import compiler_v2_workload
    r = ReadOnlyRepo()
    g, hw = build_ir_from_compiler_graph(r, compiler_v2_workload(r)), load_hardware()
    chip = propose_partition_baseline(g, hw)["chip"]
    best, bm, tried = xp.best_schedule(g, chip, hw)
    _, tm = xp.validate_schedule(g, chip, hw, xp.materialize(g, chip, hw, chip["resident"], "single_block"))
    pick = lambda m: {k: m[k] for k in ("latency_cycles", "latency_us", "program_cycles_per_inference_upper",
                                        "compute_cycles", "blocks_used")}
    return {"graph": g.name, "x2_tiles": chip["totals"]["tiles"], "candidates_tried": tried,
            "today": {"resident": chip["resident"], "policy": "single_block", **pick(tm)},
            "best": {"resident": best["resident"], "policy": best["policy"], **pick(bm)},
            "latency_reduction_percent": round(100 * (1 - bm["latency_cycles"] / tm["latency_cycles"]), 1),
            "assumptions": xp.ASSUMPTIONS, "cost_model": xp.CALIBRATION,
            "evidence_level": "calibrated behavioral-model schedule estimate (two-block overlap measured in simulation); NOT silicon"}


def run_chip_layers__chip_tools(positions=2, out=LAYERS_PY_REPORT):
    """4-bit end-to-end check of every real layer in Python. Writes reports/chip_layer_e2e/report.json."""
    import x2c.commands.sim as le
    if not 1 <= int(positions) <= 16:
        raise ValueError("positions must be between 1 and 16")
    folder = Path__chip_tools(out).parent
    code = le.main_layers(["--positions", str(int(positions)), "--out", str(folder)])
    p = Path__chip_tools(out)
    rep = json__chip_tools.loads(p.read_text(encoding="utf-8"))
    when = time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))
    return {"exit_code": code, "report_path": str(out), **_layers(rep, when)}


# ====================================================================================================
# test_planner: A4 test-generation core. An LLM (or the deterministic baseline planner) proposes TEST SPECS; code validates them,
# ====================================================================================================

PATTERNS = ["random", "zeros", "ones", "identity_like", "sparse", "max_magnitude", "alternating_sign", "single_nonzero",
            "all_min"]
ALLOWED_KEYS = {"name", "m", "k", "n", "a_pattern", "b_pattern", "lo", "hi", "seed"}
MAX_DIM, MAX_SPECS = 32, 40          # 32: one full X2 tile (32 rows); was 12, so no test could fill a tile (G82)
INT8_MIN, INT8_MAX = -128, 127

SPEC_HELP = {"name": "short id: letters, digits, underscore (<= 40 chars)", "m": f"rows of A, 1..{MAX_DIM}",
             "k": f"inner dimension, 1..{MAX_DIM}", "n": f"columns of B, 1..{MAX_DIM}",
             "a_pattern": PATTERNS, "b_pattern": PATTERNS, "lo": f"min value, >= {INT8_MIN}",
             "hi": f"max value, <= {INT8_MAX}", "seed": "integer"}

SHAPE_CLASSES = ["single_row_A", "single_col_out", "square", "non_square", "long_k", "full_tile_k", "tall_m"]
VALUE_CLASSES = ["all_zero_operand", "all_ones_operand", "identity_like", "sparse_operand", "extreme_values",
                 "int8_min", "alternating_sign", "single_nonzero", "max_accumulator"]
ALL_CLASSES = SHAPE_CLASSES + VALUE_CLASSES


def validate_spec(raw):
    """Return (clean_spec, None) or (None, reason). Unknown keys (e.g. 'expected') are rejected."""
    if not isinstance(raw, dict):
        return None, "spec must be an object"
    extra = set(raw) - ALLOWED_KEYS
    if extra:
        return None, f"unknown keys {sorted(extra)} (specs cannot contain expected values)"
    try:
        s = {"name": str(raw["name"]), "m": int(raw["m"]), "k": int(raw["k"]), "n": int(raw["n"]),
             "a_pattern": raw.get("a_pattern", "random"), "b_pattern": raw.get("b_pattern", "random"),
             "lo": int(raw.get("lo", INT8_MIN)), "hi": int(raw.get("hi", INT8_MAX)), "seed": int(raw.get("seed", 0))}
    except (KeyError, TypeError, ValueError) as e:
        return None, f"bad or missing field: {e}"
    if not s["name"] or len(s["name"]) > 40 or not s["name"].replace("_", "").isalnum():
        return None, "name must be 1-40 chars: letters, digits, underscore"
    for d in ("m", "k", "n"):
        if not 1 <= s[d] <= MAX_DIM:
            return None, f"{d} must be in 1..{MAX_DIM}"
    for p in ("a_pattern", "b_pattern"):
        if s[p] not in PATTERNS:
            return None, f"{p} must be one of {PATTERNS}"
    if not (INT8_MIN <= s["lo"] <= s["hi"] <= INT8_MAX):
        return None, f"need {INT8_MIN} <= lo <= hi <= {INT8_MAX}"
    return s, None


def _make(pattern, rows, cols, lo, hi, rng):
    if pattern == "zeros":
        return np__test_planner.zeros((rows, cols))
    if pattern == "ones":
        return np__test_planner.ones((rows, cols))
    if pattern == "identity_like":
        return np__test_planner.eye(rows, cols)
    if pattern == "single_nonzero":
        x = np__test_planner.zeros((rows, cols)); x[rng.integers(rows), rng.integers(cols)] = hi if hi != 0 else 1; return x
    if pattern == "alternating_sign":
        sign = np__test_planner.where((np__test_planner.add.outer(np__test_planner.arange(rows), np__test_planner.arange(cols)) % 2) == 0, 1, -1)
        return sign * float(max(abs(lo), abs(hi), 1) if hi >= -lo else max(abs(hi), 1))
    if pattern == "all_min":                     # every entry = lo: with lo = -128 on both sides, the largest sum
        return np__test_planner.full((rows, cols), float(lo))
    if pattern == "max_magnitude":
        x = rng.choice([lo, hi], size=(rows, cols)).astype(float); x[0, 0] = lo; return x   # always includes the minimum
    if pattern == "sparse":
        x = rng.integers(lo, hi + 1, (rows, cols)).astype(float); x[rng.random((rows, cols)) < 0.8] = 0; return x
    return rng.integers(lo, hi + 1, (rows, cols)).astype(float)                              # random


def materialize(spec):
    rng = np__test_planner.random.default_rng(spec["seed"])
    A = _make(spec["a_pattern"], spec["m"], spec["k"], spec["lo"], spec["hi"], rng)
    B = _make(spec["b_pattern"], spec["k"], spec["n"], spec["lo"], spec["hi"], rng)
    return A, B


def classify(A, B):
    """Coverage classes actually present in this (A, B) pair."""
    m, k = A.shape; n = B.shape[1]
    c = set()
    if m == 1: c.add("single_row_A")
    if n == 1: c.add("single_col_out")
    c.add("square" if m == k == n else "non_square")
    if k > 8: c.add("long_k")
    if k > 16: c.add("full_tile_k")          # more than half of the X2's 32 rows in use
    if m > 8: c.add("tall_m")
    for X in (A, B):
        nz = np__test_planner.count_nonzero(X)
        if nz == 0: c.add("all_zero_operand")
        if np__test_planner.all(X == 1): c.add("all_ones_operand")
        if X.shape[0] > 1 and X.shape[1] > 1 and np__test_planner.array_equal(X, np__test_planner.eye(*X.shape)): c.add("identity_like")
        if 0 < nz and (X == 0).mean() >= 0.6: c.add("sparse_operand")
        if np__test_planner.abs(X).max() >= 127: c.add("extreme_values")
        if (X == -128).any(): c.add("int8_min")
        if nz == 1: c.add("single_nonzero")
        vals = np__test_planner.abs(X[X != 0])
        if vals.size > 1 and np__test_planner.all(vals == vals[0]) and (X > 0).any() and (X < 0).any(): c.add("alternating_sign")
    if (A == -128).all() and (B == -128).all():    # boundary: the largest accumulator a k-long INT8 product can reach
        c.add("max_accumulator")
    return c


def coverage_of(pairs):
    seen = set()
    for A, B in pairs:
        seen |= classify(np__test_planner.asarray(A, float), np__test_planner.asarray(B, float))
    return seen


def fixed_suite_pairs():
    from x2c.verification.x2_checks import make_cases
    return [(A, B) for _, A, B in make_cases()]


def coverage_gaps__test_planner(extra_specs=()):
    pairs = fixed_suite_pairs() + [materialize(s) for s in extra_specs]
    seen = coverage_of(pairs)
    return {"covered": sorted(seen), "missing": [c for c in ALL_CLASSES if c not in seen],
            "fixed_suite_tests": len(fixed_suite_pairs()), "extra_tests_counted": len(list(extra_specs))}


def baseline_plan():
    """Deterministic planner (no LLM): one spec per class the fixed suite does not cover + two combined stress cases."""
    miss = set(coverage_gaps__test_planner()["missing"])
    plan, i = [], 0
    def add(**kw):
        nonlocal i; i += 1
        plan.append({"name": f"gen_{i:02d}_{kw.pop('tag')}", "seed": 100 + i, **kw})
    if "single_row_A" in miss: add(tag="single_row", m=1, k=4, n=4, a_pattern="random", b_pattern="random")
    if "single_col_out" in miss: add(tag="single_col", m=4, k=4, n=1, a_pattern="random", b_pattern="random")
    if "long_k" in miss: add(tag="long_k", m=2, k=12, n=3, a_pattern="random", b_pattern="random")
    if "full_tile_k" in miss: add(tag="full_tile_k", m=2, k=32, n=3, a_pattern="random", b_pattern="random")
    if "tall_m" in miss: add(tag="tall_m", m=10, k=3, n=3, a_pattern="random", b_pattern="random")
    if "all_ones_operand" in miss: add(tag="ones", m=3, k=3, n=3, a_pattern="ones", b_pattern="ones")
    if "identity_like" in miss: add(tag="identity", m=4, k=4, n=4, a_pattern="identity_like", b_pattern="random")
    if "sparse_operand" in miss: add(tag="sparse", m=5, k=5, n=5, a_pattern="sparse", b_pattern="sparse")
    if "single_nonzero" in miss: add(tag="single_nz", m=4, k=4, n=4, a_pattern="single_nonzero", b_pattern="random")
    if "alternating_sign" in miss: add(tag="alt_sign", m=4, k=4, n=4, a_pattern="alternating_sign", b_pattern="alternating_sign")
    if {"extreme_values", "int8_min"} & miss: add(tag="extremes", m=3, k=3, n=3, a_pattern="max_magnitude", b_pattern="max_magnitude")
    if "max_accumulator" in miss: add(tag="max_acc", m=2, k=12, n=2, a_pattern="all_min", b_pattern="all_min", lo=-128)
    add(tag="extremes_long_k", m=3, k=12, n=3, a_pattern="max_magnitude", b_pattern="max_magnitude")
    add(tag="extremes_tall", m=10, k=4, n=2, a_pattern="max_magnitude", b_pattern="max_magnitude")
    return plan


def validate_plan(raw_specs):
    """Validate a list of raw specs. Returns (accepted_specs, rejected [{index, reason}])."""
    if not isinstance(raw_specs, list):
        return [], [{"index": None, "reason": "specs must be a list"}]
    acc, rej, names = [], [], set()
    for i, raw in enumerate(raw_specs[:MAX_SPECS]):
        s, err = validate_spec(raw)
        if err is None and s["name"] in names:
            err = "duplicate name"
        if err:
            rej.append({"index": i, "reason": err})
        else:
            names.add(s["name"]); acc.append(s)
    if len(raw_specs) > MAX_SPECS:
        rej.append({"index": None, "reason": f"only the first {MAX_SPECS} specs are used"})
    return acc, rej
