"""Merged modules: report_paths, failure_classifier, knowledge_base, chain_debug, debug_tools, deploy_debug."""
import json
import numpy as np
import re
from pathlib import Path
from x2c.compiler import int8_net as N


# ====================================================================================================
# report_paths: Where agents may read reports from: a .json file inside the reports/ folder (resolved once, when first imported).
# ====================================================================================================

REPORTS_DIR = Path("reports").resolve()


def safe_report_path(p):
    """LLM-supplied paths may only point to a .json file inside the reports/ folder."""
    q = Path(p).resolve()
    if REPORTS_DIR not in q.parents or q.suffix != ".json":
        raise ValueError("report_path must be a .json file inside the reports/ folder")
    return str(Path(p))


# ====================================================================================================
# failure_classifier: Deterministic failure classifier = the seed of the future debug agent (A3).
# ====================================================================================================

def classify_failure(result):
    det = _classify(result)
    fl = result.get("first_failing_layer")
    if fl is not None and det["category"] != "none":
        det = dict(det, evidence=det["evidence"] + f" | first failing layer: {fl}")
    return det


def _classify(result):
    if result.get("passed"):
        return {"category": "none", "evidence": "test passed"}
    if result.get("reason") == "exception":
        return {"category": "interface_error", "evidence": result.get("error", "")}
    if result.get("reason") == "pass_count_mismatch":
        return {"category": "mapping_inconsistency",
                "evidence": f"numbers match but X2 passes executed != mapper mvm_ops: {result.get('mapping_check')}"}
    e = np.asarray(result["expected"], dtype=float)
    a = np.asarray(result["actual"], dtype=float)
    if e.shape != a.shape:
        hint = " (actual.T has the expected shape: likely transposed output)" if a.T.shape == e.shape else ""
        return {"category": "shape_mismatch", "evidence": f"expected {e.shape}, got {a.shape}{hint}"}
    if e.shape[0] == e.shape[1] and np.allclose(a, e.T):
        return {"category": "transposed_output", "evidence": "actual equals expected transposed"}
    if np.any(e != 0) and np.allclose(a, -e):
        return {"category": "sign_inverted", "evidence": "actual equals -expected"}
    if np.any(e != 0) and np.all(a == 0):
        return {"category": "zero_output", "evidence": "actual is all zeros while expected is not (nothing was computed, or every contribution was dropped)"}
    mask = e != 0
    if mask.any():
        ratio = a[mask] / e[mask]
        if np.allclose(ratio, ratio[0]) and not np.isclose(ratio[0], 1.0) and np.allclose(a[~mask], 0):
            return {"category": "scaled_output", "evidence": f"actual = {ratio[0]:.4g} x expected"}
    diff = a - e
    if np.allclose(diff, diff.flat[0]):
        return {"category": "constant_offset", "evidence": f"actual = expected + {diff.flat[0]:.4g}"}
    if e.ndim == 2 and e.shape[0] > 1:
        bad = [i for i in range(e.shape[0]) if not np.allclose(a[i], e[i])]
        if 0 < len(bad) < e.shape[0]:
            return {"category": "localized_mismatch",
                    "evidence": f"only output rows/channels {bad} differ (of {e.shape[0]}); check the tile/chunk covering them"}
    return {"category": "numerical_mismatch", "evidence": f"max abs error {np.max(np.abs(diff)):.4g}"}


# ====================================================================================================
# knowledge_base: Deterministic debugging knowledge base for the verification flow.
# ====================================================================================================

CAUSES = {
    "output_sign_inverted": {
        "categories": {"sign_inverted"},
        "suspect": "sign convention of X2 outputs (differential +/- column polarity) in the adapter or simulator",
        "fix": "check which column is subtracted from which; compare a single 1x1 case",
        "next_check": "run_case('fixed_2x2')"},
    "constant_offset": {
        "categories": {"constant_offset"},
        "suspect": "a constant bias/offset added to every output (bias or zero-point applied twice, or stale accumulator)",
        "fix": "inspect bias / zero-point handling and accumulator reset between passes",
        "next_check": "run_case('zeros') - a zero input should give a zero output"},
    "output_scaled": {
        "categories": {"scaled_output"},
        "suspect": "a scale factor applied to every output (double accumulation, wrong normalisation or a repeated pass)",
        "fix": "check whether each row/tile is accumulated or normalised more than once",
        "next_check": "run_case('identity')"},
    "output_transposed": {
        "categories": {"transposed_output", "shape_mismatch"},
        "suspect": "output matrix returned as (N, M) instead of (M, N): result orientation in the adapter",
        "fix": "transpose the result back / fix how rows of A are stacked",
        "next_check": "run_case('non_square')"},
    "weight_orientation_transposed": {
        "categories": {"interface_error", "transposed_output"},
        "suspect": "weights passed to the simulator as B.T instead of B (rows=K inputs, cols=N outputs expected); typical evidence: an error like 'incompatible shapes (m, k) @ (n, k)' where the inner dimension matches the SECOND dimension of the weight matrix",
        "fix": "pass B with shape (K, N) directly; remove any transpose in emulators/x2_adapter.py",
        "next_check": "run_case('non_square') - non-square shapes expose orientation bugs immediately"},
    "adapter_interface_mismatch": {
        "categories": {"interface_error"},
        "suspect": "argument/shape contract between the adapter and the simulator violated in a way NOT explained by a transposed weight matrix (e.g. wrong vector length or shapes that fit neither orientation)",
        "fix": "read the exception text; check rows/cols and input vector length against the weight matrix",
        "next_check": "run_case with a tiny custom A and B"},
    "mapper_dropped_fold": {
        "only_for": "workload reports that contain mapping_check pass counts (NEVER for plain matmul reports)",
        "categories": {"numerical_mismatch", "zero_output"},
        "suspect": "tiling plan misses a row fold (input rows never multiplied): fewer X2 passes than the mapper's mvm_ops; on a layer with a single fold the whole output is zero",
        "fix": "check that fold_sizes sum to patch_len and every fold is executed",
        "next_check": "compare passes_executed with mvm_ops_from_mapper in the failing report"},
    "mapper_dropped_output_channel": {
        "only_for": "workload reports that contain mapping_check pass counts (NEVER for plain matmul reports)",
        "categories": {"localized_mismatch"},
        "suspect": "a k-chunk boundary excludes output channel(s): only some output rows differ, pass count unchanged",
        "fix": "check k_chunks cover [0, K) without gaps; the failing rows identify the chunk",
        "next_check": "list k_chunks from map_layer and find the chunk containing the failing channels"},
}

CAUSE_IDS = sorted(CAUSES) + ["unknown"]


_SHAPES_RE = re.compile(r"incompatible shapes \((\d+), (\d+)\) @ \((\d+), (\d+)\)")
_DIM_RE = re.compile(r"weights \((\d+), (\d+)\), vec \((\d+),\)")


def transposed_weight_evidence(error_text):
    """Does an interface error look like 'B was passed as B.T'?  True / False / None (cannot tell).
    (m,k) @ (r,c): the inner dimension k fits the SECOND dim c but not the first r  =>  transposed weights.
    weights (r,c) with vec (v,): v fits c but not r  =>  transposed weights."""
    m = _SHAPES_RE.search(error_text or "")
    if m:
        k, r, c = int(m.group(2)), int(m.group(3)), int(m.group(4))
        return (k == c) and (k != r)
    m = _DIM_RE.search(error_text or "")
    if m:
        r, c, v = (int(x) for x in m.groups())
        return (v == c) and (v != r)
    return None


def rule_based_candidates(failures):
    """failures: list of dicts with 'diagnosis' {'category'}, optional 'mapping_check'. Returns ranked cause ids.
    A cause is proposed only when its SPECIFIC evidence exists; with no match the result is [] (= 'unknown')."""
    votes = {}
    # A shape error that fits only B.T (transposed weights) rules out a transposed OUTPUT: with a transposed output the
    # multiply itself works and only the result's orientation is wrong. Without this, the one square case that also
    # looks transposed (identity) let 'output_transposed' through for a transposed-weights bug (run #41).
    weights_proven = any(f["diagnosis"]["category"] == "interface_error" and transposed_weight_evidence(f.get("error", ""))
                         for f in failures)
    for f in failures:
        cat = f["diagnosis"]["category"]
        mc = f.get("mapping_check") or {}
        passes, mapper = mc.get("passes_executed"), mc.get("mvm_ops_from_mapper")
        for cause, info in CAUSES.items():
            if cat not in info["categories"]:
                continue
            if cause == "output_transposed" and weights_proven:
                continue
            if cause.startswith("mapper_") and not mc:
                continue                                   # mapper causes need a workload report with pass counts
            if cause == "mapper_dropped_fold" and not (passes is not None and mapper is not None and passes < mapper):
                continue                                   # needs the pass-count evidence
            if cause == "mapper_dropped_output_channel" and passes != mapper:
                continue                                   # a dropped chunk keeps the pass count
            if cat == "interface_error" and cause in ("weight_orientation_transposed", "adapter_interface_mismatch"):
                ev = transposed_weight_evidence(f.get("error", ""))
                if ev is True and cause == "adapter_interface_mismatch":
                    continue                                   # the specific cause explains it: do not also vote for the vague one
                if ev is False and cause == "weight_orientation_transposed":
                    continue                                   # shapes fit neither orientation: not a simple transpose
            if cause == "weight_orientation_transposed" and cat == "transposed_output":
                votes[cause] = votes.get(cause, 0) + 0.25   # weak: a lone square case can look transposed
                continue
            votes[cause] = votes.get(cause, 0) + 1
    return [c for c, _ in sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))]


# ====================================================================================================
# chain_debug: Evidence and root causes for a chain run that did not pass (x2c chain): the deterministic half of the debug agent (A3) for the FABulous chain.
# ====================================================================================================

REPORT = Path("reports/fab_chain_report.json")
JOBS = Path("reports/fab_jobs")
MISMATCH = re.compile(r"^FAB_SIM MISMATCH vector \d+: io_in=0x[0-9A-Fa-f]+ expected=0x([0-9A-Fa-fxXzZ]+) fabric=0x([0-9A-Fa-fxXzZ]+)\s*$", re.M)
RESULT = re.compile(r"^FAB_SIM RESULT: (PASS|FAIL) vectors=(\d+) numpy_mismatches=(\d+) rtl_mismatches=(\d+)\s*$", re.M)

CAUSES__chain_debug = {
    "llm_key_missing": {
        "suspect": "the RTL agent (A2) could not run: the API key is not set in this terminal",
        "fix": "load the key in this terminal with . ~/.config/x2c/keys.env (never paste it into chat or code), or run with --llm mock",
        "seen": "message printed by the chain"},
    "yosys_missing": {
        "suspect": "Yosys was not found by this Python, so the operator's Verilog could not be checked at all (it was NOT judged wrong)",
        "fix": "activate the project venv (it has yowasp-yosys), or pip install yowasp-yosys in it; then run the chain again",
        "seen": "real run (a test environment, 2026-11-13): the chain was started with a Python without yowasp-yosys"},
    "rtl_not_verified": {
        "suspect": "the operator's Verilog did not pass the Yosys-vs-NumPy check, so nothing later can be trusted",
        "fix": "regenerate it: x2c chain --op <op> --regen-rtl (with a real --llm), then read the mismatches it reports",
        "seen": "message printed by the chain"},
    "windows_memory_low": {
        "suspect": "Windows had too little commit headroom for Ubuntu's VM, so the stage was not started",
        "fix": "close browsers and other big programs, run `wsl --shutdown`, run the chain again (or --ignore-memory to try anyway)",
        "seen": "real runs: Ubuntu stopped at once with 1.5 GB of commit headroom"},
    "ubuntu_not_answering": {
        "suspect": "Ubuntu (WSL) did not answer or its tools were not found",
        "fix": "run `wsl --shutdown`, then `wsl -d Ubuntu -- echo hello`; if it still fails, check WSL itself (wsl --status)",
        "seen": "real runs: Ubuntu stopped answering after a crash"},
    "pins_not_connected": {
        "suspect": "the design's pins were not connected in FABulous' top wrapper, so the logic was removed or the flow stopped",
        "fix": "check that the wrapper module is the FIRST module in <op>_fab.v and that the pins were connected (see flow_console.log)",
        "seen": "real run: FABulous 2.2.0 left .io_in() empty and Yosys deleted all logic (0 logic cells)"},
    "timing_not_met": {
        "suspect": "the design is slower than the clock target: nextpnr's delay model gives a lower maximum frequency, so it wrote no bitstream",
        "fix": "lower the clock target and report the result for that target, or split the logic over more clock ticks; "
               "ask the team which clock the eFPGA side must meet",
        "seen": "real run: requant_i32_i8 reached about 7 MHz against the 12 MHz default"},
    "flow_tool_error": {
        "suspect": "FABulous, Yosys or nextpnr stopped with an error during the flow",
        "fix": "read the last lines of reports/fab_jobs/<op>/flow_console.log; fix that error, then --from-stage flow",
        "seen": "message printed by the chain"},
    "ubuntu_died_during_run": {
        "suspect": "Ubuntu stopped while the flow or the simulation was running (no result was written)",
        "fix": "close big programs, `wsl --shutdown`, then run again from the stage that stopped",
        "seen": "real runs: the simulation compile needs about 2 GB inside Ubuntu"},
    "bitstream_not_loaded": {
        "suspect": "the fabric was simulated WITHOUT a valid bitstream (an empty or wrong bitstream file), so every output is unknown ('x')",
        "fix": "compare the bitstream in the job folder with the copy in Ubuntu (size, checksum); run again with --from-stage flow to rebuild both",
        "seen": "real run: a crash left a 0-byte .bin in Ubuntu; 500 of 500 vectors mismatched with fabric=0xxx"},
    "fabric_differs_from_rtl": {
        "suspect": "the configured fabric computes defined but wrong values: the flow (synthesis, place and route, pin mapping) did not preserve the design",
        "fix": "look at the first mismatch lines in sim_console.log, then at the pin mapping (io_in/io_out bits) and the nextpnr log",
        "seen": "not seen on a real run yet; follows from the testbench's two comparisons"},
    "golden_convention_mismatch": {
        "suspect": "the fabric matches the RTL but both differ from the NumPy golden model: the operator convention (ASSUMED) is not the same in both",
        "fix": "compare the op convention in verification/rtl.py (saturation, rounding) with the Verilog; this is a specification question for the team",
        "seen": "not seen on a real run yet; follows from the testbench's two comparisons"},
}
CAUSE_IDS__chain_debug = set(CAUSES__chain_debug) | {"unknown"}


def _read(path, limit=400_000):
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")[:limit]
    except OSError:
        return None


def load_result(op, report_path=REPORT):
    """The chain result for one operator from the report; None when the report or the operator is missing."""
    text = _read(report_path, 5_000_000)
    if text is None:
        return None
    try:
        rep = json.loads(text)
    except ValueError:
        return None
    return next((r for r in rep.get("results", []) if r.get("op") == op), None)


def collect_evidence(op, result, jobs_dir=JOBS):
    """Plain facts about one chain result. Nothing here is a conclusion: only what the report and the job folder show."""
    job = Path(jobs_dir) / op
    stages = {r["stage"]: {"status": r["status"], "detail": str(r.get("detail", ""))[:600]} for r in (result or {}).get("stages", [])}
    first_bad = next((s for s, r in stages.items() if r["status"] in ("fail", "blocked", "unverified")), None)
    detail = stages[first_bad]["detail"] if first_bad else ""
    binp = job / f"{op}_fab.bin"
    sim_log = _read(job / "sim_console.log") or ""
    res = RESULT.findall(sim_log)
    lines = MISMATCH.findall(sim_log)
    unknown = [bool(re.search(r"[xXzZ]", got)) for _, got in lines]
    exit_code = (_read(job / "exit_code.txt") or "").strip() or None
    ev = {
        "op": op, "verdict": (result or {}).get("verdict"), "stages": stages, "first_bad_stage": first_bad,
        "first_bad_status": stages[first_bad]["status"] if first_bad else None, "first_bad_detail": detail,
        "job_bitstream_bytes": binp.stat().st_size if binp.exists() else None,
        "flow_exit_code": exit_code,
        "sim_result_lines": len(res),
        "sim_vectors": int(res[0][1]) if len(res) == 1 else None,
        "sim_numpy_mismatches": int(res[0][2]) if len(res) == 1 else None,
        "sim_rtl_mismatches": int(res[0][3]) if len(res) == 1 else None,
        "sim_mismatch_lines_shown": len(lines),
        "sim_fabric_outputs_unknown": bool(lines) and all(unknown),
        "sim_fabric_outputs_defined": bool(lines) and not any(unknown),
        "sim_first_mismatches": [f"expected=0x{e} fabric=0x{g}" for e, g in lines[:3]],
        "bitstream_replaced_note": "FAB_SIM NOTE:" in sim_log or "NOTE: the bitstream copy" in detail,
    }
    return ev


def rule_candidates(ev):
    """Cause ids the evidence supports, most specific first. An empty list means: the rules do not know."""
    out, stage, status, d = [], ev.get("first_bad_stage"), ev.get("first_bad_status"), (ev.get("first_bad_detail") or "")
    low = d.lower()

    def add(c):
        if c not in out:
            out.append(c)
    if stage is None:
        return out
    if status == "blocked" and "too little for ubuntu" in low:
        add("windows_memory_low")
    if stage == "rtl":
        add("yosys_missing" if "yosys not found" in low else
            "llm_key_missing" if status == "blocked" and "is not set" in low else "rtl_not_verified")
    if stage == "env" and status == "blocked" and "too little for ubuntu" not in low:
        add("ubuntu_not_answering")
    if stage == "flow":
        if "could not connect the pins" in low or ev.get("flow_exit_code") == "97":
            add("pins_not_connected")
        elif "timing not met" in low:
            add("timing_not_met")
        elif "did not finish" in low or "timed out" in low or (status == "blocked" and "too little for ubuntu" not in low):
            add("ubuntu_died_during_run")
        elif status == "fail":
            add("flow_tool_error")
    if stage == "sim":
        n, nm, rm = ev.get("sim_vectors"), ev.get("sim_numpy_mismatches"), ev.get("sim_rtl_mismatches")
        if ev.get("job_bitstream_bytes") == 0 or (status == "fail" and nm and n and nm == n and ev.get("sim_fabric_outputs_unknown")):
            add("bitstream_not_loaded")
        elif status == "fail" and nm and rm == 0:
            add("golden_convention_mismatch")
        elif status == "fail" and nm and rm and ev.get("sim_fabric_outputs_defined"):
            add("fabric_differs_from_rtl")
        elif status in ("unverified", "fail") and ev.get("sim_result_lines") == 0 and "too little for ubuntu" not in low:
            add("ubuntu_died_during_run")
    if stage == "check" and "empty" in low and "bitstream" in low:
        add("pins_not_connected")
    return out


def decide(parsed, candidates, llm_error=None):
    """The SYSTEM's answer, decided by code: a validated LLM answer, else the rules, else unknown. Returns (cause, source, checks)."""
    checks = {"json_ok": isinstance(parsed, dict), "cause_known": False, "supported_by_evidence": False}
    said = parsed.get("cause_id") if isinstance(parsed, dict) else None
    if checks["json_ok"]:
        checks["cause_known"] = said in CAUSE_IDS__chain_debug
        checks["supported_by_evidence"] = (said == "unknown") or (said in candidates)
    ok = all(checks.values())
    why = "llm said unknown" if said == "unknown" else "llm claim rejected" if checks["json_ok"] else "llm unavailable" if llm_error else "no usable llm answer"
    if ok and said != "unknown":
        return said, "llm_validated", checks
    if ok and not candidates:
        return "unknown", "llm_unknown_confirmed_by_rules", checks
    if candidates:
        return candidates[0], f"rules_fallback ({why})", checks
    return "unknown", f"unknown_fallback ({why})", checks


# ====================================================================== the chain on the BM Labs chip (x2c chain --target chip)
# Same contract as above: plain facts from the report and the job/build folders, then rules; the LLM may only pick a supported cause.
CHIP_REPORT = Path("reports/chip_chain_report.json")
CHIP_JOBS = Path("reports/chip_jobs")
CHIP_BUILD = Path("chip_build")
CHIP_MULTIPLIER_MAP = "MACC_8x8_20_map_signed.v"

CHIP_CAUSES = {
    "chip_tools_missing": {
        "suspect": "Ubuntu is missing part of the chip toolchain (OSS CAD Suite tools, fasm and numpy in the project environment, the chip repo or profile)",
        "fix": "install what the env stage lists as MISSING; tools elsewhere: set CHIP_CAD / CHIP_PY in Ubuntu; the profile: x2c chip profile",
        "seen": "real preflight output (a test environment, 2026-11-13: chipenv without fasm)"},
    "chip_python_module_missing": {
        "suspect": "the repo Makefile ran bit_gen.py with a python3 that lacks fasm (the OSS CAD Suite one came first on PATH)",
        "fix": "run uv sync --all-extras (fasm in the project environment, whose python3 the chain puts first on PATH); or set CHIP_PY to a Python that has fasm",
        "seen": "real run (your machine, 2026-11-13): every operator failed at 'bitstream'; reproduced: ModuleNotFoundError: No module named 'fasm'"},
    "chip_multiplier_setting_changed": {
        "suspect": "the repo's MULTIPLIER_MAP_PATH line changed, so chip_flow refused to override it with the corrected signed-multiplier map",
        "fix": "compare user_designs/makefile.include l.26 with hardware/rtl/MACC_8x8_20_map_signed.v; re-verify (tests/test_chip.py) "
               "before updating REPO_MULTIPLIER_LINE in chip/flow.py",
        "seen": "follows from chip_flow's own check (tests/test_chip.py); not seen on a real run"},
    "chip_pins_exceeded": {
        "suspect": "the design needs more pins than the chip's 36 IOBUF sites",
        "fix": "fewer or narrower ports: load wide operands over several ticks (as the two-step wrapper does) or keep data on the fabric",
        "seen": "real (chip example bitslice_acc_parallel, pin pre-check)"},
    "chip_over_capacity": {
        "suspect": "the design uses more of a resource than the chip has (logic cells, 18 MACC blocks, RAMs, the fabric's 2 X2 BELs)",
        "fix": "read the utilisation in the flow report; share or time-multiplex the resource, or split the design",
        "seen": "real nextpnr log (chip example macc_over: 20 multipliers on 18 MACC blocks)"},
    "chip_synth_error": {
        "suspect": "Yosys stopped on the design (syntax error, missing module, or a flip-flop type the fabric does not have)",
        "fix": "read the last lines of chip_build/chain_<op>/synth.log, fix the Verilog, run again from --from-stage rtl",
        "seen": "real Yosys logs (chip examples bitslice_acc_bad, missing_mod)"},
    "chip_bitstream_audit_failed": {
        "suspect": "the bitstream is not what the FASM asks for (V0 audit) or has the wrong size",
        "fix": "read bitstream_audit.json in chip_build/chain_<op>/; rebuild from --from-stage flow; if it repeats, report it with the audit file",
        "seen": "real bitstreams with planted bit flips (tests/test_chip.py); not on a real run"},
    "chip_flow_crashed": {
        "suspect": "the chip flow did not finish (it crashed, Ubuntu stopped, or it timed out), so no result was written",
        "fix": "read reports/chip_jobs/<op>/flow_console.log (the last lines say why); run again from --from-stage flow",
        "seen": "message printed by the chain"},
    "chip_flow_tool_error": {
        "suspect": "a chip-flow tool (Yosys, nextpnr, bit_gen) stopped with an error that no rule recognises",
        "fix": "read the log the stage detail names (chip_build/chain_<op>/<stage>.log); fix that error, then --from-stage flow",
        "seen": "message printed by the chain"},
    "chip_wrapper_check_failed": {
        "suspect": "the chip-pin wrapper around the verified core does not compute the core's result (or does not fit the pins)",
        "fix": "read the wrapper_check in the chain report; the wrapper is generated by src/x2c/verification/chain.py, so this is an x2c bug to report",
        "seen": "message printed by the chain; tests with planted wrapper faults (tests/test_chip.py)"},
    "chip_signed_multiplier": {
        "suspect": "a signed multiply on the hard MACC blocks: the repo's MACC_8x8_20_map.v is unsigned-only, so every negative operand is wrong",
        "fix": "check that chip_build/chain_<op>/Makefile sets MULTIPLIER_MAP_PATH to hardware/rtl/MACC_8x8_20_map_signed.v (chip_flow does "
               "this since the signed-multiplier fix); if it does, report the failing vectors",
        "seen": "real run (your machine, 2026-11-13): requant_i32_i8 219/485 wrong, all with negative inputs, 4 MACC blocks"},
    "chip_netlist_outputs_undefined": {
        "suspect": "the synthesized netlist drove no defined value on the result pins (x/z): a pin is undriven or a simulation model is wrong",
        "fix": "check the IOBUF model in use (hardware/verify/IOBUF_chip_sim.v, chip polarity: EN=1 drives) and that the result pins are outputs in the netlist",
        "seen": "a test environment: with the repo's IOBUF sim model every output floated"},
    "chip_netlist_differs": {
        "suspect": "the synthesized netlist computes defined but wrong values: synthesis did not preserve the design",
        "fix": "simulate the RTL wrapper and the netlist on the first failing vector; compare the techmaps used (synth.log)",
        "seen": "not seen on a real run yet; follows from the netlist simulation's comparison"},
    "chip_sim_not_finished": {
        "suspect": "the netlist simulation did not finish (no DONE line, no log, or a time-out): it hung or crashed",
        "fix": "read reports/chip_jobs/<op>/sim_console.log; a hang usually means a signal never becomes defined (see the IOBUF note)",
        "seen": "a test environment: the netlist simulation hung with the repo's IOBUF model"},
    "chip_timing_not_met": {
        "suspect": "nextpnr's delay model gives the design a lower maximum frequency than the 12 MHz target (the repo Makefile still writes a bitstream)",
        "fix": "add a pipeline register on the slowest path (as x2_engine does) or agree a lower clock with the team; timing is a nextpnr estimate",
        "seen": "real build: x2_engine_4bit 11.2 MHz against 12 MHz (x2c build)"},
    "chip_repo_modified": {
        "suspect": "the chip repo (sky130-reram-fpga or a submodule) changed while the flow ran",
        "fix": "run git -C sky130-reram-fpga status --short --ignored in Ubuntu; restore the repo; build only through chip_flow (out of the repo)",
        "seen": "message printed by the chain (tree fingerprint before/after)"},
}
CHIP_SHARED = ("yosys_missing", "llm_key_missing", "rtl_not_verified", "ubuntu_not_answering")       # demo causes that mean the same on the chip
CAUSE_IDS__chain_debug = set(CAUSES__chain_debug) | set(CHIP_CAUSES) | {"unknown"}
_SYNTH = {"syntax_error", "unknown_module", "ff_type_unsupported"}
_AUDIT = {"bitstream_audit_failed", "bitstream_size_mismatch", "empty_fasm", "unconstrained_io"}


def cause_info(cause_id):
    """suspect / fix / seen for a demo or chip cause ({} for unknown)."""
    return CAUSES__chain_debug.get(cause_id) or CHIP_CAUSES.get(cause_id) or {}


def chip_menu_ids():
    return list(CHIP_SHARED) + list(CHIP_CAUSES)


def _json(path):
    text = _read(path, 5_000_000)
    try:
        return json.loads(text) if text else None
    except ValueError:
        return None


def collect_chip_evidence(op, result, jobs_dir=CHIP_JOBS, build_dir=CHIP_BUILD):
    """Plain facts about one chip-chain result: stage results, the chip flow report, the console and simulation logs."""
    import x2c.verification.chain as cc                       # only needed for chip runs
    job, build = Path(jobs_dir) / op, Path(build_dir) / f"chain_{op}"
    stages = {r["stage"]: {"status": r["status"], "detail": str(r.get("detail", ""))[:900]} for r in (result or {}).get("stages", [])}
    first_bad = next((s for s, r in stages.items() if r["status"] in ("fail", "blocked", "unverified")), None)
    rep = _json(build / "flow_report.json") or {}
    failure = rep.get("failure") or {}
    console = _read(job / "flow_console.log") or ""
    err_lines = [l.strip() for l in console.splitlines() if re.search(r"error|no module named|refused|changed", l, re.I)]
    makefile = _read(build / "Makefile") or ""
    sim_text = _read(job / "sim.log")
    sim = None
    if sim_text is not None and op in cc.OPS:
        try:
            sim = cc.parse_netlist_log(op, sim_text)
        except ValueError:                                            # an operator the chip chain cannot wrap
            sim = None
    bad = (sim or {}).get("all_mismatches") or []
    netlist = _read(job / "netlist.v") or ""
    check = _json(job / "chip_check.json") or {}
    return {
        "op": op, "target": "chip", "verdict": (result or {}).get("verdict"), "stages": stages, "first_bad_stage": first_bad,
        "first_bad_status": stages[first_bad]["status"] if first_bad else None,
        "first_bad_detail": stages[first_bad]["detail"] if first_bad else "",
        "flow_report_status": rep.get("status"), "flow_failure_stage": failure.get("stage"), "flow_failure_cause": failure.get("cause"),
        "flow_utilisation": rep.get("utilisation"),
        "flow_console_error_lines": err_lines[-3:],
        "multiplier_line_changed": "MULTIPLIER_MAP_PATH line" in console,
        "signed_multiplier_map_in_makefile": CHIP_MULTIPLIER_MAP in makefile if makefile else None,
        "sim_status": (sim or {}).get("status"), "sim_reason": (sim or {}).get("reason"), "sim_vectors": (sim or {}).get("vectors"),
        "sim_finished": bool(sim_text) and bool(re.search(r"^DONE \d+\s*$", sim_text, re.M)),
        "sim_mismatches": len(bad), "sim_undefined_outputs": sum(1 for b in bad if b["got"] is None),
        "sim_wrong_all_have_a_negative_input": bool(bad) and all(any(v < 0 for v in b["inputs"].values()) for b in bad),
        "sim_first_mismatches": [f"inputs={b['inputs']} expected={b['expected']} got={b['got']}" for b in bad[:3]],
        "netlist_macc_blocks": len(re.findall(r"^\s*MACC_8x8_20\s*#", netlist, re.M)),
        "timing": (check.get("facts") or {}).get("fmax"),
    }


def chip_rule_candidates(ev):
    """Cause ids the chip evidence supports, most specific first. An empty list means: the rules do not know."""
    out, stage, status, d = [], ev.get("first_bad_stage"), ev.get("first_bad_status"), (ev.get("first_bad_detail") or "")
    low = d.lower()

    def add(c):
        if c not in out:
            out.append(c)
    if stage is None:
        return out
    if stage == "rtl":
        add("yosys_missing" if "yosys not found" in low else
            "llm_key_missing" if status == "blocked" and "is not set" in low else "rtl_not_verified")
    elif stage == "prep":
        add("rtl_not_verified" if "no verified core" in low else "chip_wrapper_check_failed")
    elif stage == "env":
        add("chip_tools_missing" if "ubuntu is missing" in low else "ubuntu_not_answering")
    elif stage == "flow":
        cause = ev.get("flow_failure_cause")
        if status == "blocked":
            add("ubuntu_not_answering")
        elif cause == "python_module_missing" or "no module named" in low or any("no module named" in l.lower() for l in ev.get("flow_console_error_lines") or []):
            add("chip_python_module_missing")
        elif ev.get("multiplier_line_changed"):
            add("chip_multiplier_setting_changed")
        elif cause == "pin_budget_exceeded":
            add("chip_pins_exceeded")
        elif cause == "over_capacity":
            add("chip_over_capacity")
        elif cause in _SYNTH:
            add("chip_synth_error")
        elif cause in _AUDIT:
            add("chip_bitstream_audit_failed")
        elif "timed out" in low or "did not finish" in low or "no flow report" in low:
            add("chip_flow_crashed")
        elif status == "fail":
            add("chip_flow_tool_error")
    elif stage == "sim":
        if status == "blocked":
            add("ubuntu_not_answering")
        elif not ev.get("sim_finished") or "timed out" in low or "wrote no log" in low:
            add("chip_sim_not_finished")
        elif status == "fail" and ev.get("sim_mismatches"):
            if ev.get("netlist_macc_blocks") and ev.get("sim_wrong_all_have_a_negative_input") and not ev.get("sim_undefined_outputs"):
                add("chip_signed_multiplier")
            elif ev.get("sim_undefined_outputs") == ev.get("sim_mismatches"):
                add("chip_netlist_outputs_undefined")
            else:
                add("chip_netlist_differs")
    elif stage == "check":
        if "chip repo changed" in low:
            add("chip_repo_modified")
        elif "timing not met" in low:
            add("chip_timing_not_met")
    return out


# ====================================================================================================
# debug_tools: Tools for the debug agent (A3). All deterministic; the LLM only decides which to call and how to interpret.
# ====================================================================================================

MAX_SHOWN = 6
_BLIND = {"on": False}


def set_blind_mode(on=True):
    """Evaluation only (NOT exposed to the LLM): hide the rule engine's ranked answer from diagnose_report,
    so a benchmark measures the LLM's own reasoning instead of its ability to copy the answer key."""
    _BLIND["on"] = bool(on)


def _load(report_path):
    return json.loads(Path(safe_report_path(report_path)).read_text())


def _failures(rep):
    return [dict(r, diagnosis=classify_failure(r)) for r in rep["results"] if not r["passed"]]


def diagnose_report(report_path: str):
    """Group failures by category, show the most informative ones and the knowledge-base candidate causes."""
    rep = _load(report_path)
    fails = _failures(rep)
    cats = {}
    for f in fails:
        c = f["diagnosis"]["category"]; cats[c] = cats.get(c, 0) + 1
    shown = [{k: f.get(k) for k in ("test", "shape", "diagnosis", "error", "mapping_check", "first_failing_layer", "reason")}
             for f in fails[:MAX_SHOWN]]
    kind = "workload_report (has mapper pass counts)" if any("mapping_check" in r for r in rep["results"]) \
        else "matmul_suite_report (no mapper involved)"
    out = {"report_kind": kind, "total": rep["total"], "failed": len(fails), "failure_categories": cats,
           "examples": shown, "examples_shown": len(shown), "evidence_level": rep.get("level")}
    if not _BLIND["on"]:
        cands = rule_based_candidates(fails)
        out["rule_based_candidates"] = cands
        out["candidate_details"] = {c: {k: CAUSES[c][k] for k in ("suspect", "fix", "next_check")} for c in cands[:3]}
    return out


def reproduce_failure(report_path: str, test_name: str):
    """Re-run one failing test with the CURRENT backend to see whether the failure is deterministic."""
    names = {r["test"] for r in _load(report_path)["results"]}
    if test_name not in names:
        return {"error": f"'{test_name}' is not in that report", "available": sorted(names)[:30]}
    import x2c.verification.agent_tools as tools
    import x2c.verification.x2_checks as workloads           # these run the X2 simulator: imported only when needed
    if test_name in workloads.WORKLOADS:
        r = workloads.run_workload(test_name)
    else:
        r = tools.run_case(test_name)
        if "error" in r:
            return {"error": f"cannot rerun '{test_name}' (only matmul cases and synthetic conv workloads supported)"}
    return {"test": test_name, "reproduced": not r["passed"], "diagnosis": classify_failure(r),
            "mapping_check": r.get("mapping_check")}


def check_hypothesis(report_path: str, test_name: str, hypothesis: str):
    """Numerically test a hypothesis about expected vs actual of a failing test."""
    row = next((r for r in _load(report_path)["results"] if r["test"] == test_name), None)
    if row is None or row.get("actual") is None:
        return {"error": f"no comparable numbers for '{test_name}'"}
    e, a = np.asarray(row["expected"], float), np.asarray(row["actual"], float)
    if hypothesis == "negated":
        ok = e.shape == a.shape and bool(np.allclose(a, -e)); ev = "actual == -expected"
    elif hypothesis == "transposed":
        ok = e.ndim == 2 and a.T.shape == e.shape and bool(np.allclose(a.T, e)); ev = "actual.T == expected"
    elif hypothesis == "constant_offset":
        d = a - e if e.shape == a.shape else None
        ok = d is not None and bool(np.allclose(d, d.flat[0])) and not np.isclose(d.flat[0], 0)
        ev = f"actual - expected is constant ({d.flat[0]:.4g})" if ok else "difference is not constant"
    elif hypothesis == "scaled":
        m = e != 0
        r = a[m] / e[m] if e.shape == a.shape and m.any() else None
        ok = r is not None and bool(np.allclose(r, r[0])) and not np.isclose(r[0], 1)
        ev = f"actual = {r[0]:.4g} x expected" if ok else "ratio is not constant"
    elif hypothesis == "localized_rows":
        bad = [i for i in range(e.shape[0]) if e.shape == a.shape and not np.allclose(a[i], e[i])] if e.ndim == 2 else []
        ok = 0 < len(bad) < e.shape[0]; ev = f"differing rows/channels: {bad}"
    else:
        return {"error": "unknown hypothesis", "allowed": ["negated", "transposed", "constant_offset", "scaled", "localized_rows"]}
    return {"test": test_name, "hypothesis": hypothesis, "explains_failure": ok, "evidence": ev}


def run_experiment(report_path: str, experiment: str, params: dict = None):
    """G97: check a precise claim 'every output == f(expected)' on EVERY test of the report (code decides)."""
    from x2c.verification import experiments
    return experiments.check(_load(report_path), experiment, params or {})   # same path rules as the other tools


DEBUG_TOOLS = {"diagnose_report": diagnose_report, "reproduce_failure": reproduce_failure,
               "check_hypothesis": check_hypothesis, "run_experiment": run_experiment}
_RP = {"report_path": {"type": "string"}}
DEBUG_TOOL_SCHEMAS = [
    {"name": "diagnose_report", "description": "Group the failures in a report by category, show examples and candidate root causes from the knowledge base.",
     "input_schema": {"type": "object", "properties": dict(_RP)}},
    {"name": "reproduce_failure", "description": "Re-run one failing test with the current backend to check that the failure is deterministic.",
     "input_schema": {"type": "object", "properties": dict(_RP, test_name={"type": "string"})}},
    {"name": "check_hypothesis", "description": "Numerically test a hypothesis (negated, transposed, constant_offset, scaled, localized_rows) on one failing test.",
     "input_schema": {"type": "object", "properties": dict(_RP, test_name={"type": "string"}, hypothesis={"type": "string"})}},
    {"name": "run_experiment", "description": "Prove a cause the menu lacks: check 'every output == f(expected)' on every test. experiment: "
     "clipped(lo,hi), wrapped(bits), swapped_columns(i,j), swapped_rows(i,j), zeroed_row(row), zeroed_column(col), running_sum(axis), "
     "rows_late(by); params: a JSON object with exactly those keys. holds=true only if it explains every failure and contradicts no test.",
     "input_schema": {"type": "object", "properties": dict(_RP, experiment={"type": "string"}, params={"type": "object"})}},
]


def call_debug_tool(name, arguments):
    """Untrusted-LLM entry point: unknown tools/args rejected, report paths confined to reports/*.json."""
    if name not in DEBUG_TOOLS:
        return {"error": f"unknown tool '{name}'", "available": sorted(DEBUG_TOOLS)}
    allowed = next(x for x in DEBUG_TOOL_SCHEMAS if x["name"] == name)["input_schema"]["properties"]
    args = dict(arguments or {})
    if set(args) - set(allowed):
        return {"error": f"unknown arguments {sorted(set(args) - set(allowed))}; allowed: {sorted(allowed)}"}
    try:
        return DEBUG_TOOLS[name](**args)
    except (TypeError, ValueError, FileNotFoundError, KeyError) as e:
        return {"error": f"{type(e).__name__}: {e}"}


# ====================================================================================================
# deploy_debug: A3 in the model-level simulation flow (G23): when `x2c deploy` finds a step whose X2 result is not the golden model's,
# ====================================================================================================

REPORT_NAME = "deploy_debug_report.json"           # inside the reports/ folder A3's tools may read (report_paths)
MAX_POSITIONS = 256
LEVEL = "python_behavioral_X2_model_vs_numpy_golden (deploy; NOT RTL, NOT silicon)"


def _as2d(a):
    a = np.asarray(a)
    if a.ndim == 0:
        return a.reshape(1, 1)
    if a.ndim == 1:
        return a.reshape(-1, 1)
    return a.reshape(a.shape[0], -1)[:, :MAX_POSITIONS]


def first_bad(rows):
    return next((r for r in rows if not r["exact"]), None)


def layer_check(net, gold, s, matmul):
    """Re-run X2 layer s on its golden input: accumulators and output, actual vs expected."""
    src = N._src(gold, s)
    K = s.attrs["K"]
    want_acc = N._matmul_ref(src - s.model_zp, s)
    P, hw = N.im2col(src, s)
    y_u = np.asarray(matmul(s, P), dtype=np.int64)                         # the X2's own sums (positions, K)
    corr = (s.in_zp + s.model_zp) * s.W.reshape(K, -1).sum(axis=1)
    y_want = (want_acc.reshape(K, -1) + corr[:, None]).T                    # what the X2 should have returned
    acc = (y_u - corr).T
    acc = acc.reshape(-1) if hw is None else acc.reshape(-1, *hw)
    got_out = N.epilogue(acc, s)
    return {"x2_expected": y_want.T, "x2_actual": y_u.T if y_u.shape == y_want.shape else y_u,
            "out_expected": gold[s.out], "out_actual": got_out,
            "acc_equal": bool(y_u.shape == y_want.shape and np.array_equal(y_u, y_want)),
            "out_equal": bool(np.array_equal(got_out, gold[s.out]))}


def _default_path():
    return REPORTS_DIR / REPORT_NAME


def build_report(net, gold, t, rows, matmul, path=None):
    """Write A3's report for the first failing step. Returns the report dict (None if every step is exact)."""
    bad = first_bad(rows)
    if bad is None:
        return None
    step = next(s for s in net.steps if (s.name if isinstance(s, N.Layer) else s[1]) == bad["step"])
    results, facts = [], {"first_failing_step": bad["step"], "kind": bad["kind"],
                          "failing_steps": [r["step"] for r in rows if not r["exact"]]}
    # an X2 error can be hidden by requantisation (rounding, clamping) in earlier layers: find the first layer whose
    # X2 sums are wrong on its golden input, up to the first step whose output is wrong
    c = None
    for s in net.steps:
        if isinstance(s, N.Layer):
            cs = layer_check(net, gold, s, matmul)
            if not cs["acc_equal"]:
                if s is not step:
                    facts["hidden_earlier"] = (f"{s.name}: X2 sums already wrong, but its INT8 output was still exact "
                                               f"(requantisation hid it); the first wrong output is {bad['step']}")
                step, c = s, cs
                facts["first_failing_step"], facts["kind"] = s.name, "x2_layer"
                break
        if (s.name if isinstance(s, N.Layer) else s[1]) == bad["step"]:
            break
    if isinstance(step, N.Layer):
        c = c or layer_check(net, gold, step, matmul)
        facts.update(acc_equal=c["acc_equal"], out_equal=c["out_equal"],
                     where=("the X2 path (accumulators differ)" if not c["acc_equal"] else
                            "the epilogue (accumulators exact, INT8 output differs)" if not c["out_equal"] else
                            "not reproduced on the golden input (the error comes from an earlier step)"))
        results.append({"test": f"{step.name} X2 sums (channels x positions)", "passed": c["acc_equal"],
                        "shape": list(np.shape(c["x2_expected"])), "expected": _as2d(c["x2_expected"]).tolist(),
                        "actual": _as2d(c["x2_actual"]).tolist(), "first_failing_layer": step.name})
        results.append({"test": f"{step.name} int8 output", "passed": c["out_equal"], "shape": list(np.shape(c["out_expected"])),
                        "expected": _as2d(c["out_expected"]).tolist(), "actual": _as2d(c["out_actual"]).tolist(),
                        "first_failing_layer": step.name})
    else:
        e, a = gold[step[1]], t[step[1]]
        results.append({"test": f"{step[1]} ({step[0]})", "passed": False, "shape": list(np.shape(e)),
                        "expected": _as2d(e).tolist(), "actual": _as2d(a).tolist(), "first_failing_layer": step[1]})
    rep = {"total": len(results), "passed": sum(r["passed"] for r in results), "level": LEVEL, "facts": facts,
           "results": results}
    path = Path(path or _default_path())
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(rep, default=int), encoding="utf-8")
    return rep


def diagnose(net, gold, t, rows, matmul, llm=None, path=None):
    """Build the evidence and ask A3 (llm=None: the rule stand-in, free). Returns A3's result plus the facts."""
    path = Path(path or _default_path())
    rep = build_report(net, gold, t, rows, matmul, path)
    if rep is None:
        return None
    from x2c.agents.debug import run_debug_agent
    from x2c.agents.llm import MockDebugLLM
    d = run_debug_agent(llm or MockDebugLLM(), str(path), log_path=str(path.parent / "deploy_debug_log.jsonl"))
    from x2c.verification.casebook import capture          # G82: a real failure becomes a candidate benchmark case
    said = d.get("diagnosis") or {}
    case = capture(path, source=f"deploy {getattr(net, 'name', '?')}", rules_alone=(d["rule_based_baseline"] or ["unknown"])[0],
                   a3_cause=said.get("cause_id"), a3_reason=said.get("explanation"))
    return {"facts": rep["facts"], "casebook_id": case, "final_cause": d["final_cause"], "final_cause_source": d["final_cause_source"],
            "known_fix": d.get("known_fix_for_cause") or _fix(d["final_cause"]),
            "observed_failure_categories": d["observed_failure_categories"], "rule_based_baseline": d["rule_based_baseline"],
            "report": str(path), "model": d.get("model"), "cost_usd": d.get("cost_usd")}


def _fix(cause):
    return (CAUSES.get(cause) or {}).get("fix")


# ====================================================================================================
# build_triage: A3 on a whole build record (reports/pipeline/build.json): the first failing stage, its log, a cause
# ====================================================================================================

BUILD_RECORD = Path("reports/pipeline/build.json")
BUILD_CAUSES = {
    "build_tool_missing": {"suspect": "a tool the stage needs is not installed (the tool probe recorded it as MISSING)",
                           "fix": "install the OSS CAD Suite release the project pins and put its bin/ first on PATH; run again"},
    "build_fabulous_missing": {"suspect": "FABulous is not installed, so the fabric's tile Verilog cannot be generated",
                               "fix": "uv pip install the FABulous revision named in verification/fabric_sim.py (FABULOUS_PIP)"},
    "build_python_module_missing": {"suspect": "a Python package is missing in the environment that ran the stage",
                                    "fix": "uv sync --all-extras, or uv run --with <package> as the stage's command says"},
    "build_input_missing": {"suspect": "an input the stage reads is not there (BMsemi_Model, the chip repo, a bundle or bitstream)",
                            "fix": "run the stage that makes it first, or clone the pinned repositories (config/external_repos.json)"},
    "x2_interface_not_selected": {"suspect": "the X2 never accepted a command: the X2 IP has new pins (two interfaces since "
                                             "950101a) and the direct interface is not selected (interface_sel left open)",
                                  "fix": "connect the X2's new pins as the chip's src/fabric_wrapper.sv does: interface_sel = 0, "
                                         "i_Levelsh_enable = 0, Wishbone inputs 0; then x2c chip profile and x2c recheck"},
    "build_timed_out": {"suspect": "the stage ran out of time (a simulation that never finished, or a slow machine)",
                        "fix": "read the end of the stage log; a hang in simulation usually means a signal never became defined"},
    "fabric_x2_settings_wrong": {"suspect": "the X2 settings that come out of the fabric's configuration bits differ from the engine's",
                                 "fix": "rebuild the engine bitstream (x2c build --example x2_engine2) and compare its X2 parameters"},
    "fabric_results_differ": {"suspect": "the engine's bitstream on the configured fabric computes different values than the engine RTL",
                              "fix": "replay the same layer with --engine rtl: exact there means the bitstream or the fabric, not the program"},
    "values_not_exact": {"suspect": "a check compared values and found a difference (the X2 path, the bytes or the reference)",
                         "fix": "x2c agent a3 on that model's deploy names the first wrong layer and the pattern (sign, offset, scale)"},
    "chip_flow_failed": {"suspect": "the chip flow (Yosys, nextpnr, bit_gen) failed for a design",
                         "fix": "x2c agent a3 --target chip reads that design's flow report and names the cause"},
}
BUILD_RULES = [      # (cause, regular expression on the stage summary + log tail), most specific first
    ("build_fabulous_missing", r"FABulous is not installed"),
    ("fabric_x2_settings_wrong", r"FABRIC_X2_SETTINGS_MISMATCH|X2 settings from the bitstream WRONG"),
    ("build_python_module_missing", r"No module named|ModuleNotFoundError|has no \["),
    ("build_tool_missing", r"not on PATH|command not found|missing: (yosys|nextpnr|iverilog|verilator|sby)"),
    ("build_input_missing", r"not found|No such file|clone it|BMsemi_Model \(clone"),
    ("x2_interface_not_selected", r"waiting for cmd_ready|beat \d+ not accepted|interface_sel"),
    ("build_timed_out", r"timed out|TimeoutExpired|did not finish"),
    ("fabric_results_differ", r"configured fabric NOT exact|CONFIGURED FABRIC NOT EXACT"),
    ("chip_flow_failed", r"flow failed|over_capacity|pin_budget|synth.*error|bitstream audit"),
    ("values_not_exact", r"NOT VERIFIED|WRONG|not exact|mismatch"),
]


def build_triage(record_path=BUILD_RECORD, log_lines=40):
    """Rules only (no model): the first failing stage of a build record, the evidence, and the cause the rules support.
    Returns {"verdict", "first_failing_stage", "cause", "suspect", "fix", "evidence"}."""
    rec = json.loads(Path(record_path).read_text(encoding="utf-8"))
    stage = next((s for s in rec.get("stages", []) if s.get("status") == "ran" and s.get("passed") is False), None)
    if stage is None:
        return {"verdict": rec.get("verdict"), "first_failing_stage": None, "cause": None,
                "suspect": "no stage failed", "fix": None, "evidence": {}}
    log = Path(stage["log"]) if stage.get("log") else None
    tail = (_read(log) or "").splitlines()[-log_lines:] if log else []
    missing_tools = [t["tool"] for t in rec.get("tools", []) if t.get("exit_code") is None]
    text = "\n".join([str(stage.get("summary") or ""), *tail])
    cause = next((c for c, rx in BUILD_RULES if re.search(rx, text, re.I)), None)
    if cause is None and missing_tools:
        cause = "build_tool_missing"
    info = BUILD_CAUSES.get(cause, {"suspect": "no rule recognises this failure", "fix": "read the stage log"})
    return {"verdict": rec.get("verdict"), "first_failing_stage": stage["key"], "stage_title": stage.get("title"),
            "cause": cause or "unknown", "suspect": info["suspect"], "fix": info["fix"],
            "evidence": {"summary": stage.get("summary"), "log": stage.get("log"), "log_tail": tail[-8:],
                         "tools_missing": missing_tools, "expected_but_missing": stage.get("expected_but_missing")}}
