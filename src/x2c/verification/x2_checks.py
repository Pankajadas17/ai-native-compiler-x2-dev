"""Merged modules: matmul_check, faults, x2_adapter, workloads, layer_exec, model_workloads."""
import hashlib
import json
import json as json__x2_adapter
import numpy as np
import numpy as np__faults
import numpy as np__layer_exec
import numpy as np__model_workloads
import numpy as np__workloads
import numpy as np__x2_adapter
import time
import x2c.frontend.bmsemi_models as B
import zlib
from collections import Counter
from collections import Counter as Counter__model_workloads
from collections import deque
from pathlib import Path
from pathlib import Path as Path__x2_adapter
from x2c import paths
from x2c.compiler.ir import build_ir_from_chain_workload
from x2c.compiler.ir import build_ir_from_compiler_graph
from x2c.compiler.ir import validate_ir
from x2c.compiler.partition import load_hardware
from x2c.compiler.partition import propose_partition_baseline
from x2c.compiler.partition import validate_partition
from x2c.frontend.bmsemi_models import all_workloads
from x2c.frontend.bmsemi_models import GRAPH
from x2c.frontend.bmsemi_models import map_layer
from x2c.frontend.bmsemi_models import map_layer as map_layer__layer_exec
from x2c.frontend.bmsemi_models import map_layer as map_layer__model_workloads
from x2c.frontend.bmsemi_models import map_layer as map_layer__workloads
from x2c.frontend.sources import COMPILER_V2
from x2c.frontend.sources import ReadOnlyRepo


# ====================================================================================================
# matmul_check: The first experiment (2x2 matmul on the BMsemi X2 simulator): golden result, comparison, test cases, report.
# ====================================================================================================

def golden_matmul(A, B):
    """Float reference A @ B."""
    return np.asarray(A, dtype=float) @ np.asarray(B, dtype=float)


def compare(expected, actual, atol=0.0):
    e, a = np.asarray(expected, float), np.asarray(actual, float)
    if e.shape != a.shape:
        return {"passed": False, "reason": f"shape {e.shape} != {a.shape}", "max_abs_err": None}
    err = float(np.max(np.abs(e - a))) if e.size else 0.0
    return {"passed": bool(err <= atol), "reason": "ok" if err <= atol else "mismatch", "max_abs_err": err}


def make_cases(seed=0, n_random=20):
    rng = np.random.default_rng(seed)
    cases = [("fixed_2x2", np.array([[1, 2], [3, 4]]), np.array([[5, 6], [7, 8]])),
             ("zeros", np.zeros((3, 3)), np.ones((3, 3))),
             ("identity", np.eye(4), np.arange(16).reshape(4, 4)),
             ("negatives", np.array([[-1, 2], [3, -4]]), np.array([[5, -6], [-7, 8]])),
             ("non_square", np.arange(6).reshape(2, 3), np.arange(12).reshape(3, 4))]
    for i in range(n_random):
        m, k, n = rng.integers(1, 9, 3)
        cases.append((f"random_{i}", rng.integers(-8, 9, (m, k)), rng.integers(-8, 9, (k, n))))
    return cases


def write_report(results, path="reports/report.json"):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    summary = {"timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "level": "python_behavioral_simulation (NOT RTL, NOT silicon)",
               "total": len(results), "passed": sum(r["passed"] for r in results),
               "results": results}
    Path(path).write_text(json.dumps(summary, indent=2))
    return summary


def run_one(name, A, B, x2_fn=None):
    """One case: golden (NumPy) vs the X2 (default: BMsemi's simulator through x2c.verification.x2_checks); x2_fn is
    injectable so tests can plug in a deliberately broken X2 (fault injection)."""
    if x2_fn is None:
        x2_fn = x2_matmul_report__x2_adapter
    exp = golden_matmul(A, B)
    base = {"test": name, "shape": list(exp.shape), "expected": exp.tolist()}
    try:
        x2 = x2_fn(A, B)
    except Exception as e:  # interface problems become structured failures, not crashes
        return {**base, "actual": None, "passed": False, "reason": "exception",
                "error": f"{type(e).__name__}: {e}", "max_abs_err": None}
    return {**base, "actual": x2["output"].tolist(),
            "total_cycles": x2["total_cycles"],
            "energy_configured_subtotal_J": x2["energy_configured_subtotal_J"],
            "energy_status": x2["energy_status"], "simulator_status": x2["final_status"],
            "backend": x2["backend"], "physical_hardware": x2["physical_hardware"],
            "source_commit": x2["source_commit"], **compare(exp, x2["output"])}


def run_all(x2_fn=None, seed=0, n_random=20, report_path="reports/report.json"):
    """The 25 fixed matmul cases (make_cases) through run_one, written to report_path."""
    results = [run_one(n, A, B, x2_fn) for n, A, B in make_cases(seed=seed, n_random=n_random)]
    return write_report(results, path=report_path)


# ====================================================================================================
# faults: Deliberately BROKEN X2 wrappers. Each wraps the real simulator, then corrupts one thing.
# ====================================================================================================

def x2_matmul_report(A, B):
    """BMsemi's X2 simulator (imported only when a fault is used, so this module loads without BMsemi_Model)."""
    return x2_matmul_report__x2_adapter(A, B)


def _mutate(fn):
    def broken(A, B):
        r = x2_matmul_report(A, B)
        r["output"] = fn(r["output"])
        return r
    return broken

sign_flip = _mutate(lambda o: -o)
off_by_one = _mutate(lambda o: o + 1)
doubled = _mutate(lambda o: o * 2)
transposed_output = _mutate(lambda o: o.T)

def transposed_weights(A, B):          # the exact bug in the old adapter
    return x2_matmul_report(A, np__faults.asarray(B).T)


# ---- mapper bugs (a WRONG tiling plan) used for workload fault injection ----
def drop_last_fold(m):
    m["fold_sizes"] = m["fold_sizes"][:-1]; return m

def drop_last_output_channel(m):
    (k0, k1) = m["k_chunks"][-1]; m["k_chunks"] = m["k_chunks"][:-1] + [(k0, k1 - 1)]; return m


# ---- UNSEEN bugs: deliberately NOT in the knowledge base; the honest diagnosis is "unknown" ----
clipped_output = _mutate(lambda o: np__faults.clip(o, -20, 20))          # saturation of outputs
stale_accumulator = _mutate(lambda o: np__faults.cumsum(o, axis=0))       # each row also carries the previous row's result


# ---- HOLDOUT bugs: created after tuning on the UNSEEN ones. Never tune prompts/rules against these. ----
swap_first_two_columns = _mutate(lambda o: o[:, [1, 0] + list(range(2, o.shape[1]))] if o.shape[1] >= 2 else o)
int8_wraparound = _mutate(lambda o: ((o + 128) % 256) - 128)
zero_last_row = _mutate(lambda o: np__faults.vstack([o[:-1], np__faults.zeros((1, o.shape[1]))]) if o.shape[0] > 1 else o)


# ---- LATENT bugs: invisible to the small-value fixed suite, only triggered by extreme values / long K ----
def latent_wrap16(A, B):                    # 16-bit accumulator wrap: only when |output| >= 32768
    r = x2_matmul_report(A, B); o = r["output"]
    r["output"] = ((o + 32768) % 65536) - 32768
    return r

def latent_long_k(A, B):                    # last row of B ignored when the inner dimension exceeds 8
    B = np__faults.array(B, dtype=float)
    if B.shape[0] > 8:
        B[-1] = 0
    return x2_matmul_report(A, B)

def latent_int8_min_clamp(A, B):            # INT8 minimum -128 silently treated as -127
    return x2_matmul_report(np__faults.maximum(np__faults.asarray(A, float), -127), np__faults.maximum(np__faults.asarray(B, float), -127))


# ---- EXTENDED bugs (G82): hardware- and compiler-style mistakes, to grow A4's benchmark from 13 to 29 planted bugs ----
_np = np__faults


def _inputs(fn_a=None, fn_b=None):
    def broken(A, B):
        A, B = _np.asarray(A, float), _np.asarray(B, float)
        return x2_matmul_report(fn_a(A) if fn_a else A, fn_b(B) if fn_b else B)
    return broken


def _shift_rows(o):                         # results arrive one row late (a pipeline register too many)
    return _np.vstack([_np.zeros((1, o.shape[1])), o[:-1]]) if o.shape[0] > 1 else _np.zeros_like(o)

def _shift_cols(o):                         # column address off by one
    return _np.hstack([_np.zeros((o.shape[0], 1)), o[:, :-1]]) if o.shape[1] > 1 else _np.zeros_like(o)

def _copy_first_col(o):                     # column 1 reads column 0's result
    o = o.copy()
    if o.shape[1] > 1:
        o[:, 1] = o[:, 0]
    return o

def _double_second_half(o):                 # wrong shift for one bank of columns
    o = o.copy(); o[:, o.shape[1] // 2:] *= 2
    return o

def _last_col_zero(o):
    o = o.copy(); o[:, -1] = 0
    return o

def _even(v):                               # the lowest bit lost (one digit / slice not added back)
    return _np.floor(v / 2) * 2

def _drop_msb(v):                           # the 64s digit of a value is lost (only for |v| >= 64)
    return _np.where(_np.abs(v) >= 64, v - _np.sign(v) * 64, v)

def _rows_beyond_16(B):                     # rows past the 16th of the inner dimension never programmed
    B = B.copy()
    if B.shape[0] > 16:
        B[16:] = 0
    return B


ext_row_shift = _mutate(_shift_rows)
ext_column_shift = _mutate(_shift_cols)
ext_first_column_copied = _mutate(_copy_first_col)
ext_second_half_doubled = _mutate(_double_second_half)
ext_last_column_zero = _mutate(_last_col_zero)
ext_output_lsb_lost = _mutate(_even)
ext_relu_applied = _mutate(lambda o: _np.maximum(o, 0))
ext_abs_output = _mutate(lambda o: _np.abs(o))
ext_negatives_off_by_one = _mutate(lambda o: _np.where(o < 0, o - 1, o))
ext_cap_14bit = _mutate(lambda o: _np.clip(o, -8191, 8191))          # a 14-bit count cap leaking into the output
ext_negative_bank_lost = _inputs(fn_b=lambda B: _np.maximum(B, 0))
ext_positive_bank_lost = _inputs(fn_b=lambda B: _np.minimum(B, 0))
ext_input_lsb_lost = _inputs(fn_a=_even)
ext_weight_lsb_lost = _inputs(fn_b=_even)
ext_input_msb_lost = _inputs(fn_a=_drop_msb)
ext_rows_beyond_16_lost = _inputs(fn_b=_rows_beyond_16)

EXTENDED = [("EXT_row_shift", ext_row_shift), ("EXT_column_shift", ext_column_shift),
            ("EXT_first_column_copied", ext_first_column_copied), ("EXT_second_half_doubled", ext_second_half_doubled),
            ("EXT_last_column_zero", ext_last_column_zero), ("EXT_output_lsb_lost", ext_output_lsb_lost),
            ("EXT_relu_applied", ext_relu_applied), ("EXT_abs_output", ext_abs_output),
            ("EXT_negatives_off_by_one", ext_negatives_off_by_one), ("EXT_cap_14bit", ext_cap_14bit),
            ("EXT_negative_bank_lost", ext_negative_bank_lost), ("EXT_positive_bank_lost", ext_positive_bank_lost),
            ("EXT_input_lsb_lost", ext_input_lsb_lost), ("EXT_weight_lsb_lost", ext_weight_lsb_lost),
            ("EXT_input_msb_lost", ext_input_msb_lost), ("EXT_rows_beyond_16_lost", ext_rows_beyond_16_lost)]


# ====================================================================================================
# x2_adapter: Merged modules: x2_adapter, benchmark.
# ====================================================================================================

# ====================================================================================================
# x2_adapter: X2 adapter - the ONLY file in x2c that talks to the BMsemi X2 simulator.
# ====================================================================================================

_SIMULATE = None


def simulate(cfg):
    """The BMsemi simulator's simulate(cfg), imported on first use (no fallback: a clear error if it is missing)."""
    global _SIMULATE
    if _SIMULATE is None:
        try:
            from BMsemi_Model.bm_models.core.pe import simulate as real
        except ModuleNotFoundError as e:  # no silent fallback on purpose
            raise ModuleNotFoundError(
                "Cannot import the real BMsemi simulator. Run this from the project folder "
                "and make sure the BMsemi_Model folder is inside it (see README)."
            ) from e
        _SIMULATE = real
    return _SIMULATE(cfg)


def x2_vecmat_full(weights, vec):
    """One 'vector x matrix' pass. weights (K,N), vec (K,). Returns the full simulator dict."""
    W = np__x2_adapter.asarray(weights, dtype=float)
    v = np__x2_adapter.asarray(vec, dtype=float)
    if W.ndim != 2 or v.ndim != 1:
        raise ValueError("weights must be 2D and vec 1D")
    if W.shape[0] != v.shape[0]:
        raise ValueError(f"dimension mismatch: weights {W.shape}, vec {v.shape}")
    r = simulate({"rows": W.shape[0], "cols": W.shape[1],
                  "weights": W.tolist(), "input": v.tolist()})
    if r.get("backend") != "behavioral_simulator" or r.get("physical_hardware") is not False:
        raise RuntimeError(f"Unexpected backend, not the original simulator: {r.get('backend')}")
    return r


def x2_vecmat(weights, vec):
    r = x2_vecmat_full(weights, vec)
    return np__x2_adapter.asarray(r["output"], dtype=float), r["total_cycles"]


def x2_matmul(A, B):
    """A (M,K) @ B (K,N): one simulator pass per row of A."""
    A = np__x2_adapter.asarray(A, dtype=float); B = np__x2_adapter.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError(f"incompatible shapes {A.shape} @ {B.shape}")
    outs, cycles = [], 0
    for row in A:
        o, c = x2_vecmat(B, row)
        outs.append(o); cycles += c
    return np__x2_adapter.asarray(outs, dtype=float), cycles


def x2_matmul_report__x2_adapter(A, B):
    """Like x2_matmul but keeps simulator metadata for the verification report."""
    A = np__x2_adapter.asarray(A, dtype=float); B = np__x2_adapter.asarray(B, dtype=float)
    if A.ndim != 2 or B.ndim != 2 or A.shape[1] != B.shape[0]:
        raise ValueError(f"incompatible shapes {A.shape} @ {B.shape}")
    rows = [x2_vecmat_full(B, r) for r in A]
    return {
        "output": np__x2_adapter.asarray([r["output"] for r in rows], dtype=float),
        "total_cycles": int(sum(r["total_cycles"] for r in rows)),
        "energy_configured_subtotal_J": float(sum(r["energy"]["configured_subtotal_J"] for r in rows)),
        "energy_status": rows[-1]["energy"]["status"],  # unset costs are None, never 0
        "final_status": rows[-1]["status"],
        "backend": rows[-1]["backend"],
        "physical_hardware": rows[-1]["physical_hardware"],
        "source_commit": rows[-1]["source_commit"],
    }


# the benchmark's imports come after the adapter: layer_exec imports x2_vecmat from here

# ====================================================================================================
# benchmark: Benchmark orchestrator: BMsemi_Model (read-only) -> local WorkloadSpec -> existing verification pipeline.
# ====================================================================================================

LEVEL = "python_behavioral_simulation (NOT RTL, NOT silicon)"
PLANS = {}                      # workload id -> baseline partition plan (filled per run)
DEFAULT_REPORT = "reports/benchmark_report.json"

# Status of each stage across the whole project (this benchmark run itself executes S02-S04 only; the others run from
# their own scripts). "where": the code that implements it (tests/test_bmsemi.py checks it exists); "missing": what a
# partial stage still lacks. Updated 2026-11-13 for the BM Labs chip (sky130-reram-fpga, 32x32 X2, 4-bit cells).
STAGE_STATUS = [
    {"id": "S01", "name": "model input / selection", "status": "implemented",
     "how": "read-only BMsemi_Model adapter + catalog + normalised WorkloadSpec",
     "where": ["src/x2c/frontend/sources.py", "src/x2c/frontend/bmsemi_models.py"]},
    {"id": "S02", "name": "golden math / PE validation", "status": "implemented",
     "how": "independent NumPy oracles vs the X2 behavioural simulator",
     "where": ["src/x2c/verification/x2_checks.py"]},
    {"id": "S03", "name": "typed IR / graph validation", "status": "partial",
     "how": "typed local IR + shape inference for the compiler V2 graph and sequential models",
     "missing": "module kinds are not recorded in the artifact (pool and the shape-preserving kinds are unknown)",
     "where": ["src/x2c/compiler/ir.py", "src/x2c/verification/x2_checks.py"]},
    {"id": "S04", "name": "mapping and X2 package", "status": "partial",
     "how": ("compiler view (64-row tiles) + chip view on the 32x32 X2 with 4-bit cells: explicit placements checked by "
             "check_placement, cell use, resident set; layers packed into X2 command streams, exact vs NumPy (x2_pack)"),
     "missing": "eFPGA budgets per IR node are not estimated by the partitioner (the chip flow measures built operators)",
     "where": ["src/x2c/compiler/partition.py", "src/x2c/compiler/x2.py"]},
    {"id": "S05", "name": "Verilog generation", "status": "partial",
     "how": ("A2 (rtl_agent) writes Verilog for relu8, add8_sat, requant_i32_i8 and x2_acc_step; the X2 bridge / "
             "recombiner / engine are hand-written chip designs"),
     "missing": "Verilog is not generated from a BMsemi workload's IR; operators are a fixed list",
     "where": ["src/x2c/agents/rtl_agent.py", "hardware/rtl/x2_engine2.v"]},
    {"id": "S06", "name": "lint / assertions / equivalence", "status": "partial",
     "how": ("Yosys parse + check and NumPy evaluation of every operator; SAT proofs that each operator equals an "
             "independent spec and that its chip netlist equals its RTL; SymbiYosys bounded check of the two-block "
             "engine (P1-P3); Verilator lint"),
     "missing": "the engine properties are bounded (10 clocks), not unbounded; the other X2 designs have no assertions",
     "where": ["src/x2c/verification/rtl.py", "src/x2c/verification/chain.py", "src/x2c/verification/rtl.py",
               "hardware/verify/x2_engine2_props.vh"]},
    {"id": "S07-S09", "name": "Yosys / nextpnr / FASM bitstream", "status": "partial",
     "how": ("the chip repo's own flow (synth_fabulous with repo techmaps, nextpnr-generic, FASM, 35,304-byte bitstream) "
             "runs out of the repo via chip_flow; corrected signed-multiplier map; chain per operator: x2c chain --target chip"),
     "missing": "built per operator and per X2 design, not yet for a whole BMsemi workload",
     "where": ["src/x2c/chip/flow.py", "src/x2c/commands/chip.py", "hardware/rtl/MACC_8x8_20_map_signed.v", "src/x2c/commands/chip.py"]},
    {"id": "S10", "name": "bitstream audit (V0)", "status": "implemented",
     "how": ("every bitstream the chip flow builds: structure + decoded bits == FASM-required bits against the chip's "
             "bitstream spec (chip examples and chain operators)"),
     "where": ["src/x2c/chip/flow.py", "src/x2c/verification/bitstream_audit.py", "src/x2c/commands/chip.py"]},
    {"id": "S11", "name": "configured fabric + X2 verification", "status": "partial",
     "how": ("X2 behavioural model checked against our golden; engine RTL simulated with the BM X2 model (exact vs "
             "NumPy); synthesized netlists simulated with the repo's primitive models; the 1-bit engine's real bitstream "
             "simulated on the configured fabric RTL with the BM X2 macros (x2c sim fabric)"),
     "missing": ("no timing-annotated simulation; the 4-bit engine on the configured fabric needs a 4-bit X2 model"),
     "where": ["src/x2c/chip/x2.py", "src/x2c/commands/sim.py", "src/x2c/verification/chain.py",
               "src/x2c/verification/fabric_sim.py"]},
    {"id": "S12", "name": "silicon validation", "status": "not_implemented", "how": "future; no hardware",
     "missing": "hardware"},
]


def _seed(*parts):
    return zlib.crc32("/".join(map(str, parts)).encode())


def reproduce_compiler_tiles(layer, pe_rows=64):
    """Hypothesis (verified on all 17 layers of the shipped flow): tiles = ceil(K / tile_width) * ceil((C/groups)*R*S / rows)."""
    m = map_layer({"K": layer.K, "C": layer.C // layer.groups, "R": layer.R, "S": layer.S, "Y": layer.Y, "X": layer.X,
                   "pe_rows": pe_rows, "pe_cols": layer.extra["tile_width"]})
    return m["pe_tiles"]


def naive_core_mapper_tiles(layer, pe):
    return map_layer({"K": layer.K, "C": layer.C, "R": layer.R, "S": layer.S, "Y": layer.Y, "X": layer.X,
                      "pe_rows": pe["rows"], "pe_cols": pe["cols"]})["pe_tiles"]


def _ir_partition_entries(wl, ir):
    """S03 (IR validation) and S04 (baseline partition + independent validation) as standard report entries."""
    errs, warns = validate_ir(ir)
    hw = load_hardware()
    plan = propose_partition_baseline(ir, hw)
    perrs = validate_partition(ir, plan, hw)
    mk = lambda test, stage, kind, e, reason, details: {
        "test": f"{wl.id}/{test}", "stage": stage, "kind": kind, "workload": wl.id, "shape": [1, 1], "expected": [[0]],
        "actual": [[len(e)]], "passed": not e, "reason": "ok" if not e else reason, "max_abs_err": float(len(e)),
        "errors": e[:10], "details": details}
    entries = [mk("ir", "S03", "ir_validation", errs, "ir_invalid",
                  {"nodes": len(ir.nodes), "ops": dict(sorted(Counter(n.op for n in ir.nodes).items())), "warnings": warns, "ir_digest": ir.digest()}),
               mk("partition", "S04", "partition_validation", perrs, "partition_illegal", dict(plan["totals"], hardware_profile=plan["hardware_profile"]["status"]))]
    return entries, plan


def _run_compiler_v2(repo, wl, vecmat, mapping_transform, seed_base):
    res, findings = [], []
    gc = validate_compiler_graph(repo)
    res.append({"test": f"{wl.id}/graph", "stage": "S03", "kind": "graph_validation", "workload": wl.id,
                "shape": [1, 1], "expected": [[0]], "actual": [[len(gc["errors"])]], "passed": gc["ok"],
                "reason": "ok" if gc["ok"] else "graph_invalid", "max_abs_err": float(len(gc["errors"])),
                "errors": gc["errors"][:10], "details": {k: gc[k] for k in ("node_count", "ops", "layers_checked")}})
    ir_entries, plan = _ir_partition_entries(wl, build_ir_from_compiler_graph(repo, wl))
    res += ir_entries
    t = plan["totals"]
    findings.append({"id": "F2_boundary_traffic_baseline",
                     "text": (f"Baseline split: {t['x2_nodes']} matrix nodes on X2 ({t['x2_tiles']} tiles), {t['efpga_nodes']} other nodes on the eFPGA; "
                              f"every X2 layer is bracketed by non-matrix nodes, giving {t['boundary_edges']} X2<->eFPGA crossings = {t['boundary_bytes']} bytes "
                              "per inference IF activations are INT8 (assumption). eFPGA resource use per node is NOT estimated here; "
                              "the chip flow measures it per built operator (x2c chain --target chip)."),
                     "layers": []})
    PLANS[wl.id] = plan
    naive_diff = []
    for L in wl.layers:
        exp_t, got_t = L.extra["compiler_expected_tiles"], reproduce_compiler_tiles(L, wl.pe["rows"])
        naive = naive_core_mapper_tiles(L, wl.pe)
        if naive != exp_t:
            naive_diff.append(L.name)
        res.append({"test": f"{wl.id}/{L.name}/compiler_tiles", "stage": "S04", "kind": "mapping_consistency", "workload": wl.id,
                    "shape": [1, 1], "expected": [[exp_t]], "actual": [[got_t]], "passed": exp_t == got_t,
                    "reason": "ok" if exp_t == got_t else "tile_count_mismatch", "max_abs_err": float(abs(exp_t - got_t)),
                    "details": {"op": L.op, "tile_width": L.extra["tile_width"], "naive_core_mapper_tiles": naive}})
    if naive_diff:
        findings.append({"id": "F1_naive_core_mapper_vs_compiler",
                         "text": (f"The core mapper (map_layer at the default {wl.pe['rows']}x{wl.pe['cols']} geometry, no groups) disagrees "
                                  f"with the compiler's expected_tile_count on {len(naive_diff)}/{len(wl.layers)} layers; "
                                  "a groups-aware mapping with the compiler's per-layer tile_width reproduces all of them."),
                         "layers": naive_diff})
    for L in wl.layers:
        h, w = input_hw__layer_exec(L)
        rng = np__x2_adapter.random.default_rng(_seed(wl.id, L.name, seed_base))
        ifm = rng.integers(-3, 4, (L.C, h, w)).astype(float)
        wt = rng.integers(-3, 4, (L.K, L.C // L.groups, L.R, L.S)).astype(float)
        expected = grouped_conv_golden__layer_exec(ifm, wt, L.stride, L.padding, L.groups).reshape(L.K, L.Y * L.X)
        base = {"test": f"{wl.id}/{L.name}", "stage": "S02", "kind": "layer_on_x2", "workload": wl.id,
                "data_source": wl.data_source, "layer": {"op": L.op, "K": L.K, "C": L.C, "R": L.R, "S": L.S, "Y": L.Y, "X": L.X,
                                                         "stride": L.stride, "padding": L.padding, "groups": L.groups},
                "shape": [L.K, L.Y * L.X], "expected": expected.tolist()}
        try:
            out, passes, exp_passes = grouped_conv_on_x2__layer_exec(ifm, wt, L.stride, L.padding, L.groups, wl.pe["rows"],
                                                         L.extra["tile_width"], vecmat, mapping_transform)
        except Exception as e:  # noqa: BLE001
            res.append({**base, "actual": None, "passed": False, "reason": "exception", "error": f"{type(e).__name__}: {e}", "max_abs_err": None})
            continue
        cmp = compare(expected, out.reshape(L.K, L.Y * L.X))
        check = {"passes_executed": passes, "mvm_ops_from_mapper": exp_passes, "ok": passes == exp_passes}
        if cmp["passed"] and not check["ok"]:
            cmp = {"passed": False, "reason": "pass_count_mismatch", "max_abs_err": cmp["max_abs_err"]}
        res.append({**base, "actual": out.reshape(L.K, L.Y * L.X).tolist(), "mapping_check": check, **cmp})
    return res, findings


def _run_model_workload(wl, vecmat, mapping_transform):
    if wl.loader == "deepgate_int8":
        runs = [run_deepgate(0, mapping_transform=mapping_transform, vecmat=vecmat)]
    else:
        runs = [run_mnist(5, mapping_transform=mapping_transform, vecmat=vecmat),
                run_mnist(9, mapping_transform=mapping_transform, vecmat=vecmat)]
    ir_entries, plan = _ir_partition_entries(wl, build_ir_from_chain_workload(wl))
    PLANS[wl.id] = plan
    return [dict(r, stage="S02", workload=wl.id, data_source=wl.data_source) for r in runs] + ir_entries, []


def run_benchmark(repo=None, workload_ids=None, vecmat=x2_vecmat, mapping_transform=None,
                  report_path=DEFAULT_REPORT, seed_base=0):
    repo = repo or ReadOnlyRepo()
    wls = all_workloads(repo)
    known = {w.id: w for w in wls}
    if workload_ids:
        bad = [i for i in workload_ids if i not in known]
        if bad:
            raise ValueError(f"unknown workload ids {bad}; available: {sorted(known)}")
        wls = [known[i] for i in workload_ids]
    consumed = ["catalog.json"] + sorted({f["path"] for w in wls for f in w.provenance["files"]})
    snap, caches_before = repo.snapshot(consumed), repo.pycache_dirs()

    PLANS.clear()
    all_results, per_workload, findings = [], [], []
    for wl in wls:
        if wl.loader == "compiler_v2_layers":
            res, fnd = _run_compiler_v2(repo, wl, vecmat, mapping_transform, seed_base)
        else:
            res, fnd = _run_model_workload(wl, vecmat, mapping_transform)
        all_results += res; findings += fnd
        per_workload.append({"id": wl.id, "title": wl.title, "data_source": wl.data_source, "stages": wl.stages,
                             "layers": len(wl.layers), "tests": len(res), "passed": sum(r["passed"] for r in res),
                             "notes": wl.notes})
    repo.assert_unchanged(snap)                                   # raises if anything we consumed was touched
    unchanged_caches = repo.pycache_dirs() == caches_before
    core = {"source": {"repo_commit": repo.commit(), "consumed_files": list(snap.values())},
            "workloads": per_workload, "results": all_results, "findings": findings, "plans": dict(PLANS)}
    # The digest covers only OS-independent identity: raw on-disk sizes (LF vs CRLF checkouts) are excluded.
    canonical = dict(core, source={"repo_commit": core["source"]["repo_commit"],
                                   "consumed_files": [{k: f[k] for k in ("path", "sha256_lf", "size_lf")} for f in snap.values()]})
    digest = hashlib.sha256(json__x2_adapter.dumps(canonical, sort_keys=True, default=str).encode()).hexdigest()
    report = {"level": LEVEL, "benchmark": "bmsemi_read_only_inputs_v1", "total": len(all_results),
              "passed": sum(r["passed"] for r in all_results), "stage_status": STAGE_STATUS,
              "repo_read_only_check": {"consumed_files_unchanged": True, "no_new_pycache_in_repo": unchanged_caches},
              "result_digest_sha256": digest, **core}
    if report_path:
        Path__x2_adapter(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path__x2_adapter(report_path).write_text(json__x2_adapter.dumps(report, indent=2, default=str))
    return report


# ====================================================================================================
# workloads: Workload-level verification: a convolution layer is executed the way the compiler would map it
# ====================================================================================================

MAX_PASSES = 3000   # keep every workload quick
_ACTIVE = {"mapping_transform": None}


def set_mapping_transform(fn=None):
    """Plug in a deliberately wrong tiling plan (fault injection / demos). NOT exposed to any LLM."""
    _ACTIVE["mapping_transform"] = fn



def conv_golden(ifm, w):
    """Independent reference: plain nested loops, no im2col, no tiling. ifm (C,H,W), w (K,C,R,S) -> (K,Y,X)."""
    C, H, W = ifm.shape
    K, C2, R, S = w.shape
    assert C == C2
    Y, X = H - R + 1, W - S + 1
    out = np__workloads.zeros((K, Y, X))
    for k in range(K):
        for y in range(Y):
            for x in range(X):
                acc = 0.0
                for c in range(C):
                    for r in range(R):
                        for s in range(S):
                            acc += ifm[c, y + r, x + s] * w[k, c, r, s]
                out[k, y, x] = acc
    return out


def conv_on_x2_tiled(ifm, w, mapping, vecmat=x2_vecmat, region=None):
    """Execute the layer tile by tile on the X2 simulator following `mapping` (a map_layer result dict).
    region=((y0,y1),(x0,x1)) restricts which OUTPUT positions are computed (default: all).
    Returns (output (K, y1-y0, x1-x0), number of X2 passes executed)."""
    C, H, W = ifm.shape
    K, _, R, S = w.shape
    Y, X = H - R + 1, W - S + 1
    patch_len = C * R * S
    W2 = w.reshape(K, patch_len).T                       # (patch_len, K) - the weight matrix the PE holds
    folds, start = [], 0
    for size in mapping["fold_sizes"]:
        folds.append((start, min(start + size, patch_len))); start += size
    (y0, y1), (x0, x1) = region if region else ((0, Y), (0, X))
    out = np__workloads.zeros((K, y1 - y0, x1 - x0))
    passes = 0
    for y in range(y0, y1):
        for x in range(x0, x1):
            patch = ifm[:, y:y + R, x:x + S].reshape(-1)
            for (r0, r1) in folds:
                if r0 >= r1:
                    continue
                for (k0, k1) in mapping["k_chunks"]:
                    if k0 >= k1:
                        continue
                    part, _cyc = vecmat(W2[r0:r1, k0:k1], patch[r0:r1])
                    out[k0:k1, y - y0, x - x0] += part             # software accumulation across folds
                    passes += 1
    return out, passes


# name -> (K, C, R, S, Y, X, pe_rows, pe_cols)
WORKLOADS = {
    "conv3x3_multi_fold":   (8, 2, 3, 3, 4, 4, 8, 4),     # 3 row folds x 2 chunks
    "pointwise_1x1":        (16, 24, 1, 1, 3, 3, 16, 8),
    "exact_fit_single_tile": (4, 2, 2, 2, 2, 2, 8, 4),
    "ragged_edges":         (5, 3, 3, 3, 3, 3, 10, 4),    # last fold and last chunk are partial
    "canvas_64x32_geometry": (64, 32, 3, 3, 2, 2, 64, 32),  # the canvas example's tiling, shrunken output map
}


def run_workload(name, mapping_transform=None, seed=0, vecmat=x2_vecmat):
    K, C, R, S, Y, X, pr, pc = WORKLOADS[name]
    rng = np__workloads.random.default_rng(seed)
    ifm = rng.integers(-3, 4, (C, Y + R - 1, X + S - 1)).astype(float)
    w = rng.integers(-3, 4, (K, C, R, S)).astype(float)
    expected = conv_golden(ifm, w).reshape(K, Y * X)
    mapping = map_layer__workloads({"K": K, "C": C, "R": R, "S": S, "Y": Y, "X": X, "pe_rows": pr, "pe_cols": pc})
    base = {"test": name, "kind": "conv_workload", "dims": dict(K=K, C=C, R=R, S=S, Y=Y, X=X, pe_rows=pr, pe_cols=pc),
            "shape": [K, Y * X], "expected": expected.tolist(), "mapper_pe_tiles": mapping["pe_tiles"]}
    if mapping["mvm_ops"] > MAX_PASSES:
        return {**base, "actual": None, "passed": False, "reason": "exception", "error": "workload too large", "max_abs_err": None}
    mapping_transform = mapping_transform or _ACTIVE["mapping_transform"]
    if mapping_transform:                                   # fault injection hook (a deliberately wrong mapping)
        mapping = mapping_transform(dict(mapping))
    try:
        actual, passes = conv_on_x2_tiled(ifm, w, mapping, vecmat)
    except Exception as e:  # noqa: BLE001
        return {**base, "actual": None, "passed": False, "reason": "exception",
                "error": f"{type(e).__name__}: {e}", "max_abs_err": None}
    actual = actual.reshape(K, Y * X)
    cmp = compare(expected, actual)
    expected_passes = map_layer__workloads(dict(base["dims"]))["mvm_ops"]       # from the UNMODIFIED mapper
    check = {"passes_executed": passes, "mvm_ops_from_mapper": expected_passes, "ok": passes == expected_passes}
    if cmp["passed"] and not check["ok"]:
        cmp = {"passed": False, "reason": "pass_count_mismatch", "max_abs_err": cmp["max_abs_err"]}
    return {**base, "actual": actual.tolist(), "mapping_check": check, **cmp}


def run_workload_suite(mapping_transform=None):
    return [run_workload(n, mapping_transform) for n in WORKLOADS]


# ====================================================================================================
# layer_exec: Generalised layer execution for real-geometry workloads: stride, zero padding and groups (depthwise).
# ====================================================================================================

def input_hw__layer_exec(layer):
    """Smallest input height/width that yields the layer's Y x X output with its stride/padding."""
    h = (layer.Y - 1) * layer.stride + layer.R - 2 * layer.padding
    w = (layer.X - 1) * layer.stride + layer.S - 2 * layer.padding
    if h < 1 or w < 1:
        raise ValueError(f"layer {layer.name}: geometry gives a non-positive input size ({h}x{w})")
    return h, w


def grouped_conv_golden__layer_exec(ifm, w, stride, padding, groups):
    """ifm (C,H,W), w (K, C/groups, R, S) -> (K, Y, X). Zero padding."""
    C, H, W = ifm.shape
    K, Cg, R, S = w.shape
    assert C == Cg * groups and K % groups == 0
    p = np__layer_exec.pad(ifm, ((0, 0), (padding, padding), (padding, padding)))
    Y = (H + 2 * padding - R) // stride + 1
    X = (W + 2 * padding - S) // stride + 1
    Kg = K // groups
    out = np__layer_exec.zeros((K, Y, X))
    for k in range(K):
        g = k // Kg
        for y in range(Y):
            for x in range(X):
                acc = 0.0
                for c in range(Cg):
                    for r in range(R):
                        for s in range(S):
                            acc += p[g * Cg + c, y * stride + r, x * stride + s] * w[k, c, r, s]
                out[k, y, x] = acc
    return out


def grouped_conv_on_x2__layer_exec(ifm, w, stride, padding, groups, pe_rows, pe_cols, vecmat=x2_vecmat, mapping_transform=None):
    """Returns (output (K,Y,X), X2 passes executed, X2 passes the mapper says are needed)."""
    C, H, W = ifm.shape
    K, Cg, R, S = w.shape
    Kg = K // groups
    p = np__layer_exec.pad(ifm, ((0, 0), (padding, padding), (padding, padding)))
    Y = (H + 2 * padding - R) // stride + 1
    X = (W + 2 * padding - S) // stride + 1
    patch_len = Cg * R * S
    out = np__layer_exec.zeros((K, Y, X))
    passes = expected = 0
    for g in range(groups):
        mp = map_layer__layer_exec({"K": Kg, "C": Cg, "R": R, "S": S, "Y": Y, "X": X, "pe_rows": pe_rows, "pe_cols": pe_cols})
        expected += mp["mvm_ops"]
        use = mapping_transform(dict(mp)) if mapping_transform else mp
        W2 = w[g * Kg:(g + 1) * Kg].reshape(Kg, patch_len).T            # (patch_len, Kg): what the PE holds
        folds, start = [], 0
        for size in use["fold_sizes"]:
            folds.append((start, min(start + size, patch_len))); start += size
        for y in range(Y):
            for x in range(X):
                patch = p[g * Cg:(g + 1) * Cg, y * stride:y * stride + R, x * stride:x * stride + S].reshape(-1)
                for (r0, r1) in folds:
                    if r0 >= r1:
                        continue
                    for (k0, k1) in use["k_chunks"]:
                        if k0 >= k1:
                            continue
                        part, _ = vecmat(W2[r0:r1, k0:k1], patch[r0:r1])
                        out[g * Kg + k0:g * Kg + k1, y, x] += part
                        passes += 1
    return out, passes, expected


# ====================================================================================================
# model_workloads: Workloads taken from REAL BMsemi_Model operations, executed on the X2 simulator and compared with the
# ====================================================================================================

ROOT = paths.BMSEMI
PE = {"pe_rows": 32, "pe_cols": 32}


def data_available():
    return (ROOT / "projects/3_example_models/Deep_gate/schema.json").exists() and \
           (ROOT / "projects/2_building_blocks/Neuromorphic_compiler/mnist5_bin_28x28.txt").exists()


# ----------------------------------------------------------------------------- MNIST
def run_mnist(digit, crop=10, full=False, mapping_transform=None, vecmat=x2_vecmat):
    R, S = B.mnist_kernel_size()
    name = f"mnist_edge_digit{digit}" + ("_full" if full else f"_crop{crop}")
    op = B.mnist_edge_filter(digit)                          # the repo's own operation result
    repo_map = np__model_workloads.asarray(op["map"], dtype=float)            # (28, 28)
    H, W = repo_map.shape
    if full:
        region = ((0, H), (0, W))
    else:                                                     # the crop x crop block with most non-zero outputs
        best, region = -1, None
        for y0 in range(0, H - crop + 1):
            for x0 in range(0, W - crop + 1):
                nz = int(np__model_workloads.count_nonzero(repo_map[y0:y0 + crop, x0:x0 + crop]))
                if nz > best:
                    best, region = nz, ((y0, y0 + crop), (x0, x0 + crop))
    (y0, y1), (x0, x1) = region
    kp, kn = B.mnist_kernels()
    img = np__model_workloads.asarray(B.mnist_digit(digit), dtype=float)
    ifm = np__model_workloads.pad(img, (R // 2, S // 2))[None]                # (1, 32, 32) SAME padding, as the repo does
    w = np__model_workloads.stack([kp, kn])[:, None]                          # (2, 1, 5, 5): column 0 = '+', column 1 = '-'
    mp = map_layer__model_workloads({"K": 2, "C": 1, "R": R, "S": S, "Y": H, "X": W, **PE})
    use = mapping_transform(dict(mp)) if mapping_transform else mp
    base = {"test": name, "kind": "bm_model_workload", "source_model": "models.mnist.edge_filter",
            "region": [[y0, y1], [x0, x1]], "shape": [y1 - y0, x1 - x0],
            "expected": repo_map[y0:y1, x0:x1].tolist(), "mapper_pe_tiles": mp["pe_tiles"]}
    try:
        out2, passes = conv_on_x2_tiled(ifm, w, use, vecmat, region=region)
    except Exception as e:  # noqa: BLE001
        return {**base, "actual": None, "passed": False, "reason": "exception",
                "error": f"{type(e).__name__}: {e}", "max_abs_err": None}
    actual = out2[0] - out2[1]
    golden = (lambda g: g[0] - g[1])(conv_golden(ifm, w))[y0:y1, x0:x1]       # independent nested-loop reference
    cmp = compare(base["expected"], actual)
    exp_passes = mp["pe_tiles"] * (y1 - y0) * (x1 - x0)
    check = {"passes_executed": passes, "expected_passes": exp_passes,
             "repo_reported_pe_tiles": op["pe_tiles_32x32"], "mapper_pe_tiles": mp["pe_tiles"],
             "independent_reference_agrees": bool(np__model_workloads.array_equal(golden, np__model_workloads.asarray(base["expected"]))),
             "ok": passes == exp_passes and op["pe_tiles_32x32"] == mp["pe_tiles"]}
    if cmp["passed"] and not check["ok"]:
        cmp = {"passed": False, "reason": "pass_count_mismatch", "max_abs_err": cmp["max_abs_err"]}
    if cmp["passed"] and not check["independent_reference_agrees"]:
        cmp = {"passed": False, "reason": "references_disagree", "max_abs_err": cmp["max_abs_err"]}
    return {**base, "actual": actual.tolist(), "mapping_check": check, **cmp}


def op_image(digit):
    return B.mnist_digit(digit)


# ----------------------------------------------------------------------------- DeepGate
def run_deepgate(case=0, mapping_transform=None, vecmat=x2_vecmat, stop_on_first_failure=True):
    fwd, layers, cases = B.deepgate_data()
    ex = cases[case]
    x_repo = np__model_workloads.array(ex[0]["output"], dtype=np__model_workloads.int8)
    x_x2 = x_repo.copy()
    per_layer, first_fail, max_ref_err = [], None, 0.0
    for i, L in enumerate(layers):
        n_in, n_out = L["n_in"], L["n_out"]
        # repo path (reference chain)
        y_repo = fwd(x_repo.astype(np__model_workloads.int32) - L["in_zp"], L["W"], L["bias"], L["mult"], L["shift"], L["out_zp"], np__model_workloads.int8)
        # X2 path: the int32 dot product is computed on the X2 simulator, tile by tile
        xin = x_x2.astype(np__model_workloads.int64) - L["in_zp"]
        mp = map_layer__model_workloads({"K": n_out, "C": n_in, "R": 1, "S": 1, "Y": 1, "X": 1, **PE})
        use = mapping_transform(dict(mp)) if mapping_transform else mp
        try:
            acc, passes = conv_on_x2_tiled(xin.reshape(n_in, 1, 1).astype(float),
                                           L["W"].astype(float).reshape(n_out, n_in, 1, 1), use, vecmat)
        except Exception as e:  # noqa: BLE001
            return {"test": f"deepgate_ad01_case{case}", "kind": "bm_model_workload", "source_model": "models.deepgate.infer",
                    "expected": None, "actual": None, "passed": False, "reason": "exception",
                    "error": f"layer {i}: {type(e).__name__}: {e}", "max_abs_err": None, "first_failing_layer": i}
        acc_x2 = np__model_workloads.rint(acc.reshape(n_out)).astype(np__model_workloads.int64)
        acc_np = L["W"].astype(np__model_workloads.int64) @ xin                                   # independent integer reference
        # finish the layer with the repo's OWN requantization: bias + I @ acc, multiplier, shift, zero-point, clamp
        y_x2 = fwd(acc_x2, np__model_workloads.eye(n_out, dtype=np__model_workloads.int8), L["bias"], L["mult"], L["shift"], L["out_zp"], np__model_workloads.int8)
        yf = (y_x2.astype(np__model_workloads.float32) - L["out_zp"]) * L["out_scale"]
        ref = np__model_workloads.array(ex[i + 1]["output"], dtype=np__model_workloads.float32)
        ref_err = float(np__model_workloads.abs(yf - ref).max()); max_ref_err = max(max_ref_err, ref_err)
        entry = {"layer": i, "n_in": n_in, "n_out": n_out, "passes": passes, "mapper_mvm_ops": map_layer__model_workloads(
                     {"K": n_out, "C": n_in, "R": 1, "S": 1, "Y": 1, "X": 1, **PE})["mvm_ops"],
                 "accumulators_exact": bool(np__model_workloads.array_equal(acc_x2, acc_np)),
                 "output_matches_repo": bool(np__model_workloads.array_equal(y_x2, y_repo)), "ref_err_vs_test_case": ref_err}
        entry["ok"] = entry["accumulators_exact"] and entry["output_matches_repo"] and \
            entry["passes"] == entry["mapper_mvm_ops"] and ref_err < 0.02
        per_layer.append(entry)
        if not entry["ok"] and first_fail is None:
            first_fail = i
            if stop_on_first_failure:      # later layers only carry the error forward; report the culprit layer
                return {"test": f"deepgate_ad01_case{case}", "kind": "bm_model_workload",
                        "source_model": "models.deepgate.infer", "shape": [1, n_out],
                        "expected": y_repo.astype(float).reshape(1, n_out).tolist(),
                        "actual": y_x2.astype(float).reshape(1, n_out).tolist(),
                        "layers": per_layer, "first_failing_layer": i, "stopped_early": True,
                        "total_x2_passes": sum(e["passes"] for e in per_layer),
                        "passed": False, "reason": "layer_check_failed",
                        "max_abs_err": float(np__model_workloads.max(np__model_workloads.abs(y_repo.astype(float) - y_x2.astype(float))))}
        x_repo, x_x2 = y_repo, y_x2
    exp = x_repo.astype(float).reshape(20, 32); act = x_x2.astype(float).reshape(20, 32)
    cmp = compare(exp, act)
    if cmp["passed"] and first_fail is not None:
        cmp = {"passed": False, "reason": "layer_check_failed", "max_abs_err": cmp["max_abs_err"]}
    return {"test": f"deepgate_ad01_case{case}", "kind": "bm_model_workload", "source_model": "models.deepgate.infer",
            "shape": [20, 32], "expected": exp.tolist(), "actual": act.tolist(),
            "layers": per_layer, "first_failing_layer": first_fail,
            "total_x2_passes": sum(e["passes"] for e in per_layer),
            "reference_max_abs_err": max_ref_err, **cmp}


def run_model_workload_suite(mapping_transform=None, vecmat=x2_vecmat, full=False):
    return [run_mnist(5, full=full, mapping_transform=mapping_transform, vecmat=vecmat),
            run_mnist(9, full=full, mapping_transform=mapping_transform, vecmat=vecmat),
            run_deepgate(0, mapping_transform=mapping_transform, vecmat=vecmat)]


# ====================================================================================================
# graph_check: S03-style validation of an EXTERNAL compiler graph (compiler_graph.json) and its consistency with the
# ====================================================================================================

LAYERS = f"{COMPILER_V2}/artifacts/maestro_layer_dataflow.json"


def validate_compiler_graph(repo, graph_rel=GRAPH, layers_rel=LAYERS):
    errors = []
    g = repo.read_json(graph_rel)
    nodes = g.get("nodes", [])
    by_name, dup = {}, []
    for n in nodes:
        (dup.append(n["name"]) if n["name"] in by_name else by_name.__setitem__(n["name"], n))
    if dup:
        errors.append(f"duplicate node names: {sorted(set(dup))[:5]}")
    ops = Counter__model_workloads(n.get("op") for n in nodes)
    if ops.get("placeholder", 0) != 1:
        errors.append(f"expected exactly 1 placeholder, found {ops.get('placeholder', 0)}")
    if ops.get("output", 0) < 1:
        errors.append("no output node")
    for n in nodes:                                         # edges and shapes
        for u in n.get("users", []):
            if u not in by_name:
                errors.append(f"node '{n['name']}' lists unknown user '{u}'")
        sh = n.get("shape")
        if n.get("op") == "call_module":
            if not (isinstance(sh, list) and sh and all(isinstance(v, int) and v > 0 for v in sh)):
                errors.append(f"call_module '{n['name']}' has an invalid shape {sh}")
    # acyclic + reachability (Kahn on the users graph)
    indeg = Counter__model_workloads({n["name"]: 0 for n in nodes})
    for n in nodes:
        for u in n.get("users", []):
            if u in by_name:
                indeg[u] += 1
    q = deque(sorted(k for k, v in indeg.items() if v == 0)); seen = 0
    d = dict(indeg)
    while q:
        k = q.popleft(); seen += 1
        for u in by_name[k].get("users", []):
            if u in d:
                d[u] -= 1
                if d[u] == 0:
                    q.append(u)
    if seen != len(nodes):
        errors.append(f"graph has a cycle or unreachable part ({len(nodes) - seen} nodes not ordered)")
    roots = [k for k, v in indeg.items() if v == 0]
    if len(roots) != 1:
        errors.append(f"expected a single root, found {len(roots)}: {sorted(roots)[:5]}")
    # consistency with the MAESTRO layer table
    layer_mismatch = []
    for l in repo.read_json(layers_rel)["layers"]:
        n = by_name.get(l["layer_name"])
        if n is None:
            layer_mismatch.append(f"{l['layer_name']}: not in graph")
        elif n.get("shape") != l.get("output_shape"):
            layer_mismatch.append(f"{l['layer_name']}: graph shape {n.get('shape')} != layer output_shape {l.get('output_shape')}")
    errors += layer_mismatch
    return {"ok": not errors, "errors": errors, "node_count": len(nodes), "ops": dict(sorted(ops.items())),
            "layers_checked": len(repo.read_json(layers_rel)["layers"])}


# ---- what each planted bug does, in plain words (G86: the proof run's log, results/PROOF.md) ----
PLANTED = {
    "sign_flip": "every output has the wrong sign (y = -y)",
    "off_by_one": "every output is 1 too big (y + 1)",
    "doubled": "every output is twice as big (2y)",
    "transposed_output": "the output comes back with rows and columns swapped",
    "transposed_weights": "the weight matrix is programmed sideways (B transposed)",
    "drop_last_fold": "the mapper forgets the last row-fold of a big layer, so its partial sum is never added",
    "drop_last_output_channel": "the mapper leaves out the last filter (output channel)",
    "clipped_output": "outputs are clipped to -20..20",
    "stale_accumulator": "each output row also carries the previous row's result (accumulator not cleared)",
    "swap_first_two_columns": "output columns 0 and 1 are swapped",
    "int8_wraparound": "outputs wrap around at 8 bits (200 becomes -56)",
    "zero_last_row": "the last output row is all zeros",
    "wrap16": "the sum wraps at 16 bits: only outputs of 32,768 or more go wrong",
    "long_k": "the last weight row is ignored, only when the inner dimension is longer than 8",
    "int8_min_clamp": "the value -128 is read as -127",
    "row_shift": "results arrive one row late (a pipeline register too many)",
    "column_shift": "the column address is off by one",
    "first_column_copied": "column 1 shows column 0's result",
    "second_half_doubled": "the second half of the columns is doubled (wrong shift for one bank)",
    "last_column_zero": "the last output column is zero",
    "output_lsb_lost": "the lowest bit of every output is lost",
    "relu_applied": "a ReLU is applied where none belongs (negatives become 0)",
    "abs_output": "negative outputs come out positive",
    "negatives_off_by_one": "negative outputs are 1 too small",
    "cap_14bit": "the 14-bit column-count limit leaks into the output (clipped to +-8191)",
    "negative_bank_lost": "the negative cell bank is never programmed (negative weights become 0)",
    "positive_bank_lost": "the positive cell bank is never programmed (positive weights become 0)",
    "input_lsb_lost": "the lowest bit of every input is lost",
    "weight_lsb_lost": "the lowest bit of every weight is lost",
    "input_msb_lost": "the 64s digit of large inputs is lost",
    "rows_beyond_16_lost": "weight rows after the 16th are never programmed",
}


def planted(label):
    """Plain description of a planted bug from its benchmark label (UNSEEN_x, HOLDOUT_x, LATENT_x, EXT_x, mapper_x)."""
    key = label
    for p in ("UNSEEN_", "HOLDOUT_", "LATENT_", "EXT_", "mapper_"):
        if key.startswith(p):
            key = key[len(p):]
    return PLANTED.get(key, PLANTED.get(key.lower(), "(no description)"))
