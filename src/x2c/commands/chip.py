"""Commands: chip_profile, chip_config, build, audit, formal, chain (one function per command: main_<name>)."""
import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import as_completed
from pathlib import Path
from types import SimpleNamespace
from x2c import paths
from x2c.agents.llm import OpenRouter
from x2c.agents.llm import GroqLLM
from x2c.agents.rtl_agent import MockRTLLLM
from x2c.agents.rtl_agent import run_rtl_agent
from x2c.chip.flow import audit_chip_bitstream
from x2c.chip.flow import chip_fabric_profile
from x2c.chip.flow import DEFAULT_OUT
from x2c.chip.flow import run_flow
from x2c.chip.flow import build_key
from x2c.chip.flow import repo_content_digest
from x2c.chip.flow import tool_versions
from x2c.chip.flow import ChipRepo
from x2c.chip.flow import x2_model_label
from x2c.chip.fabric import build_chip_profile
import x2c.verification.debug as chain_debug
import x2c.verification.chain as cc
import x2c.verification.chain as fc
import x2c.verification.rtl as F
from x2c.verification.rtl import check_rtl
from x2c.verification.rtl import OPS as OPS__chain


# ====================================================================================================
# x2c chip_profile
# ====================================================================================================
_DOC_profile = "Derive config/chip_profile.json from the chip repo (read-only).\n\n  x2c chip profile            # write/refresh the profile, print a summary\n  x2c chip profile --check    # exit 1 if the saved profile is stale or missing\n  x2c chip profile --repo PATH\n\nThe chip repo is never written to: a fingerprint of every file in it is taken\nbefore and after, and the run fails if they differ."

ROOT = paths.ROOT


OUT = ROOT / "config" / "chip_profile.json"


def dumps(p):
    return json.dumps(p, indent=2, sort_keys=False) + "\n"


def summary(p):
    s, f, x2, io = p["source"], p["fabric"], p["x2"], p["io"]
    bm = x2["behavioral_model"]
    lines = [
        f"chip repo      : {s['repo']} @ {(s['commit'] or 'unknown')[:12]}",
        *[f"  submodule    : {k} @ {(v or 'NOT CHECKED OUT')[:12]}" for k, v in s["submodules"].items()],
        f"input digest   : {s['input_digest'][:16]}",
        f"fabric grid    : {f['grid']['columns']} columns x {f['grid']['rows']} rows",
        "resources      : " + ", ".join(f"{k} {v}" for k, v in f["resources"].items()),
        f"I/O capacity   : {io['iobuf_sites']} IOBUF sites (the pin limit)",
        f"example pins   : {len(io['general_pins'])} ({io['general_pins'][0]} .. {io['general_pins'][-1]}) in constraints.pcf: "
        "example assignments, not the capacity",
        f"X2             : {x2['count']} x {x2['primitive']} at {', '.join(x2['sites'])}",
        f"X2 array       : {x2['rows']} rows x {x2['cols']} cols, PWM {x2['pwm_bits']} bits, result {x2['result_bits']} bits",
        "X2 result     : " + (" ".join(f"{r['field']}[{r['width']}]" for r in bm["result_format_msb_first"]) if bm["result_format_msb_first"] else "format not found"),
        "X2 modes       : " + ", ".join(f"{k}={v}" for k, v in bm["modes"].items()),
        f"X2 config bits : {x2['config_bits_per_block']} per block ({len(x2['parameters'])} parameters)",
    ]
    return "\n".join(lines)


def main_profile(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args(argv)

    repo = ChipRepo(a.repo)
    before = repo.tree_fingerprint()
    profile = build_chip_profile(repo)
    after = repo.tree_fingerprint()
    untouched = before == after
    print(summary(profile))
    print(f"chip repo read-only: {untouched} ({after['files']} files)")
    if not untouched:
        print("FAIL: the chip repo changed during the run")
        return 2

    out = Path(a.out)
    text = dumps(profile)
    if a.check:
        if not out.is_file():
            print(f"FAIL: {out} does not exist; run without --check first")
            return 1
        same = out.read_text(encoding="utf-8") == text
        print(f"saved profile up to date: {same}")
        return 0 if same else 1
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(text)
    print(f"wrote {out}")
    return 0


# ====================================================================================================
# x2c chip_config
# ====================================================================================================
_DOC_config = "Generate config/hardware_config.json (v1.0) from the chip profile.\n\n    x2c chip config          # write it\n    x2c chip config --check  # exit 1 if the saved file is stale\n\nEvery chip number comes from config/chip_profile.json (derived from sky130-reram-fpga).\nThe weight scheme combines the chip's 1-bit cells with BMsemi_Model's signed-INT8 scheme; each\nfield says where it comes from. The 64-row compiler geometry is kept ONLY as `compiler_v2`, to check\nthat the BMsemi compiler artifact is read correctly; it is not the chip."

SPEC = ROOT / "config"
PROFILE = SPEC / "chip_profile.json"
OUT__config = SPEC / "hardware_config.json"


BEHAV = x2_model_label()        # line numbers below (l.NNN) refer to the chip repo's model
# Bits stored per X2 cell. DECISION (user, 2026-11-13): 4, following BMsemi DeepGate's 4-bit banks.
# The chip repo's behavioral model computes with 1-bit cells; pass --cell-bits 1 to model that instead.
CELL_BITS = 4
DEEPGATE = "BMsemi_Model/projects/1_foundation/PE/variants/deep_gate/Crossbar_array.py"


def set_crossbars(n, path=None):
    """The crossbar count, saved as an override of the chip/x2.py fact 'blocks' (G88). n = the fact's own value removes
    the override."""
    import x2c.chip.x2 as x2_facts
    if not 1 <= int(n) <= 1 << 20:
        raise SystemExit(f"--crossbars {n}: must be between 1 and {1 << 20}")
    p = Path(path or x2_facts.OVERRIDES)
    over = x2_facts.load_overrides(p)
    if int(n) == x2_facts.FACTS["blocks"]["value"]:
        over.pop("blocks", None)
    else:
        over["blocks"] = {"value": int(n), "status": "decision",
                          "source": f"x2c chip config --crossbars {int(n)} (the hardware's X2 crossbar count)"}
    if over:
        p.write_text(json.dumps(over, indent=2) + "\n", encoding="utf-8")
    elif p.is_file():
        p.unlink()
    print(f"X2 crossbars: {int(n)} ({'override in ' + p.name if 'blocks' in over else 'the chip/x2.py fact, no override'})")


def x2_blocks():
    """X2 crossbars the compiler maps onto (G87: 512 by the hardware design; the fabric itself instantiates 2)."""
    import x2c.chip.x2 as x2_facts
    return x2_facts.value("blocks")


def build(profile, cell_bits=CELL_BITS):
    x2, fab, io = profile["x2"], profile["fabric"]["resources"], profile["io"]
    bm = x2["behavioral_model"]["parameters"]
    return {
        "version": "1.0-chip",
        "status": ("chip numbers derived from sky130-reram-fpga via chip_profile.json "
                   f"(input digest {profile['source']['input_digest'][:16]}); weights.magnitude_bits and "
                   "weights.sign_factor follow BMsemi_Model DeepGate and are not stated by the chip repo"),
        "x2": {
            "rows": x2["rows"], "cols": x2["cols"], "blocks": x2_blocks(), "fabric_bels": x2["count"], "sites": x2["sites"],
            "cell_bits": cell_bits, "input_bits": x2["pwm_bits"],
            "result_count_bits": next(f["width"] for f in x2["behavioral_model"]["result_format_msb_first"] if f["field"] == "count"),
            "timing_cycles": {"read": bm["READ_DELAY"], "program": bm["PROGRAM_DELAY"], "compute": bm["COMPUTE_DELAY"]},
            "basis": {
                "rows/cols": "2**width(ROW_INDEX/COL_INDEX) in RERAM_CIM_32x32.v; array_state[0:31] in " + BEHAV,
                "blocks": f"X2 crossbars the compiler maps onto: {x2_blocks()} (chip/x2.py fact 'blocks' = 512, the hardware design, 2026-12-07; change with x2c chip config --crossbars N)",
                "fabric_bels": "two RERAM_CIM_32x32 BELs in .FABulous/bel.txt (X20Y6, X20Y14): what the built engine drives",
                "cell_bits": (f"{cell_bits}: DECISION (user, 2026-11-13) to follow BMsemi DeepGate 4-bit banks "
                              f"({DEEPGATE} l.127, 165). NOT what the chip repo models: its behavioral X2 computes with "
                              f"1-bit cells ({BEHAV} l.802, l.847-848), so 4-bit plans cannot be checked in that "
                              "simulation. Pending team confirmation of the silicon cell precision.")
                             if cell_bits == 4 else
                             f"1: COMPUTE adds pwm only where array_state is 1 ({BEHAV} l.847-848); SET/RESET store 1/0 (l.802)",
                "input_bits": f"i_pwm_data[7:0] ({BEHAV} l.38), unsigned",
                "timing_cycles": f"READ/PROGRAM/COMPUTE_DELAY parameters ({BEHAV} l.14-16): behavioral model, not silicon",
            },
        },
        "weights": {
            "dtype": "int8_signed", "magnitude_bits": 8, "sign_factor": 2,
            "cells_per_weight_formula": "sign_factor * ceil(magnitude_bits / x2.cell_bits)",
            "basis": (f"{DEEPGATE} l.29-30: signed INT8 weights split into positive/negative banks (w = w_pos - w_neg); "
                      "l.127/165 store each magnitude as two 4-bit banks, i.e. 8 magnitude bits. "
                      f"With x2.cell_bits = {cell_bits}: 2 x ceil(8 / {cell_bits}) = {2 * -(-8 // cell_bits)} cells per weight."),
            "open_question": ("silicon cell precision: deep_gate/Crossbar_array.py uses 4-bit banks (4 cells per weight); "
                              "the X2 behavioral model computes with 1-bit cells (16 cells per weight)."),
        },
        "efpga": {
            "luts": fab["FABULOUS_LC"], "flip_flops": fab["FABULOUS_LC"], "macc_blocks": fab["MACC_8x8_20"],
            "ram_32x4_blocks": fab["RAM_32x4_2R_1W"], "global_buffers": fab["GBUF"], "io_pins": io["iobuf_sites"],
            "basis": ("BEL counts in .FABulous/bel.txt (one LUT4 + FF per FABULOUS_LC); io_pins = IOBUF sites, "
                      "the team confirmed all[0..27] in constraints.pcf are example assignments only. "
                      "Per-operator resource estimates still need RTL (x2c build)."),
        },
        "activation_bytes": 1,
        "activation_bytes_basis": (f"X2 inputs are 8-bit ({BEHAV} l.38); DeepGate activations are unsigned INT8 "
                                   "(Crossbar_array.py l.28). compiler_graph.json itself records no dtype."),
        "compiler_v2": {
            "pe_rows": 64, "default_tile_cols": 32,
            "basis": ("BMsemi_Model bm_models/core/mapping.py PEGeometry default (64 x 32, the 'YOLO26 / FP4LLM' "
                      "geometry, mapping.py l.4-6/20-21). Used ONLY to check the compiler's own tile counts "
                      "(compiler_expected_tiles); the chip is 32 x 32."),
        },
    }


def main_config(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cell-bits", type=int, choices=(1, 4), default=CELL_BITS,
                    help="bits per X2 cell: 4 = decision following BMsemi DeepGate (default), 1 = chip behavioral model")
    ap.add_argument("--crossbars", type=int, default=None,
                    help="set the number of X2 crossbars (the one setting the compiler, the schedule, A1 and the chip "
                         "program follow): saved in config/x2_overrides.json, then this file is rewritten. Without it: "
                         "the chip/x2.py fact (512) or its override")
    a = ap.parse_args(argv)
    if a.crossbars is not None:
        set_crossbars(a.crossbars)
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    text = json.dumps(build(profile, a.cell_bits), indent=2) + "\n"
    if a.check:
        same = OUT__config.is_file() and OUT__config.read_text(encoding="utf-8") == text
        print(f"hardware_config.json up to date: {same}")
        return 0 if same else 1
    with open(OUT__config, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    hw = json.loads(text)
    print(f"wrote {OUT__config}: X2 {hw['x2']['rows']}x{hw['x2']['cols']} x {hw['x2']['blocks']} blocks, "
          f"{hw['x2']['cell_bits']}-bit cells, {hw['weights']['sign_factor'] * -(-hw['weights']['magnitude_bits'] // hw['x2']['cell_bits'])} cells per weight, "
          f"eFPGA {hw['efpga']['luts']} LC / {hw['efpga']['macc_blocks']} MACC / {hw['efpga']['io_pins']} pins")
    return 0


# ====================================================================================================
# x2c build
# ====================================================================================================
_DOC_build = "Build a design for the real chip and report utilisation, pins and failures.\n\nUbuntu terminal (needs yosys, nextpnr-generic, make, python3 with fasm on PATH):\n    x2c build --examples                         # all bundled examples\n    x2c build --examples --jobs 4 --reuse chip_examples   # 4 at once; a design whose inputs are all identical to an\n                                                 #   earlier build (RTL, chip repo, flow, tools) is not built again\n    x2c build --example bitslice_acc_mux\n    x2c build --name my_op --top my_op path/to/my_op.v\nAny terminal (print reports already written):\n    x2c build --show\n\nOutputs: chip_build/<name>/ (Makefile, design.pcf, logs, bitstream, flow_report.json)."



PROFILE__build = ROOT / "config" / "chip_profile.json"
EX = ROOT / "hardware" / "rtl"
OPS = ROOT / "hardware" / "rtl"
# Small, deliberately broken designs for the flow tests (written to chip_build/_sources/ when built).
TEST_RTL = {
    "bitslice_acc_bad": """\
// Deliberately broken (missing semicolon): used to check that synth failures are classified.
module bitslice_acc_bad (input wire clk, output reg q)
    always @(posedge clk) q <= ~q
endmodule
""",
    "bitslice_acc_mux": """\
// Same accumulator, output read one byte at a time (sel picks byte 0..2):
// 14+3+3+2+8 = 30 pins <= 36 IOBUF sites. Reading the result takes 3 transfers.
module bitslice_acc_mux (
    input  wire        clk,
    input  wire        rst,
    input  wire        en,
    input  wire [13:0] count,
    input  wire [2:0]  k,
    input  wire [1:0]  sel,
    output wire [7:0]  acc_byte
);
    reg [21:0] acc;
    always @(posedge clk)
        if (rst)     acc <= 22'd0;
        else if (en) acc <= acc + ({8'd0, count} << k);
    wire [23:0] acc_wide = {2'b00, acc};
    assign acc_byte = acc_wide[8*sel +: 8];
endmodule
""",
    "bitslice_acc_parallel": """\
// Example eFPGA operator: shift-and-add accumulator for bit-sliced X2 weights.
// acc <= acc + (count << k) combines the 14-bit X2 counts of up to 8 weight bit-planes.
// All 22 accumulator bits come out in parallel: 14+3+3+22 = 42 pins > 36 IOBUF sites.
module bitslice_acc_parallel (
    input  wire        clk,
    input  wire        rst,
    input  wire        en,
    input  wire [13:0] count,
    input  wire [2:0]  k,
    output reg  [21:0] acc
);
    always @(posedge clk)
        if (rst)     acc <= 22'd0;
        else if (en) acc <= acc + ({8'd0, count} << k);
endmodule
""",
    "macc_over": """\
// Deliberately over capacity: 20 multipliers, the fabric has 18 MACC_8x8_20 blocks.
module macc_over (input wire clk, input wire [7:0] a, output wire q);
  reg [7:0] s [0:19];
  reg [15:0] p [0:19];
  integer i;
  reg x;
  always @(posedge clk) begin
    s[0] <= a;
    for (i = 1; i < 20; i = i + 1) s[i] <= s[i-1] ^ {s[i-1][6:0], s[i-1][7]};
    for (i = 0; i < 20; i = i + 1) p[i] <= s[i] * s[(i+7)%20];
    x = 1'b0;
    for (i = 0; i < 20; i = i + 1) x = x ^ (^p[i]);
  end
  reg qq; always @(posedge clk) qq <= x;
  assign q = qq;
endmodule
""",
    "missing_mod": """\
// Deliberately broken: instantiates a module that does not exist.
module missing_mod (input wire a, output wire y);
  not_a_real_cell u0 (.a(a), .y(y));
endmodule
""",
}
# name -> (rtl source or list of sources, top, expected status, expected failure cause)
def _test_source(name, out):
    """Write one of the TEST_RTL designs where the build can read it."""
    p = Path(out) / "_sources" / f"{name}.v"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(TEST_RTL[name], encoding="utf-8")
    return p


EXAMPLES = {
    "repo_counter": ("REPO:user_designs/designs/classic/counter/counter.v", "counter", "ok", None),
    "bitslice_acc_mux": ("TEST:bitslice_acc_mux", "bitslice_acc_mux", "ok", None),
    "bitslice_acc_parallel": ("TEST:bitslice_acc_parallel", "bitslice_acc_parallel", "failed", "pin_budget_exceeded"),
    "bitslice_acc_bad": ("TEST:bitslice_acc_bad", "bitslice_acc_bad", "failed", "syntax_error"),
    "missing_mod": ("TEST:missing_mod", "missing_mod", "failed", "unknown_module"),
    "macc_over": ("TEST:macc_over", "macc_over", "failed", "over_capacity"),
    "repo_reram_cim_32x32": ("REPO:user_designs/designs/classic/reram_cim_32x32/reram_cim_32x32.sv", "reram_cim_32x32", "ok", None),
    "repo_macc_8x8_20": ("REPO:user_designs/designs/classic/macc_8x8_20/macc_8x8_20.sv", "macc_8x8_20", "ok", None),
    "repo_ram_32x4_2r_1w": ("REPO:user_designs/designs/classic/ram_32x4_2r_1w/ram_32x4_2r_1w.sv", "ram_32x4_2r_1w", "ok", None),
    "repo_register_file": ("REPO:user_designs/designs/classic/register_file/register_file.sv", "register_file", "ok", None),
    "x2_vendor_cfg": (EX / "x2_vendor_cfg.sv", "x2_vendor_cfg", "ok", None),
    "x2_recombiner": (EX / "x2_recombiner.v", "x2_recombiner", "ok", None),
    "x2_engine2": (EX / "x2_engine2.v", "x2_engine2", "ok", None),
    "x2_engine2_4bit": ([EX / "x2_engine2_4bit.v", EX / "x2_engine2.v"], "x2_engine2_4bit", "ok", None),
    "x2_engine2_ops": ([EX / "x2_engine2_ops.v", EX / "x2_engine2.v", OPS / "requant_i32_i8.v", OPS / "relu8.v",
                        OPS / "add8_sat.v"], "x2_engine2_ops", "ok", None),     # engine + requant + ReLU + add: 36 pins
    "x2_engine2_epi": ([EX / "x2_engine2_epi.v", EX / "x2_engine2.v", OPS / "x2_epilogue.v"],    # 4-bit engine + the
                       "x2_engine2_epi", "failed", "over_capacity"),         # epilogue: 2419/2160 cells, measured
    "x2_engine2_epi1": ([EX / "x2_engine2_epi.v", EX / "x2_engine2.v", OPS / "x2_epilogue.v"],
                        "x2_engine2_epi1", "ok", None),                      # 1-bit engine + the epilogue: 36 pins
}


def line(r):
    u = r.get("utilisation") or {}
    used = ", ".join(f"{k} {v['used']}/{v['available']}" for k, v in u.items() if v["used"])
    pins = r.get("pins")
    p = f"pins {pins['needed']}/{pins['available']}" if pins else "pins -"
    f = r.get("failure")
    why = f"{f['stage']}: {f['cause']}" if f else ""
    a = r.get("bitstream_audit")
    aud = f" | V0 {a['set_bits']}/{a['required_bits']} bits" if a and a.get("required_bits") is not None else ""
    return f"{r['design']:24s} {r['status']:7s} {p:12s} {why:32s} {used}{aud}"


def _kept_build(folder, name, key):
    """The kept result of this design, only if it was built from exactly these inputs; else None (build it)."""
    if folder is None:
        return None
    try:
        rec = json.loads((folder / f"{name}.json").read_text())
        return rec if rec["key"] == key and rec["report"]["design"] == name else None
    except (OSError, ValueError, KeyError, TypeError):            # none yet, or a damaged file: build
        return None


def _keep_build(folder, name, key, report, seconds):
    folder.mkdir(parents=True, exist_ok=True)
    rec = {"key": key, "built": time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()), "seconds": round(seconds, 1), "report": report}
    tmp = folder / f"{name}.tmp"
    tmp.write_text(json.dumps(rec, indent=1) + "\n")
    tmp.replace(folder / f"{name}.json")


def main_build(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--examples", action="store_true")
    g.add_argument("--example", choices=sorted(EXAMPLES))
    g.add_argument("--show", action="store_true")
    g.add_argument("--name")
    ap.add_argument("--top")
    ap.add_argument("rtl", nargs="*")
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--jobs", type=int, default=1, help="with --examples: build this many designs at once")
    ap.add_argument("--reuse", metavar="DIR", help="with --examples: keep each result in DIR and reuse it while EVERY input "
                    "is identical (RTL, chip repo, flow code, tool versions); an unexpected result is never kept")
    a = ap.parse_args(argv)
    out = Path(a.out)

    if a.show:
        reps = sorted(out.glob("*/flow_report.json"))
        for p in reps:
            print(line(json.loads(p.read_text())))
        return 0 if reps else 1

    if not PROFILE__build.is_file():
        raise SystemExit("config/chip_profile.json missing: run x2c chip profile first")
    profile = json.loads(PROFILE__build.read_text())
    repo = ChipRepo()
    jobs = []
    if a.name:
        if not (a.top and a.rtl):
            raise SystemExit("--name needs --top and at least one RTL file")
        jobs.append((a.name, [Path(x) for x in a.rtl], a.top, None, None))
    else:
        for n in (sorted(EXAMPLES) if a.examples else [a.example]):
            src, top, st, cause = EXAMPLES[n]
            srcs = src if isinstance(src, list) else [src]
            paths = [repo.path(x[5:]) if str(x).startswith("REPO:") else _test_source(x[5:], out)
                     if str(x).startswith("TEST:") else Path(x) for x in srcs]
            jobs.append((n, paths, top, st, cause))

    records = Path(a.reuse) if a.reuse and a.examples else None
    digest, tools = (repo_content_digest(repo.root), tool_versions()) if records else (None, None)

    def one(job):
        name, rtl, top, want_status, want_cause = job
        key = build_key(rtl, top, profile, digest, tools) if records else None
        rec = _kept_build(records, name, key)
        t0 = time.time()
        r = rec["report"] if rec else run_flow(name, rtl, top, profile, repo, out)
        good = want_status is None or (r["status"], (r["failure"] or {}).get("cause")) == (want_status, want_cause)
        good = good and r["chip_repo_read_only"]
        if records and good and not rec:
            _keep_build(records, name, key, r, time.time() - t0)
        return r, good, rec, time.time() - t0

    ok, reused = True, 0
    print(f"{'design':24s} {'status':7s} {'pins':12s} {'failure':32s} utilisation (used/available)")
    with ThreadPoolExecutor(max(1, a.jobs)) as pool:
        for done in as_completed({pool.submit(one, j): j for j in jobs}):
            r, good, rec, sec = done.result()
            print(line(r) + (f" | REUSED: identical inputs, built {rec['built']} in {rec['seconds']:.0f} s" if rec else f" | {sec:.0f} s"),
                  flush=True)
            if not good:
                want = next((j[3:] for j in jobs if j[0] == r["design"]), None)
                print(f"{'':24s} UNEXPECTED: wanted {want[0]}/{want[1]}" if want and want[0] else
                      f"{'':24s} UNEXPECTED: the chip repository changed during the build")
            ok, reused = ok and good, reused + bool(rec)
    if a.examples or a.example:
        print(f"EXAMPLES AS EXPECTED: {ok}" + (f"  ({len(jobs) - reused} built, {reused} reused)" if records else ""))
    print(f"reports: {out}{'/'}<design>/flow_report.json")
    return 0 if ok else 1


# ====================================================================================================
# x2c audit
# ====================================================================================================
_DOC_audit = "Audit chip bitstreams (V0 / S10) against the chip's real frame layout and bitstream spec.\n\n    x2c audit --all                      # every successful chip_build/<design>/\n    x2c audit --design bitslice_acc_mux\n    x2c audit --bit X.bit [--fasm X.fasm]\n\nWorks in either terminal (no hardware tools needed). Reads the chip repo, never writes to it."



BUILD = ROOT / "chip_build"
PROFILE__audit = ROOT / "config" / "chip_profile.json"


def row(name, r):
    s = r["summary"]
    dec = (f"{s['set_bits']}/{s['required_bits']} bits, missing {s['missing']}, unexplained {s['unexplained']}, "
           f"unparsed {s['unparsed_fasm_lines']}") if s["required_bits"] is not None else "no FASM: structure only"
    bad = f" failed {s['failed_checks']}" if s["failed_checks"] else ""
    return f"{name:24s} {'PASS' if r['ok'] else 'FAIL'}  structure {'ok' if s['structural_ok'] else 'BAD'}{bad}  {dec}"


def main_audit(argv=None):
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--all", action="store_true")
    g.add_argument("--design")
    g.add_argument("--bit")
    ap.add_argument("--fasm")
    ap.add_argument("--build", default=str(BUILD))
    a = ap.parse_args(argv)

    repo = ChipRepo()
    before = repo.tree_fingerprint()
    chip_profile = json.loads(PROFILE__audit.read_text()) if PROFILE__audit.is_file() else None
    profile, spec = chip_fabric_profile(repo, chip_profile=chip_profile)
    print(f"profile: {profile.columns} columns x {profile.rows_per_frame} rows x {profile.frames_per_col} frames, "
          f"first row word = Y{profile.top_row_y}, exact size {profile.max_bytes} bytes (chip loader)")

    jobs = []
    if a.bit:
        jobs.append((Path(a.bit).stem, Path(a.bit), Path(a.fasm) if a.fasm else None, None))
    else:
        reports = sorted(Path(a.build).glob("*/flow_report.json"))
        for rp in reports:
            fr = json.loads(rp.read_text())
            if a.design and fr["design"] != a.design:
                continue
            if fr["status"] != "ok":
                continue
            d = rp.parent
            jobs.append((fr["design"], d / f"{fr['top']}.bit", d / f"{fr['top']}.fasm", d))
        if a.design and not jobs:
            raise SystemExit(f"no successful flow report for design {a.design} in {a.build}")

    ok = True
    for name, bit, fasm, folder in jobs:
        r = audit_chip_bitstream(bit.read_bytes(), fasm.read_text() if fasm else None, profile=profile, spec=spec)
        print(row(name, r))
        ok &= r["ok"]
        if folder is not None:
            (folder / "bitstream_audit.json").write_text(json.dumps(r, indent=2) + "\n")
    untouched = before == repo.tree_fingerprint()
    print(f"chip repo read-only: {untouched}")
    print(f"BITSTREAM AUDIT: {'PASS' if ok and untouched and jobs else 'FAIL'} ({len(jobs)} bitstreams)")
    return 0 if ok and untouched and jobs else 1


# ====================================================================================================
# x2c formal
# ====================================================================================================
_DOC_formal = "Formal checks and lint (review item 4). Ubuntu terminal, with the chip toolchain on PATH:\n\n    x2c formal                       # everything (a few minutes)       also: x2c formal\n    x2c formal --part spec,netlist   # only the operator proofs (seconds)\n    x2c formal --part engine --depth 14\n\nParts (see verification/rtl.py):\n  spec     A2 operators == independent specs for EVERY input; a broken copy must give a counterexample\n  netlist  chip-synthesized operators == their RTL for EVERY input (repo primitive models); the repo's own multiplier map\n           must give a counterexample for requant_i32_i8 (why hardware/rtl/MACC_8x8_20_map_signed.v exists)\n  lint     Verilator -Wall: no errors, none of the serious warning classes\n  engine   SymbiYosys BOUNDED check of the two-block engine (1-bit and 4-bit) against an unconstrained X2; a copy without\n           the pipeline's forwarding must fail\nReport: reports/formal/report.json; work folders: chip_build/formal/."



PARTS = ("spec", "netlist", "lint", "engine")
REPORT = ROOT / "reports" / "formal" / "report.json"
WORK = ROOT / "chip_build" / "formal"


def row__formal(name, expect, got, detail=""):
    ok = got == expect
    print(f"  {'PASS' if ok else 'FAIL'}  {name:46s} expected {expect:14s} got {got:14s} {detail}")
    return {"check": name, "expected": expect, "got": got, "ok": ok, "detail": detail}


def main_formal(argv=None):
    ap = argparse.ArgumentParser(description=_DOC_formal, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", default=",".join(PARTS), help=f"comma list of {', '.join(PARTS)}")
    ap.add_argument("--depth", type=int, default=10, help="engine: clocks after reset to check (bounded)")
    ap.add_argument("--solver", default="bitwuzla", help="engine: SMT solver for SymbiYosys (bitwuzla, boolector, yices)")
    a = ap.parse_args(argv)
    parts = [p.strip() for p in a.part.split(",") if p.strip()]
    bad = [p for p in parts if p not in PARTS]
    if bad:
        ap.error(f"unknown part(s) {bad}")
    import x2c.chip.flow as cf
    from x2c.chip.flow import ChipRepo
    env = cf.tool_env()
    need = {"spec": ["yosys"], "netlist": ["yosys", "make"], "lint": ["verilator"], "engine": ["sby", "yosys-smtbmc", a.solver]}
    missing = sorted({t for p in parts for t in need[p] if not shutil.which(t, path=env["PATH"])})
    if missing:
        print(f"tools not found: {missing}. Run in the Ubuntu terminal after your chip toolchain export line.")
        return 2
    repo = ChipRepo()
    before = repo.tree_fingerprint()
    rows, t0 = [], time.time()
    if "spec" in parts:
        print("SPEC: A2 operators vs independent specs, every input (Yosys SAT)")
        for op in F.OPS__formal:
            rtl = (ROOT / "hardware" / "rtl" / f"{op}.v").read_text(encoding="utf-8")
            r = F.prove_spec(op, rtl, WORK / "spec" / op, env)
            rows.append(row__formal(f"spec {op}", "proved", r["result"], f"{r['seconds']} s"))
            old, new = F.MUTANTS[op]
            r = F.prove_spec(op, rtl.replace(old, new, 1), WORK / "spec" / f"{op}_mutant", env)
            rows.append(row__formal(f"spec {op} (broken copy: {old} -> {new})", "counterexample", r["result"],
                            json.dumps(r.get("values", {}))))
        r = F.prove_epilogue(WORK / "spec" / "epilogue", env)
        rows.append(row__formal("spec epilogue requant (add-and-shift == TFLite C code, every product and shift)", "proved",
                        r["result"], f"{r['seconds']} s"))
        r = F.prove_epilogue(WORK / "spec" / "epilogue_mutant", env, mutate=True)
        rows.append(row__formal("spec epilogue requant (broken copy: no negative correction)", "counterexample", r["result"],
                        json.dumps(r.get("values", {}))))
    if "netlist" in parts:
        print("NETLIST: chip synthesis of each operator vs its RTL, every input (repo primitive models)")
        for op in F.OPS__formal:
            rtl = ROOT / "hardware" / "rtl" / f"{op}.v"
            net = F.synth_core(op, rtl, WORK / "netlist" / op / "synth", env, repo)
            r = F.prove_netlist(op, rtl, net, WORK / "netlist" / op / "prove", env, repo)
            rows.append(row__formal(f"netlist {op} (signed multiplier map)", "proved", r["result"], f"{r['seconds']} s"))
        op = "requant_i32_i8"
        net = F.synth_core(op, ROOT / "hardware" / "rtl" / f"{op}.v", WORK / "netlist" / "repo_map" / "synth", env, repo,
                           multiplier=(str(repo.path(F.REPO_MULTIPLIER)), "8 8 2 2 12"))
        r = F.prove_netlist(op, ROOT / "hardware" / "rtl" / f"{op}.v", net, WORK / "netlist" / "repo_map" / "prove", env, repo)
        rows.append(row__formal(f"netlist {op} (the REPO's multiplier map)", "counterexample", r["result"], json.dumps(r.get("values", {}))))
    if "lint" in parts:
        print("LINT: Verilator -Wall")
        for top, files in F.LINT_DESIGNS.items():
            r = F.lint(top, files, WORK / "lint" / top, env, repo)
            detail = (f"errors {r['errors']} serious {r['serious']}" if r["result"] != "clean"
                      else (", ".join(f"{k} {v}" for k, v in sorted(r["warnings"].items())) or "no warnings"))
            rows.append(row__formal(f"lint {top}", "clean", r["result"], detail))
    if "engine" in parts:
        print(f"ENGINE: SymbiYosys bounded check, {a.depth} clocks after reset (this is the slow part)")
        for cb in (1, 4):
            r = F.engine_bmc(cb, a.depth, WORK / "engine" / f"bit{cb}", env, solver=a.solver)
            rows.append(row__formal(f"engine x2_engine2 CELL_BITS={cb} (P1-P3)", "pass", r["result"], f"{r['seconds']} s"))
        r = F.engine_bmc(4, a.depth, WORK / "engine" / "mutant_no_forwarding", env, mutate=True, solver=a.solver)
        rows.append(row__formal("engine without forwarding (broken copy)", "fail", r["result"],
                        f"{r['seconds']} s, failed {', '.join(r['failed_asserts']) or '-'}, trace {r['trace']}"))
    unchanged = repo.tree_fingerprint() == before
    ok = all(r["ok"] for r in rows) and unchanged
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({"generated": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "parts": parts,
                                  "engine_depth": a.depth if "engine" in parts else None, "ok": ok, "rows": rows,
                                  "chip_repo_unchanged": unchanged, "seconds": round(time.time() - t0, 1),
                                  "evidence_level": F.EVIDENCE}, indent=1), encoding="utf-8")
    print(f"\nFORMAL {'PASS' if ok else 'FAIL'}: {sum(r['ok'] for r in rows)}/{len(rows)} checks as expected"
          f"{'' if unchanged else ' (CHIP REPO CHANGED!)'}   report: {REPORT.as_posix()}")
    if "engine" in parts:
        print(f"  engine result is BOUNDED: every X2 behaviour that keeps the handshake rules, for {a.depth} clocks after reset")
    print(f"[{F.EVIDENCE}]")
    return 0 if ok else 1


# ====================================================================================================
# x2c chain
# ====================================================================================================
_DOC_chain = "One command for the whole chain of an eFPGA operator on the BM Labs chip (sky130-reram-fpga):\nNumPy golden -> A2 Verilog -> the chip flow (Yosys, nextpnr, bitstream) -> V0 audit -> netlist simulation -> check.\n\n    x2c chain --op all                   # every operator that fits the chip's 36 pins\n    x2c chain --op relu8 --plan          # show the stages and the exact commands, run nothing\n    x2c chain --op relu8 --from-stage sim    # redo only sim + check (keeps the bitstream from the last flow)\n    x2c chain --op all --repair 2        # if a run does not pass: A3 names the cause, and a mechanical fix runs (at most 2)\n\nStages (stop at the first one that does not pass): rtl, prep, env, flow, sim, check (verification/chain.py).\nJobs in reports/chip_jobs/, builds in chip_build/chain_<op>/. Old result files are deleted first, so a failed run cannot\nbe mistaken for an earlier pass. --repair N closes the feedback lane (agents/repair.py): A3 (--a3-llm, default the rule\nstand-in: free) names the cause; A2 regenerates the Verilog, or the stage that was cut short runs again; any other cause\nstops with its known fix. Report: reports/chip_chain_report.json."

KEYS = {"groq": "GROQ_API_KEY", "openrouter": "OPENROUTER_API_KEY"}


def say(msg):
    print(msg, flush=True)


def make_llm(name, op, model=None):
    if name == "mock":
        return MockRTLLLM(op)
    return OpenRouter(model=model, agent="A2") if name == "openrouter" else GroqLLM(model=model)      # openrouter: OpenAI's Agents SDK


def rtl_step(op, cfg):
    """The rtl stage: hardware/rtl/<op>.v re-checked in Yosys vs NumPy, or A2 asked for new Verilog."""
    def rtl():
        path = Path("hardware/rtl") / f"{op}.v"
        note = ""
        if path.exists() and not cfg.regen_rtl:
            res = check_rtl(op, path.read_text(encoding="utf-8"))
            if res["status"] == "pass":
                return "pass", f"{path.as_posix()} re-checked in Yosys vs NumPy: {res['vectors']} vectors"
            note = f"existing file failed its re-check ({res.get('stage')}); asked A2 again. "
        if cfg.llm in KEYS and not os.environ.get(KEYS[cfg.llm]):
            from x2c.agents.llm import key_missing
            return "blocked", key_missing(KEYS[cfg.llm])
        r = run_rtl_agent(make_llm(cfg.llm, op, cfg.model), op)
        if r["verified"]:
            return "pass", f"{note}A2 ({cfg.llm}) wrote Verilog; Yosys vs NumPy: {r['vectors']} vectors, {r['attempts']} attempt(s)"
        why = f"{r['last_stage']}: {r['last_errors'][0]}" if r["last_errors"] else (r["llm_error"] or r["stopped"])
        return "fail", f"{note}A2 produced no passing Verilog ({why})"
    return rtl


def build_steps(op, cfg, exec_fn=fc.run_command, preflight=None):
    """The stage functions for one operator on the chip. exec_fn runs a command (replaced by a fake in the tests)."""
    preflight = preflight if preflight is not None else {}
    return cc.build_chip_steps(op, cfg, exec_fn, preflight, rtl_step(op, cfg), say)


def diagnose(op, r, target="chip"):
    """For a run that did not pass: the root cause the evidence RULES support (verification/debug.py; no LLM is called here, so the chain
    stays deterministic). The result is kept in r["diagnosis"] for the report. Lines to print; nothing for a passing run."""
    if str(r.get("verdict", "")).startswith("PASS"):
        return []
    try:
        ev = chain_debug.collect_chip_evidence(op, r)
        cands = chain_debug.chip_rule_candidates(ev)
    except Exception as e:  # noqa: BLE001  - a diagnosis is a hint; it must never break the chain's own result
        r["diagnosis"] = {"error": f"{type(e).__name__}: {e}"}
        return []
    r["diagnosis"] = {"rule_based_candidates": cands, "source": "rules (no LLM)"}
    ask = ("x2c agent a3 --llm openrouter   "
           "(asks the debug agent; the answer is checked against the same evidence)")
    if not cands:
        return [f"  likely cause: not one of the known causes. Second opinion: {ask}"]
    c = chain_debug.cause_info(cands[0])
    return [f"  likely cause [{cands[0]}]: {c['suspect']}", f"    fix: {c['fix']}", f"    (from the evidence rules, no LLM. Second opinion: {ask})"]


def repair(op, r, a, cfg, exec_fn, preflight):
    """The feedback lane: A3 names the cause, agents/repair.py picks a mechanical fix, the chain runs again."""
    import x2c.agents.repair as rp
    from x2c.agents.debug import run_chain_debug_agent
    from x2c.commands.agents import make_llm as make_a3_llm
    def diagnose_with_a3(res):
        return run_chain_debug_agent(make_a3_llm(a.a3_llm, a.model if a.a3_llm != "mock" else None), op, res, target="chip")

    def rerun(plan):
        c2 = SimpleNamespace(**vars(cfg))
        c2.regen_rtl, c2.from_stage = cfg.regen_rtl or plan.regen_rtl, plan.from_stage
        removed = cc.clean_job__chip_chain(op, plan.from_stage)
        if removed:
            say(f"  cleared old results: {', '.join(removed)}")
        r2 = fc.run_chain(op, build_steps(op, c2, exec_fn, preflight), plan.from_stage, say)
        say("\n".join(cc.format_summary__chip_chain(r2)))
        return r2

    say(f"  A3 + repair (A3: {a.a3_llm}{' = the evidence rules, no model' if a.a3_llm == 'mock' else ''}; at most {a.repair}):")
    final, rec = rp.repair_loop(r, diagnose_with_a3, rerun, a.repair, say)
    final["repair"] = rec
    say(f"  repair result for {op}: {rec['status']} -> {final['verdict']}")
    return final


def write_report(results, cfg, versions):
    """One report for all operators: a run replaces only the operators it ran (each result keeps its own run_at), so
    running --op relu8 after --op all keeps add8_sat and requant_i32_i8. Times are local, with the UTC offset."""
    target = "chip"
    path = cc.REPORT
    path.parent.mkdir(parents=True, exist_ok=True)
    now = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    merged = {}
    try:
        prev = json.loads(path.read_text(encoding="utf-8"))
        if prev.get("target") == target:
            merged = {r["op"]: r for r in prev.get("results", []) if isinstance(r, dict) and r.get("op")}
    except (OSError, ValueError):
        pass
    for r in results:
        r.setdefault("run_at", now)
        merged[r["op"]] = r
    import x2c.chip.x2 as x2_facts
    clock = {"clock_target_mhz": x2_facts.value("clock_mhz"),     # what PASS is judged against (project clock)
             "nextpnr_target_mhz": 12.0,                          # what nextpnr itself was told (the repo's built-in target)
             "clock_note": "timing PASS means nextpnr's fmax >= clock_target_mhz; nextpnr runs with its 12 MHz default"}
    path.write_text(json.dumps({"generated": now, "target": target, "runner": cfg.runner, "distro": cfg.distro,
                                "tool_versions": versions, **clock,
                                "ops_this_run": [r["op"] for r in results],
                                "results": [merged[k] for k in sorted(merged)],
                                "evidence_level": cc.EVIDENCE_LEVEL__chip_chain},
                               indent=2, default=str), encoding="utf-8")


def main_chain(argv=None, exec_fn=fc.run_command):
    ap = argparse.ArgumentParser(description=_DOC_chain, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--op", action="append", required=True, help="operator (repeat, or comma-separated), or 'all'")
    ap.add_argument("--from-stage", choices=fc.STAGES, default="rtl")
    ap.add_argument("--target", choices=["chip"], default="chip", help="the BM Labs chip, sky130-reram-fpga (the only target)")
    ap.add_argument("--runner", choices=["native"], default="native", help="tools run in this Linux shell (the only runner)")
    ap.add_argument("--llm", choices=["mock", "groq", "openrouter"], default="mock")
    ap.add_argument("--model", default=None)
    ap.add_argument("--regen-rtl", action="store_true", help="ask A2 for new Verilog even if hardware/rtl/<op>.v already passes")
    ap.add_argument("--timeout", type=int, default=1800, help="seconds allowed for each chip-flow stage")
    ap.add_argument("--heartbeat", type=int, default=30, help="seconds between 'still running' lines")
    ap.add_argument("--plan", action="store_true", help="show the stages and exact commands, run nothing")
    ap.add_argument("--repair", type=int, default=0, metavar="N",
                    help="after a run that did not pass: A3 names the cause and a mechanical repair runs, at most N times (0 = off)")
    ap.add_argument("--a3-llm", choices=["mock", "groq", "openrouter"], default="mock",
                    help="who answers for A3 during --repair (mock = the evidence rules: free)")
    a = ap.parse_args(argv)
    if a.repair < 0 or a.repair > 5:
        sys.exit("--repair must be 0..5")
    if a.repair and a.a3_llm in KEYS and not os.environ.get(KEYS[a.a3_llm]):
        from x2c.agents.llm import key_missing
        sys.exit(key_missing(KEYS[a.a3_llm]))

    wrappable, unwrappable = cc.wrappable_ops()
    ops = []
    for item in a.op:
        for o in item.split(","):
            o = o.strip()
            if o == "all":
                ops += [x for x in wrappable if x not in ops]
                for x, why in unwrappable.items():
                    say(f"skipping {x}: {why}")
            elif o in unwrappable:
                sys.exit(f"cannot wrap {o}: {unwrappable[o]}.")
            elif o in OPS__chain:
                ops += [o] if o not in ops else []
            else:
                sys.exit(f"unknown op '{o}'. Available: {', '.join(OPS__chain)}, all")
    cfg = SimpleNamespace(runner="native", distro=None, llm=a.llm, model=a.model, regen_rtl=a.regen_rtl,
                          timeout_s=a.timeout, heartbeat_s=a.heartbeat, from_stage=a.from_stage, target="chip")
    if a.plan:
        for op in ops:
            print("\n".join(cc.plan_text(op, cfg)))
        return 0

    preflight, results = {}, []
    for op in ops:
        say(f"\nCHIP CHAIN  op={op}  from={cfg.from_stage}")
        removed = cc.clean_job__chip_chain(op, cfg.from_stage)
        if removed:
            say(f"  cleared old results: {', '.join(removed)}")
        r = fc.run_chain(op, build_steps(op, cfg, exec_fn, preflight), cfg.from_stage, say)
        say("\n".join(cc.format_summary__chip_chain(r)))
        if a.repair and not r["verdict"].startswith("PASS"):
            r = repair(op, r, a, cfg, exec_fn, preflight)
        results.append(r)
        for line in diagnose(op, r):                  # A3's evidence rules (no LLM)
            say(line)
    versions = (preflight.get("info") or {}).get("versions", {})
    write_report(results, cfg, versions)
    if len(results) > 1:
        say("\nALL OPERATORS: " + " | ".join(f"{r['op']} {r['verdict']}" for r in results))
    say(f"report: {cc.REPORT.as_posix()}\n[{cc.EVIDENCE_LEVEL__chip_chain}]")
    return 0 if all(r["verdict"].startswith("PASS") for r in results) else 1
