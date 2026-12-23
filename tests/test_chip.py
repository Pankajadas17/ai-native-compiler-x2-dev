"""Tests: the real chip (sky130 ReRAM FPGA): profile, flow, bitstream audit, operator chain, partition, chip program,
fabric costs and budget, formal checks, A3 and repair on the chip."""
from tests.helpers import FIXTURES
import copy
import hashlib
import json
import numpy as np
import pickle
import pytest
import random
import re
import shutil
import struct
import subprocess
import sys
import x2c.commands.agents as cli
import x2c.commands.chip as chain__chip_debug
import x2c.commands.chip as chain__repair
import x2c.commands.chip as rfc
from dataclasses import replace
from datetime import date
from pathlib import Path
from types import SimpleNamespace
import x2c.agents.repair as rp
from x2c.agents.debug import CHIP_PROMPT
from x2c.agents.debug import MockChainDebugLLM
from x2c.agents.debug import PROMPT
from x2c.agents.debug import run_chain_debug_agent
from x2c.agents.llm import Action
import x2c.chip.flow as cb
import x2c.chip.flow as cf
import x2c.chip.flow as cr
import x2c.chip.fabric as fb
import x2c.chip.fabric as fabric_costs
import x2c.chip.fabric as fc__fabric_costs
import x2c.chip.fabric as fp
from x2c.chip.flow import ChipRepo
from x2c.chip.flow import ChipRepoError
from x2c.chip.flow import INPUT_FILES
from x2c.chip.flow import lf_sha256
from x2c.chip.flow import locate_repo
from x2c.chip.x2 import X2Config
import x2c.compiler.program as cp
import x2c.compiler.x2 as xp
from x2c.compiler.ir import IRGraph
from x2c.compiler.ir import IRNode
from x2c.compiler.ir import TensorType
from x2c.compiler.partition import has_chip
from x2c.compiler.partition import load_hardware
from x2c.compiler.partition import plan_from_targets
from x2c.compiler.partition import propose_partition_baseline
from x2c.compiler.partition import validate_partition
import x2c.verification.debug as cd
import x2c.verification.chain as cc
import x2c.verification.agent_tools as ct
import x2c.verification.chain as fc
import x2c.verification.rtl as F
from x2c.verification.bitstream_audit import audit_against_fasm
from x2c.verification.bitstream_audit import audit_structure
from x2c.verification.bitstream_audit import load_spec
from x2c.verification.bitstream_audit import parse_fasm
from x2c.verification.bitstream_audit import profile_from_fabric_csv
from x2c.verification.bitstream_audit import required_bits
from x2c.verification.rtl import LOWER
from x2c.verification.rtl import Netlist
from x2c.verification.rtl import _yosys


# ====================================================================================================
# test_chip_bitstream_audit.py: Phase 5: V0 bitstream audit on the real chip (classic_fabric_reram).
# ====================================================================================================
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


FIX = FIXTURES / "chip_bitstream"
DESIGNS = ["repo_counter", "bitslice_acc_mux", "x2_vendor_cfg"]


@pytest.fixture(scope="module")
def chip():
    try:
        repo = ChipRepo()
    except ChipRepoError as e:
        pytest.skip(str(e))
    if not repo.path(cb.SPEC).is_file():
        pytest.skip("bitStreamSpec.bin missing")
    profile, spec = cb.chip_fabric_profile(repo)
    return profile, spec


def bit(name):
    return (FIX / f"{name}.bit").read_bytes()


def fasm(name):
    return (FIX / f"{name}.fasm").read_text()


# ---------------------------------------------------------------- no repo needed
def test_unsized_fasm_literal_is_parsed():
    """nextpnr writes X2 parameters as unsized literals ('b0111110); these used to be 'unparsed'."""
    feats, bad = parse_fasm("X20Y6.A.TDC_TIME_OUT[6:0] = 'b0111110\nX1Y1.A.INIT[7:0] = 8'h0F\n")
    assert bad == []
    assert feats[0] == ("X20Y6", "A.TDC_TIME_OUT", (6, 0), "0111110")
    assert feats[1][3] == "00001111"


def test_unpickler_refuses_code(tmp_path):
    p = tmp_path / "evil.bin"
    p.write_bytes(pickle.dumps({"TileSpecs": {}, "ArchSpecs": {}, "x": date(2026, 1, 1)}))
    with pytest.raises(pickle.UnpicklingError):
        cb.load_spec_pickle(p)


def test_chip_core_params_parse():
    text = ("localparam FRAME_BITS_PER_ROW = 32;\nlocalparam MAX_FRAMES_PER_COL = 20;\n"
            "localparam FABRIC_NUM_COLUMNS = 21;\nlocalparam FABRIC_NUM_ROWS = 20;\n"
            ".BITSTREAM_LENGTH_WORDS (32'h227A),\n")
    assert cb.chip_core_params(text) == {"rows": 20, "columns": 21, "frames_per_col": 20,
                                         "frame_bits_per_row": 32, "bitstream_words": 0x227A}


# ---------------------------------------------------------------- real chip
def test_chip_profile_values(chip):
    p, spec = chip
    assert (p.columns, p.rows_per_frame, p.frames_per_col, p.frame_bits_per_row) == (21, 20, 20, 32)
    assert p.top_row_y == 19 and p.max_bytes == 35304
    assert spec["ArchSpecs"]["IncludeBorderRows"] is True
    assert p.layout["row_word"] == "rows_per_frame - 1 - Y"


@pytest.mark.parametrize("name", DESIGNS)
def test_real_chip_bitstreams_pass_both_levels(chip, name):
    p, spec = chip
    r = cb.audit_chip_bitstream(bit(name), fasm(name), profile=p, spec=spec)
    s = r["summary"]
    assert r["ok"], s
    assert s["missing"] == 0 and s["unexplained"] == 0 and s["unparsed_fasm_lines"] == 0
    assert s["set_bits"] == s["required_bits"] > 0


def test_demo_row_numbering_fails_on_the_chip(chip):
    """Locks in the finding: the demo-fabric layout (no border rows) does NOT fit this chip."""
    p, spec = chip
    demo = replace(p, top_row_y=None)
    d = audit_against_fasm(bit("repo_counter"), demo, fasm("repo_counter"), spec["TileSpecs"])
    assert not d["ok"] and d["missing_count"] > 0


def test_old_size_limit_would_reject_every_chip_bitstream(chip):
    p, _ = chip
    s = audit_structure(bit("repo_counter"), replace(p, max_bytes=16384))
    assert any(c["id"] == "V0.1b" and not c["ok"] for c in s["checks"])


def _byte_and_mask(p, tile, idx):
    x, y = (int(v) for v in tile[1:].split("Y"))
    f, b = divmod(idx, p.frame_bits_per_row)
    r = p.top_row_y - y
    frame_bytes = 4 + p.rows_per_frame * p.frame_bits_per_row // 8
    word_off = 20 + (x * p.frames_per_col + f) * frame_bytes + 4 + r * 4
    return word_off + (3 - b // 8), 1 << (b % 8)          # big-endian word


def test_flipped_x2_parameter_bit_is_caught_and_named(chip):
    p, spec = chip
    req, _, _ = required_bits(fasm("x2_vendor_cfg"), spec["TileSpecs"])
    key = next(k for k, v in sorted(req.items()) if any("TDC_TIME_OUT" in n for n in v))
    data = bytearray(bit("x2_vendor_cfg"))
    off, mask = _byte_and_mask(p, *key)
    assert data[off] & mask, "layout arithmetic should land on a set bit"
    data[off] ^= mask
    s = audit_structure(bytes(data), p)
    assert s["ok"], "structure cannot see a payload flip (known limit)"
    d = audit_against_fasm(bytes(data), p, fasm("x2_vendor_cfg"), spec["TileSpecs"])
    assert not d["ok"] and d["missing_count"] == 1
    assert any("TDC_TIME_OUT" in n for n in d["missing"][0]["needed_by"])


def test_a_stray_bit_is_reported_as_unexplained(chip):
    p, spec = chip
    data = bytearray(bit("repo_counter"))
    got = set(required_bits(fasm("repo_counter"), spec["TileSpecs"])[0])
    key = next((t, i) for t, feats in spec["TileSpecs"].items() for d in feats.values() for i, v in d.items()
               if v == "1" and (t, i) not in got)
    off, mask = _byte_and_mask(p, *key)
    data[off] ^= mask
    d = audit_against_fasm(bytes(data), p, fasm("repo_counter"), spec["TileSpecs"])
    assert not d["ok"] and d["unexplained_count"] == 1


def test_cross_check_rejects_a_mismatching_chip_profile(chip):
    _, spec = chip
    bad = {"fabric": {"grid": {"columns": 21, "rows": 19}}}
    with pytest.raises(ValueError, match="grid"):
        cb.chip_fabric_profile(spec=spec, chip_profile=bad)


# ====================================================================================================
# test_chip_chain.py: The operator chain on the BM Labs chip (x2c chain --target chip, verification/chain.py).
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__chip_chain = FIXTURES / "chip_chain"


def have_yosys():
    try:
        _yosys()
        return True
    except RuntimeError:
        return False


needs_yosys = pytest.mark.skipif(not have_yosys(), reason="Yosys (yowasp-yosys) not installed")


def reference(op):
    from x2c.agents.rtl_agent import REFERENCE_VERILOG
    return REFERENCE_VERILOG[op]


# ------------------------------------------------------------------ pins and wrappers
def test_pins_and_operators():
    assert cc.chip_pins() == 36
    ok, no = cc.wrappable_ops()
    assert ok == ["relu8", "add8_sat", "requant_i32_i8", "max8"] and cc.chip_layout("max8")["pins"] == 25
    assert "x2_engine" in no["x2_acc_step"] and "84" in no["x2_acc_step"]
    assert cc.chip_layout("relu8")["pins"] == 17 and cc.chip_layout("add8_sat")["pins"] == 25
    lay = cc.chip_layout("requant_i32_i8")
    assert lay["mode"] == "two_step" and lay["pins"] == 26


@needs_yosys
@pytest.mark.parametrize("op,flops", [("relu8", 16), ("add8_sat", 24), ("requant_i32_i8", 40)])
def test_wrapper_passes(op, flops):
    r = cc.check_chip_wrapper(op, cc.make_chip_wrapper(op, reference(op)))
    assert r["status"] == "pass" and r["flop_bits"] == flops, r


@needs_yosys
def test_wrapper_faults_are_caught():
    bad_core = reference("relu8").replace("8'sd0 : x", "8'sd1 : x")
    assert cc.check_chip_wrapper("relu8", cc.make_chip_wrapper("relu8", bad_core))["status"] == "fail"
    two = cc.make_chip_wrapper("requant_i32_i8", reference("requant_i32_i8"))
    broken = two.replace("assign lo_n = sel ? lo : d;", "assign lo_n = d;")        # the high tick overwrites the low half
    r = cc.check_chip_wrapper("requant_i32_i8", broken)
    assert r["status"] == "fail" and r["stage"] == "function"
    renamed = cc.make_chip_wrapper("add8_sat", reference("add8_sat")).replace("input  wire [7:0] b,", "input  wire [6:0] b,", 1)
    assert cc.check_chip_wrapper("add8_sat", renamed)["status"] == "fail"


def test_testbench_uses_pins_only():
    for op in ("relu8", "add8_sat", "requant_i32_i8"):
        tb = cc.netlist_tb(op)
        inst = re.search(r"\n\s*" + cc.top_name(op) + r" dut \((.*?)\);", tb).group(1)
        assert ".clk(clk)" in inst and "step" not in inst and "core" not in inst
        assert f"DONE %0d\", {len(next(iter(cc.vectors_for(op).values())))}" in tb


def test_scripts_put_the_chip_python_before_the_cad_suite():
    """The repo Makefile runs bit_gen.py with the first python3 on PATH; OSS CAD Suite ships one without fasm."""
    for text in (cc.PREFLIGHT_SCRIPT__chip_chain, cc.STEP_SCRIPT):
        assert 'export PATH="$(dirname "$PY"):$CAD/bin:$PATH' in text.replace("{{", "{").replace("}}", "}")
    assert "MISSING fasm or numpy in the Makefile's python3" in cc.PREFLIGHT_SCRIPT__chip_chain


def test_missing_fasm_is_named():
    from x2c.chip.flow import classify
    tail = "    import fasm\nModuleNotFoundError: No module named 'fasm'\nmake: *** [makefile.include:90: bitstream] Error 1"
    assert classify("bitstream", tail) == "python_module_missing"


def test_iobuf_stand_in_has_chip_polarity():
    text = (ROOT / "hardware" / "verify" / "IOBUF_chip_sim.v").read_text()
    assert "assign PAD = EN_mux ? IN_mux : 1'bz;" in text and "module IOBUF" in text


# ------------------------------------------------------------------ recorded netlist simulations
def test_recorded_netlist_sims():
    assert cc.parse_netlist_log("relu8", (FIX__chip_chain / "relu8_sim.log").read_text())["status"] == "pass"
    assert cc.parse_netlist_log("add8_sat", (FIX__chip_chain / "add8_sat_sim.log").read_text())["status"] == "pass"
    r = cc.parse_netlist_log("requant_i32_i8", (FIX__chip_chain / "requant_i32_i8_sim.log").read_text())
    assert r["status"] == "fail" and r["reason"].startswith("219/485")
    assert all(v < 0 for b in r["all_mismatches"] for v in b["inputs"].values())
    why = cc.explain_mismatch("requant_i32_i8", r, "  MACC_8x8_20 #(\n" * 4)
    assert why and "4 MACC_8x8_20" in why and "MACC_8x8_20_map_signed.v" in why
    assert cc.explain_mismatch("requant_i32_i8", r, "no multipliers here") is None


def test_corrupted_and_unfinished_logs():
    text = (FIX__chip_chain / "relu8_sim.log").read_text()
    m = re.search(r"^VEC 200 ([01]{8})$", text, re.M)
    flipped = text.replace(m.group(0), "VEC 200 " + ("1" if m.group(1)[0] == "0" else "0") + m.group(1)[1:])
    assert cc.parse_netlist_log("relu8", flipped)["status"] == "fail"
    undefined = re.sub(r"^VEC 5 [01]{8}$", "VEC 5 xxxxxxxx", text, flags=re.M)
    r = cc.parse_netlist_log("relu8", undefined)
    assert r["status"] == "fail" and "1 undefined" in r["reason"]
    assert cc.parse_netlist_log("relu8", text.split("DONE")[0])["status"] == "unverified"
    assert cc.parse_netlist_log("relu8", "")["status"] == "unverified"


# ------------------------------------------------------------------ check stage
def report():
    return json.loads((FIX__chip_chain / "flow_report_relu8.json").read_text())


def sim_pass():
    return cc.parse_netlist_log("relu8", (FIX__chip_chain / "relu8_sim.log").read_text())


def test_timing_lines():
    t = cc.final_timing((FIX__chip_chain / "pnr_relu8.log").read_text())
    assert list(t.values()) == [{"fmax_mhz": 151.52, "target_mhz": 12.0, "ok": True}]           # the LAST line per clock
    late = cc.final_timing((FIX__chip_chain / "pnr_timing_fail.log").read_text())
    assert late["engine.clk"] == {"fmax_mhz": 11.2, "target_mhz": 12.0, "ok": False}
    assert cc.final_timing((FIX__chip_chain / "pnr_no_paths.log").read_text()) == {}


def test_judge():
    rep, t = report(), cc.final_timing((FIX__chip_chain / "pnr_relu8.log").read_text())
    assert cc.judge(rep, t, sim_pass())[0] == "pass"
    st, detail, facts = cc.judge(rep, cc.final_timing((FIX__chip_chain / "pnr_timing_fail.log").read_text()), sim_pass())
    assert st == "unverified" and "NOT met" in detail
    st, _, facts = cc.judge(rep, {}, sim_pass())
    assert st == "pass" and "register-to-register" in facts["not_checked"][0]
    assert cc.judge(rep, t, None)[0] == "unverified"
    assert cc.judge(rep, t, {"status": "fail", "reason": "x"})[0] == "fail"
    assert cc.judge({**rep, "status": "failed", "failure": {"cause": "pins"}}, t, sim_pass())[0] == "fail"
    assert cc.judge({**rep, "chip_repo_read_only": False}, t, sim_pass())[0] == "fail"
    assert cc.judge({"design": "chain_relu8", "status": "cleared"}, t, sim_pass())[0] == "fail"


# ------------------------------------------------------------------ stages with a fake Ubuntu
def cfg():
    return SimpleNamespace(runner="native", distro="Ubuntu", heartbeat_s=30, timeout_s=60, from_stage="rtl")


PREFLIGHT_OK = "\n".join(["FOUND yosys", "FOUND nextpnr-generic", "FOUND iverilog", "FOUND vvp", "FOUND make", "FOUND chip python",
                          "FOUND fasm+numpy", "FOUND make python3", "FOUND chip repo", "FOUND chip profile", "VERSION yosys Yosys 0.70+368 (git sha1 x)",
                          "VERSION nextpnr-generic \"nextpnr-generic\" -- (Version nextpnr-0.11.1-89-gabc)",
                          "VERSION iverilog Icarus Verilog version 14.0 (devel)", "PREFLIGHT DONE"])


class FakeUbuntu:
    """Answers the preflight, and for flow / sim writes what the real Ubuntu side would (from the fixtures)."""
    def __init__(self, op, flow_ok=True, sim_log=None, preflight=PREFLIGHT_OK):
        self.op, self.flow_ok, self.sim_log, self.preflight, self.calls = op, flow_ok, sim_log, preflight, []

    def __call__(self, cmd, timeout, hb, say):
        self.calls.append(cmd)
        stage = cmd[-1]
        if stage not in ("flow", "sim"):
            return {"started": True, "returncode": 0, "output": self.preflight, "seconds": 0.1, "timed_out": False}
        b = Path("chip_build") / f"chain_{self.op}"
        if stage == "flow" and self.flow_ok:
            b.mkdir(parents=True, exist_ok=True)
            (b / "flow_report.json").write_text((FIX__chip_chain / "flow_report_relu8.json").read_text())
            (b / "pnr.log").write_text((FIX__chip_chain / "pnr_relu8.log").read_text())
        if stage == "sim" and self.sim_log is not None:
            (Path("reports/chip_jobs") / self.op / "sim.log").write_text(self.sim_log)
        return {"started": True, "returncode": 0, "output": "", "seconds": 0.2, "timed_out": False}


@pytest.fixture
def work(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "hardware" / "rtl").mkdir(parents=True)
    (tmp_path / "hardware" / "rtl" / "relu8.v").write_text(reference("relu8"))
    return tmp_path


def chain(ubuntu, op="relu8", rtl=lambda: ("pass", "reference core")):
    return fc.run_chain(op, cc.build_chip_steps(op, cfg(), ubuntu, {}, rtl, say=lambda m: None), "rtl", say=lambda m: None)


@needs_yosys
def test_full_chain_passes_with_fake_ubuntu(work):
    u = FakeUbuntu("relu8", sim_log=(FIX__chip_chain / "relu8_sim.log").read_text())
    r = chain(u)
    assert r["verdict"] == "PASS", r["stages"]
    assert [c[-1] for c in u.calls][-2:] == ["flow", "sim"]
    job = Path("reports/chip_jobs/relu8")
    assert (job / "relu8_chip.v").is_file() and (job / "relu8_chip_tb.v").is_file()
    sh = (job / "run_chip_step.sh").read_text()
    assert "--name \"chain_relu8\" --top \"relu8_chip\"" in sh and "\r" not in sh
    assert json.loads((job / "chip_check.json").read_text())["status"] == "pass"


@needs_yosys
def test_stale_report_is_never_this_runs(work):
    chain(FakeUbuntu("relu8", sim_log=(FIX__chip_chain / "relu8_sim.log").read_text()))          # an earlier passing run
    removed = cc.clean_job__chip_chain("relu8", "rtl")
    assert any("status cleared" in x for x in removed) and "sim.log" in removed
    r = chain(FakeUbuntu("relu8", flow_ok=False, sim_log=(FIX__chip_chain / "relu8_sim.log").read_text()))   # this run's flow writes nothing
    rows = {x["stage"]: x for x in r["stages"]}
    assert r["verdict"] == "FAIL" and rows["flow"]["status"] == "fail" and "cleared" in rows["flow"]["detail"]
    assert rows["sim"]["status"] == "not_run"


@needs_yosys
def test_missing_tools_block(work):
    r = chain(FakeUbuntu("relu8", preflight=PREFLIGHT_OK.replace("FOUND chip python", "MISSING chip python (/home/u/.venv/bin/python)")))
    rows = {x["stage"]: x for x in r["stages"]}
    assert r["verdict"] == "NOT RUN" and rows["env"]["status"] == "blocked" and "chip python" in rows["env"]["detail"]


@needs_yosys
def test_wrong_netlist_fails(work):
    text = (FIX__chip_chain / "relu8_sim.log").read_text().replace("VEC 0 00000000", "VEC 0 00000001")
    r = chain(FakeUbuntu("relu8", sim_log=text))
    assert r["verdict"] == "FAIL" and {x["stage"]: x["status"] for x in r["stages"]}["sim"] == "fail"


def test_no_sim_log_fails(work):
    r = chain(FakeUbuntu("relu8"), rtl=lambda: ("pass", "x"))
    assert not r["verdict"].startswith("PASS")


# ------------------------------------------------------------------ the CLI
def test_plan_through_run_fab_chain(capsys):
    import x2c.commands.chip as run_fab_chain
    assert run_fab_chain.main_chain(["--op", "all", "--target", "chip", "--plan", "--runner", "native"]) == 0
    out = capsys.readouterr().out
    assert "skipping x2_acc_step" in out and "chip plan for requant_i32_i8" in out and "run_chip_step.sh flow" in out


def test_live_chain(tmp_path):
    tools = all(shutil.which(t) for t in ("yosys", "nextpnr-generic", "iverilog", "vvp", "make"))
    import importlib.util
    fasm = importlib.util.find_spec("fasm") is not None                     # uv sync --all-extras
    if not (tools and fasm) or sys.platform.startswith("win"):
        pytest.skip("live chip chain runs in Ubuntu: x2c chain --op relu8 --target chip --runner native")
    import x2c.commands.chip as run_fab_chain
    assert run_fab_chain.main_chain(["--op", "relu8", "--target", "chip", "--runner", "native"]) == 0


def test_preflight_finds_the_chip_repo_from_bm_chip_repo(tmp_path):
    """The chip repo may live outside the project folder ($BM_CHIP_REPO)."""
    import os
    import subprocess
    if sys.platform.startswith("win") or not shutil.which("bash"):
        pytest.skip("runs the preflight script with bash (Ubuntu)")
    project, chip = tmp_path / "project", tmp_path / "chip_repo"
    project.mkdir()
    (chip / "user_designs").mkdir(parents=True)
    (chip / "user_designs" / "makefile.include").write_text("# stub\n")
    script = tmp_path / "preflight.sh"
    script.write_text(cc.PREFLIGHT_SCRIPT__chip_chain, encoding="utf-8", newline="\n")

    def run(extra):
        env = {k: v for k, v in os.environ.items() if k != "BM_CHIP_REPO"}
        env.update(extra)
        return subprocess.run(["bash", str(script), str(project)], capture_output=True, text=True, env=env, timeout=120).stdout

    assert "MISSING chip repo" in run({})                       # neither $BM_CHIP_REPO nor <project>/sky130-reram-fpga
    assert "FOUND chip repo" in run({"BM_CHIP_REPO": str(chip)})


# ====================================================================================================
# test_chip_debug.py: A3 for the chain on the BM Labs chip (x2c chain --target chip, x2c agent a3 --target chip).
# ====================================================================================================
FIX__chip_debug = FIXTURES / "chip_debug"
ORDER = ["rtl", "prep", "env", "flow", "sim", "check"]
REAL = {"env_tools_missing": "chip_tools_missing", "flow_python_missing": "chip_python_module_missing",
        "sim_signed_multiplier": "chip_signed_multiplier", "sim_outputs_undefined": "chip_netlist_outputs_undefined"}


def recorded(case, root):
    """Lay a recorded case out as the chain does: reports/chip_jobs/<op>/, chip_build/chain_<op>/. Returns the chain result."""
    r = json.loads((FIX__chip_debug / case / "result.json").read_text())
    for src, dst in (("job", root / "reports" / "chip_jobs" / r["op"]), ("build", root / "chip_build" / f"chain_{r['op']}")):
        if (FIX__chip_debug / case / src).is_dir():
            shutil.copytree(FIX__chip_debug / case / src, dst)
        else:                                       # a run blocked early wrote nothing there (zip files keep no empty folders)
            dst.mkdir(parents=True)
    return r


def result(bad_stage, status, detail, op="relu8"):
    rows = []
    for s in ORDER:
        st = "pass" if ORDER.index(s) < ORDER.index(bad_stage) else status if s == bad_stage else "not_run"
        rows.append({"stage": s, "status": st, "detail": detail if s == bad_stage else "ok", "seconds": 1.0})
    return {"op": op, "verdict": "NOT RUN" if status == "blocked" else "FAIL", "stages": rows, "facts": {}}


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    return tmp_path


def rules(op, r):
    return cd.chip_rule_candidates(cd.collect_chip_evidence(op, r))


# ------------------------------------------------------------ real failures
@pytest.mark.parametrize("case,cause", sorted(REAL.items()))
def test_real_chip_failures_are_named(root, case, cause):
    r = recorded(case, root)
    assert rules(r["op"], r) == [cause]
    d = run_chain_debug_agent(MockChainDebugLLM(), r["op"], r, target="chip")
    assert d["final_cause"] == cause and d["final_cause_source"] == "llm_validated" and d["known_fix"] == cd.CHIP_CAUSES[cause]["fix"]


def test_the_multiplier_evidence(root):
    r = recorded("sim_signed_multiplier", root)
    ev = cd.collect_chip_evidence(r["op"], r)
    assert ev["sim_mismatches"] == 219 and ev["sim_vectors"] == 485 and ev["sim_undefined_outputs"] == 0
    assert ev["sim_wrong_all_have_a_negative_input"] is True and ev["netlist_macc_blocks"] == 4
    assert ev["sim_first_mismatches"][0].startswith("inputs={'acc': -")


def test_undefined_outputs_are_not_the_multiplier(root):
    r = recorded("sim_outputs_undefined", root)
    ev = cd.collect_chip_evidence(r["op"], r)
    assert ev["sim_undefined_outputs"] == ev["sim_mismatches"] == 500 and ev["netlist_macc_blocks"] == 0


# ------------------------------------------------------------ causes from the chain's own messages
@pytest.mark.parametrize("stage,status,detail,cause", [
    ("rtl", "fail", "Yosys vs NumPy: 3/256 vectors differ", "rtl_not_verified"),
    ("rtl", "blocked", "GROQ_API_KEY is not set in this window", "llm_key_missing"),
    ("rtl", "fail", "RuntimeError: Yosys not found: pip install yowasp-yosys (or install OSS CAD Suite)", "yosys_missing"),   # real run
    ("prep", "fail", "no verified core hardware/rtl/relu8.v (the rtl stage writes it)", "rtl_not_verified"),
    ("prep", "fail", "wrapper check function: 3/256 vectors differ from NumPy through the chip pins", "chip_wrapper_check_failed"),
    ("env", "blocked", "Ubuntu (WSL) did not answer within 180 s", "ubuntu_not_answering"),
    ("flow", "blocked", "wsl.exe could not start Ubuntu", "ubuntu_not_answering"),
    ("flow", "fail", "chip flow failed at pins: pin_budget_exceeded | log chip_build/chain_relu8/pins.log", "chip_pins_exceeded"),
    ("flow", "fail", "chip flow failed at pnr: over_capacity | ERROR: no BELs remaining", "chip_over_capacity"),
    ("flow", "fail", "chip flow failed at synth: syntax_error | ERROR: syntax error", "chip_synth_error"),
    ("flow", "fail", "chip flow failed at check: bitstream_audit_failed", "chip_bitstream_audit_failed"),
    ("flow", "fail", "the chip flow did not finish this run (report status started); see flow_console.log", "chip_flow_crashed"),
    ("flow", "fail", "timed out after 1200 s", "chip_flow_crashed"),
    ("flow", "fail", "chip flow failed at pnr: routing_failed | log chip_build/chain_relu8/pnr.log", "chip_flow_tool_error"),
    ("sim", "unverified", "the simulation did not finish (no DONE line)", "chip_sim_not_finished"),
    ("sim", "fail", "the netlist simulation wrote no log: iverilog failed", "chip_sim_not_finished"),
    ("check", "unverified", "flow ok | V0 audit 345/345 | netlist sim PASS | timing NOT met: 11.2 MHz < 12.0 MHz (nextpnr model)", "chip_timing_not_met"),
    ("check", "fail", "the chip repo changed during the flow", "chip_repo_modified"),
])
def test_causes_from_chain_messages(root, stage, status, detail, cause):
    r = result(stage, status, detail)
    if "failed at" in detail:                                               # the flow report names the cause, as chip_flow writes it
        b = root / "chip_build" / "chain_relu8"
        b.mkdir(parents=True)
        (b / "flow_report.json").write_text(json.dumps({"status": "failed", "failure": {"stage": detail.split()[4].rstrip(":"),
                                                                                       "cause": detail.split(": ")[1].split(" |")[0]}}))
    assert rules("relu8", r) == [cause]


def test_a_changed_multiplier_line_is_named(root):
    job = root / "reports" / "chip_jobs" / "relu8"
    job.mkdir(parents=True)
    (job / "flow_console.log").write_text("RuntimeError: the repo's MULTIPLIER_MAP_PATH line in user_designs/makefile.include changed; "
                                          "re-check hardware/rtl/MACC_8x8_20_map_signed.v against it before building\n")
    r = result("flow", "fail", "the chip flow did not finish this run (report status started); see flow_console.log")
    assert rules("relu8", r) == ["chip_multiplier_setting_changed"]


def test_defined_wrong_values_without_multipliers(root):
    job = root / "reports" / "chip_jobs" / "relu8"
    job.mkdir(parents=True)
    good = (FIX__chip_debug / "sim_outputs_undefined" / "job" / "sim.log").read_text()          # use the format of a real log, with relu8's vectors
    import x2c.verification.chain as cc
    import re
    v = cc.vectors_for("relu8")["x"]
    lines = [f"VEC {i} {(max(int(x), 0) ^ (1 if i == 7 else 0)) & 0xFF:08b}" for i, x in enumerate(v)]
    (job / "sim.log").write_text("\n".join(lines) + f"\nDONE {len(v)}\n")
    assert re.search(r"^DONE \d+", good, re.M)
    r = result("sim", "fail", "1/256 vectors differ from NumPy (0 undefined)")
    assert rules("relu8", r) == ["chip_netlist_differs"]


def test_yosys_missing_is_not_a_wrong_design_on_either_chain(root):
    real = "RuntimeError: Yosys not found: pip install yowasp-yosys (or install OSS CAD Suite)"
    demo = cd.rule_candidates(cd.collect_evidence("relu8", result("rtl", "fail", real), root / "reports" / "fab_jobs"))
    assert demo == ["yosys_missing"] and "NOT judged wrong" in cd.CAUSES__chain_debug["yosys_missing"]["suspect"]


def test_nothing_to_explain_and_unknown(root):
    ok = {"op": "relu8", "verdict": "PASS", "stages": [{"stage": s, "status": "pass", "detail": "ok"} for s in ORDER]}
    assert rules("relu8", ok) == [] and rules("relu8", None) == []
    assert rules("relu8", result("check", "fail", "something new")) == []


# ------------------------------------------------------------ causes and prompts
def test_every_chip_cause_has_text_and_a_basis():
    for cid, c in cd.CHIP_CAUSES.items():
        assert cid.startswith("chip_") and c["suspect"] and c["fix"] and c["seen"], cid
    assert set(cd.CHIP_CAUSES) <= cd.CAUSE_IDS__chain_debug and not set(cd.CHIP_CAUSES) & set(cd.CAUSES__chain_debug)
    assert all(cd.cause_info(k) for k in cd.chip_menu_ids()) and cd.cause_info("unknown") == {}


def test_prompts():
    assert all(f"- {k}:" in CHIP_PROMPT for k in cd.chip_menu_ids()) and "bitstream_not_loaded" not in CHIP_PROMPT
    assert not any(k in PROMPT for k in cd.CHIP_CAUSES) and "FABulous" in PROMPT                  # the demo prompt is unchanged


# ------------------------------------------------------------ code decides
class Says:
    def __init__(self, cause):
        self.cause = cause

    def start(self, goal, tool_schemas, system_prompt=None):
        self.prompt = system_prompt
        return Action("tool_calls", calls=[("chain_evidence", {"op": goal.split("op=")[1]})])

    def send_tool_results(self, results, force_final=False):
        self.seen = results[0][1]
        return Action("final", text=json.dumps({"cause_id": self.cause, "confidence": "high", "explanation": "x",
                                                "proposed_fix": "y", "next_check": "z"}) if self.cause else "I think it is the clock")


@pytest.mark.parametrize("claim,why", [("bitstream_not_loaded", "a demo-only cause"), ("chip_timing_not_met", "an unsupported chip cause"),
                                       ("made_up", "not a cause"), (None, "no JSON")])
def test_wrong_llm_answers_are_overruled(root, claim, why):
    r = recorded("sim_signed_multiplier", root)
    llm = Says(claim)
    d = run_chain_debug_agent(llm, r["op"], r, target="chip")
    assert d["final_cause"] == "chip_signed_multiplier" and d["final_cause_source"].startswith("rules_fallback"), why
    assert llm.prompt == CHIP_PROMPT and llm.seen["target"] == "chip"


def test_blind_mode_and_unknown(root):
    r = recorded("sim_signed_multiplier", root)
    llm = Says("chip_signed_multiplier")
    d = run_chain_debug_agent(llm, r["op"], r, target="chip", blind=True)
    assert "rule_based_candidates" not in llm.seen and d["final_cause_source"] == "llm_validated"
    d = run_chain_debug_agent(Says("unknown"), "relu8", result("check", "fail", "something new"), target="chip")
    assert d["final_cause"] == "unknown" and d["final_cause_source"] == "llm_unknown_confirmed_by_rules"


# ------------------------------------------------------------ CLI and the chain
def write_chip_report(results):
    cd.CHIP_REPORT.parent.mkdir(parents=True, exist_ok=True)
    cd.CHIP_REPORT.write_text(json.dumps({"target": "chip", "results": results}))


def test_cli_target_chip(root, capsys):
    with pytest.raises(SystemExit, match="--target chip"):
        cli.main_agent_a3(["--target", "chip"])
    r = recorded("sim_signed_multiplier", root)
    write_chip_report([{"op": "relu8", "verdict": "PASS", "stages": []}, r])
    assert cli.main_agent_a3(["--target", "chip"]) == 0
    out = capsys.readouterr().out
    assert "CHIP CHAIN DEBUG  op=requant_i32_i8  chain verdict FAIL  llm=mock" in out and "relu8" not in out
    assert "ROOT CAUSE: chip_signed_multiplier  [llm_validated]" in out and "basis: real run (your machine, 2026-11-13)" in out
    rep = json.loads(cli.CHIP_OUT.read_text())
    assert rep["target"] == "chip" and rep["diagnoses"][0]["final_cause"] == "chip_signed_multiplier"
    assert not cli.OUT.exists()                                                     # the demo report is not touched


def test_the_chain_names_chip_causes(root):
    r = recorded("flow_python_missing", root)
    lines = chain__chip_debug.diagnose(r["op"], r, "chip")
    assert lines[0].startswith("  likely cause [chip_python_module_missing]:") and "x2c agent a3" in lines[-1]
    assert r["diagnosis"] == {"rule_based_candidates": ["chip_python_module_missing"], "source": "rules (no LLM)"}
    assert chain__chip_debug.diagnose("relu8", {"op": "relu8", "verdict": "PASS", "stages": []}, "chip") == []


# ====================================================================================================
# test_chip_flow.py: Phase 3a: chip flow runner (build any design for classic_fabric_reram).
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__chip_flow = FIXTURES / "chip_flow"
PROFILE = ROOT / "config" / "chip_profile.json"


def text(name):
    return (FIX__chip_flow / name).read_text()


def profile_or_skip():
    if not PROFILE.is_file():
        pytest.skip("config/chip_profile.json missing (run x2c chip profile)")
    return json.loads(PROFILE.read_text())


# ---------------------------------------------------------------- parsers on real logs
def test_utilisation_parsed_from_real_nextpnr_log():
    u = cf.parse_utilisation(text("counter.pnr.log"))
    assert u["FABULOUS_LC"] == {"used": 9, "available": 2160}
    assert u["IOBUF"] == {"used": 11, "available": 36}
    assert u["RERAM_CIM_32x32"]["available"] == 2
    assert set(u) == {"FABULOUS_LC", "IOBUF", "RAM_32x4_2R_1W", "MACC_8x8_20", "RERAM_CIM_32x32", "GBUF", "SYS_RESET"}


def test_over_capacity_visible_in_utilisation():
    u = cf.parse_utilisation(text("macc_over.pnr.log"))
    assert u["MACC_8x8_20"] == {"used": 20, "available": 18}


def test_ports_and_pin_names_from_real_netlist():
    ports = cf.ports_from_netlist(json.loads(text("counter.netlist.json")), "counter")
    assert sum(w for _, _, w in ports) == 11
    bits = cf.port_bits(ports)
    assert len(bits) == 11 and len(set(bits)) == 11


def test_pin_plan_uses_all_36_sites_and_refuses_37():
    sites = [f"X0Y{i}/{ab}" for i in range(1, 19) for ab in "AB"]
    assert len(sites) == 36
    fits = cf.pin_plan([("a", "input", 35), ("clk", "input", 1)], sites)
    assert fits["fits"] and fits["needed"] == 36 and fits["assignment"]["clk"] == sites[-1]
    too_many = cf.pin_plan([("a", "input", 36), ("clk", "input", 1)], sites)
    assert not too_many["fits"] and too_many["assignment"] == {}


def test_pin_plan_against_real_profile():
    p = profile_or_skip()
    sites = p["io"]["iobuf_site_list"]
    assert len(sites) == 36 and len(set(sites)) == 36
    plan = cf.pin_plan([("count", "input", 14), ("k", "input", 3), ("clk", "input", 1), ("rst", "input", 1),
                        ("en", "input", 1), ("acc", "output", 22)], sites)
    assert plan["needed"] == 42 and not plan["fits"]


def test_write_pcf_roundtrip(tmp_path):
    cf.write_pcf(tmp_path / "d.pcf", {"clk": "X0Y1/A", "a[0]": "X0Y1/B"})
    assert (tmp_path / "d.pcf").read_text().splitlines()[1:] == ["set_io clk X0Y1/A", "set_io a[0] X0Y1/B"]


def test_expected_bitstream_size_matches_real_bitstream():
    # 21 columns x 20 frames x (4 + 20 rows x 32 bits / 8) + 24 = 35,304 bytes (the counter.bit size)
    assert cf.expected_bitstream_bytes(21, 20, 20, 32) == 35304


def test_frame_geometry_from_repo():
    from x2c.chip.flow import ChipRepo, ChipRepoError
    try:
        repo = ChipRepo()
    except ChipRepoError as e:
        pytest.skip(str(e))
    assert cf.frame_geometry(repo) == {"FrameBitsPerRow": 32, "MaxFramesPerCol": 20}


def test_constrained_pins_and_silent_unconstrained_pin():
    full = cf.constrained_pins(text("counter.pnr.log"))
    one_missing = cf.constrained_pins(text("counter_one_pin_missing.pnr.log"))
    assert len(full) == 11 and len(one_missing) == 10


# ---------------------------------------------------------------- failure classification (A3 input)
@pytest.mark.parametrize("stage,log,extra,cause", [
    ("synth", "bitslice_acc_bad.synth.log", None, "syntax_error"),
    ("synth", "missing_mod.synth.log", None, "unknown_module"),
    ("pnr", "macc_over.pnr.log", None, "over_capacity"),
    ("pins", "", None, "pin_budget_exceeded"),
    ("check", "", {"fasm_features": 0}, "empty_fasm"),
    ("check", "", {"unconstrained": ["c[3]"]}, "unconstrained_io"),
    ("check", "", {"audit": {"missing": 1}}, "bitstream_audit_failed"),
    ("bitstream", "python_missing.bitstream.log", None, "python_module_missing"),
])
def test_classify_real_failures(stage, log, extra, cause):
    tail = "\n".join(text(log).splitlines()[-25:]) if log else ""
    assert cf.classify(stage, tail, extra) == cause


def test_classify_never_guesses():
    assert cf.classify("pnr", "Info: something new happened", None) == "unknown"
    assert cf.classify("synth", "ERROR: brand new message", None) == "unknown"


def test_every_rule_has_recorded_evidence():
    causes = {"pin_budget_exceeded", "syntax_error", "unknown_module", "ff_type_unsupported", "over_capacity",
              "unconstrained_io", "routing_failed", "empty_fasm", "bitstream_size_mismatch",
              "bitstream_audit_failed", "python_module_missing"}
    assert set(cf.RULE_EVIDENCE) == causes


@pytest.mark.parametrize("name,status,cause", [
    ("counter", "ok", None), ("bitslice_acc_mux", "ok", None),
    ("bitslice_acc_parallel", "failed", "pin_budget_exceeded"), ("bitslice_acc_bad", "failed", "syntax_error"),
    ("missing_mod", "failed", "unknown_module"), ("macc_over", "failed", "over_capacity"),
])
def test_recorded_reports(name, status, cause):
    r = json.loads(text(f"{name}.flow_report.json"))
    assert r["status"] == status and (r["failure"] or {}).get("cause") == cause
    assert r["chip_repo_read_only"] is True
    if status == "ok":
        assert r["fasm_features"] > 0 and r["bitstream_bytes"] == r["bitstream_expected_bytes"] == 35304
        assert r["pins"]["needed"] == len(r["pins"]["assignment"])


# ---------------------------------------------------------------- live (Ubuntu)
def test_live_examples(tmp_path, capsys):
    if not all(shutil.which(t) for t in cf.TOOLS):
        pytest.skip("yosys/nextpnr not on PATH (expected on Windows; run x2c build --examples in Ubuntu)")
    profile_or_skip()
    import os
    import x2c.commands.chip as run_chip_flow
    # GitHub: 4 at once, and X2C_EXAMPLE_BUILDS keeps the results between runs (reused only for identical inputs)
    args = ["--examples", "--out", str(tmp_path), "--jobs", str(min(4, os.cpu_count() or 1)) if os.environ.get("CI") else "1"]
    if os.environ.get("X2C_EXAMPLE_BUILDS"):
        args += ["--reuse", os.environ["X2C_EXAMPLE_BUILDS"]]
    rc = run_chip_flow.main_build(args)
    table = capsys.readouterr().out
    log = Path(__file__).resolve().parents[1] / "reports/tests"
    if log.is_dir():                                            # the workflow's download: one line per design, with its time
        (log / "chip_examples.txt").write_text(table, encoding="utf-8")
    assert rc == 0, table


# ---- G102: a design is built again only when an input changed (no chip tools needed: run_flow is a stand-in) ----
@pytest.fixture
def example_builds(tmp_path, monkeypatch):
    """Two tiny designs and a stand-in for the chip repo and the flow; returns (run, built, world)."""
    import x2c.commands.chip as C
    rtl = {n: tmp_path / f"{n}.v" for n in ("one", "two")}
    for n, f in rtl.items():
        f.write_text(f"module {n}; endmodule\n")
    chip = tmp_path / "chip"
    chip.mkdir()
    (chip / "map.v").write_text("cells\n")
    built, world = [], {"tools": {"yosys": "1"}, "status": "ok"}

    def flow(name, files, top, profile, repo, out):
        built.append(name)
        return {"design": name, "status": world["status"], "failure": None, "stages": {}, "chip_repo_read_only": True}
    monkeypatch.setattr(C, "EXAMPLES", {n: (f, n, "ok", None) for n, f in rtl.items()})
    monkeypatch.setattr(C, "ChipRepo", lambda: SimpleNamespace(root=chip))
    monkeypatch.setattr(C, "tool_versions", lambda env=None: world["tools"])
    monkeypatch.setattr(C, "run_flow", flow)
    kept = tmp_path / "kept"

    def run(*more):
        built.clear()
        return C.main_build(["--examples", "--out", str(tmp_path / "out"), "--reuse", str(kept), *more]), sorted(built)
    return run, SimpleNamespace(rtl=rtl, chip=chip, kept=kept, world=world)


def test_identical_example_builds_are_reused_and_said_so(example_builds, capsys):
    run, w = example_builds
    assert run() == (0, ["one", "two"]) and run("--jobs", "4") == (0, [])
    out = capsys.readouterr().out
    assert out.count("REUSED: identical inputs, built ") == 2 and "(0 built, 2 reused)" in out


def test_any_changed_input_builds_again(example_builds):
    run, w = example_builds
    run()
    w.rtl["two"].write_text("module two; wire x; endmodule\n")
    assert run() == (0, ["two"])                                  # only the design whose RTL changed
    (w.chip / "map.v").write_text("other cells\n")
    assert run() == (0, ["one", "two"])                           # the chip repo's content
    w.world["tools"] = {"yosys": "2"}
    assert run() == (0, ["one", "two"])                           # a tool version
    (w.kept / "one.json").write_text("{ damaged")
    assert run() == (0, ["one"]) and run() == (0, [])             # a damaged record is never trusted


def test_an_unexpected_example_result_is_never_kept(example_builds, capsys):
    run, w = example_builds
    w.world["status"] = "failed"
    assert run() == (1, ["one", "two"]) and run() == (1, ["one", "two"]) and not w.kept.exists()
    assert "UNEXPECTED: wanted ok/None" in capsys.readouterr().out


def test_the_build_key_covers_the_makefile_s_environment(tmp_path, monkeypatch):
    f = tmp_path / "a.v"
    f.write_text("module a; endmodule\n")
    key = lambda env: cf.build_key([f], "a", {"io": 1}, "digest", {"yosys": "1"}, env)          # noqa: E731
    assert key({}) == key({"HOME": "/x"}) and key({}) != key({"CORNER": "slow"})
    assert key({}) != cf.build_key([f], "b", {"io": 1}, "digest", {"yosys": "1"}, {})
    assert key({}) != cf.build_key([f], "a", {"io": 2}, "digest", {"yosys": "1"}, {})


# ====================================================================================================
# test_chip_partition.py: Phase 3b: chip view of the partition (32 x 32 X2, 1-bit cells, 2 blocks) and its independent validation.
# ====================================================================================================
sys.path.insert(0, str(ROOT))


SPEC = ROOT / "config"


@pytest.fixture(scope="module")
def hw_file():
    hw = load_hardware()
    if not has_chip(hw):
        pytest.skip("hardware_config.json is the old 0.1 file: run x2c chip config")
    return hw


def with_cells(hw, bits, blocks=2):
    """blocks=2: the plan mechanics below are checked on the 2 X2 the fabric instantiates (small graphs, where 2
    blocks make the resident/streamed choice matter); the configured 512 is checked in test_x2.py (G87)."""
    h = copy.deepcopy(hw); h["x2"]["cell_bits"] = bits; h["x2"]["blocks"] = blocks
    return h


@pytest.fixture(scope="module", params=[4, 1], ids=["4bit_cells", "1bit_cells"])
def hw(request, hw_file):
    """Every chip test runs with the configured 4-bit cells AND the chip model's 1-bit cells."""
    return with_cells(hw_file, request.param)


# expected numbers on the synthetic graph for each cell size
EXP = {4: {"cpw": 4, "tiles": [1, 3, 2, 2], "total": 8, "resident": ["conv"], "conv_cols_tiles": 1, "low_use": ["dw"]},
       1: {"cpw": 16, "tiles": [4, 4, 8, 5], "total": 21, "resident": [], "conv_cols_tiles": 4, "low_use": []}}


def _m(name, op, inp, shape, K, C, R=1, S=1, groups=1, tile_width=16):
    patch = (C // groups) * R * S
    exp = -(-K // tile_width) * -(-patch // 64)                     # compiler view: 64-row geometry
    return IRNode(name, op, [inp], TensorType(shape), {"K": K, "C": C, "R": R, "S": S, "groups": groups,
                                                       "tile_width": tile_width, "compiler_expected_tiles": exp})


def graph():
    n = [IRNode("x", "input", [], TensorType((1, 3, 32, 32))),
         _m("conv", "conv2d", "x", (1, 8, 16, 16), K=8, C=3, R=3, S=3),
         IRNode("act0", "shape_preserving", ["conv"], TensorType((1, 8, 16, 16))),
         _m("dw", "depthwise_conv2d", "act0", (1, 8, 16, 16), K=8, C=8, R=3, S=3, groups=8),
         _m("pw", "pointwise_conv2d", "dw", (1, 16, 16, 16), K=16, C=8),
         IRNode("pool", "pool", ["pw"], TensorType((1, 16, 1, 1))),
         IRNode("flatten", "flatten", ["pool"], TensorType((1, 16))),
         _m("fc", "linear", "flatten", (1, 10), K=10, C=16),
         IRNode("out", "output", ["fc"], TensorType((1, 10)))]
    return IRGraph("synthetic_tiny_mbv2", n, {})


# ---------------------------------------------------------------- generated hardware config
def test_hardware_config_comes_from_the_chip_profile(hw_file):
    hw = hw_file
    prof = json.loads((SPEC / "chip_profile.json").read_text())
    assert (hw["x2"]["rows"], hw["x2"]["cols"], hw["x2"]["fabric_bels"]) == (prof["x2"]["rows"], prof["x2"]["cols"], prof["x2"]["count"]) == (32, 32, 2)
    assert hw["x2"]["blocks"] == 512 and "512" in hw["x2"]["basis"]["blocks"]        # G87: the hardware design's crossbars
    assert hw["x2"]["cell_bits"] == 4 and "DECISION" in hw["x2"]["basis"]["cell_bits"] and "1-bit" in hw["x2"]["basis"]["cell_bits"]
    assert hw["x2"]["input_bits"] == 8 and hw["x2"]["result_count_bits"] == 14
    assert hw["x2"]["timing_cycles"] == {"read": 160, "program": 360, "compute": 450}
    assert (hw["efpga"]["luts"], hw["efpga"]["macc_blocks"], hw["efpga"]["io_pins"]) == (2160, 18, 36)
    assert hw["compiler_v2"] == {**hw["compiler_v2"], "pe_rows": 64, "default_tile_cols": 32}
    assert "deep_gate/Crossbar_array.py" in hw["weights"]["basis"] and "cim32x32.sv" in hw["x2"]["basis"]["cell_bits"]


def test_hardware_config_is_current():
    import x2c.commands.chip as run_hardware_config
    assert run_hardware_config.main_config(["--check"]) == 0


def test_generator_can_model_the_chips_1bit_cells():
    import x2c.commands.chip as run_hardware_config
    prof = json.loads((SPEC / "chip_profile.json").read_text())
    one = run_hardware_config.build(prof, cell_bits=1)
    assert one["x2"]["cell_bits"] == 1 and "DECISION" not in one["x2"]["basis"]["cell_bits"]
    assert "16 cells per weight" in one["weights"]["basis"]


# ---------------------------------------------------------------- chip maths
def test_cells_per_weight(hw):
    # 4-bit cells: 2 signs x 2 banks (DeepGate) = 4.  1-bit cells: 2 signs x 8 bit planes = 16.
    assert xp.cells_per_weight(hw) == EXP[hw["x2"]["cell_bits"]]["cpw"]


def test_known_layer_tiles(hw):
    g = graph().by_name()
    # conv: 27 taps -> 1 row fold; 8 outputs x 16 cells = 128 columns -> 4 tiles
    # dw: 8 groups of 9 taps x 16 columns; block-diagonal 2 per tile (32 cols / 16) -> 4 tiles
    # pw: 8 taps; 16 x 16 = 256 columns -> 8 tiles.  fc: 16 taps; 10 x 16 = 160 columns -> 5 tiles
    # 4-bit: conv 32 cols -> 1; dw 3 groups per tile -> 3; pw 64 cols -> 2; fc 40 cols -> 2
    assert [xp.layer_tiles(g[k].attrs, hw) for k in ("conv", "dw", "pw", "fc")] == EXP[hw["x2"]["cell_bits"]]["tiles"]


def test_placements_are_valid_on_random_layers(hw):
    rnd = random.Random(13)
    for _ in range(400):
        groups = rnd.choice([1, 1, 2, 4, 8, 16, 32])
        a = {"K": groups * rnd.randint(1, 6), "C": groups * rnd.randint(1, 12), "R": rnd.choice([1, 3, 5]),
             "S": rnd.choice([1, 3]), "groups": groups}
        p = xp.place_groups(a, hw)
        assert xp.check_placement(a, hw, p) == [], a
        assert len(p) >= xp.area_lower_bound(a, hw)
        if groups == 1:                                               # ungrouped: exactly folds x chunks
            g, taps, outs = xp.layer_shape(a)
            assert len(p) == -(-taps // 32) * -(-(outs * xp.cells_per_weight(hw)) // 32)


@pytest.mark.parametrize("label,mutate,msg", [
    ("block shifted onto another", lambda p: p[0][1].__setitem__(3, 0), "share rows"),
    ("block dropped", lambda p: p[0].pop(), "not covered exactly once"),
    ("block outside array", lambda p: p[0][0].__setitem__(3, 30), "outside the 32 x 32"),
    ("garbage", lambda p: p.__setitem__(0, "x"), "not covered exactly once"),
])
def test_check_placement_catches_bad_placements(hw, label, mutate, msg):
    a = graph().by_name()["dw"].attrs                                 # 2 groups per tile, so tiles hold 2 blocks
    p = copy.deepcopy(xp.place_groups(a, hw)); mutate(p)
    errs = xp.check_placement(a, hw, p)
    assert any(msg in e for e in errs), (label, errs)


def test_resident_set_keeps_one_block_free_when_streaming():
    layers = {"a": {"tiles": 1, "program_upper": 10}, "b": {"tiles": 1, "program_upper": 30},
              "c": {"tiles": 3, "program_upper": 99}}
    assert xp.best_resident_set(layers, 2) == ["b"]              # 1 block resident, 1 free to stream into
    assert xp.best_resident_set({"a": layers["a"], "b": layers["b"]}, 2) == ["a", "b"]  # everything fits


# ---------------------------------------------------------------- plans
def test_baseline_plan_is_legal_and_has_both_views(hw):
    g = graph()
    plan = propose_partition_baseline(g, hw)
    assert validate_partition(g, plan, hw) == []
    assert plan["totals"]["x2_tiles"] == 4                            # compiler view (64 rows): 1+1+1+1
    c = plan["chip"]
    e = EXP[hw["x2"]["cell_bits"]]
    assert c["totals"]["tiles"] == e["total"] and c["resident"] == e["resident"]
    assert c["totals"]["resident_tiles"] + c["totals"]["streamed_tiles"] == e["total"]
    assert c["geometry"] == {"rows": 32, "cols": 32, "blocks": 2, "cells_per_weight": e["cpw"]}
    assert any("64-row" in f for f in c["findings"]) and any("reprogrammed every inference" in f for f in c["findings"])
    assert plan["hardware_profile"]["status"] == "chip_profile"


def test_cycle_estimates(hw):
    plan = propose_partition_baseline(graph(), hw)
    L = plan["chip"]["layers"]
    assert L["conv"]["mvms_per_tile"] == 256 and L["fc"]["mvms_per_tile"] == 1
    e = EXP[hw["x2"]["cell_bits"]]
    assert L["conv"]["compute_cycles"] == e["conv_cols_tiles"] * 256 * (32 + 450 + 32)
    assert L["conv"]["program_upper"] == 8 * 27 * e["cpw"] * 360      # every weight cell SET once


def test_cell_use_and_low_use_finding(hw):
    plan = propose_partition_baseline(graph(), hw)
    L, e = plan["chip"]["layers"], EXP[hw["x2"]["cell_bits"]]
    for k, v in L.items():
        assert v["cell_use"] == round(v["cells"] / (v["tiles"] * 32 * 32), 4) and 0 < v["cell_use"] <= 1
    # 4-bit: depthwise = 8 groups x 9 taps x 4 cells = 288 cells on 3 tiles (3072 cells) = 9%
    low = sorted(k for k, v in L.items() if v["cell_use"] < 0.25)
    assert low == e["low_use"]
    finding = [f for f in plan["chip"]["findings"] if "fill under 25%" in f]
    assert (finding != []) == bool(e["low_use"])
    if finding:
        assert "dw (9%)" in finding[0] and "take 3 of 8 X2 tiles" in finding[0]


def test_plan_from_targets_matches_baseline_and_accepts_a_resident_choice(hw):
    g = graph()
    base = propose_partition_baseline(g, hw)
    targets = {k: v["target"] for k, v in base["assignments"].items()}
    same = plan_from_targets(g, hw, targets)
    assert validate_partition(g, same, hw) == [] and same["chip"] == base["chip"]
    tiny = IRGraph("one_tile", [IRNode("x", "input", [], TensorType((1, 4))),
                                _m("fc", "linear", "x", (1, 2), K=2, C=4), IRNode("y", "output", ["fc"], TensorType((1, 2)))])
    p = propose_partition_baseline(tiny, hw)
    assert p["chip"]["resident"] == ["fc"] and p["chip"]["totals"]["program_cycles_per_inference_upper"] == 0
    assert validate_partition(tiny, p, hw) == []


@pytest.mark.parametrize("label,fn,msg", [
    ("wrong chip tiles", lambda p: p["chip"]["layers"]["pw"].update(tiles=1), "its placement has"),
    ("placement removed", lambda p: p["chip"]["layers"]["pw"].pop("placement"), "placement must be a list"),
    ("too many resident", lambda p: p["chip"].update(resident=["dw", "pw"], streamed=["conv", "fc"]), "only 1 are free"),
    ("resident not on X2", lambda p: p["chip"].update(resident=["pool"]), "resident layers not on X2"),
    ("streamed list wrong", lambda p: p["chip"].update(streamed=[]), "plan.chip.streamed"),
    ("program cycles hidden", lambda p: p["chip"]["totals"].update(program_cycles_per_inference_upper=0), "program_cycles_per_inference_upper"),
    ("compute cycles wrong", lambda p: p["chip"]["totals"].update(compute_cycles_lower=1), "compute_cycles_lower"),
    ("chip view removed", lambda p: p.pop("chip"), "plan.chip is missing"),
    ("resident not a list", lambda p: p["chip"].update(resident="all"), "must be a list"),
])
def test_validator_rejects_tampered_chip_views(hw, label, fn, msg):
    g = graph()
    plan = copy.deepcopy(propose_partition_baseline(g, hw)); fn(plan)
    errs = validate_partition(g, plan, hw)
    assert any(msg in e for e in errs), (label, errs)


def test_old_config_still_works_without_a_chip_view():
    old = {"version": "0.1-ASSUMED", "status": "ASSUMED", "x2": {"pe_rows": 64, "default_tile_cols": 32},  # the first,
           "efpga": {"luts": None, "flip_flops": None, "macc_blocks": None},                          # pre-chip config
           "activation_bytes": 1, "activation_bytes_basis": "assumed INT8 activations"}
    g = graph()
    plan = propose_partition_baseline(g, old)
    assert "chip" not in plan and validate_partition(g, plan, old) == [] and plan["totals"]["x2_tiles"] == 4


def test_mapping_agent_reports_the_chip_view(hw, tmp_path):
    from x2c.agents.mapping_agent import run_mapping_agent
    from x2c.agents.llm import Action

    class Scripted:
        def start(self, goal, schemas, system_prompt=None):
            return Action("tool_calls", calls=[("describe_graph", {})])

        def send_tool_results(self, results, force_final=False):
            name, res = results[0]
            if name == "describe_graph":
                assert res["hardware"]["x2"]["rows"] == 32 and "weights" in res["hardware"]
                return Action("tool_calls", calls=[("propose_assignment", {"targets": {n["name"]: n["allowed_targets"][0] for n in res["nodes"]}})])
            return Action("final", text="done")

    out = run_mapping_agent(Scripted(), graph(), hw, log_path=str(tmp_path / "l.jsonl"))
    assert out["final_source"] == "llm_validated" and out["matches_baseline"]
    assert out["chip"]["totals"]["tiles"] == EXP[hw["x2"]["cell_bits"]]["total"] and out["hardware_profile"]["status"] == "chip_profile"
    assert "NOT silicon" in out["evidence_level"]


# ====================================================================================================
# test_chip_profile.py: Phase 1: chip profile derived from the chip repo (sky130-reram-fpga).
# ====================================================================================================
sys.path.insert(0, str(ROOT))


BELS = """# BEL descriptions
#Tile_X0Y0
#Tile_X1Y0
#Tile_X0Y1
X0Y1,X0,Y1,A,IOBUF,A_CLK,A_IN,A_EN,A_OUT
X0Y1,X0,Y1,B,IOBUF,B_CLK,B_IN,B_EN,B_OUT
#Tile_X1Y1
X1Y1,X1,Y1,A,FABULOUS_LC,LA_I0
X1Y1,X1,Y1,B,FABULOUS_LC,LB_I0
X1Y1,X1,Y1,C
#Tile_X2Y1
X2Y1,X2,Y1,A,RERAM_CIM_32x32,CLK
"""

PRIM = """(* blackbox, keep *)
module RERAM_CIM_32x32 #(
    parameter [15:0] TARGET_SET1 = '0,
    parameter [ 1:0] TDC_DEAD_TIME = '0
)(
    (* clkbuf_sink *) input wire CLK,
    input  wire MODE0,
    input  wire MODE1,
    input  wire ROW_INDEX0,
    input  wire ROW_INDEX1,
    output wire RESULT_DATA0,
    output wire RESULT_DATA1,
    output wire RESULT_LAST // trailing comment
);
endmodule
"""


# ---------------------------------------------------------------- unit tests
def test_parse_bels_counts_sites_and_grid():
    b = fp.parse_bels(BELS)
    assert b["resources"] == {"FABULOUS_LC": 2, "IOBUF": 2, "RERAM_CIM_32x32": 1}
    assert b["sites"]["IOBUF"] == ["X0Y1/A", "X0Y1/B"]
    assert b["grid"] == {"columns": 3, "rows": 2}


def test_parse_bels_rejects_text_without_tiles():
    with pytest.raises(ValueError):
        fp.parse_bels("not a bel file\n")


def test_parse_bel_cfg_takes_first_matching_bel_only():
    text = ("BelBegin,X0Y0,A,OTHER,\nCFG,X\nBelEnd\n"
            "BelBegin,X1Y0,A,RERAM_CIM_32x32,\nCFG,P\nCFG,P[1]\nCFG,Q\nBelEnd\n"
            "BelBegin,X2Y0,A,RERAM_CIM_32x32,\nCFG,ZZ\nBelEnd\n")
    assert fp.parse_bel_cfg(text, "RERAM_CIM_32x32") == (3, {"P": 2, "Q": 1})


def test_parse_pcf_groups_by_heading():
    g = fp.parse_pcf("# All I/Os\nset_io all[0] X0Y1/A\n\n# Tests\nset_io clk1 X0Y1/A\n")
    assert g["All I/Os"] == {"all[0]": "X0Y1/A"}
    assert g["Tests"] == {"clk1": "X0Y1/A"}


def test_primitive_ports_params_and_buses():
    ports, params = fp.parse_primitive(PRIM, "RERAM_CIM_32x32")
    assert params == {"TARGET_SET1": 16, "TDC_DEAD_TIME": 2}
    buses, single = fp.group_buses(ports)
    assert buses["MODE"] == {"direction": "input", "width": 2}
    assert buses["ROW_INDEX"]["width"] == 2
    assert buses["RESULT_DATA"] == {"direction": "output", "width": 2}
    assert single == {"CLK": "input", "RESULT_LAST": "output"}


def test_group_buses_rejects_missing_bit():
    with pytest.raises(ValueError):
        fp.group_buses([("input", "PWM_DATA0"), ("input", "PWM_DATA2")])


def test_behavioral_parse():
    text = ("module sky130_bmlabs_reram__cim32x32 #(\n  parameter integer READ_DELAY = 160,\n"
            "  parameter logic [13:0] INITIAL_CELL_LEVEL = 14'h0E23\n)(\n"
            "  // Result stream.  Data format is {mode[1:0], column[4:0], count[13:0]}.\n"
            "  localparam logic [1:0] MODE_READ = 2'b01;\n  localparam logic [1:0] MODE_SET = 2'b11;\n")
    b = fp.parse_behavioral(text)
    assert b["parameters"] == {"READ_DELAY": 160, "INITIAL_CELL_LEVEL": 0x0E23}
    assert b["modes"] == {"READ": 1, "SET": 3}
    assert [f["width"] for f in b["result_format_msb_first"]] == [2, 5, 14]


def test_lf_hash_ignores_windows_line_endings():
    assert lf_sha256(b"a\r\nb\r\n") == lf_sha256(b"a\nb\n")
    assert lf_sha256(b"a\nb\n") != lf_sha256(b"a\nc\n")


def test_locate_repo_rejects_wrong_folder(tmp_path):
    with pytest.raises(ChipRepoError):
        locate_repo(tmp_path)


# ---------------------------------------------------------------- real chip repo
def _repo_or_skip():
    try:
        repo = ChipRepo()
    except ChipRepoError as e:
        pytest.skip(str(e))
    missing = [r for r in INPUT_FILES.values() if not (repo.root / r).is_file()]
    if missing:
        pytest.skip(f"chip repo incomplete (submodules?): {missing}")
    return repo


@pytest.fixture(scope="module")
def real():
    repo = _repo_or_skip()
    before = repo.tree_fingerprint()
    profile = fp.build_chip_profile(repo)
    after = repo.tree_fingerprint()
    return repo, profile, before, after


def test_real_profile_numbers(real):
    _, p, _, _ = real
    assert p["fabric"]["grid"] == {"columns": 21, "rows": 20}
    assert p["fabric"]["resources"] == {"FABULOUS_LC": 2160, "GBUF": 4, "IOBUF": 36, "MACC_8x8_20": 18,
                                        "RAM_32x4_2R_1W": 36, "RERAM_CIM_32x32": 2, "SYS_RESET": 1,
                                        "WARMBOOT": 1}       # chip 7afd1c3 added the WARMBOOT primitive
    x2 = p["x2"]
    assert (x2["count"], x2["rows"], x2["cols"]) == (2, 32, 32)
    assert x2["sites"] == ["X20Y6/A", "X20Y14/A"]
    assert (x2["pwm_bits"], x2["result_bits"], x2["config_bits_per_block"]) == (8, 21, 93)
    assert [f["width"] for f in x2["behavioral_model"]["result_format_msb_first"]] == [2, 5, 14]
    assert x2["behavioral_model"]["modes"] == {"RESET": 0, "READ": 1, "COMPUTE": 2, "SET": 3}
    assert p["io"]["general_pins"] == [f"all[{i}]" for i in range(36)]   # chip 7afd1c3: every IOBUF site has an example pin


def test_real_run_leaves_repo_untouched(real):
    _, _, before, after = real
    assert before == after


def test_real_profile_is_deterministic(real):
    repo, p, _, _ = real
    assert json.dumps(fp.build_chip_profile(repo)) == json.dumps(p)


def test_self_check_catches_inconsistent_repo(real, tmp_path):
    """Copy only the input files, break the X2 config field list, expect a loud failure."""
    repo, _, _, _ = real
    for rel in INPUT_FILES.values():
        dst = tmp_path / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(repo.root / rel, dst)
    (tmp_path / "user_designs" / "makefile.include").write_text("# stub\n")
    bels_v2 = tmp_path / INPUT_FILES["bels_v2"]
    bels_v2.write_bytes(bels_v2.read_bytes().replace(b"CFG,TDC_DEAD_TIME[1]", b"", 1))
    with pytest.raises(ValueError, match="config"):
        fp.build_chip_profile(ChipRepo(tmp_path))


# ====================================================================================================
# test_chip_program.py: The chip program (compiler/program.py, x2c package): the exact bytes a host sends to the X2 engine.
# ====================================================================================================
@pytest.fixture(scope="module")
def hw1():
    hw = copy.deepcopy(load_hardware())
    hw["x2"]["cell_bits"] = 1
    return hw


def layer(hw, a, positions, seed):
    rng = np.random.default_rng(seed)
    W = rng.integers(-128, 128, (a["K"], a["C"] // a["groups"], a["R"], a["S"]))
    pkg = xp.pack_layer("t", a, W, hw)
    g, taps, _ = xp.layer_shape(a)
    return pkg, W, rng.integers(0, 256, (positions, g, taps))


SHAPES = [{"K": 4, "C": 8, "R": 3, "S": 3, "groups": 1},          # row folds over 6 tiles
          {"K": 8, "C": 8, "R": 3, "S": 3, "groups": 8},          # depthwise
          {"K": 10, "C": 40, "R": 1, "S": 1, "groups": 1},        # pointwise, 2 accumulators per tile
          {"K": 8, "C": 8, "R": 3, "S": 1, "groups": 2}]          # 2 groups of 4 outputs each


def test_command_word_round_trip():
    for args in [(0, 0, 0, 0, False, False), (3, 31, 31, 255, True, True), (2, 5, 17, 128, True, False)]:
        assert cp.decode_word(cp.cmd_word(*args)) == args
    with pytest.raises(ValueError):
        cp.cmd_word(2, 32, 0, 0)
    ops = [cp.op_cmd(1, 1, cp.cmd_word(2, 3, 4, 5, True)), cp.op_clear(1), cp.op_read(0, 7), cp.op_end()]
    assert cp.from_bytes(cp.to_bytes(ops)) == ops
    assert [cp.decode_op(v)["op"] for v in ops] == ["CMD", "CLEAR", "READ", "END"]
    assert cp.decode_op(ops[0])["block"] == 1 and cp.decode_op(ops[0])["slice"] == 1
    assert cp.to_bytes([cp.op_end()]) == b"\x00\x00\x00\xf0"                       # little-endian, END = 0xF


@pytest.mark.parametrize("a", SHAPES)
def test_the_bytes_compute_the_layer_exactly(hw1, a):
    pkg, W, X = layer(hw1, a, 5, 3)
    prog = cp.layer_program(pkg, X)
    got = cp.execute(cp.from_bytes(cp.to_bytes(prog.ops)), hw1, X2Config(tdc_time_out=63))
    assert got == cp.expected(pkg, X, prog)
    assert np.array_equal(cp.rebuild(pkg, X, prog, got), xp.reference(W, X, a))
    assert prog.ops[-1] == cp.op_end() and prog.counts["reads"] == len(prog.reads)
    assert prog.tile_blocks == [ti % hw1["x2"]["blocks"] for ti in range(pkg.tiles)]   # tile i on crossbar i % crossbars
    two = cp.layer_program(pkg, X, blocks=2)                                     # the built engine: both X2 blocks
    assert set(two.tile_blocks) == ({0, 1} if pkg.tiles > 1 else {0}) and two.counts["selects"] == 0


def test_each_block_keeps_its_own_order(hw1):
    """The merge only interleaves the two blocks: per block, the ops are exactly the single-queue order."""
    pkg, _, X = layer(hw1, SHAPES[0], 3, 4)
    prog = cp.layer_program(pkg, X, blocks=2)                                    # the built engine's two blocks
    q, _, _ = cp._queues(pkg, X, lambda ti: ti % 2)
    for b in (0, 1):
        mine = [v for v in prog.ops[:-1] if (v >> 27) & 1 == b]
        assert mine == [op for op, _ in q[b]]


def test_a_wrong_byte_is_caught(hw1):
    pkg, _, X = layer(hw1, SHAPES[2], 3, 5)
    prog = cp.layer_program(pkg, X)
    exp = cp.expected(pkg, X, prog)
    i = next(i for i, v in enumerate(prog.ops) if cp.decode_op(v)["op"] == "CMD"
             and cp.decode_word(cp.decode_op(v)["word"])[0] == xp.MODE_COMPUTE)
    bad = list(prog.ops)
    bad[i] ^= 1 << 12                                                               # one pwm bit of one beat
    assert cp.execute(bad, hw1, X2Config(tdc_time_out=63)) != exp


def test_four_bit_cells_have_no_byte_program():
    pkg, _, X = layer(load_hardware(), SHAPES[2], 2, 6)
    with pytest.raises(ValueError, match="not a chip command"):
        cp.layer_program(pkg, X)


def test_the_engine_x2_settings_are_its_verilog_defaults():
    from x2c.commands.deploy import engine_x2_config
    c = engine_x2_config()
    assert (c.target_set1, c.target_reset2, c.tdc_time_out, c.tdc_dead_time) == (0x6472, 0x462B, 63, 2)


def test_package_writes_a_manifest_and_one_file_per_layer(tmp_path, hw1):
    import x2c.commands.deploy as P
    from x2c.compiler import int8_net as N
    w = np.stack([np.eye(5, dtype=np.int64), np.ones((5, 5), dtype=np.int64)])
    net = N.build_mnist("tiny", w[0], w[1], H=6, W=6)
    x = np.random.default_rng(1).integers(0, 2, size=net.input_shape)
    m = P.package(net, x, N.golden(net, x), tmp_path, say=lambda s: None)
    assert m["ok"] and len(m["layers"]) == 1
    row = m["layers"][0]
    assert (tmp_path / row["file"]).stat().st_size == row["counts"]["bytes"]
    chk = np.load(tmp_path / "check.npz")
    assert len(chk["edge__expected_reads"]) == row["counts"]["reads"]
    assert (tmp_path / "manifest.json").is_file()


def test_rtl_replay_of_one_layer(tmp_path, hw1):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("Icarus not on PATH (Ubuntu terminal)")
    import x2c.commands.deploy as P
    try:
        rp = P.Replay(tmp_path, P.engine_x2_config())
    except (SystemExit, FileNotFoundError) as e:
        pytest.skip(f"chip repo / Icarus: {e}")
    pkg, _, X = layer(hw1, SHAPES[2], 2, 7)
    prog = cp.layer_program(pkg, X, blocks=cp.BUILT_ENGINE_BLOCKS)         # the replayed engine has 2 crossbars; 512 needs SELECT
    vals, cycles, bad = rp.run("t", prog.ops)
    assert bad is None and cycles and vals == cp.expected(pkg, X, prog)
    early = rp.run("t", prog.ops, max_cycles=cycles // 2)                  # G102: a limit in chip clocks, not in seconds
    assert early[1] is None and early[2].startswith("NOANSWER") and len(early[0]) < len(vals)
    assert rp.run("t", prog.ops, max_cycles=2 * cycles) == (vals, cycles, None)


# ---------------------------------------------------------------- exact bit layout and limits (mutation testing)
def test_each_field_sits_at_its_documented_bits():
    assert [cp.cmd_word(1, 0, 0, 0), cp.cmd_word(0, 1, 0, 0), cp.cmd_word(0, 0, 1, 0), cp.cmd_word(0, 0, 0, 1),
            cp.cmd_word(0, 0, 0, 0, last=True), cp.cmd_word(0, 0, 0, 0, all_cols=True)] == \
        [1, 1 << 2, 1 << 7, 1 << 12, 1 << 20, 1 << 21]
    assert cp.cmd_word(3, 31, 31, 255, True, True) == (1 << 22) - 1
    assert cp.op_cmd(1, 0, 0) == 0x18000000 and cp.op_cmd(0, 1, 5) == 0x14000005 and cp.op_cmd(3, 2, 0) == 0x18000000
    assert cp.op_clear(1) == 0x28000000 and cp.op_clear(2) == 0x20000000
    assert cp.op_read(1, 7) == 0x3F000000 and cp.op_read(0, 0) == 0x30000000
    assert cp.op_end() == 0xF0000000
    assert cp.decode_op(0x3D000000) == {"op": "READ", "bank": 1, "acc": 5}
    assert cp.decode_op(0x28000000) == {"op": "CLEAR", "bank": 1}
    assert cp.decode_op(0x14000005) == {"op": "CMD", "block": 0, "slice": 1, "word": 5}
    assert cp.decode_word(0x3FFFFF) == (3, 31, 31, 255, True, True)


@pytest.mark.parametrize("bad", [(4, 0, 0, 0), (-1, 0, 0, 0), (0, 32, 0, 0), (0, -1, 0, 0), (0, 0, 32, 0),
                                 (0, 0, -1, 0), (0, 0, 0, 256), (0, 0, 0, -1)])
def test_command_fields_out_of_range_are_refused(bad):
    with pytest.raises(ValueError, match="out of range"):
        cp.cmd_word(*bad)


def test_the_limits_themselves_are_allowed_and_accumulators_are_0_to_7():
    assert cp.cmd_word(3, 0, 0, 0) == 3 and cp.cmd_word(0, 31, 0, 0) == 31 << 2
    assert cp.cmd_word(0, 0, 31, 0) == 31 << 7 and cp.cmd_word(0, 0, 0, 255) == 255 << 12
    for acc in (-1, 8):
        with pytest.raises(ValueError, match="accumulator"):
            cp.op_read(0, acc)


def test_bad_programs_are_refused():
    with pytest.raises(ValueError, match="unknown op 0x50000000"):
        cp.decode_op(0x50000000)
    with pytest.raises(ValueError, match="whole number"):
        cp.from_bytes(b"\x00\x00\x00\xf0\x00")
    assert cp.to_hex([1, 0xF0000000]) == "00000001\nf0000000\n"


class _FakeX2:
    """An X2 block that answers a COMPUTE word with count = pwm in the addressed column (and a READ with nothing):
    lets the test drive the engine's accumulation rule with chosen counts."""
    def __init__(self, cfg, rows, cols):
        pass

    def command(self, mode, row, col, pwm, last=False, all_cols=False):
        from types import SimpleNamespace as NS
        from x2c.chip.x2 import MODE_COMPUTE
        return [NS(mode=mode, col=col, count=pwm * (1 << row))] if last or mode != MODE_COMPUTE else None


def _engine_rule(hw, words):
    """The engine's accumulation (x2_engine2.v), written out: column c of a block = weight c // cpw, slot c % cpw;
    the lower half of the slots add, the upper half subtract, slot s weighs 2^((s % half) * cell_bits), input slice 1
    is shifted by SPLIT; reads are int32 (two's complement wrap)."""
    from x2c.chip.x2 import MODE_COMPUTE
    cb, cpw = hw["x2"]["cell_bits"], xp.cells_per_weight(hw)
    acc, out = {0: {}, 1: {}}, []
    for kind, b, *rest in words:
        if kind == "cmd":
            sl, (mode, row, col, pwm) = rest
            if mode != MODE_COMPUTE:
                continue
            slot, w = col % cpw, col // cpw
            v = pwm * (1 << row) * 2 ** ((slot % (cpw // 2)) * cb + sl * cp.ENGINE_SPLIT[cb])
            acc[b][w] = acc[b].get(w, 0) + (-v if slot >= cpw // 2 else v)
        elif kind == "clear":
            acc[b] = {}
        else:
            v = acc[b].get(rest[0], 0) % (1 << 32)
            out.append(v - (1 << 32) if v >= 1 << 31 else v)
    return out


def test_execute_follows_the_engine_rule_slot_by_slot(hw1, monkeypatch):
    import x2c.chip.x2 as x2_golden
    from x2c.chip.x2 import MODE_COMPUTE
    monkeypatch.setattr(x2_golden, "X2Golden", _FakeX2)
    cpw = xp.cells_per_weight(hw1)
    other = (MODE_COMPUTE + 1) % 4
    steps = []
    for b in (0, 1):
        steps.append(("clear", b))
        for col in range(min(32, 2 * cpw)):
            for sl in (0, 1):
                steps.append(("cmd", b, sl, (MODE_COMPUTE, col % 3, col, 1 + col + 7 * sl)))
        steps.append(("cmd", b, 0, (other, 0, 0, 200)))                    # not a compute: adds nothing
        steps += [("read", b, k) for k in range(2)]
    steps += [("read", 0, 0), ("clear", 0), ("read", 0, 0), ("read", 1, 1)]
    ops = []
    for s in steps:
        if s[0] == "cmd":
            m, r, c, p = s[3]
            ops.append(cp.op_cmd(s[1], s[2], cp.cmd_word(m, r, c, p, last=True)))
        else:
            ops.append(cp.op_clear(s[1]) if s[0] == "clear" else cp.op_read(s[1], s[2]))
    ops += [cp.op_end(), cp.op_read(0, 0)]                                     # nothing after END runs
    assert cp.execute(ops, hw1, X2Config(tdc_time_out=63)) == _engine_rule(hw1, steps)


def test_reads_wrap_like_an_int32(hw1, monkeypatch):
    import x2c.chip.x2 as x2_golden
    from x2c.chip.x2 import MODE_COMPUTE
    monkeypatch.setattr(x2_golden, "X2Golden", _FakeX2)
    half = xp.cells_per_weight(hw1) // 2
    # count 255 * 2^9 in the top positive slot, input slice 1: 255 * 2^(9 + half - 1 + 8), between 2^31 and 2^32
    raw = 255 * 2 ** (9 + half - 1 + cp.ENGINE_SPLIT[1])
    pos = cp.op_cmd(0, 1, cp.cmd_word(MODE_COMPUTE, 9, half - 1, 255, last=True))
    neg = cp.op_cmd(1, 1, cp.cmd_word(MODE_COMPUTE, 9, 2 * half - 1, 255, last=True))         # the subtracting slot
    got = cp.execute([pos, cp.op_read(0, 0), neg, cp.op_read(1, 0), cp.op_end()], hw1, X2Config(tdc_time_out=63))
    wrap = (raw + (1 << 31)) % (1 << 32) - (1 << 31)
    assert (1 << 31) < raw < (1 << 32) and wrap == raw - (1 << 32) and got == [wrap, -wrap]


@pytest.mark.parametrize("a", SHAPES)
def test_read_map_places_every_read_like_rebuild(hw1, a):
    pkg, _, X = layer(hw1, a, 4, 8)
    prog = cp.layer_program(pkg, X)
    values = list(np.random.default_rng(1).integers(-1000, 1000, len(prog.reads)))
    g, _, outs = xp.layer_shape(a)
    y = np.zeros((4, g * outs), dtype=np.int64)
    m = cp.read_map(pkg, prog)
    assert len(m) == len(prog.reads)
    for where, v in zip(m, values):
        if where is not None:
            y[where[0], where[1]] += v
    assert np.array_equal(y, cp.rebuild(pkg, X, prog, values))
    assert all(w is None or (0 <= w[1] < g * outs and w[0] == r[1]) for w, r in zip(m, prog.reads))
    used = {w[1] for w in m if w is not None}
    assert used == set(range(g * outs))                                       # every output channel gets reads


def test_counts_add_up(hw1):
    pkg, _, X = layer(hw1, SHAPES[2], 3, 9)
    prog = cp.layer_program(pkg, X)
    c = prog.counts
    kinds = [cp.decode_op(v)["op"] for v in prog.ops]
    assert c["ops"] == len(prog.ops) and c["bytes"] == 4 * len(prog.ops)
    assert c["clears"] == kinds.count("CLEAR") == pkg.tiles * 3 and c["reads"] == kinds.count("READ")
    assert c["program_commands"] + c["compute_beats"] == kinds.count("CMD") and c["mvms"] <= c["compute_beats"]
    nacc = hw1["x2"]["cols"] // xp.cells_per_weight(hw1)
    assert c["reads"] == pkg.tiles * 3 * nacc and c["estimated_cycles"] > 0


def test_wrong_input_slices_are_refused(hw1):
    pkg, _, X = layer(hw1, SHAPES[2], 2, 6)
    pkg.input_split_bits = 4
    with pytest.raises(ValueError, match="the engine shifts by 8"):
        cp.layer_program(pkg, X)


def test_accumulators_start_at_zero_and_only_real_ones_can_be_read(hw1):
    nacc = hw1["x2"]["cols"] // xp.cells_per_weight(hw1)
    assert cp.execute([cp.op_read(0, 0), cp.op_read(1, nacc - 1), cp.op_end()], hw1, X2Config(tdc_time_out=63)) == [0, 0]
    with pytest.raises(IndexError):
        cp.execute([cp.op_read(0, nacc)], hw1, X2Config(tdc_time_out=63))


def test_programming_is_sent_on_slice_0_and_one_slice_of_beats_per_position(hw1):
    pkg, _, X = layer(hw1, SHAPES[0], 3, 10)
    prog = cp.layer_program(pkg, X)
    q, _, _ = cp._queues(pkg, X, lambda ti: ti % 2)
    for b in (0, 1):
        for op, kind in q[b]:
            if kind == "program":
                assert cp.decode_op(op)["slice"] == 0
    assert pkg.input_split_bits == 8                                    # 1-bit cells: the whole byte in one slice
    beats = sum(len(xp.compute_beats(pkg, ti, X[p], 0)) for ti in range(pkg.tiles) for p in range(3))
    assert prog.counts["compute_beats"] == beats
    assert all(cp.decode_op(v)["slice"] == 0 for v in prog.ops if cp.decode_op(v)["op"] == "CMD")


# ====================================================================================================
# test_chip_repo_x2.py: $BM_X2_REPO: the X2 behavioral model can come from a separate X2 repo; every reader follows it.
# ====================================================================================================
@pytest.fixture
def repo():
    try:
        return cr.ChipRepo()
    except cr.ChipRepoError:
        pytest.skip("sky130-reram-fpga not cloned here")


def test_default_is_the_chip_repo_copy(repo, monkeypatch):
    monkeypatch.delenv(cr.X2_ENV_VAR, raising=False)
    p = repo.path(cr.INPUT_FILES["x2_behavioral"])
    assert p == (repo.root / cr.INPUT_FILES["x2_behavioral"]).resolve()
    assert cr.x2_model_label() == cr.INPUT_FILES["x2_behavioral"]


def test_file_or_repo_override(repo, monkeypatch, tmp_path):
    f = tmp_path / "x2repo" / cr.X2_MODEL_IN_IP
    f.parent.mkdir(parents=True)
    f.write_text("module sky130_bmlabs_reram__cim32x32(); endmodule\n")
    for value in (str(f), str(tmp_path / "x2repo")):
        monkeypatch.setenv(cr.X2_ENV_VAR, value)
        assert repo.path(cr.INPUT_FILES["x2_behavioral"]) == f.resolve()
        assert repo.read_text(cr.INPUT_FILES["x2_behavioral"]).startswith("module")
        assert cr.x2_model_label().startswith("$BM_X2_REPO")
    assert repo.path(cr.INPUT_FILES["x2_primitive"]).is_relative_to(repo.root)       # other files still from the chip repo


def test_bad_override_is_an_error(repo, monkeypatch, tmp_path):
    monkeypatch.setenv(cr.X2_ENV_VAR, str(tmp_path))
    with pytest.raises(cr.ChipRepoError, match="BM_X2_REPO"):
        repo.path(cr.INPUT_FILES["x2_behavioral"])


# ====================================================================================================
# test_chip_tools.py: A4 on the BM Labs chip: verification/agent_tools.py and the three tools registered in verification/agent_tools.py.
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__chip_tools = FIXTURES / "chip_tools"


def tree(tmp_path, fmax_line=None):
    """A project tree holding the recorded reports where the chip tools look for them."""
    (tmp_path / "reports").mkdir()
    shutil.copy(FIX__chip_tools / "chain.json", tmp_path / "reports" / "chip_chain_report.json")
    for rel, src in (("chip_build/x2_engine2_sim/report.json", "engine2_report.json"),
                     ("chip_build/x2_layer_e2e/report.json", "layers_report.json"),
                     ("chip_build/x2_engine2/flow_report.json", "flow_report_x2_engine2.json")):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(FIX__chip_tools / src, tmp_path / rel)
    pnr = (FIX__chip_tools / "pnr_x2_engine2.log").read_text()
    (tmp_path / "chip_build/x2_engine2/pnr.log").write_text(pnr if fmax_line is None else fmax_line)
    return tmp_path


def test_status_from_recorded_reports(tmp_path):
    s = ct.chip_status__chip_tools(tree(tmp_path))
    assert s["project_clock_mhz"] == 14.0 and "NOT silicon" in s["evidence_level"]
    assert s["chain"]["all_pass"] and set(s["chain"]["verdicts"]) == {"relu8", "add8_sat", "requant_i32_i8"}
    d = s["designs"]["x2_engine2"]
    assert d["status"] == "ok" and d["x2_blocks"] == 2 and d["pins"] == 35 and d["meets_project_clock"] is True
    assert d["v0_audit"].split("/")[0] == d["v0_audit"].split("/")[1]
    assert s["designs"]["x2_engine2_4bit"] == {"status": "not run", "how": "x2c build --example x2_engine2_4bit   (Ubuntu terminal)"}
    e = s["two_block_engine"]
    assert e["all_pass"] and set(e["latency_cut_percent"]) == {"conv", "dw", "pw", "fc"} and e["max_model_error_percent"] < 0.1
    L = s["layers_simulated"]
    assert L["all_exact"] and L["layers"] == L["4bit_exact"] == L["1bit_simulated"] == 4 and L["latency_cut_percent_range"][0] > 40
    assert s["layers_4bit_python"]["status"] == "not run"
    assert "cell_compute_4bit" in s["x2_facts_missing"] and s["x2_facts"]["cell_bits"] == {"value": 4, "status": "decision"}


def test_nothing_run_yet(tmp_path):
    s = ct.chip_status__chip_tools(tmp_path)
    assert s["chain"]["status"] == "not run" and "--target chip" in s["chain"]["how"]
    assert all(v["status"] == "not run" for v in s["designs"].values())
    assert s["two_block_engine"]["how"].startswith("x2c sim engine2")


def test_fmax_is_judged_against_the_project_clock(tmp_path):
    slow = "Info: Max frequency for clock 'clk': 13.90 MHz (PASS at 12.00 MHz)\n"         # nextpnr says PASS at its 12 MHz
    d = ct.chip_status__chip_tools(tree(tmp_path, slow))["designs"]["x2_engine2"]
    assert d["fmax_mhz"] == 13.9 and d["meets_project_clock"] is False


def test_bad_layer_positions():
    with pytest.raises(ValueError):
        ct.run_chip_layers__chip_tools(positions=0)


# ---------------------------------------------------------------- registered tools and the agent (project machine)
def test_tools_are_registered_and_guarded():
    pytest.importorskip("BMsemi_Model")       # the adapter loads without it now; these tests use the simulator
    import x2c.verification.agent_tools as tools
    assert {"chip_status", "chip_schedule", "run_chip_layers"} <= set(tools.TOOLS)
    assert {s["name"] for s in tools.TOOL_SCHEMAS} == set(tools.TOOLS)
    assert "positions must be between 1 and 16" in tools.call_tool("run_chip_layers", {"positions": 99})["error"]
    assert "unknown arguments" in tools.call_tool("chip_status", {"path": "/etc"})["error"]
    assert "chain" in tools.call_tool("chip_status", {})


def test_agent_adds_chip_facts_recomputed_by_code(tmp_path):
    pytest.importorskip("BMsemi_Model")       # the adapter loads without it now; these tests use the simulator
    from x2c.agents.llm import Action
    from x2c.agents.verification_agent import run_agent

    class L:
        def start(self, goal, schemas):
            return Action("tool_calls", calls=[("chip_status", {})])

        def send_tool_results(self, results):
            return Action("final", text="the chip is verified on silicon")      # an overclaim: the facts block stays code's
    out = run_agent(L(), "check the chip", log_path=str(tmp_path / "l.jsonl"))
    assert out["verified_chip_facts"]["project_clock_mhz"] == 14.0 and "NOT silicon" in out["verified_chip_facts"]["evidence_level"]


def test_real_schedule_and_layers():
    pytest.importorskip("x2c.frontend.sources")
    try:
        s = ct.chip_schedule__chip_tools()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"BMsemi_Model not available: {e}")
    assert s["x2_tiles"] == 64 and s["best"]["latency_cycles"] <= s["today"]["latency_cycles"]
    assert s["best"]["latency_us"] == round(s["best"]["latency_cycles"] / 14.0, 1)
    r = ct.run_chip_layers__chip_tools(positions=1)
    assert r["exit_code"] == 0 and r["layers"] == r["4bit_exact"] == 17


# ====================================================================================================
# test_bitstream_audit.py
# ====================================================================================================
FIX__bitstream_audit = FIXTURES / "fabulous_demo"
HDR, ROWS, FRAME = 20, 14, 4 + 14 * 4          # sync header bytes, rows per frame, bytes per frame (select word + data)


@pytest.fixture(scope="module")
def data():
    return (FIX__bitstream_audit / "design.bin").read_bytes()


@pytest.fixture(scope="module")
def prof():
    return profile_from_fabric_csv((FIX__bitstream_audit / "fabric.csv").read_text(), "fabulous_demo")


@pytest.fixture(scope="module")
def spec():
    return load_spec(str(FIX__bitstream_audit / "spec_reduced.json"))


@pytest.fixture(scope="module")
def fasm__bitstream_audit():
    return (FIX__bitstream_audit / "design.fasm").read_text()


def failing(rep):
    return {c["id"] for c in rep["checks"] if not c["ok"]}


def at(frame):                                   # byte offset of a frame's select word
    return HDR + frame * FRAME


def patch(b, off, new):
    return b[:off] + new + b[off + len(new):]


def word(b, off):
    return struct.unpack(">I", b[off:off + 4])[0]


# ---------------------------------------------------------------- the fixture is a real, intact FABulous output
def test_fixture_manifest_matches_the_files():
    man = json.loads((FIX__bitstream_audit / "MANIFEST.json").read_text())
    assert man["tools"]["FABulous"] == "2.2.0" and "yosys" in man["tools"] and "nextpnr-generic" in man["tools"]
    for name, meta in man["files"].items():
        raw = (FIX__bitstream_audit / name).read_bytes()
        assert len(raw) == meta["size"] and hashlib.sha256(raw).hexdigest() == meta["sha256"], name


def test_profile_comes_from_fabric_csv(prof):
    assert (prof.rows_per_frame, prof.columns, prof.frames_per_col, prof.expected_frames) == (14, 10, 20, 200)


# ---------------------------------------------------------------- structural audit
def test_real_bitstream_passes_every_structural_check(data, prof):
    r = audit_structure(data, prof)
    assert r["ok"] and failing(r) == set()
    s = r["stats"]
    assert (s["bytes"], s["frames"], s["set_bits"], s["zero_frames"]) == (12024, 200, 713, 161)
    assert 14 in s["rows_per_frame_that_parse"]          # consistency only: other geometries can parse by coincidence (many zero frames)


MUTATIONS = {
    "missing desync word":       (lambda b: b[:-4],                                         {"V0.3"}),
    "size not a multiple of 4":  (lambda b: b[:-2],                                         {"V0.1a", "V0.3"}),
    "broken sync word":          (lambda b: patch(b, 16, b"\x00\x00\x00\x00"),              {"V0.2", "V0.3"}),
    "broken preamble":           (lambda b: patch(b, 0, b"\xFF"),                           {"V0.2", "V0.3"}),
    "desync flag cleared":       (lambda b: b[:-4] + b"\x00\x00\x00\x00",                    {"V0.3"}),
    "trailing garbage":          (lambda b: b + b"\xDE\xAD\xBE\xEF",                        {"V0.3b"}),
    "two frames swapped":        (lambda b: b[:at(0)] + b[at(1):at(2)] + b[at(0):at(1)] + b[at(2):],            {"V0.5a"}),
    "frame written twice":       (lambda b: patch(b, at(2), b[at(1):at(2)]),                {"V0.5a", "V0.5b", "V0.5c"}),
    "column out of range":       (lambda b: patch(b, at(0), struct.pack(">I", (31 << 27) | 1)),                 {"V0.4c", "V0.5a"}),
    "multi-hot strobe":          (lambda b: patch(b, at(0), struct.pack(">I", 0b11)),       {"V0.4b", "V0.5a"}),
    "reserved bit set":          (lambda b: patch(b, at(3), struct.pack(">I", word(b, at(3)) | (1 << 21))),     {"V0.4a"}),
}


@pytest.mark.parametrize("label", sorted(MUTATIONS))
def test_structural_audit_catches_each_corruption(data, prof, label):
    mutate, expected = MUTATIONS[label]
    bad = mutate(data)
    assert bad != data
    r = audit_structure(bad, prof)
    assert not r["ok"] and expected <= failing(r), (label, failing(r))


def test_size_limit_and_wrong_geometry_are_reported(data, prof):
    assert "V0.1b" in failing(audit_structure(data, replace(prof, max_bytes=12000)))
    r = audit_structure(data, replace(prof, rows_per_frame=13))
    assert not r["ok"] and {"V0.3", "V0.6"} <= failing(r)


def test_structural_audit_is_blind_to_bit_flips_inside_frame_data(data, prof):
    """An honest limit, locked in by a test: the structural level cannot see a flipped configuration bit."""
    zero = next(k for k in range(200) if all(word(data, at(k) + 4 + 4 * r) == 0 for r in range(ROWS)))
    flipped = patch(data, at(zero) + 4, struct.pack(">I", 1))
    assert audit_structure(flipped, prof)["ok"] is True


# ---------------------------------------------------------------- semantic decode against the FASM
def test_real_bitstream_equals_exactly_what_the_fasm_requires(data, prof, spec, fasm__bitstream_audit):
    d = audit_against_fasm(data, prof, fasm__bitstream_audit, spec)
    assert d["ok"] and (d["required_bits"], d["set_bits"], d["missing_count"], d["unexplained_count"]) == (713, 713, 0, 0)
    assert d["fasm_features_not_in_spec"] == [] and d["unparsed_fasm_lines"] == []


def test_a_flipped_payload_bit_is_found_and_located(data, prof, spec, fasm__bitstream_audit):
    zero = next(k for k in range(200) if all(word(data, at(k) + 4 + 4 * r) == 0 for r in range(ROWS)))
    bad = patch(data, at(zero) + 4, struct.pack(">I", 1))
    d = audit_against_fasm(bad, prof, fasm__bitstream_audit, spec)
    assert not d["ok"] and d["unexplained_count"] == 1 and d["missing_count"] == 0
    assert d["unexplained"][0]["tile"].startswith("X") and d["unexplained"][0]["spec_owners"]


def test_a_cleared_required_bit_names_the_feature_that_needed_it(data, prof, spec, fasm__bitstream_audit):
    k = next(k for k in range(200) if any(word(data, at(k) + 4 + 4 * r) for r in range(ROWS)))
    r = next(r for r in range(ROWS) if word(data, at(k) + 4 + 4 * r))
    w = word(data, at(k) + 4 + 4 * r); low = w & -w                       # clear the lowest set bit
    bad = patch(data, at(k) + 4 + 4 * r, struct.pack(">I", w & ~low))
    d = audit_against_fasm(bad, prof, fasm__bitstream_audit, spec)
    assert not d["ok"] and d["missing_count"] == 1 and d["missing"][0]["needed_by"]


def test_swapped_frames_fail_both_levels(data, prof, spec, fasm__bitstream_audit):
    bad = data[:at(0)] + data[at(1):at(2)] + data[at(0):at(1)] + data[at(2):]
    assert not audit_structure(bad, prof)["ok"]


def test_fasm_that_does_not_match_the_bitstream_is_detected(data, prof, spec, fasm__bitstream_audit):
    d = audit_against_fasm(data, prof, fasm__bitstream_audit + "\nX3Y5.NOPE.NOPE\n", spec)               # a feature the spec does not know
    assert not d["ok"] and d["fasm_features_not_in_spec"] == ["X3Y5.NOPE.NOPE"]
    lines = [l for l in fasm__bitstream_audit.split("\n") if l.strip() and not l.startswith("#")]
    dropped = "\n".join(l for l in fasm__bitstream_audit.split("\n") if l != lines[0])
    d2 = audit_against_fasm(data, prof, dropped, spec)
    assert not d2["ok"] and d2["unexplained_count"] >= 1


def test_unparsable_fasm_lines_are_reported_not_ignored(data, prof, spec):
    d = audit_against_fasm(data, prof, "X0Y1.W2MID5.A_I\nthis is not fasm\n", spec)
    assert not d["ok"] and d["unparsed_fasm_lines"] == ["this is not fasm"]


def test_alias_for_bit_zero_of_a_vector_resolves(spec):
    req, unknown, bad = required_bits("X1Y12.C.INIT[15:0] = 16'b0000000000000001\n", spec)
    assert unknown == [] and ("X1Y12", 488) in req            # spec spells bit 0 as C.INIT (no index)


def test_fasm_literals_are_parsed_in_binary_hex_and_decimal():
    f, bad = parse_fasm("X1Y1.A.INIT[7:0] = 8'b00001111\nX1Y1.B.INIT[7:0] = 8'h0F\nX1Y1.C.INIT[7:0] = 8'd15\nX1Y1.D.E\n# comment\n")
    assert bad == [] and [x[3] for x in f[:3]] == ["00001111"] * 3 and f[3][2] is None


def test_decode_of_a_non_parsing_stream_is_reported_cleanly(prof, spec, fasm__bitstream_audit):
    d = audit_against_fasm(b"\x00" * 24, prof, fasm__bitstream_audit, spec)
    assert not d["ok"] and "does not parse" in d["error"]


def test_layout_assumption_is_recorded_with_its_evidence(prof):
    assert "713/713" in prof.layout["verified_on"] and prof.layout["row_word"] == "rows_per_frame - Y"


# ====================================================================================================
# test_macc_signed_map.py: The corrected multiplier map (hardware/rtl/MACC_8x8_20_map_signed.v) that chip_flow passes to the repo Makefile.
# ====================================================================================================
sys.path.insert(0, str(ROOT))


MAP = ROOT / "hardware" / "rtl" / "MACC_8x8_20_map_signed.v"
FIX__macc_signed_map = FIXTURES / "chip_chain"
TILE = "ip/fabulous-tiles/primitives/MACC_8x8_20/fabulous/MACC_8x8_20.v"
CASES = [(aw, bw, sa, sb, yw) for aw in range(1, 9) for bw in range(1, 9) for sa in (0, 1) for sb in (0, 1)
         for yw in sorted({aw + bw, 20, max(1, aw + bw - 3)})]


def repo_or_skip():
    try:
        return ChipRepo()
    except ChipRepoError as e:
        pytest.skip(str(e))


# ---------------------------------------------------------------- the rule, in Python
def block(a8, b8, c):
    """MACC_8x8_20 as configured by the map (tile RTL): unsigned 8x8 product + C, 20 bits."""
    return (a8 * b8 + c) % (1 << 20)


def correction(a, b, aw, bw, sa, sb):
    """C exactly as the map computes it."""
    am = (a >> (aw - 1)) & 1 if sa else np.zeros_like(a)
    bm = (b >> (bw - 1)) & 1 if sb else np.zeros_like(b)
    corr_a = np.where(am == 1, b << aw, 0)
    corr_b = np.where(bm == 1, a << bw, 0)
    corr_ab = np.where((am & bm) == 1, 1 << (aw + bw), 0)
    return (corr_ab - corr_a - corr_b) % (1 << 20)


def test_correction_rule_exhaustive():
    total = 0
    for aw, bw, sa, sb, yw in CASES:
        a, b = np.meshgrid(np.arange(1 << aw, dtype=np.int64), np.arange(1 << bw, dtype=np.int64), indexing="ij")
        a, b = a.ravel(), b.ravel()
        va = np.where(sa & (a >> (aw - 1)), a - (1 << aw), a)
        vb = np.where(sb & (b >> (bw - 1)), b - (1 << bw), b)
        want = (va * vb) % (1 << yw)
        got = block(a, b, correction(a, b, aw, bw, sa, sb)) % (1 << yw)
        assert np.array_equal(got, want), (aw, bw, sa, sb, yw)
        total += a.size
    assert total == 3121200


def test_unsigned_pieces_get_c_zero_like_the_repo_map():
    for aw in range(1, 9):
        for bw in range(1, 9):
            a = np.arange(1 << aw, dtype=np.int64).repeat(1 << bw)
            b = np.tile(np.arange(1 << bw, dtype=np.int64), 1 << aw)
            assert not correction(a, b, aw, bw, 0, 0).any()


def test_map_text():
    text = MAP.read_text()
    assert "module \\$__FABULOUS_MUL" in text
    for frag in ("wire [7:0] a8 = A;", "wire [7:0] b8 = B;", "wire am = A_SIGNED ? A[A_WIDTH-1] : 1'b0;",
                 "wire bm = B_SIGNED ? B[B_WIDTH-1] : 1'b0;", "assign C = corr_ab - corr_a - corr_b;", ".SIGN_EXT (1'b0)",
                 "assign Y = Q[Y_WIDTH-1:0];"):
        assert frag in text, frag
    assert len(re.findall(r"\.A\d \(a8\[\d\]\)", text)) == 8 and len(re.findall(r"\.B\d \(b8\[\d\]\)", text)) == 8


# ---------------------------------------------------------------- the override
def test_override_is_in_the_generated_makefile():
    mk = cf.MAKEFILE.format(name="d", top="d", rtl="rtl/d.v", multiplier_map="/x/project/hardware/rtl/MACC_8x8_20_map_signed.v",
                            multiplier_args="8 8 2 2 12")
    lines = mk.splitlines()
    fixed = lines.index("MULTIPLIER_MAP_PATH := $(call fix,$(MULTIPLIER_MAP_PATH))")
    ours = lines.index("MULTIPLIER_MAP_PATH := -multiplier-map /x/project/hardware/rtl/MACC_8x8_20_map_signed.v 8 8 2 2 12")
    assert ours > fixed > lines.index("include $(UD)/makefile.include")       # the later assignment wins


def test_override_matches_the_repo():
    path, args = cf.multiplier_override(repo_or_skip())
    assert path.endswith("hardware/rtl/MACC_8x8_20_map_signed.v") and args == "8 8 2 2 12"


class FakeRepo:
    def __init__(self, text):
        self.text = text

    def path(self, rel):
        return self

    def read_text(self, errors=None):
        return self.text


def test_override_refuses_a_changed_repo_line():
    line = "MULTIPLIER_MAP_PATH \t = -multiplier-map ../../../../ip/fabulous-tiles/primitives/MACC_8x8_20/yosys/techmap/MACC_8x8_20_map.v 8 8 2 2 12\r\n"
    assert cf.multiplier_override(FakeRepo("A = 1\r\n" + line))[1] == "8 8 2 2 12"          # CRLF clone is fine
    for changed in (line.replace("8 8 2 2 12", "8 8 2 2 16"), line.replace("MACC_8x8_20_map.v", "MACC_map_v2.v"), "A = 1\n"):
        with pytest.raises(RuntimeError, match="changed"):
            cf.multiplier_override(FakeRepo(changed))


# ---------------------------------------------------------------- on the chip chain
def test_requant_recorded_with_both_maps():
    old = cc.parse_netlist_log("requant_i32_i8", (FIX__macc_signed_map / "requant_i32_i8_sim.log").read_text())
    new = cc.parse_netlist_log("requant_i32_i8", (FIX__macc_signed_map / "requant_i32_i8_signed_map_sim.log").read_text())
    assert old["status"] == "fail" and old["reason"].startswith("219/485")
    assert new["status"] == "pass" and new["vectors"] == 485


# ---------------------------------------------------------------- the Verilog map on the real tile RTL
def tile_shim():
    bits = lambda p, n: ", ".join(f"input {p}{i}" for i in range(n))
    cat = lambda p, n: "{" + ", ".join(f"{p}{i}" for i in reversed(range(n))) + "}"
    return (f"module MACC_8x8_20 #(parameter A_REG=1'b0, B_REG=1'b0, C_REG=1'b0, SIGN_EXT=1'b0, ACC_SEL=1'b0, ACC_OUT=1'b0, "
            f"CLK_INV=1'b0)\n (input CLK, input EN, input ACC_RST, input ACC_CI, output ACC_CO, {bits('A', 8)}, {bits('B', 8)}, "
            f"{bits('C', 20)}, " + ", ".join(f"output Q{i}" for i in range(20)) + ");\n"
            "  wire [6:0] cfg = {CLK_INV, ACC_OUT, ACC_SEL, SIGN_EXT, C_REG, B_REG, A_REG};   // the tile's BelMap order\n"
            "  wire [19:0] q;\n"
            f"  TILE_MACC tile (.CLK(CLK), .EN(EN), .ACC_RST(ACC_RST), .ACC_CI(ACC_CI), .ACC_CO(ACC_CO), .A({cat('A', 8)}), "
            f".B({cat('B', 8)}), .C({cat('C', 20)}), .Q(q), .ConfigBits(cfg));\n  assign {cat('Q', 20)} = q;\nendmodule\n")


def exhaustive_tb():
    L = ["`timescale 1ns/1ps", "module t;", "integer bad = 0, n = 0, i, j;", "reg signed [40:0] va, vb, p; reg [40:0] e;"]
    for k, (aw, bw, sa, sb, yw) in enumerate(CASES):
        L += [f"reg [{aw-1}:0] a{k}; reg [{bw-1}:0] b{k}; wire [{yw-1}:0] y{k};",
              f"\\$__FABULOUS_MUL #(.A_SIGNED({sa}),.B_SIGNED({sb}),.A_WIDTH({aw}),.B_WIDTH({bw}),.Y_WIDTH({yw})) m{k} (.A(a{k}),.B(b{k}),.Y(y{k}));"]
    L.append("initial begin")
    for k, (aw, bw, sa, sb, yw) in enumerate(CASES):
        sv = lambda x, w, s: f"(({s}) && {x}[{w-1}]) ? $signed({{1'b0,{x}}}) - (41'sd1 <<< {w}) : $signed({{1'b0,{x}}})"
        L += [f"  for (i = 0; i < {1 << aw}; i = i + 1) for (j = 0; j < {1 << bw}; j = j + 1) begin",
              f"    a{k} = i; b{k} = j; #1; va = {sv(f'a{k}', aw, sa)}; vb = {sv(f'b{k}', bw, sb)}; p = va * vb; e = p;",
              f"    n = n + 1; if (y{k} !== e[{yw-1}:0]) bad = bad + 1;", "  end"]
    L += ['  $display("CHECKED %0d WRONG %0d", n, bad); $finish;', "end", "endmodule"]
    return "\n".join(L) + "\n"


def test_verilog_map_on_the_tile_rtl(tmp_path):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("iverilog not on PATH (expected on Windows; run this test in Ubuntu)")
    repo = repo_or_skip()
    tile = repo.path(TILE).read_text(errors="replace")
    (tmp_path / "tile.v").write_text(re.sub(r"\bmodule MACC_8x8_20\b", "module TILE_MACC", tile))
    (tmp_path / "shim.v").write_text(tile_shim())
    (tmp_path / "tb.v").write_text(exhaustive_tb())
    r = subprocess.run(["iverilog", "-g2012", "-s", "t", "-o", str(tmp_path / "x.vvp"), str(tmp_path / "tb.v"), str(MAP),
                        str(tmp_path / "shim.v"), str(tmp_path / "tile.v")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-800:]
    out = subprocess.run(["vvp", "-n", str(tmp_path / "x.vvp")], capture_output=True, text=True, timeout=600).stdout
    assert "CHECKED 3121200 WRONG 0" in out, out[-400:]


# ====================================================================================================
# test_fabric_budget.py: G19: the frozen fabric profile, pins by role and transfer protocol, and A1's plans checked against them.
# ====================================================================================================
@pytest.fixture(scope="module")
def hw__fabric_budget():
    h = load_hardware()
    if not has_chip(h):
        pytest.skip("hardware_config.json is the old 0.1 file: run x2c chip config")
    return h


def graph__fabric_budget(extra_add=True, pool=False):
    lin = {"K": 16, "C": 16, "R": 1, "S": 1, "stride": 1, "padding": 0, "groups": 1, "weight_dtype": "int8"}
    nodes = [IRNode("input", "input", [], TensorType((1, 16))),
             IRNode("fc1", "linear", ["input"], TensorType((1, 16)), dict(lin)),
             IRNode("act", "shape_preserving", ["fc1"], TensorType((1, 16)), {"kind": "relu"}),
             IRNode("fc2", "linear", ["act"], TensorType((1, 16)), dict(lin))]
    last = "fc2"
    if extra_add:
        nodes.append(IRNode("res", "add", ["fc2", "act"], TensorType((1, 16))))
        last = "res"
    if pool:
        nodes.append(IRNode("pool", "pool", [last], TensorType((1, 16))))
        last = "pool"
    nodes.append(IRNode("output", "output", [last], TensorType((1, 16))))
    return IRGraph("tiny_fc", nodes, {})


def test_the_frozen_budget_is_what_the_chip_repo_gives():
    profile = json.loads((ROOT / "config" / "chip_profile.json").read_text())
    assert fb.check_profile(profile) == []
    assert fb.FROZEN["resources"] == {"logic_cells": 2160, "pins": 36, "ram32x4": 36, "macc": 18, "x2_blocks": 2,
                                      "gbuf": 4, "sys_reset": 1}
    changed = copy.deepcopy(profile)
    changed["fabric"]["resources"]["MACC_8x8_20"] = 20
    assert any("macc" in e for e in fb.check_profile(changed))


def test_example_pins_and_the_pin_capacity():
    """The capacity is the 36 IOBUF sites; constraints.pcf's all[...] entries are examples (28 before chip 7afd1c3, now 36)."""
    profile = json.loads((ROOT / "config" / "chip_profile.json").read_text())
    assert len(profile["io"]["general_pins"]) == 36 and profile["io"]["iobuf_sites"] == 36
    assert fb.FROZEN["resources"]["pins"] == 36


def test_engine_pins_by_role_and_protocol():
    pl = fb.engine_ports()
    assert sum(p["width"] for p in pl) == 35
    assert fb._by_role(pl) == {"clock": 1, "reset": 1, "control": 7, "select": 6, "data_in": 12, "data_out": 8}
    kinds = {s["bus"]: s["kind"] for s in fb.engine_protocol(pl)}
    assert kinds == {"cmd_data": "serialized", "acc_byte": "multiplexed"}


def test_a_changed_engine_port_breaks_the_protocol_check():
    pl = [dict(p, width=16) if p["name"] == "cmd_data" else p for p in fb.engine_ports()]
    with pytest.raises(ValueError, match="cmd_data is 16 bits"):
        fb.engine_protocol(pl)


def test_port_parser_handles_shared_declarations():
    v = "module m (input wire clk, rst, input wire [7:0] a, b, output wire [3:0] y);\nendmodule"
    got = [(p["name"], p["width"], p["role"]) for p in fb.ports(v, "m")]
    assert got == [("clk", 1, "clock"), ("rst", 1, "reset"), ("a", 8, "data_in"), ("b", 8, "data_in"), ("y", 4, "data_out")]


def test_operators_without_the_engine_keep_their_own_pins():
    p = fb.io_plan(["relu", "add"])                        # measured standalone designs: 17 + 25 pins
    assert p["used"] == 42 and not p["fits"]


def test_a1_plans_carry_the_efpga_view_and_fit(hw__fabric_budget):
    g = graph__fabric_budget()
    plan = propose_partition_baseline(g, hw__fabric_budget)
    v = plan["efpga"]
    assert v["blocks"] == ["x2_engine", "requant", "relu", "add"]
    assert v["pins"]["used"] == 36 and v["pins"]["free"] == 0 and v["fits"]          # x2_engine2_ops: 35 + op_sel
    assert v["pins"]["design"] == "x2_engine2_ops" and v["pins"]["by_role"]["select"] == 7
    assert [s["kind"] for s in v["pins"]["protocol"]] == ["serialized", "multiplexed", "multiplexed"]
    assert v["used"]["logic_cells"] <= 2160 and v["uncosted_nodes"] == []
    assert validate_partition(g, plan, hw__fabric_budget) == []
    assert "pins 36/36" in fb.summary_line(v)


def test_the_engine_alone_keeps_its_35_pins():
    p = fb.io_plan(["x2_engine"], {"blocks": {}})
    assert p["used"] == 35 and p["free"] == 1 and p["design"] == "x2_engine2_4bit"


def test_nodes_without_a_measured_block_are_listed_not_guessed(hw__fabric_budget):
    g = graph__fabric_budget(pool=True)
    plan = propose_partition_baseline(g, hw__fabric_budget)
    assert [u["node"] for u in plan["efpga"]["uncosted_nodes"]] == ["pool"]
    assert not plan["efpga"]["complete"] and validate_partition(g, plan, hw__fabric_budget) == []


def test_the_validator_recomputes_the_efpga_view(hw__fabric_budget):
    g = graph__fabric_budget()
    plan = propose_partition_baseline(g, hw__fabric_budget)
    bad = copy.deepcopy(plan)
    bad["efpga"]["used"]["logic_cells"] = 10
    assert any("plan.efpga.used" in e for e in validate_partition(g, bad, hw__fabric_budget))
    gone = copy.deepcopy(plan)
    del gone["efpga"]
    assert any("plan.efpga is missing" in e for e in validate_partition(g, gone, hw__fabric_budget))


def _over_budget_errors(g, hw__fabric_budget, monkeypatch, costs):
    monkeypatch.setattr(fabric_costs, "load", lambda root=None: costs)
    plan = plan_from_targets(g, hw__fabric_budget, {n.name: t for n, t in zip(g.nodes, ["io", "x2", "efpga", "x2", "efpga", "io"])})
    return [e for e in validate_partition(g, plan, hw__fabric_budget) if e.startswith("over the frozen fabric budget: logic_cells")]


def test_a_plan_over_the_frozen_budget_is_rejected(hw__fabric_budget, monkeypatch):
    """Both routes of fabric_costs.estimate, whatever chip_build/ holds on this machine (a laptop with the combined
    engine builds measures them fresh; the stored table has none)."""
    g = graph__fabric_budget()
    base = fabric_costs.load()
    # 1. no combined design built: the per-block sum, engine + requant + relu + add > 2160
    big = copy.deepcopy(base)
    for name, _ in fabric_costs.COMBINED:
        big["blocks"].pop(name, None)
    big["blocks"]["x2_engine"]["used"]["logic_cells"] = 2100
    assert _over_budget_errors(g, hw__fabric_budget, monkeypatch, big)
    # 2. a combined design built on the chip (engine + all three operators in one design) that is over the budget
    combined = copy.deepcopy(base)
    combined["blocks"]["engine_ops"] = {"design": "x2_engine2_ops", "status": "measured", "fmax_mhz": 14.0,
                                        "used": {"logic_cells": 2200, "pins": 35, "x2_blocks": 2}}
    assert _over_budget_errors(g, hw__fabric_budget, monkeypatch, combined)


# ====================================================================================================
# test_fabric_costs.py: chip/fabric.py: block costs are read from real build reports; a missing build is reported, never guessed.
# ====================================================================================================
PNR = "Info: Max frequency for clock 'clk': {f} MHz (PASS at 12.00 MHz)\n"


def build(root, design, used, fmax=None, status="ok"):
    d = root / "chip_build" / design
    d.mkdir(parents=True)
    avail = {"FABULOUS_LC": 2160, "IOBUF": 36, "MACC_8x8_20": 18, "RAM_32x4_2R_1W": 36, "RERAM_CIM_32x32": 2, "GBUF": 4}
    (d / "flow_report.json").write_text(json.dumps({"status": status, "utilisation": {
        k: {"used": used.get(k, 0), "available": v} for k, v in avail.items()}}))
    if fmax:
        (d / "pnr.log").write_text(PNR.format(f=fmax))


def test_measure_and_estimate(tmp_path):
    build(tmp_path, "x2_engine2_4bit", {"FABULOUS_LC": 1792, "IOBUF": 35, "RERAM_CIM_32x32": 2, "GBUF": 1}, 14.45)
    build(tmp_path, "chain_relu8", {"FABULOUS_LC": 15, "IOBUF": 17, "GBUF": 1}, 151.5)
    build(tmp_path, "chain_requant_i32_i8", {"FABULOUS_LC": 134, "IOBUF": 26, "MACC_8x8_20": 4, "GBUF": 1})
    m = fc__fabric_costs.measure(tmp_path)
    assert m["blocks"]["x2_engine"]["used"]["logic_cells"] == 1792 and m["blocks"]["x2_engine"]["fmax_mhz"] == 14.45
    assert m["blocks"]["requant"]["timing"].startswith("combinational")
    assert m["blocks"]["add"]["status"] == "not built" and "x2c chain --op add8_sat" in m["blocks"]["add"]["how"]
    e = fc__fabric_costs.estimate(["x2_engine", "relu", "requant"], m)
    assert e["used"]["logic_cells"] == 1941 and e["used"]["macc"] == 4
    assert e["used"]["pins"] == 35 and e["used"]["gbuf"] == 1            # pins = engine's, clock buffer shared
    assert e["fits"] and e["fmax_upper_bound_mhz"] == 14.45
    assert not fc__fabric_costs.estimate(["x2_engine", "add"], m)["fits"]              # 'add' not built: cannot claim it fits


def test_over_budget_is_reported(tmp_path):
    build(tmp_path, "x2_engine2_4bit", {"FABULOUS_LC": 2100, "IOBUF": 35, "RERAM_CIM_32x32": 2}, 14.0)
    build(tmp_path, "chain_requant_i32_i8", {"FABULOUS_LC": 134, "MACC_8x8_20": 4})
    e = fc__fabric_costs.estimate(["x2_engine", "requant"], fc__fabric_costs.measure(tmp_path))
    assert not e["fits"] and "logic_cells" in e["over"]


def test_blocks_a_network_needs():
    import numpy as np
    from x2c.compiler import int8_net as N
    rng = np.random.default_rng(0)
    net = N.build_chain("t", [{"name": "a", "W": rng.integers(-8, 8, size=(4, 6)), "requant": lambda a: np.clip(a, -128, 127)}], (6,), True)
    need, host_only = fc__fabric_costs.blocks_for(net)
    assert need == ["x2_engine", "requant"] and host_only == []


def test_load_takes_each_block_from_its_build_else_the_stored_table(tmp_path):
    (tmp_path / "config").mkdir()
    stored = {"source": "stored", "budget": {"logic_cells": 2160}, "blocks": {
        "x2_engine": {"design": "x2_engine2_4bit", "status": "measured", "used": {"logic_cells": 1790}},
        "relu": {"design": "chain_relu8", "status": "measured", "used": {"logic_cells": 15}}}}
    (tmp_path / "config" / "fabric_costs.json").write_text(json.dumps(stored))
    assert fc__fabric_costs.load(tmp_path) == stored                                      # nothing built: the stored table
    build(tmp_path, "chain_relu8", {"FABULOUS_LC": 21, "IOBUF": 17, "GBUF": 1}, 150.0)   # only one block built
    c = fc__fabric_costs.load(tmp_path)
    assert c["blocks"]["relu"]["used"]["logic_cells"] == 21                 # the build wins where it exists
    assert c["blocks"]["x2_engine"]["used"]["logic_cells"] == 1790          # the rest is kept, not lost
    assert c["blocks"]["add"]["status"] == "not built" and c["measured_blocks"] == ["relu"]
    assert c["budget"]["logic_cells"] == 2160 and c["budget"]["pins"] == 36
    (tmp_path / "config" / "fabric_costs.json").unlink()
    assert fc__fabric_costs.load(tmp_path)["blocks"]["x2_engine"]["status"] == "not built"   # no table: the measurement as it is


# ====================================================================================================
# test_engine_ops.py: The combined design x2_engine2_ops (engine + requant + ReLU + add, 36 pins) as a Yosys gate netlist, simulated with
# ====================================================================================================
FILES = [ROOT / "hardware/rtl/x2_engine2_ops.v", FIXTURES / "engine_ops/stub_engine.v",
         ROOT / "hardware/rtl/requant_i32_i8.v", ROOT / "hardware/rtl/relu8.v",
         ROOT / "hardware/rtl/add8_sat.v"]


@pytest.fixture(scope="module")
def net(tmp_path_factory):
    from x2c.verification.rtl import _yosys
    try:
        exe = _yosys()
    except RuntimeError:
        pytest.skip("Yosys not found (uv run --with yowasp-yosys pytest)")
    d = tmp_path_factory.mktemp("ops")
    for f in FILES:
        shutil.copy(f, d / f.name)                      # yowasp-yosys reads files below its working folder
    names = " ".join(f.name for f in FILES)
    subprocess.run([exe, "-q", "-p", f"read_verilog {names}; hierarchy -top x2_engine2_ops; {LOWER}; write_json n.json"],
                   cwd=d, check=True, capture_output=True, text=True)
    return Netlist(json.loads((d / "n.json").read_text()), "x2_engine2_ops")


def word__engine_ops(n):
    return int(n) * 123457 - 600000


def rq(a):
    return int(np.clip((a * 19 + 512) >> 10, -128, 127))


def test_operator_reads_residual_and_raw_reads(net):
    rng = np.random.default_rng(1)
    L, T = 300, 22
    A, B, mA, mB, raw = (rng.integers(0, 16, L), rng.integers(0, 16, L), rng.integers(0, 2, L),
                         rng.integers(0, 4, L), rng.integers(0, 4, L))
    ins = {k: np.zeros((T, L), np.int64) for k in ("rst", "cmd_data", "cmd_hi", "cmd_strobe", "acc_clear",
                                                   "acc_sel", "byte_sel", "op_sel")}
    ins["rst"][0] = 1
    for t in range(1, 9):                               # read A in op mode, held 8 clocks (it becomes the residual)
        ins["acc_sel"][t], ins["byte_sel"][t], ins["op_sel"][t] = A, mA, 1
    ins["acc_sel"][9] = A                               # op_sel low: the residual is latched
    for t in range(10, 17):                             # read B (7 clocks)
        ins["acc_sel"][t], ins["byte_sel"][t], ins["op_sel"][t] = B, mB, 1
    for t in range(17, 20):                             # raw reads of B (acc_sel unchanged)
        ins["acc_sel"][t], ins["byte_sel"][t] = B, raw
    for t in range(20, 22):                             # raw reads of A: a new acc_sel shows one clock later
        ins["acc_sel"][t], ins["byte_sel"][t] = A, raw
    out = net.run(ins, T, L)["acc_byte"]
    s8 = lambda v: ((int(v) + 128) % 256) - 128
    for i in range(L):
        ra = rq(word__engine_ops(A[i])); ra = max(0, ra) if mA[i] & 1 else ra
        rb = rq(word__engine_ops(B[i])); rb = max(0, rb) if mB[i] & 1 else rb
        rb = int(np.clip(rb + ra, -128, 127)) if mB[i] & 2 else rb
        assert (s8(out[7, i]), s8(out[8, i]), s8(out[16, i])) == (ra, ra, rb), i
        assert int(out[18, i]) == (word__engine_ops(B[i]) >> (8 * int(raw[i]))) & 0xFF
        assert int(out[21, i]) == (word__engine_ops(A[i]) >> (8 * int(raw[i]))) & 0xFF
    assert not out[1:7].any() and not out[10:16].any()   # 0 until the 4 bytes are in (sel_r, raw_r, word, requant)


def test_the_combined_design_has_36_pins():
    import x2c.chip.fabric as fb
    assert sum(p["width"] for p in fb.ops_ports()) == 36


# ====================================================================================================
# test_formal.py: verification/rtl.py + x2c formal (review item 4). Parsing and setup run everywhere; the proofs need the chip
# ====================================================================================================
PROVED = "Import proof-constraint: \\trigger = 1'0\nSAT proof finished - no model found: SUCCESS!\n"
FAILED = """ERROR: Called with -verify and proof did fail!
SAT proof finished - model found: FAIL!
   ______                   ___       ___       _ _            _ _
  \\gate_y                 127        7f                            01111111
  \\gold_y                 128        80                            10000000
  \\in_acc         -2147483648  80000000    10000000000000000000000000000000
  \\trigger                  1         1                                   1
"""


def test_parse_sat():
    assert F.parse_sat(PROVED) == {"result": "proved"}
    r = F.parse_sat(FAILED)
    assert r["result"] == "counterexample" and r["values"] == {"gate.y": 127, "gold.y": -128, "acc": -2147483648}
    assert F.parse_sat("ERROR: Module `x' not found!")["result"] == "error"


def test_strip_pads_turns_pad_cells_into_wires():
    net = {"modules": {"op": {"ports": {"a": {"direction": "input", "bits": [2]}, "y": {"direction": "output", "bits": [3]}},
                              "cells": {"pin_a": {"type": "IOBUF", "connections": {"EN": ["0"], "PAD": [2], "OUT": [10]}},
                                        "pin_y": {"type": "IOBUF", "connections": {"EN": ["1"], "PAD": [3], "IN": [11]}},
                                        "lut": {"type": "LUT1", "connections": {"I0": [10], "O": [11]}}},
                              "netnames": {}},
                       "LUT1": {"attributes": {"blackbox": "1"}}}}
    g = F.strip_pads(net, "op")
    assert list(g["modules"]) == ["op"] and list(g["modules"]["op"]["cells"]) == ["lut"]
    assert g["modules"]["op"]["cells"]["lut"]["connections"] == {"I0": [2], "O": [11]}
    assert g["modules"]["op"]["ports"]["y"]["bits"] == [11]


def test_specs_mutants_and_engine_hooks_match_the_sources():
    for op in F.OPS__formal:
        assert f"module {op}_spec(" in F.SPECS[op]
        assert F.MUTANTS[op][0] in (ROOT / "hardware" / "rtl" / f"{op}.v").read_text()
    eng = (ROOT / "hardware" / "rtl" / "x2_engine2.v").read_text()
    assert F.ENGINE_MUTANT[0] in eng and '`ifdef FORMAL\n`include "x2_engine2_props.vh"\n`endif' in eng
    props = (F.FORMAL_DIR / "x2_engine2_props.vh").read_text()
    assert all(f"// {p}" in props for p in ("P1", "P2", "P3"))
    assert F._prop_name("x2_engine2_props.vh:" + str(1 + props.splitlines().index(
        next(l for l in props.splitlines() if "// P3" in l and "assert" in l)))).startswith("P3")


def _chip_tools():
    import x2c.chip.flow as cf
    env = cf.tool_env()
    if not all(shutil.which(t, path=env["PATH"]) for t in ("yosys", "make", "verilator", "sby")):
        pytest.skip("chip toolchain not on PATH (Ubuntu: x2c formal)")
    import subprocess
    v = cf.yosys_version(subprocess.run([shutil.which("yosys", path=env["PATH"]), "-V"], capture_output=True, text=True).stdout)
    if v is None or v < cf.MIN_YOSYS:
        pytest.skip(f"Yosys {v} < {cf.MIN_YOSYS}")
    return env


def test_live_operator_proofs_and_lint(tmp_path, monkeypatch):
    _chip_tools()
    import x2c.commands.chip as run_formal
    monkeypatch.setattr(run_formal, "WORK", tmp_path / "work")
    monkeypatch.setattr(run_formal, "REPORT", tmp_path / "report.json")
    assert run_formal.main_formal(["--part", "spec,netlist,lint"]) == 0
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["ok"] and rep["chip_repo_unchanged"] and len(rep["rows"]) == 20
    bug = next(r for r in rep["rows"] if "REPO's multiplier map" in r["check"])
    assert bug["got"] == "counterexample"                        # the repo map's signed-multiply bug, found formally


def test_live_engine_mutant_is_caught(tmp_path):
    env = _chip_tools()
    r = F.engine_bmc(4, 8, tmp_path / "mutant", env, mutate=True)
    assert r["result"] == "fail" and r["failed_asserts"] and r["failed_asserts"][0].startswith("P3")


# ====================================================================================================
# test_chain_report_merge.py: run_fab_chain.write_report: a run replaces only the operators it ran; the chip report states both clocks.
# ====================================================================================================
def test_merge_and_clock_labels(tmp_path, monkeypatch):
    path = tmp_path / "chip_chain_report.json"
    monkeypatch.setattr(cc, "REPORT", path)
    cfg = SimpleNamespace(target="chip", runner="native", distro="Ubuntu")
    rfc.write_report([{"op": o, "verdict": "PASS"} for o in ("relu8", "add8_sat", "requant_i32_i8")], cfg, {})
    rfc.write_report([{"op": "relu8", "verdict": "FAIL"}], cfg, {})
    r = json.loads(path.read_text())
    assert [x["op"] for x in r["results"]] == ["add8_sat", "relu8", "requant_i32_i8"]
    assert {x["op"]: x["verdict"] for x in r["results"]}["relu8"] == "FAIL" and r["ops_this_run"] == ["relu8"]
    assert r["clock_target_mhz"] == 14.0 and r["nextpnr_target_mhz"] == 12.0
    assert r["generated"][-5] in "+-" and all("run_at" in x for x in r["results"])


def test_other_target_starts_fresh(tmp_path, monkeypatch):
    path = tmp_path / "rep.json"
    monkeypatch.setattr(cc, "REPORT", path)
    path.write_text(json.dumps({"target": "demo", "results": [{"op": "relu8", "verdict": "PASS"}]}))
    rfc.write_report([{"op": "add8_sat", "verdict": "PASS"}], SimpleNamespace(target="chip", runner="native", distro="U"), {})
    assert [x["op"] for x in json.loads(path.read_text())["results"]] == ["add8_sat"]


# ====================================================================================================
# test_repair.py: A3 + automatic repair in the chip chain (x2c chain --repair N). Unit tests of the loop with fake A3 and fake reruns,
# ====================================================================================================
FAIL_RTL = {"verdict": "FAIL", "stages": [{"stage": "rtl", "status": "fail", "detail": "A2 produced no passing Verilog"}]}
FAIL_SIM = {"verdict": "NOT VERIFIED", "stages": [{"stage": "rtl", "status": "pass"}, {"stage": "sim", "status": "unverified"}]}
PASS = {"verdict": "PASS", "stages": []}


def a3(cause):
    return lambda res: {"final_cause": cause, "final_cause_source": "rules", "known_fix": f"fix for {cause}"}


def test_the_table_only_automates_mechanical_fixes():
    p = rp.plan_for("rtl_not_verified", FAIL_RTL)
    assert p.auto and p.action == "regen_rtl" and p.regen_rtl and p.from_stage == "rtl"
    p = rp.plan_for("ubuntu_died_during_run", FAIL_SIM)
    assert p.auto and p.action == "rerun" and p.from_stage == "sim"            # the stage that was cut short
    assert rp.plan_for("bitstream_not_loaded").from_stage == "flow"
    for cause in ("timing_not_met", "chip_timing_not_met"):
        assert rp.plan_for(cause).action == "needs_decision"
    for cause in ("pins_not_connected", "chip_signed_multiplier", "golden_convention_mismatch", "unknown"):
        assert not rp.plan_for(cause).auto


def test_a_repair_that_works_is_recorded():
    calls = []
    final, rec = rp.repair_loop(FAIL_RTL, a3("rtl_not_verified"), lambda plan: calls.append(plan) or PASS, 2, say=lambda m: None)
    assert final["verdict"] == "PASS" and rec["status"] == "repaired" and len(calls) == 1 and calls[0].regen_rtl
    assert rec["attempts"][0] == {"attempt": 1, "cause": "rtl_not_verified", "cause_source": "rules", "action": "regen_rtl",
                                  "automatic": True, "why": rp.AUTO["rtl_not_verified"][2], "from_stage": "rtl",
                                  "verdict_after": "PASS"}


def test_the_same_repair_never_runs_twice():
    calls = []
    final, rec = rp.repair_loop(FAIL_RTL, a3("rtl_not_verified"), lambda plan: calls.append(plan) or FAIL_RTL, 3,
                                say=lambda m: None)
    assert len(calls) == 1 and rec["status"] == "stopped" and "came back" in rec["attempts"][-1]["stopped"]


def test_a_cause_that_needs_a_person_runs_nothing():
    final, rec = rp.repair_loop(FAIL_RTL, a3("pins_not_connected"), lambda plan: 1 / 0, 2, say=lambda m: None)
    assert final is FAIL_RTL and rec["status"] == "stopped"
    assert rec["attempts"][0]["stopped"] == "needs a person: fix for pins_not_connected"


def test_nothing_to_repair():
    assert rp.repair_loop(PASS, a3("x"), lambda p: 1 / 0, 2)[1]["status"] == "not_needed"
    assert rp.repair_loop(FAIL_RTL, a3("x"), lambda p: 1 / 0, 0)[1]["status"] == "off"


class FlakySim(FakeUbuntu):
    """The first netlist simulation writes no log (cut short); every later call behaves."""
    def __init__(self):
        super().__init__("relu8", sim_log=(FIX__chip_chain / "relu8_sim.log").read_text())
        self.sims = 0

    def __call__(self, cmd, timeout, hb, say):
        if cmd[-1] == "sim":
            self.sims += 1
            if self.sims == 1:
                log, self.sim_log = self.sim_log, None
                try:
                    return super().__call__(cmd, timeout, hb, say)
                finally:
                    self.sim_log = log
        return super().__call__(cmd, timeout, hb, say)


@needs_yosys
def test_the_chain_repairs_a_simulation_cut_short(work, capsys):
    fake = FlakySim()
    assert chain__repair.main_chain(["--op", "relu8", "--repair", "2"], exec_fn=fake) == 0
    out = capsys.readouterr().out
    assert "[chip_sim_not_finished]" in out and fake.sims == 2
    r = json.loads(cc.REPORT.read_text())["results"][0]
    assert r["verdict"].startswith("PASS") and r["repair"]["status"] == "repaired"
    assert r["repair"]["attempts"][0]["cause"] == "chip_sim_not_finished"


@needs_yosys
def test_the_chain_stops_on_a_cause_that_needs_a_person(work, capsys):
    fake = FakeUbuntu("relu8", preflight=PREFLIGHT_OK.replace("FOUND chip python", "MISSING chip python (/home/u/.venv/bin/python)"))
    assert chain__repair.main_chain(["--op", "relu8", "--repair", "2"], exec_fn=fake) == 1
    assert "not automatic" in capsys.readouterr().out
    r = json.loads(cc.REPORT.read_text())["results"][0]
    assert r["repair"]["status"] == "stopped" and not any(c[-1] == "flow" for c in fake.calls)


@needs_yosys
def test_without_repair_nothing_changes(work):
    assert chain__repair.main_chain(["--op", "relu8"], exec_fn=FakeUbuntu("relu8", flow_ok=False)) == 1
    assert "repair" not in json.loads(cc.REPORT.read_text())["results"][0]


# ====================================================================================================
# fabric_sim: the engine's bitstream on the configured fabric (G67)
# ====================================================================================================

def test_flip_config_bits_turns_one_set_bit_off():
    from x2c.verification import fabric_sim as FS
    vh = "// X0Y0\n`define Tile_X0Y0_Emulate_Bitstream 8'b00000000\n`define Tile_X1Y0_Emulate_Bitstream 8'b10100001\n"
    text, flipped = FS.flip_config_bits(vh, 1, seed=3)
    assert flipped and flipped[0][0] == "Tile_X1Y0"
    before = vh.splitlines()[2].split("'b")[1]
    after = text.splitlines()[2].split("'b")[1]
    assert sum(a != b for a, b in zip(before, after)) == 1 and after.count("1") == before.count("1") - 1
    assert FS.flip_config_bits(vh, 1, seed=3) == (text, flipped)          # same seed, same corruption


def test_fabric_wrapper_maps_pads_and_x2_ports(tmp_path, monkeypatch):
    from x2c.verification import fabric_sim as FS
    ports = []
    for (n, d, w) in FS.ENGINE_PORTS:
        ports += [(n, i) for i in range(w)]
    pads = {p: f"Tile_X0Y{1 + i // 2}_{'AB'[i % 2]}" for i, p in enumerate(ports)}
    design = tmp_path / "chip_build" / "eng"
    design.mkdir(parents=True)
    (design / "design.pcf").write_text("\n".join(
        f"set_io {n}{f'[{i}]' if dict((a, c) for a, b, c in FS.ENGINE_PORTS)[n] > 1 else ''} "
        f"{pad.split('_')[1]}/{pad[-1]}" for (n, i), pad in pads.items()))
    names = [f"{pad}_{u}_top" for pad in pads.values() for u in ("OUT", "IN", "EN")]
    for tile in FS.X2_TILES:
        names += [f"{tile}_EXT_{s}" for s in FS.X2_IN] + [f"{tile}_EXT_RESULT_DATA{i}" for i in range(21)]
        names += [f"{tile}_EXT_ERROR{i}" for i in range(3)]
        names += [f"{tile}_EXT_{f}{i if w > 1 else ''}" for f, w in FS.X2_OUT for i in range(w)]
    outputs = {n for n in names if n.endswith(("_IN_top", "_EN_top")) or any(f"_EXT_{f}" in n for f, _ in FS.X2_OUT)}
    decl = "\n".join(f"  {'output' if n in outputs else 'input'} {n};" for n in names)
    net = tmp_path / "net.v"
    net.write_text(f"module {FS.FABRIC}({', '.join(names)});\n{decl}\nendmodule\n")
    monkeypatch.setattr(FS, "ROOT", tmp_path)
    v = FS.wrapper("eng", net, out=tmp_path).read_text()
    assert "module x2_engine2" in v and v.count("sky130_bmlabs_reram__cim32x32 ") == 2
    assert f".{pads[('clk', 0)]}_OUT_top(clk)" in v                       # an input pin drives the pad's OUT_top
    assert f".{pads[('acc_byte', 7)]}_IN_top({pads[('acc_byte', 7)]}_IN_top_w)" in v
    assert ".Tile_X20Y6_EXT_TARGET_SET115(reram_0_TARGET_SET1[15])" in v  # X2 settings come from the fabric
    assert "FABRIC_X2_SETTINGS_OK" in v


def _fabric_ready():
    import shutil as sh
    from x2c.verification import fabric_sim as FS
    if not all(sh.which(t) for t in ("yosys", "iverilog", "vvp")):
        return False
    if not (ROOT / "chip_build" / "x2_engine2" / "x2_engine2.bit").is_file():
        return False
    try:
        FS.fabulous_python()
        return True
    except SystemExit:
        return False


@pytest.mark.skipif(not _fabric_ready(), reason="needs Yosys, Icarus, FABulous and chip_build/x2_engine2 (x2c build)")
def test_live_engine_bitstream_on_configured_fabric(tmp_path):
    from x2c.commands import sim
    out = tmp_path / "fabric.json"
    sim.main_fabric(["--workload", "mnist", "--positions", "2", "--out", str(out)])
    rep = json.loads(out.read_text())
    assert rep["ok"] and rep["correct_bitstream"]["x2_settings_from_bitstream"] is True
    assert all(l["exact"] for l in rep["correct_bitstream"]["layers"])


@pytest.mark.skipif(not _fabric_ready(), reason="needs Yosys, Icarus, FABulous and chip_build/x2_engine2 (x2c build)")
def test_live_a_wrong_bitstream_that_is_not_wrong_is_noticed(tmp_path, monkeypatch):
    """The empty configuration gives no answer in 20 times the correct one's clocks. A "wrong" one that is secretly the
    correct bitstream must be reported: a check that only waits some seconds would call a slow simulation rejected."""
    from x2c.commands import sim
    from x2c.verification import fabric_sim as FS
    wrong, right = FS.wrong_bitstreams, FS.emulation_header(ROOT / "chip_build" / "x2_engine2").read_text()
    monkeypatch.setattr(FS, "wrong_bitstreams", lambda design: [wrong(design)[0], ("planted: the correct one", right)])
    out = tmp_path / "fabric.json"
    assert sim.main_fabric(["--workload", "mnist", "--positions", "2", "--controls", "--out", str(out)]) == 1
    rep = json.loads(out.read_text())
    empty, planted = rep["controls"]
    assert rep["correct_bitstream"]["ok"] and empty["failed_as_it_must"] and "no answer in" in empty["how"]
    assert planted == {"bitstream": "planted: the correct one", "failed_as_it_must": False, "how": None} and not rep["ok"]


def _fabric_with_stand_ins(monkeypatch, tmp_path, answer, short_ok=True):
    """x2c sim fabric --controls without chip tools: the correct bitstream is exact on the whole program (and on the short
    one if short_ok); `answer` is what the simulation of the one wrong bitstream gives back."""
    from x2c.commands import deploy as D, sim
    from x2c.verification import fabric_sim as FS

    def package(argv):
        out = Path(argv[argv.index("--out") + 1])
        out.mkdir(parents=True, exist_ok=True)
        (out / "00.bin").write_bytes(cp.to_bytes([cp.op_end()]))
        np.savez(out / "check.npz", L__expected_reads=np.array([5]))
        (out / "manifest.json").write_text(json.dumps({
            "ok": short_ok or not out.name.endswith("_short"), "fabric_x2_settings_from_bitstream": True,
            "layers": [{"name": "L", "file": "00.bin", "rtl": {"reads": 1, "reads_match": True, "cycles": 10}}]}))
    wrong = SimpleNamespace(settings_ok=None, run=lambda name, ops, max_cycles: answer(max_cycles))
    for where, name, new in ((sim, "ROOT", tmp_path), (D, "main_package", package), (D, "Replay", lambda *a, **k: wrong),
                             (FS, "prepare", lambda *a, **k: [tmp_path / "net.v"]), (FS, "wrong_bitstreams", lambda d: [("empty", "")])):
        monkeypatch.setattr(where, name, new)
    rc = sim.main_fabric(["--workload", "mnist", "--controls", "--out", str(tmp_path / "fabric.json")])
    return rc, json.loads((tmp_path / "fabric.json").read_text())


def test_what_counts_as_a_rejected_bitstream(tmp_path, monkeypatch):
    """No answer within 20 times the clocks, or a wrong answer. The same answer is a failed check. A simulator that dies
    without a log says nothing, and so does a short program that the correct bitstream itself does not pass (G102)."""
    rc, rep = _fabric_with_stand_ins(monkeypatch, tmp_path, lambda limit: ([], None, f"NOANSWER 0 {limit}"))
    assert rc == 0 and rep["ok"] and rep["controls"][0]["how"] == "no answer in 200 clocks (the correct bitstream needs 10)"
    rc, rep = _fabric_with_stand_ins(monkeypatch, tmp_path, lambda limit: ([4], 10, None))
    assert rc == 0 and rep["controls"][0]["how"] == "wrong reads in L"
    rc, rep = _fabric_with_stand_ins(monkeypatch, tmp_path, lambda limit: ([5], 10, None))
    assert rc == 1 and not rep["ok"] and rep["controls"][0]["failed_as_it_must"] is False
    rc, rep = _fabric_with_stand_ins(monkeypatch, tmp_path, lambda limit: ([4], 10, None), short_ok=False)
    assert rc == 1 and not rep["ok"] and rep["controls"] == []
    with pytest.raises(SystemExit, match="nothing can be said about this bitstream"):
        _fabric_with_stand_ins(monkeypatch, tmp_path, lambda limit: ([], None, None))


def test_a_failed_fabric_run_never_uses_an_earlier_result(tmp_path, monkeypatch):
    """An earlier run left a manifest that says ok; this run's bake fails: the report must say not ok (G102)."""
    from x2c.commands import deploy as D, sim
    monkeypatch.setattr(sim, "ROOT", tmp_path)
    old = tmp_path / "chip_build/fabric_sim/mnist/manifest.json"
    old.parent.mkdir(parents=True)
    old.write_text(json.dumps({"ok": True, "fabric_x2_settings_from_bitstream": True, "layers": []}))

    def fails(argv):
        raise SystemExit("Yosys bake failed (planted)")
    monkeypatch.setattr(D, "main_package", fails)
    out = tmp_path / "fabric.json"
    assert sim.main_fabric(["--workload", "mnist", "--controls", "--out", str(out)]) == 1
    rep = json.loads(out.read_text())
    assert not rep["ok"] and not rep["correct_bitstream"]["ok"] and "bake failed" in rep["error"]
