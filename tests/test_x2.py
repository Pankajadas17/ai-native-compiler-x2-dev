"""Tests: x2 (11 former files: test_x2_bridge.py, test_x2_engine.py, test_x2_engine2.py, test_x2_facts.py, test_x2_fast.py, test_x2_golden.py, test_x2_layer_e2e.py, test_x2_pack.py, test_x2_recombine.py, test_x2_schedule.py, test_public_graphs.py)."""
import copy
import json
import numpy as np
import os
import pytest
import re
import shutil
import sys
import x2c.commands.deploy as D
import x2c.commands.deploy as RB
import x2c.commands.sim as bc
import x2c.commands.sim as ec
import x2c.commands.sim as e2
import x2c.commands.sim as le
import x2c.commands.sim as pc
import x2c.commands.sim as rc
import x2c.commands.sim as rr
from pathlib import Path
from tests.conftest import yolo_full_int8_file
from tests.helpers import mini, with_small_layer
from types import SimpleNamespace as NS
from x2c.agents.llm import Action
from x2c.agents.mapping_agent import _Session
from x2c.agents.mapping_agent import run_mapping_agent
import x2c.chip.flow as cf
import x2c.chip.x2 as xf
from x2c.chip.flow import ChipRepo
from x2c.chip.flow import ChipRepoError
from x2c.chip.x2 import all_scenarios
from x2c.chip.x2 import compare
from x2c.chip.x2 import parse_log
from x2c.chip.x2 import MODE_COMPUTE
from x2c.chip.x2 import MODE_READ
from x2c.chip.x2 import MODE_RESET
from x2c.chip.x2 import MODE_SET
from x2c.chip.x2 import Result
from x2c.chip.x2 import unpack_result
from x2c.chip.x2 import X2Config
from x2c.chip.x2 import X2Golden
from x2c.compiler import chip_x2
from x2c.compiler import int8_net as N
import x2c.compiler.x2 as F
import x2c.compiler.x2 as xp
import x2c.compiler.x2 as xs
from x2c.compiler.ir import IRGraph
from x2c.compiler.partition import chip_view
from x2c.compiler.partition import has_chip
from x2c.compiler.partition import load_hardware
from x2c.compiler.partition import propose_partition_baseline
from x2c.compiler.partition import validate_partition
from x2c.verification.rtl import golden_x2_acc_step
from x2c.verification.rtl import OPS
from x2c.verification.rtl import parse_eval_results
from x2c.verification.rtl import vectors_for


# ====================================================================================================
# test_x2_bridge.py: The X2 controller (host bridge) on the eFPGA.
# ====================================================================================================
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


FIX = ROOT / "tests" / "fixtures" / "x2_bridge"
PRIM = "ip/extra-tiles/primitives/RERAM_CIM_32x32/yosys/primitives/RERAM_CIM_32x32.v"


@pytest.fixture(scope="module")
def repo():
    try:
        r = ChipRepo()
    except ChipRepoError as e:
        pytest.skip(str(e))
    return r


@pytest.fixture(scope="module")
def hw1():
    hw = load_hardware()
    if not has_chip(hw):
        pytest.skip("hardware_config.json is the old 0.1 file: run x2c chip config")
    hw = copy.deepcopy(hw); hw["x2"]["cell_bits"] = 1
    return hw


def _connections(text, instance_marker):
    body = text[text.index(instance_marker):]
    body = body[:body.index(");")]
    return set(re.findall(r"\.([A-Za-z_][A-Za-z0-9_]*)\s*\(", body))


def test_bridge_connects_every_primitive_port(repo):
    prim = set(re.findall(r"(?:input|output)\s+wire\s+([A-Z_0-9]+)", repo.read_text(PRIM)))
    assert len(prim) == 58
    bridge = (ROOT / "hardware" / "designs" / "x2_bridge.v").read_text()
    conns = _connections(bridge, ") x2 (")
    assert prim == conns


def test_sim_stand_in_wires_the_macro_like_the_chip(repo):
    chip = repo.read_text("src/fabric_wrapper.sv")
    want = _connections(chip, "sky130_bmlabs_reram__cim32x32 reram_0 (")
    stand_in = (ROOT / "hardware" / "sim" / "RERAM_CIM_32x32_sim.v").read_text()
    got = _connections(stand_in, "sky130_bmlabs_reram__cim32x32 macro (")
    assert got == want and len(want) == 44


def test_primitive_exposes_two_of_three_error_bits(repo):
    """Finding: fabric_wrapper.sv wires ERROR0..2, the Yosys primitive declares only ERROR0, ERROR1."""
    assert "EXT_ERROR2" in repo.read_text("src/fabric_wrapper.sv")
    assert "ERROR2" not in repo.read_text(PRIM) and "ERROR1" in repo.read_text(PRIM)


@pytest.mark.parametrize("layer", ["conv", "dw", "pw", "fc"])
def test_recorded_bridge_runs(hw1, layer):
    case = next(c for c in bc.layer_cases(hw1) if c[0] == layer)
    k, pkg, X, ref, sc, plan = case
    row = bc.check_log(k, pkg, X, ref, sc, plan, (FIX / f"bridge_{k}.log").read_text(), hw1["x2"]["cols"])
    assert row["golden_match"] and row["same_as_direct"] and row["numpy_exact"], row


def test_a_corrupted_log_is_caught(hw1):
    k, pkg, X, ref, sc, plan = next(bc.layer_cases(hw1))
    lines = (FIX / f"bridge_{k}.log").read_text().splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("R 2 "))       # first COMPUTE result
    f = lines[i].split(); f[3] = str(int(f[3]) + 1); lines[i] = " ".join(f)
    row = bc.check_log(k, pkg, X, ref, sc, plan, "\n".join(lines) + "\n", hw1["x2"]["cols"])
    assert not row["pass"] and not row["golden_match"] and not row["numpy_exact"]


def test_live_simulation(tmp_path):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("iverilog not on PATH (expected on Windows; run x2c sim bridge --sim in Ubuntu)")
    assert bc.main_bridge(["--sim", "--out", str(tmp_path)]) == 0


# ====================================================================================================
# test_x2_engine.py: One-block X2 engine (bridge + on-fabric recombination).
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__x2_engine = ROOT / "tests" / "fixtures" / "x2_engine"


@pytest.fixture(scope="module")
def hws():
    hw4 = load_hardware()
    if not has_chip(hw4):
        pytest.skip("hardware_config.json is the old 0.1 file: run x2c chip config")
    hw1 = copy.deepcopy(hw4); hw1["x2"]["cell_bits"] = 1
    return {4: hw4, 1: hw1}


@pytest.mark.parametrize("bits", [4, 1])
@pytest.mark.parametrize("layer", list(pc.LAYERS))
@pytest.mark.parametrize("seed", [3, 99])
def test_fabric_rule_rebuilds_numpy(hws, bits, layer, seed):
    a, W, X = pc.make_data(layer, 3, seed)
    pkg = xp.pack_layer(layer, a, W, hws[bits])
    layout = ec.engine_layout(pkg)                          # raises if a block breaks the column rule
    order, nacc = ec.read_order(pkg, X), pkg.hw["x2"]["cols"] // xp.chip_x2.cells_per_weight(pkg.hw)
    _, _, counts = xp.run_layer(pkg, X, return_counts=True)
    accs = ec.engine_model_by_order(pkg, X, counts, order)
    assert nacc == (8 if bits == 4 else 2)
    assert np.array_equal(ec.host_rebuild(pkg, X, order, accs, layout), xp.reference(W, X, a))


@pytest.mark.parametrize("layer", list(pc.LAYERS))
def test_recorded_engine_runs(hws, layer):
    k, pkg, X, ref, cfg = next(c for c in ec.cases__engine1(hws[1], 2, 2026) if c[0] == layer)
    _, order, nacc = ec.script(pkg, X, cfg)
    row = ec.check(pkg, X, ref, (FIX__x2_engine / f"engine_{k}.log").read_text(), order, nacc)
    assert row["pass"] and row["model_match"] and row["numpy_exact"], row


def test_a_missed_result_is_caught(hws):
    """Exactly the failure the clock-to-output delay fixed: one column count missing from one accumulator."""
    k, pkg, X, ref, cfg = next(c for c in ec.cases__engine1(hws[1], 2, 2026) if c[0] == "pw")
    _, order, nacc = ec.script(pkg, X, cfg)
    lines = (FIX__x2_engine / f"engine_{k}.log").read_text().splitlines()
    i = next(n for n, l in enumerate(lines) if l.startswith("ACC 1 ") and l != "ACC 1 0")
    f = lines[i].split(); f[2] = str(int(f[2]) + (241 << 7)); lines[i] = " ".join(f)
    row = ec.check(pkg, X, ref, "\n".join(lines) + "\n", order, nacc)
    assert not row["pass"] and not row["model_match"] and not row["numpy_exact"]


def test_stand_in_delays_every_output():
    text = (ROOT / "hardware" / "sim" / "RERAM_CIM_32x32_sim.v").read_text()
    outs = set(re.findall(r"output\s+wire\s+([A-Z_0-9]+)", text))
    delayed = set(re.findall(r"assign\s+#1\s+([A-Z_0-9]+)\s*=", text))
    assert len(outs) == 32 and outs == delayed     # 21 data + 11 status/handshake


def test_engine_rtl_states_the_same_rule():
    rtl = (ROOT / "hardware" / "designs" / "x2_engine.v").read_text()
    for frag in ("CPW   = 2 * ((8 + CELL_BITS - 1) / CELL_BITS)", "slot    = r_col % CPW", "r_neg   = (slot >= HALF)",
                 "r_shift = (slot % HALF) * CELL_BITS + (slice ? SPLIT : 0)", "r_acc   = r_col / CPW"):
        assert frag in rtl, frag


def test_live_simulation_x2_engine(tmp_path):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("iverilog not on PATH (expected on Windows; run x2c sim engine1 --sim in Ubuntu)")
    assert ec.main_engine1(["--sim", "--out", str(tmp_path)]) == 0


# ====================================================================================================
# test_x2_engine2.py: Two-block X2 engine (hardware/designs/x2_engine2.v): both blocks used at once, measured in simulation.
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__x2_engine2 = ROOT / "tests" / "fixtures" / "x2_engine2"


@pytest.fixture(scope="module")
def runs():
    hw1 = copy.deepcopy(load_hardware()); hw1["x2"]["cell_bits"] = 1
    out = {}
    for k, pkg, X, ref, cfg in ec.cases__engine1(hw1, 2, 2026):
        for layout in e2.LAYOUTS:
            scripts, entries, costs, nacc = e2.queues(pkg, X, layout)
            text = (FIX__x2_engine2 / f"engine2_{k}_{layout}.log").read_text()
            out[(k, layout)] = (pkg, X, ref, nacc, entries, costs, text)
    return out


def test_recorded_runs_are_exact(runs):
    assert len(runs) == 8
    for key, (pkg, X, ref, nacc, entries, costs, text) in runs.items():
        row = e2.check__engine2(pkg, X, ref, text, nacc)
        assert row["pass"] and row["model_match"] and row["numpy_exact"], key


def test_measured_cycles_match_the_schedule_model(runs):
    for key, (pkg, X, ref, nacc, entries, costs, text) in runs.items():
        measured = e2.check__engine2(pkg, X, ref, text, nacc)["cycles"]
        assert abs(e2.predicted(entries, costs) / measured - 1) < 0.001, key
    for k in ("conv", "dw", "pw", "fc"):
        one = e2.check__engine2(*[runs[(k, "single")][i] for i in (0, 1, 2)], runs[(k, "single")][6], runs[(k, "single")][3])["cycles"]
        two = e2.check__engine2(*[runs[(k, "alternate")][i] for i in (0, 1, 2)], runs[(k, "alternate")][6], runs[(k, "alternate")][3])["cycles"]
        assert two < 0.6 * one, k                                      # two blocks: at least a 40 % cut on every layer


def test_layouts_put_tiles_where_they_say(runs):
    _, _, _, _, entries, _, _ = runs[("pw", "alternate")]
    assert [b for _, _, b in entries] == [0, 1] * 4
    _, _, _, _, entries, _, _ = runs[("pw", "single")]
    assert {b for _, _, b in entries} == {0}


def test_a_lost_result_is_caught(runs):
    pkg, X, ref, nacc, _, _, text = runs[("conv", "alternate")]
    line = next(l for l in text.splitlines() if l.startswith("ACC 1 ") and not l.endswith(" 0"))
    f = line.split(); f[-1] = str(int(f[-1]) + (37 << 3))
    row = e2.check__engine2(pkg, X, ref, text.replace(line, " ".join(f)), nacc)
    assert not row["pass"] and not row["model_match"]
    assert not e2.check__engine2(pkg, X, ref, text.split("DONE")[0], nacc)["pass"]


def test_rtl_states_its_pins_arbiter_and_forwarding():
    rtl = (ROOT / "hardware" / "designs" / "x2_engine2.v").read_text()
    ports = re.findall(r"^\s*(input|output)\s+wire\s*(\[(\d+):0\])?\s*(\w+)", rtl, re.M)
    assert sum(int(w) + 1 if w else 1 for _, _, w, _ in ports) == 35
    for frag in ("wire        g0 = rv[0] && (!rv[1] || last_g1);", ".RESULT_READY(g0)", ".RESULT_READY(g1)",
                 "s2_old   <= (s2_writes && s2_idx == s1_idx) ? nxt_full : acc[s1_idx];", "x2_0 (", "x2_1 ("):
        assert frag in rtl, frag


def test_live_simulation_x2_engine2(tmp_path):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("iverilog not on PATH (expected on Windows; run x2c sim engine2 --sim in Ubuntu)")
    assert e2.main_engine2(["--sim", "--out", str(tmp_path)]) == 0


# ====================================================================================================
# test_x2_facts.py: chip/x2.py: every X2/chip number that silicon has not confirmed, in one place, replaceable without code changes.
# ====================================================================================================
sys.path.insert(0, str(ROOT))



@pytest.fixture
def overrides(tmp_path, monkeypatch):
    p = tmp_path / "x2_overrides.json"
    monkeypatch.setattr(xf, "OVERRIDES", p)
    return p


def test_every_fact_is_complete():
    for k, f in xf.FACTS.items():
        assert f["status"] in xf.STATUSES and f["source"] and f["unit"] and f["replace_when"] and isinstance(f["used_by"], list), k
        assert (f["value"] is None) == (f["status"] == "missing"), k
    assert xf.FACTS["cell_bits"]["value"] == 4 and xf.FACTS["blocks"]["value"] == 2


def test_missing_facts_refuse_to_be_used(overrides):
    with pytest.raises(xf.FactMissing, match="x2_overrides.json"):
        xf.value("cell_compute_4bit")


def test_no_override_file_means_the_defaults(overrides):
    assert not overrides.exists() and xf.load_overrides() == {}
    assert xf.value("program_cycles_per_cell") == 365 and xf.value("clock_mhz") == 14.0


def test_an_override_reaches_the_schedule(overrides):
    import x2c.compiler.x2 as xs
    from x2c.compiler.partition import load_hardware, propose_partition_baseline
    sys.path.insert(0, str(ROOT / "tests"))
    from tests.helpers import mini
    g, hw = mini(), load_hardware()
    chip = propose_partition_baseline(g, hw)["chip"]
    before = xs.tile_costs(chip, hw)["c0"][0]["program"]
    overrides.write_text(json.dumps({"program_cycles_per_cell": {"value": 730, "status": "measured", "source": "test"}}))
    assert xs.tile_costs(chip, hw)["c0"][0]["program"] == 2 * before
    assert xf.summary()["program_cycles_per_cell"] == {"value": 730, "status": "measured", "overridden_by": "x2_overrides.json"}
    overrides.write_text(json.dumps({"cell_compute_4bit": {"value": "sum(pwm*level)", "status": "decision", "source": "team"}}))
    assert xf.value("cell_compute_4bit") == "sum(pwm*level)"                      # a missing fact can be filled in


@pytest.mark.parametrize("bad,msg", [
    ([1], "must be an object"), ({"nope": {"value": 1, "status": "model", "source": "x"}}, "unknown fact"),
    ({"clock_mhz": 15}, "needs value, status"), ({"clock_mhz": {"value": 15, "status": "guess", "source": "x"}}, "needs value"),
    ({"clock_mhz": {"value": 15, "status": "measured", "source": ""}}, "needs value"),
])
def test_malformed_overrides_are_rejected(overrides, bad, msg):
    overrides.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match=msg):
        xf.value("clock_mhz")


def test_clock_is_met_by_every_design_and_used_by_the_chain(overrides):
    import x2c.verification.chain as cc
    recorded = {"x2_engine2_4bit": 14.45, "x2_engine2": 16.67, "x2_engine": 17.51, "relu8": 151.52, "add8_sat": 42.19}
    assert xf.value("clock_mhz") <= min(recorded.values())
    rep = {"status": "ok", "chip_repo_read_only": True, "bitstream_audit": {"set_bits": 1, "required_bits": 1}}
    sim = {"status": "pass", "reason": "ok"}
    fast = {"clk": {"fmax_mhz": 14.2, "target_mhz": 12.0, "ok": True}}
    slow = {"clk": {"fmax_mhz": 13.9, "target_mhz": 12.0, "ok": True}}           # nextpnr says PASS at its 12 MHz ...
    assert cc.judge(rep, fast, sim)[0] == "pass"
    st, detail, facts = cc.judge(rep, slow, sim)
    assert st == "unverified" and "13.9 MHz < 14.0 MHz" in detail                 # ... but not at the project clock


def test_schedule_reports_microseconds(overrides):
    import x2c.compiler.x2 as xs
    from x2c.compiler.partition import load_hardware, propose_partition_baseline
    sys.path.insert(0, str(ROOT / "tests"))
    from tests.helpers import mini
    g, hw = mini(), load_hardware()
    chip = propose_partition_baseline(g, hw)["chip"]
    _, m = xs.validate_schedule(g, chip, hw, xs.materialize(g, chip, hw, [], "earliest_free"))
    assert m["clock_mhz"] == 14.0 and m["latency_us"] == round(m["latency_cycles"] / 14.0, 1)


def test_tool_env_puts_the_chip_toolchain_first(tmp_path):
    (tmp_path / "chipenv" / "bin").mkdir(parents=True)
    (tmp_path / "tools" / "chip" / "oss-cad-suite" / "bin").mkdir(parents=True)
    import os
    old_path = os.pathsep.join(["/home/u/tools/oss-cad-suite/bin", "/usr/bin"])
    parts = cf.tool_env({"HOME": str(tmp_path), "PATH": old_path,
                     "CHIP_PY": str(tmp_path / "chipenv" / "bin" / "python")})["PATH"].split(os.pathsep)   # ';' on Windows (C:\...)
    assert parts[:2] == [str(tmp_path / "chipenv" / "bin"), str(tmp_path / "tools" / "chip" / "oss-cad-suite" / "bin")]
    assert parts[2:] == old_path.split(os.pathsep)                                   # the old suite stays, but after ours
    assert cf.tool_env({"HOME": str(tmp_path / "nothing"), "PATH": "/usr/bin"})["PATH"].split(os.pathsep)[-1] == "/usr/bin"


def test_yosys_version_check():
    assert cf.yosys_version("Yosys 0.66+154 (git sha1 23aadd92a)") == (0, 66) < cf.MIN_YOSYS
    assert cf.yosys_version("Yosys 0.70+368 (git sha1 7cf88aca6)") == (0, 70) >= cf.MIN_YOSYS
    assert cf.yosys_version("bash: yosys: not found") is None


# ====================================================================================================
# test_x2_fast.py: The fast engine model (compiler/x2.py) and x2c deploy --tflite / x2c run on .tflite bundles.
# ====================================================================================================
SHAPES = [{"K": 4, "C": 8, "R": 3, "S": 3, "groups": 1}, {"K": 8, "C": 8, "R": 3, "S": 3, "groups": 8},
          {"K": 10, "C": 40, "R": 1, "S": 1, "groups": 1}, {"K": 64, "C": 64, "R": 3, "S": 3, "groups": 1},
          {"K": 16, "C": 3, "R": 3, "S": 3, "groups": 1}, {"K": 12, "C": 12, "R": 3, "S": 3, "groups": 4}]


def hw(bits):
    h = copy.deepcopy(load_hardware())
    h["x2"]["cell_bits"] = bits
    return h


@pytest.mark.parametrize("bits", [1, 4])
@pytest.mark.parametrize("a", SHAPES)
def test_fast_model_equals_numpy_and_the_packer(bits, a):
    rng = np.random.default_rng(len(SHAPES) * bits + a["K"])
    W = rng.integers(-128, 128, (a["K"], a["C"] // a["groups"], a["R"], a["S"]))
    pkg = xp.pack_layer("t", a, W, hw(bits))
    g, taps, _ = chip_x2.layer_shape(a)
    X = rng.integers(0, 256, (300, g, taps))
    y = F.layer_sums(pkg, X)
    assert np.array_equal(y, xp.reference(W, X, a))
    assert np.array_equal(y[:7], xp.run_layer(pkg, X[:7])[0])


@pytest.mark.parametrize("a", SHAPES[:4])
def test_fast_model_equals_the_chip_bytes(a):
    rng = np.random.default_rng(a["C"])
    W = rng.integers(-128, 128, (a["K"], a["C"] // a["groups"], a["R"], a["S"]))
    pkg = xp.pack_layer("t", a, W, hw(1))
    g, taps, _ = chip_x2.layer_shape(a)
    assert F.check_against_bytes(pkg, rng.integers(0, 256, (6, g, taps)), np.array([0, 3, 5]))


def test_a_wrong_cell_is_seen():
    a = SHAPES[2]
    rng = np.random.default_rng(9)
    W = rng.integers(-128, 128, (a["K"], a["C"], 1, 1))
    pkg = xp.pack_layer("t", a, W, hw(1))
    X = rng.integers(1, 256, (20, 1, a["C"]))
    good = F.layer_sums(pkg, X)
    bad = copy.deepcopy(pkg)
    r, c = np.argwhere(np.asarray(bad.cells[0]) == 1)[0]
    bad.cells[0] = np.array(bad.cells[0])
    bad.cells[0][r, c] = 0                                                       # one cell RESET by mistake
    assert not np.array_equal(F.layer_sums(bad, X), good)


def test_unsupported_ops_are_listed():
    import x2c.commands.deploy as DT
    g = NS(ops=[NS(type="CONV_2D"), NS(type="HARD_SWISH"), NS(type="ADD"), NS(type="HARD_SWISH")])
    assert DT.unsupported(g) == {"HARD_SWISH": 2}



def test_real_yolo26n_deploy_and_run(tmp_path):
    """About 5 minutes: only with X2C_SLOW=1 (and the file + ai-edge-litert)."""
    path = yolo_full_int8_file()
    if path is None or os.environ.get("X2C_SLOW") != "1":
        pytest.skip("set X2C_SLOW=1 with yolo26n_full_integer_quant.tflite present")
    pytest.importorskip("ai_edge_litert")
    import x2c.commands.deploy as DT
    import x2c.commands.deploy as R
    assert DT.main_tflite(["--tflite", str(path), "--name", "y", "--out", str(tmp_path / "y")]) == 0
    assert R.main_run([str(tmp_path / "y"), "--random", "3"]) == 0


@pytest.mark.parametrize("bits", [1, 4])
def test_counts_are_clamped_at_the_x2_ceiling_like_the_packer(bits):
    """Packages never reach the ceiling (the packer sizes TDC_TIME_OUT for the worst count), so force a low one:
    the fast model must clamp exactly where the X2 model does."""
    import dataclasses
    a = SHAPES[3]
    rng = np.random.default_rng(11)
    W = rng.integers(-128, 128, (a["K"], a["C"], a["R"], a["S"]))
    pkg = dataclasses.replace(xp.pack_layer("t", a, W, hw(bits)), required_tdc_time_out=1)     # ceiling 511
    g, taps, _ = chip_x2.layer_shape(a)
    X = rng.integers(200, 256, (5, g, taps))                                                   # big inputs: counts > 255
    y = F.layer_sums(pkg, X)
    assert np.array_equal(y, xp.run_layer(pkg, X)[0])
    assert not np.array_equal(y, xp.reference(W, X, a))                                        # the clamp really acted


# ====================================================================================================
# test_x2_golden.py: Phase 2: X2 golden model, checked against real Icarus logs of the BM Labs behavioral model.
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__x2_golden = ROOT / "tests" / "fixtures" / "x2_check"
CFG = X2Config(target_set1=100, target_set2=200, target_reset1=10, target_reset2=30, tdc_time_out=62)


# ---------------------------------------------------------------- unit tests
def test_ceiling_formula():
    assert X2Config().ceiling == 255
    assert X2Config(tdc_time_out=32).ceiling == 0x20FF
    assert X2Config(tdc_time_out=63).ceiling == 0x3FFF
    assert X2Config(tdc_time_out=127).ceiling == 0x3FFF  # only bits [5:0] count


def test_config_rejects_values_that_do_not_fit():
    with pytest.raises(ValueError):
        X2Config(tdc_time_out=128)


def test_read_set_reset_and_readback():
    g = X2Golden(CFG)
    assert g.command(MODE_READ, 0, 0, 5) == [Result(MODE_READ, 0, 0x0E23 + 5, True)]
    # SET level = midpoint(100, 200) + pwm = 150 + 2; readback uses the previous READ pwm (5)
    assert g.command(MODE_SET, 0, 0, 2) == [Result(MODE_SET, 0, 152 + 5, True)]
    assert g.state[0][0] == 1
    assert g.command(MODE_RESET, 0, 0, 0) == [Result(MODE_RESET, 0, 20 + 5, True)]
    assert g.state[0][0] == 0


def test_compute_is_binary_dot_product_and_ignores_level():
    g = X2Golden(CFG)
    g.program_weights([[1, 0], [1, 1]])
    out = g.matvec([10, 20], cols=[0, 1])
    assert [(r.col, r.count, r.last) for r in out] == [(0, 30, False), (1, 20, True)]


def test_compute_saturates_at_ceiling():
    g = X2Golden(X2Config())  # ceiling 255
    g.program_weights([[1], [1]])
    assert g.matvec([200, 100], cols=[0])[0].count == 255


def test_stream_rules_duplicate_row_and_cancel():
    g = X2Golden(CFG)
    g.program_weights([[1]])
    assert g.command(MODE_COMPUTE, 0, 0, 7, False) == []
    assert g.command(MODE_COMPUTE, 0, 0, 9, True)[0].count == 9      # later pwm wins
    g.command(MODE_COMPUTE, 0, 0, 50, False)
    g.command(MODE_READ, 0, 0, 0)                                    # cancels the stream
    assert g.s_rows == set()


def test_more_columns_than_rows_repeats_last_row():
    beats = X2Golden(CFG).matvec_beats([None, 4], cols=[3, 1, 2])
    assert [(b[1], b[2], b[3], b[4]) for b in beats] == [(1, 3, 4, False), (1, 1, 4, False), (1, 2, 4, True)]


def test_weights_must_be_binary():
    with pytest.raises(ValueError):
        X2Golden(CFG).program_weights([[2]])


def test_result_packing_roundtrip():
    r = Result(MODE_COMPUTE, 17, 12345, False)
    assert unpack_result(r.packed()) == r
    assert r.packed() < (1 << 21)


# ---------------------------------------------------------------- replay
def _logs():
    return {sc.name: (sc, (FIX__x2_golden / f"{sc.name}.sim.txt").read_text()) for sc in all_scenarios()}


def test_fixture_matches_scenarios():
    man = json.loads((FIX__x2_golden / "MANIFEST.json").read_text())
    assert man["behavioral_model"].endswith("sky130_bmlabs_reram__cim32x32.sv")
    for name, (sc, text) in _logs().items():
        _, _, done = parse_log(text)
        assert done and done["beats"] == len(sc.beats), name


@pytest.mark.parametrize("name", [sc.name for sc in all_scenarios()])
def test_golden_reproduces_simulator(name):
    sc, text = _logs()[name]
    rep = compare(sc, text)
    assert rep["pass"], rep["mismatches"][:3] or rep["bench_problems"]


def test_binary_matmul_numeric_check():
    sc, text = _logs()["binary_matmul_32x32"]
    n = compare(sc, text)["numeric_check"]
    assert n["ok"] and n["values"] == 128


# ---------------------------------------------------------------- planted bugs
class UsesAllRows(X2Golden):            # compute ignores the cell state
    def command(self, mode, row, col, pwm, last=False, all_cols=False):
        saved = self.state
        if mode == MODE_COMPUTE and last:
            self.state = [[1] * self.cols for _ in range(self.rows)]
        try:
            return super().command(mode, row, col, pwm, last, all_cols)
        finally:
            self.state = saved


class NoClamp(X2Golden):
    def clamp(self, raw):
        return raw


class ClampOffByOne(X2Golden):
    def clamp(self, raw):
        return min(raw, self.cfg.ceiling - 1)


class NoCancel(X2Golden):
    def _clear_stream(self):
        if not hasattr(self, "s_rows"):
            super()._clear_stream()


class ReadbackUsesOwnPwm(X2Golden):
    def command(self, mode, row, col, pwm, last=False, all_cols=False):
        if mode in (MODE_SET, MODE_RESET):
            self.previous_read_pwm = pwm
        return super().command(mode, row, col, pwm, last, all_cols)


class FirstPwmWins(X2Golden):
    def command(self, mode, row, col, pwm, last=False, all_cols=False):
        if mode == MODE_COMPUTE and row in self.s_pwm:
            pwm = self.s_pwm[row]
        return super().command(mode, row, col, pwm, last, all_cols)


class MidpointNoHalving(X2Golden):
    def _programmed_level(self, set_cell, pwm):
        a, b = ((self.cfg.target_set1, self.cfg.target_set2) if set_cell
                else (self.cfg.target_reset1, self.cfg.target_reset2))
        return (a + b + pwm) & 0x3FFF


class LastFlagOnFirst(X2Golden):
    def command(self, *a, **k):
        res = super().command(*a, **k)
        return [r._replace(last=(i == 0)) for i, r in enumerate(res)]


class ColumnsInBeatOrder(X2Golden):
    def command(self, mode, row, col, pwm, last=False, all_cols=False):
        order = list(dict.fromkeys(list(getattr(self, "_order", [])) + [col]))
        self._order = order
        res = super().command(mode, row, col, pwm, last, all_cols)
        if mode == MODE_COMPUTE and last and not all_cols and len(res) > 1:
            by = {r.col: r for r in res}
            res = [by[c]._replace(last=False) for c in order if c in by]
            res[-1] = res[-1]._replace(last=True)
        if mode != MODE_COMPUTE or last:
            self._order = []
        return res


MUTANTS = [UsesAllRows, NoClamp, ClampOffByOne, NoCancel, ReadbackUsesOwnPwm, FirstPwmWins,
           MidpointNoHalving, LastFlagOnFirst, ColumnsInBeatOrder]


@pytest.mark.parametrize("mutant", MUTANTS, ids=lambda m: m.__name__)
def test_planted_bug_is_caught(mutant):
    caught_by = [name for name, (sc, text) in _logs().items() if not compare(sc, text, mutant)["pass"]]
    assert caught_by, f"{mutant.__name__} was not caught by any scenario"


# ---------------------------------------------------------------- live simulation
def test_live_simulation_x2_golden(tmp_path):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("iverilog not on PATH (expected on Windows; run x2c sim x2 --sim in Ubuntu)")
    from x2c.chip.flow import INPUT_FILES, ChipRepo, ChipRepoError
    try:
        repo = ChipRepo()
    except ChipRepoError as e:
        pytest.skip(str(e))
    if not (repo.root / INPUT_FILES["x2_behavioral"]).is_file():
        pytest.skip("X2 behavioral model missing (submodule not checked out)")
    import x2c.commands.sim as run_x2_check
    assert run_x2_check.main_x2(["--sim", "--out", str(tmp_path)]) == 0
    for sc in all_scenarios():
        assert (tmp_path / f"{sc.name}.sim.txt").read_text() == (FIX__x2_golden / f"{sc.name}.sim.txt").read_text()


def test_fixture_was_recorded_from_this_model_version():
    """If the chip repo's X2 model changes, the bundled logs are stale: say so instead of passing."""
    from x2c.chip.flow import INPUT_FILES, ChipRepo, ChipRepoError, lf_sha256
    try:
        repo = ChipRepo()
    except ChipRepoError as e:
        pytest.skip(str(e))
    if not (repo.root / INPUT_FILES["x2_behavioral"]).is_file():
        pytest.skip("X2 behavioral model missing (submodule not checked out)")
    man = json.loads((FIX__x2_golden / "MANIFEST.json").read_text())
    assert lf_sha256(repo.read_bytes(INPUT_FILES["x2_behavioral"])) == man["behavioral_model_lf_sha256"], \
        "chip repo has a different X2 model than the bundled logs: re-run x2c sim x2 --sim"


# ====================================================================================================
# test_x2_layer_e2e.py: x2c sim layers: real layer shapes end to end (4-bit in Python with the ASSUMED cell rule; 1-bit simulated, Ubuntu).
# ====================================================================================================
sys.path.insert(0, str(ROOT))


SHAPES__x2_layer_e2e = ["16,3,3,3,1", "16,16,3,3,16", "24,16,1,1,1", "10,32,1,1,1"]


def test_4bit_layers_are_exact_in_python(tmp_path):
    argv = sum([["--shape", s] for s in SHAPES__x2_layer_e2e], []) + ["--out", str(tmp_path)]
    assert le.main_layers(argv) == 0
    rep = json.loads((tmp_path / "report.json").read_text())
    assert rep["all_exact"] and len(rep["rows"]) == 4
    assert all(r["bits4"]["exact"] and r["bits4"]["cell_rule"].startswith("ASSUMED") for r in rep["rows"])
    assert [r["bits4"]["tiles"] for r in rep["rows"]] == [2, 6, 3, 2] and [r["bits1"]["tiles"] for r in rep["rows"]] == [8, 8, 12, 5]


def test_weights_are_seeded_and_replaceable(tmp_path):
    import numpy as np
    a = {"K": 4, "C": 2, "R": 1, "S": 1, "groups": 1}
    w1, x1 = le.data("L", a, 2)
    w2, x2 = le.data("L", a, 2)
    assert (w1 == w2).all() and (x1 == x2).all()
    np.savez(tmp_path / "w.npz", L=np.ones((4, 2, 1, 1), dtype=np.int64))
    w3, _ = le.data("L", a, 2, np.load(tmp_path / "w.npz"))
    assert (w3 == 1).all()


def test_too_big_layers_are_skipped_not_hidden(tmp_path):
    assert le.main_layers(["--shape", "24,16,1,1,1", "--max-tiles", "4", "--sim", "--out", str(tmp_path)]) == 0 if shutil.which("iverilog") \
        else le.main_layers(["--shape", "24,16,1,1,1", "--max-tiles", "4", "--out", str(tmp_path)]) == 0
    row = json.loads((tmp_path / "report.json").read_text())["rows"][0]
    assert "skipped" in row["bits1"]


def test_real_ir_layers():
    pytest.importorskip("x2c.inputs.sources")
    try:
        layers = le.layers_from_ir()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"BMsemi_Model not available: {e}")
    assert len(layers) == 17 and "features_0_0" in layers


def test_live_simulation_x2_layer_e2e(tmp_path):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("iverilog not on PATH (expected on Windows; run x2c sim layers --sim in Ubuntu)")
    assert le.main_layers(["--sim", "--shape", "10,32,1,1,1", "--out", str(tmp_path)]) == 0
    row = json.loads((tmp_path / "report.json").read_text())["rows"][0]
    assert row["bits1"]["alternate"]["pass"] and row["bits1"]["latency_cut_percent"] > 40


# ====================================================================================================
# test_x2_pack.py: Step 1 of the flow: X2 packing (weights -> cells, command stream, recombination).
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__x2_pack = ROOT / "tests" / "fixtures" / "x2_pack"


@pytest.fixture(scope="module")
def hw4():
    hw = load_hardware()
    if not has_chip(hw):
        pytest.skip("hardware_config.json is the old 0.1 file: run x2c chip config")
    return hw


@pytest.fixture(scope="module")
def hw1__x2_pack(hw4):
    h = copy.deepcopy(hw4); h["x2"]["cell_bits"] = 1
    return h


@pytest.mark.parametrize("bits", [4, 1])
def test_every_int8_weight_rebuilds_exactly(hw4, bits):
    hw = copy.deepcopy(hw4); hw["x2"]["cell_bits"] = bits
    w = np.arange(-128, 128).reshape(-1, 1)
    cols = xp.weight_columns(w, hw)
    assert cols.shape == (256, chip_x2.cells_per_weight(hw)) and cols.min() >= 0 and cols.max() < (1 << bits)
    back = sum(s * scale * cols[:, i] for i, (s, _, scale) in enumerate(xp.digits(hw)))
    assert np.array_equal(back, w[:, 0])


@pytest.mark.parametrize("layer", list(rc.LAYERS))
@pytest.mark.parametrize("cells", ["4-bit", "1-bit"])
@pytest.mark.parametrize("seed", [1, 7, 42])
def test_packed_layer_equals_numpy(hw4, hw1__x2_pack, layer, cells, seed):
    hw = hw4 if cells == "4-bit" else hw1__x2_pack
    a, W, X = rc.make_data(layer, 3, seed)
    pkg = xp.pack_layer(layer, a, W, hw)
    y, st = xp.run_layer(pkg, X)
    assert np.array_equal(y, xp.reference(W, X, a))
    assert pkg.tiles == chip_x2.layer_tiles(a, hw)              # same placement as the partition
    assert st["computes"] == pkg.tiles * 3 * -(-8 // pkg.input_split_bits)


@pytest.mark.parametrize("wval", [-128, 127])
def test_extreme_weights_and_inputs(hw4, wval):
    a = {"K": 4, "C": 32, "R": 1, "S": 1, "groups": 1}              # all 32 rows used
    W, X = np.full((4, 32, 1, 1), wval), np.full((2, 1, 32), 255)
    pkg = xp.pack_layer("x", a, W, hw4)
    assert pkg.input_split_bits == 4
    assert np.array_equal(xp.run_layer(pkg, X)[0], xp.reference(W, X, a))


def test_8bit_inputs_on_4bit_cells_are_refused_when_they_could_saturate(hw4):
    a = {"K": 2, "C": 32, "R": 1, "S": 1, "groups": 1}
    W = np.full((2, 32, 1, 1), -128)        # magnitude 128 -> high digit 8 in all 32 rows: 32 x 8 x 255 = 65280
    with pytest.raises(ValueError, match="14-bit result"):
        xp.pack_layer("x", a, W, hw4, input_split_bits=8)
    assert xp.pack_layer("x", a, W, hw4).max_count == 32 * 8 * 15  # two 4-bit slices: 3840, fits


def test_required_tdc():
    assert xp.required_tdc(255) == 0 and xp.required_tdc(256) == 1 and xp.required_tdc(7200) == 28
    assert xp.required_tdc(16383) == 63 and xp.required_tdc(16384) is None


def test_1bit_stream_uses_only_chip_commands_and_4bit_uses_write_level(hw4, hw1__x2_pack):
    a, W, X = rc.make_data("pw", 1, 3)
    one = xp.program_commands(xp.pack_layer("pw", a, W, hw1__x2_pack), 0)
    four = xp.program_commands(xp.pack_layer("pw", a, W, hw4), 0)
    assert {c[0] for c in one} <= {xp.MODE_SET, xp.MODE_RESET}
    assert {c[0] for c in four} == {xp.WRITE_LEVEL}


def test_reprogramming_only_touches_changed_cells(hw1__x2_pack):
    a, W, X = rc.make_data("pw", 1, 3)
    pkg = xp.pack_layer("pw", a, W, hw1__x2_pack)
    assert xp.program_commands(pkg, 1, pkg.cells[1]) == []
    diff = int((pkg.cells[1] != pkg.cells[0]).sum())
    assert len(xp.program_commands(pkg, 1, pkg.cells[0])) == diff


def test_bad_inputs_are_rejected(hw4):
    a = rc.attrs("pw")
    with pytest.raises(ValueError):
        xp.pack_layer("pw", a, np.full((16, 8, 1, 1), 200), hw4)          # not INT8
    with pytest.raises(ValueError):
        xp.pack_layer("pw", a, np.zeros((16, 9, 1, 1)), hw4)              # wrong shape
    with pytest.raises(ValueError):
        xp.input_slices(np.array([256]), 4)                               # not uint8


@pytest.mark.parametrize("layer", list(rc.LAYERS))
def test_bm_x2_model_logs_rebuild_numpy(hw1__x2_pack, layer):
    """Replays the Icarus logs of the BM Labs X2 model running the 1-bit stream (recorded with --sim, 2 positions)."""
    i = list(rc.LAYERS).index(layer)
    a, W, X = rc.make_data(layer, 2, 2026 + i)
    pkg = xp.pack_layer(layer, a, W, hw1__x2_pack)
    beats, plan = rc.stream_for_sim(pkg, X)
    results, failures, done = parse_log((FIX__x2_pack / f"pack_{layer}.sim.txt").read_text())
    assert failures == [] and done["beats"] == len(beats)
    y = rc.rebuild_from_results(pkg, X, plan, results, hw1__x2_pack["x2"]["cols"])
    assert np.array_equal(y, xp.reference(W, X, a))


def test_live_simulation_x2_pack(tmp_path):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("iverilog not on PATH (expected on Windows; run x2c sim pack --sim in Ubuntu)")
    assert rc.main_pack(["--sim", "--out", str(tmp_path)]) == 0


# ====================================================================================================
# test_x2_recombine.py: The fabric recombiner (x2_acc_step operator + x2_recombiner design).
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__x2_recombine = ROOT / "tests" / "fixtures" / "x2_recombine"


@pytest.fixture(scope="module")
def hws__x2_recombine():
    hw4 = load_hardware()
    if not has_chip(hw4):
        pytest.skip("hardware_config.json is the old 0.1 file: run x2c chip config")
    hw1 = copy.deepcopy(hw4); hw1["x2"]["cell_bits"] = 1
    return hw4, hw1


@pytest.fixture(scope="module")
def all_cases(hws__x2_recombine):
    return list(rr.cases(*hws__x2_recombine, 2, 2026))


def test_operator_spec_and_golden():
    s = OPS["x2_acc_step"]
    assert s["inputs"] == {"acc_in": 32, "count": 14, "shift": 4, "neg": 1} and s["output"] == ("acc_out", 32)
    g = golden_x2_acc_step(np.array([10, 2**31 - 1, -(2**31)]), np.array([3, 1, 1]), np.array([2, 0, 0]), np.array([1, 0, 1]))
    assert list(g) == [10 - 12, -(2**31), 2**31 - 1]                       # wraps like 32-bit hardware
    v = vectors_for("x2_acc_step")
    assert len(v["acc_in"]) == 636 and v["count"].max() <= 16383 and v["shift"].max() <= 15


def test_eval_parser_reads_bits_and_decimal_forms():
    out = ("Eval result: \\acc_out = 32'11111111111111111111111111111110.\n"
           "Eval result: \\acc_out = 2147483647.\n"
           "Eval result: \\y = 8'00000101.\n")
    assert parse_eval_results(out, 32) == [("32", "1" * 31 + "0"), ("32", "0" + "1" * 31), ("8", "00000101")]


def test_eight_cases_cover_both_count_sources(all_cases):
    labels = [(k, label) for k, label, *_ in all_cases]
    assert len(labels) == 8 and sum("BM X2 log" in l for _, l in labels) == 4


@pytest.mark.parametrize("i", range(8))
def test_steps_rebuild_numpy(all_cases, i):
    k, label, pkg, X, ref, counts = all_cases[i]
    steps = [xp.recombine_steps(pkg, counts[p]) for p in range(X.shape[0])]
    assert np.array_equal(rr.python_model(steps), ref), (k, label)
    shifts = {s for per in steps for st in per for _, s, _ in st}
    assert shifts <= ({0, 4, 8, 12} if label.startswith("4") else set(range(8)))


@pytest.mark.parametrize("i", range(8))
def test_recorded_recombiner_rtl_logs(all_cases, i):
    k, label, pkg, X, ref, counts = all_cases[i]
    tag = f"{k}_{label.split()[0].replace('-', '')}"
    vals, done = rr.parse_acc((FIX__x2_recombine / f"{tag}.log").read_text())
    assert done == ref.size and np.array_equal(np.array(vals).reshape(ref.shape), ref), (k, label)


def test_a_wrong_step_is_caught(all_cases):
    k, label, pkg, X, ref, counts = all_cases[0]
    steps = [xp.recombine_steps(pkg, counts[p]) for p in range(X.shape[0])]
    c, s, n = steps[0][0][0]
    steps[0][0][0] = (c, s, 1 - n)                                       # flip one sign
    assert not np.array_equal(rr.python_model(steps), ref) or c == 0


def test_live_simulation_x2_recombine(tmp_path):
    if not (shutil.which("iverilog") and shutil.which("vvp")):
        pytest.skip("iverilog not on PATH (expected on Windows; run x2c sim recombine --sim in Ubuntu)")
    assert rr.main_recombine(["--sim", "--out", str(tmp_path)]) == 0


# ====================================================================================================
# test_x2_schedule.py: The X2 tile schedule (compiler/x2.py) and A1 choosing it (agents/mapping_agent.py).
# ====================================================================================================
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))


FIX__x2_schedule = ROOT / "tests" / "fixtures" / "x2_engine"


@pytest.fixture(scope="module")
def hw__x2_schedule():
    h = load_hardware()
    if "rows" not in h.get("x2", {}):
        pytest.skip("hardware_config.json has no chip X2")
    return h


def plan_of(g, hw__x2_schedule):
    return propose_partition_baseline(g, hw__x2_schedule)


# ------------------------------------------------------------ calibration
def test_cost_model_refits_from_the_engine_simulations():
    import x2c.commands.sim as ec
    hw1 = load_hardware()
    hw1 = copy.deepcopy(hw1); hw1["x2"]["cell_bits"] = 1
    rows, meas = [], []
    for k, pkg, X, ref, cfg in ec.cases__engine1(hw1, 2, 2026):
        text, _, _ = ec.script(pkg, X, cfg)
        b = [l.split() for l in text.splitlines() if l.startswith("B ")]
        prog = sum(1 for f in b if f[1] in ("0", "3"))
        beats = sum(1 for f in b if f[1] == "2")
        mvms = sum(1 for f in b if f[1] == "2" and f[5] == "1")
        rows.append([prog, mvms, beats])
        meas.append(int((FIX__x2_schedule / f"engine_{k}.log").read_text().split("DONE")[1].split()[2]))
    coef, *_ = np.linalg.lstsq(np.array(rows, float), np.array(meas, float), rcond=None)
    assert len(rows) == 4 and abs(np.array(rows, float) @ coef - meas).max() < 5
    assert abs(coef[0] - xs.PROGRAM_CMD) < 5 and abs(coef[1] - xs.MVM) < 5 and abs(coef[2] - xs.BEAT) < 0.5


def test_tile_costs_come_from_the_placement(hw__x2_schedule):
    chip = plan_of(mini(), hw__x2_schedule)["chip"]
    costs = xs.tile_costs(chip, hw__x2_schedule)
    for k, v in chip["layers"].items():
        assert sum(c["cells"] for c in costs[k]) == v["cells"]
        assert all(c["program"] == c["cells"] * xs.PROGRAM_CMD and c["compute"] == v["mvms_per_tile"] * (xs.MVM + xs.BEAT * c["rows"])
                   for c in costs[k])


def test_dependencies_look_through_non_x2_nodes(hw__x2_schedule):
    g = mini()
    assert xs.x2_deps(g, plan_of(g, hw__x2_schedule)["chip"]["layers"]) == {"c0": [], "dw1": ["c0"], "pw1": ["dw1"], "pw2": ["c0", "pw1"], "fc": ["pw2"]}


# ------------------------------------------------------------ validator
def test_latency_by_hand(hw__x2_schedule):
    """Two streamed layers c0 (2 tiles) then dw1 on the mini graph, one block: nothing overlaps, latency = the plain sum."""
    g = mini(); chip = plan_of(g, hw__x2_schedule)["chip"]
    costs = xs.tile_costs(chip, hw__x2_schedule)
    errs, m = xs.validate_schedule(g, chip, hw__x2_schedule, xs.materialize(g, chip, hw__x2_schedule, [], "single_block"))
    total = sum(c["program"] + c["compute"] for k in costs for c in costs[k])
    assert errs == [] and m["latency_cycles"] == total and m["hidden_by_overlap_cycles"] == 0 and m["runs_on_built_x2_engine"]
    # two blocks: c0 tile 0 on block 0, tile 1 on block 1 -> both program at t=0 and compute in parallel
    sched = xs.materialize(g, chip, hw__x2_schedule, [], "round_robin")
    _, m2 = xs.validate_schedule(g, chip, hw__x2_schedule, sched)
    c = costs["c0"]
    assert sched["tiles"][:2] == [["c0", 0, 0], ["c0", 1, 1]]
    assert m2["latency_cycles"] < total and m2["blocks_used"] == 2 and not m2["runs_on_built_x2_engine"]
    assert max(c[0]["program"] + c[0]["compute"], c[1]["program"] + c[1]["compute"]) <= m2["latency_cycles"]


def _good(g, hw__x2_schedule):
    chip = plan_of(g, hw__x2_schedule)["chip"]
    return chip, xs.materialize(g, chip, hw__x2_schedule, [], "earliest_free")


@pytest.mark.parametrize("label,edit,msg", [
    ("not an object", lambda s: "x", "must be an object"),
    ("resident not a list", lambda s: dict(s, resident="c0"), "resident must be a list"),
    ("tiles not a list", lambda s: dict(s, tiles=None), "schedule.tiles must be a list"),
    ("duplicate tile", lambda s: dict(s, tiles=s["tiles"] + [s["tiles"][0]]), "scheduled twice"),
    ("missing tile", lambda s: dict(s, tiles=s["tiles"][:-1]), "never scheduled"),
    ("no such block", lambda s: dict(s, tiles=[[l, t, 7] for l, t, b in s["tiles"]]), "does not exist"),
    ("no such tile", lambda s: dict(s, tiles=s["tiles"] + [["c0", 99, 0]]), "no tile 99"),
    ("bad entry", lambda s: dict(s, tiles=s["tiles"] + [["c0", "0", True]]), "must be [layer, tile_index, block]"),
    ("dependency order", lambda s: dict(s, tiles=s["tiles"][2:] + s["tiles"][:2]), "before every tile"),
    ("resident differs from the plan", lambda s: dict(s, resident=["c0"]), "differs from the plan"),
])
def test_validator_rejects(hw__x2_schedule, label, edit, msg):
    g = mini(); chip, s = _good(g, hw__x2_schedule)
    errs, m = xs.validate_schedule(g, chip, hw__x2_schedule, edit(copy.deepcopy(s)))
    assert m is None and any(msg in e for e in errs), (label, errs)


def test_resident_blocks_cannot_also_stream(hw__x2_schedule):
    g = with_small_layer(); plan = plan_of(g, hw__x2_schedule)
    chip = chip_view(g, hw__x2_schedule, plan["assignments"], ["c0"])
    s = xs.materialize(g, chip, hw__x2_schedule, ["c0"], "single_block")
    assert xs.validate_schedule(g, chip, hw__x2_schedule, s)[0] == []
    s["tiles"] = [[l, t, 0] for l, t, b in s["tiles"]]                      # everything on the resident block
    assert any("resident tile and are also used" in e for e in xs.validate_schedule(g, chip, hw__x2_schedule, s)[0])


def test_resident_filling_every_block_while_streaming_is_illegal(hw__x2_schedule):
    g = with_small_layer(); plan = plan_of(g, hw__x2_schedule)
    chip = chip_view(g, hw__x2_schedule, plan["assignments"], ["c0", "pw1"])
    s = {"resident": ["c0", "pw1"], "tiles": [[l, t, (0 if l == "c0" else 1 if l == "pw1" else 1)] for l, t, b in
                                              xs.materialize(g, chip, hw__x2_schedule, [], "single_block")["tiles"]]}
    errs = xs.validate_schedule(g, chip, hw__x2_schedule, s)[0]
    assert any("fill all 2 blocks" in e for e in errs) or any("also used" in e for e in errs)


# ------------------------------------------------------------ code's own search
@pytest.mark.parametrize("make", [mini, with_small_layer])
def test_best_is_never_worse_than_any_candidate(hw__x2_schedule, make):
    g = make(); chip = plan_of(g, hw__x2_schedule)["chip"]
    best, bm, tried = xs.best_schedule(g, chip, hw__x2_schedule)
    lat = []
    for res in xs.resident_options(chip, hw__x2_schedule):
        for pol in xs.POLICIES:
            e, m = xs.validate_schedule(g, dict(chip, resident=res), hw__x2_schedule, xs.materialize(g, chip, hw__x2_schedule, res, pol))
            assert e == []
            lat.append(m["latency_cycles"])
    assert tried == len(lat) and bm["latency_cycles"] == min(lat)


def test_with_a_one_tile_layer_streaming_both_blocks_beats_keeping_it_resident(hw__x2_schedule):
    g = with_small_layer(); chip = plan_of(g, hw__x2_schedule)["chip"]
    assert chip["resident"] == ["c0"] and xs.resident_options(chip, hw__x2_schedule) == [[], ["c0"], ["pw1"]]
    _, today = xs.validate_schedule(g, chip, hw__x2_schedule, xs.materialize(g, chip, hw__x2_schedule, ["c0"], "single_block"))
    best, bm, _ = xs.best_schedule(g, chip, hw__x2_schedule)
    assert best["resident"] == [] and bm["latency_cycles"] < today["latency_cycles"]
    assert bm["program_cycles_per_inference_upper"] > today["program_cycles_per_inference_upper"]     # more programming, less latency
    assert not today["runs_on_built_x2_engine"]                     # even today's plan needs both blocks (one holds c0)


# ------------------------------------------------------------ A1
class Scripted:
    def __init__(self, sched):
        self.sched = sched

    def start(self, goal, schemas, system_prompt=None):
        self.prompt, self.schemas = system_prompt, schemas
        return Action("tool_calls", calls=[("describe_graph", {})])

    def send_tool_results(self, results, force_final=False):
        name, res = results[0]
        if name == "describe_graph":
            return Action("tool_calls", calls=[("propose_assignment", {"targets": {n["name"]: n["allowed_targets"][0] for n in res["nodes"]}})])
        if name == "propose_assignment" and self.sched is not None:
            return Action("tool_calls", calls=[("describe_schedule", {})])
        if name == "describe_schedule":
            self.described = res
            return Action("tool_calls", calls=[("propose_schedule", self.sched)])
        if name == "propose_schedule":
            self.verdict = res
        return Action("final", text="done")


@pytest.mark.parametrize("sched,source", [
    (None, "code_best (llm proposed no schedule)"),
    ({"resident": ["c0"], "policy": "single_block"}, "code_best (llm schedule legal but"),
    ({"resident": [], "policy": "round_robin"}, "llm_validated"),
    ({"resident": ["ghost"]}, "code_best (llm schedule rejected)"),
    ({"resident": [], "tiles": [["c0", 0, 0]]}, "code_best (llm schedule rejected)"),
])
def test_a1_keeps_only_a_legal_schedule_that_is_as_fast_as_code(hw__x2_schedule, tmp_path, sched, source):
    g = with_small_layer()
    llm = Scripted(sched)
    out = run_mapping_agent(llm, g, hw__x2_schedule, log_path=str(tmp_path / "l.jsonl"))
    s = out["schedule"]
    assert s["source"].startswith(source), s["source"]
    assert validate_partition(g, out["final_plan"], hw__x2_schedule) == []
    assert out["final_plan"]["chip"]["resident"] == s["resident"] == []            # the plan follows the chosen schedule
    assert s["metrics"]["latency_cycles"] == s["code_best"]["metrics"]["latency_cycles"] < s["today"]["metrics"]["latency_cycles"]
    assert s["latency_reduction_vs_today_percent"] > 20 and "NOT silicon" in s["evidence_level"] and s["assumptions"]
    assert "describe_schedule" in llm.prompt and any(x["name"] == "propose_schedule" for x in llm.schemas)
    if sched is not None:
        assert "today" in llm.described and all("tiles" in L for L in llm.described["layers"])


def test_describe_schedule_does_not_leak_code_best(hw__x2_schedule, tmp_path):
    llm = Scripted({"resident": [], "policy": "round_robin"})
    run_mapping_agent(llm, with_small_layer(), hw__x2_schedule, log_path=str(tmp_path / "l.jsonl"))
    assert "best" not in str(sorted(llm.described))


def test_schedule_tools_need_a_legal_assignment_and_a_chip(hw__x2_schedule):
    s = _Session(mini(), hw__x2_schedule)
    assert "propose a legal assignment first" in s.call("describe_schedule", {})["error"]
    assert "propose a legal assignment first" in s.call("propose_schedule", {"resident": []})["error"]
    assert "unknown arguments" in s.call("propose_schedule", {"resident": [], "rm": 1})["error"]
    old = copy.deepcopy(hw__x2_schedule)
    for k in ("rows",):
        old["x2"].pop(k)
    s2 = _Session(mini(), old)
    assert "no chip X2" in s2.call("describe_schedule", {})["error"]


def test_real_tiny_mobilenetv2(hw__x2_schedule, tmp_path):
    pytest.importorskip("x2c.inputs.sources")
    from x2c.agents.llm import MockMappingLLM
    from x2c.compiler.ir import build_ir_from_compiler_graph
    from x2c.inputs.sources import ReadOnlyRepo
    from x2c.inputs.schemas import compiler_v2_workload
    try:
        repo = ReadOnlyRepo()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"BMsemi_Model not available: {e}")
    g = build_ir_from_compiler_graph(repo, compiler_v2_workload(repo))
    out = run_mapping_agent(MockMappingLLM(), g, hw__x2_schedule, log_path=str(tmp_path / "l.jsonl"))
    s = out["schedule"]
    assert validate_partition(g, out["final_plan"], hw__x2_schedule) == [] and out["final_plan"]["totals"]["x2_tiles"] == 24
    assert s["metrics"]["tiles"] == out["final_plan"]["chip"]["totals"]["tiles"]
    assert s["metrics"]["latency_cycles"] <= s["today"]["metrics"]["latency_cycles"]
    assert s["code_best"]["metrics"]["latency_cycles"] == s["metrics"]["latency_cycles"]


# ====================================================================================================
# test_public_graphs.py: The deployment path on PUBLIC stand-in graphs (tests/fixtures/ir_public/, written by tools/make_public_fixtures.py).
# ====================================================================================================
PUB = ROOT / "tests" / "fixtures" / "ir_public"
CASES = {"mobilenetv2": ("invres_net", []), "mnist": ("edge5x5", ["--synthetic"]), "deepgate": ("mlp_chain", ["--synthetic"])}


def test_fixtures_are_reproducible_and_hold_no_private_data(tmp_path):
    from tools import make_public_fixtures as M
    for name, fn in M.GRAPHS.items():
        committed = (PUB / f"{name}.json").read_text(encoding="utf-8")
        assert json.loads(committed) == json.loads(json.dumps(fn()))          # regenerated == committed
        low = committed.lower()
        assert "bmsemi" not in low and "repo_commit" not in low and "projects/" not in low


def test_module_kinds_on_the_stand_in():
    g = IRGraph.from_dict(json.loads((PUB / "invres_net.json").read_text()))
    from collections import Counter
    assert Counter(N.infer_kinds(g).values()) == {"batchnorm": 7, "relu6": 5}


@pytest.mark.parametrize("wl", list(CASES))
def test_deploy_and_replay_on_public_graphs(tmp_path, wl):
    graph, extra = CASES[wl]
    out = tmp_path / wl
    assert D.main_deploy(["--workload", wl, "--ir", str(PUB / f"{graph}.json"), "--out", str(out), *extra]) == 0
    r = json.loads((out / "report.json").read_text())
    assert r["ok"] and r["checks"]["x2_4bit_all_steps_exact"] and r["checks"]["bundle_replays_exactly"]
    assert RB.replay(out)["exact"]


def test_a_wrong_x2_result_is_caught_on_the_stand_in():
    g = IRGraph.from_dict(json.loads((PUB / "invres_net.json").read_text()))
    net = N.build_mobilenet(g)
    x = np.random.default_rng(7).integers(0, 128, size=net.input_shape)
    N.calibrate(net, x)
    gold = N.golden(net, x)
    import x2c.compiler.x2 as xp
    bad = next(s.name for s in net.steps if isinstance(s, N.Layer) and s.name == "b1_dw")

    def mm(L, P):
        y = xp.reference(L.W, P, L.attrs)
        if L.name == bad:
            y = y.copy(); y[0, 0] += 1 << 12
        return y
    _, rows = N.run(net, x, mm, gold)
    assert next(r for r in rows if not r["exact"])["step"] == bad
