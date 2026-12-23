"""Tests: the X2 path (golden model, packing, recombiner, engines, schedule, fast model) and the INT8 models deployed and replayed on it."""
import copy
import json
import numpy as np
import os
import pytest
import re
import shutil
import sys
import x2c.chip.flow as cf
import x2c.chip.x2 as xf
import x2c.commands.deploy as D
import x2c.commands.deploy as RB
import x2c.commands.sim as e2
import x2c.commands.sim as ec
import x2c.commands.sim as le
import x2c.commands.sim as pc
import x2c.commands.sim as rc
import x2c.commands.sim as rr
import x2c.compiler.x2 as xp
from collections import Counter
from pathlib import Path
from tests.helpers import yolo_full_int8_file
from tests.helpers import FIXTURES
from tests.helpers import mini, with_small_layer
from types import SimpleNamespace as NS
from x2c.agents.llm import Action
from x2c.agents.mapping_agent import _Session
from x2c.agents.mapping_agent import run_mapping_agent
from x2c.chip.flow import ChipRepo
from x2c.chip.flow import ChipRepoError
from x2c.chip.x2 import MODE_COMPUTE
from x2c.chip.x2 import MODE_READ
from x2c.chip.x2 import MODE_RESET
from x2c.chip.x2 import MODE_SET
from x2c.chip.x2 import Result
from x2c.chip.x2 import X2Config
from x2c.chip.x2 import X2Golden
from x2c.chip.x2 import all_scenarios
from x2c.chip.x2 import compare
from x2c.chip.x2 import parse_log
from x2c.chip.x2 import unpack_result
from x2c.compiler import int8_net as N
from x2c.compiler.ir import IRGraph
from x2c.compiler.partition import chip_view
from x2c.compiler.partition import has_chip
from x2c.compiler.partition import load_hardware
from x2c.compiler.partition import propose_partition_baseline
from x2c.compiler.partition import validate_partition
from x2c.verification.rtl import OPS
from x2c.verification.rtl import golden_x2_acc_step
from x2c.verification.rtl import parse_eval_results
from x2c.verification.rtl import vectors_for


# ====================================================================================================
# test_x2_bridge.py: How the engine's RTL meets the chip's X2 primitive (the stand-alone host bridge is retired:
# x2_engine2.v contains its protocol).
# ====================================================================================================
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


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


def test_engine_connects_every_primitive_port_of_both_blocks(repo):
    prim = set(re.findall(r"(?:input|output)\s+wire\s+([A-Z_0-9]+)", repo.read_text(PRIM)))
    assert len(prim) == 58
    engine = (ROOT / "hardware" / "rtl" / "x2_engine2.v").read_text()
    assert _connections(engine, ") x2_0 (") == prim and _connections(engine, ") x2_1 (") == prim


def test_sim_stand_in_wires_the_macro_like_the_chip(repo):
    chip = repo.read_text("src/fabric_wrapper.sv")
    want = _connections(chip, "sky130_bmlabs_reram__cim32x32 reram_0 (")
    stand_in = (ROOT / "hardware" / "verify" / "RERAM_CIM_32x32_sim.v").read_text()
    got = _connections(stand_in, "sky130_bmlabs_reram__cim32x32 macro (")
    assert got == want and len(want) == 54          # 44 + interface_sel, i_Levelsh_enable, 8 Wishbone (X2 IP 950101a)


def test_primitive_exposes_two_of_three_error_bits(repo):
    """Finding: fabric_wrapper.sv wires ERROR0..2, the Yosys primitive declares only ERROR0, ERROR1."""
    assert "EXT_ERROR2" in repo.read_text("src/fabric_wrapper.sv")
    assert "ERROR2" not in repo.read_text(PRIM) and "ERROR1" in repo.read_text(PRIM)


# ====================================================================================================
# test_x2_engine.py: The engine's recombination rule (on-fabric accumulators) against recorded runs; the RTL is x2_engine2.v.
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__x2_engine = FIXTURES / "x2_engine"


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
    order, nacc = ec.read_order(pkg, X), pkg.hw["x2"]["cols"] // xp.cells_per_weight(pkg.hw)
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
    text = (ROOT / "hardware" / "verify" / "RERAM_CIM_32x32_sim.v").read_text()
    outs = set(re.findall(r"output\s+wire\s+([A-Z_0-9]+)", text))
    delayed = set(re.findall(r"assign\s+#1\s+([A-Z_0-9]+)\s*=", text))
    assert len(outs) == 32 and outs == delayed     # 21 data + 11 status/handshake


def test_engine_rtl_states_the_same_rule():
    rtl = (ROOT / "hardware" / "rtl" / "x2_engine2.v").read_text()
    for frag in ("CPW   = 2 * ((8 + CELL_BITS - 1) / CELL_BITS)", "slot    = r_col % CPW", "r_neg   = (slot >= HALF)",
                 "r_shift = (slot % HALF) * CELL_BITS + (r_slice ? SPLIT : 0)", "r_acc   = r_col / CPW"):
        assert frag in rtl, frag


# ====================================================================================================
# test_x2_engine2.py: Two-block X2 engine (hardware/rtl/x2_engine2.v): both blocks used at once, measured in simulation.
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__x2_engine2 = FIXTURES / "x2_engine2"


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
    rtl = (ROOT / "hardware" / "rtl" / "x2_engine2.v").read_text()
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
    assert xf.FACTS["cell_bits"]["value"] == 4 and xf.FACTS["blocks"]["value"] == 512


def test_missing_facts_refuse_to_be_used(overrides):
    with pytest.raises(xf.FactMissing, match="x2_overrides.json"):
        xf.value("cell_compute_4bit")


def test_no_override_file_means_the_defaults(overrides):
    assert not overrides.exists() and xf.load_overrides() == {}
    assert xf.value("program_cycles_per_cell") == 365 and xf.value("clock_mhz") == 14.0


def test_an_override_reaches_the_schedule(overrides):
    from x2c.compiler.partition import load_hardware, propose_partition_baseline
    sys.path.insert(0, str(ROOT / "tests"))
    from tests.helpers import mini
    g, hw = mini(), load_hardware()
    chip = propose_partition_baseline(g, hw)["chip"]
    before = xp.tile_costs(chip, hw)["c0"][0]["program"]
    overrides.write_text(json.dumps({"program_cycles_per_cell": {"value": 730, "status": "measured", "source": "test"}}))
    assert xp.tile_costs(chip, hw)["c0"][0]["program"] == 2 * before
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
    from x2c.compiler.partition import load_hardware, propose_partition_baseline
    sys.path.insert(0, str(ROOT / "tests"))
    from tests.helpers import mini
    g, hw = mini(), load_hardware()
    chip = propose_partition_baseline(g, hw)["chip"]
    _, m = xp.validate_schedule(g, chip, hw, xp.materialize(g, chip, hw, chip["resident"], "earliest_free"))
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
    g, taps, _ = xp.layer_shape(a)
    X = rng.integers(0, 256, (300, g, taps))
    y = xp.layer_sums(pkg, X)
    assert np.array_equal(y, xp.reference(W, X, a))
    assert np.array_equal(y[:7], xp.run_layer(pkg, X[:7])[0])


@pytest.mark.parametrize("a", SHAPES[:4])
def test_fast_model_equals_the_chip_bytes(a):
    rng = np.random.default_rng(a["C"])
    W = rng.integers(-128, 128, (a["K"], a["C"] // a["groups"], a["R"], a["S"]))
    pkg = xp.pack_layer("t", a, W, hw(1))
    g, taps, _ = xp.layer_shape(a)
    assert xp.check_against_bytes(pkg, rng.integers(0, 256, (6, g, taps)), np.array([0, 3, 5]))


def test_a_wrong_cell_is_seen():
    a = SHAPES[2]
    rng = np.random.default_rng(9)
    W = rng.integers(-128, 128, (a["K"], a["C"], 1, 1))
    pkg = xp.pack_layer("t", a, W, hw(1))
    X = rng.integers(1, 256, (20, 1, a["C"]))
    good = xp.layer_sums(pkg, X)
    bad = copy.deepcopy(pkg)
    r, c = np.argwhere(np.asarray(bad.cells[0]) == 1)[0]
    bad.cells[0] = np.array(bad.cells[0])
    bad.cells[0][r, c] = 0                                                       # one cell RESET by mistake
    assert not np.array_equal(xp.layer_sums(bad, X), good)


def test_unsupported_ops_are_listed():
    import x2c.commands.deploy as DT
    g = NS(ops=[NS(type=k, outputs=[0]) for k in ("CONV_2D", "SVDF", "ADD", "SVDF", "ELU")], tensors=[NS(dtype="float32")])
    assert DT.unsupported(g) == {"SVDF": 2, "ELU": 1}           # no kernel here; ELU's kernel is for INT8 only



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
    g, taps, _ = xp.layer_shape(a)
    X = rng.integers(200, 256, (5, g, taps))                                                   # big inputs: counts > 255
    y = xp.layer_sums(pkg, X)
    assert np.array_equal(y, xp.run_layer(pkg, X)[0])
    assert not np.array_equal(y, xp.reference(W, X, a))                                        # the clamp really acted


# ====================================================================================================
# test_x2_golden.py: Phase 2: X2 golden model, checked against real Icarus logs of the BM Labs behavioral model.
# ====================================================================================================
sys.path.insert(0, str(ROOT))


FIX__x2_golden = FIXTURES / "x2_check"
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
    pytest.importorskip("x2c.frontend.sources")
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


FIX__x2_pack = FIXTURES / "x2_pack"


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
    assert cols.shape == (256, xp.cells_per_weight(hw)) and cols.min() >= 0 and cols.max() < (1 << bits)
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
    assert pkg.tiles == xp.layer_tiles(a, hw)              # same placement as the partition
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


FIX__x2_recombine = FIXTURES / "x2_recombine"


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


FIX__x2_schedule = FIXTURES / "x2_engine"


@pytest.fixture(scope="module")
def hw__x2_schedule():
    """The schedule mechanics on the 2 X2 the fabric instantiates (the built engine); 512 has its own tests (G87)."""
    h = copy.deepcopy(load_hardware())
    if "rows" not in h.get("x2", {}):
        pytest.skip("hardware_config.json has no chip X2")
    h["x2"]["blocks"] = 2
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
    assert abs(coef[0] - xp.PROGRAM_CMD) < 5 and abs(coef[1] - xp.MVM) < 5 and abs(coef[2] - xp.BEAT) < 0.5


def test_tile_costs_come_from_the_placement(hw__x2_schedule):
    chip = plan_of(mini(), hw__x2_schedule)["chip"]
    costs = xp.tile_costs(chip, hw__x2_schedule)
    for k, v in chip["layers"].items():
        assert sum(c["cells"] for c in costs[k]) == v["cells"]
        assert all(c["program"] == c["cells"] * xp.PROGRAM_CMD and c["compute"] == v["mvms_per_tile"] * (xp.MVM + xp.BEAT * c["rows"])
                   for c in costs[k])


def test_dependencies_look_through_non_x2_nodes(hw__x2_schedule):
    g = mini()
    assert xp.x2_deps(g, plan_of(g, hw__x2_schedule)["chip"]["layers"]) == {"c0": [], "dw1": ["c0"], "pw1": ["dw1"], "pw2": ["c0", "pw1"], "fc": ["pw2"]}


# ------------------------------------------------------------ validator
def test_latency_by_hand(hw__x2_schedule):
    """Two streamed layers c0 (2 tiles) then dw1 on the mini graph, one block: nothing overlaps, latency = the plain sum."""
    g = mini(); chip = plan_of(g, hw__x2_schedule)["chip"]
    costs = xp.tile_costs(chip, hw__x2_schedule)
    errs, m = xp.validate_schedule(g, chip, hw__x2_schedule, xp.materialize(g, chip, hw__x2_schedule, [], "single_block"))
    total = sum(c["program"] + c["compute"] for k in costs for c in costs[k])
    assert errs == [] and m["latency_cycles"] == total and m["hidden_by_overlap_cycles"] == 0 and m["runs_on_built_x2_engine"]
    # two blocks: c0 tile 0 on block 0, tile 1 on block 1 -> both program at t=0 and compute in parallel
    sched = xp.materialize(g, chip, hw__x2_schedule, [], "round_robin")
    _, m2 = xp.validate_schedule(g, chip, hw__x2_schedule, sched)
    c = costs["c0"]
    assert sched["tiles"][:2] == [["c0", 0, 0], ["c0", 1, 1]]
    assert m2["latency_cycles"] < total and m2["blocks_used"] == 2 and not m2["runs_on_built_x2_engine"]
    assert max(c[0]["program"] + c[0]["compute"], c[1]["program"] + c[1]["compute"]) <= m2["latency_cycles"]


def _good(g, hw__x2_schedule):
    chip = plan_of(g, hw__x2_schedule)["chip"]
    return chip, xp.materialize(g, chip, hw__x2_schedule, [], "earliest_free")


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
    errs, m = xp.validate_schedule(g, chip, hw__x2_schedule, edit(copy.deepcopy(s)))
    assert m is None and any(msg in e for e in errs), (label, errs)


def test_resident_blocks_cannot_also_stream(hw__x2_schedule):
    g = with_small_layer(); plan = plan_of(g, hw__x2_schedule)
    chip = chip_view(g, hw__x2_schedule, plan["assignments"], ["c0"])
    s = xp.materialize(g, chip, hw__x2_schedule, ["c0"], "single_block")
    assert xp.validate_schedule(g, chip, hw__x2_schedule, s)[0] == []
    s["tiles"] = [[l, t, 0] for l, t, b in s["tiles"]]                      # everything on the resident block
    assert any("resident tile and are also used" in e for e in xp.validate_schedule(g, chip, hw__x2_schedule, s)[0])


def test_resident_filling_every_block_while_streaming_is_illegal(hw__x2_schedule):
    g = with_small_layer(); plan = plan_of(g, hw__x2_schedule)
    chip = chip_view(g, hw__x2_schedule, plan["assignments"], ["c0", "pw1"])
    s = {"resident": ["c0", "pw1"], "tiles": [[l, t, (0 if l == "c0" else 1 if l == "pw1" else 1)] for l, t, b in
                                              xp.materialize(g, chip, hw__x2_schedule, [], "single_block")["tiles"]]}
    errs = xp.validate_schedule(g, chip, hw__x2_schedule, s)[0]
    assert any("fill all 2 blocks" in e for e in errs) or any("also used" in e for e in errs)


# ------------------------------------------------------------ code's own search
@pytest.mark.parametrize("make", [mini, with_small_layer])
def test_best_is_never_worse_than_any_candidate(hw__x2_schedule, make):
    g = make(); chip = plan_of(g, hw__x2_schedule)["chip"]
    best, bm, tried = xp.best_schedule(g, chip, hw__x2_schedule)
    lat = []
    for res in xp.resident_options(chip, hw__x2_schedule):
        for pol in xp.POLICIES:
            e, m = xp.validate_schedule(g, dict(chip, resident=res), hw__x2_schedule, xp.materialize(g, chip, hw__x2_schedule, res, pol))
            assert e == []
            lat.append(m["latency_cycles"])
    assert tried == len(lat) and bm["latency_cycles"] == min(lat)


def test_with_a_one_tile_layer_streaming_both_blocks_beats_keeping_it_resident(hw__x2_schedule):
    g = with_small_layer(); chip = plan_of(g, hw__x2_schedule)["chip"]
    assert chip["resident"] == ["c0"] and xp.resident_options(chip, hw__x2_schedule) == [[], ["c0"], ["pw1"]]
    _, today = xp.validate_schedule(g, chip, hw__x2_schedule, xp.materialize(g, chip, hw__x2_schedule, ["c0"], "single_block"))
    best, bm, _ = xp.best_schedule(g, chip, hw__x2_schedule)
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
    pytest.importorskip("x2c.frontend.sources")
    from x2c.agents.llm import MockMappingLLM
    from x2c.compiler.ir import build_ir_from_compiler_graph
    from x2c.frontend.sources import ReadOnlyRepo
    from x2c.frontend.bmsemi_models import compiler_v2_workload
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
# test_int8_net.py: compiler/int8_net.py: module kinds from structure, INT8 lowering, the independent golden model, and the chip path
# ====================================================================================================
IR = FIXTURES / "ir"


def graph(name):
    return IRGraph.from_dict(json.loads((IR / f"{name}.json").read_text()))


def numpy_x2(L, P):
    """Exact integer stand-in for the X2: per group, uint8 patch . weights."""
    return xp.reference(L.W, P, L.attrs)


@pytest.fixture(scope="module")
def mnv2():
    net = N.build_mobilenet(graph("mobilenetv2"))
    x = np.random.default_rng(7).integers(0, 128, size=net.input_shape)
    N.calibrate(net, x)
    return net, x, N.golden(net, x)


def test_module_kinds_on_the_real_graph():
    kinds = N.infer_kinds(graph("mobilenetv2"))
    assert Counter(kinds.values()) == {"batchnorm": 16, "relu6": 11}


def test_kinds_refuse_an_unexplained_node():
    g = graph("mobilenetv2")
    sp = [n for n in g.nodes if n.op == "shape_preserving"]
    relu = next(n for n in sp if N.infer_kinds(g)[n.name] == "relu6")
    relu.inputs = [next(n.name for n in g.nodes if n.op == "add")]      # a shape_preserving node after an add: unknown
    with pytest.raises(ValueError, match="cannot infer"):
        N.infer_kinds(g)


def test_mobilenet_lowering(mnv2):
    net, x, gold = mnv2
    layers = [s for s in net.steps if isinstance(s, N.Layer)]
    assert len(layers) == 17 and sum(1 for s in net.steps if not isinstance(s, N.Layer)) == 4      # 3 adds + pool
    assert sum(1 for L in layers if L.lo == 0) == 11                                                # ReLU6 folded
    assert all(L.in_zp in (0, 128) for L in layers)
    for s in net.steps:
        v = gold[s.out if isinstance(s, N.Layer) else s[1]]
        assert v.min() >= -128 and v.max() <= 127                                                   # INT8 everywhere
    assert gold[net.output].shape == (10,)


def test_chip_path_is_exact_with_a_numpy_x2(mnv2):
    net, x, gold = mnv2
    _, rows = N.run(net, x, numpy_x2, gold)
    assert len(rows) == 21 and all(r["exact"] for r in rows)


def test_chip_path_is_exact_on_the_4bit_x2_model(mnv2):
    net, x, gold = mnv2
    hw = load_hardware()
    mm = lambda L, P: xp.run_layer(xp.pack_layer(L.name, {k: L.attrs[k] for k in ("K", "C", "R", "S", "groups")}, L.W, hw), P)[0]
    _, rows = N.run(net, x, mm, gold)
    assert all(r["exact"] for r in rows)


def test_a_wrong_x2_result_is_reported_at_its_layer(mnv2):
    net, x, gold = mnv2
    bad = net.steps[5].name

    def mm(L, P):
        y = numpy_x2(L, P)
        if L.name == bad:
            y = y.copy(); y[0, 0] += 1 << 12
        return y
    _, rows = N.run(net, x, mm, gold)
    first = next(r for r in rows if not r["exact"])
    assert first["step"] == bad


def test_offsets_are_corrected_exactly():
    """Signed input (+128 for the X2) and a model zero point: W . (x - zp) exactly."""
    rng = np.random.default_rng(3)
    ds = [{"name": "a", "W": rng.integers(-128, 128, size=(6, 9)), "requant": lambda acc: np.clip(acc >> 9, -128, 127), "model_zp": -5},
          {"name": "b", "W": rng.integers(-128, 128, size=(4, 6)), "requant": lambda acc: np.clip(acc >> 7, -128, 127), "model_zp": 3}]
    net = N.build_chain("t", ds, (9,), True)
    x = rng.integers(-128, 128, size=9)
    gold = N.golden(net, x)
    assert np.array_equal(gold["a"], np.clip((ds[0]["W"] @ (x + 5)) >> 9, -128, 127))
    _, rows = N.run(net, x, numpy_x2, gold)
    assert all(r["exact"] for r in rows) and net.steps[0].in_zp == 128


def test_padding_uses_the_zero_point():
    L = N.Layer("p", {"K": 1, "C": 1, "R": 3, "S": 3, "groups": 1, "stride": 1, "padding": 1, "op": "conv2d"},
                np.ones((1, 1, 3, 3), dtype=np.int64), np.zeros(1, dtype=np.int64), "input", 128)
    P, hw = N.im2col(-np.ones((1, 2, 2), dtype=np.int64), L)
    assert hw == (2, 2) and P.shape == (4, 1, 9) and set(np.unique(P)) == {127, 128}


def test_mnist_edge_filter_matches_its_definition():
    rng = np.random.default_rng(5)
    kp, kn = rng.integers(0, 2, size=(5, 5)), rng.integers(0, 2, size=(5, 5))
    img = rng.integers(0, 2, size=(1, 28, 28))
    net = N.build_mnist("m", kp, kn)
    gold = N.golden(net, img)
    pad = np.pad(img[0], 2)
    want = np.array([[np.sum(pad[y:y + 5, x:x + 5] * (kp - kn)) for x in range(28)] for y in range(28)])
    assert np.array_equal(gold["edge_map"], want)
    _, rows = N.run(net, img, numpy_x2, gold)
    assert all(r["exact"] for r in rows)


# ====================================================================================================
# test_deploy_chip.py: x2c deploy: one command from a model's IR to a verified deployment bundle for the chip.
# ====================================================================================================
def deploy(tmp_path, workload, *extra):
    out = tmp_path / workload
    rc = D.main_deploy(["--workload", workload, "--ir", str(IR / f"{workload}.json"), "--out", str(out), *extra])
    return rc, out, json.loads((out / "report.json").read_text())


def test_mobilenetv2_bundle(tmp_path):
    rc, out, r = deploy(tmp_path, "mobilenetv2")
    assert rc == 0 and r["ok"] and r["checks"] == {"x2_4bit_all_steps_exact": True, "bundle_replays_exactly": True}
    assert r["x2_layers"] == 17 and r["steps"] == 21 and r["module_kinds_inferred"] == {"batchnorm": 16, "relu6": 11}
    for f in ("plan.json", "host_program.json", "x2_program.npz", "expected.npz", "report.json"):
        assert (out / f).is_file(), f
    host = json.loads((out / "host_program.json").read_text())
    assert [s["step"] for s in host["steps"]].count("x2_layer") == 17 and host["output"] == "classifier"
    prog = np.load(out / "x2_program.npz")
    levels = [k for k in prog.files if k.endswith("__levels")]
    assert levels and all(prog[k].shape == (32, 32) and prog[k].max() <= 15 for k in levels)       # 4-bit cell levels
    exp = np.load(out / "expected.npz")
    assert "input" in exp.files and exp["classifier"].shape == (10,)
    assert r["a1"]["schedule_source"] and r["a1"]["latency_us"] > 0
    si = r["a1"]["silicon_estimate"]                      # programming x the team's mean verify pulses per 4-bit cell
    assert si["verify_pulses_per_cell"] == 2.665 and si["latency_us"] >= r["a1"]["latency_us"]   # equal: on 512 crossbars
    assert r["a1"]["latency_us"] < 10_000                 # every tile stays programmed, nothing reprogrammed per image (G87)
    pa = r["programming_accuracy"]                       # weak levels 14/15 of the team's INT4 programming study
    assert pa["cells"] == sum(prog[k].size for k in levels)
    assert pa["cells_code14"] == sum(int((prog[k] == 14).sum()) for k in levels)
    assert 7.7 <= pa["expected_wrong_percent_at_least"] < 100
    assert "NOT silicon" in r["evidence_level"]


@pytest.mark.parametrize("workload", ["deepgate", "mnist"])
def test_synthetic_chains(tmp_path, workload):
    rc, out, r = deploy(tmp_path, workload, "--synthetic")
    assert rc == 0 and r["ok"] and "SYNTHETIC" in r["model"]


def test_deploy_reports_the_1bit_latency_and_bundles_the_1bit_engine(tmp_path):
    rc, out, r = deploy(tmp_path, "deepgate", "--synthetic")
    assert D.ENGINE == "x2_engine2" and r["engine_bitstream"]["design"] == "x2_engine2"   # the chip's cells: 1 bit
    l1 = r["latency_1bit"]
    assert l1["latency_us"] > 0 and l1["latency_cycles"] > 0, l1
    assert l1["latency_us"] >= r["a1"]["latency_us"]      # 16 cells per weight instead of 4: never faster than 4-bit


def test_wishbone_noise_scenario_is_the_random_commands_with_noise_on():
    from x2c.chip.x2 import scenario_random, scenario_wishbone_noise
    w = scenario_wishbone_noise()
    assert w.plusargs == ("+WBNOISE=1",) and w.beats == scenario_random(11).beats
    assert w.expected() == scenario_random(11).expected()   # direct mode: the same results as without the noise
    assert "WBNOISE" in (ROOT / "hardware" / "verify" / "x2_vector_tb.sv").read_text()
    assert ".interface_sel(1'b0)" in (ROOT / "hardware" / "verify" / "x2_vector_tb.sv").read_text()


def test_engine_bitstream_is_bundled_when_built(tmp_path):
    rc, out, r = deploy(tmp_path, "mnist", "--synthetic")
    built = (D.ROOT / "chip_build" / D.ENGINE / f"{D.ENGINE}.bit").is_file()
    assert (r["engine_bitstream"]["file_in_bundle"] is not None) == built
    if built:
        assert (out / "engine" / "design.pcf").is_file()                     # the pin map travels with the bitstream
    else:
        assert "x2c build --example x2_engine2" in r["engine_bitstream"]["build"]


def chip_repo_present():
    from x2c.chip.flow import ChipRepoError, locate_repo
    try:
        locate_repo()
        return True
    except ChipRepoError:
        return False


@pytest.mark.skipif(not (shutil.which("iverilog") and shutil.which("vvp")), reason="Icarus not on PATH (Ubuntu terminal)")
@pytest.mark.skipif(not chip_repo_present(), reason="no sky130-reram-fpga checkout (the engine RTL uses its X2 model)")
def test_mnist_on_the_one_bit_engine_rtl(tmp_path):
    rc, out, r = deploy(tmp_path, "mnist", "--synthetic", "--sim")
    s = r["simulation_1bit"]
    assert rc == 0 and r["checks"]["x2_1bit_engine_rtl_all_steps_exact"] and s["layers_simulated"] == 1
    assert abs(s["total_cycles_predicted"] / s["total_cycles_measured"] - 1) < 0.05


def test_real_bmsemi_workloads(tmp_path):
    pytest.importorskip("BMsemi_Model.bm_models.models.deepgate")
    for wl, key in (("deepgate", "golden_equals_repo_deepgate_chain"), ("mnist", "golden_equals_repo_edge_map")):
        rc = D.main_deploy(["--workload", wl, "--out", str(tmp_path / wl)])
        r = json.loads((tmp_path / wl / "report.json").read_text())
        assert rc == 0 and r["checks"][key] and r["checks"]["x2_4bit_all_steps_exact"], (wl, r["checks"])


def test_real_weights_replace_the_seeded_ones(tmp_path):
    import x2c.compiler.int8_net as N
    g = D.load_ir("mobilenetv2", str(IR / "mobilenetv2.json"))
    net = N.build_mobilenet(g)
    first = next(s for s in net.steps if isinstance(s, N.Layer))
    w = np.random.default_rng(9).integers(-128, 128, size=first.W.shape)
    np.savez(tmp_path / "w.npz", **{first.name: w, f"{first.name}__bias": np.arange(first.W.shape[0])})
    rc, out, r = deploy(tmp_path, "mobilenetv2", "--weights", str(tmp_path / "w.npz"))
    assert rc == 0 and r["ok"] and r["weights"] == {"file": str(tmp_path / "w.npz"), "real_layers": 1, "layers": 17}
    assert any("real weights" in n for n in r["notes"])
    host = json.loads((out / "host_program.json").read_text())
    assert host["steps"][0]["epilogue"]["bias"] == list(range(first.W.shape[0]))


def test_bad_weights_are_refused(tmp_path):
    np.savez(tmp_path / "bad.npz", no_such_layer=np.zeros(3))
    with pytest.raises(SystemExit, match="unknown names"):
        D.main_deploy(["--workload", "mobilenetv2", "--ir", str(IR / "mobilenetv2.json"), "--weights", str(tmp_path / "bad.npz"),
                "--out", str(tmp_path / "o")])


def test_fabric_estimate_in_the_report(tmp_path):
    rc, out, r = deploy(tmp_path, "mobilenetv2")
    f = r["fabric"]
    assert "host_steps_on_fabric" in f or "error" in f
    if "host_steps_on_fabric" in f:
        assert f["host_only_steps"] == ["pool"]


# ====================================================================================================
# test_run_bundle.py: x2c replay: a deployment bundle replays from its files alone; a changed cell or a changed expectation is caught.
# ====================================================================================================
@pytest.fixture(scope="module")
def bundles(tmp_path_factory):
    out = {}
    for wl, extra in (("mnist", ["--synthetic"]), ("deepgate", ["--synthetic"]), ("mobilenetv2", [])):
        d = tmp_path_factory.mktemp(wl)
        assert D.main_deploy(["--workload", wl, "--ir", str(IR / f"{wl}.json"), "--out", str(d), *extra]) == 0
        out[wl] = d
    return out


@pytest.mark.parametrize("wl", ["mnist", "deepgate", "mobilenetv2"])
def test_replays_exactly_and_deploy_checks_it(bundles, wl):
    r = RB.replay(bundles[wl])
    assert r["exact"] and r["first_mismatch"] is None and r["x2_stats"]["compute_beats"] > 0
    rep = json.loads((bundles[wl] / "report.json").read_text())
    assert rep["checks"]["bundle_replays_exactly"] and rep["bundle_replay"]["exact"]


def test_a_changed_cell_is_caught(bundles, tmp_path):
    src = bundles["mnist"]
    for f in ("host_program.json", "expected.npz"):
        (tmp_path / f).write_bytes((src / f).read_bytes())
    arrays = dict(np.load(src / "x2_program.npz"))
    key = next(k for k in arrays if k.endswith("__levels"))
    lv = arrays[key].copy()
    r, c = map(int, np.argwhere(lv > 0)[0])
    lv[r, c] -= 1                                                    # one cell programmed one level too low
    arrays[key] = lv
    np.savez_compressed(tmp_path / "x2_program.npz", **arrays)
    res = RB.replay(tmp_path)
    assert not res["exact"] and res["first_mismatch"] == "edge"


def test_a_changed_expectation_is_caught(bundles, tmp_path):
    src = bundles["deepgate"]
    for f in ("host_program.json", "x2_program.npz"):
        (tmp_path / f).write_bytes((src / f).read_bytes())
    exp = dict(np.load(src / "expected.npz"))
    exp["fc3"] = exp["fc3"].copy()
    exp["fc3"][0] += 1
    np.savez_compressed(tmp_path / "expected.npz", **exp)
    assert RB.replay(tmp_path)["first_mismatch"] == "fc3"


def test_requant_specs():
    acc = np.array([5000, -5000, 123456])
    assert np.array_equal(N.requant_from_spec({"kind": "shift_clip", "shift": 4})(acc), [127, -128, 127])
    assert np.array_equal(N.requant_from_spec({"kind": "shift_clip", "shift": 12, "round": True})(acc), [1, -1, 30])
    spec = {"bias": [0, 0, 0], "mult": 3, "shift": 14, "out_zp": 1}
    ref = lambda a: np.clip(((np.asarray(a) * 3) >> 14) + 1, -128, 127)       # noqa: E731
    assert N.match_formula(ref, spec, [acc, acc * 7]) == "floor"
    assert N.match_formula(lambda a: np.zeros_like(a) + 99, spec, [acc]) is None
    assert N.requant_from_spec({"kind": "unserialized"}) is None
    with pytest.raises(ValueError, match="not replayable"):
        RB._requant({"kind": "unserialized"}, [])


def test_cli(bundles, capsys, tmp_path):
    assert RB.main_replay([str(bundles["mnist"])]) == 0 and "BUNDLE REPLAYS EXACTLY" in capsys.readouterr().out
    assert RB.main_replay([str(tmp_path)]) == 1 and "CANNOT REPLAY" in capsys.readouterr().out


def test_an_old_bundle_is_refused_with_the_fix(bundles, tmp_path):
    src = bundles["mnist"]
    for f in ("x2_program.npz", "expected.npz"):
        (tmp_path / f).write_bytes((src / f).read_bytes())
    prog = json.loads((src / "host_program.json").read_text())
    prog["steps"][0]["epilogue"] = "repo requant"                     # the format before replay support
    del prog["steps"][0]["x2"]
    (tmp_path / "host_program.json").write_text(json.dumps(prog))
    with pytest.raises(ValueError, match="older x2c deploy"):
        RB.replay(tmp_path)
    assert RB.main_replay([str(tmp_path)]) == 1



# ====================================================================================================
# x2c tcam: the team's TCAM search on the two X2 blocks
# ====================================================================================================
def test_tcam_encoding_by_hand():
    """Key bit 1 -> cells at (q row, B col) and (q-bar row, A col); query bit 1 drives the q row; don't-care: nothing."""
    from x2c.commands import tcam as T
    e = [{"slot": 17, "key": 0b10, "care": 0b11, "chunk_id": 7}]          # slot 17 = block 1, local slot 1 -> columns 2 (A), 3 (B)
    b1 = T.bank(e, 1)
    assert T.bank(e, 0).sum() == 0 and b1.sum() == 4
    assert b1[0, 2] == 1 and b1[1, 3] == 1            # bit 0 = 0: q row 0 -> A, q-bar row 1 -> B
    assert b1[2, 3] == 1 and b1[3, 2] == 1            # bit 1 = 1: q row 2 -> B, q-bar row 3 -> A
    assert T.query_rows(0b10, 0b11)[:4] == [0, 1, 1, 0] and sum(T.query_rows(0xFFFF, 0x00F0)) == 4
    c1 = [int(v) for v in np.asarray(T.query_rows(0b10, 0b11)) @ b1]
    m = T.matches(e, [0] * 32, c1, 0b10, 0b11)[0]
    assert (m["hamming_distance"], m["tdc_code"]) == (0, 4)
    c1 = [int(v) for v in np.asarray(T.query_rows(0b01, 0b11)) @ b1]
    assert T.matches(e, [0] * 32, c1, 0b01, 0b11)[0]["hamming_distance"] == 2


def test_tcam_scenario_on_the_x2_golden():
    from x2c.commands import tcam as T
    ents = T.demo_entries()
    qs = [(q, c) for q, c, _ in T.test_queries(ents)]
    for b in range(2):
        sc = T.scenario(b, T.bank(ents, b), qs)
        assert T.counts(sc.expected(), len(qs)) == sc.numeric_check["expect"]


def test_tcam_deploy_matches_the_team_search(tmp_path):
    pytest.importorskip("BMsemi_Model.bm_models.models.tcam")
    from x2c.commands import tcam as T
    assert T.main_tcam(["--query", "0x36C8", "--query", "0x36C9", "--max-hamming", "1", "--out", str(tmp_path)]) == 0
    r = json.loads((tmp_path / "report.json").read_text())
    assert r["ok"] and r["checks"] == {"cells_match_team_encoder": True, "x2_counts_equal_rows_times_cells": True,
                                       "matches_equal_team_search": True}
    res = json.loads((tmp_path / "results.json").read_text())
    assert [x["hit"] for x in res] == [True, True] and res[0]["matches"][0]["tdc_code"] == 32
    assert np.load(tmp_path / "x2_program.npz")["block0__levels"].shape == (32, 32)


def test_programming_accuracy_counts_weak_levels():
    from x2c.chip.x2 import programming_accuracy
    a = np.array([[0, 14], [15, 15]])
    pa = programming_accuracy([a], 4)
    assert (pa["cells"], pa["cells_code14"], pa["cells_code15"], pa["weak_share_percent"]) == (4, 1, 2, 75.0)
    assert pa["warning"] and programming_accuracy([a], 1) is None


# ---------------------------------------------------------------- X2 software models behind one contract (chip/backends.py)
from x2c.chip import backends as XB

TEAM_STUB = os.path.join(os.path.dirname(__file__), "stubs", "team_crossbar.py")


@pytest.mark.parametrize("cell_bits", [1, 4])
def test_our_x2_model_meets_the_backend_contract(cell_bits):
    rows = XB.check(XB.X2c(cell_bits=cell_bits))
    assert rows and all(r["exact"] for r in rows), rows


def test_team_x2_plugs_in_with_its_own_geometry(monkeypatch):
    monkeypatch.delenv("X2C_STUB_BUG", raising=False)
    b = XB.Team(path=TEAM_STUB)
    assert (b.rows, b.cols) == (16, 6)                     # read from the class, not assumed
    assert all(r["exact"] for r in XB.check(b)), XB.check(b)


def test_older_unsigned_team_crossbar_plugs_in_too():
    b = XB.Team(path=os.path.join(os.path.dirname(__file__), "stubs", "team_crossbar_unsigned.py"))
    assert (b.style, b.rows, b.cols) == ("unsigned", 8, 8)
    assert all(r["exact"] for r in XB.check(b))


def test_a_wrong_team_x2_is_caught(monkeypatch):
    monkeypatch.setenv("X2C_STUB_BUG", "1")
    rows = XB.check(XB.Team(path=TEAM_STUB))
    assert not any(r["exact"] for r in rows)


def test_team_x2_is_off_until_its_repo_is_set(monkeypatch, tmp_path):
    monkeypatch.delenv(XB.X1_ENV_VAR, raising=False)
    monkeypatch.delenv(XB.X1_FILE_ENV_VAR, raising=False)
    monkeypatch.setattr(XB, "REPORT", tmp_path / "x2_backends.json")
    with pytest.raises(XB.BackendUnavailable):
        XB.Team()
    assert XB.main_backend(["--backend", "team"]) == 1      # asked for by name: missing fails
    monkeypatch.setenv(XB.X1_FILE_ENV_VAR, TEAM_STUB)
    assert XB.main_backend(["--backend", "team"]) == 0
    assert json.loads((tmp_path / "x2_backends.json").read_text())["backends"][0]["status"] == "exact"


# ------------------------------------------------------------ G87: 512 crossbars and the team's mapping file
def test_the_compiler_maps_onto_512_crossbars_and_the_fabric_still_has_2():
    from x2c.compiler.partition import load_hardware
    hw = load_hardware()
    assert hw["x2"]["blocks"] == xf.value("blocks") == 512 and hw["x2"]["fabric_bels"] == 2


def test_resident_set_is_an_exact_knapsack():
    """Same answer as trying every subset, on random cases small enough to try them all."""
    from itertools import combinations
    rng = np.random.default_rng(87)
    for _ in range(60):
        layers = {f"L{i}": {"tiles": int(rng.integers(1, 9)), "program_upper": int(rng.integers(1, 1000))} for i in range(7)}
        blocks = int(rng.integers(2, 30))
        names = sorted(layers)
        if sum(v["tiles"] for v in layers.values()) <= blocks:
            assert xp.best_resident_set(layers, blocks) == names
            continue
        best = max(sum(layers[n]["program_upper"] for n in c) for r in range(len(names) + 1) for c in combinations(names, r)
                   if sum(layers[n]["tiles"] for n in c) <= blocks - 1)
        got = xp.best_resident_set(layers, blocks)
        assert sum(layers[n]["tiles"] for n in got) <= blocks - 1 and sum(layers[n]["program_upper"] for n in got) == best


def test_schedule_with_512_crossbars_is_fast_and_legal():
    """With 2 crossbars every resident subset was tried; at 512 that never finished for YOLO26n. Now a few knapsack
    shares are tried, the schedule is legal, and a graph that fits stays programmed (no programming per inference)."""
    from x2c.compiler.partition import load_hardware, propose_partition_baseline
    g, hw = mini(), load_hardware()
    chip = propose_partition_baseline(g, hw)["chip"]
    assert len(xp.resident_options(chip, hw)) <= 5
    best, m, tried = xp.best_schedule(g, chip, hw)
    assert best is not None and m["program_cycles_per_inference_upper"] == 0 and set(best["resident"]) == set(chip["layers"])
    many = copy.deepcopy(hw); many["x2"]["blocks"] = 3                      # too few for everything: a real choice
    chip3 = propose_partition_baseline(g, many)["chip"]
    best3, m3, _ = xp.best_schedule(g, chip3, many)
    assert best3 is not None and xp.validate_schedule(g, dict(chip3, resident=best3["resident"]), many, best3)[0] == []


TEAM_M = Path(__file__).resolve().parents[1] / "config" / "mappings" / "yolo26n_auto_full_mapping.m"


def test_team_mapping_file_is_read_and_checked():
    import x2c.compiler.maestro as M
    m = M.load(TEAM_M)
    errs, t, findings = M.check(m, 512)
    assert errs == [] and m["network"] == "Yolo26nano_Full_AutoMapped"
    assert (t["layers"], t["k_spatial_pes"], t["active_pes"], t["max_pes_one_layer"]) == (102, 1098, 1686, 32)
    assert t["pe_loads_to_hold_every_weight"] == 6861 and t["weights"] == 2400160 and t["cost_cycles"] == 56592000
    assert any("64 input rows" in f for f in findings)
    assert any("needs 16 crossbars at once, there are 2" in e for e in M.check(m, 2)[0])     # the old 2 cannot run it
    bad = TEAM_M.read_text().replace("K groups=2, C folds=1, C waves=1, row fold=27.", "K groups=2, C folds=2, C waves=1, row fold=27.", 1)
    assert any("c_folds = 2, but the shape gives 1" in e for e in M.check(M.parse(bad), 512)[0])
    with pytest.raises(ValueError, match="no layers"):
        M.parse("Network x { }")


def test_yolo26n_uses_the_team_mapping_and_it_matches_the_model():
    import x2c.compiler.maestro as M
    try:
        import x2c.frontend.sources as S
        from x2c.frontend.bmsemi_models import TEAM_TFLITE
        from x2c import paths
        g = S.load(paths.BMSEMI / TEAM_TFLITE["yolo26n"])
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"YOLO26n .tflite not available: {e}")
    p = M.team_plan("yolo26n", g)
    assert p["source"] == "team mapping file" and p["legal"] and p["matches_model"] and len(p["layers"]) == 102
    convs = [op.index for op in g.ops if op.type in __import__("x2c.verification.tflite", fromlist=["CONV_OPS"]).CONV_OPS]
    assert [x["model_op"] for x in p["layers"]] == convs
    m = M.load(TEAM_M); m["layers"][5]["K"] += 8                                     # one layer that is not the model's
    assert any("layer 6 Conv2D_5" in e for e in M.match(g, m["layers"]))              # numbered from 1, as x2c mapped


# ------------------------------------------------------------ G88: the chip program over the hardware's crossbars
def _one_bit_layer(seed=2, K=40, C=64):
    import x2c.compiler.program as cp
    from x2c.compiler.partition import load_hardware
    hw = copy.deepcopy(load_hardware()); hw["x2"]["cell_bits"] = 1
    rng = np.random.default_rng(seed); a = {"K": K, "C": C, "R": 3, "S": 3, "groups": 1}
    W = rng.integers(-128, 128, size=(K, C, 3, 3))
    return cp, hw, a, W, xp.pack_layer("t", a, W, hw), rng.integers(0, 256, size=(3, 1, C * 9))


def test_select_op_round_trips_and_is_only_sent_beyond_crossbars_0_and_1():
    import x2c.compiler.program as cp
    assert cp.decode_op(cp.op_select(255)) == {"op": "SELECT", "pair": 255} and cp.OP_NAMES[4] == "SELECT"
    with pytest.raises(ValueError):
        cp.op_select(1 << 27)
    cp_, hw, a, W, pkg, X = _one_bit_layer()
    two = cp_.layer_program(pkg, X, blocks=2)
    assert two.counts["selects"] == 0 and set(two.tile_blocks) == {0, 1}
    assert two.ops == cp_.layer_program(pkg, X, layout=lambda ti: ti % 2).ops        # the built engine's bytes, as before


def test_chip_program_spreads_tiles_over_the_hardware_crossbars_and_stays_exact():
    from x2c.chip.x2 import X2Config
    cp, hw, a, W, pkg, X = _one_bit_layer()
    assert hw["x2"]["blocks"] == 512 and pkg.tiles == 360
    p = cp.layer_program(pkg, X)                                                    # default: hw x2.blocks crossbars
    assert p.tile_blocks == list(range(360)) and p.counts["crossbars"] == 360 and p.counts["selects"] > 0
    vals = cp.execute(cp.from_bytes(cp.to_bytes(p.ops)), hw, X2Config(tdc_time_out=63))
    assert vals == cp.expected(pkg, X, p) and np.array_equal(cp.rebuild(pkg, X, p, vals), xp.reference(W, X, a))
    two = cp.layer_program(pkg, X, blocks=2)
    assert p.counts["estimated_cycles"] * 20 < two.counts["estimated_cycles"]        # many crossbars at once


def test_crossbar_count_is_one_setting(tmp_path, monkeypatch):
    import x2c.commands.chip as C
    o = tmp_path / "x2_overrides.json"
    C.set_crossbars(64, o)
    assert json.loads(o.read_text())["blocks"]["value"] == 64 and xf.value("blocks", o) == 64
    C.set_crossbars(512, o)                                                         # the fact's own value: no override
    assert not o.exists() and xf.value("blocks", o) == 512
    with pytest.raises(SystemExit):
        C.set_crossbars(0, o)


def test_one_yolo26n_layer_runs_on_the_crossbars_as_the_mapping_file_says(tmp_path):
    """G89: x2c layer. Layer 96 (Conv2D_95: 4 filters, 16 channels, 1x1, 20 x 20) is small enough to run here: one PE
    of 4 filters on 1 crossbar, every output value equal to TFLite's."""
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("PIL")
    from x2c.commands import layer as Lc
    try:
        rep, out = Lc.run(96, out=tmp_path / "l96")
    except (FileNotFoundError, StopIteration) as e:
        pytest.skip(f"BMsemi_Model files not available: {e}")
    assert rep["name"] == "Conv2D_95" and rep["exact"] and rep["differs_from_tflite"] == 0
    assert (rep["pes"], rep["crossbars"], rep["positions"]) == (1, 1, 400) and rep["output_shape"] == [20, 20, 4]
    assert sorted(p.name for p in out.iterdir()) == sorted(rep["files"])
    with pytest.raises(SystemExit, match="layers 1..102"):
        Lc.run(103, out=tmp_path / "bad")


def test_mapped_run_is_a_workflow_choice_and_in_the_summary(tmp_path, monkeypatch):
    yaml = pytest.importorskip("yaml")
    d = Path(__file__).resolve().parents[1] / ".github/workflows"
    wf = yaml.safe_load((d / "model.yml").read_text())          # "3 · Run a model", task = mapped or compare
    ins = wf[True]["workflow_dispatch"]["inputs"]
    assert {"mapped", "compare"} <= set(ins["task"]["options"]) and ins["layers"]["default"] == "all"
    assert len(ins) <= 25                                       # GitHub's limit since 2025-12-04
    shared = yaml.safe_load((d / "_run.yml").read_text())
    step = next(s for s in shared["jobs"]["run"]["steps"] if s.get("name", "").startswith("Mapped"))
    assert "env.RUN == 'mapped'" in step["if"] and "env.MAP_OP == 'mapped'" in step["if"]       # alone, or inside full
    assert 'x2c mapped "$M" --layers "$LAYERS"' in step["run"] and "file) M=\"$MODEL_FILE\"" in step["run"]
    import sys as _s
    _s.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tools import collect_results as C
    monkeypatch.setattr(C, "ROOT", tmp_path)
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    d = tmp_path / "deploy/yolo26n/mapped"
    d.mkdir(parents=True)
    (d / "report.json").write_text(json.dumps({"model": "yolo26n", "input": "bus.jpg", "layers_run": 102, "layers_in_file": 102,
                                               "exact_layers": 102, "all_exact": True, "output_values": 17505600,
                                               "differs_from_tflite": 0, "max_crossbars_one_layer": 96, "crossbars_hardware": 512,
                                               "layers_with_c_waves": 60, "layers_more_crossbars_than_file": [36, 89]}))
    C.main(["--run", "mapped", "--out", "results", "--expect", "deploy/yolo26n/mapped/report.json"])
    md = (tmp_path / "results/summary.md").read_text()
    assert "| yolo26n | bus.jpg | 102 of 102 | ✅ 102/102 | 17,505,600 | 96 of 512 crossbars | - | 60 | layers 36, 89 |" in md


def _write_mapping(g, path, filters_per_pe=8, row_fold=64):
    """A mapping file in the team's MAESTRO format for any .tflite (what every model's file looks like)."""
    import x2c.verification.tflite as T
    kind = {"CONV_2D": "Conv", "DEPTHWISE_CONV_2D": "DepthwiseConv", "FULLY_CONNECTED": "FC", "TRANSPOSE_CONV": "TransposeConv"}
    out = ["Network Test_AutoMapped {"]
    for i, op in enumerate(o for o in g.ops if o.type in T.CONV_OPS):
        a = T.matrix_attrs(g, op)
        C = a["C"] // a["groups"]
        taps = C * a["R"] * a["S"]
        rf = min(row_fold, taps)
        cf = -(-taps // rf)
        kg = -(-a["K"] // filters_per_pe)
        if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D"):
            Y = g.tensors[op.inputs[0]].shape[1]
            st = op.options["stride"][0]
        else:
            Y, st = 1, 1
        out += [f"    Layer L{i} {{", f"        Type: {kind[op.type]}", f"        Stride {{ X: {st}, Y: {st} }}",
                f"        Dimensions {{ K: {a['K']}, C: {C}, R: {a['R']}, S: {a['S']}, Y: {Y}, X: {Y} }}",
                "        Dataflow {", f"            // Optimized cost: {taps * 10} cycles; loop order K->C->RSYX.",
                f"            // K groups={kg}, C folds={cf}, C waves={cf}, row fold={rf}.",
                f"            SpatialMap({filters_per_pe},{filters_per_pe}) K;", "        }", "    }", ""]
    path.write_text("\n".join(out + ["}"]) + "\n")


def test_any_model_runs_on_the_crossbars_from_its_own_mapping_file(tmp_path):
    """G90: not only YOLO26n. The Keras MobileNetV2 test model (conv, depthwise, 1x1 and a fully connected layer) with
    a mapping file in the same format: checked against the model, layers run as mapped, every value equal to TFLite."""
    pytest.importorskip("ai_edge_litert")
    pytest.importorskip("PIL")
    import shutil
    import x2c.compiler.maestro as M
    import x2c.frontend.sources as S
    from x2c.commands import mapped as Mp
    from tests.helpers import FIXTURES
    tfl = tmp_path / "kmv2.tflite"
    shutil.copy(FIXTURES / "tflite" / "keras_mobilenet_v2.tflite", tfl)
    g = S.load(tfl)
    _write_mapping(g, tmp_path / "kmv2.m")                                # found next to the .tflite
    assert M.mapping_for(str(tfl)) == tmp_path / "kmv2.m"
    m = M.load(tmp_path / "kmv2.m")
    assert M.check(m, 512)[0] == [] and M.match(g, m["layers"]) == [] and len(m["layers"]) == 53
    from PIL import Image
    img = tmp_path / "pic.png"
    Image.fromarray(np.random.default_rng(90).integers(0, 256, size=(120, 160, 3), dtype=np.uint8)).save(img)
    rep, out = Mp.run(str(tfl), "1,2,52,53", str(img), out=tmp_path / "o")
    assert rep["all_exact"] and rep["layers_run"] == 4
    kinds = {r["op_type"] for r in rep["layers"]}
    assert kinds == {"CONV_2D", "DEPTHWISE_CONV_2D", "FULLY_CONNECTED"}
    big = next(r for r in rep["layers"] if r["layer"] == 52)                  # 1280 filters, 112 rows: 160 PEs
    assert big["crossbars"] == 160 * 2 and big["fits"] and big["c_waves"] == 2        # 64-row folds: 2 crossbars each
    bad = (tmp_path / "kmv2.m").read_text().replace("K: 10, C: 1280", "K: 12, C: 1280")
    (tmp_path / "kmv2.m").write_text(bad)
    with pytest.raises(SystemExit, match="cannot run"):
        Mp.run(str(tfl), "53", str(img), out=tmp_path / "o2")


# ====================================================================================================
# G98, corrected in G102: x2c coverage: where every op of an INT8 model runs, and what could move to the eFPGA
# ====================================================================================================
def _cov_graph(spec, scales=None, shapes=None):
    """spec: (type, inputs, outputs, options) per op; tensors are made as needed (int8, one scale and shape unless given)."""
    from types import SimpleNamespace as N
    scales, shapes = scales or {}, shapes or {}
    tensors = {}

    def t(i):
        if i not in tensors:
            sc, zp = scales.get(i, (0.1, 0))
            tensors[i] = N(index=i, shape=shapes.get(i, (8, 3, 3, 4)), dtype="int8", scale=[sc], zero_point=[zp], constant=False)
        return i
    ops = [N(index=k, type=ty, inputs=[t(i) for i in ins], outputs=[t(o) for o in outs], options=opt or {})
           for k, (ty, ins, outs, opt) in enumerate(spec)]
    return N(ops=ops, tensors=tensors)


def test_coverage_only_the_matrix_ops_run_on_the_chip_and_a_split_sum_is_finished_on_the_host():
    """The deployed engine returns sums. The optional epilogue engine could finish a conv only when ONE tile holds the
    whole sum (27 rows here), never a split one (36 rows > 32)."""
    from x2c.commands.coverage import analyse
    g = _cov_graph([("CONV_2D", [0, 100], [1], None),                                    # 36 rows: 2 tiles
                    ("LOGISTIC", [1], [2], None), ("MUL", [1, 2], [3], None),            # its SiLU
                    ("CONV_2D", [3, 101], [4], None), ("RELU", [4], [5], None),          # 27 rows: one tile, and its RELU
                    ("CONV_2D", [5, 102], [6], None), ("LOGISTIC", [6], [7], None), ("ADD", [6, 7], [8], None)],
                   shapes={101: (8, 3, 3, 3), 102: (8, 3, 3, 3)})
    rep = analyse(g)
    r = {x["op"]: x for x in rep["rows"]}
    assert [r[i]["runs_on"] for i in range(8)] == ["x2", "host", "host", "x2", "host", "x2", "host", "host"]
    assert [r[i]["could"] for i in range(5)] == [None, None, None, "epilogue", "epilogue"]
    assert "split over 2 tiles, the host adds the parts" in r[0]["why"] and "exists only on the host" in r[1]["why"]
    assert r[6]["could"] == "table8"                                  # the conv's output has 2 uses: not its epilogue
    assert rep["x2_ops_with_a_split_sum"] == 1
    assert rep["epilogue_engine"] == {"design": "x2_engine2_epi1", "convs_it_could_finish": 2, "host_ops_it_could_take": 1}


def test_coverage_says_what_a_block_would_cost_in_transfers():
    from x2c.commands.coverage import analyse
    same = {10: (0.1, 0), 11: (0.1, 0), 12: (0.1, 0)}
    diff = {20: (0.1, 0), 21: (0.2, 3), 22: (0.1, 0)}
    g = _cov_graph([("ADD", [10, 11], [12], None), ("ADD", [20, 21], [22], None), ("MAX_POOL_2D", [12], [13], None),
                    ("RESHAPE", [13], [14], None), ("SOFTMAX", [14], [15], None), ("MUL", [20, 21], [23], None)],
                   scales={**same, **diff})
    rep = analyse(g, clock_mhz=1.0)
    assert [x["runs_on"] for x in rep["rows"]] == ["host", "host", "host", "data", "host", "host"]
    assert [x["could"] for x in rep["rows"]] == ["add8_sat", "add8_rescale", "max8", None, None, "mul8_rescale"]
    n = 8 * 3 * 3 * 4
    b = {x["block"]: x for x in rep["blocks"]}
    assert (b["add8_rescale"]["values"], b["add8_rescale"]["bytes"]) == (n, 3 * n)          # two inputs in, one result back
    assert b["add8_rescale"]["seconds_to_move_the_bytes"] == round(3 * n / 1e6, 3) and b["max8"]["bytes"] == 2 * n
    assert "float32" in rep["rows"][4]["why"]


@pytest.mark.parametrize("model", ["keras_mobilenet_v2", "yolo26n"])
def test_coverage_agrees_with_the_epilogue_s_own_rule_on_real_models(model, tmp_path):
    """Which convs the epilogue engine could finish: coverage vs compiler/program.py fits (what x2c eval epilogue uses),
    an independent path. YOLO26n: 16 of 102 convs, 11 of them with SiLU (22 ops), as measured in docs/results.md."""
    pytest.importorskip("tflite")
    import x2c.compiler.program as EP
    import x2c.frontend.sources as S
    from tests.helpers import FIXTURES, yolo_full_int8_file
    from x2c.commands import coverage as C
    from x2c.verification import tflite as T
    f = yolo_full_int8_file() if model == "yolo26n" else FIXTURES / "tflite/keras_mobilenet_v2.tflite"
    if f is None:
        pytest.skip("needs the BMsemi_Model clone")
    assert C.main([str(f), "--out", str(tmp_path)]) == 0
    rep = json.loads((tmp_path / "coverage.json").read_text())
    g = S.load(str(f))
    fits = {op.index for op in g.ops if op.type in ("CONV_2D", "DEPTHWISE_CONV_2D") and EP.fits(
        T.conv_layer(g, op, np.zeros(g.tensors[op.inputs[0]].shape[1:], np.int8), compute=False), 32)[0]}
    assert fits == {r["op"] for r in rep["rows"] if r["runs_on"] == "x2" and r["could"] == "epilogue"}
    if model == "yolo26n":
        assert rep["epilogue_engine"]["convs_it_could_finish"] == 16 and rep["epilogue_engine"]["host_ops_it_could_take"] == 22
        assert rep["runs_on"] == {"x2": 102, "host": 230, "data": 108}
    else:
        assert rep["runs_on"]["x2"] == 53 and {b["block"] for b in rep["blocks"]} == {"add8_rescale", "avgpool8"}
    assert "x2c does not deploy this engine" in (tmp_path / "COVERAGE.md").read_text()


def test_coverage_a_float_operation_is_no_work_for_an_int8_block():
    """op_mix: DEQUANTIZE -> ELU -> AVERAGE_POOL_2D works on float values; its three INT8 poolings could use a block."""
    pytest.importorskip("tflite")
    import x2c.frontend.sources as S
    from tests.helpers import FIXTURES
    from x2c.commands.coverage import analyse
    g = S.load(str(FIXTURES / "tflite/op_mix.tflite"))
    rep = analyse(g)
    r = {x["op"]: x for x in rep["rows"]}
    floats = {op.index: op.type for op in g.ops if str(g.tensors[op.outputs[0]].dtype).startswith("float")}
    assert sorted(floats.values()) == ["AVERAGE_POOL_2D", "DEQUANTIZE", "ELU"]
    assert all(r[i]["could"] is None and "float" in r[i]["why"] for i in floats)
    assert next(b["ops"] for b in rep["blocks"] if b["block"] == "avgpool8") == 3


def test_coverage_keeps_integer_index_arithmetic_on_the_host():
    from x2c.commands.coverage import analyse
    g = _cov_graph([("ADD", [30, 31], [32], None), ("MUL", [30, 31], [33], None)])
    for i in (30, 31, 32, 33):
        g.tensors[i].dtype, g.tensors[i].scale, g.tensors[i].zero_point = "int64", [], []
    rep = analyse(g)
    assert [r["runs_on"] for r in rep["rows"]] == ["host", "host"] and rep["blocks"] == []
    assert "index arithmetic" in rep["rows"][0]["why"]


# ---- add8_rescale: TFLite's INT8 ADD with different scales, as an eFPGA block (correct, not worth connecting: G102) ----
def _add_graph(sa, za, sb, zb, so, zo, kind="ADD", act=None):
    from types import SimpleNamespace as N
    t = {i: N(index=i, shape=(1, 4, 4, 8), dtype="int8", scale=[s], zero_point=[z])
         for i, (s, z) in enumerate([(sa, za), (sb, zb), (so, zo)])}
    return N(ops=[N(index=7, type=kind, inputs=[0, 1], outputs=[2], options={"activation": act})], tensors=t)


_ADD_CASES = [(0.0236, -3, 0.0412, 5, 0.0519, -1, "ADD", None), (0.1, 10, 0.05, -20, 0.08, 0, "SUB", None),
              (0.02, 0, 0.03, -128, 0.04, -128, "ADD", "RELU")]


@pytest.mark.parametrize("case", _ADD_CASES)
def test_add8_rescale_golden_is_tflites_own_kernel_on_every_input_pair(case):
    from x2c.compiler import add8_rescale as R
    from x2c.verification import tflite as T
    g = _add_graph(*case)
    op = g.ops[0]
    a, b = np.meshgrid(np.arange(-128, 128), np.arange(-128, 128))
    A, B = a.ravel().astype(np.int8), b.ravel().astype(np.int8)
    assert np.array_equal(R.golden(A, B, R.params_from_op(g, op)), T.OPS[op.type](g, op, A, B)[0].astype(np.int64))


@pytest.mark.slow
@pytest.mark.skipif(not (shutil.which("yowasp-yosys") or shutil.which("yosys")), reason="needs Yosys")
def test_add8_rescale_verilog_passes_every_input_pair_and_a_plain_add_does_not():
    from x2c.compiler import add8_rescale as R
    p = R.params_from_op(_add_graph(*_ADD_CASES[1]), _add_graph(*_ADD_CASES[1]).ops[0])
    r = R.verify(p)
    assert r["status"] == "pass" and r["vectors"] == 65536
    plain = ("module add8_rescale(input wire signed [7:0] a, input wire signed [7:0] b, output wire signed [7:0] y);\n"
             " wire signed [8:0] s = a - b; assign y = (s > 127) ? 8'sd127 : (s < -128) ? -8'sd128 : s[7:0];\nendmodule\n")
    bad = R.verify(p, plain)
    assert bad["status"] == "fail" and bad["stage"] == "function"


def test_block_command_writes_one_verilog_file_per_rescaling_add(tmp_path):
    pytest.importorskip("tflite")
    from tests.helpers import FIXTURES
    from x2c.commands import block as Bk
    assert Bk.main([str(FIXTURES / "tflite/keras_mobilenet_v2.tflite"), "--out", str(tmp_path)]) == 0
    s = json.loads((tmp_path / "summary.json").read_text())
    assert s["blocks"] == 10 and s["verified"] is False and len(list(tmp_path.glob("add8_rescale_op*.v"))) == 10
    assert "module add8_rescale" in (tmp_path / s["ops"][0]["file"]).read_text()


# ---- G100: ONE shared add8_rescale block, each layer's numbers loaded as data ----
def test_shared_block_load_bytes_and_unsupported_layers():
    from x2c.compiler import add8_rescale as R
    p = R.params_from_op(_add_graph(*_ADD_CASES[0]), _add_graph(*_ADD_CASES[0]).ops[0])
    b = R.shared_load_bytes(p)
    assert len(b) == 21 and all(0 <= v < 256 for v in b)
    assert sum(b[i] << (8 * i) for i in range(4)) == p["m1"] and b[12:15] == [-p["s1"], -p["s2"], -p["so"]]
    left = dict(p, so=2)                                    # a left shift: not computed, reported
    assert "right shifts" in R.shared_unsupported(left)
    with pytest.raises(ValueError, match="right shifts"):
        R.shared_load_bytes(left)


@pytest.mark.slow
@pytest.mark.skipif(not shutil.which("iverilog"), reason="needs Icarus Verilog")
def test_shared_block_equals_tflite_on_every_pair_for_real_and_rounding_stress_layers():
    from x2c.compiler import add8_rescale as R
    layers = [R.params_from_op(_add_graph(*c), _add_graph(*c).ops[0]) for c in _ADD_CASES] + R.rounding_stress_params(n=2)
    for p in layers:
        r = R.simulate_shared(p)
        # real layers take at most 90 clocks; the stress layers' big input shifts take a few more
        assert r["status"] == "pass" and r["vectors"] == 65536 and r["max_clocks"] <= 110, (p, r["first_mismatches"])


@pytest.mark.slow
@pytest.mark.skipif(not shutil.which("iverilog"), reason="needs Icarus Verilog")
def test_shared_block_rounding_mistakes_are_caught_by_the_stress_layers(tmp_path):
    from x2c.compiler import add8_rescale as R
    from pathlib import Path
    good = (Path(__file__).resolve().parents[1] / R.SHARED_RTL).read_text()
    bad = tmp_path / "bad.v"
    for a, b in [("wire signed [33:0] r = {P[32:0], d7} + d6;", "wire signed [33:0] r = {P[32:0], d7};"),
                 ("if (t < 0 && e != 5'd0) t <= t - 34'sd1;", ";")]:
        assert good.count(a) == 1
        bad.write_text(good.replace(a, b))
        assert any(R.simulate_shared(p, rtl=bad)["mismatches"] for p in R.rounding_stress_params(n=4)), a
    # the low clamp only matters with RELU (range starts at zo): a RELU layer catches it
    relu = _add_graph(0.02, 0, 0.03, -128, 0.04, -50, "ADD", "RELU")
    bad.write_text(good.replace("if (x8 < $signed(rd)) x8 <= rd;", ";"))
    assert R.simulate_shared(R.params_from_op(relu, relu.ops[0]), rtl=bad)["mismatches"] > 0
