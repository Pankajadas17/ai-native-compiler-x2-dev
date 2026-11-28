"""G19: the frozen fabric profile, pins by role and transfer protocol, and A1's plans checked against them.
Needs neither BMsemi_Model nor an LLM (a small synthetic graph, like tests/test_chip_partition.py)."""
import copy
import json
from pathlib import Path

import pytest

from x2c.chip import fabric_budget as fb
from x2c.chip import fabric_costs
from x2c.compiler.ir import IRGraph, IRNode, TensorType
from x2c.compiler.partition import has_chip, load_hardware, plan_from_targets, propose_partition_baseline, validate_partition

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def hw():
    h = load_hardware()
    if not has_chip(h):
        pytest.skip("hardware_config.json is the old 0.1 file: run x2c chip config")
    return h


def graph(extra_add=True, pool=False):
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
    profile = json.loads((ROOT / "specifications" / "chip_profile.json").read_text())
    assert fb.check_profile(profile) == []
    assert fb.FROZEN["resources"] == {"logic_cells": 2160, "pins": 36, "ram32x4": 36, "macc": 18, "x2_blocks": 2,
                                      "gbuf": 4, "sys_reset": 1}
    changed = copy.deepcopy(profile)
    changed["fabric"]["resources"]["MACC_8x8_20"] = 20
    assert any("macc" in e for e in fb.check_profile(changed))


def test_the_28_example_pins_are_not_the_capacity():
    profile = json.loads((ROOT / "specifications" / "chip_profile.json").read_text())
    assert len(profile["io"]["general_pins"]) == 28 and profile["io"]["iobuf_sites"] == 36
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


def test_a1_plans_carry_the_efpga_view_and_fit(hw):
    g = graph()
    plan = propose_partition_baseline(g, hw)
    v = plan["efpga"]
    assert v["blocks"] == ["x2_engine", "requant", "relu", "add"]
    assert v["pins"]["used"] == 36 and v["pins"]["free"] == 0 and v["fits"]          # x2_engine2_ops: 35 + op_sel
    assert v["pins"]["design"] == "x2_engine2_ops" and v["pins"]["by_role"]["select"] == 7
    assert [s["kind"] for s in v["pins"]["protocol"]] == ["serialized", "multiplexed", "multiplexed"]
    assert v["used"]["logic_cells"] <= 2160 and v["uncosted_nodes"] == []
    assert validate_partition(g, plan, hw) == []
    assert "pins 36/36" in fb.summary_line(v)


def test_the_engine_alone_keeps_its_35_pins():
    p = fb.io_plan(["x2_engine"], {"blocks": {}})
    assert p["used"] == 35 and p["free"] == 1 and p["design"] == "x2_engine2_4bit"


def test_nodes_without_a_measured_block_are_listed_not_guessed(hw):
    g = graph(pool=True)
    plan = propose_partition_baseline(g, hw)
    assert [u["node"] for u in plan["efpga"]["uncosted_nodes"]] == ["pool"]
    assert not plan["efpga"]["complete"] and validate_partition(g, plan, hw) == []


def test_the_validator_recomputes_the_efpga_view(hw):
    g = graph()
    plan = propose_partition_baseline(g, hw)
    bad = copy.deepcopy(plan)
    bad["efpga"]["used"]["logic_cells"] = 10
    assert any("plan.efpga.used" in e for e in validate_partition(g, bad, hw))
    gone = copy.deepcopy(plan)
    del gone["efpga"]
    assert any("plan.efpga is missing" in e for e in validate_partition(g, gone, hw))


def _over_budget_errors(g, hw, monkeypatch, costs):
    monkeypatch.setattr(fabric_costs, "load", lambda root=None: costs)
    plan = plan_from_targets(g, hw, {n.name: t for n, t in zip(g.nodes, ["io", "x2", "efpga", "x2", "efpga", "io"])})
    return [e for e in validate_partition(g, plan, hw) if e.startswith("over the frozen fabric budget: logic_cells")]


def test_a_plan_over_the_frozen_budget_is_rejected(hw, monkeypatch):
    """Both routes of fabric_costs.estimate, whatever chip_build/ holds on this machine (a laptop with the combined
    engine builds measures them fresh; the stored table has none)."""
    g = graph()
    base = fabric_costs.load()
    # 1. no combined design built: the per-block sum, engine + requant + relu + add > 2160
    big = copy.deepcopy(base)
    for name, _ in fabric_costs.COMBINED:
        big["blocks"].pop(name, None)
    big["blocks"]["x2_engine"]["used"]["logic_cells"] = 2100
    assert _over_budget_errors(g, hw, monkeypatch, big)
    # 2. a combined design built on the chip (engine + all three operators in one design) that is over the budget
    combined = copy.deepcopy(base)
    combined["blocks"]["engine_ops"] = {"design": "x2_engine2_ops", "status": "measured", "fmax_mhz": 14.0,
                                        "used": {"logic_cells": 2200, "pins": 35, "x2_blocks": 2}}
    assert _over_budget_errors(g, hw, monkeypatch, combined)
