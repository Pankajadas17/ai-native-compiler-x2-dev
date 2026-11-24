"""A2 benchmark designs (alu8, mac8, fifo4x8) and the gate-netlist simulator that checks clocked designs.
Needs Yosys (pip install yowasp-yosys)."""
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pytest

from x2c.verification import rtl_check
from x2c.verification.rtl_bench import BENCH_OPS, REFERENCE_BENCH as R, check_bench, describe_bench

try:
    rtl_check._yosys()
    HAVE = True
except RuntimeError:
    HAVE = False
pytestmark = pytest.mark.skipif(not HAVE, reason="Yosys not installed (pip install yowasp-yosys)")


@pytest.mark.parametrize("op", sorted(BENCH_OPS))
def test_reference_designs_pass(op):
    r = check_bench(op, R[op])
    assert r["status"] == "pass" and r["vectors"] > 1000 and "NOT silicon" in r["evidence_level"]
    assert (r["flip_flops"] > 0) == BENCH_OPS[op]["clocked"]


WRONG = [  # (design, change, stage that must catch it)
    ("mac8", ("if (rst || clr) acc <= 32'sd0;\n    else if (en)", "if (en)"), "function"),        # no reset: random start
    ("mac8", ("else if (en) acc", "else acc"), "function"),                                       # ignores en
    ("mac8", ("acc + a * b", "acc + {{16{1'b0}}, a * b}"), "function"),                           # product not sign-extended
    ("mac8", ("posedge clk", "negedge clk"), "structure"),                                        # wrong clock edge
    ("fifo4x8", ("(n != 3'd4) ||", "(n != 3'd3) ||"), "function"),                                # full one entry early
    ("fifo4x8", ("((n != 3'd4) || do_pop)", "(n != 3'd4)"), "function"),                          # no push when full + pop
    ("fifo4x8", ("assign dout = mem[rd];", "reg [7:0] d2; always @(*) if (n != 0) d2 = mem[rd]; assign dout = d2;"),
     "structure"),                                                                                # a latch
    ("alu8", ("a >>> b[2:0]", "a >> b[2:0]"), "function"),                                        # logical, not arithmetic
    ("alu8", ("(a < b)", "($unsigned(a) < $unsigned(b))"), "function"),                           # unsigned compare
    ("alu8", ("output reg signed [7:0] y);", "output reg signed [7:0] y, input clk);"), "structure"),  # extra port
]


@pytest.mark.parametrize("op,change,stage", WRONG)
def test_wrong_designs_are_caught(op, change, stage):
    assert change[0] in R[op]
    r = check_bench(op, R[op].replace(*change))
    assert r["status"] == "fail" and r["stage"] == stage, r
    if stage == "function":
        m = r["mismatches"][0]
        assert {"cycle", "output", "expected", "got", "inputs_this_cycle"} <= set(m)


def test_a_combinational_design_must_not_have_registers():
    reg = R["alu8"].replace("always @(*) begin", "always @(posedge op[0]) begin")
    assert check_bench("alu8", reg)["stage"] == "structure"


def test_bad_text_never_raises():
    assert check_bench("fifo4x8", "module fifo4x8(; endmodule")["stage"] == "structure"
    assert check_bench("mac8", "`include \"x.v\"")["stage"] == "screen"
    assert check_bench("nope", "module x; endmodule")["stage"] == "screen"


def test_the_spec_says_what_the_checker_assumes():
    d = describe_bench("mac8")
    assert d["clocked"] and "random" in d["timing"] and {p["name"] for p in d["ports"]} >= {"clk", "rst", "acc"}
    assert not describe_bench("alu8")["clocked"]


def test_the_gate_simulator_matches_the_golden_models_of_the_fabric_operators():
    """An independent check of verification/netsim.py: the 4 fabric operators lowered to gates give exactly the
    NumPy golden model on every rtl_check vector."""
    from x2c.agents.rtl_agent import REFERENCE_VERILOG
    from x2c.verification.netsim import LOWER, Netlist
    for op, src in REFERENCE_VERILOG.items():
        with tempfile.TemporaryDirectory() as d:
            Path(d, "dut.v").write_text(src)
            subprocess.run([rtl_check._yosys(), "-q", "-p", f"read_verilog -sv dut.v; hierarchy -top {op}; {LOWER}; "
                            "write_json n.json"], cwd=d, check=True)
            nl = Netlist(Path(d, "n.json").read_text(), op)
        s, vec = rtl_check.OPS[op], rtl_check.vectors_for(op)
        n = len(next(iter(vec.values())))
        ins = {k: (np.asarray(v, dtype=np.int64) & ((1 << s["inputs"][k]) - 1))[None, :] for k, v in vec.items()}
        got = nl.run(ins, 1, n, clocked=False)[s["output"][0]][0]
        want = np.asarray(s["golden"](vec), dtype=np.int64) & ((1 << s["output"][1]) - 1)
        assert (got == want).all(), op


def test_a2_mock_verifies_and_saves_the_bench_suite(tmp_path, monkeypatch):
    from x2c.commands import agent_a2
    monkeypatch.chdir(tmp_path)
    assert agent_a2.main(["--suite", "bench", "--out-dir", "out"]) == 0
    rows = json.loads((tmp_path / "reports" / "rtl_bench_report.json").read_text())
    assert [r["op"] for r in rows] == list(BENCH_OPS) and all(r["verified"] and r["suite"] == "bench" for r in rows)
    assert all((tmp_path / "out" / f"{op}.v").is_file() for op in BENCH_OPS)
    assert not (tmp_path / "reports" / "rtl_agent_report.json").exists()          # the fabric report is not touched


def test_a2_uses_the_bench_prompt_and_checker_for_bench_designs(tmp_path):
    from x2c.agents import rtl_agent
    assert rtl_agent.suite_of("mac8") == "bench" and rtl_agent.suite_of("relu8") == "fabric"
    with pytest.raises(ValueError):
        rtl_agent.suite_of("nope")
    s = rtl_agent._Session("fifo4x8")
    assert s.get_spec()["clocked"] and s.submit_verilog(R["fifo4x8"])["status"] == "pass"
    assert "posedge clk" in rtl_agent.BENCH_PROMPT and "combinational" in rtl_agent.RTL_PROMPT


def test_a_failed_design_is_kept_for_diagnosis_but_never_saved_as_verified(tmp_path):
    """Qwen failed fifo4x8 in every run on 2026-11-24, and the failed Verilog was thrown away, so nobody could tell a
    model mistake from an unclear spec. The last failed attempt is now kept in reports/a2_failed/ (never in out_dir)
    with the first mismatches in the result."""
    from x2c.agents.llm_client import Action
    from x2c.agents.rtl_agent import run_rtl_agent
    wrong = R["fifo4x8"].replace("(n != 3'd4) ||", "(n != 3'd3) ||")

    class AlwaysWrong:
        def start(self, goal, tool_schemas, system_prompt=None):
            return Action("tool_calls", calls=[("get_spec", {})])

        def send_tool_results(self, results, force_final=False):
            return Action("tool_calls", calls=[("submit_verilog", {"verilog": wrong})])
    r = run_rtl_agent(AlwaysWrong(), "fifo4x8", out_dir=str(tmp_path / "out"), log_path=str(tmp_path / "log.jsonl"),
                      failed_dir=str(tmp_path / "failed"))
    assert not r["verified"] and r["verilog_path"] is None and not (tmp_path / "out").exists()
    kept = (tmp_path / "failed" / "fifo4x8.v").read_text()
    assert kept.startswith("// NOT VERIFIED") and "(n != 3'd3)" in kept and r["failed_attempt_path"].endswith("fifo4x8.v")
    m = r["last_mismatches"][0]
    assert m["output"] in ("full", "dout", "count", "empty") and "cycle" in m


# Qwen's last fifo4x8 attempt on 2026-11-24 (kept in reports/a2_failed/fifo4x8.v), lightly reformatted.
QWEN_FIFO = """module fifo4x8 (
    input clk, input rst, input push, input pop, input [7:0] din,
    output reg [7:0] dout, output reg empty, output reg full, output reg [2:0] count);
    reg [7:0] mem [0:3];
    reg [1:0] rd_ptr;
    reg [1:0] wr_ptr;
    always @(posedge clk) begin
        if (rst) begin
            rd_ptr <= 0; wr_ptr <= 0; count <= 0; empty <= 1; full <= 0; dout <= 0;
        end else begin
            if (pop && !empty) begin rd_ptr <= rd_ptr + 1; count <= count - 1; end
            if (push && (!full || pop)) begin mem[wr_ptr] <= din; wr_ptr <= wr_ptr + 1; count <= count + 1; end
            if (!empty) begin dout <= mem[rd_ptr]; end
        end
    end
    always @(*) begin empty = (count == 0); full = (count == 4); end
endmodule
"""


def test_a_signal_with_two_drivers_is_a_structure_error_with_a_hint():
    """Qwen drove empty/full from the clocked reset branch AND from always @(*). Yosys's later optimisation used to
    'resolve' that silently, so it reached the function stage; check -assert now runs right after proc."""
    r = check_bench("fifo4x8", QWEN_FIFO)
    assert r["stage"] == "structure" and "conflicting drivers" in r["errors"][0]
    assert r["hints"] and "exactly one driver" in r["hints"][0]


def test_every_wrong_output_is_shown_with_the_cycles_before_it():
    """With the double driver removed, Qwen's FIFO still has a registered (late) dout and a count that goes UP on a
    push + pop in the same cycle. The feedback must show each wrong output, not 6 copies of the first one."""
    r = check_bench("fifo4x8", QWEN_FIFO.replace("empty <= 1; full <= 0; ", ""))
    assert r["stage"] == "function" and set(r["wrong_per_output"]) == {"dout", "empty", "full", "count"}
    shown = {m["output"] for m in r["mismatches"]}
    assert shown == {"dout", "empty", "full", "count"} and len(r["mismatches"]) <= 8
    later = [m for m in r["mismatches"] if m["cycle"] > 0]
    assert later and all(len(m["earlier_cycles"]) == min(3, m["cycle"]) for m in later)
    push_pop = [m for m in r["mismatches"] if m["output"] == "count" and m["inputs_this_cycle"]["push"]
                and m["inputs_this_cycle"]["pop"]]
    assert push_pop and push_pop[0]["got"] == push_pop[0]["expected"] + 1      # count went up instead of staying


def test_the_fifo_spec_names_its_convention():
    assert "first-word fall-through" in describe_bench("fifo4x8")["behaviour"]


def test_a_single_output_design_still_gets_8_examples():
    """G13 showed 2 mismatches per wrong output; for the one-output ALU that cut the feedback from 6 examples to 2,
    and Qwen then failed alu8 in 2 of 3 runs on 2026-11-24 (it had passed 3 of 3 before). Now: round robin up to 8."""
    r = check_bench("alu8", R["alu8"].replace("a >>> b[2:0]", "a >> b[2:0]"))
    assert r["stage"] == "function" and len(r["mismatches"]) == 8 and {m["output"] for m in r["mismatches"]} == {"y"}
    assert r["errors"][0].startswith("60/")
