"""Free checks that the new graders reward a good answer and reject weak or unsafe ones.
    uv run --all-extras pytest -q benchmarks/test_graders.py"""
import shutil, sys
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rtl_tasks as t

M = [("8'sd127 :", "8'sd126 :"), ("? -8'sd128", "? -8'sd127"), ("(s > 9'sd127)", "(s > 9'sd128)")]
GOOD_SVA = ("assert (y == ((($signed(a) + $signed(b)) > 127) ? 127 : "
            "(($signed(a) + $signed(b)) < -128) ? -128 : ($signed(a) + $signed(b))));")
TB = """module tb;
  reg signed [7:0] a, b; wire signed [7:0] y; integer i, j, s, bad;
  add8_sat dut(.a(a), .b(b), .y(y));
  initial begin
    bad = 0;
    for (i = -128; i < 128; i = i + 1) for (j = -128; j < 128; j = j + 1) begin
      a = i; b = j; #1; s = i + j; if (s > 127) s = 127; if (s < -128) s = -128;
      if ($signed(y) !== s) bad = 1;
    end
    if (bad) $display("TEST_FAIL"); else $display("TEST_PASS");
    $finish;
  end
endmodule
"""


@pytest.mark.skipif(not shutil.which("iverilog"), reason="needs Icarus Verilog")
def test_testbench():
    assert t.grade_tb(TB, "add8_sat", M)["score"] == 1.0
    assert t.grade_tb("module tb; initial $fopen(\"x\"); endmodule", "add8_sat", M)["score"] == 0.0


def test_assertions():
    good = t.grade_sva(GOOD_SVA, "add8_sat", M)
    assert good["formal"] and good["score"] == 1.0, good
    assert t.grade_sva("assert (1'b1);", "add8_sat", M)["score"] == 0.0
    assert t.grade_sva("assume (a == 0); assert (y == b);", "add8_sat", M)["score"] == 0.0
    assert t.grade_sva("assert (y == a);", "add8_sat", M)["false_positive"]


def test_formal_rtl():
    from x2c.agents.rtl_agent import reference
    good = t.grade_rtl("add8_sat", reference("add8_sat"))
    assert good["compile"] and good["sim"] and good["formal"]
    broken = t.grade_rtl("add8_sat", reference("add8_sat").replace("8'sd127 :", "8'sd126 :"))
    assert broken["compile"] and not broken["sim"] and not broken["formal"]
    assert t.verilog_of("<think>module x; endmodule</think>```verilog\nmodule y; endmodule\n```") == "module y; endmodule"


def test_the_choice_per_agent_follows_the_written_rule():
    """decide(): only pipeline tasks count; a crash rules a model out; a model within the leader's run-to-run spread
    ties and the cheaper one wins; a steady leader is not beaten by a flaky, cheaper model."""
    import agent_benchmark as ab
    row = lambda m, a, t, k, s, c=0.01, st="ok": {"model": m, "model_id": m, "agent": a, "task": t, "repeat": k,
                                                  "score": s, "cost_usd": c, "status": st}
    rows = []
    for k in range(3):
        rows += [row("steady", "A2", "rtl:x", k, 1.0, 0.05), row("flaky", "A2", "rtl:x", k, [1, 1, 0][k], 0.01)]
        rows += [row("noisy", "A1", "plan:g", k, [1, .5, 1][k], 0.05), row("cheap", "A1", "plan:g", k, [.5, 1, .9][k], 0.005)]
        rows += [row("best", "A3", "diag:c", k, 1.0, 0.01, "timeout" if k == 1 else "ok"), row("ok", "A3", "diag:c", k, .9)]
        rows += [row("ok", "A3", "classify:c", k, 0.0)]                                   # supporting: does not decide
    d = ab.decide(rows, ["steady", "flaky", "noisy", "cheap", "best", "ok"])["agents"]
    assert d["A2"]["chosen"] == "steady"
    assert d["A1"]["chosen"] == "cheap" and "tied" in d["A1"]["why"]
    assert d["A3"]["chosen"] == "ok" and next(c for c in d["A3"]["candidates"] if c["model"] == "best")["out"]
    assert d["A4"]["chosen"] is None and not d["A4"]["candidates"]
    assert all(v.get("preliminary") is False for k, v in d.items() if v.get("chosen"))


def test_a_rate_limit_is_retried_not_counted():
    import agent_benchmark as ab
    assert ab._rate_limited({"status": "llm_error", "llm_errors": ["no model available: qwen/qwen3-coder: rate limit (429)"]})
    assert not ab._rate_limited({"status": "llm_error", "llm_errors": ["500 busy"]})
    assert not ab._rate_limited({"status": "ok", "llm_errors": ["429"]})
