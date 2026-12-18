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
