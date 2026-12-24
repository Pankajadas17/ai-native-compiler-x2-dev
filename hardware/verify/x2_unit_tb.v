`timescale 1ns/1ps
// x2c testbench: x2_unit (x2_engine3.v) alone, one command per line of vectors.hex (tests/test_efpga.py):
//   word (compiler/efpga.py word())  s (the 32-bit sum that the crossbar engine would hold)
// Prints "V <result> <clocks from the command to ready>" for every command whose result is read.
module x2_unit_tb;
  reg clk = 0; always #5 clk = ~clk;
  reg rst = 1, strobe = 0, hi = 0; reg [11:0] cmd = 0; reg [1:0] byte_sel = 0;
  wire [1:0] seq; wire busy; wire [7:0] q;
  reg [31:0] s = 0, s_r = 0, op, v; integer f, code, n;
  always @(posedge clk) s_r <= s;                        // the engine's READ_REG register
  x2_unit dut (.clk(clk), .rst(rst), .strobe(strobe), .hi(hi), .cmd(cmd), .seq(seq), .raw(s_r[8*seq +: 8]), .byte_sel(byte_sel), .busy(busy), .q(q));
  initial begin
    f = $fopen("vectors.hex", "r");
    repeat (3) @(negedge clk); rst = 0; @(negedge clk);
    while (!$feof(f)) begin
      code = $fscanf(f, "%h %h\n", op, v);
      if (code == 2) begin
        s = v;
        if (op[24]) begin strobe = 1; hi = 0; cmd = {4'd0, op[19:12]}; @(negedge clk); end
        strobe = 1; hi = 1; cmd = op[11:0]; @(negedge clk); strobe = 0; n = 0;
        while (busy) begin @(negedge clk); n = n + 1; end
        if (op[27:26] == 2'd1) $display("V %0d %0d", $signed(q), n);
        if (op[27:26] == 2'd2) begin
          byte_sel = 0; #1 v[7:0] = q; byte_sel = 1; #1 v[15:8] = q; byte_sel = 2; #1 v[23:16] = q; byte_sel = 3; #1 v[31:24] = q;
          $display("V %0d %0d", $signed(v), n);
        end
      end
    end
    $finish;
  end
endmodule
