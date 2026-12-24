// x2c: the empty slot of x2_engine3.v while nobody has written matmul8. It computes nothing, and synthesis removes it. The real
// circuit is agent A2's job (verification/gap_circuits.py describes it); once it is in agent_store/a2 it is built in instead.
module matmul8 (input clk, input en, input first, input signed [7:0] a, input signed [7:0] b,
                input signed [7:0] za, input signed [7:0] zb, output signed [31:0] sum);
    assign sum = 32'sd0;
endmodule
