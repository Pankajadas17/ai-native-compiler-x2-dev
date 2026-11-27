// test stub with the engine's ports: accumulator n holds n * 123457 - 600000 (no X2, no commands); READ_REG as in the
// engine (the chosen accumulator registered before the byte mux)
module x2_engine2 #(parameter integer CELL_BITS = 1, parameter integer READ_REG = 0) (
    input wire clk, input wire rst, input wire [11:0] cmd_data, input wire cmd_hi, input wire cmd_strobe,
    output wire [1:0] cmd_ready, input wire acc_clear, output wire [1:0] idle, input wire [3:0] acc_sel,
    input wire [1:0] byte_sel, output wire [7:0] acc_byte);
    wire signed [31:0] w = $signed({28'd0, acc_sel}) * 32'sd123457 - 32'sd600000;
    reg signed [31:0] w_r;
    always @(posedge clk) w_r <= w;
    wire signed [31:0] v = READ_REG ? w_r : w;
    assign acc_byte = v[8*byte_sel +: 8];
    assign cmd_ready = 2'b11;
    assign idle = 2'b11;
endmodule
