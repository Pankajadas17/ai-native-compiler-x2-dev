module table8 (
    input clk,
    input we,
    input [7:0] waddr,
    input [7:0] wdata,
    input [7:0] x,
    output reg [7:0] y
);
    // 256-byte memory
    reg [7:0] mem [0:255];
    always @(posedge clk) begin
        y <= mem[x];
        if (we) begin
            mem[waddr] <= wdata;
        end
    end
endmodule