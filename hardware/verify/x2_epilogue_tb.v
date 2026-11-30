// x2c: testbench of hardware/operators/x2_epilogue.v. Reads `vectors.hex` (one 48-bit word per line):
//   [47:44] = 1: load   field [41:40], addr [39:32], data [7:0]
//   [47:44] = 2: value  channel k [43:40], the X2 sum [31:0] (bytes fed low first, with random 0-2 clock gaps)
//   [47:44] = 0: end
// Prints one line per value: "Y <k> <y as signed decimal> <clocks from start to done>".
`timescale 1ns/1ps
module x2_epilogue_tb;
    reg clk = 0, rst = 1, we = 0, start = 0, in_valid = 0;
    reg [1:0] field; reg [7:0] addr, data, in_byte; reg [3:0] k;
    wire done; wire [7:0] y;
    x2_epilogue dut (.clk(clk), .rst(rst), .we(we), .field(field), .addr(addr), .data(data), .start(start), .k(k),
                     .in_valid(in_valid), .in_byte(in_byte), .done(done), .y(y));
    always #5 clk = ~clk;
    reg [47:0] v [0:65535];
    integer i, b, n, gap, seed;
    initial begin
        seed = 7;
        $readmemh("vectors.hex", v);
        repeat (2) @(posedge clk);
        rst <= 0;
        for (i = 0; v[i][47:44] != 4'd0; i = i + 1) begin
            @(posedge clk);
            if (v[i][47:44] == 4'd1) begin
                we <= 1; field <= v[i][41:40]; addr <= v[i][39:32]; data <= v[i][7:0];
                @(posedge clk); we <= 0;
            end else begin
                start <= 1; k <= v[i][43:40];
                @(posedge clk); start <= 0;
                n = 1;
                for (b = 0; b < 4; b = b + 1) begin
                    gap = {$random(seed)} % 3;
                    repeat (gap) begin @(posedge clk); n = n + 1; end
                    in_valid <= 1; in_byte <= v[i][8 * b +: 8];
                    @(posedge clk); in_valid <= 0; n = n + 1;
                end
                while (!done) begin @(posedge clk); n = n + 1; end
                $display("Y %0d %0d %0d", v[i][43:40], $signed(y), n);
            end
        end
        $finish;
    end
endmodule
