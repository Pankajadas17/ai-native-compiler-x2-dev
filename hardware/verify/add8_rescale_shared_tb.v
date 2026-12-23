// Testbench for add8_rescale_shared.v: loads one layer's numbers (params.hex: 21 bytes, addr 0..20), then runs every
// line of vectors.hex ("a b expected", hex bytes) and compares y. Prints the first mismatches and one summary line:
//   SUMMARY <vectors> <mismatches> <most clocks from start to done>
`timescale 1ns/1ps
module add8_rescale_shared_tb;
    reg clk = 0, rst = 1, we = 0, start = 0, in_valid = 0;
    reg [4:0] addr = 0;
    reg [7:0] data = 0;
    wire done;
    wire [7:0] y;
    add8_rescale_shared dut (.clk(clk), .rst(rst), .we(we), .addr(addr), .data(data), .start(start),
                             .in_valid(in_valid), .done(done), .y(y));
    always #5 clk = ~clk;

    reg [7:0] params [0:20];
    reg [23:0] vec [0:65535];
    integer i, n, bad, clocks, most;
    initial begin
        $readmemh("params.hex", params);
        for (n = 0; n < 65536; n = n + 1) vec[n] = 24'hxxxxxx;
        $readmemh("vectors.hex", vec);
        n = 0;
        while (n < 65536 && vec[n] !== 24'hxxxxxx) n = n + 1;
        @(posedge clk); rst <= 0;
        for (i = 0; i <= 20; i = i + 1) begin
            @(posedge clk); we <= 1; addr <= i; data <= params[i];
        end
        @(posedge clk); we <= 0;
        bad = 0; most = 0;
        for (i = 0; i < n; i = i + 1) begin
            @(posedge clk); start <= 1;
            @(posedge clk); start <= 0; in_valid <= 1; data <= vec[i][23:16];
            clocks = 1;
            @(posedge clk); data <= vec[i][15:8];
            @(posedge clk); in_valid <= 0;
            clocks = clocks + 2;
            while (!done) begin @(posedge clk); clocks = clocks + 1; end
            if (y !== vec[i][7:0]) begin
                if (bad < 5) $display("MISMATCH a=%0d b=%0d expected=%0d got=%0d", $signed(vec[i][23:16]),
                                      $signed(vec[i][15:8]), $signed(vec[i][7:0]), $signed(y));
                bad = bad + 1;
            end
            if (clocks > most) most = clocks;
        end
        $display("SUMMARY %0d %0d %0d", n, bad, most);
        $finish;
    end
endmodule
