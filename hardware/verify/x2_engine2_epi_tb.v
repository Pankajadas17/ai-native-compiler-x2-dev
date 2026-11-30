// x2c: testbench of hardware/designs/x2_engine2_epi.v through its host pins (the engine may be the real one or a
// stand-in). Reads `vectors.hex` (48-bit words): [47:44] = 1 load (field [41:40], addr [39:32], data [7:0]) sent as two
// command beats with op_sel = 1; = 3 finished read of accumulator [43:40]; = 4 raw read (op_sel = 0) of byte [37:36] of
// accumulator [43:40]; = 0 end. Prints "Y <acc> <y> <clocks>" or "R <acc> <byte> <value>".
`timescale 1ns/1ps
module x2_engine2_epi_tb;
    reg clk = 0, rst = 1, cmd_hi = 0, cmd_strobe = 0, acc_clear = 0, op_sel = 0;
    reg [11:0] cmd_data = 0; reg [3:0] acc_sel = 0; reg [1:0] byte_sel = 0;
    wire [1:0] cmd_ready, idle; wire [7:0] acc_byte;
    x2_engine2_epi dut (.clk(clk), .rst(rst), .cmd_data(cmd_data), .cmd_hi(cmd_hi), .cmd_strobe(cmd_strobe),
        .cmd_ready(cmd_ready), .acc_clear(acc_clear), .idle(idle), .acc_sel(acc_sel), .byte_sel(byte_sel),
        .acc_byte(acc_byte), .op_sel(op_sel));
    always #5 clk = ~clk;
    reg [47:0] v [0:65535];
    integer i, n;
    initial begin
        $readmemh("vectors.hex", v);
        repeat (2) @(posedge clk);
        rst <= 0;
        for (i = 0; v[i][47:44] != 4'd0; i = i + 1) begin
            @(posedge clk);
            if (v[i][47:44] == 4'd1) begin
                op_sel <= 1;
                cmd_strobe <= 1; cmd_hi <= 0; cmd_data <= {4'd0, v[i][7:0]};
                @(posedge clk); cmd_hi <= 1; cmd_data <= {v[i][41:40], 2'd0, v[i][39:32]};
                @(posedge clk); cmd_strobe <= 0; cmd_hi <= 0;
            end else if (v[i][47:44] == 4'd3) begin
                op_sel <= 0; acc_sel <= v[i][43:40];
                @(posedge clk); op_sel <= 1;
                n = 0;
                @(posedge clk);
                while (!cmd_ready[0]) begin @(posedge clk); n = n + 1; end
                $display("Y %0d %0d %0d", v[i][43:40], $signed(acc_byte), n);
                op_sel <= 0;
            end else begin
                op_sel <= 0; acc_sel <= v[i][43:40]; byte_sel <= v[i][37:36];
                @(posedge clk); @(posedge clk);
                $display("R %0d %0d %0d", v[i][43:40], v[i][37:36], acc_byte);
            end
        end
        $finish;
    end
endmodule
