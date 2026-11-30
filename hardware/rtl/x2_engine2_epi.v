// x2c: the two-block X2 engine (4-bit cells; x2_engine2_epi1 below: 1-bit) with the conv epilogue (hardware/operators/x2_epilogue.v) on its result
// path: the host reads FINISHED INT8 values (requant + the layer's table: SiLU, ReLU or a clamp), 1 byte per output
// instead of a 4-byte INT32 sum. For convs whose whole sum fits in one tile (compiler/epilogue.py: YOLO26n 16 of 102).
//
// Chip build (2026-11-28): with 4-bit cells 2419/2160 logic cells, over capacity (the epilogue adds about 630 cells to
// the engine's 1790); x2_engine2_epi1, the 1-bit engine + epilogue, fits: 1378/2160 cells, 26/36 RAM, 17.36 MHz.
// Host pins: the engine's 35 + op_sel = 36 of 36 (as x2_engine2_rqrelu.v).
//   op_sel = 0             the engine, unchanged: commands, acc_clear, acc_byte = byte byte_sel of accumulator acc_sel.
//   op_sel = 1, strobes    a load of the epilogue (the engine sees no strobe): low beat cmd_data[7:0] = data, then the
//                          high beat cmd_data[11:10] = field, cmd_data[7:0] = address (x2_epilogue.v: table, c, M, e/zo).
//   op_sel = 1, no strobe  the design reads the 4 bytes of accumulator acc_sel itself and runs the epilogue for channel
//                          acc_sel; cmd_ready[0] = 1 when acc_byte holds the finished value (cmd_ready[1] = 0). Drop
//                          op_sel to 0 before the next value (a rising op_sel starts one).
module x2_engine2_epi #(parameter integer CELL_BITS = 4) (
    input  wire clk, input wire rst,
    input  wire [11:0] cmd_data, input wire cmd_hi, input wire cmd_strobe, output wire [1:0] cmd_ready,
    input  wire acc_clear, output wire [1:0] idle,
    input  wire [3:0] acc_sel, input wire [1:0] byte_sel, output wire [7:0] acc_byte,
    input  wire op_sel
);
    reg  [1:0] seq;
    wire [7:0] raw;
    wire [1:0] eng_ready;
    x2_engine2 #(.CELL_BITS(CELL_BITS), .READ_REG(1)) engine (.clk(clk), .rst(rst), .cmd_data(cmd_data), .cmd_hi(cmd_hi),
        .cmd_strobe(cmd_strobe && !op_sel), .cmd_ready(eng_ready), .acc_clear(acc_clear && !op_sel), .idle(idle),
        .acc_sel(acc_sel), .byte_sel(op_sel ? seq : byte_sel), .acc_byte(raw));

    // the read sequencer of x2_engine2_rqrelu.v: sel_r (in the engine), raw_r, then one byte per clock to the epilogue
    reg        started, cap, op_d;
    reg  [7:0] raw_r;
    reg  [2:0] asked;
    always @(posedge clk) begin
        raw_r <= raw;
        op_d <= op_sel;
        if (rst || !op_sel) begin
            seq <= 2'd0; asked <= 3'd0; cap <= 1'b0; started <= 1'b0;
        end else begin
            started <= 1'b1;
            cap <= started && (asked != 3'd4);
            if (started && asked != 3'd4) begin seq <= seq + 2'd1; asked <= asked + 3'd1; end
        end
    end

    reg  [7:0] ld;
    always @(posedge clk) if (op_sel && cmd_strobe && !cmd_hi) ld <= cmd_data[7:0];
    wire done;
    wire [7:0] y;
    x2_epilogue epi (.clk(clk), .rst(rst), .we(op_sel && cmd_strobe && cmd_hi), .field(cmd_data[11:10]),
        .addr(cmd_data[7:0]), .data(ld), .start(op_sel && !op_d), .k(acc_sel), .in_valid(cap), .in_byte(raw_r),
        .done(done), .y(y));

    // `done` still shows the previous value in the first clock of op_sel (the start clears it at that clock's end):
    // a value counts as finished only from the second clock on (op_d)
    wire fin = done && op_d;
    assign cmd_ready = op_sel ? {1'b0, fin} : eng_ready;
    assign acc_byte  = !op_sel ? raw : (fin ? y : 8'd0);
endmodule


// the same with the 1-bit engine (the chip's X2 model): 2 accumulators per block instead of 8
module x2_engine2_epi1 (
    input  wire clk, input wire rst,
    input  wire [11:0] cmd_data, input wire cmd_hi, input wire cmd_strobe, output wire [1:0] cmd_ready,
    input  wire acc_clear, output wire [1:0] idle,
    input  wire [3:0] acc_sel, input wire [1:0] byte_sel, output wire [7:0] acc_byte,
    input  wire op_sel
);
    x2_engine2_epi #(.CELL_BITS(1)) u (.clk(clk), .rst(rst), .cmd_data(cmd_data), .cmd_hi(cmd_hi),
        .cmd_strobe(cmd_strobe), .cmd_ready(cmd_ready), .acc_clear(acc_clear), .idle(idle), .acc_sel(acc_sel),
        .byte_sel(byte_sel), .acc_byte(acc_byte), .op_sel(op_sel));
endmodule
