// x2c: the two-block X2 engine (4-bit cells) WITH the eFPGA operators on its result path, in one design, so the chip
// flow measures what engine + requant + ReLU + add really use together (cells, MACC blocks, pins, fmax).
//
// Host pins: the engine's 35 (see x2_engine2.v) + op_sel = 36 of 36.
//   op_sel = 0   the engine: acc_byte = byte byte_sel of accumulator acc_sel (raw INT32, 4 reads per value); a new acc_sel
//                shows one clock later (READ_REG), a new byte_sel at once.
//   op_sel = 1   the operators: the design reads the 4 bytes of accumulator acc_sel itself (one per clock, an internal
//                sequencer drives the engine's byte_sel), then acc_byte = one INT8 result, valid 7 clocks after op_sel
//                rises (the read and requant are registered: earlier builds ran at 11.05, 11.67 and 13.87 MHz,
//                under the 14 MHz clock). The external byte_sel pins are free in this mode and choose the operation:
//                  byte_sel[0] = 1   ReLU after requant              (requant_i32_i8, relu8)
//                  byte_sel[1] = 1   + the residual, saturating      (add8_sat)
//                The residual is the result of the last read that was held for at least 8 clocks; it is latched
//                when op_sel falls (one adder only: a second one did not route next to the engine).
// Host read of one INT8 result: set acc_sel and byte_sel, raise op_sel, wait 7 clocks, read acc_byte, lower op_sel
// (hold it 8 clocks if this result is the residual of the next read).
// The operators are the verified ones in hardware/operators/ (requant: multiplier 19, shift 10, as in its golden).
module x2_engine2_ops (
    input  wire clk, input wire rst,
    input  wire [11:0] cmd_data, input wire cmd_hi, input wire cmd_strobe, output wire [1:0] cmd_ready,
    input  wire acc_clear, output wire [1:0] idle,
    input  wire [3:0] acc_sel, input wire [1:0] byte_sel, output wire [7:0] acc_byte,
    input  wire op_sel
);
    reg  [1:0] seq;                   // which byte of the accumulator the sequencer reads this clock
    reg  [2:0] got;                   // how many bytes are in `word` (4 = full)
    reg  [31:0] word;
    wire [7:0] raw;
    x2_engine2 #(.CELL_BITS(4), .READ_REG(1)) engine (.clk(clk), .rst(rst), .cmd_data(cmd_data), .cmd_hi(cmd_hi),
        .cmd_strobe(cmd_strobe), .cmd_ready(cmd_ready), .acc_clear(acc_clear), .idle(idle), .acc_sel(acc_sel),
        .byte_sel(op_sel ? seq : byte_sel), .acc_byte(raw));

    // reading takes three registers, each with a clock of its own (each was in turn the slowest path: 11.67 MHz without
    // raw_r, 13.87 MHz without the engine's READ_REG): the engine's sel_r (the chosen accumulator), raw_r (its byte),
    // then `word`. The first clock of a read only loads sel_r (`started` is 0).
    reg        started;
    reg  [7:0] raw_r;
    reg  [1:0] seq_d;                 // the byte that raw_r holds
    reg  [2:0] asked;                 // how many bytes the sequencer has asked for (4 = all)
    reg        cap;                   // raw_r holds a byte to store this clock
    always @(posedge clk) begin
        raw_r <= raw;
        seq_d <= seq;
        if (rst || !op_sel) begin
            seq <= 2'd0;
            asked <= 3'd0;
            cap <= 1'b0;
            got <= 3'd0;
            started <= 1'b0;
        end else begin
            started <= 1'b1;
            cap <= started && (asked != 3'd4);
            if (started && asked != 3'd4) begin
                seq <= seq + 2'd1;
                asked <= asked + 3'd1;
            end
            if (cap) begin
                case (seq_d)
                    2'd0: word[7:0]   <= raw_r;
                    2'd1: word[15:8]  <= raw_r;
                    2'd2: word[23:16] <= raw_r;
                    default: word[31:24] <= raw_r;
                endcase
                got <= got + 3'd1;
            end
        end
    end

    wire signed [7:0] rq, rl, sum;
    requant_i32_i8 u_requant (.acc(word), .y(rq));
    reg  signed [7:0] rq_r;           // pipeline register: requant's multiply ends here, the rest is the next clock
    reg  v_r;                         // rq_r holds the result of a full word
    always @(posedge clk) begin
        rq_r <= rq;
        if (rst || !op_sel) v_r <= 1'b0;
        else v_r <= (got == 3'd4);
    end
    relu8          u_relu    (.x(rq_r), .y(rl));
    reg  signed [7:0] resid;
    wire signed [7:0] base = byte_sel[0] ? rl : rq_r;
    add8_sat       u_add     (.a(base), .b(resid), .y(sum));
    wire signed [7:0] op_y = byte_sel[1] ? sum : base;

    // the residual: the result of a read held for at least 8 clocks (one adder only: the 7th clock shows the result,
    // from the 8th it is kept), latched when op_sel falls
    reg op_d, kept;
    reg signed [7:0] last;
    always @(posedge clk) begin
        if (rst) begin
            op_d <= 1'b0; kept <= 1'b0; last <= 8'sd0; resid <= 8'sd0;
        end else begin
            op_d <= op_sel;
            if (op_sel && v_r) begin last <= op_y; kept <= 1'b1; end
            else if (!op_sel) kept <= 1'b0;
            if (op_d && !op_sel && kept) resid <= last;
        end
    end
    assign acc_byte = !op_sel ? raw : (v_r ? op_y : 8'd0);
endmodule
