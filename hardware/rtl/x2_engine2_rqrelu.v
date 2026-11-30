// x2c: the two-block X2 engine (4-bit cells) with requant and ReLU on its result path (NO adder): a smaller variant of
// x2_engine2_ops.v (which also has the residual add and routes: 2013/2160 cells, 36/36 pins).
//
// Host pins: the engine's 35 + op_sel = 36 of 36.
//   op_sel = 0   the engine: acc_byte = byte byte_sel of accumulator acc_sel (raw INT32, 4 reads per value); a new acc_sel
//                shows one clock later (READ_REG), a new byte_sel at once.
//   op_sel = 1   the design reads the 4 bytes of accumulator acc_sel itself (one per clock), then acc_byte = one INT8
//                result, valid 7 clocks after op_sel rises: the read and requant registered (requant_i32_i8), then ReLU if
//                byte_sel[0] = 1.
module x2_engine2_rqrelu (
    input  wire clk, input wire rst,
    input  wire [11:0] cmd_data, input wire cmd_hi, input wire cmd_strobe, output wire [1:0] cmd_ready,
    input  wire acc_clear, output wire [1:0] idle,
    input  wire [3:0] acc_sel, input wire [1:0] byte_sel, output wire [7:0] acc_byte,
    input  wire op_sel
);
    reg  [1:0] seq;
    reg  [2:0] got;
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

    wire signed [7:0] rq, rl;
    requant_i32_i8 u_requant (.acc(word), .y(rq));
    reg  signed [7:0] rq_r;
    reg  v_r;
    always @(posedge clk) begin
        rq_r <= rq;
        if (rst || !op_sel) v_r <= 1'b0;
        else v_r <= (got == 3'd4);
    end
    relu8          u_relu    (.x(rq_r), .y(rl));
    wire signed [7:0] op_y = byte_sel[0] ? rl : rq_r;
    assign acc_byte = !op_sel ? raw : (v_r ? op_y : 8'd0);
endmodule
