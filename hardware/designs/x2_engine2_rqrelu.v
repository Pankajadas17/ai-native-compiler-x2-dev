// x2c: the two-block X2 engine (4-bit cells) with requant and ReLU on its result path (NO adder): a smaller variant of
// x2_engine2_ops.v (which also has the residual add and routes: 2013/2160 cells, 36/36 pins).
//
// Host pins: the engine's 35 + op_sel = 36 of 36.
//   op_sel = 0   exactly the engine: acc_byte = byte byte_sel of accumulator acc_sel (raw INT32, 4 reads per value).
//   op_sel = 1   the design reads the 4 bytes of accumulator acc_sel itself (one per clock), then acc_byte = one INT8
//                result, valid 4 clocks after op_sel rises: requant (requant_i32_i8), then ReLU if byte_sel[0] = 1.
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
    x2_engine2 #(.CELL_BITS(4)) engine (.clk(clk), .rst(rst), .cmd_data(cmd_data), .cmd_hi(cmd_hi),
        .cmd_strobe(cmd_strobe), .cmd_ready(cmd_ready), .acc_clear(acc_clear), .idle(idle), .acc_sel(acc_sel),
        .byte_sel(op_sel ? seq : byte_sel), .acc_byte(raw));

    always @(posedge clk) begin
        if (rst || !op_sel) begin
            seq <= 2'd0;
            got <= 3'd0;
        end else if (got != 3'd4) begin
            case (seq)
                2'd0: word[7:0]   <= raw;
                2'd1: word[15:8]  <= raw;
                2'd2: word[23:16] <= raw;
                default: word[31:24] <= raw;
            endcase
            seq <= seq + 2'd1;
            got <= got + 3'd1;
        end
    end

    wire signed [7:0] rq, rl;
    requant_i32_i8 u_requant (.acc(word), .y(rq));
    relu8          u_relu    (.x(rq), .y(rl));
    wire signed [7:0] op_y = byte_sel[0] ? rl : rq;
    assign acc_byte = !op_sel ? raw : (got == 3'd4 ? op_y : 8'd0);
endmodule
