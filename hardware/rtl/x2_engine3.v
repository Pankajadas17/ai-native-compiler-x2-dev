// x2c: the eFPGA design that goes to the chip. The two-crossbar engine (x2_engine2.v, 1-bit cells) and ONE operations unit
// for everything after the crossbars. The crossbars multiply and add; this unit does the rest of the arithmetic:
//   finish a layer   add the parts of a split sum, bias and zero points, requantize, then the activation (SiLU, ReLU, ...)
//   element-wise     ADD and SUB with rescaling; every operation with one input that changes (QUANTIZE, LOGISTIC, a MUL by a
//                    fixed number, ...) as a 256-byte table; maximum (MAX_POOL, REDUCE_MAX)
//   two inputs       MUL and the matrix product (BATCH_MATMUL), once agent A2's circuit matmul8 is in its slot
// It is the conv epilogue (x2_epilogue.v) and the rescaling ADD (add8_rescale_shared.v) sharing one multiplier, with max8.v,
// the table memory table8.v that agent A2 wrote, and the slot for matmul8 (matmul8_blank.v while A2 has not written it).
// A layer's numbers are data, loaded before it runs, so the bitstream is the same for every model. Python model of the
// arithmetic, checked against TFLite: src/x2c/compiler/efpga.py.
//
// One pass, from a 32-bit number s:      acc = s + c[k]                        (32 bits, wraps like the host's int32)
//                                        r   = (acc * M[k] + 2^30) >>> 31      TFLite's SaturatingRoundingDoublingHighMul
//                                        t   = (r + 2^(e-1) - [r < 0]) >>> e   RoundingDivideByPOT, e = e[k]; r when e = 0
// FIN  s = a crossbar sum:               y = table[sat8(zo + t)]
// SUM  s = a crossbar sum:               the 4 bytes of acc: a part of a split sum added to the parts before it (sent in c[k])
// ADD  t0 = pass(a << 20, k = 0), t1 = pass(b << 20, k = 1), y = table[sat8(zo + pass(t1, k = 2 with c[2] = t0))]; SUB: -t1.
//      c[0] = -za << 20, c[1] = -zb << 20 are the zero points.
// LUT  y = table[x].   MAX  y = table[the largest x since MAX1].   The table is indexed by the byte itself (0..255).
// MAC  the slot's sum of (a - za) * (b - zb) since MAC1; FIN or SUM with argument[4] = 1 takes that sum as s.
//
// Pins: the engine's 35 + op_sel = 36 of 36.
//   op_sel = 0   the engine, unchanged (acc_byte shows a new acc_sel one clock later: READ_REG)
//   op_sel = 1   the unit. Low beat (cmd_hi = 0): cmd_data[7:0] = a data byte. High beat: cmd_data[11:8] = operation,
//                cmd_data[7:0] = argument. cmd_ready[0] = 1: free, the last result is on acc_byte (SUM: byte byte_sel of it).
//   0 TAB  table[argument] = data                     4 FIN   finish the sum of accumulator acc_sel with k = argument[3:0]
//   1 C    byte argument[1:0] of c[argument[5:2]]     5 SUM   accumulator acc_sel + c[k], 32 bits
//   2 M    the same of M                              6 ADD   a = data, b = argument          7 SUB
//   3 E    e[argument[3:0]] = data[4:0]; with         8 LUT   x = argument
//          argument 16, 17, 18: zo, za, zb = data;    9 MAX1  first value = argument         10 MAX   next value = argument
//          19: once = data[0]                        11 MAC1  first product: a = data, b = argument     12 MAC  next product
// once = 1: one rounding instead of TFLite's two (its FULLY_CONNECTED does that):  t = (acc * M[k] + 2^(30+e)) >>> (31+e)
module x2_unit (
    input  wire        clk,
    input  wire        rst,
    input  wire        strobe,
    input  wire        hi,
    input  wire [11:0] cmd,
    output reg  [1:0]  seq,              // the byte the unit works on: also which byte of the engine's accumulator it reads
    input  wire [7:0]  raw,              // that byte
    input  wire [1:0]  byte_sel,
    output reg         busy,
    output wire [7:0]  q
);
    localparam TAB = 4'd0, C = 4'd1, M = 4'd2, E = 4'd3, FIN = 4'd4, SUM = 4'd5, ADD = 4'd6, SUB = 4'd7, LUT = 4'd8,
               MAX1 = 4'd9, MAX = 4'd10, MAC1 = 4'd11, MAC = 4'd12;
    localparam S_IDLE = 4'd0, S_RD = 4'd1, S_ACC = 4'd2, S_MUL = 4'd3, S_R0 = 4'd4, S_R1 = 4'd5, S_SHIFT = 4'd6, S_R2 = 4'd7,
               S_NEXT = 4'd8, S_SAVE = 4'd9, S_Z = 4'd10, S_SAT = 4'd11, S_TAB = 4'd12;
    reg  [3:0]  st;
    reg  [7:0]  ld, b;                   // the last data byte (a), the last argument
    reg         two, sub, part, slot;    // ADD or SUB; SUB; the result is SUM's; s comes from the slot
    reg  [1:0]  pass;                    // ADD: 0 = a, 1 = b, 2 = their sum
    reg  [3:0]  k;
    reg  [2:0]  j;
    reg         carry;
    reg  [31:0] a;                       // acc
    reg  [7:0]  s_r, c_r, m_r;           // one byte of s, of c[k], of M[k]
    reg  signed [41:0] prod_r;
    reg  signed [33:0] P, r_r, t;        // the product so far; r; r, shifted, t
    reg  signed [34:0] zt_r;
    reg         d7, d6;                  // bits 31 and 30 of the product
    reg  [4:0]  e, cnt;
    reg  signed [7:0] x, zo, za, zb;
    reg         once, mac_en, mac_first, mac_late;

    wire        go  = strobe && hi;
    wire [3:0]  op  = cmd[11:8];
    wire [7:0]  arg = cmd[7:0];

    // a layer's numbers
    reg [7:0] cmem [0:63];
    reg [7:0] mmem [0:63];
    reg [4:0] emem [0:15];
    wire [7:0] tb = (seq == 2'd0) ? t[7:0] : (seq == 2'd1) ? t[15:8] : (seq == 2'd2) ? t[23:16] : t[31:24];
    wire       save = (st == S_SAVE);    // ADD: the first pass's t becomes c[2]
    always @(posedge clk) begin
        if (strobe && !hi) ld <= cmd[7:0];
        if (save || (go && op == C)) cmem[save ? {4'd2, seq} : arg[5:0]] <= save ? tb : ld;
        if (go && op == M) mmem[arg[5:0]] <= ld;
        if (go && op == E) begin
            if (!arg[4]) emem[arg[3:0]] <= ld[4:0];
            else case (arg[1:0]) 2'd0: zo <= ld; 2'd1: za <= ld; 2'd2: zb <= ld; default: once <= ld[0]; endcase
        end
        c_r <= cmem[{k, seq}];
        m_r <= mmem[{k, j[1:0]}];
    end
    wire [7:0] y;
    table8 tab (.clk(clk), .we(go && op == TAB), .waddr(arg), .wdata(ld), .x(x), .y(y));        // agent A2's circuit
    wire signed [7:0] larger;
    max8 u_max (.a(x), .b(arg), .y(larger));
    wire signed [31:0] mac;
    matmul8 u_mac (.clk(clk), .en(mac_en), .first(mac_first), .a(ld), .b(b), .za(za), .zb(zb), .sum(mac));   // the slot
    wire [7:0] mac_byte = (seq == 2'd0) ? mac[7:0] : (seq == 2'd1) ? mac[15:8] : (seq == 2'd2) ? mac[23:16] : mac[31:24];

    // s, low byte first: a crossbar sum, the slot's sum, an operand << 20, or t (inverted for SUB, with carry 1)
    wire [7:0] o  = pass[0] ? b : ld;
    wire [7:0] ob = (seq == 2'd2) ? {o[3:0], 4'd0} : (seq == 2'd3) ? {{4{o[7]}}, o[7:4]} : 8'd0;
    always @(posedge clk) s_r <= two ? (pass[1] ? tb ^ {8{sub}} : ob) : slot ? mac_byte : raw;
    wire [8:0] bsum = s_r + c_r + carry;

    wire signed [41:0] prod = $signed(a) * $signed({1'b0, m_r});
    wire signed [41:0] T = P + prod_r;
    wire signed [33:0] r = {P[32:0], d7} + (d6 && !(once && e != 5'd0));
    wire        fits8 = (zt_r[34:7] == {28{1'b0}}) || (zt_r[34:7] == {28{1'b1}});

    always @(posedge clk) begin
        prod_r <= prod;
        mac_en <= go && (op == MAC1 || op == MAC) && st == S_IDLE;
        mac_first <= (op == MAC1);
        mac_late <= mac_en;
        if (rst) begin
            st <= S_IDLE; busy <= 1'b0; seq <= 2'd0; mac_en <= 1'b0;
        end else case (st)
            S_IDLE: begin
                seq <= 2'd0; pass <= 2'd0; carry <= 1'b0;
                if (go) b <= arg;
                if (go && op >= FIN && op <= MAX) begin
                    busy <= 1'b1;
                    part <= (op == SUM);
                    two  <= (op == ADD) || (op == SUB);
                    sub  <= (op == SUB);
                    slot <= arg[4];
                    k    <= (op == FIN || op == SUM) ? arg[3:0] : 4'd0;
                    if (op >= LUT) x <= (op == MAX) ? larger : arg;
                    st   <= (op >= LUT) ? S_TAB : S_RD;
                end
            end
            S_RD: if (!(slot && !two && (mac_en || mac_late))) begin              // the slot's last product takes 2 clocks to arrive
                seq <= 2'd1; j <= 3'd0; st <= S_ACC;                              // s_r and c_r take byte 0 at the end of this clock
            end
            S_ACC: begin                                                          // 4 bytes, low byte first
                a <= {bsum[7:0], a[31:8]};
                carry <= bsum[8];
                seq <= seq + 2'd1;
                j <= j + 3'd1;
                if (j == 3'd3) begin
                    j <= 3'd0; P <= 34'sd0; e <= emem[k];
                    st <= part ? S_IDLE : S_MUL;
                    if (part) busy <= 1'b0;
                end
            end
            S_MUL: begin                                                          // 4 steps of 32 x 8 bits, one per clock:
                j <= j + 3'd1;                                                    // M's byte, times acc, added
                if (j >= 3'd2) P <= T >>> 8;
                if (j == 3'd5) begin d7 <= T[7]; d6 <= T[6]; st <= S_R0; end
            end
            S_R0: begin r_r <= r; st <= S_R1; end
            S_R1: begin
                t <= (r_r < 0 && e != 5'd0 && !once) ? r_r - 34'sd1 : r_r;
                cnt <= (e == 5'd0) ? 5'd0 : e - 5'd1;
                st <= S_SHIFT;
            end
            S_SHIFT:
                if (cnt[4:2] != 3'd0) begin t <= t >>> 4; cnt <= cnt - 5'd4; end
                else if (cnt != 5'd0) begin t <= t >>> 1; cnt <= cnt - 5'd1; end
                else st <= S_R2;
            S_R2: begin
                if (e != 5'd0) t <= (t + 34'sd1) >>> 1;
                st <= S_NEXT;
            end
            S_NEXT: begin                                                         // ADD: keep t0, then b, then the sum; else the output
                seq <= 2'd0;
                carry <= pass[0] && sub;
                if (two && !pass[1]) begin
                    st <= pass[0] ? S_RD : S_SAVE;
                    pass <= pass + 2'd1;
                    k <= pass[0] ? 4'd2 : 4'd1;
                end else st <= S_Z;
            end
            S_SAVE: begin seq <= seq + 2'd1; if (seq == 2'd3) st <= S_RD; end
            S_Z: begin zt_r <= t + zo; st <= S_SAT; end
            S_SAT: begin
                x <= fits8 ? zt_r[7:0] : (zt_r[34] ? -8'sd128 : 8'sd127);
                st <= S_TAB;
            end
            S_TAB: begin busy <= 1'b0; st <= S_IDLE; end                          // the table's register takes table[x] at the end of this clock
            default: st <= S_IDLE;
        endcase
    end
    wire [7:0] ab = (byte_sel == 2'd0) ? a[7:0] : (byte_sel == 2'd1) ? a[15:8] : (byte_sel == 2'd2) ? a[23:16] : a[31:24];
    assign q = part ? ab : y;
endmodule


module x2_engine3 #(
    parameter [15:0] TARGET_SET1 = 16'h6472, parameter [15:0] TARGET_SET2 = 16'h0003,
    parameter [15:0] TARGET_RESET1 = 16'h000B, parameter [15:0] TARGET_RESET2 = 16'h462B,
    parameter [9:0]  NO_OF_CLK_CYCLES = 10'd5, parameter [9:0] COUNTER_VALUE = 10'd5,
    parameter [6:0]  TDC_TIME_OUT = 7'd63, parameter [1:0] TDC_DEAD_TIME = 2'd2
) (
    input  wire clk, input wire rst,
    input  wire [11:0] cmd_data, input wire cmd_hi, input wire cmd_strobe, output wire [1:0] cmd_ready,
    input  wire acc_clear, output wire [1:0] idle,
    input  wire [3:0] acc_sel, input wire [1:0] byte_sel, output wire [7:0] acc_byte,
    input  wire op_sel
);
    wire [7:0] raw, q;
    wire [1:0] eng_ready, seq;
    wire       busy;
    x2_engine2 #(.CELL_BITS(1), .READ_REG(1), .TARGET_SET1(TARGET_SET1), .TARGET_SET2(TARGET_SET2),
                 .TARGET_RESET1(TARGET_RESET1), .TARGET_RESET2(TARGET_RESET2), .NO_OF_CLK_CYCLES(NO_OF_CLK_CYCLES),
                 .COUNTER_VALUE(COUNTER_VALUE), .TDC_TIME_OUT(TDC_TIME_OUT), .TDC_DEAD_TIME(TDC_DEAD_TIME))
        engine (.clk(clk), .rst(rst), .cmd_data(cmd_data), .cmd_hi(cmd_hi),
                .cmd_strobe(cmd_strobe && !op_sel), .cmd_ready(eng_ready), .acc_clear(acc_clear && !op_sel), .idle(idle),
                .acc_sel(acc_sel), .byte_sel(op_sel ? seq : byte_sel), .acc_byte(raw));
    x2_unit unit (.clk(clk), .rst(rst), .strobe(cmd_strobe && op_sel), .hi(cmd_hi), .cmd(cmd_data), .seq(seq), .raw(raw),
                  .byte_sel(byte_sel), .busy(busy), .q(q));
    assign cmd_ready = op_sel ? {1'b0, !busy} : eng_ready;
    assign acc_byte  = op_sel ? q : raw;
endmodule
