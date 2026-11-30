// x2c: the conv epilogue on the eFPGA: the X2's sum of one output -> the layer's finished INT8 value.
// Python model and its proofs: src/x2c/compiler/program.py (epilogue section).
//
//   acc = sum + c[k]                                  (32 bits, wraps like the host's int32)
//   r   = (acc * M[k] + 2^30) >>> 31                  TFLite's SaturatingRoundingDoublingHighMul (M in [2^30, 2^31))
//   t   = (r + 2^(e-1) - [r < 0]) >>> e               RoundingDivideByPOT, e = e[k] (0..31); nothing when e = 0
//   y   = table[sat8(zo + t)]                         the layer's element-wise op as 256 bytes (SiLU, ReLU, clamp)
// The multiply is 4 steps of 32 x 8 bits (multiplier blocks), 3 clocks each. The last two lines are computed as  t' = r - [r<0]; t' >>>= e-1; t = (t' + 1) >>> 1  (the same value: see
// epilogue.py), so the rounding constant 2^(e-1) is never built: one bit per clock, an incrementer.
//
// Storage (inferred memories, mapped to the chip's RAM_32x4_2R_1W blocks): table 256 x 8, c and M 64 x 8 each
// (16 channels x 4 bytes, address {k, byte}), e 16 x 5, zo a register.
// Load: one byte per clock while `we`: field 0 = table[addr], 1 = c byte addr[1:0] of channel addr[5:2],
//   2 = M byte (same addressing), 3 = e[addr[3:0]] = data[4:0] (addr[4] = 0) or zo = data (addr[4] = 1).
// Compute: `start` with the channel k, then the sum's 4 bytes, low byte first, one per clock with in_valid (any gaps).
//   `done` rises with y when the value is finished (and stays until the next start): 12 + 6 + max(e-1, 0) clocks after
//   the last byte.
module x2_epilogue (
    input  wire       clk,
    input  wire       rst,
    input  wire       we,
    input  wire [1:0] field,
    input  wire [7:0] addr,
    input  wire [7:0] data,
    input  wire       start,
    input  wire [3:0] k,
    input  wire       in_valid,
    input  wire [7:0] in_byte,
    output reg        done,
    output reg  [7:0] y
);
    reg [7:0] tab [0:255];
    reg [7:0] cmem [0:63];
    reg [7:0] mmem [0:63];
    reg [4:0] emem [0:15];
    reg signed [7:0] zo;
    always @(posedge clk) if (we) begin
        case (field)
            2'd0: tab[addr] <= data;
            2'd1: cmem[addr[5:0]] <= data;
            2'd2: mmem[addr[5:0]] <= data;
            default: if (addr[4]) zo <= data; else emem[addr[3:0]] <= data[4:0];
        endcase
    end

    // one carry chain per clock at most (the first chip build, all in fewer clocks, reached 9.97 MHz: a 33-bit chain then
    // 7 logic levels): the multiplier byte, its product and the running sum each get a clock (S_MUL phases), r and
    // zo + t are registered before they are used, and the clamp is a sign-extension test, not two 35-bit compares
    localparam S_IDLE = 4'd0, S_ADD = 4'd1, S_MUL = 4'd2, S_R0 = 4'd3, S_R1 = 4'd4, S_SHIFT = 4'd5, S_R2 = 4'd6,
               S_Z = 4'd7, S_SAT = 4'd8, S_OUT = 4'd9;
    reg  [3:0]  st;
    reg  [1:0]  ph;                  // S_MUL: 0 = read M's byte, 1 = multiply, 2 = add and shift
    reg  [7:0]  m_r;
    reg  signed [41:0] prod_r;
    reg  signed [33:0] r_r;
    reg  signed [34:0] zt_r;
    reg  [3:0]  kk;
    reg  [1:0]  j;
    reg         carry;
    reg  [31:0] a;
    reg  signed [33:0] P;            // the product so far, shifted right by 8 per step
    reg         d7, d6;              // bits 31 and 30 of the product (the last byte shifted out)
    reg  signed [33:0] t;
    reg  [4:0]  cnt;
    reg  [4:0]  e;
    reg  signed [7:0] x;

    wire [8:0]  bsum = in_byte + cmem[{kk, j}] + carry;
    wire signed [41:0] prod = $signed(a) * $signed({1'b0, m_r});
    wire signed [41:0] T = P + prod_r;
    wire signed [33:0] r = {P[32:0], d7} + d6;     // P = product >>> 32 after the 4 steps
    wire signed [34:0] zt = t + zo;
    wire        fits8 = (zt_r[34:7] == {28{1'b0}}) || (zt_r[34:7] == {28{1'b1}});

    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE;
            done <= 1'b0;
        end else if (start) begin
            st <= S_ADD; kk <= k; j <= 2'd0; carry <= 1'b0; done <= 1'b0;
        end else case (st)
            S_ADD: if (in_valid) begin
                case (j)                    // not a[8*j +: 8]: Yosys builds that offset as a 32-bit sum (the
                    2'd0: a[7:0]   <= bsum[7:0];   // second chip build's critical path: j, a 33-bit carry chain, 7 levels)
                    2'd1: a[15:8]  <= bsum[7:0];
                    2'd2: a[23:16] <= bsum[7:0];
                    default: a[31:24] <= bsum[7:0];
                endcase
                carry <= bsum[8];
                j <= j + 2'd1;
                if (j == 2'd3) begin st <= S_MUL; ph <= 2'd0; P <= 34'sd0; e <= emem[kk]; end
            end
            S_MUL: case (ph)
                2'd0: begin m_r <= mmem[{kk, j}]; ph <= 2'd1; end
                2'd1: begin prod_r <= prod; ph <= 2'd2; end
                default: begin
                    P <= T >>> 8;
                    if (j == 2'd3) begin d7 <= T[7]; d6 <= T[6]; st <= S_R0; end
                    j <= j + 2'd1;
                    ph <= 2'd0;
                end
            endcase
            S_R0: begin r_r <= r; st <= S_R1; end
            S_R1: begin
                t <= (r_r < 0 && e != 5'd0) ? r_r - 34'sd1 : r_r;
                cnt <= (e == 5'd0) ? 5'd0 : e - 5'd1;
                st <= S_SHIFT;
            end
            S_SHIFT: if (cnt != 5'd0) begin t <= t >>> 1; cnt <= cnt - 5'd1; end else st <= S_R2;
            S_R2: begin
                if (e != 5'd0) t <= (t + 34'sd1) >>> 1;
                st <= S_Z;
            end
            S_Z: begin zt_r <= zt; st <= S_SAT; end
            S_SAT: begin
                x <= fits8 ? zt_r[7:0] : (zt_r[34] ? -8'sd128 : 8'sd127);
                st <= S_OUT;
            end
            S_OUT: begin
                y <= tab[{~x[7], x[6:0]}];                 // index x + 128
                done <= 1'b1;
                st <= S_IDLE;
            end
            default: ;
        endcase
    end
endmodule
