// x2c add8_rescale_shared: TFLite's INT8 ADD / SUB with different input scales, ONE block for every layer (G100).
// The layer's numbers are DATA, loaded before the layer runs (like x2_epilogue.v); the same bitstream serves every model.
// Python golden model and the per-layer reference: src/x2c/compiler/add8_rescale.py (TFLite's own arithmetic).
//
//   x1 = MBQM((a - za) << 20, M1, e1)        MBQM(x, M, e) = RDBPOT(SRDHM(x, M), e)
//   x2 = MBQM((b - zb) << 20, M2, e2)          SRDHM(x, M) = (x * M + 2^30) >>> 31          (TFLite's, M in [2^30, 2^31))
//   y  = clamp(zo + MBQM(x1 +/- x2, Mo, eo), lo, hi)   RDBPOT(r, e) = (r + 2^(e-1) - [r < 0]) >>> e   (nothing when e = 0)
// Only right shifts are supported (every rescaling ADD of YOLO26n: e1 0..3, e2 0..1, eo 17..25); a layer that needs a
// left shift is reported unsupported by the Python side, never computed wrongly.
//
// One 32 x 9 multiply (the chip's multiplier blocks, as in the epilogue), used 4 times per MBQM, 3 MBQMs per value.
// Area (G101): every setting lives in the block's RAM (32 bytes, 21 used) and is read when needed; one 34-bit register
// holds the rounding result, the shifted value and zo + t in turn, another the partial sum. Chip build:
// 768 logic cells (856 before), 16.81 MHz. NOT connected to the engine: the host does these ADDs about 100 times faster
// (docs/guide.md); kept as a verified reference.
// The rounding is the epilogue's: product >>> 32 accumulated a byte at a time, bits 31 and 30 kept for SRDHM's rounding,
// then one bit of shift per clock.
//
// Load (while `we`, one byte per clock): addr 0..11 = M1, M2, Mo bytes (low byte first, 4 each),
//   12 = e1, 13 = e2, 14 = eo (5 bits), 15 = za, 16 = zb, 17 = zo, 18 = lo, 19 = hi, 20 = flags (bit 0: SUB).
// Compute: `start`, then a and b on `data` with `in_valid` (a first; gaps allowed). `done` rises with y and stays until
//   the next start. About 2 + 3 x 19 + e1 + e2 + eo + 4 clocks per value.
module add8_rescale_shared (
    input  wire       clk,
    input  wire       rst,
    input  wire       we,
    input  wire [4:0] addr,
    input  wire [7:0] data,
    input  wire       start,
    input  wire       in_valid,
    output reg        done,
    output reg  [7:0] y
);
    reg [7:0] mem [0:31];                  // all settings: 0..11 M1 M2 Mo, 12..14 e1 e2 eo, 15 za, 16 zb, 17 zo, 18 lo, 19 hi, 20 flags
    reg [7:0] rd;                          // ONE read port: rd = mem[ra] one clock later (ra chosen by the state below)
    reg [4:0] ra;
    always @(posedge clk) begin
        if (we) mem[addr] <= data;
        rd <= mem[ra];
    end

    localparam S_IDLE = 4'd0, S_A = 4'd1, S_B = 4'd2, S_XZ = 4'd3, S_XE = 4'd4, S_XG = 4'd5, S_MUL = 4'd6, S_R0 = 4'd7,
               S_R1 = 4'd8, S_SHIFT = 4'd9, S_R2 = 4'd10, S_NEXT = 4'd11, S_Z = 4'd12, S_SAT = 4'd13, S_LO = 4'd14,
               S_HI = 4'd15;
    (* fsm_encoding = "none" *) reg [3:0] st;   // Yosys 0.5x fsm_extract asserts on this machine; plain register
    reg  [1:0]  ph;                        // S_MUL: 0 = take M's byte, 1 = multiply, 2 = add and shift
    reg  [1:0]  s;                         // which MBQM: 0 = a, 1 = b, 2 = the output
    reg  [1:0]  j;                         // which byte of M
    reg  signed [7:0]  ab, bb;             // the two inputs
    reg  signed [31:0] x;                  // the MBQM's input
    reg  [7:0]  m_r;
    reg  signed [41:0] prod_r;
    reg  signed [33:0] P;                  // the product so far >>> 8 per step
    reg         d7, d6;                    // bits 31 and 30 of the product
    reg  signed [33:0] t;                  // the rounding result, then the shifted value, then zo + t
    reg  signed [33:0] u;                  // x1, then x1 +/- x2
    reg  [4:0]  e, cnt;
    reg  signed [7:0]  x8;

    always @(*) begin                      // which setting the next clock needs
        case (st)
            S_B:     ra = 5'd15;                                   // za, for S_XE
            S_XZ:    ra = 5'd16;                                   // zb, for S_XE
            S_XE:    ra = 5'd12 + {3'd0, s};                       // e1 / e2 / eo, for S_XG
            S_XG:    ra = {1'b0, s, 2'd0};                         // M byte 0, for S_MUL phase 0
            S_MUL:   ra = {1'b0, s, j + 2'd1};                     // the next M byte (used after phase 2)
            S_R2:    ra = (s == 2'd1) ? 5'd20 : 5'd17;             // flags before the sum, zo before the output
            S_SAT:   ra = 5'd18;                                   // lo, for S_LO
            S_LO:    ra = 5'd19;                                   // hi, for S_HI
            default: ra = 5'd0;
        endcase
    end

    wire signed [8:0]  d = (s == 2'd0 ? ab : bb) - $signed(rd);   // 9 bits: -255..255
    wire signed [41:0] prod = x * $signed({1'b0, m_r});
    wire signed [41:0] T = P + prod_r;
    wire signed [33:0] r = {P[32:0], d7} + d6;
    wire        fits8 = (t[33:7] == {27{1'b0}}) || (t[33:7] == {27{1'b1}});

    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE;
            done <= 1'b0;
        end else if (start) begin
            st <= S_A; done <= 1'b0;
        end else case (st)
            S_A: if (in_valid) begin ab <= data; st <= S_B; end
            S_B: if (in_valid) begin bb <= data; s <= 2'd0; st <= S_XE; end
            S_XZ: st <= S_XE;
            S_XE: begin
                if (s != 2'd2) x <= {{3{d[8]}}, d, 20'd0}; else x <= u[31:0];
                st <= S_XG;
            end
            S_XG: begin e <= rd[4:0]; P <= 34'sd0; j <= 2'd0; ph <= 2'd0; st <= S_MUL; end
            S_MUL: case (ph)
                2'd0: begin m_r <= rd; ph <= 2'd1; end
                2'd1: begin prod_r <= prod; ph <= 2'd2; end
                default: begin
                    P <= T >>> 8;
                    if (j == 2'd3) begin d7 <= T[7]; d6 <= T[6]; st <= S_R0; end
                    j <= j + 2'd1;
                    ph <= 2'd0;
                end
            endcase
            S_R0: begin t <= r; st <= S_R1; end
            S_R1: begin
                if (t < 0 && e != 5'd0) t <= t - 34'sd1;
                cnt <= (e == 5'd0) ? 5'd0 : e - 5'd1;
                st <= S_SHIFT;
            end
            S_SHIFT: if (cnt != 5'd0) begin t <= t >>> 1; cnt <= cnt - 5'd1; end else st <= S_R2;
            S_R2: begin
                if (e != 5'd0) t <= (t + 34'sd1) >>> 1;
                st <= S_NEXT;
            end
            S_NEXT: case (s)
                2'd0: begin u <= t; s <= 2'd1; st <= S_XZ; end
                2'd1: begin u <= rd[0] ? u - t : u + t; s <= 2'd2; st <= S_XE; end
                default: begin t <= t + $signed(rd); st <= S_Z; end
            endcase
            S_Z: st <= S_SAT;
            S_SAT: begin
                x8 <= fits8 ? t[7:0] : (t[33] ? -8'sd128 : 8'sd127);
                st <= S_LO;
            end
            S_LO: begin
                if (x8 < $signed(rd)) x8 <= rd;
                st <= S_HI;
            end
            S_HI: begin
                y <= (x8 > $signed(rd)) ? rd : x8;
                done <= 1'b1;
                st <= S_IDLE;
            end
            default: ;
        endcase
    end
endmodule
