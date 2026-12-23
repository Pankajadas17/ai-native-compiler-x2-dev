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
// The rounding is the epilogue's: product >>> 32 accumulated a byte at a time, bits 31 and 30 kept for SRDHM's rounding,
// then one bit of shift per clock.
//
// Load (while `we`, one byte per clock): addr 0..11 = M1, M2, Mo bytes (low byte first, 4 each),
//   12 = e1, 13 = e2, 14 = eo (5 bits), 15 = za, 16 = zb, 17 = zo, 18 = lo, 19 = hi, 20 = flags (bit 0: SUB).
// Compute: `start`, then a and b on `data` with `in_valid` (a first; gaps allowed). `done` rises with y and stays until
//   the next start. About 2 + 3 x 17 + e1 + e2 + eo clocks per value.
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
    reg [7:0] mmem [0:15];                 // M1, M2, Mo: 12 bytes (inferred memory)
    reg [4:0] e1, e2, eo;
    reg signed [7:0] za, zb, zo, lo, hi;
    reg sub;
    always @(posedge clk) if (we) begin
        if (addr < 5'd12) mmem[addr[3:0]] <= data;
        case (addr)
            5'd12: e1 <= data[4:0];
            5'd13: e2 <= data[4:0];
            5'd14: eo <= data[4:0];
            5'd15: za <= data;
            5'd16: zb <= data;
            5'd17: zo <= data;
            5'd18: lo <= data;
            5'd19: hi <= data;
            5'd20: sub <= data[0];
            default: ;
        endcase
    end

    localparam S_IDLE = 4'd0, S_A = 4'd1, S_B = 4'd2, S_X = 4'd3, S_MUL = 4'd4, S_R0 = 4'd5, S_R1 = 4'd6,
               S_SHIFT = 4'd7, S_R2 = 4'd8, S_NEXT = 4'd9, S_Z = 4'd10, S_SAT = 4'd11, S_CLAMP = 4'd12, S_OUT = 4'd13;
    (* fsm_encoding = "none" *) reg [3:0] st;   // Yosys 0.5x fsm_extract asserts on this machine; plain register
    reg  [1:0]  ph;                        // S_MUL: 0 = read M's byte, 1 = multiply, 2 = add and shift
    reg  [1:0]  s;                         // which MBQM: 0 = a, 1 = b, 2 = the output
    reg  [1:0]  j;                         // which byte of M
    reg  signed [7:0]  ab, bb;             // the two inputs
    reg  signed [31:0] x;                  // the MBQM's input
    reg  [7:0]  m_r;
    reg  signed [41:0] prod_r;
    reg  signed [33:0] P;                  // the product so far >>> 8 per step
    reg         d7, d6;                    // bits 31 and 30 of the product
    reg  signed [33:0] r_r, t, u1, acc;
    reg  [4:0]  e, cnt;
    reg  signed [34:0] zt_r;
    reg  signed [7:0]  x8;

    wire signed [8:0]  da = ab - za;       // 9 bits: -255..255
    wire signed [8:0]  db = bb - zb;
    wire signed [41:0] prod = x * $signed({1'b0, m_r});
    wire signed [41:0] T = P + prod_r;
    wire signed [33:0] r = {P[32:0], d7} + d6;
    wire signed [34:0] zt = t + zo;
    wire        fits8 = (zt_r[34:7] == {28{1'b0}}) || (zt_r[34:7] == {28{1'b1}});

    always @(posedge clk) begin
        if (rst) begin
            st <= S_IDLE;
            done <= 1'b0;
        end else if (start) begin
            st <= S_A; done <= 1'b0;
        end else case (st)
            S_A: if (in_valid) begin ab <= data; st <= S_B; end
            S_B: if (in_valid) begin bb <= data; s <= 2'd0; st <= S_X; end
            S_X: begin
                case (s)
                    2'd0: begin x <= {{3{da[8]}}, da, 20'd0}; e <= e1; end
                    2'd1: begin x <= {{3{db[8]}}, db, 20'd0}; e <= e2; end
                    default: begin x <= acc[31:0]; e <= eo; end
                endcase
                P <= 34'sd0; j <= 2'd0; ph <= 2'd0; st <= S_MUL;
            end
            S_MUL: case (ph)
                2'd0: begin m_r <= mmem[{s, j}]; ph <= 2'd1; end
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
                st <= S_NEXT;
            end
            S_NEXT: case (s)
                2'd0: begin u1 <= t; s <= 2'd1; st <= S_X; end
                2'd1: begin acc <= sub ? u1 - t : u1 + t; s <= 2'd2; st <= S_X; end
                default: st <= S_Z;
            endcase
            S_Z: begin zt_r <= zt; st <= S_SAT; end
            S_SAT: begin
                x8 <= fits8 ? zt_r[7:0] : (zt_r[34] ? -8'sd128 : 8'sd127);
                st <= S_CLAMP;
            end
            S_CLAMP: begin
                y <= (x8 < lo) ? lo : (x8 > hi) ? hi : x8;
                done <= 1'b1;
                st <= S_OUT;
            end
            S_OUT: st <= S_IDLE;
            default: ;
        endcase
    end
endmodule
