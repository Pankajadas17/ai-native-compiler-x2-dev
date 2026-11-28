// x2c: formal check (Yosys SAT, every input): the epilogue's add-and-shift requant (hardware/operators/x2_epilogue.v)
// == TFLite's MultiplyByQuantizedMultiplier for shift <= 0, written as gemmlowp's C code.
// The product p = acc * M is a FREE 64-bit input (every value, not only products), e = -shift is 0..31.
// ok = 1 for every p and e  <=>  the two are the same function (the saturation case of the C code needs M = -2^31,
// which quantize_multiplier never gives: M is in [2^30, 2^31)).
module epilogue_requant_equiv (input wire signed [63:0] p, input wire [4:0] e, output wire ok);
    // ---- TFLite / gemmlowp
    wire signed [63:0] nudge = (p >= 0) ? 64'sd1073741824 : (64'sd1 - 64'sd1073741824);
    wire signed [63:0] s = p + nudge;
    wire signed [63:0] q = (s >= 0) ? (s >>> 31) : -((-s) >>> 31);           // division toward zero by 2^31
    wire signed [31:0] x = q[31:0];                                         // SRDHM's int32 result
    wire signed [31:0] mask = (32'sd1 <<< e) - 32'sd1;
    wire signed [31:0] rem = x & mask;
    wire signed [31:0] th = (mask >>> 1) + ((x < 0) ? 32'sd1 : 32'sd0);
    wire signed [31:0] ref_y = (x >>> e) + ((rem > th) ? 32'sd1 : 32'sd0);
    // ---- the operator (34-bit r as in x2_epilogue.v, the shift as t' = r - [r<0]; t' >>>= e-1; (t'+1) >>> 1)
    wire signed [63:0] r64 = (p + 64'sd1073741824) >>> 31;
    wire signed [33:0] r = r64[33:0];
    wire signed [33:0] t1 = (r < 0 && e != 5'd0) ? r - 34'sd1 : r;
    wire signed [33:0] t2 = (e == 5'd0) ? t1 : (t1 >>> (e - 5'd1));
    wire signed [33:0] op_y = (e == 5'd0) ? t2 : ((t2 + 34'sd1) >>> 1);
    // SRDHM's result is an int32 for every real product (|acc * M| < 2^62): compare there
    wire in_range = (r64 >= -64'sd2147483648) && (r64 <= 64'sd2147483647);
    assign ok = !in_range || (op_y == {{2{ref_y[31]}}, ref_y});
endmodule
