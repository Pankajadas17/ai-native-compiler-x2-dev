// max8: y = max(a, b) for signed 8-bit a, b; the building block of max pooling (a 2 x 2 max pool = 3 of these).
// Hand-written reference; A2 writes its own and must match this on every input (x2c agent a2, formal equivalence).
module max8(input signed [7:0] a, input signed [7:0] b, output signed [7:0] y);
  assign y = (a > b) ? a : b;
endmodule
