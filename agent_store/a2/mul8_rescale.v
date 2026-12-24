module mul8_rescale (
    input  logic signed [7:0]  a,
    input  logic signed [7:0]  b,
    input  logic signed [7:0]  za,
    input  logic signed [7:0]  zb,
    input  logic signed [7:0]  zo,
    input  logic signed [7:0]  lo,
    input  logic signed [7:0]  hi,
    input  logic        [30:0] m,
    input  logic        [4:0]  rs,
    output logic signed [7:0]  y
);

    // Step 1: p = (a - za) * (b - zb), signed 18-bit product
    logic signed [8:0] a_sub, b_sub;
    logic signed [17:0] p;
    
    assign a_sub = a - za;
    assign b_sub = b - zb;
    assign p = a_sub * b_sub;

    // Step 2: n = p*m + 2^30 if p*m >= 0, else p*m + 1 - 2^30
    logic signed [48:0] pm;
    logic signed [48:0] n;
    
    assign pm = p * $signed({1'b0, m});  // m is unsigned 31-bit, extend to signed 49-bit
    
    always_comb begin
        if (pm >= 0)
            n = pm + 49'h40000000;  // 2^30
        else
            n = pm + 49'sd1 - 49'h40000000;  // 1 - 2^30
    end

    // Step 3: h = n / 2^31 rounded TOWARD ZERO (C integer division)
    logic signed [17:0] h;
    
    always_comb begin
        if (n >= 0)
            h = n[48:31];  // n / 2^31 for positive
        else
            h = -((-n) >> 31);  // n / 2^31 for negative, rounded toward zero
    end

    // Step 4: q = floor(h / 2^rs) with rounding
    // Using arithmetic shift for floor division by power of 2
    logic signed [17:0] q;
    logic [4:0] rs_val;
    logic [17:0] mask;
    logic [17:0] remainder;
    logic [17:0] half_divisor;
    logic round_up;
    logic signed [17:0] q_base;
    
    assign rs_val = rs;
    
    always_comb begin
        // Default assignments to avoid latches
        mask = 18'sd0;
        remainder = 18'sd0;
        half_divisor = 18'sd0;
        q_base = 18'sd0;
        round_up = 1'b0;
        q = 18'sd0;
        
        if (rs_val == 0) begin
            q = h;
        end else if (rs_val >= 18) begin
            // For rs >= 18, |h| < 2^18 <= 2^rs, so q = 0
            q = 18'sd0;
        end else begin
            // divisor = 2^rs_val
            // Floor division by power of 2: arithmetic right shift
            q_base = h >>> rs_val;
            // Remainder: h modulo 2^rs (always 0 .. 2^rs-1)
            mask = (18'sd1 << rs_val) - 1;
            remainder = h & mask;
            half_divisor = mask >> 1;  // floor((2^rs - 1) / 2)
            
            // Round up if remainder > half_divisor + (h < 0 ? 1 : 0)
            round_up = (remainder > half_divisor + (h < 0 ? 1 : 0));
            q = q_base + (round_up ? 18'sd1 : 18'sd0);
        end
    end

    // Step 5: y = zo + q, clamped to [lo, hi]
    logic signed [17:0] y_unclamped;
    logic signed [7:0] y_clamped;
    
    assign y_unclamped = zo + q;
    
    always_comb begin
        if (y_unclamped > hi)
            y_clamped = hi;
        else if (y_unclamped < lo)
            y_clamped = lo;
        else
            y_clamped = y_unclamped[7:0];
    end
    
    assign y = y_clamped;

endmodule