module matmul8(
    input clk,
    input en,
    input first,
    input signed [7:0] a,
    input signed [7:0] b,
    input signed [7:0] za,
    input signed [7:0] zb,
    output signed [31:0] sum
);
    // Combined control register (2 bits: {first, en})
    reg [1:0] ctrl_reg;
    
    // Product register (18-bit signed) - stores previous cycle's product
    reg signed [17:0] prod_reg;
    
    // Accumulator register
    reg signed [31:0] sum_reg;
    
    // Compute differences (9-bit signed)
    wire signed [8:0] diff_a = a - za;
    wire signed [8:0] diff_b = b - zb;
    
    // Product (18-bit signed) - combinatorial
    wire signed [17:0] prod = diff_a * diff_b;
    
    // Pipeline and accumulator
    always @(posedge clk) begin
        // Capture control signals
        ctrl_reg <= {first, en};
        
        // Register product for next cycle
        prod_reg <= prod;
        
        // Update accumulator when previous cycle had enable
        if (ctrl_reg[0]) begin  // en_reg
            if (ctrl_reg[1]) begin  // first_reg
                sum_reg <= $signed(prod_reg);
            end else begin
                sum_reg <= sum_reg + $signed(prod_reg);
            end
        end
    end
    
    assign sum = sum_reg;
endmodule