// NOT VERIFIED: the last of 4 attempt(s) by qwen/qwen3-coder for 'fifo4x8'.
// The checker rejected it at stage 'function': 5914/17474 checked output values differ from the golden model
// Saved only to diagnose the failure; nothing uses this file.
module fifo4x8 (
    input clk,
    input rst,
    input push,
    input pop,
    input [7:0] din,
    output reg [7:0] dout,
    output reg empty,
    output reg full,
    output reg [2:0] count
);

    reg [7:0] mem [0:3];
    reg [1:0] wr_ptr;
    reg [1:0] rd_ptr;
    reg [2:0] current_count;

    always @(posedge clk) begin
        if (rst) begin
            wr_ptr <= 0;
            rd_ptr <= 0;
            current_count <= 0;
            empty <= 1;
            full <= 0;
            count <= 0;
            dout <= 0;
        end else begin
            // Handle pop operation
            if (pop && (current_count > 0)) begin
                rd_ptr <= rd_ptr + 1;
                current_count <= current_count - 1;
            end
            
            // Handle push operation  
            if (push && (current_count < 4)) begin
                mem[wr_ptr] <= din;
                wr_ptr <= wr_ptr + 1;
                current_count <= current_count + 1;
            end
            
            // Update status signals
            empty <= (current_count == 0);
            full <= (current_count == 4);
            count <= current_count;
            
            // Show-ahead logic
            if (current_count > 0)
                dout <= mem[rd_ptr];
            else if (push && (current_count == 0))
                dout <= din;
        end
    end

endmodule