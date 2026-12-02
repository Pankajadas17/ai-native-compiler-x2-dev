// NOT VERIFIED: the last of 4 attempt(s) by qwen/qwen3-coder for 'fifo4x8'.
// The checker rejected it at stage 'function': 760/17474 checked output values differ from the golden model
// Saved only to diagnose the failure; nothing uses this file.
module fifo4x8 (
    input clk,
    input rst,
    input push,
    input pop,
    input [7:0] din,
    output [7:0] dout,
    output empty,
    output full,
    output [2:0] count
);

    // FIFO memory array
    reg [7:0] mem [0:3];
    
    // Pointers and counters
    reg [1:0] wr_ptr;
    reg [1:0] rd_ptr;
    reg [2:0] entry_count;
    
    // Combinational outputs
    assign empty = (entry_count == 0);
    assign full = (entry_count == 4);
    assign count = entry_count;
    
    // First-word fall-through logic for dout
    assign dout = (entry_count != 0) ? mem[rd_ptr] : (push ? din : 8'b0);

    always @(posedge clk) begin
        if (rst) begin
            // Reset all state
            wr_ptr <= 2'b00;
            rd_ptr <= 2'b00;
            entry_count <= 3'b000;
            
            // Clear memory
            mem[0] <= 8'h00;
            mem[1] <= 8'h00;
            mem[2] <= 8'h00;
            mem[3] <= 8'h00;
        end else begin
            // Determine what operations to perform
            reg do_push;
            reg do_pop;
            reg [2:0] next_count;
            
            do_push = push && (!full || pop);
            do_pop = pop && !empty;
            
            // Calculate next count in one statement
            next_count = entry_count + do_push - do_pop;
            
            // Perform memory operations
            if (do_push) begin
                mem[wr_ptr] <= din;
            end
            
            // Update pointers and count in one go
            if (do_push && do_pop) begin
                // Both operations happen - special case for simultaneous push/pop
                if (!empty && !full) begin
                    // Normal case: replace oldest entry
                    mem[wr_ptr] <= din;
                    wr_ptr <= wr_ptr + 1'b1;
                    rd_ptr <= rd_ptr + 1'b1;
                end
                // Count remains the same
            end else begin
                // Regular separate operations
                if (do_push) begin
                    wr_ptr <= wr_ptr + 1'b1;
                end
                if (do_pop) begin
                    rd_ptr <= rd_ptr + 1'b1;
                end
                entry_count <= next_count;
            end
        end
    end
endmodule