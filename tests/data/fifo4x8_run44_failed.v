// NOT VERIFIED: the last of 4 attempt(s) by qwen/qwen3-coder for 'fifo4x8'.
// The checker rejected it at stage 'function': 7558/17474 checked output values differ from the golden model
// Saved only to diagnose the failure; nothing uses this file.
module fifo4x8 (
    input  clk,
    input  rst,
    input  push,
    input  pop,
    input  [7:0] din,
    output [7:0] dout,
    output empty,
    output full,
    output [2:0] count
);

    reg [7:0] mem [0:3];
    reg [1:0] rd_ptr;
    reg [1:0] wr_ptr;
    reg [2:0] n;

    assign dout = (n == 0) ? (push ? din : 8'h00) : mem[rd_ptr];
    assign empty = (n == 0);
    assign full = (n == 4);
    assign count = n;

    always @(posedge clk) begin
        if (rst) begin
            rd_ptr <= 0;
            wr_ptr <= 0;
            n <= 0;
        end else begin
            if (push && (!full || pop)) begin
                mem[wr_ptr] <= din;
                if (!full || (pop && full))
                    wr_ptr <= wr_ptr + 1;
            end
            if (pop && !empty) begin
                rd_ptr <= rd_ptr + 1;
            end
            n <= n + push - pop;
        end
    end

endmodule