`timescale 1ns/1ps
// x2c testbench: REPLAY a deployment program (compiler/program.py) on hardware/rtl/x2_engine2.v through its
// pins only, one op after another, exactly as a host would: the program is the hex file of 32-bit ops (+OPS=).
//   op 1 CMD    wait cmd_ready[block]; two strobed beats (low 12 bits, then {block, slice, high 10 bits})
//   op 2 CLEAR  wait idle[bank] for 8 clocks; acc_sel = {bank, 000}, acc_clear for one clock
//   op 3 READ   wait idle[bank] for 8 clocks; acc_sel = {bank, acc}; 4 bytes with byte_sel 0..3 (READ_REG: one clock first)
//   op 5 UNIT   (+define UNIT: the design is x2_engine3.v) one command of its operations unit, as compiler/efpga.py word()
//               writes it: optional low beat (the data byte), high beat, wait until it is ready, read 0, 1 or 4 bytes
//   op 6 LOAD   (+define WISHBONE) the next op[26:0] lines are Wishbone words: written into crossbar op[27] through its own
//               Wishbone port by x2c_wishbone (verification/fabric_sim.py), past the engine, as the hardware team's host does
//   op 15 END
// Log (+LOG=): "R <index> <signed int32>" per READ, "DONE <commands> <reads> <cycles>", or "BADOP <index> <hex>".
// +MAXCYC=<n> (optional): stop after n clocks with "NOANSWER <reads> <cycles>" (a design that never gets ready).
module x2_engine2_replay_tb;
  parameter integer CELL_BITS = 1;
  parameter integer READ_REG = 0;
  parameter [15:0] TARGET_SET1 = 16'h6472, TARGET_SET2 = 16'h0003, TARGET_RESET1 = 16'h000B, TARGET_RESET2 = 16'h462B;
  parameter [9:0]  NO_OF_CLK_CYCLES = 10'd5, COUNTER_VALUE = 10'd5;
  parameter [6:0]  TDC_TIME_OUT = 7'd63;
  parameter [1:0]  TDC_DEAD_TIME = 2'd2;
  reg clk = 0; always #50 clk = ~clk;
  integer cycles = 0, max_cycles = 0; always @(posedge clk) cycles = cycles + 1;
  reg rst = 1;
  reg [11:0] cmd_data = 0; reg cmd_hi = 0, cmd_strobe = 0, acc_clear = 0;
  reg [3:0] acc_sel = 0; reg [1:0] byte_sel = 0;
  wire [1:0] cmd_ready, idle; wire [7:0] acc_byte;
`ifdef UNIT
  reg op_sel = 0;
  x2_engine3 #(.TARGET_SET1(TARGET_SET1), .TARGET_SET2(TARGET_SET2),
               .TARGET_RESET1(TARGET_RESET1), .TARGET_RESET2(TARGET_RESET2), .NO_OF_CLK_CYCLES(NO_OF_CLK_CYCLES),
               .COUNTER_VALUE(COUNTER_VALUE), .TDC_TIME_OUT(TDC_TIME_OUT), .TDC_DEAD_TIME(TDC_DEAD_TIME))
    dut (.clk(clk), .rst(rst), .cmd_data(cmd_data), .cmd_hi(cmd_hi), .cmd_strobe(cmd_strobe), .cmd_ready(cmd_ready),
         .acc_clear(acc_clear), .idle(idle), .acc_sel(acc_sel), .byte_sel(byte_sel), .acc_byte(acc_byte), .op_sel(op_sel));
`else
  x2_engine2 #(.CELL_BITS(CELL_BITS), .READ_REG(READ_REG), .TARGET_SET1(TARGET_SET1), .TARGET_SET2(TARGET_SET2),
               .TARGET_RESET1(TARGET_RESET1), .TARGET_RESET2(TARGET_RESET2), .NO_OF_CLK_CYCLES(NO_OF_CLK_CYCLES),
               .COUNTER_VALUE(COUNTER_VALUE), .TDC_TIME_OUT(TDC_TIME_OUT), .TDC_DEAD_TIME(TDC_DEAD_TIME))
    dut (.clk(clk), .rst(rst), .cmd_data(cmd_data), .cmd_hi(cmd_hi), .cmd_strobe(cmd_strobe), .cmd_ready(cmd_ready),
         .acc_clear(acc_clear), .idle(idle), .acc_sel(acc_sel), .byte_sel(byte_sel), .acc_byte(acc_byte));
`endif

  reg [8*256-1:0] ops_name, log_name;
  integer fin, fout, code, n = 0, cmds = 0, reads = 0, quiet, stop = 0, k;
  reg read_unit = 0; reg [3:0] read_acc = 0;     // for the listener: where the read of this moment came from
  reg [31:0] op, val;
  reg b;
  initial begin
    if (!$value$plusargs("OPS=%s", ops_name) || !$value$plusargs("LOG=%s", log_name)) begin
      $display("need +OPS= +LOG="); $finish;
    end
    fin = $fopen(ops_name, "r");
    fout = $fopen(log_name, "w");
    if (!$value$plusargs("MAXCYC=%d", max_cycles)) max_cycles = 0;
    repeat (4) @(negedge clk); rst = 0; repeat (4) @(negedge clk);
    while (!stop && fin != 0 && !$feof(fin)) begin
      code = $fscanf(fin, "%h\n", op);
      if (code == 1) begin
        b = op[27];
        case (op[31:28])
          4'd1: begin
            while (cmd_ready[b] !== 1'b1) @(negedge clk);
            cmd_data = op[11:0]; cmd_hi = 0; cmd_strobe = 1; @(negedge clk);
            cmd_data = {b, op[26], op[21:12]}; cmd_hi = 1; @(negedge clk);
            cmd_strobe = 0;
            cmds = cmds + 1;
          end
          4'd2, 4'd3: begin
            quiet = 0;
            while (quiet < 8) begin @(negedge clk); quiet = (idle[b] === 1'b1) ? quiet + 1 : 0; end
            if (op[31:28] == 4'd2) begin
              acc_sel = {b, 3'd0}; acc_clear = 1; @(negedge clk); acc_clear = 0;
            end else begin
              acc_sel = {b, op[26:24]};
              if (READ_REG) @(negedge clk);
              byte_sel = 0; #1 val[7:0]   = acc_byte;
              byte_sel = 1; #1 val[15:8]  = acc_byte;
              byte_sel = 2; #1 val[23:16] = acc_byte;
              byte_sel = 3; #1 val[31:24] = acc_byte;
              $fdisplay(fout, "R %0d %0d", reads, $signed(val));
              read_unit = 0; read_acc = acc_sel; reads = reads + 1;
            end
          end
`ifdef UNIT
          4'd5: begin
            quiet = 0;
            while (op[25] && quiet < 8) begin @(negedge clk); quiet = (idle[op[23]] === 1'b1) ? quiet + 1 : 0; end
            op_sel = 1; acc_sel = op[23:20]; cmd_strobe = 1;
            if (op[24]) begin cmd_hi = 0; cmd_data = {4'd0, op[19:12]}; @(negedge clk); end
            cmd_hi = 1; cmd_data = op[11:0]; @(negedge clk); cmd_strobe = 0; #1;
            while (cmd_ready[0] !== 1'b1) begin @(negedge clk); #1; end
            if (op[27:26] != 2'd0) begin
              byte_sel = 0; #1 val = {{24{acc_byte[7]}}, acc_byte};
              if (op[27:26] == 2'd2) begin
                byte_sel = 1; #1 val[15:8] = acc_byte; byte_sel = 2; #1 val[23:16] = acc_byte; byte_sel = 3; #1 val[31:24] = acc_byte;
              end
              $fdisplay(fout, "R %0d %0d", reads, $signed(val));
              read_unit = 1; read_acc = acc_sel; reads = reads + 1;
            end
            op_sel = 0;
          end
`endif
`ifdef WISHBONE
          4'd6: begin
            quiet = 0;
            while (quiet < 8) begin @(negedge clk); quiet = (idle[b] === 1'b1) ? quiet + 1 : 0; end
            x2c_wishbone.open(b);
            for (k = op[26:0]; k > 0; k = k - 1) begin code = $fscanf(fin, "%h\n", val); x2c_wishbone.write(b, val); end
            x2c_wishbone.close(b);
          end
`endif
          4'd15: stop = 1;
          default: begin $fdisplay(fout, "BADOP %0d %h", n, op); stop = 1; end
        endcase
        n = n + 1;
      end
    end
    if (fin != 0) $fclose(fin);
    $fdisplay(fout, "DONE %0d %0d %0d", cmds, reads, cycles);
    $fclose(fout); $finish;
  end
  always @(negedge clk) if (max_cycles != 0 && cycles >= max_cycles) begin
    $fdisplay(fout, "NOANSWER %0d %0d", reads, cycles); $fclose(fout); $finish;
  end
endmodule
