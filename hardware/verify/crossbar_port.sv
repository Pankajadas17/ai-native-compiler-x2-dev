// x2c: the chip team's crossbar alone, with its Wishbone port, its COMPUTE side and its cells brought out, for crossbar_port.cpp (Verilator).
// Only the wait for one cell write is shorter (4 clocks instead of 360), as in the chip simulation: nothing but time depends on it.
module crossbar_port (
  input logic clk, rst,
  input logic sel, stb, we, input logic [31:0] dat, output wire [31:0] q, output wire ack,                       // Wishbone; sel = interface_sel
  input logic valid, last, input logic [4:0] row, input logic [7:0] pwm, output wire ready,                       // COMPUTE beats, as from the eFPGA
  output wire result, output wire [20:0] value,
  input logic [4:0] look, output wire [31:0] cells                                                                // row `look` of the cells
);
  sky130_bmlabs_reram__cim32x32 #(.PROGRAM_DELAY(4)) x (
    .interface_sel(sel), .i_Levelsh_enable(1'b0), .clk_i(clk), .rst_i(rst),
    .i_cmd_valid(valid), .o_cmd_ready(ready), .i_mode(2'b10), .i_row_index(row), .i_col_index(5'd0), .i_pwm_data(pwm), .i_compute_last(last), .i_compute_all_columns(1'b1),
    .i_target_set1(16'h6472), .i_target_set2(16'h0003), .i_target_reset1(16'h000B), .i_target_reset2(16'h462B),
    .i_no_of_clk_cycles(10'd5), .i_counter_value(10'd5), .i_tdc_time_out(7'd63), .i_tdc_dead_time(2'd2),
    .o_busy(), .o_command_accepted(), .o_compute_pending(), .o_error(), .o_error_valid(), .o_operation_done(), .o_program_readback_active(),
    .o_result_valid(result), .i_result_ready(1'b1), .o_result_data(value), .o_result_last(),
    .wbs_stb_i(stb), .wbs_cyc_i(stb), .wbs_we_i(we), .wbs_sel_i(4'hF), .wbs_dat_i(dat), .wbs_adr_i(32'h3000_0004), .wbs_dat_o(q), .wbs_ack_o(ack),
    .ScanInCC(1'b0), .ScanInDL(1'b0), .ScanInDR(1'b0), .ScanOutCC(), .TM(1'b0),
    .Iref(), .Vcc_read(), .Vcomp(), .Bias_comp2(), .Vcc_wl_read(), .Vcc_wl_set(), .Vbias(), .Vcc_wl_reset(), .Vcc_set(), .VCC_SNEAK(), .dc_bias());
  assign cells = x.u_raw_core.array_state[look];
endmodule
