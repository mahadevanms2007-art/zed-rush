# Non-project Vivado Tcl build script for PS 4 (MAC-Free Bit-Serial Engine)
# Target: Digilent ZedBoard (xc7z020clg484-1) @ 100 MHz
# Run:    vivado -mode batch -source vivado/build_ps4.tcl

set part_name "xc7z020clg484-1"
set top_name  "bitserial_nn_top"
set out_dir   "vivado/build"
file mkdir $out_dir

# Read PS 4 RTL (all 5 mandatory modules + top; excludes mac_dsp_ref_pe.v!)
read_verilog {
    rtl/precision_ctrl.v
    rtl/bitserial_pe_array.v
    rtl/bitplane_bram_ctrl.v
    rtl/requant_relu_argmax.v
    rtl/demo_perf_iface.v
    rtl/bitserial_nn_top.v
}

# Read generated MNIST QAT memory initialization files
read_mem {
    golden/weights_rows.hex
    golden/biases.hex
    golden/demo_images.hex
}

# Note: vivado/ps4_standalone.xdc contains verified board pin locations (use inside
# a Block Design / wrapper; bitserial_nn_top runs OOC here because AXI ports are internal).
set use_board_xdc 0
if {$use_board_xdc && [file exists "vivado/ps4_standalone.xdc"]} {
    read_xdc vivado/ps4_standalone.xdc
}

# Synthesis (no -max_dsp hack needed -- RTL has zero '*' and (* use_dsp = "no" *)!)
synth_design -top $top_name -part $part_name -mode out_of_context -flatten_hierarchy rebuilt

# Ensure 100 MHz constraint is active even in OOC/headless synthesis check
if {[llength [get_clocks -quiet clk_pl]] == 0} {
    create_clock -period 10.000 -name clk_pl [get_ports clk]
}

# Post-synth reports & strict PS 4 assertions
report_utilization -file "$out_dir/post_synth_utilization.rpt"
report_timing_summary -file "$out_dir/post_synth_timing.rpt"

set dsp_cells [get_cells -hier -filter {PRIMITIVE_TYPE =~ MULT.dsp.* || PRIMITIVE_TYPE =~ ARITH.DSP.*}]
set dsp_count [llength $dsp_cells]
set latch_cells [get_cells -hier -filter {PRIMITIVE_TYPE =~ FLOP_LATCH.latch.*}]
set latch_count [llength $latch_cells]

puts "=== PS 4 POST-SYNTH AUDIT ==="
puts "DSP48E1 count : $dsp_count"
puts "Latch count   : $latch_count"

if {$dsp_count != 0} {
    error "PS 4 RULE VIOLATION: Expected 0 DSP48E1, found $dsp_count!"
}
if {$latch_count != 0} {
    error "RTL RULE VIOLATION: Expected 0 inferred latches, found $latch_count!"
}

# Implementation (OOC timing/place/route verification; wrap with PS7 + AXI-DMA for final .bit)
opt_design
place_design
phys_opt_design
route_design

report_utilization    -file "$out_dir/post_route_utilization.rpt"
report_timing_summary -file "$out_dir/post_route_timing.rpt"
report_power          -file "$out_dir/post_route_power.rpt"
report_drc            -file "$out_dir/post_route_drc.rpt"

set wns [get_property SLACK [get_timing_paths -max_paths 1 -setup]]
puts "Post-route WNS (100 MHz): $wns ns"
if {$wns < 0.0} {
    puts "WARNING: Negative slack WNS=$wns ns -- inspect post_route_timing.rpt!"
}
if {$use_board_xdc} {
    write_bitstream -force "$out_dir/${top_name}.bit"
    puts "Bitstream written to $out_dir/${top_name}.bit"
} else {
    puts "NOTE: OOC synth+route complete! Wrap bitserial_nn_top with Zynq PS7 + AXI-DMA + ps4_standalone.xdc to generate final .bit."
}
