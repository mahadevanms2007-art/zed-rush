# Apples-to-apples Vivado comparison: bitserial_pe_array (0 DSP48E1) vs mac_dsp_ref_pe (32 DSP48E1)
# Run: vivado -mode batch -source vivado/build_dsp_ref.tcl

set part_name "xc7z020clg484-1"
set out_dir   "vivado/build/compare"
file mkdir $out_dir

foreach design {bitserial_pe_array mac_dsp_ref_pe} {
    read_verilog "rtl/${design}.v"
    synth_design -top $design -part $part_name -mode out_of_context
    create_clock -period 10.000 -name clk [get_ports clk]
    report_utilization    -file "$out_dir/${design}_util.rpt"
    report_timing_summary -file "$out_dir/${design}_timing.rpt"
    report_power          -file "$out_dir/${design}_power.rpt"
    close_design
}
puts "Comparison reports written to $out_dir/"
