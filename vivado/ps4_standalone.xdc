# Verified ZedBoard pin & clock constraints sourced from constraints/Zedboard-Master.xdc
# (Digilent/digilent-xdc, xc7z020clg484-1)
#
# Use this file when wrapping bitserial_nn_top inside a Vivado Block Design (PS7 + AXI-DMA)
# or standalone demo wrapper that exposes clk, sw[7:0], btn[4:0], and led[7:0] to package pins.

# 100 MHz PL oscillator clock (Bank 13, 3.3V)
set_property -dict {PACKAGE_PIN Y9 IOSTANDARD LVCMOS33} [get_ports clk]
create_clock -period 10.000 -name clk_pl [get_ports clk]

# User LEDs (Bank 33, fixed 3.3V)
set_property -dict {PACKAGE_PIN T22 IOSTANDARD LVCMOS33} [get_ports {led[0]}]
set_property -dict {PACKAGE_PIN T21 IOSTANDARD LVCMOS33} [get_ports {led[1]}]
set_property -dict {PACKAGE_PIN U22 IOSTANDARD LVCMOS33} [get_ports {led[2]}]
set_property -dict {PACKAGE_PIN U21 IOSTANDARD LVCMOS33} [get_ports {led[3]}]
set_property -dict {PACKAGE_PIN V22 IOSTANDARD LVCMOS33} [get_ports {led[4]}]
set_property -dict {PACKAGE_PIN W22 IOSTANDARD LVCMOS33} [get_ports {led[5]}]
set_property -dict {PACKAGE_PIN U19 IOSTANDARD LVCMOS33} [get_ports {led[6]}]
set_property -dict {PACKAGE_PIN U14 IOSTANDARD LVCMOS33} [get_ports {led[7]}]

# User Pushbuttons (Bank 34, default 1.8V on ZedBoard Vcco)
set_property -dict {PACKAGE_PIN P16 IOSTANDARD LVCMOS18} [get_ports {btn[0]}]  ;# BTNC (run demo)
set_property -dict {PACKAGE_PIN R18 IOSTANDARD LVCMOS18} [get_ports {btn[1]}]  ;# BTNR (soft reset)
set_property -dict {PACKAGE_PIN R16 IOSTANDARD LVCMOS18} [get_ports {btn[2]}]  ;# BTND
set_property -dict {PACKAGE_PIN N15 IOSTANDARD LVCMOS18} [get_ports {btn[3]}]  ;# BTNL
set_property -dict {PACKAGE_PIN T18 IOSTANDARD LVCMOS18} [get_ports {btn[4]}]  ;# BTNU

# User Slide Switches (Bank 35, default 1.8V on ZedBoard Vcco)
set_property -dict {PACKAGE_PIN F22 IOSTANDARD LVCMOS18} [get_ports {sw[0]}]   ;# SW0 (0=8b, 1=4b)
set_property -dict {PACKAGE_PIN G22 IOSTANDARD LVCMOS18} [get_ports {sw[1]}]   ;# SW1 (demo idx[0])
set_property -dict {PACKAGE_PIN H22 IOSTANDARD LVCMOS18} [get_ports {sw[2]}]   ;# SW2 (demo idx[1])
set_property -dict {PACKAGE_PIN F21 IOSTANDARD LVCMOS18} [get_ports {sw[3]}]   ;# SW3 (demo idx[2])
set_property -dict {PACKAGE_PIN H19 IOSTANDARD LVCMOS18} [get_ports {sw[4]}]   ;# SW4 (demo idx[3])
set_property -dict {PACKAGE_PIN H18 IOSTANDARD LVCMOS18} [get_ports {sw[5]}]   ;# SW5
set_property -dict {PACKAGE_PIN H17 IOSTANDARD LVCMOS18} [get_ports {sw[6]}]   ;# SW6
set_property -dict {PACKAGE_PIN M15 IOSTANDARD LVCMOS18} [get_ports {sw[7]}]   ;# SW7

# Treat asynchronous human switch/button inputs as false paths (2-FF synced inside RTL!)
set_false_path -from [get_ports {sw[*]}]
set_false_path -from [get_ports {btn[*]}]
