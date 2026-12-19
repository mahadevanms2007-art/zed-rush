---
name: zed-rush-rtl-check
description: Fast open-source Verilog/SystemVerilog lint, simulation, and Yosys synthesis sanity check for Zed Rush PL modules (Digilent ZedBoard XC7Z020-CLG484-1) prior to Vivado implementation.
---

# Zed Rush Fast RTL Check

Use this pre-flight gate before handing RTL off to Vivado (note: final timing `WNS >= 0 ns @ 100 MHz`, exact XC7Z020 utilization, and bitstream MUST still come from Vivado).

## 1. Lint (Zero Latches & Width Hygiene)

```bash
verilator --lint-only -Wall -Wno-DECLFILENAME --top-module <TOP> rtl/*.v rtl/*.sv
```

Check specifically for:
- `LATCH`: unintended latches (forbidden by Zed Rush rubric)
- `WIDTH` / `WIDTHCONCAT`: fixed-point truncation or sign-extension bugs
- Asynchronous resets (prefer synchronous resets per Review 2 rubric)

## 2. Self-Checking Simulation

```bash
iverilog -g2012 -Wall -o tb/sim_<MOD>.vvp rtl/<MOD>.v tb/tb_<MOD>.v
vvp tb/sim_<MOD>.vvp
```

Confirm the testbench prints a deterministic `PASS` count and exits non-zero on any mismatch against `golden/` vectors. Test backpressure (`TREADY` deassertion) for AXI4-Stream modules.

## 3. Yosys Quick Synthesis & Latch / Multiplier Audit

```bash
yosys -p "read_verilog -sv rtl/*.v; synth_xilinx -family xc7 -top <TOP>; stat"
```

- For **PS 4 (MAC-Free Bit-Serial)**: verify **zero** `DSP48E1` cells and no `*` multipliers in RTL.
- Verify flip-flops/LUTs/BRAMs stay comfortably within ZedBoard limits: `53,200` LUTs, `106,400` FFs, `140` BRAM36 (`280` RAMB18 eq.), `220` DSP48E1.
- Remember Yosys `synth_xilinx` reports estimates only; always verify final numbers in Vivado (`report_utilization`, `report_timing_summary`).
