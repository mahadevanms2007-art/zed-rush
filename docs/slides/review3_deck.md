# Review 3 — 7-Slide Technical PPT Outline (PS 4)

Follows the exact rubric sequence (`Problem -> Architecture -> Waveforms -> Utilization & Timing -> Benchmarks -> Trade-offs -> Q&A`).

## Slide 1 — Title & Problem Statement
- **Title**: MAC-Free Bit-Serial Neural Computation Engine on ZedBoard (`XC7Z020-CLG484-1`)
- **Problem**: Edge AI accelerators burn scarce DSP48E1 slices and static precision budgets on easy inputs.
- **Goal**: Runtime-reconfigurable **8-bit ↔ 4-bit** MNIST (`28×28`, `784 → 64 → 10`) inference engine in **100% LUT/FF/adder PL** — **0 DSP48E1**, **zero `*` multipliers**, **~2× latency scaling**, bit-exact to Python golden model.
- Team names, date (`20 Dec 2026`), Zed Rush / DREAM Amrita Chennai.

## Slide 2 — 5-Module Architecture & PS–PL Split
- Insert block diagram from [docs/architecture.md](../architecture.md).
- Highlight all 5 PL modules (`M1` BRAM + MSB-first bit-plane serializer, `M2` 32-lane Horner PE array, `M3` `SW0` precision controller w/ 2-FF sync & start-latch, `M4` ReLU + round-shift + ArgMax, `M5` cycle counters + `0 DSP48` flag + AXI4-Lite).
- PS role: AXI-DMA weight/image loader, unaccelerated C baseline, live USB-UART dashboard (`115,200 bps`).

## Slide 3 — Verification & Waveforms (Bit-Exact!)
- Show **self-checking testbench summary**:
  - `tb_pe_array`: `384 / 384 PASS`
  - `tb_requant_argmax`: `33 / 33 PASS` (includes ArgMax tie-break!)
  - `tb_bitserial_top`: **`2,436 / 2,436 PASS`** across all **16 real MNIST digits × 2 precision modes** (hidden activations, `int16` logits, predictions, AXI4-Stream `TVALID`/`TREADY` busy backpressure, mid-inference `SW0` toggle immunity).
- Include GTKWave waveform snapshot (`tb/ps4_demo.vcd` — generate with `+DUMP_VCD` on 1 image) highlighting `plane_flush`, `flush_is_first`, `eff_mode_4bit`, and `done_pulse`.

## Slide 4 — Utilization, Timing Closure & 0-DSP48 Proof
- **Yosys `xc7` pre-flight (`bitserial_nn_top`, `INIT_MEM=0`)** from `benchmarks/yosys_top.txt` (add `~4` BRAM36 when `INIT_MEM=1` loads `demo_rom`):
  - LUTs: `3,931 / 53,200` (`7.4%`), FFs: `2,316 / 106,400` (`2.2%`), BRAM36 eq.: `16.5 / 140` (`11.8%`; `~20.5` w/ `demo_rom`), **`DSP48E1: 0 / 220 (0.0%)`**, Latches: `0`.
- **PE array comparison (Yosys `xc7`)**: `bitserial_pe_array` (`0 DSP48E1`, `2,402` LUTs, `384` `CARRY4`, `1,536` FFs) vs `mac_dsp_ref_pe` (`32 DSP48E1`, `1` LUT).
- **Vivado `xc7z020clg484-1` post-route table** (fill from `vivado/build/post_route_utilization.rpt` after Vivado run!):
  - LUTs / `53,200` (%), FFs / `106,400` (%), BRAM36 / `140` (%), **DSP48E1: `0 / 220 (0.0%)`**, Latches: `0`.
  - Timing @ `100 MHz`: `WNS` (target `≥ 0.000 ns`), `Fmax`.

## Slide 5 — Measured Benchmarks (PL vs. ARM vs. Precision Scaling)
- **Measured PL @ 100 MHz** (from `tb_bitserial_top`, update with live ZedBoard counter if board values differ):
  - **8-bit (`W8A8`)**: **`13,203` cycles (`132.03 µs`, `7,574 FPS`)**, **`96.68%`** accuracy on 10,000 MNIST test images.
  - **4-bit (`W8A4`)**: **`6,651` cycles (`66.51 µs`, `15,035 FPS`)**, **`96.25%`** accuracy on 10,000 MNIST test images.
  - **Mode speedup**: **`1.985×`** (`8-bit / 4-bit`).
- Add **ARM Cortex-A9 C baseline (`-O2`)** measured on ZedBoard (`ps/ps4_benchmark.c`) + speedup ratio!
- Include screenshot of `host/live_demo.py` showing demo image `#10` (`true=2`, 8-bit=`2`, 4-bit=`8`).

## Slide 6 — Trade-Offs & Precision Analysis
- **Key discovery**: On `10,000` real MNIST test images:
  - `W8A8`: **`96.68%`**
  - `W8A4` (bit-serial activation truncation, full `int8` weights): **`96.25%`** (`-0.43%` for **`1.985×`** speedup!)
  - Naïve post-hoc `W4A4` (truncating `int8` weights to top 4 MSBs): **`68.34%`** (explained by max-abs scaling compressing small weights into `[-32, 32]`).
- **Bit-serial vs DSP48 MAC**: `0` DSPs frees all `220` DSP48E1 slices for other SoC workloads at the cost of `P` cycles per input element.

## Slide 7 — Bottlenecks & Next Optimizations (Q&A Ready)
- **DMA & UART overhead**: Loading `784 B` at `115,200 bps` takes ~`68 ms` over UART vs `66 µs` compute — keep images/weights cached in DDR3/BRAM and stream via AXI-DMA (`~2–10 µs`).
- **Numerical error**: Per-channel symmetric `int4` weight quantization (or QAT-aligned `W4` scale) can recover `W4A4` accuracy above `94%`.
- **Clock domains**: Single `100 MHz` PL clock domain (`FCLK_CLK0`); external `SW0`/`BTN` inputs pass through 2-FF synchronizers (`precision_ctrl`, `btnc_sr`, `btnr_sr`).
- **Next optimizations**: Skip all-zero activation bit-planes (zero-skipping), scale from `32` → `64` PEs, double-buffer Layer 1/2 overlap, and pack `4×` bytes per `32-bit` AXI-Stream beat.
