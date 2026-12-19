# PS 4 Architecture: MAC-Free Bit-Serial Neural Computation Engine

Target: **Digilent ZedBoard (`Zynq-7000 XC7Z020-CLG484-1`)**  
Clock: **`100 MHz` PL (`10.0 ns` period, target `WNS >= 0 ns`)**  
Dataset: **MNIST (`28x28` = `784` grayscale `uint8` features, `10` classes)**  
Network: **`784 -> 64 -> 10` MLP** (`50,816` weights, `74` biases; `ReLU` on hidden layer, `ArgMax` on output)

---

## 1. 5-Module Pipeline Decomposition (Review 1)

```text
  PS (ARM Cortex-A9) / Demo ROM
   │  AXI4-Stream (8-bit, TVALID/TREADY/TLAST)     AXI4-Lite (32-bit regs)
   ▼                                                │
┌──────────────────────────────────────────┐        ▼
│ M1: bitplane_bram_ctrl                   │  ┌──────────────────────────────┐
│  • Input Act BRAM (784 x 8-bit)          │  │ M3: precision_ctrl           │
│  • Hidden Ping-Pong BRAM (64 x 8-bit)    │◄─┤  • SW0 2-FF sync + latch     │
│  • Weight BRAM (1632 x 256-bit, 32xint8) │  │  • AXI4-Lite override        │
│  • Bias Mem (74 x 24-bit signed)         │  │  • 8-bit: planes 7..0 (P=8)  │
│  • MSB-first bit-plane serializer        │  │  • 4-bit: planes 7..4 (P=4)  │
└───────────┬──────────────────────────────┘  └──────────────┬───────────────┘
            │ act_bit (1b), w_vec (256b),                    │ eff_mode_4bit (1b)
            │ plane_first/last, elem_valid                   │ num_planes (4b)
            ▼                                                ▼
┌────────────────────────────────────────────────────────────┐
│ M2: bitserial_pe_array   (* use_dsp = "no" *, ZERO '*')    │
│  • 32 parallel bit-serial shift-and-add PEs                │
│  • Per PE: partial (20b signed) + Horner acc (28b signed)  │
│  • Zero multipliers; LUTs, FFs, and CARRY4 adders only     │
│  • Computes 32 output neurons simultaneously per tile      │
└───────────┬────────────────────────────────────────────────┘
            │ acc_vec (32 x 28-bit signed), tile_done
            ▼
┌────────────────────────────────────────────────────────────┐
│ M4: requant_relu_argmax                                    │
│  • Align 4-bit scale: eff_mode_4bit ? (acc <<< 4) : acc    │
│  • Add signed bias (24b -> 28b)                            │
│  • Layer 1: ReLU + round-shift + clamp uint8 [0..255]      │
│  • Layer 2: arith right-shift + clamp int16 + ArgMax(0..9) │
└───────────┬────────────────────────────────────────────────┘
            │ pred_class (4b), logits[0..9] (10x16b), done
            ▼
┌────────────────────────────────────────────────────────────┐
│ M5: demo_perf_iface                                        │
│  • 32-bit PL cycle counter (total, 8-bit, 4-bit, frames)   │
│  • Hardwired DSP48_USED = 0 verification register          │
│  • AXI4-Lite slave + ZedBoard LED[7:0] status driver       │
└────────────────────────────────────────────────────────────┘
```

## 2. Exact Bit-Serial Math (Horner MSB-First)

- **Unsigned activations**:
  - Input pixels `x[i]` are `uint8` (`0..255`).
  - Hidden activations after ReLU + clamp are `uint8` (`0..255`).
  - In **8-bit mode** (`P = 8`), iterate bit-planes `b = 7, 6, 5, 4, 3, 2, 1, 0`.
  - In **4-bit mode** (`P = 4`), iterate top 4 MSBs `b = 7, 6, 5, 4` (`x_4 = floor(x / 16)`).
- **Signed weights**:
  - Stored as `int8` two's-complement (`-128..+127`) in one shared `256`-bit-wide BRAM (`32` weights/row).
  - Parameter `MASK_WEIGHTS_4BIT`:
    - When `1` (true W4A4 fast mode): `w_eff = eff_mode_4bit ? {w[7:4], 4'b0000} : w[7:0]` (pure wire mux, zero math, cuts switching power in lower 4 bits!).
    - When `0` (W8A4 fast mode): `w_eff = w[7:0]`.
    - *(Final selected setting from `golden/config.json`: `MASK_WEIGHTS_4BIT = 0` (`W8A4`), `SHIFT_L1 = 12`, `SHIFT_L2 = 2`. Measured 10,000-image MNIST accuracy: **8-bit `W8A8` = `96.68%`**, **4-bit `W8A4` = `96.25%`**, naïve MSB-truncated **`W4A4` = `68.34%`**.)*
- **Dot product per output neuron `j` (exact, zero `*`)**:
  - For each bit-plane `b` from `7` down to `7 - (P - 1)`:
    - `partial[j] = sum_{i=0}^{N-1} (x[i][b] ? w_eff[j, i] : 0)` (20-bit signed; worst case `784 * 128 = 100,352 < 2^17`)
    - `acc[j] = (b == 7 ? 0 : (acc[j] <<< 1)) + partial[j]` (28-bit signed; worst case `784 * 128 * 255 = 25,589,760 < 2^25`)
  - Align 4-bit result to 8-bit scale:
    - `S_aligned[j] = eff_mode_4bit ? (acc[j] <<< 4) : acc[j]`
  - Add 24-bit signed bias:
    - `pre[j] = S_aligned[j] + bias[j]` (28-bit signed)
  - Layer 1 activation:
    - `h[j] = (pre[j] <= 0) ? 0 : min(255, (pre[j] + half_l1) >> shift_l1)`
  - Layer 2 logit & ArgMax:
    - `logit[j] = clip_int16(pre[j] >>> shift_l2)`
    - `pred = first argmax_{j in 0..9} logit[j]` (strict `>`, ties go to lower index)

## 3. Memory Map of Weight & Bias BRAM

| Region | Row Range | Count | Width | Description |
| --- | --- | --- | --- | --- |
| L1 Tile 0 (neurons `0..31`) | `0..783` | `784` | `32 x int8` (`256b`) | Input `i=0..783`, lanes `0..31` |
| L1 Tile 1 (neurons `32..63`) | `784..1567` | `784` | `32 x int8` (`256b`) | Input `i=0..783`, lanes `32..63` |
| L2 Tile 0 (neurons `0..9`, pad `10..31` = 0) | `1568..1631` | `64` | `32 x int8` (`256b`) | Hidden `i=0..63`, lanes `0..9` |
| **Total weight rows** | `0..1631` | `1632` | `256b` | `417,792` bits (`~11.6` BRAM36 ideal, `~16` BRAM36 mapped) |
| Bias memory | `0..73` | `74` | `24b` signed | `0..63` = Layer 1, `64..73` = Layer 2 |

## 4. Cycle Budget & Expected Performance @ 100 MHz

| Phase | 8-bit mode (`P=8`) | 4-bit mode (`P=4`) | Notes |
| --- | --- | --- | --- |
| L1 Tile 0 (`784` inputs × `P` planes + `P` flush) | `6,280` | `3,140` | 32 neurons in parallel |
| L1 Tile 0 drain/requant/ReLU (`32` neurons) | `34` | `34` | writes `hidden[0..31]` |
| L1 Tile 1 (`784` inputs × `P` planes + `P` flush) | `6,280` | `3,140` | 32 neurons in parallel |
| L1 Tile 1 drain/requant/ReLU (`32` neurons) | `34` | `34` | writes `hidden[32..63]` |
| L2 Tile 0 (`64` inputs × `P` planes + `P` flush) | `520` | `260` | 10 active neurons |
| L2 drain/logit/ArgMax (`10` neurons) | `13` | `13` | deterministic `>` ArgMax |
| **Total PL cycles (approx.)** | **`~13,165` (~131.7 µs)** | **`~6,625` (~66.3 µs)** | **`~1.99×` speedup!** |

*(Exact cycle counts are measured directly from RTL simulation in `tb/` and hardware counter `CYCLES_8BIT`/`CYCLES_4BIT`.)*

## 5. AXI4-Lite Register Map (`S_AXI_LITE`, 32-bit aligned)

| Offset | Name | Access | Bits |
| --- | --- | --- | --- |
| `0x00` | `CTRL` | R/W | `[0]` start pulse, `[1]` soft reset, `[2]` override_en, `[3]` override_4bit, `[5:4]` load_sel (`0`=img, `1`=weights, `2`=bias), `[11:8]` demo_img_idx |
| `0x04` | `STATUS` | RO | `[0]` busy, `[1]` done_sticky, `[2]` eff_mode_4bit, `[3]` weights_loaded, `[4]` img_loaded, `[5]` zero_dsp_ok (`1`), `[15:8]` fsm_state |
| `0x08` | `RESULT` | RO | `[3:0]` pred_class, `[4]` latched_4bit, `[31:16]` pred_logit (signed 16b) |
| `0x0C` | `CYCLES_LAST` | RO | Last inference cycle count |
| `0x10` | `CYCLES_8BIT` | RO | Last 8-bit inference cycle count |
| `0x14` | `CYCLES_4BIT` | RO | Last 4-bit inference cycle count |
| `0x18` | `FRAME_COUNT` | RO | Completed inference count |
| `0x1C` | `HW_INFO` | RO | `{16'd0 (DSP48_USED), 8'd32 (NUM_PE), 8'h44 ('D'/PS4)}` |
| `0x20`–`0x30` | `LOGITS_0_9` | RO | Packed signed 16-bit pairs `{logit[2k+1], logit[2k]}` (`k=0..4`) |
| `0x34` | `BRAM_ADDR` | R/W | Optional MMIO byte address fallback for bring-up |
| `0x38` | `BRAM_DATA` | WO | Write byte to selected load target & auto-increment |
| `0x3C` | `DEMO_CTRL` | R/W | `[0]` run_demo_rom pulse (loads built-in image `demo_img_idx`) |

## 6. PS–PL Partitioning & Team Plan (Review 1)

- **ARM Cortex-A9 PS (`ps/`)**:
  - Load quantized `int8`/`int4` weights, biases, and MNIST `28x28` test images from SD/UART into DDR3.
  - Stream payloads into PL via AXI-DMA (`S_AXIS`, `TVALID`/`TREADY`/`TLAST`) and orchestrate runs via AXI4-Lite.
  - Run **unaccelerated C software baselines** (standard `int8` MAC loop `-O2` and bit-serial C loop `-O2`) for fair speedup comparison.
  - Forward live results + cycles + accuracy + `DSP48_USED=0` over USB-UART (`J14`, `115,200` bps) to the laptop demo UI.
- **Zynq PL (`rtl/`)**:
  - All 5 mandatory modules run 100% in PL with **0 DSP48E1 slices**.
- **Onboard ZedBoard I/O**:
  - `SW0`: Live precision toggle (`0` = 8-bit high-accuracy, `1` = 4-bit fast mode).
  - `SW[4:1]`: Built-in MNIST demo image index (`0..15`).
  - `BTNC`: Start inference on selected demo image.
  - `BTNR`: Soft reset.
  - `LD[3:0]`: Predicted digit (`0..9` in binary).
  - `LD[4]`: Active mode (`1` = 4-bit fast, `0` = 8-bit).
  - `LD[5]`: Busy.
  - `LD[6]`: Result valid.
  - `LD[7]`: Zero-DSP48 heartbeat / verified indicator.
- **Balanced 2–3 Member Team Split**:
  - **Member 1 (RTL & Synthesis Lead)**: Modules 1–3 (`bitplane_bram_ctrl`, `bitserial_pe_array`, `precision_ctrl`), Vivado block design & `WNS >= 0 ns` / `0 DSP48E1` closure.
  - **Member 2 (Model & Verification Lead)**: MNIST QAT golden model, test vectors, Modules 4–5 (`requant_relu_argmax`, `demo_perf_iface`), self-checking testbenches & DSP48 reference benchmark.
  - **Member 3 (PS, Demo & Deck Lead)**: ARM Cortex-A9 C baseline + DMA/UART app, Python live demo GUI (`28x28` digit + cycles + accuracy + `0 DSP48`), 7-slide technical PPT.
