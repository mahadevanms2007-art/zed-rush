# Zed Rush Workspace — Ready for Swarm

Target: **Digilent ZedBoard (`Zynq-7000 XC7Z020-CLG484-1`)**  
GitHub account configured: `mahadevanms2007-art` (`Mahadevan MS`)  
Selected problem statement: **PS 4 — MAC-Free Bit-Serial Neural Computation Engine** (`MNIST 28x28`, `784 -> 64 -> 10`, `32` parallel PEs, **0 DSP48E1**, `8-bit` ↔ `4-bit` runtime switch)

See [docs/architecture.md](docs/architecture.md) for the locked 5-module decomposition, bit-serial math, AXI register map, and team split.

## Quick Start Checklist (Arch Linux `archbox`)

1. **Inspect current readiness**:
   ```bash
   bash scripts/check_env.sh
   ```
2. **Install Arch Linux GitHub + FPGA open-source packages** (requires your `sudo` password once):
   ```bash
   bash scripts/bootstrap_arch.sh
   ```
   (Installs `github-cli`, `iverilog`, `verilator`, `yosys`, `gtkwave`, `arm-none-eabi-gcc`, `arm-none-eabi-newlib`, `openocd`, `picocom`, `tmux`, `uv`, `git-lfs`, `jq`, Python science/vision libs; pass `--ps5` for `riscv64-elf-gcc` / `riscv64-elf-binutils`, or `--ml` for `python-pytorch` / `python-scikit-learn`.)
3. **Authenticate GitHub** (HTTPS OAuth or SSH key):
   ```bash
   bash scripts/github_connect.sh
   ```
   Never paste tokens or passwords into chat.
4. **Set this directory as your active workspace** in Antigravity:
   `/home/teto/.gemini/antigravity/scratch/zed-rush`
5. **Vivado / Vitis note**:
   Vivado is not currently installed on this Arch Linux root partition. Confirm whether you will run Vivado synthesis/bitstream generation on Windows dual-boot (`nvme0n1p3`), a lab PC, or a teammate's machine, while running rapid RTL lint, sim, golden models, and PS/host tooling on `archbox`.

## Directory Layout

- `rtl/` — synthesizable Verilog/SystemVerilog PL modules (Modules 1–5 + AXI wrappers)
- `tb/` — self-checking testbenches (`iverilog`, `verilator`, `cocotb`)
- `golden/` — Python/C golden reference models & test vector exporters
- `ps/` — ARM Cortex-A9 C baseline & AXI-DMA / UART orchestration
- `host/` — laptop live demo visualization / serial interface (`115,200`–`230,400 bps`)
- `constraints/` — Digilent ZedBoard master XDC reference (do not invent pin numbers!)
- `vivado/` — reproducible Tcl build/report scripts (`xc7z020clg484-1`)
- `datasets/` — download scripts & `.gitignore`d raw data
- `benchmarks/` — utilization, WNS/Fmax, and PL vs. ARM speedup logs
- `docs/slides/` — architecture specs & 7-slide Review 3 deck outline
- `scripts/` — environment check, Arch bootstrap, and GitHub connect helpers

## Launching the Antigravity Swarm

Once this folder is your active workspace and you pick your problem statement, type `/swarm` and paste (replacing `PS X`):

> We are competing in Zed Rush on Digilent ZedBoard (`XC7Z020-CLG484-1`), and we selected **PS X**. Read `AGENTS.md` first. Launch parallel specialists following the exclusive file ownership table in `AGENTS.md`:
> - `architect`: freeze 5-module block diagram, bit widths, AXI interfaces, and Review 1 plan in `docs/architecture.md`
> - `golden`: build the exact golden reference model and deterministic test vector exporter in `golden/`
> - `rtl`: write synthesizable Module 1–5 skeletons and Module 1 implementation in `rtl/`
> - `verify`: write self-checking testbenches against `golden/` in `tb/` and run `iverilog`/`verilator`/`yosys`
> - `vivado`: write `xc7z020clg484-1` non-project Tcl build & report scripts in `vivado/`
> - `ps_demo`: build the ARM C baseline + USB-UART live demo scaffold in `ps/` and `host/`
> - `slides`: maintain the 7-slide technical PPT outline in `docs/slides/`
> Prioritize Review 1 (19 Dec, 1:30 PM IST) deliverables first.
