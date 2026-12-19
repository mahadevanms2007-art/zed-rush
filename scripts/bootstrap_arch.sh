#!/usr/bin/env bash
set -euo pipefail

# Arch Linux package installer for Zed Rush (run interactively; prompts for sudo).
# Flags:
#   --ps5  Also install riscv64-elf-gcc / riscv64-elf-binutils
#   --ml   Also install python-pytorch / python-scikit-learn

WITH_PS5=0
WITH_ML=0
for arg in "$@"; do
  case "$arg" in
    --ps5) WITH_PS5=1 ;;
    --ml) WITH_ML=1 ;;
    -h|--help)
      echo "Usage: bash scripts/bootstrap_arch.sh [--ps5] [--ml]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

PKGS=(
  github-cli
  git-lfs
  jq
  tmux
  uv
  python-pip
  python-numpy
  python-scipy
  python-matplotlib
  python-pillow
  python-pytest
  python-pyserial
  opencv
  python-opencv
  iverilog
  verilator
  yosys
  gtkwave
  arm-none-eabi-gcc
  arm-none-eabi-newlib
  openocd
  picocom
)

if (( WITH_PS5 )); then
  PKGS+=(riscv64-elf-gcc riscv64-elf-binutils)
fi
if (( WITH_ML )); then
  PKGS+=(python-scikit-learn python-pytorch)
fi

echo "Installing Arch packages via pacman:"
printf '  %s\n' "${PKGS[@]}"
echo ""
sudo pacman -S --needed "${PKGS[@]}"

echo ""
echo "Optional: if you want cocotb (testbenches) or wfdb (PS 3 MIT-BIH ECG), run:"
echo "  uv venv .venv && uv pip install --python .venv/bin/python cocotb wfdb pytest numpy scipy matplotlib"
echo ""
echo "Next step: bash scripts/github_connect.sh"
