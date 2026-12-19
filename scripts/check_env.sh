#!/usr/bin/env bash
set -euo pipefail

echo "=== Zed Rush Environment Check ($(uname -n)) ==="
echo "Date: $(date -Is)"
echo "User: $(whoami)"
echo "CPU cores: $(nproc)"
free -h | awk '/Mem:/{print "RAM: "$2" total, "$7" available"}'
df -h / | awk 'NR==2{print "Disk (/): "$4" free of "$2" ("$5" used)"}'

echo ""
echo "--- Git & GitHub ---"
if command -v git >/dev/null 2>&1; then
  echo "[OK] git $(git --version | awk '{print $3}')"
  echo "     user.name  = $(git config --global user.name || echo '<unset>')"
  echo "     user.email = $(git config --global user.email || echo '<unset>')"
else
  echo "[MISSING] git"
fi

if command -v gh >/dev/null 2>&1; then
  echo "[OK] gh $(gh --version | head -n1 | awk '{print $3}')"
  if gh auth status >/dev/null 2>&1; then
    echo "[OK] gh authenticated"
    gh auth status 2>&1 | sed 's/^/     /'
  else
    echo "[TODO] gh installed but not authenticated -> run: bash scripts/github_connect.sh"
  fi
else
  echo "[MISSING] gh (github-cli) -> run: bash scripts/bootstrap_arch.sh"
fi

if ls ~/.ssh/id_* >/dev/null 2>&1; then
  echo "[OK] SSH key(s) present: $(ls ~/.ssh/id_*.pub 2>/dev/null | xargs -r basename -a | tr '\n' ' ')"
else
  echo "[INFO] No SSH keys in ~/.ssh yet (optional if using gh HTTPS auth)"
fi

echo ""
echo "--- FPGA / HDL / Cross-Compile Tools ---"
for t in iverilog vvp verilator yosys gtkwave vivado vitis xsct arm-none-eabi-gcc riscv64-elf-gcc openocd picocom tmux uv; do
  if command -v "$t" >/dev/null 2>&1; then
    echo "[OK] $t -> $(command -v "$t")"
  else
    echo "[MISSING] $t"
  fi
done

echo ""
echo "--- Python Modules ---"
python3 - <<'EOF'
import importlib.util
for m in ["numpy", "scipy", "matplotlib", "PIL", "cv2", "pytest", "serial", "cocotb", "sklearn", "torch", "wfdb"]:
    status = "OK" if importlib.util.find_spec(m) else "MISSING"
    print(f"[{status}] python:{m}")
EOF

echo ""
echo "--- Hardware / USB (ZedBoard JTAG & UART) ---"
if ls /dev/ttyUSB* /dev/ttyACM* >/dev/null 2>&1; then
  ls -la /dev/ttyUSB* /dev/ttyACM* 2>/dev/null || true
else
  echo "[INFO] No /dev/ttyUSB* or /dev/ttyACM* connected right now"
fi
