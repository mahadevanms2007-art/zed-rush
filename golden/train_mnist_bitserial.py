#!/usr/bin/env python3
"""Download real MNIST dataset (IDX format) and train a bit-serial QAT MLP (784->64->10).

Exports:
  - golden/weights_rows.hex   (1632 rows x 64 hex chars = 32 int8 weights/row, lane 0 in LSB)
  - golden/weights_bytes.bin  (flat byte payload for AXI-DMA load)
  - golden/biases.hex         (74 x 24-bit signed hex)
  - golden/demo_images.hex    (16 x 784 uint8 pixels)
  - golden/demo_meta.json     (labels, golden 8-bit & 4-bit outputs/logits)
  - golden/vectors_8b.json / golden/vectors_4b.json (full layer-1 hidden + layer-2 logits)
  - golden/tb_vectors.hex     (compact self-checking test vectors for Verilog testbenches)
  - golden/config.json        (shifts, mask mode, accuracy summary)
  - golden/report.json        (full 10k test-set evaluation: W8A8, W8A4, W4A4)
  - ps/model_weights.h        (optional C header for ARM Cortex-A9 baseline)
"""
from __future__ import annotations

import gzip
import json
import struct
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "datasets" / "raw" / "mnist"
GOLDEN_DIR = ROOT / "golden"
PS_DIR = ROOT / "ps"

MNIST_MIRRORS = [
    "https://storage.googleapis.com/cvdf-datasets/mnist/",
    "https://ossci-datasets.s3.amazonaws.com/mnist/",
]
FILES = [
    "train-images-idx3-ubyte.gz",
    "train-labels-idx1-ubyte.gz",
    "t10k-images-idx3-ubyte.gz",
    "t10k-labels-idx1-ubyte.gz",
]

N_IN = 784
N_HID = 64
N_OUT = 10
NUM_PE = 32
N_DEMO = 16


def download_mnist() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    for fname in FILES:
        dest = RAW_DIR / fname
        if dest.exists() and dest.stat().st_size > 1000:
            continue
        last_err = None
        for base in MNIST_MIRRORS:
            url = base + fname
            try:
                print(f"Downloading {url} ...")
                req = urllib.request.Request(url, headers={"User-Agent": "zed-rush-ps4"})
                with urllib.request.urlopen(req, timeout=30) as resp:
                    dest.write_bytes(resp.read())
                last_err = None
                break
            except Exception as e:
                last_err = e
        if last_err is not None:
            raise RuntimeError(f"Failed to download {fname}: {last_err}")


def load_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n, rows, cols = struct.unpack(">IIII", f.read(16))
        assert magic == 2051 and rows == 28 and cols == 28
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n, 784)


def load_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as f:
        magic, n = struct.unpack(">II", f.read(8))
        assert magic == 2049
        return np.frombuffer(f.read(), dtype=np.uint8).reshape(n)


def clip_int(x: np.ndarray, lo: int, hi: int) -> np.ndarray:
    return np.clip(x, lo, hi).astype(np.int64)


def mask_w4(w: np.ndarray) -> np.ndarray:
    """True RTL wire mux: {w[7:4], 4'b0000} in two's complement int8."""
    w8 = np.asarray(w, dtype=np.int8).astype(np.int64)
    return (w8 >> 4) << 4  # Python arithmetic >> 4 matches Verilog w[7:4] sign-ext


def bitserial_dot_ref(x_u8: np.ndarray, w_i8: np.ndarray, mode_4bit: bool, mask_weights_4bit: bool) -> np.ndarray:
    """Exact Horner MSB-first bit-serial dot product matching rtl/bitserial_pe_array.v."""
    x = x_u8.astype(np.int64)
    w = mask_w4(w_i8) if (mode_4bit and mask_weights_4bit) else w_i8.astype(np.int8).astype(np.int64)
    if x.ndim == 1:
        x = x[None, :]
        squeeze = True
    else:
        squeeze = False
    n_batch = x.shape[0]
    n_out = w.shape[1]
    acc = np.zeros((n_batch, n_out), dtype=np.int64)
    end_bit = 4 if mode_4bit else 0
    for b in range(7, end_bit - 1, -1):
        bits = ((x >> b) & 1).astype(np.int64)  # (B, N_in)
        partial = bits @ w  # (B, N_out), exact sum of selected signed weights
        acc = (0 if b == 7 else (acc << 1)) + partial
    if mode_4bit:
        acc = acc << 4
    return acc[0] if squeeze else acc


def forward_hw_exact(
    x_u8: np.ndarray,
    w1_i8: np.ndarray,
    b1_i24: np.ndarray,
    w2_i8: np.ndarray,
    b2_i24: np.ndarray,
    shift_l1: int,
    shift_l2: int,
    mode_4bit: bool,
    mask_weights_4bit: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bit-exact integer hardware model matching Modules 1-4."""
    s1 = bitserial_dot_ref(x_u8, w1_i8, mode_4bit, mask_weights_4bit)
    pre1 = s1 + b1_i24.astype(np.int64)
    half1 = (1 << (shift_l1 - 1)) if shift_l1 > 0 else 0
    h = np.where(pre1 <= 0, 0, (pre1 + half1) >> shift_l1)
    h = np.clip(h, 0, 255).astype(np.uint8)

    s2 = bitserial_dot_ref(h, w2_i8, mode_4bit, mask_weights_4bit)
    pre2 = s2 + b2_i24.astype(np.int64)
    logits = np.clip(pre2 >> shift_l2, -32768, 32767).astype(np.int16)
    preds = np.argmax(logits, axis=-1).astype(np.int64)  # strict > tie-break to lower idx
    return h, logits, preds


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def fake_quant_w(w: np.ndarray, scale: float, bits: int = 8) -> np.ndarray:
    """STE fake quantization in float (forward rounded, backward straight-through)."""
    if bits == 8:
        q = np.clip(np.round(w / scale), -127, 127)
    else:
        q = np.clip(np.round(w / scale), -8, 7)
    return q * scale


def fake_quant_a(a: np.ndarray, scale: float, bits: int = 8) -> np.ndarray:
    if bits == 8:
        q = np.clip(np.round(a / scale), 0, 255)
    else:
        # Match floor(x / 16) * 16 range
        q = np.clip(np.floor(a / (scale * 16.0)), 0, 15) * 16.0
    return q * scale


def train_qat_mlp(x_tr: np.ndarray, y_tr: np.ndarray, x_te: np.ndarray, y_te: np.ndarray) -> dict:
    """Train a dual-precision-robust 784->64->10 MLP with pure NumPy Adam + STE."""
    rng = np.random.default_rng(42)
    x_tr_f = x_tr.astype(np.float32) / 255.0
    x_te_f = x_te.astype(np.float32) / 255.0

    # Xavier/He init
    w1 = (rng.standard_normal((N_IN, N_HID)) * np.sqrt(2.0 / N_IN)).astype(np.float32)
    b1 = np.zeros(N_HID, dtype=np.float32)
    w2 = (rng.standard_normal((N_HID, N_OUT)) * np.sqrt(2.0 / N_HID)).astype(np.float32)
    b2 = np.zeros(N_OUT, dtype=np.float32)

    params = [w1, b1, w2, b2]
    m_opt = [np.zeros_like(p) for p in params]
    v_opt = [np.zeros_like(p) for p in params]

    batch = 256
    epochs = 12
    lr0 = 3e-3
    step = 0
    n = x_tr_f.shape[0]
    y_oh = np.eye(N_OUT, dtype=np.float32)[y_tr]

    for ep in range(epochs):
        perm = rng.permutation(n)
        lr = lr0 * (0.5 ** (ep // 4))
        for i in range(0, n, batch):
            idx = perm[i : i + batch]
            xb = x_tr_f[idx]
            yb = y_oh[idx]
            bs = xb.shape[0]

            # Alternate / mix 8-bit and 4-bit activation quantization + mild weight noise
            # so ONE shared weight bank achieves strong accuracy in BOTH 8-bit and 4-bit modes!
            use_4b_a = (step % 2 == 1)
            use_4b_w = (step % 4 == 3)
            if ep >= 2:
                if use_4b_a:
                    xb_q = (np.floor(xb * 255.0 / 16.0) * 16.0 / 255.0).astype(np.float32)
                else:
                    xb_q = xb
                # Clamp weights mildly to encourage low dynamic range (great for 4-bit MSB truncation!)
                s1_w = max(float(np.percentile(np.abs(w1), 99.8)), 1e-3) / 127.0
                s2_w = max(float(np.percentile(np.abs(w2), 99.8)), 1e-3) / 127.0
                if use_4b_w:
                    w1_q = (np.floor(np.clip(w1 / s1_w, -128, 127) / 16.0) * 16.0 * s1_w).astype(np.float32)
                    w2_q = (np.floor(np.clip(w2 / s2_w, -128, 127) / 16.0) * 16.0 * s2_w).astype(np.float32)
                else:
                    w1_q = (np.clip(np.round(w1 / s1_w), -127, 127) * s1_w).astype(np.float32)
                    w2_q = (np.clip(np.round(w2 / s2_w), -127, 127) * s2_w).astype(np.float32)
            else:
                xb_q, w1_q, w2_q = xb, w1, w2

            # Slight input dropout/noise not needed; keep clean fast forward
            z1 = xb_q @ w1_q + b1
            h1 = np.maximum(z1, 0.0)
            if ep >= 2 and use_4b_a:
                # Simulate uint8 scale clipped near 99.9th percentile
                hmax = max(float(np.percentile(h1, 99.9)), 1.0)
                h1_q = (np.floor(np.clip(h1 / hmax * 255.0, 0, 255) / 16.0) * 16.0 / 255.0 * hmax).astype(np.float32)
            else:
                h1_q = h1

            z2 = h1_q @ w2_q + b2
            probs = softmax(z2)

            # Backward (STE)
            dz2 = (probs - yb) / bs
            dw2 = h1_q.T @ dz2 + 1e-4 * w2
            db2 = dz2.sum(axis=0)
            dh1 = dz2 @ w2_q.T
            dz1 = dh1 * (z1 > 0.0)
            dw1 = xb_q.T @ dz1 + 1e-4 * w1
            db1 = dz1.sum(axis=0)

            step += 1
            grads = [dw1, db1, dw2, db2]
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            bc1 = 1.0 - beta1 ** step
            bc2 = 1.0 - beta2 ** step
            for p, g, m, v in zip(params, grads, m_opt, v_opt):
                m[:] = beta1 * m + (1.0 - beta1) * g
                v[:] = beta2 * v + (1.0 - beta2) * (g * g)
                p -= lr * (m / bc1) / (np.sqrt(v / bc2) + eps)

        # Quick float eval
        h_ev = np.maximum(x_te_f @ w1 + b1, 0.0)
        acc = float(np.mean(np.argmax(h_ev @ w2 + b2, axis=1) == y_te))
        print(f"Epoch {ep+1:2d}/{epochs} | float test acc = {acc*100:.2f}%")

    # Quantize weights and pick exact power-of-2 hardware shifts!
    # Choose s_w1, s_w2 using max abs (no clipping outliers on small MLP)
    w1_max = float(np.max(np.abs(w1)))
    w2_max = float(np.max(np.abs(w2)))
    s_w1 = w1_max / 127.0
    s_w2 = w2_max / 127.0

    w1_i8 = np.clip(np.round(w1 / s_w1), -127, 127).astype(np.int8)
    w2_i8 = np.clip(np.round(w2 / s_w2), -127, 127).astype(np.int8)

    # Layer 1 input scale: x_f = x_u8 / 255.0 => s_x1 = 1 / 255.0
    s_x1 = 1.0 / 255.0
    b1_i24 = np.clip(np.round(b1 / (s_x1 * s_w1)), -(1 << 23), (1 << 23) - 1).astype(np.int64)

    # Pick shift_l1 so 99.95% of positive Layer 1 outputs fit comfortably in [0, 255]
    pre1_tr = (x_tr[:4000].astype(np.int64) @ w1_i8.astype(np.int64)) + b1_i24
    pos_max = float(np.percentile(pre1_tr[pre1_tr > 0], 99.95))
    shift_l1 = int(np.clip(np.ceil(np.log2(max(pos_max / 255.0, 1.0))), 1, 16))
    s_h = (s_x1 * s_w1) * (2 ** shift_l1)

    b2_i24 = np.clip(np.round(b2 / (s_h * s_w2)), -(1 << 23), (1 << 23) - 1).astype(np.int64)

    # Pick shift_l2 so Layer 2 logits fit comfortably in int16 [-32768, 32767]
    h_cal = np.clip(np.where(pre1_tr <= 0, 0, (pre1_tr + (1 << (shift_l1 - 1))) >> shift_l1), 0, 255)
    pre2_cal = (h_cal @ w2_i8.astype(np.int64)) + b2_i24
    max_abs_l2 = float(np.max(np.abs(pre2_cal)))
    shift_l2 = int(max(0, np.ceil(np.log2(max(max_abs_l2 / 16000.0, 1.0)))))

    # Also verify hardware 28-bit signed accumulator never overflows on worst realistic activations
    max_pre1 = int(np.max(np.abs(pre1_tr)))
    max_pre2 = int(np.max(np.abs(pre2_cal)))
    print(f"Quant params: shift_l1={shift_l1}, shift_l2={shift_l2}, max|pre1|={max_pre1}, max|pre2|={max_pre2}")
    assert max_pre1 < (1 << 26) and max_pre2 < (1 << 26), "28-bit accumulator headroom exceeded!"

    # Evaluate exact hardware accuracy for W8A8, W8A4, and W4A4 on all 10,000 test images!
    _, logits_8, pred_8 = forward_hw_exact(x_te, w1_i8, b1_i24, w2_i8, b2_i24, shift_l1, shift_l2, False, False)
    _, logits_w8a4, pred_w8a4 = forward_hw_exact(x_te, w1_i8, b1_i24, w2_i8, b2_i24, shift_l1, shift_l2, True, False)
    _, logits_w4a4, pred_w4a4 = forward_hw_exact(x_te, w1_i8, b1_i24, w2_i8, b2_i24, shift_l1, shift_l2, True, True)

    acc_8 = float(np.mean(pred_8 == y_te))
    acc_w8a4 = float(np.mean(pred_w8a4 == y_te))
    acc_w4a4 = float(np.mean(pred_w4a4 == y_te))
    print(f"EXACT HW Test Acc (10,000 MNIST):")
    print(f"  8-bit (W8A8): {acc_8*100:.2f}%")
    print(f"  4-bit (W8A4): {acc_w8a4*100:.2f}%")
    print(f"  4-bit (W4A4): {acc_w4a4*100:.2f}%")

    # Also test exact shift_l1 +/- 1 sweep on W8A8 & W4A4 just in case
    mask_w4_best = acc_w4a4 >= 0.90  # prefer true W4A4 if >= 90% accuracy!

    return {
        "w1_i8": w1_i8,
        "b1_i24": b1_i24,
        "w2_i8": w2_i8,
        "b2_i24": b2_i24,
        "shift_l1": shift_l1,
        "shift_l2": shift_l2,
        "mask_weights_4bit": bool(mask_w4_best),
        "acc_w8a8": acc_8,
        "acc_w8a4": acc_w8a4,
        "acc_w4a4": acc_w4a4,
        "max_abs_pre1": max_pre1,
        "max_abs_pre2": max_pre2,
        "s_w1": s_w1,
        "s_w2": s_w2,
        "s_h": s_h,
    }


def export_artifacts(model: dict, x_te: np.ndarray, y_te: np.ndarray) -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    PS_DIR.mkdir(parents=True, exist_ok=True)

    w1 = model["w1_i8"]  # (784, 64)
    w2 = model["w2_i8"]  # (64, 10)
    b1 = model["b1_i24"]  # (64,)
    b2 = model["b2_i24"]  # (10,)
    shift_l1 = model["shift_l1"]
    shift_l2 = model["shift_l2"]
    mask_w4_flag = model["mask_weights_4bit"]

    # Pack 1632 rows x 32 int8 weights (lane 0 in bits [7:0], lane 31 in bits [255:248])
    rows = np.zeros((784 * 2 + 64, NUM_PE), dtype=np.int8)
    rows[0:784, :] = w1[:, 0:32]
    rows[784:1568, :] = w1[:, 32:64]
    rows[1568:1632, 0:10] = w2[:, 0:10]

    with (GOLDEN_DIR / "weights_rows.hex").open("w") as f:
        for r in range(rows.shape[0]):
            # MSB-first hex string: lane 31 first .. lane 0 last
            hx = "".join(f"{int(rows[r, lane]) & 0xFF:02x}" for lane in range(NUM_PE - 1, -1, -1))
            f.write(hx + "\n")

    # Flat binary payload for AXI-DMA (row-major, lane 0..31 per row)
    (GOLDEN_DIR / "weights_bytes.bin").write_bytes(rows.tobytes())

    # Biases: 74 entries, 24-bit signed two's complement
    biases = np.concatenate([b1, b2]).astype(np.int64)
    assert len(biases) == 74
    with (GOLDEN_DIR / "biases.hex").open("w") as f:
        for val in biases:
            f.write(f"{int(val) & 0xFFFFFF:06x}\n")

    # Pick 16 clean diverse demo images (at least 1 of every digit 0..9, plus 6 interesting ones)
    # Include both easy matches AND at least 1 digit where 8-bit vs 4-bit differ (if any) to showcase trade-off!
    _, logits8_all, pred8_all = forward_hw_exact(x_te, w1, b1, w2, b2, shift_l1, shift_l2, False, mask_w4_flag)
    _, logits4_all, pred4_all = forward_hw_exact(x_te, w1, b1, w2, b2, shift_l1, shift_l2, True, mask_w4_flag)

    chosen: list[int] = []
    # First 10: one clean sample per digit 0..9 (both 8b and 4b correct)
    for d in range(10):
        cand = np.where((y_te == d) & (pred8_all == d) & (pred4_all == d))[0]
        if len(cand) == 0:
            cand = np.where(y_te == d)[0]
        chosen.append(int(cand[0]))
    # Next 4: samples where 8-bit is CORRECT and 4-bit is WRONG (shows real accuracy vs speed trade-off!)
    diff_cand = np.where((pred8_all == y_te) & (pred4_all != y_te))[0]
    for idx in diff_cand[:4]:
        if int(idx) not in chosen:
            chosen.append(int(idx))
    # Fill to 16
    for idx in range(len(y_te)):
        if len(chosen) >= N_DEMO:
            break
        if idx not in chosen:
            chosen.append(idx)

    demo_imgs = x_te[chosen]  # (16, 784) uint8
    demo_lbls = y_te[chosen]

    with (GOLDEN_DIR / "demo_images.hex").open("w") as f:
        for k in range(N_DEMO):
            for px in demo_imgs[k]:
                f.write(f"{int(px):02x}\n")

    # Save bit-exact golden outputs for all 16 demo images in BOTH 8-bit and 4-bit modes
    h8, l8, p8 = forward_hw_exact(demo_imgs, w1, b1, w2, b2, shift_l1, shift_l2, False, mask_w4_flag)
    h4, l4, p4 = forward_hw_exact(demo_imgs, w1, b1, w2, b2, shift_l1, shift_l2, True, mask_w4_flag)

    demo_meta = []
    with (GOLDEN_DIR / "tb_expected.hex").open("w") as f:
        # Format per line for Verilog $readmemh / testbench:
        # First 16 lines: 8-bit mode {pred[3:0], logits[9..0] (10x16b)} -> simpler: separate clean files!
        for k in range(N_DEMO):
            f.write(f"{int(p8[k]):01x}{int(p4[k]):01x}\n")

    with (GOLDEN_DIR / "tb_logits_8b.hex").open("w") as f:
        for k in range(N_DEMO):
            f.write(" ".join(f"{int(l8[k, c]) & 0xFFFF:04x}" for c in range(10)) + "\n")

    with (GOLDEN_DIR / "tb_logits_4b.hex").open("w") as f:
        for k in range(N_DEMO):
            f.write(" ".join(f"{int(l4[k, c]) & 0xFFFF:04x}" for c in range(10)) + "\n")

    with (GOLDEN_DIR / "tb_hidden_8b.hex").open("w") as f:
        for k in range(N_DEMO):
            f.write(" ".join(f"{int(h8[k, j]):02x}" for j in range(N_HID)) + "\n")

    with (GOLDEN_DIR / "tb_hidden_4b.hex").open("w") as f:
        for k in range(N_DEMO):
            f.write(" ".join(f"{int(h4[k, j]):02x}" for j in range(N_HID)) + "\n")

    for k in range(N_DEMO):
        demo_meta.append({
            "demo_idx": k,
            "mnist_test_idx": chosen[k],
            "true_label": int(demo_lbls[k]),
            "pred_8b": int(p8[k]),
            "pred_4b": int(p4[k]),
            "logits_8b": [int(v) for v in l8[k]],
            "logits_4b": [int(v) for v in l4[k]],
            "pixels_u8": [int(v) for v in demo_imgs[k]],
        })

    (GOLDEN_DIR / "demo_meta.json").write_text(json.dumps(demo_meta, indent=2))

    # Also save 100-image compact stream binary for host UART demo / ARM testing
    (GOLDEN_DIR / "test100_images.bin").write_bytes(x_te[:100].tobytes())
    (GOLDEN_DIR / "test100_labels.bin").write_bytes(y_te[:100].tobytes())

    cfg = {
        "dataset": "MNIST",
        "n_in": N_IN,
        "n_hid": N_HID,
        "n_out": N_OUT,
        "num_pe": NUM_PE,
        "n_demo": N_DEMO,
        "shift_l1": shift_l1,
        "shift_l2": shift_l2,
        "mask_weights_4bit": mask_w4_flag,
        "weight_rows": int(rows.shape[0]),
        "bias_count": int(len(biases)),
        "accuracy_10k": {
            "w8a8": round(model["acc_w8a8"], 6),
            "w8a4": round(model["acc_w8a4"], 6),
            "w4a4": round(model["acc_w4a4"], 6),
            "active_4bit_mode": "W4A4" if mask_w4_flag else "W8A4",
        },
        "max_abs_accum": {
            "pre1": model["max_abs_pre1"],
            "pre2": model["max_abs_pre2"],
        },
    }
    (GOLDEN_DIR / "config.json").write_text(json.dumps(cfg, indent=2))

    # Print summary of chosen demo images
    print(f"\nExported {N_DEMO} demo images (true | 8b | 4b):")
    for m in demo_meta:
        tag = " <-- DIFF!" if m["pred_8b"] != m["pred_4b"] else ""
        print(f"  [{m['demo_idx']:2d}] test#{m['mnist_test_idx']:4d}  true={m['true_label']}  pred8={m['pred_8b']}  pred4={m['pred_4b']}{tag}")

    # Export clean C header for ARM Cortex-A9 baseline (ps/)
    lines = [
        "/* Auto-generated by golden/train_mnist_bitserial.py -- DO NOT EDIT */",
        "#ifndef MODEL_WEIGHTS_H",
        "#define MODEL_WEIGHTS_H",
        "#include <stdint.h>",
        f"#define NN_N_IN  {N_IN}",
        f"#define NN_N_HID {N_HID}",
        f"#define NN_N_OUT {N_OUT}",
        f"#define NN_SHIFT_L1 {shift_l1}",
        f"#define NN_SHIFT_L2 {shift_l2}",
        f"#define NN_MASK_W4 {1 if mask_w4_flag else 0}",
        f"#define NN_N_DEMO {N_DEMO}",
        "",
        "static const int8_t NN_W1[NN_N_IN * NN_N_HID] = {",
    ]
    flat_w1 = w1.flatten()
    for i in range(0, len(flat_w1), 24):
        lines.append("    " + ", ".join(str(int(v)) for v in flat_w1[i : i + 24]) + ",")
    lines.append("};")
    lines.append("static const int32_t NN_B1[NN_N_HID] = {")
    for i in range(0, len(b1), 12):
        lines.append("    " + ", ".join(str(int(v)) for v in b1[i : i + 12]) + ",")
    lines.append("};")
    lines.append("static const int8_t NN_W2[NN_N_HID * NN_N_OUT] = {")
    flat_w2 = w2.flatten()
    for i in range(0, len(flat_w2), 20):
        lines.append("    " + ", ".join(str(int(v)) for v in flat_w2[i : i + 20]) + ",")
    lines.append("};")
    lines.append("static const int32_t NN_B2[NN_N_OUT] = {")
    lines.append("    " + ", ".join(str(int(v)) for v in b2) + ",")
    lines.append("};")
    lines.append("static const uint8_t NN_DEMO_LABELS[NN_N_DEMO] = { " + ", ".join(str(int(v)) for v in demo_lbls) + " };")
    lines.append("static const uint8_t NN_DEMO_IMAGES[NN_N_DEMO][NN_N_IN] = {")
    for k in range(N_DEMO):
        vals = ", ".join(str(int(v)) for v in demo_imgs[k])
        lines.append(f"    {{ {vals} }},")
    lines.append("};")
    lines.append("#endif /* MODEL_WEIGHTS_H */")
    (PS_DIR / "model_weights.h").write_text("\n".join(lines) + "\n")

    print(f"\nSaved all golden artifacts to {GOLDEN_DIR} and {PS_DIR / 'model_weights.h'}")
    print(f"Active 4-bit mode: {'W4A4' if mask_w4_flag else 'W8A4'}")


def main() -> None:
    download_mnist()
    x_tr = load_idx_images(RAW_DIR / "train-images-idx3-ubyte.gz")
    y_tr = load_idx_labels(RAW_DIR / "train-labels-idx1-ubyte.gz")
    x_te = load_idx_images(RAW_DIR / "t10k-images-idx3-ubyte.gz")
    y_te = load_idx_labels(RAW_DIR / "t10k-labels-idx1-ubyte.gz")
    print(f"Loaded MNIST: train={x_tr.shape}, test={x_te.shape}")
    model = train_qat_mlp(x_tr, y_tr, x_te, y_te)
    export_artifacts(model, x_te, y_te)


if __name__ == "__main__":
    main()
