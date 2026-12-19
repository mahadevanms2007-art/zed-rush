#!/usr/bin/env python3
"""Live Demo Dashboard for Zed Rush PS 4: MAC-Free Bit-Serial Neural Engine.

Supports:
  1. Preview mode (runs right now on archbox with exact RTL cycle counts & golden MNIST outputs):
       python3 host/live_demo.py
  2. Live ZedBoard USB-UART mode (J14, 115,200 bps, reads CSV lines `PS4,idx,true,pred,mode4,cycles,dsp,pe,l0..l9`):
       python3 host/live_demo.py --serial /dev/ttyACM0 --baud 115200
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.widgets import Button
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
GOLDEN = ROOT / "golden"

CYCLES_8B_RTL = 13203
CYCLES_4B_RTL = 6651
CLK_MHZ = 100.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Zed Rush PS 4 Live Demo UI")
    parser.add_argument("--serial", type=str, default="", help="Serial port (e.g. /dev/ttyACM0)")
    parser.add_argument("--baud", type=int, default=115200, help="UART baud rate")
    parser.add_argument("--save-png", type=str, default="", help="Render one screenshot and exit")
    parser.add_argument("--idx", type=int, default=10, help="Initial demo image index (0..15)")
    args = parser.parse_args()

    meta = json.loads((GOLDEN / "demo_meta.json").read_text())
    cfg = json.loads((GOLDEN / "config.json").read_text())

    ser = None
    if args.serial:
        import serial  # type: ignore

        ser = serial.Serial(args.serial, args.baud, timeout=0.5)

    state = {"idx": args.idx % len(meta), "mode4": False, "live_cycles": None, "live_pred": None, "live_logits": None, "dsp": 0}

    fig = plt.figure(figsize=(11, 5.8), facecolor="#0f172a")
    fig.canvas.manager.set_window_title("Zed Rush PS 4 — MAC-Free Bit-Serial Engine")

    ax_img = fig.add_axes([0.04, 0.25, 0.28, 0.56])
    ax_bar = fig.add_axes([0.38, 0.25, 0.34, 0.56])
    ax_txt = fig.add_axes([0.75, 0.22, 0.22, 0.62])
    ax_txt.axis("off")

    fig.text(
        0.04, 0.90,
        "Zed Rush PS 4 — MAC-Free Bit-Serial Engine (XC7Z020, 100 MHz)",
        color="#f8fafc", fontsize=12.5, fontweight="bold",
    )
    fig.text(
        0.76, 0.90,
        "0 / 220 DSP48E1",
        color="#10b981", fontsize=12, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#064e3b", edgecolor="#10b981", lw=1.5),
    )

    def render() -> None:
        item = meta[state["idx"]]
        pix = np.array(item["pixels_u8"], dtype=np.uint8).reshape(28, 28)
        mode4 = state["mode4"]
        pred = state["live_pred"] if state["live_pred"] is not None else (item["pred_4b"] if mode4 else item["pred_8b"])
        logits = state["live_logits"] if state["live_logits"] is not None else (item["logits_4b"] if mode4 else item["logits_8b"])
        cycles = state["live_cycles"] if state["live_cycles"] is not None else (CYCLES_4B_RTL if mode4 else CYCLES_8B_RTL)
        true_lbl = item["true_label"]
        correct = (pred == true_lbl)
        lat_us = cycles / CLK_MHZ
        fps = 1e6 / lat_us
        speedup = CYCLES_8B_RTL / CYCLES_4B_RTL
        acc_10k = (cfg["accuracy_10k"]["w8a4"] if mode4 else cfg["accuracy_10k"]["w8a8"]) * 100.0

        ax_img.clear()
        ax_img.imshow(pix, cmap="inferno", interpolation="nearest")
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        ax_img.set_title(
            f"Demo #{item['demo_idx']} (MNIST #{item['mnist_test_idx']})  |  True: {true_lbl}",
            color="#e2e8f0", fontsize=10,
        )

        ax_bar.clear()
        ax_bar.set_facecolor("#1e293b")
        colors = ["#10b981" if (c == pred and correct) else ("#f59e0b" if c == pred else "#475569") for c in range(10)]
        ax_bar.barh(range(10), logits, color=colors)
        ax_bar.set_yticks(range(10))
        ax_bar.set_yticklabels([str(c) for c in range(10)], color="#e2e8f0")
        ax_bar.tick_params(axis="x", colors="#cbd5e1")
        ax_bar.invert_yaxis()
        ax_bar.axvline(0, color="#94a3b8", lw=0.8)
        ax_bar.set_title("Layer-2 Output Logits (int16, ArgMax)", color="#e2e8f0", fontsize=10)
        for sp in ax_bar.spines.values():
            sp.set_color("#334155")

        ax_txt.clear()
        ax_txt.axis("off")
        mode_name = "4-bit FAST (W8A4)" if mode4 else "8-bit HIGH-ACC (W8A8)"
        verdict = "CORRECT" if correct else "4b TRADE-OFF MISS"
        v_col = "#10b981" if correct else "#f59e0b"
        src = "LIVE UART" if ser is not None else "RTL SIM / GOLDEN"
        lines = [
            (f"Source: {src}", "#94a3b8", 9),
            (f"Mode (SW0): {mode_name}", "#38bdf8", 10),
            (f"Predicted: {pred}", v_col, 19),
            (f"({verdict})", v_col, 10),
            ("", "#000000", 6),
            (f"PL Cycles : {cycles:,}", "#f8fafc", 11),
            (f"Latency   : {lat_us:.2f} us", "#f8fafc", 11),
            (f"Throughput: {fps:,.0f} FPS", "#f8fafc", 11),
            (f"4b/8b Gain: {speedup:.3f}x", "#38bdf8", 11),
            ("", "#000000", 6),
            (f"10k Test Acc:", "#94a3b8", 9),
            (f"  8-bit: {cfg['accuracy_10k']['w8a8']*100:.2f}%", "#e2e8f0", 10),
            (f"  4-bit: {cfg['accuracy_10k']['w8a4']*100:.2f}%", "#e2e8f0", 10),
            (f"Active : {acc_10k:.2f}%", "#10b981", 10),
            ("", "#000000", 6),
            (f"DSP48E1 Used: {state['dsp']} / 220", "#10b981", 10),
            ("Multipliers ('*'): 0", "#10b981", 10),
        ]
        y = 0.96
        for text, col, fs in lines:
            if text:
                ax_txt.text(0.0, y, text, color=col, fontsize=fs, fontweight="bold" if fs >= 11 else "normal",
                            family="monospace", va="top", transform=ax_txt.transAxes)
            y -= 0.056 if fs <= 11 else 0.092

        fig.canvas.draw_idle()

    def on_prev(_event) -> None:
        state["idx"] = (state["idx"] - 1) % len(meta)
        state["live_pred"] = state["live_cycles"] = state["live_logits"] = None
        render()

    def on_next(_event) -> None:
        state["idx"] = (state["idx"] + 1) % len(meta)
        state["live_pred"] = state["live_cycles"] = state["live_logits"] = None
        render()

    def on_toggle(_event) -> None:
        state["mode4"] = not state["mode4"]
        state["live_pred"] = state["live_cycles"] = state["live_logits"] = None
        render()

    if args.save_png:
        render()
        fig.savefig(args.save_png, dpi=140, facecolor=fig.get_facecolor())
        print(f"Saved preview to {args.save_png}")
        return

    b_prev = Button(fig.add_axes([0.04, 0.08, 0.12, 0.08]), "Prev Image", color="#1e293b", hovercolor="#334155")
    b_next = Button(fig.add_axes([0.18, 0.08, 0.12, 0.08]), "Next Image", color="#1e293b", hovercolor="#334155")
    b_mode = Button(fig.add_axes([0.38, 0.08, 0.24, 0.08]), "Toggle 8-bit / 4-bit (SW0)", color="#0369a1", hovercolor="#0284c7")
    for b in (b_prev, b_next, b_mode):
        b.label.set_color("#f8fafc")
    b_prev.on_clicked(on_prev)
    b_next.on_clicked(on_next)
    b_mode.on_clicked(on_toggle)

    if ser is not None:
        def poll_uart() -> None:
            line = ser.readline().decode(errors="ignore").strip()
            if line.startswith("PS4,"):
                parts = line.split(",")
                if len(parts) == 18:
                    state["idx"] = int(parts[1]) % len(meta)
                    state["live_pred"] = int(parts[3])
                    state["mode4"] = bool(int(parts[4]))
                    state["live_cycles"] = int(parts[5])
                    state["dsp"] = int(parts[6])
                    state["live_logits"] = [int(v) for v in parts[8:18]]
                    render()
        timer = fig.canvas.new_timer(interval=100)
        timer.add_callback(poll_uart)
        timer.start()

    render()
    plt.show()


if __name__ == "__main__":
    main()
