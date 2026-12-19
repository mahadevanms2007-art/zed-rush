/*
 * PS 4 Software Baseline & Zynq-7000 PS-PL Orchestration (ARM Cortex-A9 / x86 host)
 *
 * Benchmarks honestly with -O2:
 *   1. Standard int8 MAC MLP (784->64->10)
 *   2. Bit-serial 8-bit (W8A8) software loop
 *   3. Bit-serial 4-bit (W8A4) software loop
 *
 * On Zynq-7000 bare-metal / Linux (-DZYNQ_PS), also provides the AXI4-Lite register
 * interface matching docs/architecture.md (0x00..0x3C) and prints CSV telemetry
 * over USB-UART (J14, 115,200 bps) for host/live_demo.py.
 */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdio.h>
#include <time.h>
#include "model_weights.h"

static inline int32_t mask_w4(int8_t w) {
    return (int32_t)((w >> 4) << 4);
}

static uint8_t forward_mac_int8(const uint8_t x[NN_N_IN], int16_t logits_out[NN_N_OUT]) {
    uint8_t h[NN_N_HID];
    for (int j = 0; j < NN_N_HID; j++) {
        int32_t acc = NN_B1[j];
        for (int i = 0; i < NN_N_IN; i++) {
            acc += (int32_t)x[i] * (int32_t)NN_W1[i * NN_N_HID + j];
        }
        if (acc <= 0) {
            h[j] = 0;
        } else {
            int32_t q = (acc + (1 << (NN_SHIFT_L1 - 1))) >> NN_SHIFT_L1;
            h[j] = (q > 255) ? 255 : (uint8_t)q;
        }
    }
    int16_t best = -32768;
    uint8_t pred = 0;
    for (int j = 0; j < NN_N_OUT; j++) {
        int32_t acc = NN_B2[j];
        for (int i = 0; i < NN_N_HID; i++) {
            acc += (int32_t)h[i] * (int32_t)NN_W2[i * NN_N_OUT + j];
        }
        int32_t q = acc >> NN_SHIFT_L2;
        if (q > 32767) q = 32767;
        if (q < -32768) q = -32768;
        logits_out[j] = (int16_t)q;
        if (j == 0 || logits_out[j] > best) {
            best = logits_out[j];
            pred = (uint8_t)j;
        }
    }
    return pred;
}

static uint8_t forward_bitserial(const uint8_t x[NN_N_IN], int mode_4bit, int16_t logits_out[NN_N_OUT]) {
    uint8_t h[NN_N_HID];
    int end_bit = mode_4bit ? 4 : 0;

    for (int j = 0; j < NN_N_HID; j++) {
        int32_t acc = 0;
        for (int b = 7; b >= end_bit; b--) {
            int32_t partial = 0;
            for (int i = 0; i < NN_N_IN; i++) {
                if ((x[i] >> b) & 1) {
                    int32_t w = (mode_4bit && NN_MASK_W4) ? mask_w4(NN_W1[i * NN_N_HID + j])
                                                          : (int32_t)NN_W1[i * NN_N_HID + j];
                    partial += w;
                }
            }
            acc = (b == 7 ? 0 : (acc << 1)) + partial;
        }
        if (mode_4bit) acc <<= 4;
        acc += NN_B1[j];
        if (acc <= 0) {
            h[j] = 0;
        } else {
            int32_t q = (acc + (1 << (NN_SHIFT_L1 - 1))) >> NN_SHIFT_L1;
            h[j] = (q > 255) ? 255 : (uint8_t)q;
        }
    }

    int16_t best = -32768;
    uint8_t pred = 0;
    for (int j = 0; j < NN_N_OUT; j++) {
        int32_t acc = 0;
        for (int b = 7; b >= end_bit; b--) {
            int32_t partial = 0;
            for (int i = 0; i < NN_N_HID; i++) {
                if ((h[i] >> b) & 1) {
                    int32_t w = (mode_4bit && NN_MASK_W4) ? mask_w4(NN_W2[i * NN_N_OUT + j])
                                                          : (int32_t)NN_W2[i * NN_N_OUT + j];
                    partial += w;
                }
            }
            acc = (b == 7 ? 0 : (acc << 1)) + partial;
        }
        if (mode_4bit) acc <<= 4;
        acc += NN_B2[j];
        int32_t q = acc >> NN_SHIFT_L2;
        if (q > 32767) q = 32767;
        if (q < -32768) q = -32768;
        logits_out[j] = (int16_t)q;
        if (j == 0 || logits_out[j] > best) {
            best = logits_out[j];
            pred = (uint8_t)j;
        }
    }
    return pred;
}

#ifdef ZYNQ_PS
/* Replace BASEADDR with Vivado Address Editor base address for bitserial_nn_top */
#ifndef PS4_BASEADDR
#define PS4_BASEADDR 0x43C00000U
#endif
#define REG_CTRL        (*(volatile uint32_t *)(PS4_BASEADDR + 0x00U))
#define REG_STATUS      (*(volatile uint32_t *)(PS4_BASEADDR + 0x04U))
#define REG_RESULT      (*(volatile uint32_t *)(PS4_BASEADDR + 0x08U))
#define REG_CYCLES_LAST (*(volatile uint32_t *)(PS4_BASEADDR + 0x0CU))
#define REG_CYCLES_8BIT (*(volatile uint32_t *)(PS4_BASEADDR + 0x10U))
#define REG_CYCLES_4BIT (*(volatile uint32_t *)(PS4_BASEADDR + 0x14U))
#define REG_FRAME_COUNT (*(volatile uint32_t *)(PS4_BASEADDR + 0x18U))
#define REG_HW_INFO     (*(volatile uint32_t *)(PS4_BASEADDR + 0x1CU))
#define REG_DEMO_CTRL   (*(volatile uint32_t *)(PS4_BASEADDR + 0x3CU))
#define REG_LOGIT_PAIR(k) (*(volatile uint32_t *)(PS4_BASEADDR + 0x20U + 4U * (k)))

static void ps_run_demo_and_print(uint8_t img_idx, int mode_4bit) {
    REG_CTRL = (uint32_t)((img_idx & 0xFU) << 8) | (1U << 2) | (mode_4bit ? (1U << 3) : 0U);
    REG_DEMO_CTRL = 1U;
    while ((REG_STATUS & 0x2U) == 0U) { }
    uint32_t res = REG_RESULT;
    uint32_t cyc = REG_CYCLES_LAST;
    uint32_t hw  = REG_HW_INFO;
    printf("PS4,%u,%u,%u,%u,%u,%u,%u",
           img_idx, NN_DEMO_LABELS[img_idx], (res & 0xFU),
           ((res >> 4) & 1U), cyc, ((hw >> 16) & 0xFFFFU), ((hw >> 8) & 0xFFU));
    for (int k = 0; k < 5; k++) {
        uint32_t pair = REG_LOGIT_PAIR(k);
        printf(",%d,%d", (int16_t)(pair & 0xFFFFU), (int16_t)((pair >> 16) & 0xFFFFU));
    }
    printf("\n");
}
#endif

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e6 + ts.tv_nsec * 1e-3;
}

int main(void) {
    int16_t l_mac[NN_N_OUT], l_bs8[NN_N_OUT], l_bs4[NN_N_OUT];
    int ok_mac = 0, ok_bs8 = 0, ok_bs4 = 0, match_8 = 0;
    const int reps = 50;

    double t0 = now_us();
    for (int r = 0; r < reps; r++) {
        for (int k = 0; k < NN_N_DEMO; k++) {
            uint8_t p = forward_mac_int8(NN_DEMO_IMAGES[k], l_mac);
            if (r == 0 && p == NN_DEMO_LABELS[k]) ok_mac++;
        }
    }
    double us_mac = (now_us() - t0) / (reps * NN_N_DEMO);

    t0 = now_us();
    for (int r = 0; r < reps; r++) {
        for (int k = 0; k < NN_N_DEMO; k++) {
            uint8_t p8 = forward_bitserial(NN_DEMO_IMAGES[k], 0, l_bs8);
            uint8_t pm = forward_mac_int8(NN_DEMO_IMAGES[k], l_mac);
            if (r == 0) {
                if (p8 == NN_DEMO_LABELS[k]) ok_bs8++;
                int exact = 1;
                for (int c = 0; c < NN_N_OUT; c++) if (l_bs8[c] != l_mac[c]) exact = 0;
                if (exact && p8 == pm) match_8++;
            }
        }
    }
    double us_bs8 = (now_us() - t0) / (reps * NN_N_DEMO);

    t0 = now_us();
    for (int r = 0; r < reps; r++) {
        for (int k = 0; k < NN_N_DEMO; k++) {
            uint8_t p4 = forward_bitserial(NN_DEMO_IMAGES[k], 1, l_bs4);
            if (r == 0 && p4 == NN_DEMO_LABELS[k]) ok_bs4++;
        }
    }
    double us_bs4 = (now_us() - t0) / (reps * NN_N_DEMO);

    printf("PS 4 C Baseline Results (%d demo images, %d reps):\n", NN_N_DEMO, reps);
    printf("  MAC int8       : %d/%d correct | %.1f us/img\n", ok_mac, NN_N_DEMO, us_mac);
    printf("  Bit-serial 8b  : %d/%d correct | %.1f us/img | bit-exact vs MAC: %d/%d\n",
           ok_bs8, NN_N_DEMO, us_bs8, match_8, NN_N_DEMO);
    printf("  Bit-serial 4b  : %d/%d correct | %.1f us/img\n", ok_bs4, NN_N_DEMO, us_bs4);
    printf("  SW note: measure ARM Cortex-A9 directly on ZedBoard (gcc -O2) for final Review 3 table!\n");
    return (match_8 == NN_N_DEMO) ? 0 : 1;
}
