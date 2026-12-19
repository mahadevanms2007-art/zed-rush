// Module 4: Hardware ReLU, Quantized Shift-Scaling, and ArgMax Classifier
// Sequentially drains NUM_PE accumulators from Module 2 (32 for L1 tiles, 10 for L2),
// aligns 4-bit dot products to 8-bit scale (acc <<< 4), adds 24-bit signed bias,
// applies ReLU + round-shift + uint8 clamp (Layer 1) or signed shift + int16 clamp +
// deterministic strict-'>' ArgMax (Layer 2). ZERO '*' operators and use_dsp="no".
`timescale 1ns/1ps

(* use_dsp = "no" *)
module requant_relu_argmax #(
    parameter NUM_PE   = 32,
    parameter ACC_BITS = 28,
    parameter N_OUT    = 10,
    parameter SHIFT_L1 = 12,
    parameter SHIFT_L2 = 2
) (
    input  wire                        clk,
    input  wire                        rst,
    input  wire                        drain_start,
    input  wire                        drain_layer2,    // 0=L1(ReLU->hid), 1=L2(logits->ArgMax)
    input  wire [5:0]                  drain_base_idx,  // 0 or 32 for L1, 0 for L2
    input  wire [5:0]                  drain_count,     // 32 for L1 tiles, 10 for L2
    input  wire                        eff_mode_4bit,
    input  wire [NUM_PE*ACC_BITS-1:0]  acc_vec_flat,

    // Synchronous bias BRAM read port (Module 1, 1-cycle latency)
    output reg  [6:0]                  bias_rd_addr,
    input  wire signed [23:0]          bias_rd_data,

    // Hidden layer BRAM write port (Module 1)
    output reg                         hid_we,
    output reg  [5:0]                  hid_wr_addr,
    output reg  [7:0]                  hid_wr_data,

    // Outputs
    output reg                         drain_done,
    output reg  [3:0]                  pred_class,
    output reg  signed [15:0]          pred_logit,
    output reg  [N_OUT*16-1:0]         logits_flat
);
    localparam ST_IDLE = 2'd0;
    localparam ST_REQ  = 2'd1;
    localparam ST_DONE = 2'd2;

    reg [1:0]  st;
    reg [5:0]  idx_req;
    reg [5:0]  count_r;
    reg [5:0]  base_r;
    reg        layer2_r;
    reg        mode4_r;

    // 2-stage pipeline aligned with 1-cycle synchronous bias_rd_data:
    //   Cycle t   (ST_REQ): drive bias_rd_addr = idx, capture s1_valid/s1_idx/s1_acc
    //   Cycle t+1:          bias_rd_data <= bias_mem[bias_rd_addr]; s2_* <= s1_*
    //   Cycle t+2:          s2_* and bias_rd_data hold the SAME neuron!
    reg                         s1_valid;
    reg [5:0]                   s1_idx;
    reg signed [ACC_BITS-1:0]   s1_acc;
    reg                         pipe_valid;
    reg [5:0]                   pipe_idx;
    reg signed [ACC_BITS-1:0]   pipe_acc;

    // Align and add bias in 32-bit signed precision (zero overflow risk)
    wire signed [31:0] acc_ext     = {{(32-ACC_BITS){pipe_acc[ACC_BITS-1]}}, pipe_acc};
    wire signed [31:0] acc_aligned = mode4_r ? (acc_ext <<< 4) : acc_ext;
    wire signed [31:0] bias_ext    = {{8{bias_rd_data[23]}}, bias_rd_data};
    wire signed [31:0] pre         = acc_aligned + bias_ext;

    // Layer 1: ReLU + round-half-up right shift + clamp [0, 255]
    wire signed [31:0] l1_half    = (SHIFT_L1 > 0) ? (32'sd1 <<< (SHIFT_L1 - 1)) : 32'sd0;
    wire signed [31:0] l1_shifted = (SHIFT_L1 > 0) ? ((pre + l1_half) >>> SHIFT_L1) : pre;
    wire [7:0]         l1_q       = (pre <= 32'sd0)       ? 8'd0   :
                                    (l1_shifted > 32'sd255) ? 8'd255 : l1_shifted[7:0];

    // Layer 2: arithmetic right shift + clamp [-32768, 32767]
    wire signed [31:0] l2_shifted = (SHIFT_L2 > 0) ? (pre >>> SHIFT_L2) : pre;
    wire signed [15:0] l2_q       = (l2_shifted > 32'sd32767)  ? 16'sd32767  :
                                    (l2_shifted < -32'sd32768) ? -16'sd32768 : l2_shifted[15:0];

    reg signed [15:0] best_logit_r;
    reg [3:0]         best_class_r;

    integer c;
    always @(posedge clk) begin
        if (rst) begin
            st           <= ST_IDLE;
            idx_req      <= 6'd0;
            count_r      <= 6'd0;
            base_r       <= 6'd0;
            layer2_r     <= 1'b0;
            mode4_r      <= 1'b0;
            s1_valid     <= 1'b0;
            s1_idx       <= 6'd0;
            s1_acc       <= {ACC_BITS{1'b0}};
            pipe_valid   <= 1'b0;
            pipe_idx     <= 6'd0;
            pipe_acc     <= {ACC_BITS{1'b0}};
            bias_rd_addr <= 7'd0;
            hid_we       <= 1'b0;
            hid_wr_addr  <= 6'd0;
            hid_wr_data  <= 8'd0;
            drain_done   <= 1'b0;
            pred_class   <= 4'd0;
            pred_logit   <= 16'sd0;
            best_logit_r <= -16'sd32768;
            best_class_r <= 4'd0;
            for (c = 0; c < N_OUT; c = c + 1)
                logits_flat[c*16 +: 16] <= 16'sd0;
        end else begin
            hid_we     <= 1'b0;
            drain_done <= 1'b0;

            // Advance s1 -> pipe so pipe_* matches synchronous bias_rd_data
            pipe_valid <= s1_valid;
            pipe_idx   <= s1_idx;
            pipe_acc   <= s1_acc;

            // Consume stage aligned with bias_rd_data
            if (pipe_valid) begin
                if (!layer2_r) begin
                    hid_we      <= 1'b1;
                    hid_wr_addr <= base_r + pipe_idx;
                    hid_wr_data <= l1_q;
                end else begin
                    if (pipe_idx < N_OUT)
                        logits_flat[pipe_idx[3:0]*16 +: 16] <= l2_q;
                    if (pipe_idx == 6'd0) begin
                        best_logit_r <= l2_q;
                        best_class_r <= 4'd0;
                    end else if (l2_q > best_logit_r) begin
                        best_logit_r <= l2_q;
                        best_class_r <= pipe_idx[3:0];
                    end
                end
            end

            case (st)
                ST_IDLE: begin
                    s1_valid <= 1'b0;
                    if (drain_start) begin
                        idx_req  <= 6'd0;
                        count_r  <= drain_count;
                        base_r   <= drain_base_idx;
                        layer2_r <= drain_layer2;
                        mode4_r  <= eff_mode_4bit;
                        st       <= ST_REQ;
                    end
                end

                ST_REQ: begin
                    if (idx_req < count_r) begin
                        bias_rd_addr <= layer2_r ? (7'd64 + {1'b0, idx_req})
                                                 : ({1'b0, base_r} + {1'b0, idx_req});
                        s1_valid     <= 1'b1;
                        s1_idx       <= idx_req;
                        s1_acc       <= acc_vec_flat[idx_req[4:0]*ACC_BITS +: ACC_BITS];
                        idx_req      <= idx_req + 6'd1;
                    end else begin
                        s1_valid <= 1'b0;
                        if (!s1_valid && !pipe_valid)
                            st <= ST_DONE;
                    end
                end

                ST_DONE: begin
                    s1_valid <= 1'b0;
                    if (layer2_r) begin
                        pred_class <= best_class_r;
                        pred_logit <= best_logit_r;
                    end
                    drain_done <= 1'b1;
                    st         <= ST_IDLE;
                end

                default: st <= ST_IDLE;
            endcase
        end
    end
endmodule
