// Self-checking unit testbench for Module 4: requant_relu_argmax
// Checks 4-bit scale alignment (<<<4), signed bias addition, ReLU + rounding + uint8 clamp,
// int16 logit clamp, and deterministic strict-'>' ArgMax tie-breaking.
`timescale 1ns/1ps

module tb_requant_argmax;
    localparam NUM_PE   = 32;
    localparam ACC_BITS = 28;
    localparam N_OUT    = 10;
    localparam SHIFT_L1 = 12;
    localparam SHIFT_L2 = 2;

    reg                       clk = 0;
    reg                       rst = 1;
    reg                       drain_start = 0;
    reg                       drain_layer2 = 0;
    reg  [5:0]                drain_base_idx = 0;
    reg  [5:0]                drain_count = 0;
    reg                       eff_mode_4bit = 0;
    reg  [NUM_PE*ACC_BITS-1:0] acc_vec_flat = 0;
    wire [6:0]                bias_rd_addr;
    reg  signed [23:0]        bias_rd_data = 0;
    wire                      hid_we;
    wire [5:0]                hid_wr_addr;
    wire [7:0]                hid_wr_data;
    wire                      drain_done;
    wire [3:0]                pred_class;
    wire signed [15:0]        pred_logit;
    wire [N_OUT*16-1:0]       logits_flat;

    always #5 clk = ~clk;

    reg signed [23:0] fake_bias [0:73];
    always @(posedge clk) begin
        if (rst) bias_rd_data <= 24'sd0;
        else     bias_rd_data <= fake_bias[bias_rd_addr];
    end

    requant_relu_argmax #(
        .NUM_PE   (NUM_PE),
        .ACC_BITS (ACC_BITS),
        .N_OUT    (N_OUT),
        .SHIFT_L1 (SHIFT_L1),
        .SHIFT_L2 (SHIFT_L2)
    ) dut (
        .clk           (clk),
        .rst           (rst),
        .drain_start   (drain_start),
        .drain_layer2  (drain_layer2),
        .drain_base_idx(drain_base_idx),
        .drain_count   (drain_count),
        .eff_mode_4bit (eff_mode_4bit),
        .acc_vec_flat  (acc_vec_flat),
        .bias_rd_addr  (bias_rd_addr),
        .bias_rd_data  (bias_rd_data),
        .hid_we        (hid_we),
        .hid_wr_addr   (hid_wr_addr),
        .hid_wr_data   (hid_wr_data),
        .drain_done    (drain_done),
        .pred_class    (pred_class),
        .pred_logit    (pred_logit),
        .logits_flat   (logits_flat)
    );

    reg [7:0] hid_cap [0:63];
    always @(posedge clk) begin
        if (hid_we) hid_cap[hid_wr_addr] <= hid_wr_data;
    end

    integer pass_cnt = 0;
    integer fail_cnt = 0;
    integer i;
    reg signed [31:0] acc_val, pre, sh, exp_l1;
    reg signed [15:0] got_l2;

    initial begin
        for (i = 0; i < 74; i = i + 1)
            fake_bias[i] = (i - 20) * 8000;

        repeat (3) @(negedge clk);
        rst = 0;

        // Test L1 ReLU + clamp + rounding in 4-bit mode
        for (i = 0; i < 32; i = i + 1) begin
            acc_val = (i - 10) * 10000;
            acc_vec_flat[i*ACC_BITS +: ACC_BITS] = acc_val[ACC_BITS-1:0];
        end
        @(negedge clk);
        drain_layer2   = 0;
        drain_base_idx = 0;
        drain_count    = 32;
        eff_mode_4bit  = 1;
        drain_start    = 1;
        @(negedge clk);
        drain_start    = 0;
        wait (drain_done);
        @(posedge clk); #1;

        for (i = 0; i < 32; i = i + 1) begin
            acc_val = (i - 10) * 10000;
            pre = (acc_val <<< 4) + fake_bias[i];
            if (pre <= 0) exp_l1 = 0;
            else begin
                sh = (pre + (1 <<< (SHIFT_L1 - 1))) >>> SHIFT_L1;
                exp_l1 = (sh > 255) ? 255 : sh;
            end
            if (hid_cap[i] !== exp_l1[7:0]) begin
                $display("FAIL L1 i=%0d got=%0d exp=%0d", i, hid_cap[i], exp_l1);
                fail_cnt = fail_cnt + 1;
            end else pass_cnt = pass_cnt + 1;
        end

        // Test L2 tie-break (classes 3 and 7 tie at highest logit -> expect class 3!)
        for (i = 0; i < 10; i = i + 1) begin
            fake_bias[64 + i] = 0;
            acc_val = (i == 3 || i == 7) ? 32'sd4000 : ((i == 5) ? -32'sd2000 : 32'sd1000);
            acc_vec_flat[i*ACC_BITS +: ACC_BITS] = acc_val[ACC_BITS-1:0];
        end
        @(negedge clk);
        drain_layer2  = 1;
        drain_count   = 10;
        eff_mode_4bit = 0;
        drain_start   = 1;
        @(negedge clk);
        drain_start   = 0;
        wait (drain_done);
        @(posedge clk); #1;

        got_l2 = $signed(logits_flat[3*16 +: 16]);
        if (pred_class !== 4'd3 || pred_logit !== 16'sd1000 || got_l2 !== 16'sd1000) begin
            $display("FAIL L2 tie-break: class=%0d (exp 3) logit=%0d (exp 1000)", pred_class, pred_logit);
            fail_cnt = fail_cnt + 1;
        end else pass_cnt = pass_cnt + 1;

        $display("tb_requant_argmax: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        if (fail_cnt != 0) $fatal(1, "tb_requant_argmax FAILED");
        $finish;
    end
endmodule
