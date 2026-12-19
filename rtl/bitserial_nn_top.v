// Top-level PL Accelerator: PS 4 MAC-Free Bit-Serial Neural Computation Engine
// Target: Digilent ZedBoard (Zynq-7000 XC7Z020-CLG484-1), 100 MHz PL, 0 DSP48E1
`timescale 1ns/1ps

(* use_dsp = "no" *)
module bitserial_nn_top #(
    parameter NUM_PE            = 32,
    parameter N_IN              = 784,
    parameter N_HID             = 64,
    parameter N_OUT             = 10,
    parameter SHIFT_L1          = 12,
    parameter SHIFT_L2          = 2,
    parameter MASK_WEIGHTS_4BIT = 0,
    parameter INIT_MEM          = 1,
    parameter WEIGHTS_HEX       = "golden/weights_rows.hex",
    parameter BIASES_HEX        = "golden/biases.hex",
    parameter DEMO_HEX          = "golden/demo_images.hex"
) (
    input  wire        clk,
    input  wire        rst,

    // Onboard ZedBoard peripherals
    input  wire [7:0]  sw,              // SW0=mode_4bit, SW[4:1]=demo_img_idx
    input  wire [4:0]  btn,             // BTNC(btn[0])=run demo, BTNR(btn[1])=soft reset
    output wire [7:0]  led,

    // AXI4-Stream slave (8-bit DMA loader for image / weights / bias)
    input  wire [7:0]  s_axis_tdata,
    input  wire        s_axis_tvalid,
    output wire        s_axis_tready,
    input  wire        s_axis_tlast,

    // AXI4-Lite slave (control, status, cycle counters, logits, 0-DSP48 flag)
    input  wire [7:0]  s_axi_awaddr,
    input  wire        s_axi_awvalid,
    output wire        s_axi_awready,
    input  wire [31:0] s_axi_wdata,
    input  wire [3:0]  s_axi_wstrb,
    input  wire        s_axi_wvalid,
    output wire        s_axi_wready,
    output wire [1:0]  s_axi_bresp,
    output wire        s_axi_bvalid,
    input  wire        s_axi_bready,
    input  wire [7:0]  s_axi_araddr,
    input  wire        s_axi_arvalid,
    output wire        s_axi_arready,
    output wire [31:0] s_axi_rdata,
    output wire [1:0]  s_axi_rresp,
    output wire        s_axi_rvalid,
    input  wire        s_axi_rready,

    // Direct telemetry taps (handy for sim & ILA)
    output wire        done_pulse,
    output wire [3:0]  pred_class_out,
    output wire [31:0] cycles_8bit_out,
    output wire [31:0] cycles_4bit_out
);
    localparam ACC_BITS = 28;

    // Synchronize BTNC (start demo) & BTNR (soft reset) with rising-edge detect
    reg [2:0] btnc_sr, btnr_sr;
    always @(posedge clk) begin
        if (rst) begin
            btnc_sr <= 3'b000;
            btnr_sr <= 3'b000;
        end else begin
            btnc_sr <= {btnc_sr[1:0], btn[0]};
            btnr_sr <= {btnr_sr[1:0], btn[1]};
        end
    end
    wire btnc_rise = btnc_sr[1] && !btnc_sr[2];
    wire btnr_rise = btnr_sr[1] && !btnr_sr[2];

    // Control signals from Module 5
    wire        ctrl_start_pulse, ctrl_demo_pulse, ctrl_soft_rst;
    wire        ctrl_override_en, ctrl_override_4bit;
    wire [1:0]  ctrl_load_sel;
    wire [3:0]  ctrl_demo_img_idx;
    wire        mmio_wr_en;
    wire [15:0] mmio_wr_addr;
    wire [7:0]  mmio_wr_data;

    wire eff_rst = rst || btnr_rise || ctrl_soft_rst;

    // Top-level layer-sequencing FSM
    localparam FS_IDLE       = 4'd0;
    localparam FS_L1_T0      = 4'd1;
    localparam FS_DRAIN_L1T0 = 4'd2;
    localparam FS_L1_T1      = 4'd3;
    localparam FS_DRAIN_L1T1 = 4'd4;
    localparam FS_L2_T0      = 4'd5;
    localparam FS_DRAIN_L2   = 4'd6;
    localparam FS_DONE       = 4'd7;

    reg [3:0] fsm;
    reg       use_demo_r;
    reg [3:0] demo_idx_r;
    reg       tile_start_r;
    reg       tile_layer2_r;
    reg       tile_idx_r;
    reg       drain_start_r;
    reg       drain_layer2_r;
    reg [5:0] drain_base_r;
    reg [5:0] drain_count_r;
    reg       infer_start_r;
    reg       infer_done_r;

    wire busy = (fsm != FS_IDLE);
    wire start_dma_img = ctrl_start_pulse && !busy;
    wire start_demo    = (ctrl_demo_pulse || btnc_rise) && !busy;
    wire any_start     = start_dma_img || start_demo;

    // Precision controller (Module 3)
    wire       live_mode_4bit, eff_mode_4bit;
    wire [2:0] start_plane, end_plane, shift_align;
    wire [3:0] num_planes;
    wire [31:0] cycles_last_w, frame_count_w;
    wire _unused_prec = (^num_planes) ^ (^shift_align) ^ (^sw[7:5]) ^ (^btn[4:2]) ^ (^cycles_last_w) ^ (^frame_count_w);

    precision_ctrl u_prec (
        .clk           (clk),
        .rst           (eff_rst),
        .sw_mode_4bit  (sw[0]),
        .override_en   (ctrl_override_en),
        .override_4bit (ctrl_override_4bit),
        .latch_pulse   (any_start),
        .live_mode_4bit(live_mode_4bit),
        .eff_mode_4bit (eff_mode_4bit),
        .start_plane   (start_plane),
        .end_plane     (end_plane),
        .num_planes    (num_planes),
        .shift_align   (shift_align)
    );

    // Interconnect wires
    wire                  pe_tile_clear, pe_elem_valid, act_bit;
    wire [NUM_PE*8-1:0]   w_vec_flat;
    wire                  pe_plane_flush, flush_is_first, pe_tile_done;
    wire                  weights_loaded, img_loaded;
    wire [NUM_PE*ACC_BITS-1:0] acc_vec_flat;
    wire [6:0]            bias_rd_addr;
    wire signed [23:0]    bias_rd_data;
    wire                  hid_we;
    wire [5:0]            hid_wr_addr;
    wire [7:0]            hid_wr_data;
    wire                  drain_done;
    wire [3:0]            pred_class;
    wire signed [15:0]    pred_logit;
    wire [N_OUT*16-1:0]   logits_flat;

    // Module 1: Bit-plane serializer & BRAM controller
    bitplane_bram_ctrl #(
        .NUM_PE            (NUM_PE),
        .N_IN              (N_IN),
        .N_HID             (N_HID),
        .MASK_WEIGHTS_4BIT (MASK_WEIGHTS_4BIT),
        .INIT_MEM          (INIT_MEM),
        .WEIGHTS_HEX       (WEIGHTS_HEX),
        .BIASES_HEX        (BIASES_HEX),
        .DEMO_HEX          (DEMO_HEX)
    ) u_bram (
        .clk            (clk),
        .rst            (eff_rst),
        .s_axis_tdata   (s_axis_tdata),
        .s_axis_tvalid  (s_axis_tvalid),
        .s_axis_tready  (s_axis_tready),
        .s_axis_tlast   (s_axis_tlast),
        .load_sel       (ctrl_load_sel),
        .busy           (busy),
        .mmio_wr_en     (mmio_wr_en),
        .mmio_wr_addr   (mmio_wr_addr),
        .mmio_wr_data   (mmio_wr_data),
        .hid_we         (hid_we),
        .hid_wr_addr    (hid_wr_addr),
        .hid_wr_data    (hid_wr_data),
        .bias_rd_addr   (bias_rd_addr),
        .bias_rd_data   (bias_rd_data),
        .tile_start     (tile_start_r),
        .tile_layer2    (tile_layer2_r),
        .tile_idx       (tile_idx_r),
        .use_demo_src   (use_demo_r),
        .demo_img_idx   (demo_idx_r),
        .eff_mode_4bit  (eff_mode_4bit),
        .start_plane    (start_plane),
        .end_plane      (end_plane),
        .pe_tile_clear  (pe_tile_clear),
        .pe_elem_valid  (pe_elem_valid),
        .act_bit        (act_bit),
        .w_vec_flat     (w_vec_flat),
        .pe_plane_flush (pe_plane_flush),
        .flush_is_first (flush_is_first),
        .pe_tile_done   (pe_tile_done),
        .weights_loaded (weights_loaded),
        .img_loaded     (img_loaded)
    );

    // Module 2: MAC-free bit-serial PE array
    bitserial_pe_array #(
        .NUM_PE   (NUM_PE),
        .W_BITS   (8),
        .PART_BITS(20),
        .ACC_BITS (ACC_BITS)
    ) u_pe (
        .clk            (clk),
        .rst            (eff_rst),
        .tile_clear     (pe_tile_clear),
        .elem_valid     (pe_elem_valid),
        .act_bit        (act_bit),
        .w_vec_flat     (w_vec_flat),
        .plane_flush    (pe_plane_flush),
        .flush_is_first (flush_is_first),
        .acc_vec_flat   (acc_vec_flat)
    );

    // Module 4: ReLU, quantized shift-scaling & ArgMax
    requant_relu_argmax #(
        .NUM_PE   (NUM_PE),
        .ACC_BITS (ACC_BITS),
        .N_OUT    (N_OUT),
        .SHIFT_L1 (SHIFT_L1),
        .SHIFT_L2 (SHIFT_L2)
    ) u_requant (
        .clk            (clk),
        .rst            (eff_rst),
        .drain_start    (drain_start_r),
        .drain_layer2   (drain_layer2_r),
        .drain_base_idx (drain_base_r),
        .drain_count    (drain_count_r),
        .eff_mode_4bit  (eff_mode_4bit),
        .acc_vec_flat   (acc_vec_flat),
        .bias_rd_addr   (bias_rd_addr),
        .bias_rd_data   (bias_rd_data),
        .hid_we         (hid_we),
        .hid_wr_addr    (hid_wr_addr),
        .hid_wr_data    (hid_wr_data),
        .drain_done     (drain_done),
        .pred_class     (pred_class),
        .pred_logit     (pred_logit),
        .logits_flat    (logits_flat)
    );

    // Top-level sequencing FSM
    always @(posedge clk) begin
        if (eff_rst) begin
            fsm            <= FS_IDLE;
            use_demo_r     <= 1'b0;
            demo_idx_r     <= 4'd0;
            tile_start_r   <= 1'b0;
            tile_layer2_r  <= 1'b0;
            tile_idx_r     <= 1'b0;
            drain_start_r  <= 1'b0;
            drain_layer2_r <= 1'b0;
            drain_base_r   <= 6'd0;
            drain_count_r  <= 6'd0;
            infer_start_r  <= 1'b0;
            infer_done_r   <= 1'b0;
        end else begin
            tile_start_r  <= 1'b0;
            drain_start_r <= 1'b0;
            infer_start_r <= 1'b0;
            infer_done_r  <= 1'b0;

            case (fsm)
                FS_IDLE: begin
                    if (any_start) begin
                        use_demo_r    <= start_demo;
                        demo_idx_r    <= btnc_rise ? sw[4:1] : ctrl_demo_img_idx;
                        tile_layer2_r <= 1'b0;
                        tile_idx_r    <= 1'b0;
                        tile_start_r  <= 1'b1;
                        infer_start_r <= 1'b1;
                        fsm           <= FS_L1_T0;
                    end
                end

                FS_L1_T0: begin
                    if (pe_tile_done) begin
                        drain_layer2_r <= 1'b0;
                        drain_base_r   <= 6'd0;
                        drain_count_r  <= 6'd32;
                        drain_start_r  <= 1'b1;
                        fsm            <= FS_DRAIN_L1T0;
                    end
                end

                FS_DRAIN_L1T0: begin
                    if (drain_done) begin
                        tile_layer2_r <= 1'b0;
                        tile_idx_r    <= 1'b1;
                        tile_start_r  <= 1'b1;
                        fsm           <= FS_L1_T1;
                    end
                end

                FS_L1_T1: begin
                    if (pe_tile_done) begin
                        drain_layer2_r <= 1'b0;
                        drain_base_r   <= 6'd32;
                        drain_count_r  <= 6'd32;
                        drain_start_r  <= 1'b1;
                        fsm            <= FS_DRAIN_L1T1;
                    end
                end

                FS_DRAIN_L1T1: begin
                    if (drain_done) begin
                        tile_layer2_r <= 1'b1;
                        tile_idx_r    <= 1'b0;
                        tile_start_r  <= 1'b1;
                        fsm           <= FS_L2_T0;
                    end
                end

                FS_L2_T0: begin
                    if (pe_tile_done) begin
                        drain_layer2_r <= 1'b1;
                        drain_base_r   <= 6'd0;
                        drain_count_r  <= 6'd10;
                        drain_start_r  <= 1'b1;
                        fsm            <= FS_DRAIN_L2;
                    end
                end

                FS_DRAIN_L2: begin
                    if (drain_done) begin
                        infer_done_r <= 1'b1;
                        fsm          <= FS_DONE;
                    end
                end

                FS_DONE: begin
                    fsm <= FS_IDLE;
                end

                default: fsm <= FS_IDLE;
            endcase
        end
    end

    // Module 5: Live demo performance & 0-DSP48 verification interface
    demo_perf_iface #(
        .NUM_PE     (NUM_PE),
        .N_OUT      (N_OUT),
        .DSP48_USED (16'd0)
    ) u_demo (
        .clk                (clk),
        .rst                (rst),
        .infer_start        (infer_start_r),
        .infer_done         (infer_done_r),
        .busy               (busy),
        .eff_mode_4bit      (eff_mode_4bit),
        .live_mode_4bit     (live_mode_4bit),
        .weights_loaded     (weights_loaded),
        .img_loaded         (img_loaded),
        .fsm_state          ({4'd0, fsm}),
        .pred_class         (pred_class),
        .pred_logit         (pred_logit),
        .logits_flat        (logits_flat),
        .ctrl_start_pulse   (ctrl_start_pulse),
        .ctrl_demo_pulse    (ctrl_demo_pulse),
        .ctrl_soft_rst      (ctrl_soft_rst),
        .ctrl_override_en   (ctrl_override_en),
        .ctrl_override_4bit (ctrl_override_4bit),
        .ctrl_load_sel      (ctrl_load_sel),
        .ctrl_demo_img_idx  (ctrl_demo_img_idx),
        .mmio_wr_en         (mmio_wr_en),
        .mmio_wr_addr       (mmio_wr_addr),
        .mmio_wr_data       (mmio_wr_data),
        .s_axi_awaddr       (s_axi_awaddr),
        .s_axi_awvalid      (s_axi_awvalid),
        .s_axi_awready      (s_axi_awready),
        .s_axi_wdata        (s_axi_wdata),
        .s_axi_wstrb        (s_axi_wstrb),
        .s_axi_wvalid       (s_axi_wvalid),
        .s_axi_wready       (s_axi_wready),
        .s_axi_bresp        (s_axi_bresp),
        .s_axi_bvalid       (s_axi_bvalid),
        .s_axi_bready       (s_axi_bready),
        .s_axi_araddr       (s_axi_araddr),
        .s_axi_arvalid      (s_axi_arvalid),
        .s_axi_arready      (s_axi_arready),
        .s_axi_rdata        (s_axi_rdata),
        .s_axi_rresp        (s_axi_rresp),
        .s_axi_rvalid       (s_axi_rvalid),
        .s_axi_rready       (s_axi_rready),
        .cycles_last        (cycles_last_w),
        .cycles_8bit        (cycles_8bit_out),
        .cycles_4bit        (cycles_4bit_out),
        .frame_count        (frame_count_w),
        .led                (led)
    );

    assign done_pulse     = infer_done_r;
    assign pred_class_out = pred_class;
endmodule
