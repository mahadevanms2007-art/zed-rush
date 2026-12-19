// Module 5: Live Demo Precision vs. Latency & 0-DSP48 Verification Interface
// Houses exact PL cycle counters (last, 8-bit, 4-bit, frames), AXI4-Lite slave
// registers (0x00..0x3C per docs/architecture.md), and ZedBoard LED[7:0] driver.
`timescale 1ns/1ps

module demo_perf_iface #(
    parameter NUM_PE     = 32,
    parameter N_OUT      = 10,
    parameter DSP48_USED = 16'd0    // Stamped from synthesis report verification (0 for PS 4!)
) (
    input  wire                  clk,
    input  wire                  rst,

    // Runtime events from core
    input  wire                  infer_start,
    input  wire                  infer_done,
    input  wire                  busy,
    input  wire                  eff_mode_4bit,
    input  wire                  live_mode_4bit,
    input  wire                  weights_loaded,
    input  wire                  img_loaded,
    input  wire [7:0]            fsm_state,
    input  wire [3:0]            pred_class,
    input  wire signed [15:0]    pred_logit,
    input  wire [N_OUT*16-1:0]   logits_flat,

    // Decoded control outputs to core / Module 1 / Module 3
    output reg                   ctrl_start_pulse,
    output reg                   ctrl_demo_pulse,
    output reg                   ctrl_soft_rst,
    output reg                   ctrl_override_en,
    output reg                   ctrl_override_4bit,
    output reg  [1:0]            ctrl_load_sel,
    output reg  [3:0]            ctrl_demo_img_idx,
    output reg                   mmio_wr_en,
    output reg  [15:0]           mmio_wr_addr,
    output reg  [7:0]            mmio_wr_data,

    // AXI4-Lite Slave interface (32-bit data, 8-bit byte address)
    input  wire [7:0]            s_axi_awaddr,
    input  wire                  s_axi_awvalid,
    output reg                   s_axi_awready,
    input  wire [31:0]           s_axi_wdata,
    input  wire [3:0]            s_axi_wstrb,
    input  wire                  s_axi_wvalid,
    output reg                   s_axi_wready,
    output reg  [1:0]            s_axi_bresp,
    output reg                   s_axi_bvalid,
    input  wire                  s_axi_bready,
    input  wire [7:0]            s_axi_araddr,
    input  wire                  s_axi_arvalid,
    output reg                   s_axi_arready,
    output reg  [31:0]           s_axi_rdata,
    output reg  [1:0]            s_axi_rresp,
    output reg                   s_axi_rvalid,
    input  wire                  s_axi_rready,

    // Observable telemetry outputs + ZedBoard LEDs
    output reg  [31:0]           cycles_last,
    output reg  [31:0]           cycles_8bit,
    output reg  [31:0]           cycles_4bit,
    output reg  [31:0]           frame_count,
    output wire [7:0]            led
);
    // Performance & result latches
    reg [31:0]        cycle_live;
    reg               done_sticky;
    reg               latched_4bit;
    reg [3:0]         pred_class_r;
    reg signed [15:0] pred_logit_r;
    reg [25:0]        hb_cnt;
    reg [15:0]        bram_addr_r;

    always @(posedge clk) begin
        if (rst) begin
            cycle_live   <= 32'd0;
            cycles_last  <= 32'd0;
            cycles_8bit  <= 32'd0;
            cycles_4bit  <= 32'd0;
            frame_count  <= 32'd0;
            done_sticky  <= 1'b0;
            latched_4bit <= 1'b0;
            pred_class_r <= 4'd0;
            pred_logit_r <= 16'sd0;
            hb_cnt       <= 26'd0;
        end else begin
            hb_cnt <= hb_cnt + 26'd1;

            if (infer_start) begin
                cycle_live  <= 32'd1;
                done_sticky <= 1'b0;
            end else if (busy) begin
                cycle_live  <= cycle_live + 32'd1;
            end

            if (infer_done) begin
                cycles_last  <= cycle_live + 32'd1;
                if (eff_mode_4bit)
                    cycles_4bit <= cycle_live + 32'd1;
                else
                    cycles_8bit <= cycle_live + 32'd1;
                frame_count  <= frame_count + 32'd1;
                done_sticky  <= 1'b1;
                latched_4bit <= eff_mode_4bit;
                pred_class_r <= pred_class;
                pred_logit_r <= pred_logit;
            end
        end
    end

    // AXI4-Lite Write channel
    reg [7:0] awaddr_lat;
    reg       aw_got, w_got;
    reg [31:0] wdata_lat;

    wire wr_commit = (aw_got || s_axi_awvalid) && (w_got || s_axi_wvalid) && !s_axi_bvalid;
    wire [7:0] eff_awaddr = aw_got ? awaddr_lat : s_axi_awaddr;
    wire [31:0] eff_wdata = w_got  ? wdata_lat  : s_axi_wdata;
    wire _unused_wstrb = ^s_axi_wstrb;

    always @(posedge clk) begin
        if (rst) begin
            s_axi_awready      <= 1'b1;
            s_axi_wready       <= 1'b1;
            s_axi_bvalid       <= 1'b0;
            s_axi_bresp        <= 2'b00;
            aw_got             <= 1'b0;
            w_got              <= 1'b0;
            awaddr_lat         <= 8'd0;
            wdata_lat          <= 32'd0;
            ctrl_start_pulse   <= 1'b0;
            ctrl_demo_pulse    <= 1'b0;
            ctrl_soft_rst      <= 1'b0;
            ctrl_override_en   <= 1'b0;
            ctrl_override_4bit <= 1'b0;
            ctrl_load_sel      <= 2'd0;
            ctrl_demo_img_idx  <= 4'd0;
            bram_addr_r        <= 16'd0;
            mmio_wr_en         <= 1'b0;
            mmio_wr_addr       <= 16'd0;
            mmio_wr_data       <= 8'd0;
        end else begin
            // Default 1-cycle pulses
            ctrl_start_pulse <= 1'b0;
            ctrl_demo_pulse  <= 1'b0;
            ctrl_soft_rst    <= 1'b0;
            mmio_wr_en       <= 1'b0;

            if (s_axi_awvalid && s_axi_awready) begin
                awaddr_lat    <= s_axi_awaddr;
                aw_got        <= 1'b1;
                s_axi_awready <= 1'b0;
            end
            if (s_axi_wvalid && s_axi_wready) begin
                wdata_lat    <= s_axi_wdata;
                w_got        <= 1'b1;
                s_axi_wready <= 1'b0;
            end

            if (wr_commit) begin
                s_axi_bvalid <= 1'b1;
                s_axi_bresp  <= 2'b00;
                aw_got       <= 1'b0;
                w_got        <= 1'b0;

                case (eff_awaddr[7:2])
                    6'h00: begin // 0x00 CTRL
                        ctrl_start_pulse   <= eff_wdata[0];
                        ctrl_soft_rst      <= eff_wdata[1];
                        ctrl_override_en   <= eff_wdata[2];
                        ctrl_override_4bit <= eff_wdata[3];
                        ctrl_load_sel      <= eff_wdata[5:4];
                        ctrl_demo_img_idx  <= eff_wdata[11:8];
                    end
                    6'h0D: begin // 0x34 BRAM_ADDR
                        bram_addr_r <= eff_wdata[15:0];
                    end
                    6'h0E: begin // 0x38 BRAM_DATA (auto-increment)
                        mmio_wr_en   <= 1'b1;
                        mmio_wr_addr <= bram_addr_r;
                        mmio_wr_data <= eff_wdata[7:0];
                        bram_addr_r  <= bram_addr_r + 16'd1;
                    end
                    6'h0F: begin // 0x3C DEMO_CTRL
                        ctrl_demo_pulse <= eff_wdata[0];
                    end
                    default: ;
                endcase
            end else if (s_axi_bvalid && s_axi_bready) begin
                s_axi_bvalid  <= 1'b0;
                s_axi_awready <= 1'b1;
                s_axi_wready  <= 1'b1;
            end
        end
    end

    // AXI4-Lite Read channel
    wire zero_dsp_ok = (DSP48_USED == 16'd0);

    always @(posedge clk) begin
        if (rst) begin
            s_axi_arready <= 1'b1;
            s_axi_rvalid  <= 1'b0;
            s_axi_rresp   <= 2'b00;
            s_axi_rdata   <= 32'd0;
        end else begin
            if (s_axi_arvalid && s_axi_arready) begin
                s_axi_arready <= 1'b0;
                s_axi_rvalid  <= 1'b1;
                s_axi_rresp   <= 2'b00;
                case (s_axi_araddr[7:2])
                    6'h00: s_axi_rdata <= {20'd0, ctrl_demo_img_idx, 2'd0, ctrl_load_sel, ctrl_override_4bit, ctrl_override_en, 2'b00};
                    6'h01: s_axi_rdata <= {16'd0, fsm_state, 2'd0, zero_dsp_ok, img_loaded, weights_loaded, live_mode_4bit, done_sticky, busy};
                    6'h02: s_axi_rdata <= {pred_logit_r, 11'd0, latched_4bit, pred_class_r};
                    6'h03: s_axi_rdata <= cycles_last;
                    6'h04: s_axi_rdata <= cycles_8bit;
                    6'h05: s_axi_rdata <= cycles_4bit;
                    6'h06: s_axi_rdata <= frame_count;
                    6'h07: s_axi_rdata <= {DSP48_USED, NUM_PE[7:0], 8'h44};
                    6'h08: s_axi_rdata <= {logits_flat[31:16],   logits_flat[15:0]};
                    6'h09: s_axi_rdata <= {logits_flat[63:48],   logits_flat[47:32]};
                    6'h0A: s_axi_rdata <= {logits_flat[95:80],   logits_flat[79:64]};
                    6'h0B: s_axi_rdata <= {logits_flat[127:112], logits_flat[111:96]};
                    6'h0C: s_axi_rdata <= {logits_flat[159:144], logits_flat[143:128]};
                    6'h0D: s_axi_rdata <= {16'd0, bram_addr_r};
                    default: s_axi_rdata <= 32'h0000_0000;
                endcase
            end else if (s_axi_rvalid && s_axi_rready) begin
                s_axi_rvalid  <= 1'b0;
                s_axi_arready <= 1'b1;
            end
        end
    end

    // ZedBoard LED status:
    //   LD[3:0] = predicted digit (0..9)
    //   LD[4]   = active mode (1=4-bit fast, 0=8-bit)
    //   LD[5]   = busy
    //   LD[6]   = result valid (done_sticky)
    //   LD[7]   = 0-DSP48 heartbeat (~1.5 Hz at 100 MHz)
    assign led = {zero_dsp_ok & hb_cnt[25], done_sticky, busy, live_mode_4bit, pred_class_r};
endmodule
