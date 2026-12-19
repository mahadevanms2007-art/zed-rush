// Module 1: Bit-Plane Serializer and Weight/Activation BRAM Controller (MSB-first)
// Stores:
//   - Weight BRAM: 1632 rows x 32 int8 weights (256b/row), pre-init & runtime-writable
//   - Bias BRAM/ROM: 74 x 24-bit signed, pre-init & runtime-writable
//   - Input Activation BRAM: 784 x 8-bit uint8 (AXI-Stream / MMIO writable)
//   - Built-in Demo ROM: 16 x 784 x 8-bit uint8 MNIST test digits (for standalone demo)
//   - Hidden Activation BRAM: 64 x 8-bit uint8 (written by Module 4, read in Layer 2)
`timescale 1ns/1ps

module bitplane_bram_ctrl #(
    parameter NUM_PE            = 32,
    parameter N_IN              = 784,
    parameter N_HID             = 64,
    parameter N_W_ROWS          = 1632,   // 784*2 + 64
    parameter N_BIASES          = 74,     // 64 + 10
    parameter N_DEMO            = 16,
    parameter MASK_WEIGHTS_4BIT = 0,
    parameter INIT_MEM          = 1,
    parameter WEIGHTS_HEX       = "golden/weights_rows.hex",
    parameter BIASES_HEX        = "golden/biases.hex",
    parameter DEMO_HEX          = "golden/demo_images.hex"
) (
    input  wire                     clk,
    input  wire                     rst,

    // Runtime loading via AXI4-Stream (8-bit bytes)
    input  wire [7:0]               s_axis_tdata,
    input  wire                     s_axis_tvalid,
    output wire                     s_axis_tready,
    input  wire                     s_axis_tlast,
    input  wire [1:0]               load_sel,        // 0=img(784B), 1=weights(52224B), 2=bias(296B)
    input  wire                     busy,

    // Optional MMIO byte loader fallback
    input  wire                     mmio_wr_en,
    input  wire [15:0]              mmio_wr_addr,
    input  wire [7:0]               mmio_wr_data,

    // Hidden layer write port (from Module 4)
    input  wire                     hid_we,
    input  wire [5:0]               hid_wr_addr,
    input  wire [7:0]               hid_wr_data,

    // Bias read port (for Module 4, 1-cycle sync latency)
    input  wire [6:0]               bias_rd_addr,
    output reg  signed [23:0]       bias_rd_data,

    // Control from top-level sequencer & precision controller
    input  wire                     tile_start,
    input  wire                     tile_layer2,     // 0=Layer1(784), 1=Layer2(64)
    input  wire                     tile_idx,        // 0 or 1 for Layer1
    input  wire                     use_demo_src,    // 1=read from demo_rom[demo_img_idx]
    input  wire [3:0]               demo_img_idx,
    input  wire                     eff_mode_4bit,
    input  wire [2:0]               start_plane,
    input  wire [2:0]               end_plane,

    // Synchronized streaming outputs to Module 2 (bitserial_pe_array)
    output reg                      pe_tile_clear,
    output wire                     pe_elem_valid,
    output wire                     act_bit,
    output wire [NUM_PE*8-1:0]      w_vec_flat,
    output reg                      pe_plane_flush,
    output reg                      flush_is_first,
    output reg                      pe_tile_done,

    // Status
    output reg                      weights_loaded,
    output reg                      img_loaded
);
    localparam DEMO_DEPTH = N_DEMO * N_IN; // 12,544 bytes

    // Memories
    (* ram_style = "block" *) reg [NUM_PE*8-1:0] w_mem      [0:N_W_ROWS-1];
    (* ram_style = "block" *) reg [7:0]          act_in_mem [0:N_IN-1];
    (* ram_style = "block" *) reg [7:0]          demo_rom   [0:DEMO_DEPTH-1];
    (* ram_style = "distributed" *) reg [7:0]    act_hid_mem[0:N_HID-1];
    (* ram_style = "distributed" *) reg signed [23:0] bias_mem [0:N_BIASES-1];

    integer init_i;
    initial begin
        if (INIT_MEM) begin
            $readmemh(WEIGHTS_HEX, w_mem);
            $readmemh(BIASES_HEX,  bias_mem);
            $readmemh(DEMO_HEX,    demo_rom);
        end else begin
            for (init_i = 0; init_i < N_W_ROWS; init_i = init_i + 1)
                w_mem[init_i] = {NUM_PE*8{1'b0}};
            for (init_i = 0; init_i < N_BIASES; init_i = init_i + 1)
                bias_mem[init_i] = 24'sd0;
            for (init_i = 0; init_i < DEMO_DEPTH; init_i = init_i + 1)
                demo_rom[init_i] = 8'd0;
        end
        for (init_i = 0; init_i < N_IN; init_i = init_i + 1)
            act_in_mem[init_i] = 8'd0;
        for (init_i = 0; init_i < N_HID; init_i = init_i + 1)
            act_hid_mem[init_i] = 8'd0;
    end

    // AXI4-Stream load backpressure: only accept writes while inference is idle
    assign s_axis_tready = !busy;

    reg [15:0] load_byte_cnt;
    reg [10:0] load_w_row;
    reg [4:0]  load_w_lane;
    reg [1:0]  load_b_byte;
    reg [6:0]  load_b_idx;
    reg [1:0]  prev_load_sel;

    wire stream_fire = s_axis_tvalid && s_axis_tready;
    wire do_wr       = stream_fire || (mmio_wr_en && !busy);
    wire [7:0] wr_d  = stream_fire ? s_axis_tdata : mmio_wr_data;

    // Select write coordinates (stream auto-increment vs MMIO explicit address)
    wire [10:0] w_wr_row  = stream_fire ? load_w_row  : mmio_wr_addr[15:5];
    wire [4:0]  w_wr_lane = stream_fire ? load_w_lane : mmio_wr_addr[4:0];
    wire [9:0]  i_wr_addr = stream_fire ? load_byte_cnt[9:0] : mmio_wr_addr[9:0];
    wire [6:0]  b_wr_idx  = stream_fire ? load_b_idx  : mmio_wr_addr[8:2];
    wire [1:0]  b_wr_byte = stream_fire ? load_b_byte : mmio_wr_addr[1:0];

    integer lk;
    always @(posedge clk) begin
        if (rst) begin
            load_byte_cnt  <= 16'd0;
            load_w_row     <= 11'd0;
            load_w_lane    <= 5'd0;
            load_b_byte    <= 2'd0;
            load_b_idx     <= 7'd0;
            prev_load_sel  <= 2'd0;
            weights_loaded <= (INIT_MEM != 0);
            img_loaded     <= 1'b0;
        end else begin
            prev_load_sel <= load_sel;
            if (load_sel != prev_load_sel) begin
                load_byte_cnt <= 16'd0;
                load_w_row    <= 11'd0;
                load_w_lane   <= 5'd0;
                load_b_byte   <= 2'd0;
                load_b_idx    <= 7'd0;
            end

            if (do_wr) begin
                case (load_sel)
                    2'd0: begin
                        if (i_wr_addr < N_IN)
                            act_in_mem[i_wr_addr] <= wr_d;
                        if (stream_fire) begin
                            if (s_axis_tlast || load_byte_cnt == N_IN - 1) begin
                                load_byte_cnt <= 16'd0;
                                img_loaded    <= 1'b1;
                            end else begin
                                load_byte_cnt <= load_byte_cnt + 16'd1;
                            end
                        end else if (i_wr_addr == N_IN - 1) begin
                            img_loaded <= 1'b1;
                        end
                    end

                    2'd1: begin
                        if (w_wr_row < N_W_ROWS) begin
                            for (lk = 0; lk < NUM_PE; lk = lk + 1) begin
                                if (w_wr_lane == lk[4:0])
                                    w_mem[w_wr_row][lk*8 +: 8] <= wr_d;
                            end
                        end
                        if (stream_fire) begin
                            if (s_axis_tlast || (load_w_row == N_W_ROWS - 1 && {27'd0, load_w_lane} == NUM_PE - 1)) begin
                                load_w_row     <= 11'd0;
                                load_w_lane    <= 5'd0;
                                weights_loaded <= 1'b1;
                            end else if ({27'd0, load_w_lane} == NUM_PE - 1) begin
                                load_w_lane <= 5'd0;
                                load_w_row  <= load_w_row + 11'd1;
                            end else begin
                                load_w_lane <= load_w_lane + 5'd1;
                            end
                        end
                    end

                    2'd2: begin
                        if (b_wr_idx < N_BIASES) begin
                            if (b_wr_byte == 2'd0)      bias_mem[b_wr_idx][7:0]   <= wr_d;
                            else if (b_wr_byte == 2'd1) bias_mem[b_wr_idx][15:8]  <= wr_d;
                            else if (b_wr_byte == 2'd2) bias_mem[b_wr_idx][23:16] <= wr_d;
                        end
                        if (stream_fire) begin
                            if (s_axis_tlast || (load_b_idx == N_BIASES - 1 && load_b_byte == 2'd3)) begin
                                load_b_idx  <= 7'd0;
                                load_b_byte <= 2'd0;
                            end else if (load_b_byte == 2'd3) begin
                                load_b_byte <= 2'd0;
                                load_b_idx  <= load_b_idx + 7'd1;
                            end else begin
                                load_b_byte <= load_b_byte + 2'd1;
                            end
                        end
                    end

                    default: ;
                endcase
            end
        end
    end

    // Hidden layer write port
    always @(posedge clk) begin
        if (hid_we)
            act_hid_mem[hid_wr_addr] <= hid_wr_data;
    end

    // Synchronous bias read port
    always @(posedge clk) begin
        if (rst)
            bias_rd_data <= 24'sd0;
        else
            bias_rd_data <= bias_mem[bias_rd_addr];
    end

    // -------------------------------------------------------------------------
    // MSB-First Bit-Plane Serializer FSM (1-cycle synchronous BRAM read latency)
    // -------------------------------------------------------------------------
    localparam ST_IDLE  = 2'd0;
    localparam ST_RUN   = 2'd1;
    localparam ST_FLUSH = 2'd2;
    localparam ST_NEXT  = 2'd3;

    reg [1:0]  st;
    reg [9:0]  n_elems_r;
    reg [10:0] w_base_r;
    reg        layer2_r;
    reg        use_demo_r;
    reg [3:0]  demo_idx_r;
    reg [2:0]  cur_plane;
    reg [9:0]  cur_elem;
    reg [2:0]  start_plane_r;
    reg [2:0]  end_plane_r;

    // Metadata aligned with 1-cycle BRAM read outputs
    reg        meta_valid;
    reg [2:0]  meta_plane_idx;
    reg        meta_layer2;
    reg        meta_use_demo;

    // Synchronous BRAM read data registers
    reg [NUM_PE*8-1:0] w_rd_data;
    reg [7:0]          act_in_rd_data;
    reg [7:0]          demo_rd_data;
    reg [7:0]          act_hid_rd_data;

    // Compute read addresses without '*' (demo_idx * 784 = demo_idx * (512 + 256 + 16))
    wire [13:0] demo_base = ({10'd0, demo_img_idx} << 9)
                          + ({10'd0, demo_img_idx} << 8)
                          + ({10'd0, demo_img_idx} << 4);
    wire [13:0] demo_rd_addr = demo_base + {4'd0, cur_elem};
    wire [10:0] w_rd_addr    = w_base_r + {1'b0, cur_elem};

    // Next-tile base row without '*'
    wire [10:0] tile_w_base = tile_layer2 ? 11'd1568 : (tile_idx ? 11'd784 : 11'd0);
    wire [9:0]  tile_n_elem = tile_layer2 ? 10'd64   : 10'd784;

    always @(posedge clk) begin
        if (rst) begin
            st              <= ST_IDLE;
            n_elems_r       <= 10'd0;
            w_base_r        <= 11'd0;
            layer2_r        <= 1'b0;
            use_demo_r      <= 1'b0;
            demo_idx_r      <= 4'd0;
            cur_plane       <= 3'd7;
            cur_elem        <= 10'd0;
            start_plane_r   <= 3'd7;
            end_plane_r     <= 3'd0;
            meta_valid      <= 1'b0;
            meta_plane_idx  <= 3'd7;
            meta_layer2     <= 1'b0;
            meta_use_demo   <= 1'b0;
            pe_tile_clear   <= 1'b0;
            pe_plane_flush  <= 1'b0;
            flush_is_first  <= 1'b0;
            pe_tile_done    <= 1'b0;
            w_rd_data       <= {NUM_PE*8{1'b0}};
            act_in_rd_data  <= 8'd0;
            demo_rd_data    <= 8'd0;
            act_hid_rd_data <= 8'd0;
        end else begin
            // Default 1-cycle pulses
            pe_tile_clear  <= 1'b0;
            pe_plane_flush <= 1'b0;
            pe_tile_done   <= 1'b0;

            case (st)
                ST_IDLE: begin
                    meta_valid <= 1'b0;
                    if (tile_start) begin
                        n_elems_r     <= tile_n_elem;
                        w_base_r      <= tile_w_base;
                        layer2_r      <= tile_layer2;
                        use_demo_r    <= use_demo_src;
                        demo_idx_r    <= demo_img_idx;
                        start_plane_r <= start_plane;
                        end_plane_r   <= end_plane;
                        cur_plane     <= start_plane;
                        cur_elem      <= 10'd0;
                        pe_tile_clear <= 1'b1;
                        st            <= ST_RUN;
                    end
                end

                ST_RUN: begin
                    // Issue synchronous reads for (cur_plane, cur_elem)
                    w_rd_data       <= w_mem[w_rd_addr];
                    act_in_rd_data  <= act_in_mem[cur_elem];
                    demo_rd_data    <= demo_rom[(({10'd0, demo_idx_r} << 9) + ({10'd0, demo_idx_r} << 8) + ({10'd0, demo_idx_r} << 4)) + {4'd0, cur_elem}];
                    act_hid_rd_data <= act_hid_mem[cur_elem[5:0]];

                    meta_valid      <= 1'b1;
                    meta_plane_idx  <= cur_plane;
                    meta_layer2     <= layer2_r;
                    meta_use_demo   <= use_demo_r;

                    if (cur_elem == n_elems_r - 10'd1) begin
                        cur_elem <= 10'd0;
                        st       <= ST_FLUSH;
                    end else begin
                        cur_elem <= cur_elem + 10'd1;
                    end
                end

                ST_FLUSH: begin
                    // Last element data arrives from BRAM on this cycle (meta_valid == 1)
                    // Schedule Horner shift-add pulse for the next cycle
                    meta_valid     <= 1'b0;
                    pe_plane_flush <= 1'b1;
                    flush_is_first <= (cur_plane == start_plane_r);
                    st             <= ST_NEXT;
                end

                ST_NEXT: begin
                    // PE array performs acc <= (first ? 0 : acc<<<1) + partial on this cycle
                    if (cur_plane == end_plane_r) begin
                        pe_tile_done <= 1'b1;
                        st           <= ST_IDLE;
                    end else begin
                        cur_plane <= cur_plane - 3'd1;
                        cur_elem  <= 10'd0;
                        st        <= ST_RUN;
                    end
                end
            endcase
        end
    end

    // Suppress unused signal warnings for demo_rd_addr wire kept for readability
    wire _unused_demo_addr = ^demo_rd_addr;

    wire [7:0] active_byte = meta_layer2 ? act_hid_rd_data
                                         : (meta_use_demo ? demo_rd_data : act_in_rd_data);

    assign pe_elem_valid = meta_valid;
    assign act_bit       = active_byte[meta_plane_idx];

    // Weight vector mux: optionally mask lower 4 bits in 4-bit mode (true W4A4, zero math)
    genvar gw;
    generate
        for (gw = 0; gw < NUM_PE; gw = gw + 1) begin : gen_wmask
            wire [7:0] wb = w_rd_data[gw*8 +: 8];
            if (MASK_WEIGHTS_4BIT != 0) begin : gen_mask_on
                assign w_vec_flat[gw*8 +: 8] = eff_mode_4bit ? {wb[7:4], 4'b0000} : wb;
            end else begin : gen_mask_off
                assign w_vec_flat[gw*8 +: 8] = wb;
            end
        end
    endgenerate
endmodule
