// Module 3: Dynamic Bit-Precision Controller (4-bit fast vs 8-bit high-accuracy)
// Synchronizes ZedBoard slide switch SW0, allows AXI4-Lite software override,
// and latches the active precision at inference start so mid-frame toggles are safe.
`timescale 1ns/1ps

module precision_ctrl (
    input  wire       clk,
    input  wire       rst,
    input  wire       sw_mode_4bit,     // Raw board slide switch SW0 (0=8b, 1=4b)
    input  wire       override_en,      // AXI4-Lite CTRL[2]
    input  wire       override_4bit,    // AXI4-Lite CTRL[3]
    input  wire       latch_pulse,      // Pulse when an inference starts
    output wire       live_mode_4bit,   // Unlatched synchronized mode for display
    output reg        eff_mode_4bit,    // Latched mode used for the active inference
    output wire [2:0] start_plane,      // MSB-first start bit index (always 7)
    output wire [2:0] end_plane,        // 4 for 4-bit mode, 0 for 8-bit mode
    output wire [3:0] num_planes,       // 4 or 8 bit-planes
    output wire [2:0] shift_align       // Left-shift to align 4-bit dot product to 8-bit scale
);
    // 2-FF synchronizer for external switch input
    reg [1:0] sw_sync;
    always @(posedge clk) begin
        if (rst)
            sw_sync <= 2'b00;
        else
            sw_sync <= {sw_sync[0], sw_mode_4bit};
    end

    assign live_mode_4bit = override_en ? override_4bit : sw_sync[1];

    always @(posedge clk) begin
        if (rst)
            eff_mode_4bit <= 1'b0;
        else if (latch_pulse)
            eff_mode_4bit <= live_mode_4bit;
    end

    assign start_plane = 3'd7;
    assign end_plane   = eff_mode_4bit ? 3'd4 : 3'd0;
    assign num_planes  = eff_mode_4bit ? 4'd4 : 4'd8;
    assign shift_align = eff_mode_4bit ? 3'd4 : 3'd0;
endmodule
