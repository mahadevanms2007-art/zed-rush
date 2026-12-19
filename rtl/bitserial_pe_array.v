// Module 2: MAC-Free Bit-Serial Processing Element Array
// Implements NUM_PE parallel Horner MSB-first shift-and-add PEs using ONLY
// LUTs, flip-flops, and integer adders. ZERO '*' operators and use_dsp="no".
`timescale 1ns/1ps

(* use_dsp = "no" *)
module bitserial_pe_array #(
    parameter NUM_PE      = 32,
    parameter W_BITS      = 8,
    parameter PART_BITS   = 20,   // max |sum| <= 784 * 128 = 100,352 (< 2^17)
    parameter ACC_BITS    = 28    // max |sum| <= 784 * 128 * 255 = 25,589,760 (< 2^25)
) (
    input  wire                        clk,
    input  wire                        rst,
    input  wire                        tile_clear,      // Clears partial & acc at start of tile
    input  wire                        elem_valid,      // High when act_bit & w_vec are valid
    input  wire                        act_bit,         // Current bit-plane activation bit
    input  wire [NUM_PE*W_BITS-1:0]    w_vec_flat,      // NUM_PE signed 8-bit weights
    input  wire                        plane_flush,     // Registered 1-cycle Horner shift-add step
    input  wire                        flush_is_first,  // 1 for MSB plane (plane 7)
    output wire [NUM_PE*ACC_BITS-1:0]  acc_vec_flat     // Signed ACC_BITS dot products
);
    genvar g;
    generate
        for (g = 0; g < NUM_PE; g = g + 1) begin : gen_pe
            wire signed [W_BITS-1:0]    w_i8;
            wire signed [PART_BITS-1:0] w_ext;
            wire signed [PART_BITS-1:0] add_term;
            wire signed [ACC_BITS-1:0]  partial_ext;
            wire signed [ACC_BITS-1:0]  acc_shifted;

            (* use_dsp = "no" *) reg signed [PART_BITS-1:0] partial_r;
            (* use_dsp = "no" *) reg signed [ACC_BITS-1:0]  acc_r;

            assign w_i8        = w_vec_flat[g*W_BITS +: W_BITS];
            assign w_ext       = {{(PART_BITS-W_BITS){w_i8[W_BITS-1]}}, w_i8};
            assign add_term    = act_bit ? w_ext : {PART_BITS{1'b0}};
            assign partial_ext = {{(ACC_BITS-PART_BITS){partial_r[PART_BITS-1]}}, partial_r};
            assign acc_shifted = flush_is_first ? {ACC_BITS{1'b0}} : (acc_r <<< 1);

            always @(posedge clk) begin
                if (rst || tile_clear) begin
                    partial_r <= {PART_BITS{1'b0}};
                    acc_r     <= {ACC_BITS{1'b0}};
                end else if (elem_valid) begin
                    partial_r <= partial_r + add_term;
                end else if (plane_flush) begin
                    acc_r     <= acc_shifted + partial_ext;
                    partial_r <= {PART_BITS{1'b0}};
                end
            end

            assign acc_vec_flat[g*ACC_BITS +: ACC_BITS] = acc_r;
        end
    endgenerate
endmodule
