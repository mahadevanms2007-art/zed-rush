// Benchmark Reference ONLY (NOT instantiated in PS 4 bitstream!):
// Standard 32-lane DSP48E1 MAC array for apples-to-apples LUT/FF/DSP48/Power
// comparison against rtl/bitserial_pe_array.v (Review 3 rubric).
`timescale 1ns/1ps

(* use_dsp = "yes" *)
module mac_dsp_ref_pe #(
    parameter NUM_PE   = 32,
    parameter A_BITS   = 8,
    parameter W_BITS   = 8,
    parameter ACC_BITS = 28
) (
    input  wire                        clk,
    input  wire                        rst,
    input  wire                        clear,
    input  wire                        valid,
    input  wire [A_BITS-1:0]           act_u8,
    input  wire [NUM_PE*W_BITS-1:0]    w_vec_flat,
    output wire [NUM_PE*ACC_BITS-1:0]  acc_vec_flat
);
    wire signed [A_BITS:0] act_s9 = {1'b0, act_u8};
    genvar g;
    generate
        for (g = 0; g < NUM_PE; g = g + 1) begin : gen_mac
            wire signed [W_BITS-1:0] w_i8 = w_vec_flat[g*W_BITS +: W_BITS];
            (* use_dsp = "yes" *) reg signed [ACC_BITS-1:0] acc_r;
            always @(posedge clk) begin
                if (rst || clear)
                    acc_r <= {ACC_BITS{1'b0}};
                else if (valid)
                    acc_r <= acc_r + (act_s9 * w_i8);
            end
            assign acc_vec_flat[g*ACC_BITS +: ACC_BITS] = acc_r;
        end
    endgenerate
endmodule
