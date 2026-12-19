// Self-checking unit testbench for Module 2: bitserial_pe_array
// Verifies Horner MSB-first shift-and-add dot products against exact signed math
// across random vectors in both 8-bit (P=8) and 4-bit (P=4) modes, including extremes.
`timescale 1ns/1ps

module tb_pe_array;
    localparam NUM_PE   = 32;
    localparam ACC_BITS = 28;

    reg                       clk = 0;
    reg                       rst = 1;
    reg                       tile_clear = 0;
    reg                       elem_valid = 0;
    reg                       act_bit = 0;
    reg  [NUM_PE*8-1:0]       w_vec_flat = 0;
    reg                       plane_flush = 0;
    reg                       flush_is_first = 0;
    wire [NUM_PE*ACC_BITS-1:0] acc_vec_flat;

    always #5 clk = ~clk;

    bitserial_pe_array #(
        .NUM_PE   (NUM_PE),
        .W_BITS   (8),
        .PART_BITS(20),
        .ACC_BITS (ACC_BITS)
    ) dut (
        .clk           (clk),
        .rst           (rst),
        .tile_clear    (tile_clear),
        .elem_valid    (elem_valid),
        .act_bit       (act_bit),
        .w_vec_flat    (w_vec_flat),
        .plane_flush   (plane_flush),
        .flush_is_first(flush_is_first),
        .acc_vec_flat  (acc_vec_flat)
    );

    integer pass_cnt = 0;
    integer fail_cnt = 0;

    reg [7:0]        acts [0:63];
    reg signed [7:0] wgts [0:63][0:NUM_PE-1];
    reg signed [31:0] exp_acc [0:NUM_PE-1];

    task run_dot(input integer n_elems, input integer mode_4b, input integer seed_tag);
        integer i, j, p, end_p;
        reg signed [ACC_BITS-1:0] got;
        begin
            end_p = mode_4b ? 4 : 0;
            for (j = 0; j < NUM_PE; j = j + 1)
                exp_acc[j] = 0;

            for (i = 0; i < n_elems; i = i + 1) begin
                for (j = 0; j < NUM_PE; j = j + 1) begin
                    if (mode_4b)
                        exp_acc[j] = exp_acc[j] + $signed({1'b0, acts[i][7:4]}) * wgts[i][j];
                    else
                        exp_acc[j] = exp_acc[j] + $signed({1'b0, acts[i]}) * wgts[i][j];
                end
            end

            @(negedge clk);
            tile_clear = 1;
            @(negedge clk);
            tile_clear = 0;

            for (p = 7; p >= end_p; p = p - 1) begin
                for (i = 0; i < n_elems; i = i + 1) begin
                    @(negedge clk);
                    elem_valid = 1;
                    act_bit    = acts[i][p];
                    for (j = 0; j < NUM_PE; j = j + 1)
                        w_vec_flat[j*8 +: 8] = wgts[i][j];
                end
                @(negedge clk);
                elem_valid     = 0;
                plane_flush    = 1;
                flush_is_first = (p == 7);
                @(negedge clk);
                plane_flush    = 0;
            end
            @(posedge clk);
            #1;
            for (j = 0; j < NUM_PE; j = j + 1) begin
                got = $signed(acc_vec_flat[j*ACC_BITS +: ACC_BITS]);
                if (got !== exp_acc[j][ACC_BITS-1:0]) begin
                    $display("FAIL tag=%0d mode4=%0d lane=%0d got=%0d exp=%0d", seed_tag, mode_4b, j, got, exp_acc[j]);
                    fail_cnt = fail_cnt + 1;
                end else begin
                    pass_cnt = pass_cnt + 1;
                end
            end
        end
    endtask

    integer i, j, t;
    integer rng_seed;
    initial begin
        rng_seed = 32'h12345678;
        repeat (3) @(negedge clk);
        rst = 0;

        // Test 1: worst-case signed extremes (-128 * 255 and +127 * 255)
        for (i = 0; i < 64; i = i + 1) begin
            acts[i] = 8'd255;
            for (j = 0; j < NUM_PE; j = j + 1)
                wgts[i][j] = (j[0]) ? -8'sd128 : 8'sd127;
        end
        run_dot(64, 0, 1);
        run_dot(64, 1, 2);

        // Test 2: pseudo-random stress tests in 8-bit and 4-bit modes
        for (t = 0; t < 10; t = t + 1) begin
            for (i = 0; i < 64; i = i + 1) begin
                acts[i] = $random(rng_seed);
                for (j = 0; j < NUM_PE; j = j + 1)
                    wgts[i][j] = $random(rng_seed);
            end
            run_dot(64, t & 1, 10 + t);
        end

        $display("tb_pe_array: PASS=%0d FAIL=%0d", pass_cnt, fail_cnt);
        if (fail_cnt != 0) $fatal(1, "tb_pe_array FAILED");
        $finish;
    end
endmodule
