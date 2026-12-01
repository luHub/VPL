// ============================================================================
// Auto-generated Classical Q8.8 Verilog by VPL v13 Compiler: vpl_qft4_v13
// Emulates the exact same 4D Complex Unitary Evolution in 4 Clock Cycles
// ============================================================================
module vpl_qft4_v13 (
    input  wire clk, rst, start,
    input  wire signed [15:0] in_re_0, in_im_0,
    input  wire signed [15:0] in_re_1, in_im_1,
    input  wire signed [15:0] in_re_2, in_im_2,
    input  wire signed [15:0] in_re_3, in_im_3,
    output wire signed [15:0] out_re_0, out_im_0,
    output wire signed [15:0] out_re_1, out_im_1,
    output wire signed [15:0] out_re_2, out_im_2,
    output wire signed [15:0] out_re_3, out_im_3,
    output wire halt
);
    reg [3:0] c_t;
    reg       done;
    assign halt = done;
    reg signed [15:0] psi_re [0:3];
    reg signed [15:0] psi_im [0:3];
    assign out_re_0 = psi_re[0]; assign out_im_0 = psi_im[0];
    assign out_re_1 = psi_re[1]; assign out_im_1 = psi_im[1];
    assign out_re_2 = psi_re[2]; assign out_im_2 = psi_im[2];
    assign out_re_3 = psi_re[3]; assign out_im_3 = psi_im[3];

    localparam signed [15:0] INV_SQRT2 = 16'sd181; // 1/sqrt(2) in Q8.8

    // Tick 0: H (x) I (Pairs (0,2) and (1,3))
    wire signed [15:0] t0_re0 = ((psi_re[0] + psi_re[2]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t0_im0 = ((psi_im[0] + psi_im[2]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t0_re2 = ((psi_re[0] - psi_re[2]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t0_im2 = ((psi_im[0] - psi_im[2]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t0_re1 = ((psi_re[1] + psi_re[3]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t0_im1 = ((psi_im[1] + psi_im[3]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t0_re3 = ((psi_re[1] - psi_re[3]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t0_im3 = ((psi_im[1] - psi_im[3]) * INV_SQRT2) >>> 8;

    // Tick 1: Controlled-Phase +j on |11> (0 DSPs: swap real/imag and negate)
    wire signed [15:0] t1_re3 = -psi_im[3];
    wire signed [15:0] t1_im3 =  psi_re[3];

    // Tick 2: I (x) H (Pairs (0,1) and (2,3))
    wire signed [15:0] t2_re0 = ((psi_re[0] + psi_re[1]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t2_im0 = ((psi_im[0] + psi_im[1]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t2_re1 = ((psi_re[0] - psi_re[1]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t2_im1 = ((psi_im[0] - psi_im[1]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t2_re2 = ((psi_re[2] + psi_re[3]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t2_im2 = ((psi_im[2] + psi_im[3]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t2_re3 = ((psi_re[2] - psi_re[3]) * INV_SQRT2) >>> 8;
    wire signed [15:0] t2_im3 = ((psi_im[2] - psi_im[3]) * INV_SQRT2) >>> 8;

    always @(posedge clk) begin
        if (rst) begin
            c_t <= 4'b0000; done <= 1'b0;
        end else if (start) begin
            c_t <= 4'b0001; done <= 1'b0;
            psi_re[0] <= in_re_0; psi_im[0] <= in_im_0;
            psi_re[1] <= in_re_1; psi_im[1] <= in_im_1;
            psi_re[2] <= in_re_2; psi_im[2] <= in_im_2;
            psi_re[3] <= in_re_3; psi_im[3] <= in_im_3;
        end else if (c_t == 4'b0001) begin
            c_t <= 4'b0010;
            psi_re[0] <= t0_re0; psi_im[0] <= t0_im0;
            psi_re[1] <= t0_re1; psi_im[1] <= t0_im1;
            psi_re[2] <= t0_re2; psi_im[2] <= t0_im2;
            psi_re[3] <= t0_re3; psi_im[3] <= t0_im3;
        end else if (c_t == 4'b0010) begin
            c_t <= 4'b0100;
            psi_re[3] <= t1_re3; psi_im[3] <= t1_im3;
        end else if (c_t == 4'b0100) begin
            c_t <= 4'b1000;
            psi_re[0] <= t2_re0; psi_im[0] <= t2_im0;
            psi_re[1] <= t2_re1; psi_im[1] <= t2_im1;
            psi_re[2] <= t2_re2; psi_im[2] <= t2_im2;
            psi_re[3] <= t2_re3; psi_im[3] <= t2_im3;
        end else if (c_t == 4'b1000) begin
            c_t <= 4'b0000; done <= 1'b1; // Tick 3: SWAP(1, 2) + HALT
            psi_re[1] <= psi_re[2]; psi_im[1] <= psi_im[2];
            psi_re[2] <= psi_re[1]; psi_im[2] <= psi_im[1];
        end
    end
endmodule