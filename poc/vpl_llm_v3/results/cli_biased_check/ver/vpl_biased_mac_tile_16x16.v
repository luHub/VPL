`timescale 1ns / 1ps
module vpl_biased_mac_tile_16x16 (
    input  wire clk,
    input  wire rst,
    input  wire start,
    input  wire signed [255:0] x_flat,
    input  wire signed [255:0] b_flat,
    input  wire signed [4095:0] w_flat,
    output reg  done,
    output reg  signed [255:0] y_flat
);
    integer r;
    integer c;
    reg signed [15:0] x_vec [0:15];
    reg signed [15:0] b_vec [0:15];
    reg signed [15:0] w_mat [0:255];
    reg signed [39:0] acc;
    reg signed [39:0] prod;
    reg signed [39:0] shifted;

    always @(posedge clk) begin
        if (rst) begin
            done   <= 1'b0;
            y_flat <= 256'd0;
        end else if (start) begin
            for (c = 0; c < 16; c = c + 1) begin
                x_vec[c] = x_flat[c*16 +: 16];
                b_vec[c] = b_flat[c*16 +: 16];
            end
            for (r = 0; r < 256; r = r + 1) begin
                w_mat[r] = w_flat[r*16 +: 16];
            end
            for (r = 0; r < 16; r = r + 1) begin
                acc = {{12{b_vec[r][15]}}, b_vec[r], 12'd0};
                for (c = 0; c < 16; c = c + 1) begin
                    prod = w_mat[r*16 + c] * x_vec[c];
                    acc  = acc + prod;
                end
                shifted = acc >>> 12;
                if (shifted > 40'sd32767)
                    y_flat[r*16 +: 16] <= 16'sd32767;
                else if (shifted < -40'sd32768)
                    y_flat[r*16 +: 16] <= -16'sd32768;
                else
                    y_flat[r*16 +: 16] <= shifted[15:0];
            end
            done <= 1'b1;
        end else begin
            done <= 1'b0;
        end
    end
endmodule
