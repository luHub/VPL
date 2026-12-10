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
    reg busy;
    reg [4:0] row_idx;
    reg signed [255:0] w_shift;
    integer c;
    reg signed [15:0] x_cur;
    reg signed [15:0] b_cur;
    reg signed [15:0] w_cur;
    reg signed [39:0] acc;
    reg signed [39:0] prod;
    reg signed [39:0] shifted;

    always @(posedge clk) begin
        if (rst) begin
            busy    <= 1'b0;
            done    <= 1'b0;
            row_idx <= 5'd0;
            w_shift <= 256'd0;
            y_flat  <= 256'd0;
        end else begin
            done <= 1'b0;
            if (start && !busy) begin
                busy    <= 1'b1;
                row_idx <= 5'd0;
                w_shift <= w_flat[255:0];
            end else if (busy) begin
                b_cur = b_flat[row_idx * 16 +: 16];
                acc   = {{16{b_cur[15]}}, b_cur, 8'd0};
                for (c = 0; c < 16; c = c + 1) begin
                    x_cur = x_flat[c * 16 +: 16];
                    w_cur = w_shift[c * 16 +: 16];
                    prod  = w_cur * x_cur;
                    acc   = acc + prod;
                end
                shifted = acc >>> 8;
                if (shifted > 40'sd32767)
                    y_flat[row_idx * 16 +: 16] <= 16'sd32767;
                else if (shifted < -40'sd32768)
                    y_flat[row_idx * 16 +: 16] <= -16'sd32768;
                else
                    y_flat[row_idx * 16 +: 16] <= shifted[15:0];

                if (row_idx == 5'd15) begin
                    busy    <= 1'b0;
                    done    <= 1'b1;
                    row_idx <= 5'd0;
                end else begin
                    row_idx <= row_idx + 5'd1;
                    w_shift <= w_flat[((row_idx + 5'd1) * 16 * 16) +: 256];
                end
            end
        end
    end
endmodule
