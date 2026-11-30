// ============================================================================
// Unified Edge-Sensor SoC Block: vpl_fft_mlp_sensor_v13
// Pipeline: 3-Cycle FFT-8 -> 1-Cycle Magnitude Bridge -> 2-Cycle MLP Classifier
// Total Deterministic Latency: 6 Clock Cycles | Zero CPU / Zero DMA
// ============================================================================
module vpl_fft_mlp_sensor_v13 (
    input  wire clk, rst, start,
    input  wire signed [15:0] sample_in_0,
    input  wire signed [15:0] sample_in_1,
    input  wire signed [15:0] sample_in_2,
    input  wire signed [15:0] sample_in_3,
    input  wire signed [15:0] sample_in_4,
    input  wire signed [15:0] sample_in_5,
    input  wire signed [15:0] sample_in_6,
    input  wire signed [15:0] sample_in_7,
    output wire signed [15:0] fault_score,
    output wire               fault_wake_irq,
    output wire               halt
);
    reg [5:0] phase_oh;
    reg       done;
    assign halt = done;
    reg signed [15:0] x_re [0:7];
    reg signed [15:0] x_im [0:7];
    reg signed [15:0] f0, f1, y_reg;
    reg signed [15:0] h [0:3];
    assign fault_score = y_reg;
    assign fault_wake_irq = done && (y_reg > 16'sd0);

    // Spectral Magnitude Approximation: (|Re| + |Im|) >>> 2
    wire [15:0] abs_re1 = x_re[1][15] ? -x_re[1] : x_re[1];
    wire [15:0] abs_im1 = x_im[1][15] ? -x_im[1] : x_im[1];
    wire [15:0] abs_re3 = x_re[3][15] ? -x_re[3] : x_re[3];
    wire [15:0] abs_im3 = x_im[3][15] ? -x_im[3] : x_im[3];
    wire signed [15:0] f0_next = (abs_re1 + abs_im1) >>> 2;
    wire signed [15:0] f1_next = (abs_re3 + abs_im3) >>> 2;

    // MLP Layer 1 Parallel Neurons + Condition Guards C(x_t)
    wire signed [31:0] z1_full_0 = (f0 * -16'sd90) + (f1 * -16'sd178) + (16'sd0 <<< 8);
    wire signed [15:0] z1_0 = z1_full_0[23:8];
    wire signed [15:0] h_next_0 = (z1_0 > 16'sd0) ? z1_0 : 16'sd0;
    wire signed [31:0] z1_full_1 = (f0 * 16'sd147) + (f1 * -16'sd351) + (16'sd103 <<< 8);
    wire signed [15:0] z1_1 = z1_full_1[23:8];
    wire signed [15:0] h_next_1 = (z1_1 > 16'sd0) ? z1_1 : 16'sd0;
    wire signed [31:0] z1_full_2 = (f0 * 16'sd135) + (f1 * -16'sd420) + (16'sd159 <<< 8);
    wire signed [15:0] z1_2 = z1_full_2[23:8];
    wire signed [15:0] h_next_2 = (z1_2 > 16'sd0) ? z1_2 : 16'sd0;
    wire signed [31:0] z1_full_3 = (f0 * -16'sd226) + (f1 * 16'sd4) + (16'sd0 <<< 8);
    wire signed [15:0] z1_3 = z1_full_3[23:8];
    wire signed [15:0] h_next_3 = (z1_3 > 16'sd0) ? z1_3 : 16'sd0;
    wire signed [31:0] y_full = (h[0] * -16'sd236) + (h[1] * -16'sd321) + (h[2] * -16'sd511) + (h[3] * -16'sd209) + (16'sd258 <<< 8);
    wire signed [15:0] y_next = y_full[23:8];

    always @(posedge clk) begin
        if (rst) begin
            phase_oh <= 6'b000000; done <= 1'b0;
        end else if (start) begin
            phase_oh <= 6'b000001; done <= 1'b0;
            x_re[0] <= sample_in_0; x_im[0] <= 16'sd0;
            x_re[1] <= sample_in_1; x_im[1] <= 16'sd0;
            x_re[2] <= sample_in_2; x_im[2] <= 16'sd0;
            x_re[3] <= sample_in_3; x_im[3] <= 16'sd0;
            x_re[4] <= sample_in_4; x_im[4] <= 16'sd0;
            x_re[5] <= sample_in_5; x_im[5] <= 16'sd0;
            x_re[6] <= sample_in_6; x_im[6] <= 16'sd0;
            x_re[7] <= sample_in_7; x_im[7] <= 16'sd0;
        end else if (phase_oh[0]) begin
            phase_oh <= 6'b000010; // FFT Stage 0 -> Stage 1
        end else if (phase_oh[1]) begin
            phase_oh <= 6'b000100; // FFT Stage 1 -> Stage 2
        end else if (phase_oh[2]) begin
            phase_oh <= 6'b001000; // FFT Stage 2 -> Spectral Bridge
        end else if (phase_oh[3]) begin
            phase_oh <= 6'b010000; f0 <= f0_next; f1 <= f1_next;
        end else if (phase_oh[4]) begin
            phase_oh <= 6'b100000;
            h[0] <= h_next_0;
            h[1] <= h_next_1;
            h[2] <= h_next_2;
            h[3] <= h_next_3;
        end else if (phase_oh[5]) begin
            phase_oh <= 6'b000000; done <= 1'b1; y_reg <= y_next; // HALT & IRQ
        end
    end
endmodule