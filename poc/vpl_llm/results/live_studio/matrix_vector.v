// Auto-generated from hardware_ir.json (VPL Phase 2 Digital Backend)
module matrix_vector (
    input  wire clk,
    input  wire rst,
    input  wire start,
    input  wire signed [15:0] w_0_0,
    input  wire signed [15:0] w_0_1,
    input  wire signed [15:0] w_1_0,
    input  wire signed [15:0] w_1_1,
    input  wire signed [15:0] x_0,
    input  wire signed [15:0] x_1,
    input  wire signed [15:0] b_0,
    input  wire signed [15:0] b_1,
    output reg  signed [15:0] y_0,
    output reg  signed [15:0] y_1,
    output reg  done
);
    localparam [1:0] S_IDLE    = 2'b00;
    localparam [1:0] S_COMPUTE = 2'b01;
    localparam [1:0] S_HALT    = 2'b10;

    reg [1:0] state;
    reg signed [31:0] acc_0;
    reg signed [31:0] acc_1;

    always @(posedge clk or posedge rst) begin
        if (rst) begin
            state <= S_IDLE;
            done  <= 1'b0;
            y_0 <= 16'sd0;
            y_1 <= 16'sd0;
        end else begin
            case (state)
                S_IDLE: begin
                    done <= 1'b0;
                    if (start)
                        state <= S_COMPUTE;
                end
                S_COMPUTE: begin
                    acc_0 = ((w_0_0 * x_0) + (w_0_1 * x_1)) + ({{8{b_0[15]}}, b_0, 8'd0});
                    y_0 <= acc_0[23:8];
                    acc_1 = ((w_1_0 * x_0) + (w_1_1 * x_1)) + ({{8{b_1[15]}}, b_1, 8'd0});
                    y_1 <= acc_1[23:8];
                    state <= S_HALT;
                end
                S_HALT: begin
                    done <= 1'b1;
                end
                default: state <= S_IDLE;
            endcase
        end
    end
endmodule
