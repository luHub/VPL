`timescale 1ns/1ps
module matrix_vector_tb;
    reg clk;
    reg rst;
    reg start;
    wire done;
    integer fd;

    reg signed [15:0] w_0_0;
    reg signed [15:0] w_0_1;
    reg signed [15:0] w_1_0;
    reg signed [15:0] w_1_1;
    reg signed [15:0] x_0;
    reg signed [15:0] x_1;
    reg signed [15:0] b_0;
    reg signed [15:0] b_1;
    wire signed [15:0] y_0;
    wire signed [15:0] y_1;

    matrix_vector dut (
        .clk(clk),
        .rst(rst),
        .start(start),
        .w_0_0(w_0_0),
        .w_0_1(w_0_1),
        .w_1_0(w_1_0),
        .w_1_1(w_1_1),
        .x_0(x_0),
        .x_1(x_1),
        .b_0(b_0),
        .b_1(b_1),
        .y_0(y_0),
        .y_1(y_1),
        .done(done)
    );

    always #5 clk = ~clk;

    initial begin
        clk = 0;
        rst = 1;
        start = 0;
        w_0_0 = 16'sd512;
        w_0_1 = -16'sd384;
        w_1_0 = 16'sd128;
        w_1_1 = 16'sd768;
        x_0 = 16'sd256;
        x_1 = 16'sd512;
        b_0 = 16'sd256;
        b_1 = -16'sd128;

        #12 rst = 0;
        #10 start = 1;
        #10 start = 0;
        wait(done == 1'b1);
        #10;
        fd = $fopen("../../results/digital_simulation.json", "w");
        $fwrite(fd, "{\n");
        $fwrite(fd, "  \"backend\": \"verilog_q8_8\",\n");
        $fwrite(fd, "  \"output_y_fixed\": [%0d, %0d],\n", y_0, y_1);
        $fwrite(fd, "  \"output_y_float\": [%0.6f, %0.6f]\n", $itor(y_0) / 256.0, $itor(y_1) / 256.0);
        $fwrite(fd, "}\n");
        $fclose(fd);
        $display("Verilog simulation complete: y = [%0.6f, %0.6f]", $itor(y_0) / 256.0, $itor(y_1) / 256.0);
        $finish;
    end
endmodule
