`timescale 1ns / 1ps
// VPL-LLM v3 — Synthesizable UART-to-VPL 16x16 Biased MAC Co-Processor
// Location: poc/vpl_llm_v3/hardware/fpga_uart_top.v
//
// Serial Protocol (8N1):
//   Command 0x01 + 512 bytes (256 x int16 LE): Load W_tile (16x16 Q7.8) -> replies 0xAA (ACK)
//   Command 0x02 + 32 bytes x_tile + 32 bytes b_tile -> computes y = Wx + b -> streams 32 bytes y_tile

module vpl_uart_rx #(
    parameter integer CLKS_PER_BIT = 868  // 100 MHz / 115200 baud = 868
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       rx,
    output reg        rx_valid,
    output reg  [7:0] rx_byte
);
    localparam [1:0] S_IDLE  = 2'd0,
                     S_START = 2'd1,
                     S_DATA  = 2'd2,
                     S_STOP  = 2'd3;

    reg [1:0]  state;
    reg [15:0] clk_cnt;
    reg [2:0]  bit_idx;
    reg [7:0]  shreg;

    always @(posedge clk) begin
        if (rst) begin
            state    <= S_IDLE;
            clk_cnt  <= 16'd0;
            bit_idx  <= 3'd0;
            shreg    <= 8'd0;
            rx_valid <= 1'b0;
            rx_byte  <= 8'd0;
        end else begin
            rx_valid <= 1'b0;
            case (state)
                S_IDLE: begin
                    clk_cnt <= 16'd0;
                    bit_idx <= 3'd0;
                    if (rx == 1'b0)
                        state <= S_START;
                end
                S_START: begin
                    if (clk_cnt == (CLKS_PER_BIT - 1) / 2) begin
                        if (rx == 1'b0) begin
                            clk_cnt <= 16'd0;
                            state   <= S_DATA;
                        end else begin
                            state <= S_IDLE;
                        end
                    end else begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end
                end
                S_DATA: begin
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end else begin
                        clk_cnt        <= 16'd0;
                        shreg[bit_idx] <= rx;
                        if (bit_idx < 3'd7) begin
                            bit_idx <= bit_idx + 3'd1;
                        end else begin
                            bit_idx <= 3'd0;
                            state   <= S_STOP;
                        end
                    end
                end
                S_STOP: begin
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end else begin
                        clk_cnt  <= 16'd0;
                        rx_byte  <= shreg;
                        rx_valid <= 1'b1;
                        state    <= S_IDLE;
                    end
                end
            endcase
        end
    end
endmodule

module vpl_uart_tx #(
    parameter integer CLKS_PER_BIT = 868
) (
    input  wire       clk,
    input  wire       rst,
    input  wire       tx_start,
    input  wire [7:0] tx_byte,
    output reg        tx,
    output reg        tx_busy
);
    localparam [1:0] S_IDLE  = 2'd0,
                     S_START = 2'd1,
                     S_DATA  = 2'd2,
                     S_STOP  = 2'd3;

    reg [1:0]  state;
    reg [15:0] clk_cnt;
    reg [2:0]  bit_idx;
    reg [7:0]  shreg;

    always @(posedge clk) begin
        if (rst) begin
            state   <= S_IDLE;
            clk_cnt <= 16'd0;
            bit_idx <= 3'd0;
            shreg   <= 8'd0;
            tx      <= 1'b1;
            tx_busy <= 1'b0;
        end else begin
            case (state)
                S_IDLE: begin
                    tx      <= 1'b1;
                    clk_cnt <= 16'd0;
                    bit_idx <= 3'd0;
                    if (tx_start) begin
                        shreg   <= tx_byte;
                        tx_busy <= 1'b1;
                        state   <= S_START;
                    end else begin
                        tx_busy <= 1'b0;
                    end
                end
                S_START: begin
                    tx <= 1'b0;
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end else begin
                        clk_cnt <= 16'd0;
                        state   <= S_DATA;
                    end
                end
                S_DATA: begin
                    tx <= shreg[bit_idx];
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end else begin
                        clk_cnt <= 16'd0;
                        if (bit_idx < 3'd7) begin
                            bit_idx <= bit_idx + 3'd1;
                        end else begin
                            bit_idx <= 3'd0;
                            state   <= S_STOP;
                        end
                    end
                end
                S_STOP: begin
                    tx <= 1'b1;
                    if (clk_cnt < CLKS_PER_BIT - 1) begin
                        clk_cnt <= clk_cnt + 16'd1;
                    end else begin
                        clk_cnt <= 16'd0;
                        tx_busy <= 1'b0;
                        state   <= S_IDLE;
                    end
                end
            endcase
        end
    end
endmodule

module fpga_uart_top #(
    parameter integer CLKS_PER_BIT = 868
) (
    input  wire clk,
    input  wire rst,
    input  wire uart_rx,
    output wire uart_tx
);
    localparam [2:0] FSM_CMD      = 3'd0,
                     FSM_LOAD_W   = 3'd1,
                     FSM_LOAD_XB  = 3'd2,
                     FSM_EXEC     = 3'd3,
                     FSM_SEND_ACK = 3'd4,
                     FSM_SEND_Y   = 3'd5;

    wire       rx_valid;
    wire [7:0] rx_byte;
    reg        tx_start;
    reg  [7:0] tx_byte;
    wire       tx_busy;

    reg [2:0]  fsm_state;
    reg [9:0]  byte_cnt;

    reg signed [4095:0] w_flat;
    reg signed [255:0]  x_flat;
    reg signed [255:0]  b_flat;
    reg                 mac_start;
    wire                mac_done;
    wire signed [255:0] y_flat;
    reg  signed [255:0] y_latched;

    vpl_uart_rx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_rx (
        .clk(clk), .rst(rst), .rx(uart_rx),
        .rx_valid(rx_valid), .rx_byte(rx_byte)
    );

    vpl_uart_tx #(.CLKS_PER_BIT(CLKS_PER_BIT)) u_tx (
        .clk(clk), .rst(rst), .tx_start(tx_start),
        .tx_byte(tx_byte), .tx(uart_tx), .tx_busy(tx_busy)
    );

    vpl_biased_mac_tile_16x16 u_mac (
        .clk(clk), .rst(rst), .start(mac_start),
        .x_flat(x_flat), .b_flat(b_flat), .w_flat(w_flat),
        .done(mac_done), .y_flat(y_flat)
    );

    always @(posedge clk) begin
        if (rst) begin
            fsm_state <= FSM_CMD;
            byte_cnt  <= 10'd0;
            w_flat    <= 4096'd0;
            x_flat    <= 256'd0;
            b_flat    <= 256'd0;
            y_latched <= 256'd0;
            mac_start <= 1'b0;
            tx_start  <= 1'b0;
            tx_byte   <= 8'd0;
        end else begin
            mac_start <= 1'b0;
            tx_start  <= 1'b0;

            case (fsm_state)
                FSM_CMD: begin
                    byte_cnt <= 10'd0;
                    if (rx_valid) begin
                        if (rx_byte == 8'h01)
                            fsm_state <= FSM_LOAD_W;
                        else if (rx_byte == 8'h02)
                            fsm_state <= FSM_LOAD_XB;
                    end
                end

                FSM_LOAD_W: begin
                    if (rx_valid) begin
                        w_flat[byte_cnt * 8 +: 8] <= rx_byte;
                        if (byte_cnt == 10'd511) begin
                            byte_cnt  <= 10'd0;
                            fsm_state <= FSM_SEND_ACK;
                        end else begin
                            byte_cnt <= byte_cnt + 10'd1;
                        end
                    end
                end

                FSM_SEND_ACK: begin
                    if (!tx_busy && !tx_start) begin
                        tx_byte   <= 8'hAA;
                        tx_start  <= 1'b1;
                        fsm_state <= FSM_CMD;
                    end
                end

                FSM_LOAD_XB: begin
                    if (rx_valid) begin
                        if (byte_cnt < 10'd32)
                            x_flat[byte_cnt * 8 +: 8] <= rx_byte;
                        else
                            b_flat[(byte_cnt - 10'd32) * 8 +: 8] <= rx_byte;

                        if (byte_cnt == 10'd63) begin
                            byte_cnt  <= 10'd0;
                            mac_start <= 1'b1;
                            fsm_state <= FSM_EXEC;
                        end else begin
                            byte_cnt <= byte_cnt + 10'd1;
                        end
                    end
                end

                FSM_EXEC: begin
                    if (mac_done) begin
                        y_latched <= y_flat;
                        byte_cnt  <= 10'd0;
                        fsm_state <= FSM_SEND_Y;
                    end
                end

                FSM_SEND_Y: begin
                    if (!tx_busy && !tx_start) begin
                        tx_byte  <= y_latched[byte_cnt * 8 +: 8];
                        tx_start <= 1'b1;
                        if (byte_cnt == 10'd31) begin
                            byte_cnt  <= 10'd0;
                            fsm_state <= FSM_CMD;
                        end else begin
                            byte_cnt <= byte_cnt + 10'd1;
                        end
                    end
                end
            endcase
        end
    end
endmodule
