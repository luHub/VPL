"""
VPL-LLM v3 — Python UART Host Driver & Bit-Accurate iverilog Serial Framing Verifier
Location: poc/vpl_llm_v3/hardware/fpga_uart_driver.py

Provides:
  1. VPLUartFpgaDriver: pyserial host class to load Q7.8 weights (0x01) and execute
     16x16 biased VPL tiles (0x02) over USB-UART (/dev/ttyUSB0) on physical FPGAs.
  2. verify_uart_framing_in_iverilog(): Generates a bit-accurate 8N1 serial testbench
     (CLKS_PER_BIT=4) and verifies end-to-end UART execution on Qwen2.5-0.5B-Instruct.
"""

import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from poc.vpl_llm_v3.hardware.tiled_biased_lowering import generate_biased_verilog_rtl

def pack_q7_8_array(arr: np.ndarray) -> bytes:
    """Convert float array to little-endian signed 16-bit Q7.8 bytes (scale = 256)."""
    flat = np.asarray(arr, dtype=np.float32).ravel()
    q_vals = np.clip(np.round(flat * 256.0), -32768, 32767).astype("<i2")
    return q_vals.tobytes()

def unpack_q7_8_array(raw: bytes) -> np.ndarray:
    """Convert little-endian signed 16-bit Q7.8 bytes back to float32."""
    q_vals = np.frombuffer(raw, dtype="<i2")
    return q_vals.astype(np.float32) / 256.0

class VPLUartFpgaDriver:
    """Host driver for communicating with fpga_uart_top.v over pyserial."""

    def __init__(self, port: str = "/dev/ttyUSB0", baudrate: int = 115200, timeout: float = 2.0) -> None:
        import serial
        self.ser = serial.Serial(port=port, baudrate=baudrate, timeout=timeout)

    def load_tile_weights(self, W_tile: np.ndarray) -> None:
        """Send CMD 0x01 + 512 bytes of Q7.8 weights and wait for 0xAA ACK."""
        assert W_tile.shape == (16, 16), f"Expected (16, 16) tile, got {W_tile.shape}"
        payload = b"\x01" + pack_q7_8_array(W_tile)
        self.ser.write(payload)
        ack = self.ser.read(1)
        if ack != b"\xaa":
            raise RuntimeError(f"FPGA UART ACK failed: expected 0xAA, got {ack!r}")

    def execute_tile(self, x_tile: np.ndarray, b_tile: np.ndarray) -> np.ndarray:
        """Send CMD 0x02 + 32B x_tile + 32B b_tile and read 32B Q7.8 y_tile."""
        assert x_tile.shape == (16,) and b_tile.shape == (16,)
        payload = b"\x02" + pack_q7_8_array(x_tile) + pack_q7_8_array(b_tile)
        self.ser.write(payload)
        resp = self.ser.read(32)
        if len(resp) != 32:
            raise RuntimeError(f"FPGA UART short read: expected 32 bytes, got {len(resp)}")
        return unpack_q7_8_array(resp)

    def close(self) -> None:
        self.ser.close()

def verify_uart_framing_in_iverilog(
    W_tile: np.ndarray,
    x_tile: np.ndarray,
    b_tile: np.ndarray,
    work_dir: Path | None = None,
) -> Dict[str, Any]:
    """
    Simulate bit-by-bit 8N1 UART transmission into fpga_uart_top.v (CLKS_PER_BIT=4)
    using iverilog/vvp and decode the UART TX output bitstream back in Python.
    """
    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        raise RuntimeError("iverilog and vvp must be installed on PATH.")

    work_dir = (work_dir or Path("poc/vpl_llm_v3/results/uart_sim")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    mac_v = work_dir / "vpl_biased_mac_tile_16x16.v"
    uart_v = Path(__file__).resolve().parent / "fpga_uart_top.v"
    tb_v = work_dir / "fpga_uart_top_tb.v"
    vvp_out = work_dir / "uart_sim.vvp"
    rx_hex_out = work_dir / "uart_rx_captured.txt"

    mac_v.write_text(generate_biased_verilog_rtl(16), encoding="utf-8")

    # Build full TX byte sequence: CMD 0x01 + W (512B) + CMD 0x02 + x (32B) + b (32B) = 578 bytes
    tx_stream = b"\x01" + pack_q7_8_array(W_tile) + b"\x02" + pack_q7_8_array(x_tile) + pack_q7_8_array(b_tile)

    tb_lines = [
        "`timescale 1ns / 1ps",
        "module fpga_uart_top_tb;",
        "    localparam integer CLKS_PER_BIT = 4;",
        "    localparam integer BIT_PERIOD   = CLKS_PER_BIT * 10;",
        "    reg clk;",
        "    reg rst;",
        "    reg uart_rx;",
        "    wire uart_tx;",
        "    integer fd;",
        "    integer i;",
        "    reg [7:0] rx_cap;",
        "",
        "    fpga_uart_top #(.CLKS_PER_BIT(CLKS_PER_BIT)) dut (",
        "        .clk(clk), .rst(rst), .uart_rx(uart_rx), .uart_tx(uart_tx)",
        "    );",
        "",
        "    always #5 clk = ~clk;",
        "",
        "    task send_uart_byte;",
        "        input [7:0] data;",
        "        integer b;",
        "        begin",
        "            uart_rx = 1'b0; #(BIT_PERIOD);",
        "            for (b = 0; b < 8; b = b + 1) begin",
        "                uart_rx = data[b]; #(BIT_PERIOD);",
        "            end",
        "            uart_rx = 1'b1; #(BIT_PERIOD);",
        "        end",
        "    endtask",
        "",
        "    // Background UART RX monitor capturing ACK (0xAA) + 32 output bytes",
        "    initial begin",
        f'        fd = $fopen("{rx_hex_out.name}", "w");',
        "        @(negedge rst);",
        "        for (i = 0; i < 33; i = i + 1) begin",
        "            @(negedge uart_tx);",
        "            #(BIT_PERIOD + BIT_PERIOD / 2);",
        "            rx_cap[0] = uart_tx; #(BIT_PERIOD);",
        "            rx_cap[1] = uart_tx; #(BIT_PERIOD);",
        "            rx_cap[2] = uart_tx; #(BIT_PERIOD);",
        "            rx_cap[3] = uart_tx; #(BIT_PERIOD);",
        "            rx_cap[4] = uart_tx; #(BIT_PERIOD);",
        "            rx_cap[5] = uart_tx; #(BIT_PERIOD);",
        "            rx_cap[6] = uart_tx; #(BIT_PERIOD);",
        "            rx_cap[7] = uart_tx; #(BIT_PERIOD / 2);",
        '            $fwrite(fd, "%02x\\n", rx_cap);',
        "        end",
        "        $fclose(fd);",
        "        #100 $finish;",
        "    end",
        "",
        "    initial begin",
        "        clk = 0; rst = 1; uart_rx = 1'b1;",
        "        #40 rst = 0;",
        "        #40;",
    ]

    for byte_val in tx_stream:
        tb_lines.append(f"        send_uart_byte(8'h{byte_val:02x});")

    tb_lines.extend(
        [
            "    end",
            "endmodule",
        ]
    )
    tb_v.write_text("\n".join(tb_lines) + "\n", encoding="utf-8")

    subprocess.run(
        ["iverilog", "-o", vvp_out.name, mac_v.name, str(uart_v), tb_v.name],
        cwd=str(work_dir),
        check=True,
    )
    subprocess.run(
        ["vvp", vvp_out.name],
        cwd=str(work_dir),
        check=True,
    )

    hex_lines = [ln.strip() for ln in rx_hex_out.read_text(encoding="utf-8").splitlines() if ln.strip()]
    captured_bytes = bytes(int(h, 16) for h in hex_lines)
    ack_byte = captured_bytes[0]
    y_uart = unpack_q7_8_array(captured_bytes[1:33])

    return {
        "ack_byte": f"0x{ack_byte:02X}",
        "tx_bytes_sent": len(tx_stream),
        "rx_bytes_received": len(captured_bytes),
        "y_uart": y_uart,
    }

if __name__ == "__main__":
    from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import load_checkpoint_to_vpl_v3

    t0 = time.perf_counter()
    bundle = load_checkpoint_to_vpl_v3("Qwen/Qwen2.5-0.5B-Instruct", max_layers=1)
    q_op = bundle["layers"][0]["q_proj"]
    W_16 = q_op["W"][:16, :16]
    b_16 = q_op["b"][:16]

    rng = np.random.default_rng(77)
    x_16 = rng.normal(0.0, 0.25, size=(16,)).astype(np.float32)
    y_vem = W_16 @ x_16 + b_16

    res = verify_uart_framing_in_iverilog(W_16, x_16, b_16)
    max_err = float(np.max(np.abs(res["y_uart"] - y_vem)))

    print(
        f"[FPGA UART Serial Verification] ACK={res['ack_byte']} | "
        f"TX={res['tx_bytes_sent']}B -> RX={res['rx_bytes_received']}B | "
        f"MaxErr vs VEM={max_err:.2e} ({time.perf_counter() - t0:.2f}s)"
    )
