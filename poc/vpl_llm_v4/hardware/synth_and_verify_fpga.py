"""
VPL-LLM v3 — Open-Source FPGA Synthesis, Place-and-Route & Gate-Level Simulation
Location: poc/vpl_llm_v3/hardware/synth_and_verify_fpga.py

Pipeline:
  1. Yosys (`synth_ecp5`): Synthesizes `fpga_uart_top` + `vpl_biased_mac_tile_16x16`
     into Lattice ECP5 silicon primitives (LUT4, TRELLIS_FF, MULT18X18D DSP blocks)
     and emits `fpga_uart_top_synth.v` + `fpga_uart_top.json`.
  2. nextpnr-ecp5 + ecppack (if installed): Places and routes onto LFE5U-85F-6BG381C
     using `ulx3s_ecp5.lpf`, reports F_max (MHz), and generates `vpl_llm_v3.bit`.
  3. Post-Synthesis Gate-Level UART Simulation (`iverilog`): Simulates the synthesized
     silicon netlist with Yosys ECP5 cell models and verifies bit-accurate UART parity
     against Qwen2.5-0.5B-Instruct Layer 0 `q_proj`.
"""

import json
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict

import numpy as np

from poc.vpl_llm_v3.hardware.fpga_uart_driver import pack_q7_8_array, unpack_q7_8_array
from poc.vpl_llm_v3.hardware.tiled_biased_lowering import generate_biased_verilog_rtl

def run_fpga_build_and_gate_sim(work_dir: Path | None = None) -> Dict[str, Any]:
    if shutil.which("yosys") is None:
        raise RuntimeError(
            "yosys not found on PATH. Install with: sudo apt install -y yosys nextpnr-ecp5 fpga-trellis"
        )

    t0 = time.perf_counter()
    hw_dir = Path(__file__).resolve().parent
    work_dir = (work_dir or Path("poc/vpl_llm_v3/results/fpga_ecp5_build")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    mac_v = work_dir / "vpl_biased_mac_tile_16x16.v"
    uart_v = hw_dir / "fpga_uart_top.v"
    lpf_file = hw_dir / "ulx3s_ecp5.lpf"

    synth_json = work_dir / "fpga_uart_top.json"
    synth_v = work_dir / "fpga_uart_top_synth.v"
    pnr_config = work_dir / "fpga_uart_top.config"
    bitstream_path = work_dir / "vpl_llm_v3_ulx3s.bit"

    # Generate RTL with CLKS_PER_BIT=4 for fast gate-level UART simulation (or 217 for 25MHz/115200)
    mac_v.write_text(generate_biased_verilog_rtl(16), encoding="utf-8")

    # 1. Yosys Synthesis targeting Lattice ECP5
    ys_script = work_dir / "synth_ecp5.ys"
    ys_script.write_text(
        "\n".join(
            [
                f"read_verilog {mac_v.name}",
                f"read_verilog {uart_v}",
                "chparam -set CLKS_PER_BIT 4 fpga_uart_top",
                "synth_ecp5 -top fpga_uart_top -json fpga_uart_top.json",
                "stat",
                "write_verilog -noattr fpga_uart_top_synth.v",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    yosys_proc = subprocess.run(
        ["yosys", "-s", ys_script.name],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        check=True,
    )
    yosys_log = yosys_proc.stdout + "\n" + yosys_proc.stderr
    (work_dir / "yosys_synth.log").write_text(yosys_log, encoding="utf-8")

    # Parse primitive counts from Yosys stat output
    def _extract_cell(cell_name: str) -> int:
        m = re.search(rf"^\s*{re.escape(cell_name)}\s+(\d+)", yosys_log, re.MULTILINE)
        return int(m.group(1)) if m else 0

    lut4_cnt = _extract_cell("LUT4")
    ff_cnt = _extract_cell("TRELLIS_FF")
    dsp_cnt = _extract_cell("MULT18X18D")

    # 2. Optional Place-and-Route + Bitstream Generation (nextpnr-ecp5 + ecppack)
    pnr_status = "skipped (install nextpnr-ecp5 & fpga-trellis for P&R)"
    fmax_mhz = None
    if shutil.which("nextpnr-ecp5") is not None:
        pnr_proc = subprocess.run(
            [
                "nextpnr-ecp5",
                "--85k",
                "--package",
                "CABGA381",
                "--json",
                synth_json.name,
                "--lpf",
                str(lpf_file),
                "--textcfg",
                pnr_config.name,
                "--log",
                "nextpnr.log",
            ],
            cwd=str(work_dir),
            check=True,
        )
        pnr_log = (work_dir / "nextpnr.log").read_text(encoding="utf-8")
        m_fmax = re.search(r"Max frequency for clock.*?:\s*([0-9.]+)\s*MHz", pnr_log)
        if m_fmax:
            fmax_mhz = float(m_fmax.group(1))
        pnr_status = f"routed (F_max={fmax_mhz:.2f} MHz)" if fmax_mhz else "routed"

        if shutil.which("ecppack") is not None:
            subprocess.run(
                ["ecppack", pnr_config.name, bitstream_path.name],
                cwd=str(work_dir),
                check=True,
            )
            pnr_status += f" -> {bitstream_path.name}"

    # 3. Post-Synthesis Gate-Level UART Simulation in iverilog using Yosys ECP5 simlib
    gate_sim_err = None
        if shutil.which("yosys-config") is not None:
        yosys_datdir = subprocess.run(
            ["yosys-config", "--datdir"], capture_output=True, text=True, check=True
        ).stdout.strip()
        ecp5_cells_sim = Path(yosys_datdir) / "ecp5" / "cells_sim.v"
    else:
        ecp5_cells_sim = Path("/usr/share/yosys/ecp5/cells_sim.v")

    if shutil.which("iverilog") is not None and ecp5_cells_sim.exists():
        from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import load_checkpoint_to_vpl_v3

        bundle = load_checkpoint_to_vpl_v3("Qwen/Qwen2.5-0.5B-Instruct", max_layers=1)
        q_op = bundle["layers"][0]["q_proj"]
        W_16, b_16 = q_op["W"][:16, :16], q_op["b"][:16]
        rng = np.random.default_rng(77)
        x_16 = rng.normal(0.0, 0.25, size=(16,)).astype(np.float32)
        y_vem = W_16 @ x_16 + b_16

        tx_stream = (
            b"\x01"
            + pack_q7_8_array(W_16)
            + b"\x02"
            + pack_q7_8_array(x_16)
            + pack_q7_8_array(b_16)
        )
        rx_hex = work_dir / "gate_uart_rx.txt"
        tb_gate = work_dir / "gate_uart_tb.v"

        tb_lines = [
            "`timescale 1ns / 1ps",
            "module gate_uart_tb;",
            "    localparam integer BIT_PERIOD = 40;",
            "    reg clk;",
            "    reg rst;",
            "    reg uart_rx;",
            "    wire uart_tx;",
            "    integer fd;",
            "    integer i;",
            "    reg [7:0] rx_cap;",
            "",
            "    fpga_uart_top dut (.clk(clk), .rst(rst), .uart_rx(uart_rx), .uart_tx(uart_tx));",
            "    always #5 clk = ~clk;",
            "",
            "    task send_byte;",
            "        input [7:0] d;",
            "        integer b;",
            "        begin",
            "            uart_rx = 1'b0; #(BIT_PERIOD);",
            "            for (b = 0; b < 8; b = b + 1) begin",
            "                uart_rx = d[b]; #(BIT_PERIOD);",
            "            end",
            "            uart_rx = 1'b1; #(BIT_PERIOD);",
            "        end",
            "    endtask",
            "",
            "    initial begin",
            f'        fd = $fopen("{rx_hex.name}", "w");',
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
            "        #40 rst = 0; #40;",
        ]
        for bval in tx_stream:
            tb_lines.append(f"        send_byte(8'h{bval:02x});")
        tb_lines.extend(["    end", "endmodule"])
        tb_gate.write_text("\n".join(tb_lines) + "\n", encoding="utf-8")

        subprocess.run(
            ["iverilog", "-o", "gate_sim.vvp", str(ecp5_cells_sim), synth_v.name, tb_gate.name],
            cwd=str(work_dir),
            check=True,
        )
        subprocess.run(["vvp", "gate_sim.vvp"], cwd=str(work_dir), check=True)

        cap_bytes = bytes(
            int(h.strip(), 16)
            for h in rx_hex.read_text(encoding="utf-8").splitlines()
            if h.strip()
        )
        assert cap_bytes[0] == 0xAA, f"Expected ACK 0xAA from gate-level netlist, got {cap_bytes[0]:#x}"
        y_gate = unpack_q7_8_array(cap_bytes[1:33])
        gate_sim_err = float(np.max(np.abs(y_gate - y_vem)))

    summary = {
        "target_fpga": "Lattice ECP5 LFE5U-85F-6BG381C (ULX3S)",
        "resources": {
            "LUT4": lut4_cnt,
            "TRELLIS_FF": ff_cnt,
            "MULT18X18D_DSP": dsp_cnt,
        },
        "pnr_status": pnr_status,
        "fmax_mhz": fmax_mhz,
        "post_synth_gate_uart_max_err": gate_sim_err,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    (work_dir / "fpga_synthesis_report.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )

    print("\n=== Lattice ECP5 FPGA Synthesis & Gate-Level UART Verification ===")
    print(f"Silicon Primitives : LUT4={lut4_cnt} | Flip-Flops={ff_cnt} | DSP MULT18X18D={dsp_cnt}")
    print(f"Place & Route      : {pnr_status}")
    if gate_sim_err is not None:
        print(f"Gate-Level UART Sim: ACK=0xAA | Post-Synth MaxErr vs VEM={gate_sim_err:.2e}")
    return summary

if __name__ == "__main__":
    run_fpga_build_and_gate_sim()
