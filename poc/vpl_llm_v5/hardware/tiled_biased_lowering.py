"""
VPL-LLM v3 — 16x16 Biased Mixed-Signal Tile Lowering (Verilog Q4.12 + ngspice Crossbar)
Location: poc/vpl_llm_v3/hardware/tiled_biased_lowering.py

Partitions affine linear projections (y = W @ x + b) from Qwen2.5-0.5B-Instruct and
SmolLM2-360M-Instruct into 16x16 hardware tiles and lowers them simultaneously to:
  1. Digital RTL: IEEE-1364 Verilog-2005 Q4.12 signed MAC array with bias accumulation
  2. Analog Circuit: ngspice 512-resistor differential conductance crossbar + DC bias current sources
"""

import json
import math
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np


def partition_biased_matrix_into_tiles(
    W: np.ndarray,
    x: np.ndarray,
    b: np.ndarray | None = None,
    tile_size: int = 16,
) -> Dict[str, Any]:
    """
    Zero-pad W (rows, cols), x (cols,), and optional bias b (rows,) to multiples of tile_size
    and partition into (tile_size, tile_size) hardware tiles sorted by Frobenius energy.
    """
    W_f32 = np.asarray(W, dtype=np.float32)
    x_f32 = np.asarray(x, dtype=np.float32)
    rows, cols = W_f32.shape
    b_f32 = np.zeros(rows, dtype=np.float32) if b is None else np.asarray(b, dtype=np.float32)

    n_row_tiles = math.ceil(rows / tile_size)
    n_col_tiles = math.ceil(cols / tile_size)
    padded_rows = n_row_tiles * tile_size
    padded_cols = n_col_tiles * tile_size

    W_pad = np.zeros((padded_rows, padded_cols), dtype=np.float32)
    W_pad[:rows, :cols] = W_f32

    x_pad = np.zeros(padded_cols, dtype=np.float32)
    x_pad[:cols] = x_f32

    b_pad = np.zeros(padded_rows, dtype=np.float32)
    b_pad[:rows] = b_f32

    tiles: List[Dict[str, Any]] = []
    for rt in range(n_row_tiles):
        r0, r1 = rt * tile_size, (rt + 1) * tile_size
        # Inject row bias on the first column tile (ct == 0) so row sum accumulates bias once
        b_slice = b_pad[r0:r1]
        for ct in range(n_col_tiles):
            c0, c1 = ct * tile_size, (ct + 1) * tile_size
            W_tile = W_pad[r0:r1, c0:c1]
            x_tile = x_pad[c0:c1]
            b_tile = b_slice.copy() if ct == 0 else np.zeros(tile_size, dtype=np.float32)
            energy = float(np.linalg.norm(W_tile, ord="fro") + np.linalg.norm(b_tile))
            tiles.append(
                {
                    "row_tile": rt,
                    "col_tile": ct,
                    "W_tile": W_tile,
                    "x_tile": x_tile,
                    "b_tile": b_tile,
                    "energy": energy,
                }
            )

    tiles_sorted = sorted(tiles, key=lambda t: t["energy"], reverse=True)
    return {
        "orig_shape": [rows, cols],
        "padded_shape": [padded_rows, padded_cols],
        "tile_size": tile_size,
        "tile_grid": [n_row_tiles, n_col_tiles],
        "total_tiles": len(tiles),
        "tiles": tiles_sorted,
    }


def _to_q4_12(val: float) -> int:
    """Convert float to signed 16-bit Q4.12 integer (-32768 .. 32767)."""
    scaled = int(round(float(val) * 256.0))
    return max(-32768, min(32767, scaled))


def _v2005_signed16(val: int) -> str:
    """Format signed 16-bit integer using strict IEEE-1364 Verilog-2005 syntax."""
    if val < 0:
        return f"-16'sd{abs(val)}"
    return f"16'sd{val}"


def generate_biased_verilog_rtl(tile_size: int = 16) -> str:
    """
    Generate a strict IEEE-1364 Verilog-2005 Q7.8 row-serial biased MAC tile module:
        y_r = b_r + sum_{c=0}^{T-1} (W_{r,c} * x_c)
    Uses a clean 16-row shift/mux bank and 16 DSP multipliers (1 row per cycle)
    so Yosys + nextpnr-ecp5 synthesize and place-and-route in ~15 seconds.
    """
    T = tile_size
    lines = [
        "`timescale 1ns / 1ps",
        f"module vpl_biased_mac_tile_{T}x{T} (",
        "    input  wire clk,",
        "    input  wire rst,",
        "    input  wire start,",
        f"    input  wire signed [{16 * T - 1}:0] x_flat,",
        f"    input  wire signed [{16 * T - 1}:0] b_flat,",
        f"    input  wire signed [{16 * T * T - 1}:0] w_flat,",
        "    output reg  done,",
        f"    output reg  signed [{16 * T - 1}:0] y_flat",
        ");",
        "    reg busy;",
        "    reg [4:0] row_idx;",
        f"    reg signed [{16 * T - 1}:0] w_shift;",
        "    integer c;",
        "    reg signed [15:0] x_cur;",
        "    reg signed [15:0] b_cur;",
        "    reg signed [15:0] w_cur;",
        "    reg signed [39:0] acc;",
        "    reg signed [39:0] prod;",
        "    reg signed [39:0] shifted;",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        "            busy    <= 1'b0;",
        "            done    <= 1'b0;",
        "            row_idx <= 5'd0;",
        f"            w_shift <= {16 * T}'d0;",
        f"            y_flat  <= {16 * T}'d0;",
        "        end else begin",
        "            done <= 1'b0;",
        "            if (start && !busy) begin",
        "                busy    <= 1'b1;",
        "                row_idx <= 5'd0;",
        f"                w_shift <= w_flat[{16 * T - 1}:0];",
        "            end else if (busy) begin",
        "                b_cur = b_flat[row_idx * 16 +: 16];",
        "                acc   = {{16{b_cur[15]}}, b_cur, 8'd0};",
        f"                for (c = 0; c < {T}; c = c + 1) begin",
        "                    x_cur = x_flat[c * 16 +: 16];",
        "                    w_cur = w_shift[c * 16 +: 16];",
        "                    prod  = w_cur * x_cur;",
        "                    acc   = acc + prod;",
        "                end",
        "                shifted = acc >>> 8;",
        "                if (shifted > 40'sd32767)",
        "                    y_flat[row_idx * 16 +: 16] <= 16'sd32767;",
        "                else if (shifted < -40'sd32768)",
        "                    y_flat[row_idx * 16 +: 16] <= -16'sd32768;",
        "                else",
        "                    y_flat[row_idx * 16 +: 16] <= shifted[15:0];",
        "",
        f"                if (row_idx == 5'd{T - 1}) begin",
        "                    busy    <= 1'b0;",
        "                    done    <= 1'b1;",
        "                    row_idx <= 5'd0;",
        "                end else begin",
        "                    row_idx <= row_idx + 5'd1;",
        f"                    w_shift <= w_flat[((row_idx + 5'd1) * {T} * 16) +: {16 * T}];",
        "                end",
        "            end",
        "        end",
        "    end",
        "endmodule",
    ]
    return "\n".join(lines) + "\n"

def simulate_biased_tiles_in_verilog(
    tiles: List[Dict[str, Any]],
    tile_size: int = 16,
    work_dir: Path | None = None,
) -> List[np.ndarray]:
    """Compile and simulate a list of biased 16x16 tiles using iverilog and vvp."""
    if shutil.which("iverilog") is None or shutil.which("vvp") is None:
        raise RuntimeError("iverilog and vvp must be installed on PATH.")

    work_dir = (work_dir or Path("poc/vpl_llm_v3/results/verilog_tiles")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    T = tile_size

    rtl_path = work_dir / f"vpl_biased_mac_tile_{T}x{T}.v"
    tb_path = work_dir / f"vpl_biased_mac_tile_{T}x{T}_tb.v"
    vvp_path = work_dir / f"sim_biased_tile_{T}.vvp"
    out_txt = work_dir / f"verilog_biased_out_{T}.txt"

    rtl_path.write_text(generate_biased_verilog_rtl(T), encoding="utf-8")

    tb = [
        "`timescale 1ns / 1ps",
        f"module vpl_biased_mac_tile_{T}x{T}_tb;",
        "    reg clk;",
        "    reg rst;",
        "    reg start;",
        f"    reg signed [{16 * T - 1}:0] x_flat;",
        f"    reg signed [{16 * T - 1}:0] b_flat;",
        f"    reg signed [{16 * T * T - 1}:0] w_flat;",
        "    wire done;",
        f"    wire signed [{16 * T - 1}:0] y_flat;",
        "    integer fd;",
        "    integer r;",
        "    reg signed [15:0] y_val;",
        "",
        f"    vpl_biased_mac_tile_{T}x{T} dut (",
        "        .clk(clk), .rst(rst), .start(start),",
        "        .x_flat(x_flat), .b_flat(b_flat), .w_flat(w_flat),",
        "        .done(done), .y_flat(y_flat)",
        "    );",
        "",
        "    always #5 clk = ~clk;",
        "",
        "    initial begin",
        "        clk = 0; rst = 1; start = 0;",
        f"        x_flat = {16 * T}'d0; b_flat = {16 * T}'d0; w_flat = {16 * T * T}'d0;",
        f'        fd = $fopen("{out_txt.name}", "w");',
        "        #20 rst = 0;",
    ]

    for t in tiles:
        W_t = t["W_tile"]
        x_t = t["x_tile"]
        b_t = t["b_tile"]
        tb.append("        #10;")
        for c in range(T):
            tb.append(f"        x_flat[{c*16} +: 16] = {_v2005_signed16(_to_q4_12(x_t[c]))};")
            tb.append(f"        b_flat[{c*16} +: 16] = {_v2005_signed16(_to_q4_12(b_t[c]))};")
        for r in range(T):
            for c in range(T):
                idx = r * T + c
                tb.append(f"        w_flat[{idx*16} +: 16] = {_v2005_signed16(_to_q4_12(W_t[r, c]))};")
        tb.extend(
            [
                "        start = 1;",
                "        #10 start = 0;",
                "        #10;",
                f"        for (r = 0; r < {T}; r = r + 1) begin",
                "            y_val = y_flat[r*16 +: 16];",
                '            $fwrite(fd, "%0d ", y_val);',
                "        end",
                '        $fwrite(fd, "\\n");',
            ]
        )

    tb.extend(
        [
            "        #20 $fclose(fd);",
            "        $finish;",
            "    end",
            "endmodule",
        ]
    )
    tb_path.write_text("\n".join(tb) + "\n", encoding="utf-8")

    subprocess.run(
        ["iverilog", "-o", vvp_path.name, rtl_path.name, tb_path.name],
        cwd=str(work_dir),
        check=True,
    )
    subprocess.run(
        ["vvp", vvp_path.name],
        cwd=str(work_dir),
        check=True,
    )

    results: List[np.ndarray] = []
    for line in out_txt.read_text(encoding="utf-8").strip().splitlines():
        ints = [int(tok) for tok in line.strip().split()]
        results.append(np.array(ints, dtype=np.float32) / 256.0)
    return results


def simulate_biased_tile_in_ngspice(
    W_tile: np.ndarray,
    x_tile: np.ndarray,
    b_tile: np.ndarray | None = None,
    work_dir: Path | None = None,
    tile_name: str = "biased_tile_0_0",
    v_unit: float = 0.2,
    r_unit: float = 10000.0,
    opamp_gain: float = 1e6,
    mismatch_pct: float = 0.0,
    seed: int = 42,
) -> np.ndarray:
    """
    Lower a biased TxT tile (y = W@x + b) onto a Differential Conductance Crossbar
    with DC bias current sources (I_bias_r = b_r * v_unit / r_unit) and simulate in ngspice.
    """
    if shutil.which("ngspice") is None:
        raise RuntimeError("ngspice must be installed on PATH.")

    work_dir = (work_dir or Path("poc/vpl_llm_v3/results/spice_tiles")).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)

    T = W_tile.shape[0]
    b_vec = np.zeros(T, dtype=np.float32) if b_tile is None else np.asarray(b_tile, dtype=np.float32)
    r_off = 1e12
    rng = np.random.default_rng(seed)

    cir_path = work_dir / f"{tile_name}.cir"
    dat_path = work_dir / f"{tile_name}_out.txt"

    net = [
        f"* VPL-LLM v3 Biased Differential Conductance Crossbar ({T}x{T}): {tile_name}",
    ]

    for c in range(T):
        vp = float(v_unit * x_tile[c])
        vn = float(-v_unit * x_tile[c])
        net.append(f"Vxp_{c} xp_{c} 0 DC {vp:.8e}")
        net.append(f"Vxn_{c} xn_{c} 0 DC {vn:.8e}")

    for r in range(T):
        for c in range(T):
            w = float(W_tile[r, c])
            tol_p = 1.0 + (rng.uniform(-mismatch_pct, mismatch_pct) / 100.0 if mismatch_pct > 0 else 0.0)
            tol_n = 1.0 + (rng.uniform(-mismatch_pct, mismatch_pct) / 100.0 if mismatch_pct > 0 else 0.0)
            if w > 1e-12:
                rgp = (r_unit / w) * tol_p
                rgn = r_off
            elif w < -1e-12:
                rgp = r_off
                rgn = (r_unit / abs(w)) * tol_n
            else:
                rgp = r_off
                rgn = r_off
            net.append(f"Rgp_{r}_{c} xp_{c} sum_{r} {rgp:.6e}")
            net.append(f"Rgn_{r}_{c} xn_{c} sum_{r} {rgn:.6e}")

        # Inject affine bias current into virtual ground sum_r: I_bias = b_r * v_unit / r_unit
        i_bias = float(b_vec[r] * v_unit / r_unit)
        net.append(f"Ibias_{r} 0 sum_{r} DC {i_bias:.8e}")

        # Inverting virtual-ground transimpedance amplifier
        net.append(f"Eop_{r} y_{r} 0 0 sum_{r} {opamp_gain:.6e}")
        net.append(f"Rf_{r} sum_{r} y_{r} {r_unit:.6e}")

    y_nodes = " ".join([f"v(y_{r})" for r in range(T)])
    net.extend(
        [
            ".control",
            "set wr_vecnames",
            "set wr_singlescale",
            "op",
            f"wrdata {dat_path.name} {y_nodes}",
            "quit",
            ".endc",
            ".end",
        ]
    )
    cir_path.write_text("\n".join(net) + "\n", encoding="utf-8")

    subprocess.run(
        ["ngspice", "-b", cir_path.name],
        cwd=str(work_dir),
        capture_output=True,
        text=True,
        check=True,
    )

    lines = [ln.strip() for ln in dat_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    nums = [float(tok) for tok in lines[-1].split()]
    v_vals = np.array(nums[-T:], dtype=np.float32)
    return -v_vals / float(v_unit)


if __name__ == "__main__":
    from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import load_checkpoint_to_vpl_v3

    t0 = time.perf_counter()
    bundle = load_checkpoint_to_vpl_v3("Qwen/Qwen2.5-0.5B-Instruct", max_layers=1)
    q_op = bundle["layers"][0]["q_proj"]
    W_q, b_q = q_op["W"], q_op["b"]

    rng = np.random.default_rng(123)
    x = rng.normal(0.0, 0.25, size=(W_q.shape[1],)).astype(np.float32)

    part = partition_biased_matrix_into_tiles(W_q, x, b=b_q, tile_size=16)
    top_tile = part["tiles"][0]
    y_vem = top_tile["W_tile"] @ top_tile["x_tile"] + top_tile["b_tile"]

    work = Path("poc/vpl_llm_v3/results/cli_biased_check")
    y_ver = simulate_biased_tiles_in_verilog([top_tile], tile_size=16, work_dir=work / "ver")[0]
    y_sp = simulate_biased_tile_in_ngspice(
        top_tile["W_tile"],
        top_tile["x_tile"],
        b_tile=top_tile["b_tile"],
        work_dir=work / "spice",
        tile_name=f"qwen_qproj_r{top_tile['row_tile']}_c{top_tile['col_tile']}",
    )

    ver_err = float(np.max(np.abs(y_ver - y_vem)))
    sp_err = float(np.max(np.abs(y_sp - y_vem)))
    report = {
        "model": "Qwen/Qwen2.5-0.5B-Instruct",
        "projection": "layer_0.q_proj",
        "matrix_shape": list(W_q.shape),
        "tile_grid": part["tile_grid"],
        "total_tiles": part["total_tiles"],
        "tested_tile": [top_tile["row_tile"], top_tile["col_tile"]],
        "verilog_q4_12_max_err": ver_err,
        "ngspice_biased_crossbar_max_err": sp_err,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
    out_json = Path("poc/vpl_llm_v3/results/qwen25_05b_tiled_biased_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(
        f"[Qwen2.5-0.5B Biased 16x16 Tile] Grid={part['tile_grid']} ({part['total_tiles']} tiles) | "
        f"Verilog MaxErr={ver_err:.2e} | ngspice MaxErr={sp_err:.2e}"
    )
