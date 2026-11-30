import os
import cmath
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np


# ==============================================================================
# 1. VPL v13 FORMAL IR SCHEMA: P = (M, C, D, c_0, x_0)
#    Governing Equations (paper_v13, Section 2):
#      c_{t+1} = C(x_t) * M * c_t
#      x_{t+1} = D(c_t, x_t)
# ==============================================================================

@dataclass
class ComplexButterflyBlock:
    """Block-diagonal operator M_k acting on complex subspace indices [u, v]."""
    block_id: str
    indices: List[int]
    matrix: np.ndarray  # Shape (2, 2), dtype=complex128


@dataclass
class VPLProgramV13:
    name: str
    M: np.ndarray                                         # Static transition topology (4x4 binary)
    C_fn: Callable[[np.ndarray], np.ndarray]              # Condition matrix C(x_t) -> diag(4x4)
    D_blocks: Dict[int, List[ComplexButterflyBlock]]      # Block-diagonal data operators per state
    c0: np.ndarray                                        # Initial control vector c_0 in R^4
    x0: np.ndarray                                        # Initial data vector x_0 in C^8

    @property
    def num_stages(self) -> int:
        return len(self.D_blocks)


# ==============================================================================
# 2. VPL v13 ALGEBRAIC SIMULATOR
# ==============================================================================

def simulate_vpl_v13(prog: VPLProgramV13, max_steps: int = 16) -> Tuple[np.ndarray, List[np.ndarray], List[np.ndarray]]:
    """
    Executes the v13 state-space laws until control vector c_t reaches zero (halt):
      c_{t+1} = C(x_t) * M * c_t
      x_{t+1} = D(c_t, x_t)
    """
    c_t = prog.c0.copy()
    x_t = prog.x0.copy()

    c_hist = [c_t.copy()]
    x_hist = [x_t.copy()]

    for _ in range(max_steps):
        if np.allclose(c_t, 0.0):
            break

        # 1. Data evolution x_{t+1} = D(c_t, x_t)
        x_next = x_t.copy()
        for state_idx, blocks in prog.D_blocks.items():
            weight = c_t[state_idx]
            if weight != 0.0:
                for blk in blocks:
                    idx = blk.indices
                    x_next[idx] = weight * (blk.matrix @ x_t[idx])

        # 2. Control evolution c_{t+1} = C(x_t) * M * c_t
        c_next = prog.C_fn(x_t) @ (prog.M @ c_t)

        c_t, x_t = c_next, x_next
        c_hist.append(c_t.copy())
        x_hist.append(x_t.copy())

    return x_t, c_hist, x_hist


# ==============================================================================
# 3. 8-POINT RADIX-2 DIT FFT -> VPL v13 LOWERING PASS
# ==============================================================================

def bit_reverse_indices(n: int) -> List[int]:
    bits = int(math.log2(n))
    return [int(f"{i:0{bits}b}"[::-1], 2) for i in range(n)]


def lower_fft8_to_v13(signal: np.ndarray) -> VPLProgramV13:
    """
    Lowers an 8-point Radix-2 FFT into v13's P = (M, C, D, c_0, x_0):
      - c_t in R^4: [S0, S1, S2, HALT]
      - M in {0,1}^{4x4}: deterministic shift S0 -> S1 -> S2 -> HALT
      - C(x_t) = diag(1, 1, 1, 0): gates HALT so c_4 = 0 (termination)
      - D_blocks[s]: 4 parallel 2x2 complex butterfly operators (M_0 (+) M_1 (+) M_2 (+) M_3)
    """
    assert len(signal) == 8, "Input signal must have length 8"

    # Initial boundary condition: bit-reversed input data x_0 and one-hot c_0 = [1, 0, 0, 0]
    perm = bit_reverse_indices(8)
    x0 = signal[perm].astype(np.complex128)
    c0 = np.array([1.0, 0.0, 0.0, 0.0], dtype=float)

    # Static 4x4 transition matrix M (S0 -> S1 -> S2 -> HALT)
    M = np.array([
        [0.0, 0.0, 0.0, 0.0],
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=float)

    # Condition matrix C(x_t) = diag(1, 1, 1, 0): active for S0..S2, zeroes out at HALT
    def C_fn(_x: np.ndarray) -> np.ndarray:
        return np.diag([1.0, 1.0, 1.0, 0.0])

    # Data operator D(c_t, x_t) decomposed into 3 stages x 4 parallel 2x2 blocks
    D_blocks: Dict[int, List[ComplexButterflyBlock]] = {}
    for stage in range(3):
        m = 1 << (stage + 1)
        half_m = m // 2
        blocks: List[ComplexButterflyBlock] = []

        for k in range(0, 8, m):
            for j in range(half_m):
                u = k + j
                v = k + j + half_m
                twiddle = cmath.exp(-2j * cmath.pi * j / m)

                butterfly = np.array([
                    [1.0 + 0j,  twiddle],
                    [1.0 + 0j, -twiddle]
                ], dtype=np.complex128)

                blocks.append(ComplexButterflyBlock(
                    block_id=f"s{stage}_b{len(blocks)}_W{m}_{j}",
                    indices=[u, v],
                    matrix=butterfly
                ))
        D_blocks[stage] = blocks

    return VPLProgramV13(
        name="vpl_fft8_v13",
        M=M,
        C_fn=C_fn,
        D_blocks=D_blocks,
        c0=c0,
        x0=x0
    )

# ==============================================================================
# 4. Q8.8 HARDWARE RTL EMITTER + SELF-CHECKING VERILOG TESTBENCH
# ==============================================================================

def to_q8_8(val: float) -> int:
    return max(-32768, min(32767, int(round(val * 256.0))))


def fmt_sv(val: int) -> str:
    return f"-16'sd{abs(val)}" if val < 0 else f"16'sd{val}"


def emit_v13_fft8_verilog(prog: VPLProgramV13, raw_input: np.ndarray, expected_out: np.ndarray) -> str:
    """
    Compiles VPLProgramV13 P = (M, C, D, c_0, x_0) into Q8.8 Verilog RTL:
      - Control register c_t implements c_{t+1} = C(x_t) * M * c_t
      - Parallel butterfly wires implement x_{t+1} = D(c_t, x_t)
      - Zero-multiplier constant folding for W_8^0 = 1 and W_8^2 = -j
    """
    lines = [
        "// ============================================================================",
        f"// Auto-generated by VPL v13 Compiler from P = (M, C, D, c_0, x_0): {prog.name}",
        "// Control Law: c_{t+1} = C(x_t) * M * c_t | Data Law: x_{t+1} = D(c_t, x_t)",
        "// ============================================================================",
        "`timescale 1ns / 1ps",
        "",
        f"module {prog.name} (",
        "    input  wire        clk,",
        "    input  wire        rst,",
        "    input  wire        start,",
    ]

    for i in range(8):
        lines.append(f"    input  wire signed [15:0] in_re_{i}, in_im_{i},")
    for i in range(8):
        lines.append(f"    output wire signed [15:0] out_re_{i}, out_im_{i},")
    lines.append("    output wire        halt")
    lines.append(");")
    lines.append("")
    lines.append("    // Control vector c_t in {0,1}^3 (halt asserted when c_t == 3'b000 after completion)")
    lines.append("    reg [2:0] c_t;")
    lines.append("    reg       done;")
    lines.append("    assign halt = done;")
    lines.append("")
    lines.append("    // Data vector x_t in C^8 (Q8.8 fixed-point)")
    lines.append("    reg signed [15:0] x_re [0:7];")
    lines.append("    reg signed [15:0] x_im [0:7];")
    lines.append("")
    for i in range(8):
        lines.append(f"    assign out_re_{i} = x_re[{i}];")
        lines.append(f"    assign out_im_{i} = x_im[{i}];")
    lines.append("")

    # Parallel block-diagonal datapaths from prog.D_blocks
    for stage, blocks in prog.D_blocks.items():
        lines.append(f"    // --- Data Operator D(c_t, x_t) for Stage {stage} (c_t[{stage}] == 1) ---")
        for blk in blocks:
            u, v = blk.indices
            w = blk.matrix[0,1]
            wr_q = to_q8_8(float(w.real))
            wi_q = to_q8_8(float(w.imag))

            t_re, t_im = f"s{stage}_t_re_{u}_{v}", f"s{stage}_t_im_{u}_{v}"
            yu_re, yu_im = f"s{stage}_y_re_{u}", f"s{stage}_y_im_{u}"
            yv_re, yv_im = f"s{stage}_y_re_{v}", f"s{stage}_y_im_{v}"

            lines.append(f"    wire signed [15:0] {t_re}, {t_im};")
            lines.append(f"    wire signed [15:0] {yu_re}, {yu_im}, {yv_re}, {yv_im};")

            if wr_q == 256 and wi_q == 0:
                lines.append(f"    assign {t_re} = x_re[{v}]; // W = 1 (0 DSPs)")
                lines.append(f"    assign {t_im} = x_im[{v}];")
            elif wr_q == 0 and wi_q == -256:
                lines.append(f"    assign {t_re} = x_im[{v}];  // W = -j (0 DSPs)")
                lines.append(f"    assign {t_im} = -x_re[{v}];")
            else:
                p1, p2 = f"s{stage}_p1_{u}_{v}", f"s{stage}_p2_{u}_{v}"
                p3, p4 = f"s{stage}_p3_{u}_{v}", f"s{stage}_p4_{u}_{v}"
                lines.append(f"    wire signed [31:0] {p1} = x_re[{v}] * {fmt_sv(wr_q)};")
                lines.append(f"    wire signed [31:0] {p2} = x_im[{v}] * {fmt_sv(wi_q)};")
                lines.append(f"    wire signed [31:0] {p3} = x_re[{v}] * {fmt_sv(wi_q)};")
                lines.append(f"    wire signed [31:0] {p4} = x_im[{v}] * {fmt_sv(wr_q)};")
                lines.append(f"    assign {t_re} = ({p1} - {p2}) >>> 8;")
                lines.append(f"    assign {t_im} = ({p3} + {p4}) >>> 8;")

            lines.append(f"    assign {yu_re} = x_re[{u}] + {t_re};")
            lines.append(f"    assign {yu_im} = x_im[{u}] + {t_im};")
            lines.append(f"    assign {yv_re} = x_re[{u}] - {t_re};")
            lines.append(f"    assign {yv_im} = x_im[{u}] - {t_im};")
            lines.append("")

    # Synchronous state evolution
    lines.append("    integer i;")
    lines.append("    always @(posedge clk) begin")
    lines.append("        if (rst) begin")
    lines.append("            c_t <= 3'b000; done <= 1'b0;")
    lines.append("            for (i = 0; i < 8; i = i + 1) begin")
    lines.append("                x_re[i] <= 16'sd0; x_im[i] <= 16'sd0;")
    lines.append("            end")
    lines.append("        end else if (start) begin")
    lines.append("            c_t <= 3'b001; done <= 1'b0; // Load c_0 and x_0")
    for i in range(8):
        lines.append(f"            x_re[{i}] <= in_re_{i}; x_im[{i}] <= in_im_{i};")

    for stage in range(3):
        next_c = "3'b010" if stage == 0 else ("3'b100" if stage == 1 else "3'b000")
        done_val = "1'b1" if stage == 2 else "1'b0"
        lines.append(f"        end else if (c_t[{stage}]) begin")
        lines.append(f"            c_t <= {next_c}; done <= {done_val};")
        for i in range(8):
            lines.append(f"            x_re[{i}] <= s{stage}_y_re_{i}; x_im[{i}] <= s{stage}_y_im_{i};")

    lines.append("        end")
    lines.append("    end")
    lines.append("endmodule")
    lines.append("")

    # Self-checking Verilog testbench
    perm = bit_reverse_indices(8)
    x0_bitrev = raw_input[perm]
    lines.extend([
        f"module tb_{prog.name};",
        "    reg clk = 0, rst = 1, start = 0;",
        "    reg signed [15:0] in_re [0:7];",
        "    reg signed [15:0] in_im [0:7];",
        "    wire signed [15:0] out_re [0:7];",
        "    wire signed [15:0] out_im [0:7];",
        "    wire halt;",
        "    always #5 clk = ~clk;",
        "",
        f"    {prog.name} dut (.clk(clk), .rst(rst), .start(start),",
    ])
    for i in range(8):
        lines.append(f"        .in_re_{i}(in_re[{i}]), .in_im_{i}(in_im[{i}]),")
    for i in range(8):
        lines.append(f"        .out_re_{i}(out_re[{i}]), .out_im_{i}(out_im[{i}]),")
    lines.append("        .halt(halt));")
    lines.append("")
    lines.append("    integer errors = 0;")
    lines.append("    initial begin")
    for i in range(8):
        lines.append(
            f"        in_re[{i}] = {fmt_sv(to_q8_8(float(x0_bitrev[i].real)))}; "
            f"in_im[{i}] = {fmt_sv(to_q8_8(float(x0_bitrev[i].imag)))};"
        )
    lines.extend([
        "        #12 rst = 0; start = 1; #10 start = 0;",
        "        wait(halt == 1'b1); #10;",
        '        $display("=== VPL v13 FFT-8 Hardware Verification (c_t = 0, HALT = 1) ===");',
    ])
    for i in range(8):
        er = to_q8_8(float(expected_out[i].real))
        ei = to_q8_8(float(expected_out[i].imag))
        lines.extend([
            f'        $display("X[{i}] Q8.8 = (%0d, %0d) | Expected = ({er}, {ei})", out_re[{i}], out_im[{i}]);',
            f"        if ((out_re[{i}] - ({er}) > 3) || (({er}) - out_re[{i}] > 3) ||",
            f"            (out_im[{i}] - ({ei}) > 3) || (({ei}) - out_im[{i}] > 3)) errors = errors + 1;",
        ])
    lines.extend([
        "        if (errors == 0)",
        '            $display("[PASS] All 8 FFT bins verified within Q8.8 precision!");',
        "        else",
        '            $display("[FAIL] %0d bins outside tolerance.", errors);',
        "        $finish;",
        "    end",
        "endmodule",
    ])
    return "\n".join(lines)


# ==============================================================================
# 5. MAIN EXECUTION & VERIFICATION
# ==============================================================================

if __name__ == "__main__":
    n = np.arange(8)
    x_in = 1.0 + np.cos(2 * np.pi * 1 * n / 8) + 0.5 * np.sin(2 * np.pi * 2 * n / 8)

    fft_v13 = lower_fft8_to_v13(x_in)
    vpl_out, c_trace, x_trace = simulate_vpl_v13(fft_v13)
    np_out = np.fft.fft(x_in)

    max_err = float(np.max(np.abs(vpl_out - np_out)))
    print("=== VPL v13 (M, C, D, c_0, x_0) — 8-Point FFT Verification ===")
    print(f"Control Trajectory : {[c.tolist() for c in c_trace]}")
    print(f"Max Abs Error      : {max_err:.3e} (vs numpy.fft.fft)")
    assert max_err < 1e-12

    os.makedirs("generated", exist_ok=True)
    v_path = os.path.join("generated", "vpl_fft8_v13.v")
    with open(v_path, "w", encoding="utf-8") as f:
        f.write(emit_v13_fft8_verilog(fft_v13, x_in, vpl_out))

    print(f"[OK] Emitted v13 Verilog RTL + Testbench: {v_path}")
    print("Simulate with: iverilog -o generated/sim_v13.vvp generated/vpl_fft8_v13.v && vvp generated/sim_v13.vvp")

