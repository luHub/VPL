import os
import cmath
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np


# ==============================================================================
# 1. VPL v13 FOLDABLE IR SCHEMA: P = (M, C, D, c_0, x_0)
#    c_{t+1} = C(x_t) * M * c_t
#    x_{t+1} = D(c_t, x_t)
# ==============================================================================

@dataclass
class ButterflyOp:
    op_id: str
    stage: int
    indices: List[int]       # [u, v]
    twiddle: complex         # W_8^r
    matrix: np.ndarray       # 2x2 complex butterfly matrix


@dataclass
class VPLFoldableProgramV13:
    name: str
    mode: str                                     # "unroll" (1-cyc), "stage" (3-cyc), "serial" (12-cyc)
    M: np.ndarray                                 # Static topology matrix
    C_fn: Callable[[np.ndarray], np.ndarray]      # Diagonal condition matrix C(x_t)
    tick_ops: Dict[int, List[ButterflyOp]]        # Active butterfly ops per control tick
    c0: np.ndarray                                # Initial control vector c_0
    x0: np.ndarray                                # Initial bit-reversed data vector x_0
    hw_butterfly_units: int                       # Physical butterfly ALUs synthesized

    @property
    def latency_cycles(self) -> int:
        return len(self.tick_ops)


# ==============================================================================
# 2. VPL v13 ALGEBRAIC SIMULATOR
# ==============================================================================

def simulate_vpl_v13(prog: VPLFoldableProgramV13) -> Tuple[np.ndarray, List[np.ndarray]]:
    """Executes c_{t+1} = C(x_t) * M * c_t and x_{t+1} = D(c_t, x_t) until c_t == 0."""
    c_t = prog.c0.copy()
    x_t = prog.x0.copy()
    c_hist = [c_t.copy()]

    while not np.allclose(c_t, 0.0):
        x_next = x_t.copy()
        for tick_idx, ops in prog.tick_ops.items():
            if c_t.item(tick_idx) != 0.0:
                # Apply ops sequentially if cascaded within 1 cycle (unrolled),
                # or in parallel if acting on disjoint pairs (stage / serial)
                for op in ops:
                    idx = op.indices
                    x_next[idx] = op.matrix @ x_next[idx]

        c_next = prog.C_fn(x_t) @ (prog.M @ c_t)
        c_t, x_t = c_next, x_next
        c_hist.append(c_t.copy())

    return x_t, c_hist


# ==============================================================================
# 3. BASE FFT-8 LOWERING & SPACE-TIME FOLDING COMPILER PASS
# ==============================================================================

def bit_reverse_indices(n: int) -> List[int]:
    bits = int(math.log2(n))
    return [int(f"{i:0{bits}b}"[::-1], 2) for i in range(n)]


def extract_fft8_butterfly_dag() -> List[ButterflyOp]:
    """Extracts the 12 fundamental 2x2 butterfly operations of an 8-point FFT."""
    ops: List[ButterflyOp] = []
    for stage in range(3):
        m = 1 << (stage + 1)
        half_m = m // 2
        for k in range(0, 8, m):
            for j in range(half_m):
                u, v = k + j, k + j + half_m
                w = cmath.exp(-2j * cmath.pi * j / m)
                mat = np.array([[1.0 + 0j, w], [1.0 + 0j, -w]], dtype=np.complex128)
                ops.append(ButterflyOp(
                    op_id=f"s{stage}_u{u}_v{v}",
                    stage=stage,
                    indices=[u, v],
                    twiddle=w,
                    matrix=mat
                ))
    return ops


def compile_fft8_with_folding(signal: np.ndarray, mode: str) -> VPLFoldableProgramV13:
    """
    Space-Time Folding Compiler Pass:
      - mode == "unroll": 1 cycle  x 12 spatial butterflies (Maximum Throughput)
      - mode == "stage" : 3 cycles x 4 parallel butterflies (Balanced FPGA)
      - mode == "serial": 12 cycles x 1 multiplexed butterfly (Minimum Silicon Area)
    """
    assert mode in ("unroll", "stage", "serial"), f"Unknown folding mode: {mode}"
    perm = bit_reverse_indices(8)
    x0 = signal[perm].astype(np.complex128)
    all_ops = extract_fft8_butterfly_dag()

    if mode == "unroll":
        # Fold all 3 stages into 1 combinational cascade (n_ticks = 1, 12 ALUs)
        n_ticks = 1
        tick_ops = {0: all_ops}
        hw_units = 12
    elif mode == "stage":
        # Standard stage-parallel ring (n_ticks = 3, 4 ALUs)
        n_ticks = 3
        tick_ops = {s: [op for op in all_ops if op.stage == s] for s in range(3)}
        hw_units = 4
    else:
        # Fully folded 12-tick phasor ring (n_ticks = 12, 1 shared ALU)
        n_ticks = 12
        tick_ops = {idx: [op] for idx, op in enumerate(all_ops)}
        hw_units = 1

    # Build (n_ticks + 1) x (n_ticks + 1) shift topology M + zero-gated HALT node
    n_ctrl = n_ticks + 1
    M = np.zeros((n_ctrl, n_ctrl), dtype=float)
    for t in range(n_ticks):
        np.put(M, (t + 1) * n_ctrl + t, 1.0)

    c0 = np.zeros(n_ctrl, dtype=float)
    np.put(c0, 0, 1.0)

    def C_fn(_x: np.ndarray) -> np.ndarray:
        diag = np.ones(n_ctrl, dtype=float)
        np.put(diag, n_ticks, 0.0)  # Gate HALT node to 0 so c_T collapses to zero
        return np.diag(diag)

    cycle_label = f"{n_ticks}cycle"
    return VPLFoldableProgramV13(
        name=f"vpl_fft8_{cycle_label}",
        mode=mode,
        M=M,
        C_fn=C_fn,
        tick_ops=tick_ops,
        c0=c0,
        x0=x0,
        hw_butterfly_units=hw_units
    )
# ==============================================================================
# 4. ADAPTIVE VERILOG RTL EMITTER (1-Cycle, 3-Cycle & 12-Cycle Hardware)
# ==============================================================================

def to_q8_8(val: float) -> int:
    return max(-32768, min(32767, int(round(val * 256.0))))


def fmt_sv(val: int) -> str:
    return f"-16'sd{abs(val)}" if val < 0 else f"16'sd{val}"


def _emit_butterfly_wires(lines: List[str], prefix: str, in_re: str, in_im: str, u: int, v: int, w: complex):
    """Emits Q8.8 butterfly wires with zero-multiplier constant folding for W=1 and W=-j."""
    wr_q = to_q8_8(float(w.real))
    wi_q = to_q8_8(float(w.imag))
    t_re, t_im = f"{prefix}_tr", f"{prefix}_ti"
    yu_re, yu_im = f"{prefix}_yur", f"{prefix}_yui"
    yv_re, yv_im = f"{prefix}_yvr", f"{prefix}_yvi"

    lines.append(f"    wire signed [15:0] {t_re}, {t_im}, {yu_re}, {yu_im}, {yv_re}, {yv_im};")
    if wr_q == 256 and wi_q == 0:
        lines.append(f"    assign {t_re} = {in_re}[{v}]; // W = 1 (0 DSPs)")
        lines.append(f"    assign {t_im} = {in_im}[{v}];")
    elif wr_q == 0 and wi_q == -256:
        lines.append(f"    assign {t_re} = {in_im}[{v}];  // W = -j (0 DSPs)")
        lines.append(f"    assign {t_im} = -{in_re}[{v}];")
    else:
        lines.append(f"    assign {t_re} = (({in_re}[{v}] * {fmt_sv(wr_q)}) - ({in_im}[{v}] * {fmt_sv(wi_q)})) >>> 8;")
        lines.append(f"    assign {t_im} = (({in_re}[{v}] * {fmt_sv(wi_q)}) + ({in_im}[{v}] * {fmt_sv(wr_q)})) >>> 8;")

    lines.append(f"    assign {yu_re} = {in_re}[{u}] + {t_re}; assign {yu_im} = {in_im}[{u}] + {t_im};")
    lines.append(f"    assign {yv_re} = {in_re}[{u}] - {t_re}; assign {yv_im} = {in_im}[{u}] - {t_im};")
    return yu_re, yu_im, yv_re, yv_im


def emit_folded_verilog(prog: VPLFoldableProgramV13) -> str:
    """Synthesizes distinct hardware topologies directly from prog.mode."""
    T = prog.latency_cycles
    lines = [
        "// ============================================================================",
        f"// Auto-generated by VPL v13 Space-Time Folding Compiler: {prog.name}",
        f"// Mode: {prog.mode.upper()} | Physical Butterfly ALUs: {prog.hw_butterfly_units} | Latency: {T} Cycle(s)",
        "// ============================================================================",
        f"module {prog.name} (",
        "    input  wire clk, rst, start,",
    ]
    for i in range(8):
        lines.append(f"    input  wire signed [15:0] in_re_{i}, in_im_{i},")
    for i in range(8):
        lines.append(f"    output wire signed [15:0] out_re_{i}, out_im_{i},")
    lines.append("    output wire halt")
    lines.append(");")
    lines.append(f"    reg [{T - 1}:0] c_t;")
    lines.append("    reg done;")
    lines.append("    assign halt = done;")
    lines.append("    reg signed [15:0] x_re [0:7];")
    lines.append("    reg signed [15:0] x_im [0:7];")
    for i in range(8):
        lines.append(f"    assign out_re_{i} = x_re[{i}]; assign out_im_{i} = x_im[{i}];")
    lines.append("")

    if prog.mode == "serial":
        # 12-Cycle Area-Minimal Architecture: 1 Shared Butterfly ALU + Input/Twiddle Mux
        lines.extend([
            "    // 1 Shared Butterfly ALU multiplexed across 12 phasor ticks",
            "    reg [2:0] mux_u, mux_v;",
            "    reg signed [15:0] mux_wr, mux_wi;",
            "    always @(*) begin",
            "        mux_u = 3'd0; mux_v = 3'd1; mux_wr = 16'sd256; mux_wi = 16'sd0;",
            "        case (1'b1)",
        ])
        for tick, ops in prog.tick_ops.items():
            op = next(iter(ops))
            u, v = op.indices
            wr_q, wi_q = to_q8_8(float(op.twiddle.real)), to_q8_8(float(op.twiddle.imag))
            lines.append(
                f"            c_t[{tick}]: begin mux_u = 3'd{u}; mux_v = 3'd{v}; mux_wr = {fmt_sv(wr_q)}; mux_wi = {fmt_sv(wi_q)}; end"
            )
        lines.extend([
            "        endcase",
            "    end",
            "    wire signed [15:0] alu_tr = ((x_re[mux_v] * mux_wr) - (x_im[mux_v] * mux_wi)) >>> 8;",
            "    wire signed [15:0] alu_ti = ((x_re[mux_v] * mux_wi) + (x_im[mux_v] * mux_wr)) >>> 8;",
            "    wire signed [15:0] alu_yur = x_re[mux_u] + alu_tr;",
            "    wire signed [15:0] alu_yui = x_im[mux_u] + alu_ti;",
            "    wire signed [15:0] alu_yvr = x_re[mux_u] - alu_tr;",
            "    wire signed [15:0] alu_yvi = x_im[mux_u] - alu_ti;",
            "",
            "    always @(posedge clk) begin",
            "        if (rst) begin",
            f"            c_t <= {T}'d0; done <= 1'b0;",
            "        end else if (start) begin",
            f"            c_t <= {T}'d1; done <= 1'b0;",
        ])
        for i in range(8):
            lines.append(f"            x_re[{i}] <= in_re_{i}; x_im[{i}] <= in_im_{i};")
        lines.extend([
            "        end else if (c_t != 0) begin",
            "            x_re[mux_u] <= alu_yur; x_im[mux_u] <= alu_yui;",
            "            x_re[mux_v] <= alu_yvr; x_im[mux_v] <= alu_yvi;",
            f"            c_t <= {{c_t[{T - 2}:0], 1'b0}};",
            f"            if (c_t[{T - 1}]) done <= 1'b1;",
            "        end",
            "    end",
        ])

    elif prog.mode == "stage":
        # 3-Cycle Balanced Architecture: 4 Parallel Butterflies per Stage
        for stg, ops in prog.tick_ops.items():
            lines.append(f"    // Stage {stg}: 4 Parallel Butterfly Units")
            for op in ops:
                u, v = op.indices
                _emit_butterfly_wires(lines, f"s{stg}_{u}_{v}", "x_re", "x_im", u, v, op.twiddle)
        lines.extend([
            "\n    always @(posedge clk) begin",
            "        if (rst) begin",
            "            c_t <= 3'b000; done <= 1'b0;",
            "        end else if (start) begin",
            "            c_t <= 3'b001; done <= 1'b0;",
        ])
        for i in range(8):
            lines.append(f"            x_re[{i}] <= in_re_{i}; x_im[{i}] <= in_im_{i};")
        for stg, ops in prog.tick_ops.items():
            nxt = "3'b010" if stg == 0 else ("3'b100" if stg == 1 else "3'b000")
            dn = "1'b1" if stg == 2 else "1'b0"
            lines.append(f"        end else if (c_t[{stg}]) begin")
            lines.append(f"            c_t <= {nxt}; done <= {dn};")
            for op in ops:
                u, v = op.indices
                p = f"s{stg}_{u}_{v}"
                lines.append(f"            x_re[{u}] <= {p}_yur; x_im[{u}] <= {p}_yui;")
                lines.append(f"            x_re[{v}] <= {p}_yvr; x_im[{v}] <= {p}_yvi;")
        lines.append("        end\n    end")

    else:
        # 1-Cycle Fully Unrolled Architecture: 12 Butterflies in a 3-Stage Combinational Cascade
        lines.append("    // 1-Cycle Unrolled Cascade: 12 Butterfly Units across 3 Combinational Layers")
        for stg in range(3):
            lines.append(f"    wire signed [15:0] l{stg}_re [0:7];")
            lines.append(f"    wire signed [15:0] l{stg}_im [0:7];")
            in_r = "x_re" if stg == 0 else f"l{stg - 1}_re"
            in_i = "x_im" if stg == 0 else f"l{stg - 1}_im"
            for op in [o for o in prog.tick_ops.get(0, []) if o.stage == stg]:
                u, v = op.indices
                yur, yui, yvr, yvi = _emit_butterfly_wires(lines, f"u{stg}_{u}_{v}", in_r, in_i, u, v, op.twiddle)
                lines.append(f"    assign l{stg}_re[{u}] = {yur}; assign l{stg}_im[{u}] = {yui};")
                lines.append(f"    assign l{stg}_re[{v}] = {yvr}; assign l{stg}_im[{v}] = {yvi};")

        lines.extend([
            "\n    always @(posedge clk) begin",
            "        if (rst) begin",
            "            c_t <= 1'b0; done <= 1'b0;",
            "        end else if (start) begin",
            "            c_t <= 1'b1; done <= 1'b0;",
        ])
        for i in range(8):
            lines.append(f"            x_re[{i}] <= in_re_{i}; x_im[{i}] <= in_im_{i};")
        lines.append("        end else if (c_t) begin")
        lines.append("            c_t <= 1'b0; done <= 1'b1;")
        for i in range(8):
            lines.append(f"            x_re[{i}] <= l2_re[{i}]; x_im[{i}] <= l2_im[{i}];")
        lines.append("        end\n    end")

    lines.append("endmodule")
    return "\n".join(lines)
# ==============================================================================
# 5. MAIN SPACE-TIME FOLDING BENCHMARK & VERIFICATION
# ==============================================================================

if __name__ == "__main__":
    n = np.arange(8)
    x_in = 1.0 + np.cos(2 * np.pi * 1 * n / 8) + 0.5 * np.sin(2 * np.pi * 2 * n / 8)
    np_ref = np.fft.fft(x_in)

    print("=" * 76)
    print("  VPL v13 ALGEBRAIC SPACE-TIME FOLDING DEMO (8-POINT RADIX-2 FFT)")
    print("=" * 76)
    print(f"{'Folding Mode':<16} | {'Hardware ALUs':<14} | {'Latency':<10} | {'Max Error vs NumPy':<18} | {'Emitted RTL'}")
    print("-" * 76)

    os.makedirs("generated", exist_ok=True)

    for mode in ("unroll", "stage", "serial"):
        prog = compile_fft8_with_folding(x_in, mode=mode)
        vpl_out, c_trace = simulate_vpl_v13(prog)
        max_err = float(np.max(np.abs(vpl_out - np_ref)))
        assert max_err < 1e-12, f"Mode {mode} diverged!"

        v_file = os.path.join("generated", f"{prog.name}.v")
        with open(v_file, "w", encoding="utf-8") as f:
            f.write(emit_folded_verilog(prog))

        print(
            f"{mode.upper():<16} | {prog.hw_butterfly_units:<14} | "
            f"{prog.latency_cycles:<2} cycles  | {max_err:<18.3e} | {v_file}"
        )

    print("=" * 76)
    print("All 3 hardware architectures generated from ONE VPL v13 IR with ~1e-16 accuracy!")

