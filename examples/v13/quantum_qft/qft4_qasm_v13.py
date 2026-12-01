import os
import cmath
import math
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np


# ==============================================================================
# 1. VPL v13 UNITARY IR SCHEMA: P = (M, C, D, c_0, x_0)
#    c_{t+1} = C(x_t) * M * c_t
#    x_{t+1} = D(c_t, x_t)  (where D_t is unitary: D_t^\dagger D_t = I)
# ==============================================================================

@dataclass
class QuantumGateOp:
    gate_name: str           # "h", "cp", "swap"
    qubits: List[int]        # Target / [control, target] qubit indices
    angle: float             # Phase angle in radians (0.0 for h/swap)
    unitary: np.ndarray      # 4x4 unitary matrix in C^4


@dataclass
class VPLQuantumProgramV13:
    name: str
    num_qubits: int
    M: np.ndarray                                 # Static 5x5 shift topology
    C_fn: Callable[[np.ndarray], np.ndarray]      # Condition matrix C(x_t)
    gate_steps: Dict[int, QuantumGateOp]          # Tick -> Unitary operator D_t
    c0: np.ndarray                                # Initial control vector c_0 in R^5
    x0: np.ndarray                                # Initial normalized quantum state |psi_0> in C^4


# ==============================================================================
# 2. VPL v13 UNITARY ALGEBRAIC SIMULATOR
# ==============================================================================

def simulate_quantum_vpl_v13(prog: VPLQuantumProgramV13) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Executes c_{t+1} = C(x_t) * M * c_t and x_{t+1} = D(c_t, x_t) until c_t == 0.
    Verifies unitarity (norm preservation ||x_t||_2 == 1) at every tick.
    """
    c_t = prog.c0.copy()
    x_t = prog.x0.copy()
    c_hist = [c_t.copy()]

    while not np.allclose(c_t, 0.0):
        x_next = x_t.copy()
        for tick_idx, op in prog.gate_steps.items():
            if c_t.item(tick_idx) != 0.0:
                x_next = op.unitary @ x_t

        norm = float(np.linalg.norm(x_next))
        assert abs(norm - 1.0) < 1e-12, f"Unitarity violated! ||x_t|| = {norm}"

        c_next = prog.C_fn(x_t) @ (prog.M @ c_t)
        c_t, x_t = c_next, x_next
        c_hist.append(c_t.copy())

    return x_t, c_hist


# ==============================================================================
# 3. 2-QUBIT (4-POINT) QFT -> VPL v13 LOWERING PASS
# ==============================================================================

def build_qft4_vpl_v13(psi_0: np.ndarray) -> VPLQuantumProgramV13:
    """
    Lowers a 2-qubit (N=4) Quantum Fourier Transform into 4 unitary VPL ticks:
      Tick 0: H on q1   (H (x) I)
      Tick 1: CP(pi/2)  controlled by q0 on q1
      Tick 2: H on q0   (I (x) H)
      Tick 3: SWAP(q0, q1) to match standard bit-ordered QFT
    """
    psi_norm = psi_0.astype(np.complex128) / np.linalg.norm(psi_0)

    inv_s2 = 1.0 / math.sqrt(2.0)
    H_1q = np.array([[inv_s2, inv_s2], [inv_s2, -inv_s2]], dtype=np.complex128)
    I_1q = np.eye(2, dtype=np.complex128)

    # Tick 0: H on MSB (q1) -> H (x) I
    U0 = np.kron(H_1q, I_1q)

    # Tick 1: Controlled-Phase R_2 = diag(1, 1, 1, e^{i*pi/2})
    U1 = np.diag([1.0 + 0j, 1.0 + 0j, 1.0 + 0j, cmath.exp(1j * math.pi / 2.0)])

    # Tick 2: H on LSB (q0) -> I (x) H
    U2 = np.kron(I_1q, H_1q)

    # Tick 3: SWAP(q0, q1) permutation matrix (swaps basis states |01> and |10>)
    U3 = np.eye(4, dtype=np.complex128)
    np.put(U3, [5, 6, 9, 10], [0.0, 1.0, 1.0, 0.0])

    gate_steps = {
        0: QuantumGateOp("h", [1], 0.0, U0),
        1: QuantumGateOp("cp", list(range(2)), math.pi / 2.0, U1),
        2: QuantumGateOp("h", [0], 0.0, U2),
        3: QuantumGateOp("swap", list(range(2)), 0.0, U3),
    }

    # 5-state control topology: Tick 0 -> Tick 1 -> Tick 2 -> Tick 3 -> HALT
    n_ctrl = 5
    M = np.zeros((n_ctrl, n_ctrl), dtype=float)
    for t in range(4):
        np.put(M, (t + 1) * n_ctrl + t, 1.0)

    c0 = np.zeros(n_ctrl, dtype=float)
    np.put(c0, 0, 1.0)

    def C_fn(_x: np.ndarray) -> np.ndarray:
        diag = np.ones(n_ctrl, dtype=float)
        np.put(diag, 4, 0.0)
        return np.diag(diag)

    return VPLQuantumProgramV13(
        name="vpl_qft4_v13",
        num_qubits=2,
        M=M,
        C_fn=C_fn,
        gate_steps=gate_steps,
        c0=c0,
        x0=psi_norm
    )
# ==============================================================================
# 4. DUAL BACKEND EMITTERS: OPENQASM 3.0 (QUANTUM) + VERILOG RTL (CLASSICAL)
# ==============================================================================

def emit_openqasm3(prog: VPLQuantumProgramV13) -> str:
    """Emits standard OpenQASM 3.0 circuit code from VPLQuantumProgramV13."""
    lines = [
        "// ============================================================================",
        f"// Auto-generated OpenQASM 3.0 Circuit by VPL v13 Compiler: {prog.name}",
        "// Lowered from Unitary State-Space Evolution: x_{t+1} = D(c_t, x_t)",
        "// ============================================================================",
        "OPENQASM 3.0;",
        'include "stdgates.inc";',
        "",
        f"qubit[{prog.num_qubits}] q;",
        f"bit[{prog.num_qubits}] c;",
        ""
    ]
    for tick in sorted(prog.gate_steps.keys()):
        op = prog.gate_steps.get(tick)
        if op.gate_name == "h":
            q_idx = next(iter(op.qubits))
            lines.append(f"// VPL Tick {tick}: Hadamard Superposition")
            lines.append(f"h q[{q_idx}];")
        elif op.gate_name == "cp":
            q_ctrl = next(iter(op.qubits))
            q_targ = list(op.qubits).pop()
            lines.append(f"// VPL Tick {tick}: Controlled Phasor Rotation e^(j*pi/2)")
            lines.append(f"cp(pi/2) q[{q_ctrl}], q[{q_targ}];")
        elif op.gate_name == "swap":
            q0 = next(iter(op.qubits))
            q1 = list(op.qubits).pop()
            lines.append(f"// VPL Tick {tick}: Bit-Order SWAP")
            lines.append(f"swap q[{q0}], q[{q1}];")
        lines.append("")

    lines.append("// Final Computational Basis Measurement")
    lines.append("c = measure q;")
    return "\n".join(lines)


def to_q8_8(val: float) -> int:
    return max(-32768, min(32767, int(round(val * 256.0))))


def fmt_sv(val: int) -> str:
    return f"-16'sd{abs(val)}" if val < 0 else f"16'sd{val}"


def emit_qft4_verilog(prog: VPLQuantumProgramV13) -> str:
    """Emits a 4-cycle Q8.8 Verilog hardware accelerator simulating the 4D unitary state."""
    inv_s2_q = to_q8_8(1.0 / math.sqrt(2.0))
    lines = [
        "// ============================================================================",
        f"// Auto-generated Classical Q8.8 Verilog by VPL v13 Compiler: {prog.name}",
        "// Emulates the exact same 4D Complex Unitary Evolution in 4 Clock Cycles",
        "// ============================================================================",
        f"module {prog.name} (",
        "    input  wire clk, rst, start,",
    ]
    for i in range(4):
        lines.append(f"    input  wire signed [15:0] in_re_{i}, in_im_{i},")
    for i in range(4):
        lines.append(f"    output wire signed [15:0] out_re_{i}, out_im_{i},")
    lines.append("    output wire halt")
    lines.append(");")
    lines.append("    reg [3:0] c_t;")
    lines.append("    reg       done;")
    lines.append("    assign halt = done;")
    lines.append("    reg signed [15:0] psi_re [0:3];")
    lines.append("    reg signed [15:0] psi_im [0:3];")
    for i in range(4):
        lines.append(f"    assign out_re_{i} = psi_re[{i}]; assign out_im_{i} = psi_im[{i}];")

    lines.extend([
        "",
        f"    localparam signed [15:0] INV_SQRT2 = {fmt_sv(inv_s2_q)}; // 1/sqrt(2) in Q8.8",
        "",
        "    // Tick 0: H (x) I (Pairs (0,2) and (1,3))",
        "    wire signed [15:0] t0_re0 = ((psi_re[0] + psi_re[2]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t0_im0 = ((psi_im[0] + psi_im[2]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t0_re2 = ((psi_re[0] - psi_re[2]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t0_im2 = ((psi_im[0] - psi_im[2]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t0_re1 = ((psi_re[1] + psi_re[3]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t0_im1 = ((psi_im[1] + psi_im[3]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t0_re3 = ((psi_re[1] - psi_re[3]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t0_im3 = ((psi_im[1] - psi_im[3]) * INV_SQRT2) >>> 8;",
        "",
        "    // Tick 1: Controlled-Phase +j on |11> (0 DSPs: swap real/imag and negate)",
        "    wire signed [15:0] t1_re3 = -psi_im[3];",
        "    wire signed [15:0] t1_im3 =  psi_re[3];",
        "",
        "    // Tick 2: I (x) H (Pairs (0,1) and (2,3))",
        "    wire signed [15:0] t2_re0 = ((psi_re[0] + psi_re[1]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t2_im0 = ((psi_im[0] + psi_im[1]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t2_re1 = ((psi_re[0] - psi_re[1]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t2_im1 = ((psi_im[0] - psi_im[1]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t2_re2 = ((psi_re[2] + psi_re[3]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t2_im2 = ((psi_im[2] + psi_im[3]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t2_re3 = ((psi_re[2] - psi_re[3]) * INV_SQRT2) >>> 8;",
        "    wire signed [15:0] t2_im3 = ((psi_im[2] - psi_im[3]) * INV_SQRT2) >>> 8;",
        "",
        "    always @(posedge clk) begin",
        "        if (rst) begin",
        "            c_t <= 4'b0000; done <= 1'b0;",
        "        end else if (start) begin",
        "            c_t <= 4'b0001; done <= 1'b0;",
    ])
    for i in range(4):
        lines.append(f"            psi_re[{i}] <= in_re_{i}; psi_im[{i}] <= in_im_{i};")
    lines.extend([
        "        end else if (c_t == 4'b0001) begin",
        "            c_t <= 4'b0010;",
        "            psi_re[0] <= t0_re0; psi_im[0] <= t0_im0;",
        "            psi_re[1] <= t0_re1; psi_im[1] <= t0_im1;",
        "            psi_re[2] <= t0_re2; psi_im[2] <= t0_im2;",
        "            psi_re[3] <= t0_re3; psi_im[3] <= t0_im3;",
        "        end else if (c_t == 4'b0010) begin",
        "            c_t <= 4'b0100;",
        "            psi_re[3] <= t1_re3; psi_im[3] <= t1_im3;",
        "        end else if (c_t == 4'b0100) begin",
        "            c_t <= 4'b1000;",
        "            psi_re[0] <= t2_re0; psi_im[0] <= t2_im0;",
        "            psi_re[1] <= t2_re1; psi_im[1] <= t2_im1;",
        "            psi_re[2] <= t2_re2; psi_im[2] <= t2_im2;",
        "            psi_re[3] <= t2_re3; psi_im[3] <= t2_im3;",
        "        end else if (c_t == 4'b1000) begin",
        "            c_t <= 4'b0000; done <= 1'b1; // Tick 3: SWAP(1, 2) + HALT",
        "            psi_re[1] <= psi_re[2]; psi_im[1] <= psi_im[2];",
        "            psi_re[2] <= psi_re[1]; psi_im[2] <= psi_im[1];",
        "        end",
        "    end",
        "endmodule",
    ])
    return "\n".join(lines)
# ==============================================================================
# 5. MAIN EXECUTION: QUANTUM QFT VERIFICATION & DUAL HARDWARE EMISSION
# ==============================================================================

if __name__ == "__main__":
    raw_state = np.array([1.0, 0.5 + 0.5j, -0.5, 0.25j], dtype=np.complex128)
    qft_prog = build_qft4_vpl_v13(raw_state)

    vpl_psi_out, c_trace = simulate_quantum_vpl_v13(qft_prog)
    qft_ref = np.fft.ifft(qft_prog.x0, norm="ortho")
    max_err = float(np.max(np.abs(vpl_psi_out - qft_ref)))

    print("=" * 74)
    print("  VPL v13 QUANTUM FOURIER TRANSFORM (QFT-4) -> OPENQASM 3.0 & VERILOG")
    print("=" * 74)
    print(f"Control Trajectory : {[c.tolist() for c in c_trace]}")
    print(f"Norm Preserved     : ||psi_out||_2 = {np.linalg.norm(vpl_psi_out):.6f}")
    print(f"Max Abs Error      : {max_err:.3e} (vs exact Unitary QFT)")
    assert max_err < 1e-12

    os.makedirs("generated", exist_ok=True)
    qasm_path = os.path.join("generated", "vpl_qft4_v13.qasm")
    vlog_path = os.path.join("generated", "vpl_qft4_v13.v")

    with open(qasm_path, "w", encoding="utf-8") as f:
        f.write(emit_openqasm3(qft_prog))
    with open(vlog_path, "w", encoding="utf-8") as f:
        f.write(emit_qft4_verilog(qft_prog))

    print(f"\n[OK] Emitted Quantum OpenQASM 3.0 -> {qasm_path}")
    print(f"[OK] Emitted Classical Verilog    -> {vlog_path}")
    print("=" * 74)

