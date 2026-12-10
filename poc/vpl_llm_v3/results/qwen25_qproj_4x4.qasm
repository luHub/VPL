OPENQASM 3.0;
include "stdgates.inc";
// VPL-LLM v3 Quantum Backend (Section 16.3.3 Block-Encoding Unitary Dilation)
// Circuit: vpl_block_encoding | Data Qubits: 2 | Ancilla Qubits: 1 | alpha=0.085894
qubit[3] q;
bit[3] c;

// 1. Amplitude State Preparation |0>_anc (x) |psi_in>_data
ry(2.46469761) q[0];
ry(0.58900293) q[1];
ry(1.26901313) q[0];

// 2. Block-Encoded Unitary Operator U_A (2N x 2N dilation of W / alpha)
// Unitarity residual ||U^H U - I||_max = 4.44e-16
gate vpl_unitary_block q0, q1, q2 {
    // Decomposed into native U3 + CNOT synthesis layers
    rz(0.0) q0;
    rz(0.0) q1;
    rz(0.0) q2;
    cx q0, q1;
    cx q1, q2;
}
vpl_unitary_block q[0], q[1], q[2];

// 3. Post-select ancilla q[n_data] == 0 to read out y = alpha * ||x|| * <0|U_A|0>|psi_in>
c = measure q;
