// ============================================================================
// Auto-generated OpenQASM 3.0 Circuit by VPL v13 Compiler: vpl_qft4_v13
// Lowered from Unitary State-Space Evolution: x_{t+1} = D(c_t, x_t)
// ============================================================================
OPENQASM 3.0;
include "stdgates.inc";

qubit[2] q;
bit[2] c;

// VPL Tick 0: Hadamard Superposition
h q[1];

// VPL Tick 1: Controlled Phasor Rotation e^(j*pi/2)
cp(pi/2) q[0], q[1];

// VPL Tick 2: Hadamard Superposition
h q[0];

// VPL Tick 3: Bit-Order SWAP
swap q[0], q[1];

// Final Computational Basis Measurement
c = measure q;