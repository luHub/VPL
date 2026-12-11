# Vector Phasor Language (VPL)

**An experimental state-space compiler IR that lowers neural networks (`micrograd`) and DSP kernels (FFTs) directly into deterministic Verilog RTL and continuous-time analog SPICE netlists.**

![VPL micrograd Decision Boundary & Hyperplane Guards](examples/v13/micrograd/generated/vpl_micrograd_comparison.png)
---

## Core Idea & Mathematical Model (`paper_v13`)

Instead of separating a program counter (`PC`), instruction memory, and data registers like a traditional Von Neumann processor, **VPL models a program as a discrete-time state-space machine** defined by the 5-tuple:

$$
P = (M, C, D, c_0, x_0)
$$

At every discrete execution tick $t \in \{0, 1, 2, \dots\}$, the control state vector $c_t \in \mathbb{R}^n$ (or $\mathbb{C}^n$) and data state vector $x_t \in \mathbb{R}^m$ (or $\mathbb{C}^m$) evolve via two coupled laws:

$$
c_{t+1} = C(x_t)\, M\, c_t
$$

$$
x_{t+1} = D(c_t,\, x_t)
$$

* **Program Topology Matrix** — $M \in \{0,1\}^{n \times n}$: Static binary adjacency matrix encoding allowable control transitions (program wiring), independent of runtime data.
* **Diagonal Condition Matrix** — $C(x_t) = \mathrm{diag}(\gamma_1(x_t), \dots, \gamma_n(x_t))$: Evaluates data predicates and piecewise-linear hyperplane guards ($\gamma_i(x_t) \in \{0,1\}$) to gate active control transitions and ReLU nonlinearities.
* **Data Evolution Operator** — $D(c_t, x_t)$: Applies active state transformations weighted by $c_t$, executing independent blocks concurrently.
* **Phasor Loops** — $\phi_{t+1} = e^{j 2\pi / N}\phi_t$: Deterministic periodic loops map to unit-circle phase rotations in $\mathbb{C}$, eliminating branch instructions and loop counters.
* **Zero-Vector Halting** — $c_T = \mathbf{0}$: Computation terminates cleanly when control flow exits all gated nodes and collapses to $c_T = \mathbf{0}$.

---

## Two Axes of Native Parallelism

In VPL, parallelism requires no threads, locks, or instruction schedulers—it emerges directly from the algebra:

1. **Task / Branch Parallelism (Multi-Hot Control $\Vert c_t \Vert_0 > 1$):** Because $c_t$ is a vector rather than a scalar `PC`, multi-fanout columns in $M$ activate multiple control nodes simultaneously across non-interfering data subspaces.
2. **Datapath / SIMD Parallelism (Block-Diagonal Decomposition $D = \bigoplus_k D_k$):** Within each step, independent operations across disjoint data indices decompose into a direct sum of sub-operators that synthesize directly into parallel hardware datapaths.

---

## Pretrained LLM Lowering (`poc/vpl_llm` to `vpl_llm_v3`)

Zero-training compilation of `Qwen2.5-0.5B-Instruct` and `SmolLM2-135M/360M` into `float32` VPL affine operators ($V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}$) with Section 2.4 dynamic $C(x_t)$ gating and `16×16` hardware tile lowering:

- **VEM Software (`FP32` CSR):** Direct `.safetensors` loading (`3.81e-06` max error) with KV-cache regions (`~5.76 tok/s` on 135M, `~1.61 tok/s` on 0.5B).
- **Digital FPGA (`Verilog-2005` + `8N1` UART):** `16×16` `Q7.8` row-serial MAC (`4.90e-03` max error) routed with `Yosys` + `nextpnr-ecp5` onto a Lattice ECP5-85F (`36.95 MHz`, `16` DSPs, `11,684` `LUT4`s).
- **Analog Crossbar (`ngspice`):** `512`-resistor differential conductance crossbars with DC bias sources (`6.87e-05` max error).
- **Quantum Circuit (`OpenQASM 3.0`):** Unitary block-encoding dilation (`1.39e-17` statevector parity).

See [`poc/README.md`](poc/README.md) or launch `streamlit run poc/vpl_llm_v3/app_v3.py`.

## Runnable Demos

### 1. Trained `micrograd` MLP $\rightarrow$ Digital RTL & Analog Crossbar (`examples/v13/micrograd/micrograd_vem.py`)
Trains a 2-layer ReLU MLP using a built-in scalar autograd engine (`karpathy/micrograd`), lowers the trained weights into VPL IR, verifies `0.000` floating-point discrepancy, and emits two physical hardware targets:
* **Digital Verilog (`generated/vpl_micrograd_vem.v`):** 16-bit `Q8.8` fixed-point accelerator with **2-clock-cycle deterministic latency** (6 parallel MAC + ReLU guard units in Layer 1, linear projection in Layer 2) and zero program counter.
* **Analog SPICE (`generated/vpl_micrograd_analog.cir`):** Continuous-time resistor conductance crossbar ($G_{ij} = \vert W_{ij} \vert / R_{\text{ref}}$) with op-amp virtual-ground summers and ideal diode ReLU clamps.

### 2. 8-Point Radix-2 FFT (`examples/v13/fft8/fft8_vem.py`)
Lowers a Cooley-Tukey 8-point FFT into `v13`’s $P = (M, C, D, c_0, x_0)$ across 3 phasor ticks with 4 parallel $2 \times 2$ butterfly blocks per tick:
* Matches `numpy.fft.fft` to machine precision (`~1e-16` error).
* Automatically folds trivial twiddle rotations ($W_8^0 = 1$ and $W_8^2 = -j$) into pure wire routing and sign inversions (**0 DSP multipliers**).
* Includes a self-checking Verilog testbench (`tb_vpl_fft8_v13`) for `iverilog`.

### 3. Unified Edge-Sensor Pipeline: FFT-8 + `micrograd` (`examples/v13/sensor_pipeline/fft8_mlp_sensor.py`)
Algebraically fuses the 8-point FFT and a trained `micrograd` bearing-fault detector into **one single unified state vector** ($c_t \in \mathbb{R}^{10},\; x_t \in \mathbb{C}^{15}$):
* **Zero-Copy DSP-to-AI Composition:** Executes 3 FFT ticks $\rightarrow$ 1 spectral magnitude bridge tick $\rightarrow$ 2 MLP ticks (**6 deterministic clock cycles total**) with zero CPU interrupts, zero DMA, and zero intermediate memory buffers.
* **Bit-Exact Verification:** Matches NumPy FFT + Python `micrograd` to `~1.78e-15` error (`97.5%` fault detection accuracy across 80 vibration windows) and emits a unified Verilog module (`generated/vpl_fft_mlp_sensor_v13.v`) with a 1-bit hardware `fault_wake_irq` pin.

![Unified FFT-8 + MLP Sensor Pipeline](examples/v13/sensor_pipeline/generated/vpl_fft_mlp_sensor.png)

### 4. Algebraic Space–Time Folding (`examples/v13/fft8_folding/fft8_folding_v13.py`)
Compiles one 8-point FFT IR into three distinct Verilog hardware architectures by varying a single folding knob—trading silicon area ("space") for clock cycles ("time") with `~1e-16` accuracy:
* **Unrolled (`vpl_fft8_1cycle.v`):** 12 parallel butterfly units completing in **1 clock cycle** (maximum throughput).
* **Stage-Folded (`vpl_fft8_3cycle.v`):** 4 parallel butterfly units reused across **3 clock cycles** (balanced FPGA).
* **Serial Folded (`vpl_fft8_12cycle.v`):** 1 multiplexed butterfly ALU running over **12 clock cycles** (area-minimal ASIC).

### 5. 2-Qubit Quantum Fourier Transform (`examples/v13/quantum_qft/qft4_qasm_v13.py`)
Lowers a 4-point unitary Quantum Fourier Transform ($U_{\text{QFT}}^\dagger U_{\text{QFT}} = I$) into 4 sequential phasor ticks (`H(q1) -> CP(pi/2) -> H(q0) -> SWAP`) under `v13`'s $P = (M, C, D, c_0, x_0)$:
* **Unitary Equivalence:** Preserves state norm ($\Vert\psi_{\text{out}}\Vert_2 = 1.000000$) and matches exact QFT to `~1.14e-16` error.
* **Quantum + Classical Emission:** Emits standard **OpenQASM 3.0** (`generated/vpl_qft4_v13.qasm`) alongside a 4-cycle `Q8.8` **Verilog** state-vector accelerator (`generated/vpl_qft4_v13.v`) from the exact same IR.

### 6. Python AST Compiler Frontend (`compiler/v13/python_ast_v13.py`)
A dependency-free proof-of-concept `@vpl_kernel` decorator that parses standard Python functions (`while` loops, `if/else` conditionals, and assignments) via Python's built-in `ast` module and lowers them directly into $P = (M, C, D, c_0, x_0)$ and synthesizable **Verilog RTL** (`generated/vpl_gcd_euclid_v13.v`). See [`compiler/v13/README.md`](compiler/v13/README.md) for details.


---

## Quickstart

### 1. Install Dependencies
```bash
pip install numpy matplotlib pillow
```

### 2. Run the `micrograd`-to-Silicon Compiler
```bash
python examples/v13/micrograd/micrograd_vem.py
```
Prints the 4-stage compiler storyboard and writes `vpl_micrograd_vem.v`, `vpl_micrograd_analog.cir`, and `vpl_micrograd_comparison.png` into `generated/`.

### 3. Run & Simulate the 8-Point FFT in Verilog
```bash
python examples/v13/fft8/fft8_vem.py
iverilog -o generated/sim_v13.vvp generated/vpl_fft8_v13.v && vvp generated/sim_v13.vvp
```

### 4. Run the Unified FFT-8 + `micrograd` Edge Sensor Pipeline
```bash
python examples/v13/sensor_pipeline/fft8_mlp_sensor.py
```
Prints end-to-end equivalence metrics and writes `vpl_fft_mlp_sensor_v13.v` and `vpl_fft_mlp_sensor.png` into `generated/`.

### 5. Run the Time-Space FFT folding 
```bash
python examples/v13/fft8_folding/fft8_folding_v13.py
```

### 6. Run the `@vpl_kernel` Python AST Compiler PoC
```bash
python compiler/v13/python_ast_v13.py
```
Compiles `gcd_euclid(a, b)` into a 9-node state-space machine, verifies `gcd(48, 18) = 6` in 15 ticks, and emits `generated/vpl_gcd_euclid_v13.v`.


---

## Repository Structure

```text
VPL/
├── compiler                        # Compiler for VPL, on early stage
│   ├── fft
│   │   ├── README.md
│   │   └── v0.0.1
│   ├─── while
│   │     ├── README.md
│   │     ├── v0.0.1
│   │     └── v0.0.2
│   └──── v13
│         ├── README.md
│         └── python_ast_v13.py     # PoC Compiler for paper_v13
│ 
├── docs                            # Theoretical reference (paper_v12.pdf, paper_v13.pdf) & diagrams
│   ├── binnacle                    # Personal Notes 
│   │   ├── NOTES.md
│   │   ├── ORIGINAL_README.md
│   │   └── README.md
│   └── paper
│       ├── CHANGELOG.md
│       ├── noGPT                   # Advances with no LLMs involved
│       ├── references              # Papers and References
│       ├── v0.0.1                  # Paper v12 (LLMs Involved)
│       ├── v0.0.2                  # Paper v13 (LLMs Involved)
│       └── yesGPT                  # Advances with LLMs involved
├── poc          # VPL-LLM v1-v3, Tri-Backend & ECP5 FPGA
├── examples
│   ├── v12
│   │   ├── fft8_vem.py             # 8-point FFT -> v13 IR -> Q8.8 Verilog + self-checking TB
│   │   ├── micrograd_vem.py        # Trained MLP -> VPL IR -> Q8.8 Verilog & Analog SPICE
│   │   ├── vpl_fft8_execution.gif
│   │   ├── vpl_fft8.mp4
│   │   ├── vpl_xor_execution.gif
│   │   ├── vpl_xor_execution.mp4
│   │   └── xor_vem.py              # 2-layer XOR network -> VPL IR -> Verilog & SPICE
│   └── v13
│       ├── ff8                     # 8-point FFT -> v13 IR -> Q8.8 Verilog + self-checking TB
│       ├── microgrand              # Trained MLP -> VPL IR -> Q8.8 Verilog & Analog SPICE
│       ├─── sensor_pipeline        # Unified 6-tick FFT-8 + micrograd motor fault detector in a single state vector
│       ├─── fft8_folding           # Space–Time Folding demo for FFT 
│       └─── quantum_qft            # 2-Qubit Quantum Fourier Transform
├── LICENSE.md
└── README.md
```

---

## Acknowledgments & Context

This project started from an engineering intuition sparked while reading Nielsen & Chuang (*Quantum Computation and Quantum Information*), combining a mixed software and electrical engineering background. Because formal abstract algebra and quantum mechanics are not my primary background, I used LLMs (ChatGPT in early exploration and Gemini for formalizing the state-space equations, writing the Python lowering passes, and building the hardware emitters) as a collaborative tool to turn the intuition into runnable code.

Mathematical critique, FPGA synthesis feedback (`Yosys`/`nextpnr`), and SPICE simulation insights are warmly welcomed!
