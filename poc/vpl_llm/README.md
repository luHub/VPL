# VPL-LLM: Hardware-Independent Language Model Experiment

![VPL-LLM Architecture & Cross-Backend Validation](results/vpl_llm_architecture_benchmark.png)

> **Status:** Complete Experimental Proof of Concept (Phases 1–8 Verified)  
> **Author:** Lucio Guerchi  
> **Location:** `poc/vpl_llm/`

---

## Overview

**VPL-LLM** investigates whether a miniature language model can be represented as a **VPL** program, executed by the **Vector Evolution Machine (VEM)**, and synthesized into heterogeneous hardware architectures without altering its computational semantics.

### Central Hypothesis
> *A computational model expressed in VPL is independent of the physical or software implementation used to execute it, provided each backend preserves its defined computational semantics.*

From a single VPL computational representation ($V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}$), the experiment executes and cross-validates three physical/software targets:
1. **Software Simulation** via VEM (`SciPy CSR` sparse affine evolution)
2. **Digital Hardware** via `Q8.8` fixed-point IR and synthesizable Verilog RTL (`iverilog` / `vvp`)
3. **Analog Hardware** via differential conductance crossbar netlists and circuit simulation (`ngspice`)

### Governing Principle
**One computational representation. Multiple execution implementations.**  
VPL defines the computation. VEM, Verilog, and SPICE provide alternative physical and numerical realizations.

---

## Experimental Architecture

```text
                    VPL PROGRAM
                         |
                         v
                VPL COMPILATION
                         |
                         v
                 VPL REPRESENTATION
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
           VEM       HARDWARE IR   ANALOG IR
             |           |           |
             v           v           v
          SOFTWARE    VERILOG      SPICE
          SIMULATION      |           |
                          v           v
                        FPGA       CIRCUIT
                          |           |
             +------------+-----------+
             |
             v
       RESULT COMPARISON
             |
             v
       NUMERICAL VALIDATION
```

---

## Validated Cross-Backend Results

### 1. Foundational Linear Operation ($y = Wx + b$, $2 \times 2$ Cross-Check)

| Execution Backend | Representation / Physics | Output Vector $y$ | Max Absolute Error | Acceptance Bound | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NumPy Reference** | IEEE-754 `float64` | `[0.000000, 6.000000]` | `0.00e+00` | Ground Truth | **PASS** |
| **VEM (Software)** | Sparse CSR $V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}$ | `[0.000000, 6.000000]` | `0.00e+00` | $\le 1.00 \times 10^{-6}$ | **PASS** |
| **Verilog RTL (Digital)** | Signed `Q8.8` Fixed-Point MAC (`iverilog`) | `[0.000000, 6.000000]` | `0.00e+00` | $\le 3.91 \times 10^{-3}$ (1 LSB) | **PASS** |
| **ngspice (Analog)** | Differential Conductance Crossbar (`.op`) | `[1.015e-08, 5.999973]` | `2.70e-05` | $\le 1.00 \times 10^{-4}$ | **PASS** |

### 2. Micro-LLM Scale & Self-Hosting Loop (`512` Context / `4,096` Vocab)

| Workload | Dimensions / Scale | Backend | Max Absolute Error | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Linear Projections** | `256x256`, `1024x256`, `4096x256` | VEM Sparse CSR | $\le 1.00 \times 10^{-10}$ | **PASS** |
| **Nonlinear Primitives** | `RMSNorm`, `SwiGLU`, `Softmax` (`512x256`) | VEM State Transitions | $\le 1.00 \times 10^{-10}$ | **PASS** |
| **Full Micro-Transformer** | `4` Layers, `4` Heads, `512` Ctx, `4,096` Vocab | VEM Autoregressive | $\le 1.00 \times 10^{-10}$ | **PASS** |
| **Closed-Loop VPL Synth** | Natural Language $\rightarrow$ `.vpl` $\rightarrow$ VEM Exec | Self-Hosting Micro-LLM | $\le 4.44 \times 10^{-16}$ | **PASS** |

---

## Interactive Workbench: VPL-LLM Studio (`app.py`)

`poc/vpl_llm/app.py` provides a live **Prompt-to-Silicon & Analog Crossbar** web dashboard built with Streamlit:

* **Live VEM Token Streaming:** Autoregressively streams `.vpl` code (`REGION`, `TRANSITION`, `MATMUL`, `HALT;`) from `VPLMicroTransformer` inside VEM.
* **Triple-Backend Execution:** Compiles LLM-generated VPL programs on the fly and runs them simultaneously across **VEM (`float64`)**, **Icarus Verilog (`Q8.8`)**, and **`ngspice` (Differential Crossbar)**.
* **Analog Hardware Physics Stress-Test:** Real-time sliders for **Resistor Mismatch Tolerance (`±0%` to `±20%`)** and **Op-Amp Open-Loop Gain ($10^2$ to $10^6$)** demonstrate physical circuit drift against the digital baseline.
* **Live Artifact Inspector:** Inspects the sparse VEM transition matrix $M_{\text{full}}$, `hardware_ir.json`, generated Verilog `.v` RTL, and SPICE `.cir` netlists.

```bash
# Launch VPL-LLM Studio from the repository root (VPL/)
streamlit run poc/vpl_llm/app.py
```

---

## Quick Start & CLI Verification

Run all commands from the `VPL/` repository root:

```bash
# 1. Run the complete end-to-end verification suite (Software + Verilog + SPICE + Micro-LLM + Closed-Loop Demo)
chmod +x poc/vpl_llm/run_all_tests.sh
./poc/vpl_llm/run_all_tests.sh

# 2. Or run individual phases:
python -m pytest -v poc/vpl_llm/tests/software/test_matrix_vector.py         # Phase 1: 2x2 VEM baseline
python -m pytest -v -s poc/vpl_llm/tests/digital/test_digital_matrix_vector.py # Phase 2: Icarus Verilog RTL
python -m pytest -v -s poc/vpl_llm/tests/analog/test_analog_matrix_vector.py   # Phase 3: ngspice Crossbar
python -m pytest -v poc/vpl_llm/tests/software/test_vpl_transformer.py         # Phase 6: 512/4096 Micro-LLM
python -m poc.vpl_llm.demo                                                     # Phase 8: Closed-loop VPL synthesis
```

---

## Development Roadmap Summary

* **Phase 1 — Matrix-Vector Multiplication (`y = Wx + b`):** Verified discrete-time VEM state evolution ($V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}$) and scaled to `4,096 x 256` sparse CSR operators.
* **Phase 2 — Digital Hardware Backend:** Lowered VPL programs to `hardware_ir.json` (`Q8.8` fixed-point) and generated synthesizable Verilog RTL (`vpl_to_hardware_ir.py`, `ir_to_verilog.py`).
* **Phase 3 — Analog Hardware Backend:** Mapped signed matrix weights onto differential conductance resistor pairs and simulated virtual-ground current summation in `ngspice` (`ir_to_spice.py`).
* **Phase 4 — Cross-Backend Validation:** Benchmarked accuracy, quantization bounds, and analog non-idealities in [`results/cross_backend_report.md`](results/cross_backend_report.md).
* **Phase 5 — Neural-Network Operations:** Implemented and verified `RMSNorm`, `SwiGLU`, and `Softmax` at `512 / 4,096` dimensions (`vpl_nonlinear_ops.py`).
* **Phase 6 — Miniature & Micro-Transformer:** Built the dimension-agnostic `VPLMicroTransformer` (`512` context / `4,096` vocab) and pure-NumPy domain trainer (`train.py`).
* **Phase 7 — Transformer Hardware Exploration:** Documented hybrid analog-crossbar / digital-RTL partitioning in [`results/transformer_hardware_report.md`](results/transformer_hardware_report.md).
* **Phase 8 — Self-Hosting VPL Assistant & Studio:** Demonstrated closed-loop natural-language-to-VPL synthesis in `demo.py` and the interactive `app.py` workbench.

---

## Repository Structure

```text
VPL/
├── compiler/                           # Existing VPL compilation pipeline & VEM simulator
├── hardware/                           # Reusable common IR, Verilog, and SPICE infrastructure
└── poc/
    └── vpl_llm/
        ├── README.md
        ├── app.py                      # Interactive VPL-LLM Studio (Streamlit workbench)
        ├── demo.py                     # Closed-loop self-hosting CLI demonstration
        ├── run_all_tests.sh            # Master verification runner across all phases
        ├── model/                      # Transformer specs (512/4096) & VPL domain tokenizer
        ├── reference/                  # NumPy ground truth, analytic trainer & saved weights
        ├── operations/                 # VPL matrix-vector (sparse CSR) & nonlinear ops
        ├── programs/                   # Generated hardware IR, Verilog RTL & SPICE netlists
        ├── translator/                 # VPL -> Hardware IR / Verilog / SPICE & Transformer
        ├── tests/                      # Software, digital (iverilog) & analog (ngspice) tests
        └── results/                    # Simulation outputs, reports & benchmark figures
```

---

## Technology Stack

| Layer | Tools Used |
| :--- | :--- |
| **Reference & Numerical Validation** | Python 3, NumPy, SciPy (`sparse.csr_matrix`), pytest |
| **VPL Execution** | Existing VPL Compiler & VEM Affine State Engine |
| **Digital RTL & Simulation** | Verilog-2005 (`Q8.8` fixed-point), Icarus Verilog (`iverilog` / `vvp`) |
| **Analog Circuit Simulation** | SPICE netlists, `ngspice` (DC `.op` differential crossbar analysis) |
| **Interactive Workbench** | Streamlit, Matplotlib |
