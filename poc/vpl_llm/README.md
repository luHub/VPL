# VPL-LLM: Hardware-Independent Language Model Experiment

**Status:** Proof of Concept — Validated Across Software, Digital RTL, & Analog SPICE  
**Location:** `poc/vpl_llm/`

![VPL-LLM Architecture & Cross-Backend Validation](/poc/vpl_llm/results/vpl_llm_architecture_benchmark.png)



---

## Overview

**VPL-LLM** investigates whether a miniature language model can be represented as a **VPL** program, executed by the **Vector Evolution Machine (VEM)**, and synthesized into heterogeneous hardware architectures without altering its computational semantics.

### Central Hypothesis
> *A computational model expressed in VPL is independent of the physical or software implementation used to execute it, provided each backend preserves its defined computational semantics.*

The experiment validates three execution targets from a single VPL source:
1. **Software Simulation** via VEM (`SciPy CSR` sparse affine evolution $V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}$)
2. **Digital Hardware** via `Q8.8` fixed-point Hardware IR and synthesizable Verilog RTL (`iverilog` / `vvp`)
3. **Analog Hardware** via differential conductance crossbar netlists and DC operating-point simulation (`ngspice`)

### Governing Principle
**One computational representation. Multiple execution implementations.**  
VPL defines the computation. VEM, Verilog, and SPICE provide alternative physical and numerical realizations.

---

## Empirical Cross-Backend Validation Results

### 1. Foundational Linear Operation (`y = Wx + b`)
Validated across all three execution backends using identical VPL source parameters:

| Execution Backend | Representation / Encoding | Output $y_0$ | Output $y_1$ | Max Absolute Error | Acceptance Bound | Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Python / NumPy Reference** | IEEE-754 `float64` | `0.000000` | `6.000000` | `0.00e+00` *(Baseline)* | — | **PASS** |
| **VEM Software Simulator** | Sparse Algebraic Evolution ($V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}$) | `0.000000` | `6.000000` | `0.00e+00` | `<= 1.00e-10` | **PASS** |
| **Digital RTL (`iverilog`)** | Signed 16-bit Fixed-Point (`Q8.8`, 32-bit MAC) | `0.000000` | `6.000000` | `0.00e+00` | `<= 3.91e-03` (1 LSB) | **PASS** |
| **Analog Circuit (`ngspice`)** | Differential Conductance Crossbar ($V_{\text{unit}}=0.1\text{ V}$, $R_{\text{unit}}=10\text{ k}\Omega$) | `1.015e-08` | `5.999973` | `2.70e-05` | `<= 1.00e-04` | **PASS** |

### 2. Scaled Micro-LLM & Closed-Loop Self-Hosting Synthesis (`512` Context / `4,096` Vocab)
* **Scaled Linear & Nonlinear Primitives:** Validated sparse VPL operators (`4,096 × 256` LM-Head, `1,024 × 256` FFN, `256 × 256` Q/K/V) alongside `RMSNorm`, `SwiGLU`, and causal/vocabulary `Softmax` with machine-epsilon parity (`<= 4.44e-16`).
* **Closed-Loop Self-Hosting VPL Demo (`demo.py`):** A VEM-hosted Micro-LLM autoregressively translates natural-language simulation prompts into valid `.vpl` code (`MATMUL+ADD_BIAS`, `RMSNORM`, `SWIGLU`, `SOFTMAX`), compiles them back into VPL operators, and executes them in VEM with `100%` syntactic and numerical accuracy (`MaxErr <= 4.44e-16`).

---

## Quick-Start Verification

Run all commands from the repository root (`VPL/`):

### 1. Run the Complete Automated Verification Suite (Phases 1–8)
```bash
chmod +x poc/vpl_llm/run_all_tests.sh
./poc/vpl_llm/run_all_tests.sh
```

### 2. Run Individual Phase Benchmarks
```bash
# Phase 1: Baseline 2x2 Matrix-Vector (Python Reference + VEM)
python -m poc.vpl_llm.reference.reference
python -m pytest -v poc/vpl_llm/tests/software/test_matrix_vector.py

# Phase 2: Digital Hardware Backend (VPL -> Hardware IR -> Verilog RTL)
python -m pytest -v -s poc/vpl_llm/tests/digital/test_digital_matrix_vector.py

# Phase 3: Analog Hardware Backend (VPL -> Analog IR -> ngspice Crossbar)
python -m pytest -v -s poc/vpl_llm/tests/analog/test_analog_matrix_vector.py

# Phase 5 & 6: Scaled Micro-LLM (512 Context / 4,096 Vocab) Forward & Generation
python -m pytest -v poc/vpl_llm/tests/software/test_micro_llm_matrix_vector.py
python -m pytest -v poc/vpl_llm/tests/software/test_vpl_nonlinear_ops.py
python -m pytest -v poc/vpl_llm/tests/software/test_vpl_transformer.py

# Phase 8: Closed-Loop Self-Hosting VPL Code Synthesis Demo
python -m poc.vpl_llm.demo
```

---

## Dual-Target Model Strategy

To validate exact hardware physics while demonstrating coherent autoregressive generation, VPL-LLM uses a **dimension-agnostic translator** (`translator/vpl_transformer.py`) driven by modular JSON specifications:

| Parameter | Hardware Verification Target (`8 / 32`) | Micro-LLM Target (`spec_micro_llm.json`) |
| :--- | :--- | :--- |
| **Model Type** | Decoder-only transformer | Decoder-only transformer |
| **Vocabulary** | `32` (character-level) | `4,096` (VPL domain + subword tokens) |
| **Context Length** | `8` tokens | `512` tokens |
| **Embedding Dim (`d_model`)** | `8` | `256` |
| **Transformer Blocks** | `1` | `4` |
| **Attention Heads** | `1` | `4` |
| **FFN Dimension** | `16` | `1,024` |
| **Primary Backends** | **VEM + Verilog + SPICE** | **VEM (+ Hybrid Tiled Hardware)** |

---

## Development Roadmap & Status

| Phase | Milestone | Key Deliverables | Status |
| :--- | :--- | :--- | :--- |
| **Phase 1** | Matrix-Vector Multiplication (`y = Wx + b`) | `matrix_vector.json`, `reference.py`, `micro_llm_matrix_vector.py` | **Complete** |
| **Phase 2** | Digital Hardware Backend (`Q8.8` Verilog) | `vpl_to_hardware_ir.py`, `ir_to_verilog.py`, `test_digital_matrix_vector.py` | **Complete** |
| **Phase 3** | Analog Hardware Backend (`ngspice` Crossbar) | `ir_to_spice.py`, `matrix_vector.cir`, `test_analog_matrix_vector.py` | **Complete** |
| **Phase 4** | Cross-Backend Validation Report | `results/cross_backend_report.md` | **Complete** |
| **Phase 5** | Scaled Neural-Network Operations (`512/4096`) | `operations/nonlinear/vpl_nonlinear_ops.py` (`RMSNorm`, `SwiGLU`, `Softmax`) | **Complete** |
| **Phase 6** | Micro-Transformer Execution in VEM | `model/spec_micro_llm.json`, `translator/vpl_transformer.py` | **Complete** |
| **Phase 7** | Transformer Hardware Partitioning Report | `results/transformer_hardware_report.md` | **Complete** |
| **Phase 8** | Self-Hosting VPL Simulation Assistant | `model/tokenizer.py`, `reference/train.py`, `demo.py` | **Complete** |

---

## Repository Structure

```text
VPL/
├── compiler/                           # Existing VPL compilation pipeline & VEM simulator
├── hardware/                           # Reusable common IR, Verilog, and SPICE infrastructure
└── poc/
    └── vpl_llm/
        ├── README.md                   # This documentation
        ├── run_all_tests.sh            # End-to-end verification runner (Phases 1–8)
        ├── demo.py                     # Closed-loop self-hosting VPL synthesis demo
        ├── model/
        │   ├── spec_micro_llm.json     # 512-context / 4,096-vocab Micro-LLM configuration
        │   └── tokenizer.py            # 4,096-token VPL domain tokenizer & dataset generator
        ├── operations/
        │   ├── matrix_vector/          # 2x2 algebraic VPL spec & SciPy CSR sparse operators
        │   └── nonlinear/              # Scaled RMSNorm, SwiGLU, and causal/vocab Softmax
        ├── programs/
        │   └── matrix_vector/          # Generated hardware_ir.json, analog_ir.json, .v, and .cir
        ├── reference/
        │   ├── reference.py            # Ground-truth NumPy & discrete-time VEM reference
        │   └── train.py                # Pure-NumPy Micro-LLM trainer for VPL code synthesis
        ├── translator/
        │   ├── vpl_to_hardware_ir.py   # Lowers VPL JSON -> Q8.8 fixed-point Hardware IR
        │   ├── ir_to_verilog.py        # Lowers Hardware IR -> synthesizable Verilog RTL + TB
        │   ├── ir_to_spice.py          # Lowers Hardware IR -> differential crossbar SPICE netlist
        │   └── vpl_transformer.py      # Full Micro-LLM VPL compiler & autoregressive engine
        ├── tests/
        │   ├── software/               # VEM unit & integration test suites
        │   ├── digital/                # Icarus Verilog RTL vs. VEM verification tests
        │   └── analog/                 # ngspice DC operating-point vs. VEM verification tests
        └── results/
            ├── vpl_llm_architecture_benchmark.svg
            ├── vpl_llm_architecture_benchmark.png
            ├── cross_backend_report.md
            └── transformer_hardware_report.md
```

---

## Prerequisites & Dependencies

* **Python 3.10+** with `numpy`, `scipy`, and `pytest`
* **Icarus Verilog** (`iverilog`, `vvp`) for Phase 2 digital RTL simulation (`sudo apt install -y iverilog`)
* **ngspice** for Phase 3 analog circuit simulation (`sudo apt install -y ngspice`)
