# VPL-LLM: Hardware-Independent Language Model Experiment

**Status:** Experimental / Proof of Concept  

---

## Overview

**VPL-LLM** investigates whether a miniature language model can be represented as a **VPL** program, executed by the **Vector Evolution Machine (VEM)**, and synthesized into heterogeneous hardware architectures without altering its computational semantics.

### Central Hypothesis

> *A computational model expressed in VPL is independent of the physical or software implementation used to execute it, provided each backend preserves its defined computational semantics.*

The experiment evaluates three execution targets from a single VPL source:

1. **Software Simulation** via VEM
2. **Digital Hardware** via Verilog RTL and FPGA synthesis
3. **Analog Hardware** via SPICE netlists and circuit simulation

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

## Dual-Target Model Strategy

To validate exact hardware physics while demonstrating genuine autoregressive language generation, VPL-LLM uses a **dimension-agnostic translator** (`transformer_to_vpl.py`) driven by two JSON configurations:

| Parameter | `spec_hw_verify.json` (Hardware Target) | `spec_micro_llm.json` (Software / Capable Target) |
| :--- | :--- | :--- |
| **Model Type** | Decoder-only transformer | Decoder-only transformer |
| **Vocabulary** | `32` (character-level) | `4,096` (subword BPE) |
| **Context Length** | `8` tokens | `512` tokens |
| **Embedding Dim (`d_model`)** | `8` | `128` – `256` |
| **Transformer Blocks** | `1` | `4` |
| **Attention Heads** | `1` | `4` |
| **FFN Dimension** | `16` | `512` – `1,024` |
| **Primary Backends** | **VEM + Verilog + SPICE** | **VEM (+ Tiled Verilog)** |
| **Objective** | Cycle-accurate & circuit-level cross-validation | Coherent domain generation & VPL code synthesis |

---

## Development Roadmap

### Phase 1 — Matrix-Vector Multiplication ($y = Wx + b$)
Establish the foundational linear operation in VPL and verify numerical parity between Python (NumPy) and VEM.
* **Deliverables:** `matrix_vector.vpl`, `matrix_vector.json`, `reference.py`, `vem_execution.json`, `test_matrix_vector.py`
* **Acceptance Criteria:** VEM matches reference output within floating-point tolerance; intermediate states are inspectable.

### Phase 2 — Digital Hardware Backend
Lower `matrix_vector.json` into a quantized `hardware_ir.json` and generate synthesizable Verilog RTL.
* **Deliverables:** `hardware_ir.json`, `matrix_vector.v`, `matrix_vector_tb.v`, `digital_simulation.json`
* **Acceptance Criteria:** Digital simulation matches VEM within fixed-point quantization bounds; control dependencies are preserved. *(Future: Yosys FPGA synthesis & timing analysis).*

### Phase 3 — Analog Hardware Backend
Map weights to conductance parameters and generate SPICE netlists for weighted current/voltage summation.
* **Deliverables:** `analog_ir.json`, `matrix_vector.cir`, `analog_simulation.json`, `analog_comparison.json`
* **Acceptance Criteria:** Electrical outputs map back to VPL numerical values; noise sensitivity, thermal drift, and scaling limits are documented.

### Phase 4 — Cross-Backend Validation
Execute identical inputs across Python, VEM, Verilog, and SPICE to benchmark precision, latency, and resource trade-offs.
* **Deliverable:** `cross_backend_report.md`

### Phase 5 — Neural-Network Operations
Extend VPL and backend lowering to composable primitives: vector/bias addition, matrix multiplication, nonlinear activations, normalization (`LayerNorm`/`RMSNorm`), and `Softmax`.
* **Deliverables:** `operations/`, `operation_tests/`, `operation_validation.md`

### Phase 6 — Miniature & Micro-Transformer
Express and execute a full autoregressive transformer in VPL:
1. **Hardware Verification Tier (`8 / 32`):** Validate every layer in VEM against a Python reference on narrow deterministic tasks (e.g., arithmetic or structured key-value syntax).
2. **Micro-LLM Tier (`512 / 4,096`):** Scale configuration parameters to execute coherent multi-step generation in VEM.
* **Deliverables:** `spec_hw_verify.json`, `spec_micro_llm.json`, `model_weights.json`, `transformer_vpl.json`, `vpl_transformer.py`, `transformer_tests.py`

### Phase 7 — Transformer Hardware Exploration
Lower transformer blocks into hybrid digital/analog hardware representations—routing dense matrix multiplications to analog crossbars while keeping `Softmax`, normalization, and control flow in digital RTL.
* **Deliverable:** `transformer_hardware_report.md`

### Phase 8 — Self-Hosting VPL Simulation Assistant *(Future Extension)*
Fine-tune the `512 / 4,096` Micro-LLM on synthetic `(prompt -> .vpl)` pairs so a VPL-hosted language model can author, compile, and verify new VPL simulations in a closed loop.

---

## Repository Structure

`poc/vpl_llm/` consumes the existing `compiler/` and `hardware/` infrastructure without duplicating core compiler or simulator code.

```text
VPL/
├── compiler/                   # Existing VPL compilation pipeline & VEM simulator
├── hardware/                   # Reusable common IR, Verilog, and SPICE infrastructure
└── poc/
    └── vpl_llm/
        ├── README.md
        ├── demo.py             # End-to-end demonstration runner
        ├── model/              # Transformer specs (8/32 & 512/4096) and vocabularies
        ├── reference/          # Conventional Python/NumPy reference & training scripts
        ├── operations/         # Individual neural-network operations in VPL
        ├── programs/           # Compiled VPL representations (matrix_vector, transformer)
        ├── translator/         # Dimension-agnostic transformer_to_vpl.py
        ├── tests/              # Software, digital, analog, and cross-backend test suites
        └── results/            # Simulation outputs, logs, and validation reports
```

---

## Technology Stack

| Layer | Candidate Tools |
| :--- | :--- |
| **Reference & Validation** | Python, NumPy, pytest |
| **VPL Execution** | Existing VPL Compiler & VEM Simulator |
| **Digital RTL & Synthesis** | Verilog, Icarus Verilog / Verilator, Yosys |
| **Analog Circuit Simulation** | SPICE netlists, ngspice |

---

## Success Criteria

1. **Level 1 — Representability:** Core neural-network operations are expressed using existing VPL primitives without transformer-specific language hacks.
2. **Level 2 — Cross-Backend Equivalence:** VEM, Verilog, and SPICE execute the same VPL program within documented numerical and electrical tolerances.
3. **Level 3 — Autoregressive Execution:** Both the hardware-verification transformer (`8/32`) and Micro-LLM (`512/4,096`) generate tokens autoregressively through VPL, with meaningful transformer sub-blocks synthesized to hardware.
