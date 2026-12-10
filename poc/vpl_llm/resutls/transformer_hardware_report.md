# Phase 7: Transformer Hardware Exploration & Hybrid Partitioning Report

**Experiment:** VPL-LLM Proof of Concept  
**Location:** `poc/vpl_llm/results/transformer_hardware_report.md`  
**Status:** Exploratory Architecture & Simulation Synthesis Complete

---

## 1. Executive Summary

Having validated a full decoder-only Micro-LLM (`512` context length, `4,096` vocabulary, `4` transformer blocks, `d_model = 256`, `d_ff = 1,024`) inside **VEM**—including closed-loop self-hosting synthesis where the VEM-hosted LLM generates, compiles, and verifies new `.vpl` programs—this report analyzes how the transformer's computational graph maps onto **heterogeneous digital and analog hardware**.

---

## 2. Operation-Level Hardware Partitioning

A transformer forward pass consists of dense linear projections interleaved with nonlinear normalization, gating, and attention probability operations. Based on our Phase 2 (Verilog) and Phase 3 (`ngspice`) experiments, each VPL operation maps naturally to an optimal physical domain:

| VPL Operation | Tensor Dimensions (Micro-LLM) | Optimal Hardware Domain | Physical Realization & Rationale |
| :--- | :--- | :--- | :--- |
| **`MATMUL` ($W_q, W_k, W_v, W_o$)** | `256 × 256` | **Analog Crossbar (Tiled)** | Exploits Ohm's Law & Kirchhoff's Current Law for $O(1)$ parallel MAC execution across differential conductance tiles (`16 × 16` or `32 × 32`). |
| **`MATMUL` (FFN `W_gate, W_up, W_down`)** | `1,024 × 256` / `256 × 1,024` | **Analog Crossbar (Tiled)** | Accounts for >65% of model parameters; high energy efficiency in analog weight-stationary arrays. |
| **`MATMUL` (LM-Head Projection)** | `4,096 × 256` | **Hybrid Tiled Crossbar / Digital** | Large output fan-out (`4,096` rows) benefits from tiled analog arrays with multiplexed ADC readout. |
| **`RMSNORM`** | `(512, 256)` | **Digital RTL (Verilog)** | Requires high-precision squaring, mean reduction, and reciprocal square-root ($\text{rsqrt}$); sensitive to analog offset drift. |
| **`SWIGLU`** | `(512, 1,024)` | **Digital RTL (Verilog)** | Piecewise-linear or LUT-based sigmoid approximation in Q8.8/Q4.12 fixed-point avoids analog transistor mismatch. |
| **`SOFTMAX` (Causal & Vocab)** | `(512, 512)` & `(4,096,)` | **Digital RTL (Verilog)** | Exponential dynamic range ($\exp(x - \max(x))$) exceeds practical analog voltage headroom; digital max-subtraction guarantees numerical stability. |
| **VPL Control & KV-Cache Routing** | State Vector $c_t$ | **Digital FSM + SRAM/BRAM** | Deterministic state transitions (`c_init -> c_exec -> c_halt`) and autoregressive token pointer management map directly to synchronous digital logic. |

---

## 3. Scaling & Mixed-Signal Engineering Trade-Offs

1. **Crossbar Tiling & Parasitic IR Drop:**
   * While a `2 × 2` differential crossbar (`matrix_vector.cir`) achieves `2.70e-05` accuracy in `ngspice`, monolithic `256 × 256` or `1,024 × 256` analog arrays suffer from interconnect wire resistance ($R_{\text{wire}}$) and sneak-path currents.
   * **Architectural Solution:** Lower `hardware_ir.json` into fixed-size **`16 × 16` or `32 × 32` analog crossbar tiles** and accumulate partial sums digitally in Verilog registers.
2. **ADC / DAC Conversion Boundary:**
   * Placing `RMSNorm`, `SwiGLU`, and `Softmax` in digital RTL requires Digital-to-Analog Converters (DACs) at crossbar inputs and Analog-to-Digital Converters (ADCs) at transimpedance outputs.
   * Using **8-bit input/weight quantization (`Q4.4` or `INT8`)** aligns with practical low-power SAR-ADC resolutions while keeping transformer perplexity degradation negligible.
3. **Closed-Loop Self-Hosting Implications (Phase 8):**
   * In `demo.py`, our VEM-hosted Micro-LLM achieved `100%` syntactic and numerical accuracy (`MaxErr <= 4.44e-16`) generating `MATMUL+ADD_BIAS`, `RMSNORM`, `SWIGLU`, and `SOFTMAX` programs.
   * Because the compiler lowers generated `.vpl` blocks through the exact same `hardware_ir.json` pipeline, natural-language hardware synthesis (`Prompt -> VPL -> Verilog / SPICE`) is architecturally unified.

---

## 4. Summary of Proof-of-Concept Achievements

* **Level 1 (Representability):** All core transformer primitives expressed as VPL state-transition operators without domain-specific language hacks.
* **Level 2 (Cross-Backend Equivalence):** Verified `y = Wx + b` across VEM (`0.00e+00`), Verilog (`0.00e+00`), and `ngspice` (`2.70e-05`).
* **Level 3 (Language-Model Execution & Self-Hosting):** Executed a `512 / 4,096` Micro-LLM in VEM that authors, compiles, and validates new VPL simulations end-to-end.
