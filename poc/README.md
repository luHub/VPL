# VPL-LLM Proof-of-Concept Suite (`v1` → `v2` → `v3`)

End-to-end implementation of Lucio Guerchi's **Vector Programming Language (VPL)** formalism (`paper_v13-2_xy1-n6.pdf`) for **zero-training LLM inference** and **multi-paradigm physical hardware lowering** across **Software (VEM)**, **Digital Silicon (Verilog RTL & Lattice ECP5 FPGA Bitstream)**, **Analog Circuits (`ngspice` Differential Conductance Crossbars)**, and **Quantum Circuits (`OpenQASM 3.0` Unitary Block Encoding)**.

---

## Architecture Overview

Every linear projection ($y = Wx + b$) and control transition is compiled into a single affine state evolution operator over a unified state vector $V_t = [c_t; x_t]$:

$$V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}, \qquad c_{t+1} = C(x_t) M c_t$$

From that single mathematical intermediate representation, `16 × 16` matrix tiles lower simultaneously onto **four execution targets**:

| Execution Target | Physical Realization | Toolchain / Simulator | Verified Parity (`Qwen2.5-0.5B q_proj`) |
| :--- | :--- | :--- | :---: |
| **VEM Runtime** | `float32` Sparse CSR State Evolution | Python / NumPy / SciPy (`FP32`) | `3.81e-06` *(vs. FP32 ref)* |
| **Digital Silicon (FPGA)** | `16 × 16` `Q7.8` Row-Serial MAC + `8N1` UART | `Yosys` + `nextpnr-ecp5` + `iverilog` | `4.90e-03` (`6.06e-03` over UART) |
| **Analog Crossbar** | `512` Differential Resistors + DC Bias Currents | `ngspice` Operating-Point Analysis | `6.87e-05` |
| **Quantum Circuit** | `2N × 2N` Unitary Block-Encoding Dilation | `OpenQASM 3.0` Statevector | `1.39e-17` *(4×4 block)* |

---

## Generational Roadmap

1. **[`poc/vpl_llm/`](vpl_llm/README.md) — VPL-LLM v1 (Custom Self-Hosting Micro-LLM, `~1.5M` params)**
   * Trained a compact GPT-style model directly on VPL syntax to emit valid `.vpl` programs and verified `2 × 2` / `4 × 4` parity across VEM, Verilog (`Q8.8`), and `ngspice`.
2. **[`poc/vpl_llm_v2/`](vpl_llm_v2/README.md) — VPL-LLM v2 (Pretrained `SmolLM2-135M-Instruct` & `16 × 16` Tiled Hardware)**
   * Zero-training `.safetensors` ingestion without PyTorch, Grouped-Query Attention (GQA), 2D RoPE phasor rotations, stateful `VPLKVCache` memory regions (`5.76 tok/s`), and `16 × 16` tiled Verilog/SPICE lowering (`414,720` tiles).
3. **[`poc/vpl_llm_v3/`](vpl_llm_v3/README.md) — VPL-LLM v3 (`Qwen2.5-0.5B-Instruct`, Dynamic \(C(x_t)\) Gating, Tri-Backend & FPGA Bitstream)**
   * Vectorized `FP32` CSR compiler with non-zero affine bias routing ($c_{\text{full}} \neq 0$, `bias norm = 235.10`).
   * **Section 2.4 Dynamic \(C(x_t)\) Condition Gating** (`runtime/dynamic_gating.py`) & live state/matrix execution visualizer (`app_v3.py` Tab 3).
   * **Tri-Backend Parity (`test_tri_backend.py`)**: Simultaneous verification across VEM, Verilog RTL, `ngspice`, and **OpenQASM 3.0** (`hardware/ir_to_qasm.py`).
   * **Virtual Lattice ECP5-85F (ULX3S) FPGA Synthesis (`hardware/synth_and_verify_fpga.py`)**: Synthesized and placed-and-routed `fpga_uart_top.v` + `vpl_biased_mac_tile_16x16.v` into a flashable bitstream (`vpl_llm_v3_ulx3s.bit`) achieving **`36.95 MHz` (`PASS at 25.00 MHz`)** using **`16` `MULT18X18D` DSP slices (`10.3%`)**, **`11,684` `LUT4`s (`14.0%`)**, and **`5,482` flip-flops (`6.6%`)**.

---

## Quick Start

```bash
# Launch the interactive multi-model VEM chat, 16x16 hardware lowering & matrix action map
streamlit run poc/vpl_llm_v3/app_v3.py

# Run 4-way simultaneous parity (VEM + Verilog + ngspice + OpenQASM 3.0)
python -m pytest -v -s poc/vpl_llm_v3/tests/test_tri_backend.py

# Run bit-by-bit 8N1 UART serial verification against the 16x16 VPL MAC tile
python -m poc.vpl_llm_v3.hardware.fpga_uart_driver
```
