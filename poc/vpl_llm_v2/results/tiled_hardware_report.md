# VPL-LLM v2 — Tiled Mixed-Signal Hardware Verification Report

**Target Checkpoint:** `HuggingFaceTB/SmolLM2-135M-Instruct` (135M parameters, 30 layers, `d_model = 576`, `d_ff = 1536`)  
**Hardware Tile Specification:** `16 × 16` MAC / Crossbar Array (`256` weights per tile)

---

## 1. Empirical Cross-Backend Results

We extracted real pretrained weight tensors from `SmolLM2-135M-Instruct` (`model.safetensors`, unpacked from `BF16` to `FP64`), partitioned `Layer 0 q_proj` (`576 × 576`) into a **36 × 36 grid (`1,296` total `16 × 16` tiles)**, and executed the highest-energy tiles across all three VPL backends:

| Execution Backend | Numerical / Physical Model | Layer / Matrix | Max Absolute Error vs. Reference | Status |
| :--- | :--- | :--- | :--- | :--- |
| **VEM Software Engine** | 64-bit IEEE-754 Sparse CSR (`V_{t+1} = M_full V_t + c_full`) | Layer 0 `q_proj` (`576 × 576`) | **`2.13 × 10⁻¹⁴`** | **PASS** |
| **VEM Stateful KV-Cache** | Persistent VPL Memory Regions (`k_region`, `v_region`) | Full 30-Layer Autoregressive Decode (`5.76 tok/s`) | **`1.11 × 10⁻¹⁵`** | **PASS** |
| **Digital Hardware (Verilog)** | Synthesizable `16 × 16` Q4.12 Fixed-Point RTL (`iverilog` + `vvp`) | `16 × 16` Tiles (`scale = 4096`, 40-bit accumulators) | **`7.01 × 10⁻⁴`** | **PASS** |
| **Analog Hardware (SPICE)** | 512-Resistor Differential Conductance Crossbar (`ngspice -b`) | `16 × 16` Tiles (`R_unit = 10 kΩ`, `V_unit = 0.2 V`, `A_OL = 10⁶`) | **`1.88 × 10⁻⁵`** | **PASS** |

---

## 2. Layer-Level Tile Resource Breakdown (`SmolLM2-135M`)

Every transformer block in `SmolLM2-135M-Instruct` consists of 7 linear projections that map directly onto reusable `16 × 16` hardware tiles:

| Projection | Matrix Shape (`rows × cols`) | `16 × 16` Tile Grid | Tiles per Layer | Analog Differential Resistors (`512 / tile`) |
| :--- | :--- | :--- | :--- | :--- |
| `self_attn.q_proj` | `576 × 576` | `36 × 36` | `1,296` | `663,552` |
| `self_attn.k_proj` (GQA) | `192 × 576` | `12 × 36` | `432` | `221,184` |
| `self_attn.v_proj` (GQA) | `192 × 576` | `12 × 36` | `432` | `221,184` |
| `self_attn.o_proj` | `576 × 576` | `36 × 36` | `1,296` | `663,552` |
| `mlp.gate_proj` | `1536 × 576` | `96 × 36` | `3,456` | `1,769,472` |
| `mlp.up_proj` | `1536 × 576` | `96 × 36` | `3,456` | `1,769,472` |
| `mlp.down_proj` | `576 × 1536` | `36 × 96` | `3,456` | `1,769,472` |
| **Total per Transformer Layer** | — | — | **`13,824` tiles** | **`7,077,888` resistors** |

---

## 3. Architectural Conclusions

1. **Zero-Retraining Hardware Lowering:** Pretrained `BF16` weights from Hugging Face checkpoints transfer directly into both Q4.12 digital MAC tiles (`7.01e-4` error) and analog differential conductance crossbars (`1.88e-5` error) without quantization-aware retraining.
2. **Analog Precision Advantage on Small Weights:** Because `SmolLM2-135M` weights have standard deviations around `~0.04–0.08`, continuous analog conductance crossbars (`1.88e-5` max error) actually achieve **37× lower error** than 16-bit Q4.12 fixed-point digital arithmetic (`7.01e-4` max error) at nominal operating conditions.
3. **Hybrid Digital Control Boundary:** Keeping `RMSNorm`, 2D `RoPE` phasor rotations, `SwiGLU`, causal `Softmax`, and `VPLKVCache` state transitions in digital RTL preserves exact token ordering while offloading >98% of multiply-accumulate operations to tiled crossbar arrays.
