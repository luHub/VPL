# VPL-LLM v2: Pretrained 135M-Parameter LLM Ingestion & 16×16 Tiled Hardware Lowering

**Status:** Verified / Complete  
**Location:** `poc/vpl_llm_v2/`  
**Target Models:** `HuggingFaceTB/SmolLM2-135M-Instruct` (Primary) | `roneneldan/TinyStories-15M`

---

![VPL-LLM v2 Architecture & Benchmark](results/vpl_llm_v2_benchmark.png)

## Overview

**VPL-LLM v2** scales the VPL hardware-independence experiment from synthetic micro-models to **off-the-shelf, pretrained open-weights LLMs (15M–135M parameters)** without retraining.

Using zero-training `.safetensors` ingestion (`BF16` -> `FP64`), VPL-LLM v2 compiles all **30 transformer layers** of `SmolLM2-135M-Instruct`—including **Grouped-Query Attention (GQA)**, **2D RoPE phasor rotations**, and **stateful VPL KV-Cache memory regions**—into sparse affine state transitions (\(V_{t+1} = M_{\text{full}} V_t + c_{\text{full}}\)), and lowers real layer weight matrices into **`16 × 16` Verilog RTL** and **`ngspice` differential conductance crossbar** tiles.

---

## Validated Empirical Benchmarks (`SmolLM2-135M-Instruct`)

| Benchmark / Verification Target | Configuration | Measured Metric | Status |
| :--- | :--- | :--- | :--- |
| **Single-Layer VPL Ingestion** | Layer 0 `q_proj` (`576 × 576`), GQA + RoPE phasors | `MaxErr = 2.13 × 10⁻¹⁴` | **PASS** |
| **Stateful VPL KV-Cache Parity** | Incremental token-by-token vs. full sequence prefill | `MaxErr = 1.11 × 10⁻¹⁵` | **PASS** |
| **30-Layer VEM Autoregressive Chat** | Full `SmolLM2-135M-Instruct` (`49,152` BPE vocab, CPU) | `~5.76 tok/s` decode | **PASS** |
| **Digital Hardware Tile (`Verilog`)** | `16 × 16` Q4.12 fixed-point MAC tile (`iverilog` + `vvp`) | `MaxErr = 7.01 × 10⁻⁴` | **PASS** |
| **Analog Hardware Tile (`ngspice`)** | `16 × 16` 512-resistor differential conductance crossbar | `MaxErr = 1.88 × 10⁻⁵` | **PASS** |

*(See [`results/tiled_hardware_report.md`](results/tiled_hardware_report.md) for the full 30-layer tile breakdown).*

---

## Quick Start

### 1. Install Dependencies
```bash
pip install numpy scipy safetensors huggingface_hub tokenizers pytest streamlit matplotlib
# System simulators for Phase 4 hardware tiles:
# sudo apt install -y iverilog ngspice
```

### 2. Launch VPL-LLM v2 Studio (Interactive Chat + 16×16 Hardware Tile Workbench)
```bash
streamlit run poc/vpl_llm_v2/app_v2.py
```

### 3. Run Terminal Chat or Automated Parity Test Suite
```bash
# Interactive multi-turn CLI chat inside VEM
python -m poc.vpl_llm_v2.cli_chat

# Run all v2 verification tests (Layer parity, KV-Cache parity, and 16x16 Verilog/ngspice tiles)
python -m pytest -v -s poc/vpl_llm_v2/tests/
```

---

## Repository Structure

```text
poc/vpl_llm_v2/
├── README.md
├── app_v2.py                       # Interactive Streamlit Studio (30-layer VEM chat + 16x16 HW tiles)
├── cli_chat.py                     # Multi-turn ChatML terminal assistant with tok/s telemetry
├── loader/
│   └── safetensors_to_vpl.py       # Zero-training HF downloader & BF16 -> VPL sparse CSR compiler
├── runtime/
│   └── vpl_llama_engine.py         # 30-layer GQA + RoPE phasor + stateful VPLKVCache engine
├── hardware/
│   └── tiled_lowering.py           # 16x16 matrix tiler, Q4.12 Verilog RTL & ngspice crossbar emitter
├── tests/
│   ├── test_layer_parity.py        # Verifies GQA, RoPE & SmolLM2 Layer 0 VPL parity
│   ├── test_kv_cache_parity.py     # Verifies stateful VPLKVCache vs. full prefill
│   └── test_tiled_crossbar.py      # Verifies 16x16 Verilog & ngspice tiles on SmolLM2 weights
└── results/
    └── tiled_hardware_report.md    # Quantitative cross-backend & per-layer resource report
```
