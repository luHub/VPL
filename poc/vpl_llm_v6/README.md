# Vector Processing Language (VPL) — Bare-Metal Local LLM Inference Engine

**VPL-LLM** is a standalone, zero-PyTorch, zero-`llama.cpp` local Large Language Model inference engine and interactive Studio built from scratch in **Rust** and **Python**. Grounded in the **Vector Execution Machine (VEM)** formal architecture (`paper_v13.pdf`), VPL executes dense and Mixture-of-Experts (MoE) transformers directly over compact 18-byte `Q4_0` quantized weight blocks using hand-vectorized **x86_64 AVX2 + FMA** intrinsics, **FP16 (`u16`) KV-caches**, and optional **Vulkan/`wgpu`** hybrid GPU offloading.

Tested on a **late-2014 ASUS ROG G751** gaming laptop (**Intel Core i7-4870HQ @ 2.50 GHz, 4 cores, 24 GB DDR3L RAM + 4 GB NVIDIA GeForce GTX 980M**), VPL runs **20.9B-parameter reasoning models (`openai/gpt-oss-20b`)** completely offline at **`6.30 tok/s`** (`3.97 s` prompt prefill) inside **11.65 GB of system RAM**.

---

## Evolution & Architecture Milestones

| Version | Directory | Backend & Architecture Highlights |
| :--- | :--- | :--- |
| **v1 – v3** | `poc/vpl_llm_v1..v3` | Pure Python + SciPy CSR reference VEM runtime, Section 2.4 \(C(x_t)\) dynamic layer early-exit gating, and RTL Verilog hardware prototype. |
| **v4** | `poc/vpl_llm_v4` | **Production CPU Engine (`vpl_core`):** Native Rust PyO3 extension with 18-byte `BlockQ4` packing, AVX2/FMA SIMD dot-products, parallel GQA attention, `FP16` (`u16`) KV-cache, `mmap` embeddings, and Streamlit Studio (`app_v4.py`). |
| **v5** | `poc/vpl_llm_v5` | **Hybrid Vulkan/`wgpu` Offloading (`vpl_gpu_core`):** Cross-platform WGSL `Q4_0` + fused `SwiGLU` compute shaders with persistent VRAM scratch buffers and `n_gpu_layers` slider (`app_v5.py`). |
| **v6** | `poc/vpl_llm_v6` | **Resident VRAM Pipeline (`vpl_v6_core`):** Moves `RMSNorm`, `RoPE` (with YaRN), `GQA Attention` (VRAM KV-cache), and `Residual Add` into WGSL shaders with cached `BindGroup`s (`1` PCIe sync per token). |

---

## Verified Hardware Benchmarks

All measurements recorded on a **2014 ASUS ROG G751** (**Intel Core i7-4870HQ Haswell, 4 cores / 8 threads, 24 GB DDR3L-1600 @ 25.6 GB/s** + **NVIDIA GeForce GTX 980M 4 GB GDDR5 @ 160 GB/s**):

| Model | Parameters (Active) | Engine & Backend | Prefill (29 tok) | Decode Speed | Peak RSS RAM |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B`** | 0.5B Dense | v3 Python / SciPy Baseline | — | `1.61 tok/s` | ~2.50 GB |
| **`Qwen2.5-0.5B`** | 0.5B Dense | **v4/v6 Rust AVX2 + FP16 KV** | **`539 ms`** | **`46.20 tok/s`** | **`0.30 GB`** |
| **`Qwen2.5-0.5B`** | 0.5B Dense | v6 Vulkan/`wgpu` (24/24 GTX 980M) | `1,501 ms` | `13.79 tok/s` | `0.69 GB` |
| **`Qwen2.5-7B-Instruct`** | 7.6B Dense | **v4/v6 Rust AVX2 + FP16 KV** | **`9,229 ms`** | **`3.20 tok/s`** | **`3.92 GB`** |
| **`Qwen2.5-7B-Instruct`** | 7.6B Dense | v6 Vulkan/`wgpu` (22/28 GTX 980M) | `13,051 ms` | `2.28 tok/s` | `4.69 GB` |
| **`openai/gpt-oss-20b`** | 20.9B MoE (3.6B active) | v4 Initial MoE Q4 | `10,893 ms` | `5.32 tok/s` | ~16.00 GB |
| **`openai/gpt-oss-20b`** | 20.9B MoE (3.6B active) | **v4/v5 Rust AVX2 + FP16 KV** | **`3,971 ms`** | **`6.30 tok/s`** | **`11.65 GB`** |

### Key Systems Engineering Takeaways
1. **18-Byte `BlockQ4` Memory Layout:** Removing 14 bytes of struct padding per 32-weight block (`1 × f16` scale + `16 × u8` packed nibbles) reduced memory footprint by **44%** (~10 GB saved on a 20B model) and saturated ~90% of physical DDR3L bandwidth.
2. **Parallel AVX2 GQA + `FP16` (`u16`) KV-Cache:** Vectorizing query-head dot products (`_mm256_fmadd_ps`) and storing KV states in half-precision `u16` cut KV memory by 50% and eliminated long-context slowdowns.
3. **Zero-PyTorch Universal Quantizer (`pack_q4.py`):** Decodes `BF16`, `FP16`, `FP32`, `FP8 (E4M3)`, and OCP `MXFP4` `.safetensors` checkpoints directly via NumPy into aligned `.vplq4` bundles.
4. **CPU AVX2 vs. WebGPU/`wgpu` on Maxwell (`SM_52`):** While `wgpu` resident shaders (`v6`) eliminated intermediate PCIe readbacks, WebGPU's automatic per-dispatch `vkCmdPipelineBarrier` L2 flushes (`~308` pipeline drains/token) capped GTX 980M throughput at `2.28 tok/s` on `7B`—making native **AVX2 + FMA (`6.30 tok/s` on `20B`, `46.20 tok/s` on `0.5B`)** the fastest backend on Haswell + Maxwell hardware without native CUDA (`sm_52`).

---

## Quick Start

### 1. Prerequisites
* **Rust Toolchain (`rustc` / `cargo`):**
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://rustup.rs | sh
  source "\$HOME/.cargo/env"
  ```
* **Python Virtual Environment (Python 3.12+):**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install maturin numpy safetensors tokenizers tiktoken streamlit huggingface_hub
  ```

### 2. Compile the Native Rust Engine (`vpl_llm_v4` — Recommended)
From the repository root (`VPL/`):
```bash
cd poc/vpl_llm_v4/vpl_core
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 RUSTFLAGS="-C target-cpu=native" maturin develop --release
cd ../../..
```

### 3. Download & Quantize a Model Bundle (`.vplq4`)
```bash
# Example: OpenAI gpt-oss-20b (MoE + MXFP4)
hf download openai/gpt-oss-20b --local-dir ./models/gpt-oss-20b
python poc/vpl_llm_v4/loader/pack_q4.py ./models/gpt-oss-20b ./models/gpt-oss-20b-vplq4
cp ./models/gpt-oss-20b/tokenizer.json ./models/gpt-oss-20b-vplq4/
```

### 4. Launch VPL-LLM Studio
```bash
streamlit run poc/vpl_llm_v4/app_v4.py
```

---

## Formal Specification (`paper_v13.pdf`)
The runtime primitives (`affine_gemv`, `rms_norm`, `swiglu`) and dynamic layer-skipping telemetry (`eps_gate` / `min_gate_layer`) implement the **Vector Execution Machine (VEM)** formal model and **Section 2.4 \(C(x_t)\) dynamic early-exit condition** described in `paper_v13.pdf`.

