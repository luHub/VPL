# VPL-LLM v5: Hybrid Vulkan/`wgpu` GPU + Rust AVX2 Inference Engine

**VPL-LLM v5** (`poc/vpl_llm_v5`) extends the **Vector Execution Machine (VEM)** runtime (`paper_v13.pdf`) with a cross-platform **Vulkan/`wgpu` WGSL compute shader backend (`vpl_gpu_core`)**, enabling hybrid VRAM + CPU layer offloading (`n_gpu_layers`) on discrete GPUs such as the **4 GB NVIDIA GeForce GTX 980M** alongside the **Intel Core i7-4870HQ** AVX2 CPU inside a 2014 ASUS ROG G751 laptop.

---

## Key Capabilities & Engineering Highlights

* **Cross-Platform Vulkan/`wgpu` Compute Backend (`gpu_backend.rs` + `q4_gemv.wgsl`):**
  * Automatically detects discrete Vulkan GPUs (`NVIDIA GeForce GTX 980M`) and uploads 18-byte `BlockQ4` weights into 20-byte (`5 × u32`) aligned GDDR5 VRAM storage buffers.
  * Unpacks 4-bit weights on-the-fly in WGSL registers with 64-thread workgroup shared-memory tree reductions.
* **Batched Command Encoders & Fused GPU `SwiGLU`:**
  * Combines `Q + K + V` projections into a single Vulkan submission (`gemv_qkv`) and fuses `Gate + Up + SiLU + Down` inside GDDR5 VRAM (`gemv_dense_ffn` + `swiglu_inplace`), eliminating intermediate CPU round-trips inside the FFN block.
  * Pre-allocates persistent VRAM scratch buffers and a 256-byte aligned uniform parameter ring at startup—boosting `Qwen2.5-0.5B` GPU throughput nearly **8x** from `1.82 tok/s` to **`14.43 tok/s`** (`1,464 ms` prefill).
* **Hybrid VRAM + CPU Execution (`n_gpu_layers`):**
  * Layers `0 .. n_gpu_layers` execute matrix projections on the GTX 980M (`160 GB/s` GDDR5), while layers `n_gpu_layers .. n_layers` seamlessly continue on the AVX2 + FMA CPU backend (`11.65 GB` peak RAM and **`6.30 tok/s`** on `gpt-oss-20B`).
* **Architectural Finding on PCIe Synchronization (Roadmap to v6):**
  * Keeping RoPE and GQA attention on the CPU requires 3 PCIe readback barriers per GPU-offloaded layer (`~210 ms/token` overhead across 22 layers), making pure AVX2 CPU (`6.30 tok/s` on `gpt-oss-20B`, `46.20 tok/s` on `Qwen2.5-0.5B`) faster than split CPU/GPU execution until RoPE, `RMSNorm`, and GQA attention are moved into resident VRAM shaders (`1` PCIe sync per token) in **VPL-LLM v6**.

---

## Directory Structure

```text
poc/vpl_llm_v5/
├── README.md                     # Documentation, benchmarks & architectural notes
├── app_v5.py                     # Streamlit Hybrid Studio UI (GTX 980M VRAM slider + telemetry)
├── bench_v5.py                   # Headless CPU vs. GTX 980M hybrid benchmark suite
├── loader/
│   └── pack_q4.py                # Zero-PyTorch .safetensors -> .vplq4 quantizer (BF16, FP8, MXFP4)
├── runtime/
│   └── vpl_hybrid_engine.py      # Python VEM wrapper, n_gpu_layers router, KV-cache & sampler
└── vpl_gpu_core/                 # Compiled PyO3 + Rust Vulkan/wgpu + AVX2 crate
    ├── Cargo.toml
    └── src/
        ├── backend.rs            # 18-byte BlockQ4 struct, VEMBackend trait & AVX2 FMA CPU kernels
        ├── gpu_backend.rs        # GpuWgpuBackend (Vulkan adapter, VRAM buffers, batched dispatch)
        ├── q4_gemv.wgsl          # WGSL compute shader for Q4_0 GEMV & fused SwiGLU
        ├── engine.rs             # VEMHybridEngine (routes LinearWeight between VRAM & AVX2 CPU)
        └── lib.rs                # PyO3 RustVEMHybridRuntime bindings
```

---

## Verified Benchmarks (2014 ASUS ROG G751 — i7-4870HQ + GTX 980M 4 GB GDDR5)

| Model & Offload | Accelerator | Prefill (29 tok) | Decode Speed | Peak RSS RAM |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B` (CPU Only)** | Intel i7-4870HQ (AVX2) | `622 ms` | **`38.60 tok/s`** | `0.30 GB` |
| **`Qwen2.5-0.5B` (Full GTX 980M)** | NVIDIA GeForce GTX 980M | `1,464 ms` | **`14.43 tok/s`** | `0.71 GB` |
| **`Qwen2.5-7B` (CPU Only)** | Intel i7-4870HQ (AVX2) | `9,229 ms` | **`2.68 tok/s`** | `3.92 GB` |
| **`Qwen2.5-7B` (22/28 GTX 980M)** | GTX 980M + i7-4870HQ Hybrid | `13,007 ms` | **`2.25 tok/s`** | `4.69 GB` |
| **`gpt-oss-20B` (CPU Only)** | Intel i7-4870HQ (AVX2) | **`3,971 ms`** | **`6.30 tok/s`** | **`11.65 GB`** |
| **`gpt-oss-20B` (7/24 GTX 980M)** | GTX 980M + i7-4870HQ Hybrid | `7,402 ms` | **`4.24 tok/s`** | `12.10 GB` |

---

## Setup, Build & Run

### 1. Prerequisites
* **Proprietary NVIDIA Vulkan Driver (Linux):** Ensure `nvidia-smi` and Vulkan ICD (`/etc/vulkan/icd.d/nvidia_icd.json`) are active (`nvidia-driver-580` on Ubuntu 26.04).
* **Rust & Python Virtual Environment:** Same `.venv` as `vpl_llm_v4` (`maturin`, `numpy`, `safetensors`, `tokenizers`, `tiktoken`, `streamlit`).

### 2. Compile `vpl_gpu_core`
From the repository root (`VPL/`):
```bash
cd poc/vpl_llm_v5/vpl_gpu_core
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 RUSTFLAGS="-C target-cpu=native" maturin develop --release
cd ../../..
```

### 3. Run the Headless Benchmark Suite
```bash
python poc/vpl_llm_v5/bench_v5.py
```

### 4. Launch VPL-LLM v5 Hybrid Studio
```bash
streamlit run poc/vpl_llm_v5/app_v5.py
```

Use the **GPU Offload Layers (4 GB VRAM Budget)** slider in the sidebar (`0` for maximum CPU speed on `gpt-oss-20B` at `6.30 tok/s`, or `22` / `7` / `10` to test hybrid GTX 980M offloading).

