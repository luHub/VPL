# VPL-LLM v6: Resident VRAM Vulkan/`wgpu` + Rust AVX2 Engine

**VPL-LLM v6** (`poc/vpl_llm_v6`) advances the **Vector Execution Machine (VEM)** runtime (`paper_v13.pdf`) by moving the entire offloaded transformer layer stack—including **`RMSNorm`**, **`RoPE` (with YaRN scaling)**, **VRAM KV-cache storage**, **Grouped-Query Attention (`GQA`) with online softmax**, **4-row warp-tiled `Q4_0` matrix-vector multiplication**, **fused `SwiGLU`**, and **residual vector additions**—into resident **Vulkan/`wgpu` WGSL compute shaders (`vpl_v6_core`)**.

By executing all `0 .. n_gpu_layers` inside a **single Vulkan command buffer submission** with pre-cached `wgpu::BindGroup`s, `v6` eliminates intermediate CPU↔GPU PCIe synchronization round-trips (`1` PCIe sync per token instead of `66` in `v5`), while seamlessly falling back to the hand-vectorized **x86_64 AVX2 + FMA** backend for remaining CPU layers (`n_gpu_layers .. n_layers`).

---

## Key Capabilities & Engineering Highlights

* **Full Resident VRAM Layer Execution (`gpu_backend.rs` + `ops.wgsl`):**
  * Uploads the hidden state `h_curr` to discrete GPU VRAM **once** per token, executes all offloaded transformer layers back-to-back in GDDR5 memory, and reads back `h_curr` **once** at the GPU→CPU handoff boundary.
  * Implements native WGSL compute kernels for `rms_norm`, `rope_and_kv_store` (supporting standard and YaRN RoPE), `gqa_attention` (online numerically stable softmax with per-head attention sinks and sliding-window masking), and `vec_add_inplace`.
* **4-Row Warp-Tiled `Q4_0` Shader (`q4_gemv.wgsl`):**
  * Dispatches `@workgroup_size(32, 4, 1)` (4 NVIDIA warps = 4 output rows per workgroup) and cooperatively caches `x_vec` tiles into 4 KB of `workgroup` shared memory (`shared_x`), cutting redundant global VRAM reads by 4x.
* **Zero-Allocation Command Recording:**
  * Pre-caches all 14 `wgpu::BindGroup`s per `GpuDenseLayer` at model load time and uses 256-byte aligned dynamic uniform parameter rings (`gemv_param_ring`, `op_param_ring`), eliminating per-token descriptor allocations.
* **Hybrid CPU AVX2 + `FP16` (`u16`) KV-Cache Continuation (`engine.rs`):**
  * Remaining dense or MoE layers (`n_gpu_layers .. n_layers`) and the final vocabulary `lm_head` execute on the multi-threaded Rust AVX2/FMA engine with `u16` half-precision KV storage and Section 2.4 \(C(x_t)\) early-exit gating.

---

## Directory Structure

```text
poc/vpl_llm_v6/
├── README.md                     # Documentation, benchmarks & Vulkan barrier analysis
├── bench_v6.py                   # Headless CPU vs. Resident GTX 980M benchmark suite
├── loader/
│   └── pack_q4.py                # Zero-PyTorch .safetensors -> .vplq4 quantizer (BF16, FP8, MXFP4)
├── runtime/
│   └── vpl_v6_engine.py          # Python VEM wrapper, n_gpu_layers router, KV-cache & sampler
└── vpl_v6_core/                  # Compiled PyO3 + Rust Vulkan/wgpu + AVX2 crate
    ├── Cargo.toml
    └── src/
        ├── backend.rs            # 18-byte BlockQ4 struct, VEMBackend trait & AVX2 FMA CPU kernels
        ├── gpu_backend.rs        # GpuResidentBackend (cached BindGroups & single-submit encoder)
        ├── q4_gemv.wgsl          # 4-row warp-tiled Q4_0 GEMV & fused SwiGLU compute shaders
        ├── ops.wgsl              # Resident VRAM RMSNorm, YaRN RoPE, online-softmax GQA & Add
        ├── engine.rs             # VEMv6Engine (resident GPU pass -> AVX2 CPU continuation)
        └── lib.rs                # PyO3 RustVEMv6Runtime bindings
```

---

## Verified Benchmarks (2014 ASUS ROG G751 — i7-4870HQ + GTX 980M 4 GB GDDR5)

| Model & Offload | Accelerator | Prefill (29 tok) | Decode Speed | Peak RSS RAM |
| :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B` (CPU Only)** | Intel i7-4870HQ (AVX2) | **`645 ms`** | **`45.64 tok/s`** | **`0.30 GB`** |
| **`Qwen2.5-0.5B` (24/24 GTX 980M)** | NVIDIA GeForce GTX 980M | `1,501 ms` | `13.79 tok/s` | `0.69 GB` |
| **`Qwen2.5-7B` (CPU Only)** | Intel i7-4870HQ (AVX2) | **`9,682 ms`** | **`3.20 tok/s`** | **`3.92 GB`** |
| **`Qwen2.5-7B` (22/28 GTX 980M)** | GTX 980M + i7-4870HQ Hybrid | `13,051 ms` | `2.28 tok/s` | `4.69 GB` |

### Architectural Finding: WebGPU Barrier Overhead on Maxwell (`SM_52`)
Even with all intermediate PCIe readbacks removed (`1` sync/token) and the GTX 980M locked at full `P0` boost clocks (`1037 MHz` core, `5010 MT/s` GDDR5), `wgpu`'s automatic resource-state tracker injects `vkCmdPipelineBarrier` global L2 cache flushes between dependent dispatches inside a compute pass (`~14` barriers/layer × `22` layers = `~308` pipeline drains/token). On 2014 Maxwell (`SM_52`), those L2 drains cap `wgpu` throughput at `2.28 tok/s` on `Qwen2.5-7B`—demonstrating why bare-metal CUDA (`sm_52` warp shuffles without WebGPU barrier insertion) is required to unlock the full `160 GB/s` GDDR5 bus on Maxwell hardware.

---

## Setup, Build & Run

### 1. Prerequisites
* **Proprietary NVIDIA Vulkan Driver (Linux):** Ensure `nvidia-smi` and `/etc/vulkan/icd.d/nvidia_icd.json` are active.
* **Rust & Python Virtual Environment:** Same `.venv` as `v4`/`v5` (`maturin`, `numpy`, `safetensors`, `tokenizers`, `tiktoken`).

### 2. Compile `vpl_v6_core`
From the repository root (`VPL/`):
```bash
cd poc/vpl_llm_v6/vpl_v6_core
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 RUSTFLAGS="-C target-cpu=native" maturin develop --release
cd ../../..
```

### 3. Run the Headless Benchmark Suite
```bash
python poc/vpl_llm_v6/bench_v6.py
```

