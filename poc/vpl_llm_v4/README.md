# VPL-LLM v4: Native Rust AVX2/FMA Inference Engine & Studio

**VPL-LLM v4** (`poc/vpl_llm_v4`) is a standalone, zero-PyTorch local LLM runtime built on the **Vector Execution Machine (VEM)** paradigm. By replacing Python/SciPy matrix routines with a compiled Rust core (`vpl_core`) utilizing explicit **x86_64 AVX2 + FMA intrinsics** and a compact **18-byte `Q4_0` block format**, v4 achieves up to **11.5x higher throughput** than the v3 Python baseline and enables **20B Mixture-of-Experts (`gpt-oss-20B`)** reasoning on 24 GB of system RAM.

---

## Key Capabilities

* **Zero-PyTorch Stack:** Loads `.safetensors` checkpoints (`BF16`, `FP16`, `FP32`, and OCP `MXFP4`) directly via NumPy and packs weights into compact 18-byte `BlockQ4` binary bundles (`.vplq4`).
* **Native Rust AVX2 + FMA Backend (`vpl_core`):** Custom SIMD dot-product kernels (`dot_row_q4_avx2`) with chunked `rayon` parallelism (`par_chunks_mut(64)`) and reusable zero-allocation scratch buffers.
* **Dense & Mixture-of-Experts (MoE) Support:**
  * **Dense GQA Models:** `Qwen2.5` / `Qwen2.5-Instruct` (`0.5B`, `7B`), `Mistral`, `Devstral-Small-2-24B`, and `DeepSeek-R1`.
  * **MoE Models (`FfnBlock::MoE`):** `openai/gpt-oss-20b` (`32` experts, Top-`4` active routing, YaRN RoPE scaling, per-head attention sinks, alternating `128`-token sliding-window attention, and clamped SwiGLU).
* **Persistent Multi-Turn KV-Cache & Fast Prefill:** Incremental context tracking (`cache_pos`) reuses prior turns without recomputation, while `step_no_logits` skips the 151k/201k vocabulary projection on non-final prompt tokens.
* **Section 2.4 \(C(x_t)\) Dynamic Early-Exit Telemetry:** Live runtime threshold (`set_eps_gate`) with layer-skipping metrics (`Avg Layers: X.X/N (% skipped)`) and `min_gate_layer` protection.
* **Interactive Streamlit Studio (`app_v4.py`):** Supports ChatML, Mistral `[INST]`, and OpenAI Harmony templates, KaTeX LaTeX rendering, collapsible `Reasoning Trace` expanders, and a **Fast Direct Answer** toggle.

---

## Directory Structure

```text
poc/vpl_llm_v4/
├── README.md                     # Documentation & build guide
├── app_v4.py                     # Streamlit Studio UI (KaTeX math, Harmony & telemetry)
├── loader/
│   └── pack_q4.py                # Zero-PyTorch .safetensors -> .vplq4 quantizer (BF16 & MXFP4)
├── runtime/
│   └── vpl_rust_engine.py        # Python VEM wrapper, persistent KV-cache & Top-P sampler
└── vpl_core/                     # Compiled PyO3 + Rust AVX2 crate
    ├── Cargo.toml
    └── src/
        ├── backend.rs            # 18-byte BlockQ4 struct, VEMBackend trait & AVX2 FMA kernels
        ├── engine.rs             # TransformerLayer, GQA, YaRN RoPE, Dense & MoE forward loop
        └── lib.rs                # PyO3 RustVEMRuntime bindings
```

---

## Verified Benchmarks (Intel Core i7-4870HQ @ 2.50 GHz, 4 Cores, 24 GB DDR3L)

| Model | Architecture | Bundle Size | Total RAM | Throughput | Notes |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`Qwen2.5-0.5B`** (v3 Baseline) | Dense (24L) | ~2.0 GB (FP32) | ~2.5 GB | `1.61 tok/s` | Python + SciPy CSR baseline |
| **`Qwen2.5-0.5B`** (v4 Rust Q4) | Dense (24L) | ~0.45 GB | ~1.2 GB | **`18.59 tok/s`** | **11.5x speedup** over baseline |
| **`Qwen2.5-7B-Instruct`** (v4 Rust Q4) | Dense (28L) | ~4.5 GB | ~8.5 GB | **`2.13 tok/s`** | Saturated DDR3L memory bandwidth |
| **`openai/gpt-oss-20b`** (v4 MoE Q4) | MoE (24L, 32E, Top-4) | ~11.7 GB | ~16.0 GB | **`4.59 tok/s`** | 20.9B params (~3.6B active/token) |

---

## Setup & Installation

### 1. Prerequisites
* **Rust Toolchain:** Install `rustc` and `cargo` via [rustup](https://rustup.rs):
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://rustup.rs | sh
  source "\$HOME/.cargo/env"
  ```
* **Python Virtual Environment (Python 3.12 – 3.14):**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  pip install maturin numpy safetensors tokenizers tiktoken streamlit huggingface_hub
  ```

### 2. Compile `vpl_core` with Native AVX2/FMA Optimizations
From the repository root (`VPL/`):
```bash
cd poc/vpl_llm_v4/vpl_core
PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 RUSTFLAGS="-C target-cpu=native" maturin develop --release
cd ../../..
```

Verify the compiled extension loads cleanly:
```bash
python -c "import vpl_core; print('Loaded:', vpl_core.RustVEMRuntime)"
```

---

## Packing & Running Local Models

Store raw checkpoints and packed `.vplq4` bundles in `./models/` (excluded via `.gitignore`).

### Example A: Pack `Qwen/Qwen2.5-7B-Instruct`
```bash
hf download Qwen/Qwen2.5-7B-Instruct --local-dir ./models/Qwen2.5-7B-Instruct
python poc/vpl_llm_v4/loader/pack_q4.py ./models/Qwen2.5-7B-Instruct ./models/qwen2.5-7b-vplq4
cp ./models/Qwen2.5-7B-Instruct/tokenizer.json ./models/qwen2.5-7b-vplq4/
```

### Example B: Pack `openai/gpt-oss-20b` (MoE + MXFP4)
```bash
hf download openai/gpt-oss-20b --local-dir ./models/gpt-oss-20b
python poc/vpl_llm_v4/loader/pack_q4.py ./models/gpt-oss-20b ./models/gpt-oss-20b-vplq4
cp ./models/gpt-oss-20b/tokenizer.json ./models/gpt-oss-20b-vplq4/
```

### Example C: Pack `mistralai/Devstral-Small-2-24B-Instruct-2512`
```bash
hf download mistralai/Devstral-Small-2-24B-Instruct-2512 --local-dir ./models/Devstral-Small-2-24B
python poc/vpl_llm_v4/loader/pack_q4.py ./models/Devstral-Small-2-24B ./models/devstral-24b-vplq4
cp ./models/Devstral-Small-2-24B/tokenizer.json ./models/devstral-24b-vplq4/
```

---

## Launching VPL-LLM v4 Studio

```bash
streamlit run poc/vpl_llm_v4/app_v4.py
```

### Sidebar Controls & Tuning Tips
* **CPU Threads:** Set to physical core count (`4` on Intel i7-4870HQ) for optimal `rayon` cache locality.
* **Fast Direct Answer (gpt-oss-20B):**
  * **ON:** Appends `<|channel|>final<|message|>` to skip the internal `analysis` monologue for fast responses.
  * **OFF:** Allows full step-by-step chain-of-thought reasoning inside a collapsible **Reasoning Trace** expander (recommended for multi-step algebra and coding).
* **$C(x_t)$ Gate Epsilon:** Controls Section 2.4 dynamic early-exit gating across upper layers (`min_gate_layer = 18`). Keep at `0.0000` for full-depth accuracy, or raise to `0.15`–`0.20` on dense models to skip redundant upper layers.

