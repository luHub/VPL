"""
VPL-LLM v3 — Phase 2 & 3 Verification Suite
Location: poc/vpl_llm_v3/tests/test_v3_parity.py

Verifies:
1. FP32 affine bias vector mapping (c_full != 0) parity against NumPy reference.
2. FP32 VPL KV-cache incremental decoding parity against full-sequence recomputation.
3. Live Qwen/Qwen2.5-0.5B-Instruct Layer 0 FP32 + bias ingestion from Hugging Face.
"""

import numpy as np
import pytest

from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import (
    compile_matrix_to_vpl_operator_f32,
    execute_vpl_linear_f32,
    load_checkpoint_to_vpl_v3,
)
from poc.vpl_llm_v3.runtime.vpl_v3_engine import VPLV3Engine


def _build_synthetic_qwen_bundle(seed: int = 123) -> dict:
    """Create a lightweight 2-layer synthetic GQA + QKV-bias bundle for fast unit tests."""
    rng = np.random.default_rng(seed)
    d_model = 64
    n_heads = 4
    n_kv_heads = 2
    d_head = 16
    d_ff = 128
    vocab_size = 256

    spec = {
        "repo_id": "synthetic/qwen2.5-v3-unit",
        "vocab_size": vocab_size,
        "context_length": 128,
        "d_model": d_model,
        "n_layers": 2,
        "n_heads": n_heads,
        "n_kv_heads": n_kv_heads,
        "d_head": d_head,
        "d_ff": d_ff,
        "rope_theta": 1000000.0,
        "rms_norm_eps": 1e-6,
        "tie_word_embeddings": True,
        "dtype": "float32",
        "active_bias_projections": 6,
    }

    def rand_w(r: int, c: int) -> np.ndarray:
        return rng.normal(0.0, 0.08, size=(r, c)).astype(np.float32)

    def rand_b(r: int) -> np.ndarray:
        return rng.normal(0.0, 0.05, size=(r,)).astype(np.float32)

    tok_emb = rand_w(vocab_size, d_model)
    norm_final = np.ones(d_model, dtype=np.float32)

    layers = []
    for idx in range(2):
        layers.append(
            {
                "layer_idx": idx,
                "norm_attn": np.ones(d_model, dtype=np.float32),
                "q_proj": compile_matrix_to_vpl_operator_f32(rand_w(n_heads * d_head, d_model), rand_b(n_heads * d_head)),
                "k_proj": compile_matrix_to_vpl_operator_f32(rand_w(n_kv_heads * d_head, d_model), rand_b(n_kv_heads * d_head)),
                "v_proj": compile_matrix_to_vpl_operator_f32(rand_w(n_kv_heads * d_head, d_model), rand_b(n_kv_heads * d_head)),
                "o_proj": compile_matrix_to_vpl_operator_f32(rand_w(d_model, n_heads * d_head), None),
                "norm_ffn": np.ones(d_model, dtype=np.float32),
                "gate_proj": compile_matrix_to_vpl_operator_f32(rand_w(d_ff, d_model), None),
                "up_proj": compile_matrix_to_vpl_operator_f32(rand_w(d_ff, d_model), None),
                "down_proj": compile_matrix_to_vpl_operator_f32(rand_w(d_model, d_ff), None),
            }
        )

    return {
        "spec": spec,
        "tokenizer_path": "",
        "tok_emb": tok_emb,
        "norm_final": norm_final,
        "lm_head": compile_matrix_to_vpl_operator_f32(tok_emb, None),
        "layers": layers,
    }


def test_fp32_affine_bias_operator_parity():
    """Verify non-zero bias vector c_full in FP32 VPL evolution matches W @ x + b."""
    rng = np.random.default_rng(7)
    W = rng.normal(0.0, 0.5, size=(32, 48)).astype(np.float32)
    b = rng.normal(0.0, 0.25, size=(32,)).astype(np.float32)
    x = rng.normal(0.0, 1.0, size=(6, 48)).astype(np.float32)

    op = compile_matrix_to_vpl_operator_f32(W, b)
    assert op["has_bias"] is True
    assert op["M_full"].dtype == np.float32

    vpl_y = execute_vpl_linear_f32(op, x)
    ref_y = x @ W.T + b[None, :]

    max_err = float(np.max(np.abs(vpl_y - ref_y)))
    print(f"\n[VPL v3 FP32 Affine Bias Parity] MaxErr={max_err:.2e}")
    assert max_err <= 1e-5


def test_v3_kv_cache_incremental_parity():
    """Verify token-by-token FP32 KV-cache decoding matches full-sequence recomputation."""
    bundle = _build_synthetic_qwen_bundle()
    engine = VPLV3Engine(bundle, max_cache_len=64)

    tokens = [4, 19, 87, 12, 201, 55, 9]

    # 1. Full sequence recomputation without cache
    full_logits = engine.forward_step(tokens, use_cache=False)

    # 2. Prefill first 4 tokens, then decode remaining 3 tokens incrementally via VPL KV-Cache
    engine.reset_cache()
    _ = engine.forward_step(tokens[:4], use_cache=True)
    inc_logits = None
    for tok in tokens[4:]:
        inc_logits = engine.forward_step([tok], use_cache=True)

    assert engine.kv_cache.seq_len == len(tokens)
    max_err = float(np.max(np.abs(full_logits - inc_logits)))
    print(f"\n[VPL v3 FP32 KV-Cache Parity] Full vs. Incremental MaxErr={max_err:.2e}")
    assert max_err <= 1e-5


def test_qwen25_05b_layer0_fp32_bias_ingestion():
    """Download Qwen/Qwen2.5-0.5B-Instruct Layer 0 and verify non-zero QKV biases in VEM."""
    pytest.importorskip("safetensors")
    pytest.importorskip("huggingface_hub")

    bundle = load_checkpoint_to_vpl_v3("Qwen/Qwen2.5-0.5B-Instruct", max_layers=1)
    spec = bundle["spec"]
    layer0 = bundle["layers"][0]

    assert spec["d_model"] == 896
    assert layer0["q_proj"]["has_bias"] is True
    assert layer0["k_proj"]["has_bias"] is True
    assert layer0["v_proj"]["has_bias"] is True

    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.25, size=(4, spec["d_model"])).astype(np.float32)

    q_vpl = execute_vpl_linear_f32(layer0["q_proj"], x)
    q_ref = x @ layer0["q_proj"]["W"].T + layer0["q_proj"]["b"][None, :]
    max_err = float(np.max(np.abs(q_vpl - q_ref)))

    print(
        f"\n[Qwen2.5-0.5B Layer 0 VPL Check] Shape={q_vpl.shape} | "
        f"BiasNorm={np.linalg.norm(layer0['q_proj']['b']):.4f} | MaxErr={max_err:.2e}"
    )
    assert max_err <= 1e-5
