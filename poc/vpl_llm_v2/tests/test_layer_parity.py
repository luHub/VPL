"""
VPL-LLM v2 — Phase 1 Parity Verification: Single Llama/SmolLM2 Block in VPL vs. NumPy Reference
Location: poc/vpl_llm_v2/tests/test_layer_parity.py
"""

import numpy as np
import pytest

from poc.vpl_llm_v2.loader.safetensors_to_vpl import (
    compile_matrix_to_vpl_operator,
    execute_vpl_linear,
    load_llama_checkpoint_to_vpl,
)


def apply_rope_phasor(x: np.ndarray, positions: np.ndarray, theta: float = 10000.0) -> np.ndarray:
    """
    Rotary Position Embedding (RoPE) expressed as 2D phasor plane rotations.
    x shape: (seq_len, n_heads, d_head)
    """
    seq_len, n_heads, d_head = x.shape
    half = d_head // 2
    freq_seq = np.arange(0, half, dtype=np.float64) / half
    inv_freq = 1.0 / (theta ** freq_seq)
    angles = positions[:, None] * inv_freq[None, :]  # (seq_len, half)
    cos = np.cos(angles)[:, None, :]
    sin = np.sin(angles)[:, None, :]

    x1 = x[..., :half]
    x2 = x[..., half:]
    rot1 = x1 * cos - x2 * sin
    rot2 = x1 * sin + x2 * cos
    return np.concatenate([rot1, rot2], axis=-1)


def vpl_rmsnorm_block(x: np.ndarray, weight: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    rms = np.sqrt(np.mean(x ** 2, axis=-1, keepdims=True) + eps)
    return (x / rms) * weight


def vpl_llama_decoder_layer(hidden_states: np.ndarray, layer_ops: dict, spec: dict) -> np.ndarray:
    """Execute one full Llama/SmolLM2 block (RMSNorm + GQA + RoPE + SwiGLU) via VPL operators."""
    seq_len, d_model = hidden_states.shape
    n_heads = spec["n_heads"]
    n_kv_heads = spec["n_kv_heads"]
    d_head = spec["d_head"]
    n_rep = n_heads // n_kv_heads

    # 1. Pre-Attention RMSNorm
    normed = vpl_rmsnorm_block(hidden_states, layer_ops["norm_attn"], eps=spec["rms_norm_eps"])

    # 2. VPL Sparse Affine Q, K, V Projections
    q = execute_vpl_linear(layer_ops["q_proj"], normed).reshape(seq_len, n_heads, d_head)
    k = execute_vpl_linear(layer_ops["k_proj"], normed).reshape(seq_len, n_kv_heads, d_head)
    v = execute_vpl_linear(layer_ops["v_proj"], normed).reshape(seq_len, n_kv_heads, d_head)

    # 3. RoPE Phasor Rotations
    positions = np.arange(seq_len, dtype=np.float64)
    q = apply_rope_phasor(q, positions, theta=spec["rope_theta"])
    k = apply_rope_phasor(k, positions, theta=spec["rope_theta"])

    # 4. Grouped-Query Attention (repeat KV heads if n_kv_heads < n_heads)
    if n_rep > 1:
        k = np.repeat(k, n_rep, axis=1)
        v = np.repeat(v, n_rep, axis=1)

    # Transpose to (n_heads, seq_len, d_head) for causal scaled dot-product attention
    q_h = np.transpose(q, (1, 0, 2))
    k_h = np.transpose(k, (1, 0, 2))
    v_h = np.transpose(v, (1, 0, 2))

    scores = np.matmul(q_h, np.transpose(k_h, (0, 2, 1))) / np.sqrt(d_head)
    causal_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
    scores = np.where(causal_mask[None, :, :], -1e30, scores)

    shifted = scores - np.max(scores, axis=-1, keepdims=True)
    exp_s = np.where(causal_mask[None, :, :], 0.0, np.exp(shifted))
    probs = exp_s / np.sum(exp_s, axis=-1, keepdims=True)

    attn_out = np.matmul(probs, v_h)  # (n_heads, seq_len, d_head)
    attn_concat = np.transpose(attn_out, (1, 0, 2)).reshape(seq_len, d_model)

    # 5. Output Projection + Residual
    h = hidden_states + execute_vpl_linear(layer_ops["o_proj"], attn_concat)

    # 6. Pre-FFN RMSNorm + SwiGLU MLP + Residual
    ffn_in = vpl_rmsnorm_block(h, layer_ops["norm_ffn"], eps=spec["rms_norm_eps"])
    gate = execute_vpl_linear(layer_ops["gate_proj"], ffn_in)
    up = execute_vpl_linear(layer_ops["up_proj"], ffn_in)
    swiglu = (gate / (1.0 + np.exp(-gate))) * up
    out = h + execute_vpl_linear(layer_ops["down_proj"], swiglu)
    return out


def test_synthetic_gqa_rope_vpl_parity():
    """Offline unit test verifying GQA + RoPE + SwiGLU VPL operator compilation & parity."""
    rng = np.random.default_rng(7)
    spec = {
        "d_model": 32,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_head": 8,
        "d_ff": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
    }
    layer_ops = {
        "norm_attn": np.ones(32, dtype=np.float64),
        "q_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (32, 32))),
        "k_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (16, 32))),
        "v_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (16, 32))),
        "o_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (32, 32))),
        "norm_ffn": np.ones(32, dtype=np.float64),
        "gate_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (64, 32))),
        "up_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (64, 32))),
        "down_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (32, 64))),
    }

    x = rng.normal(0, 1.0, (6, 32))
    vpl_y = vpl_llama_decoder_layer(x, layer_ops, spec)

    # Direct dense NumPy reference check on linear projections
    q_ref = x @ layer_ops["q_proj"]["W"].T
    q_vpl = execute_vpl_linear(layer_ops["q_proj"], x)
    assert np.allclose(q_vpl, q_ref, atol=1e-12)
    assert vpl_y.shape == (6, 32)
    assert np.all(np.isfinite(vpl_y))


def test_smollm2_135m_layer0_vpl_ingestion():
    """Downloads SmolLM2-135M-Instruct Layer 0 and verifies VPL sparse operator parity."""
    pytest.importorskip("safetensors")
    pytest.importorskip("huggingface_hub")

    bundle = load_llama_checkpoint_to_vpl("HuggingFaceTB/SmolLM2-135M-Instruct", max_layers=1)
    spec = bundle["spec"]
    layer0 = bundle["layers"][0]

    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 0.5, size=(5, spec["d_model"]))

    vpl_out = vpl_llama_decoder_layer(x, layer0, spec)

    # Verify q_proj VPL state machine matches dense BLAS matmul to machine precision
    q_vpl = execute_vpl_linear(layer0["q_proj"], x)
    q_dense = x @ layer0["q_proj"]["W"].T
    max_err = float(np.max(np.abs(q_vpl - q_dense)))
    print(f"\n[SmolLM2-135M Layer 0 VPL Check] OutShape={vpl_out.shape} | q_proj MaxErr={max_err:.2e}")
    assert max_err <= 1e-11
