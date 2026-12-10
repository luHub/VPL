"""
VPL-LLM v2 — Phase 2 Verification: Incremental VPL KV-Cache vs. Full-Sequence Recomputation
Location: poc/vpl_llm_v2/tests/test_kv_cache_parity.py
"""

import numpy as np

from poc.vpl_llm_v2.loader.safetensors_to_vpl import compile_matrix_to_vpl_operator
from poc.vpl_llm_v2.runtime.vpl_llama_engine import VPLLlamaEngine


def _build_synthetic_llama_bundle(seed: int = 123) -> dict:
    rng = np.random.default_rng(seed)
    spec = {
        "repo_id": "synthetic-gqa-llama",
        "vocab_size": 64,
        "context_length": 32,
        "d_model": 32,
        "n_layers": 2,
        "n_heads": 4,
        "n_kv_heads": 2,
        "d_head": 8,
        "d_ff": 64,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
        "tie_word_embeddings": True,
    }
    tok_emb = rng.normal(0, 0.2, (64, 32))
    layers = []
    for idx in range(2):
        layers.append({
            "layer_idx": idx,
            "norm_attn": rng.uniform(0.8, 1.2, 32),
            "q_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (32, 32))),
            "k_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (16, 32))),
            "v_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (16, 32))),
            "o_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (32, 32))),
            "norm_ffn": rng.uniform(0.8, 1.2, 32),
            "gate_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (64, 32))),
            "up_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (64, 32))),
            "down_proj": compile_matrix_to_vpl_operator(rng.normal(0, 0.1, (32, 64))),
        })

    return {
        "spec": spec,
        "tokenizer_path": "",
        "tok_emb": tok_emb,
        "norm_final": np.ones(32, dtype=np.float64),
        "lm_head": compile_matrix_to_vpl_operator(tok_emb),
        "layers": layers,
    }


def test_vpl_kv_cache_matches_full_recomputation():
    """
    Verify that feeding tokens incrementally via persistent VPL KV-cache regions
    produces identical logits to full-sequence recomputation (atol <= 1e-12).
    """
    bundle = _build_synthetic_llama_bundle()
    engine = VPLLlamaEngine(bundle, max_cache_len=32)

    prompt = [3, 17, 42, 8, 29, 51]

    # 1. Full sequence prefill in one shot
    engine.reset_cache()
    logits_full = engine.forward_step(prompt)

    # 2. Incremental token-by-token execution using VPL KV-Cache regions
    engine.reset_cache()
    logits_inc = None
    for tid in prompt:
        logits_inc = engine.forward_step([tid])

    max_err = float(np.max(np.abs(logits_full - logits_inc)))
    print(f"\n[VPL KV-Cache Parity] Prefill vs. Token-by-Token MaxErr={max_err:.2e}")
    assert max_err <= 1e-12
    assert engine.kv_cache.seq_len == len(prompt)
