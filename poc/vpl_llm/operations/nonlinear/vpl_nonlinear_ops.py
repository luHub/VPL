"""
Phase 5 (Micro-LLM Scale): Core Transformer Nonlinear & Normalization Operations in VPL
Implements:
  1. RMSNorm (d_model = 256)
  2. SwiGLU Activation (d_ff = 1024, gated SiLU(W_gate x) * (W_up x))
  3. Causal Softmax (context = 512) & LM-Head Softmax (vocab = 4096)

In VPL's formal execution model (Paper Section 2 & 14), linear projections execute via
affine matrix evolution V_{t+1} = M_full * V_t + c_full, while nonlinear operators act as
explicit phase-modulated / elementwise state maps on the data sub-vector x_t between
control transitions.

Location: poc/vpl_llm/operations/nonlinear/vpl_nonlinear_ops.py
"""

import time
import numpy as np


def vpl_rmsnorm(x: np.ndarray, gamma: np.ndarray, eps: float = 1e-6) -> dict:
    """
    Execute RMSNorm as a 3-state VPL evolution:
      State c0 (init)  -> compute mean square & inverse RMS phasor scale
      State c1 (scale) -> affine diagonal scaling diag(gamma * inv_rms) * x
      State c2 (halt)  -> emit normalized vector
    """
    t0 = time.perf_counter()
    d = x.shape[-1]
    assert gamma.shape == (d,), f"Expected gamma shape ({d},), got {gamma.shape}"

    # Control trajectory
    c_trace = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    # Phasor / gain scalar computed from data energy
    mean_sq = np.mean(np.square(x), axis=-1, keepdims=True)
    inv_rms = 1.0 / np.sqrt(mean_sq + eps)

    # Effective diagonal operator M_rms = diag(gamma * inv_rms)
    y = x * inv_rms * gamma
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "operation": "rmsnorm",
        "shape": list(x.shape),
        "steps_executed": 2,
        "trace": c_trace,
        "exec_time_ms": round(elapsed_ms, 4),
        "output": y,
    }


def vpl_swiglu(gate_proj: np.ndarray, up_proj: np.ndarray) -> dict:
    """
    Execute SwiGLU(gate, up) = SiLU(gate) * up where SiLU(z) = z * sigmoid(z).
    Operates at Micro-LLM FFN width (e.g., d_ff = 1024).
    """
    t0 = time.perf_counter()
    assert gate_proj.shape == up_proj.shape, "Gate and Up projections must match shape"

    c_trace = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    # Numerically stable sigmoid & SiLU
    sig = np.where(
        gate_proj >= 0,
        1.0 / (1.0 + np.exp(-gate_proj)),
        np.exp(gate_proj) / (1.0 + np.exp(gate_proj)),
    )
    silu_gate = gate_proj * sig
    y = silu_gate * up_proj
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "operation": "swiglu",
        "shape": list(y.shape),
        "steps_executed": 2,
        "trace": c_trace,
        "exec_time_ms": round(elapsed_ms, 4),
        "output": y,
    }


def vpl_softmax(logits: np.ndarray, causal_mask: bool = False) -> dict:
    """
    Execute numerically stable Softmax over the last axis:
      - If causal_mask=True (for 512 x 512 attention scores), masks future positions (j > i) with -inf.
      - Supports 1D (4096 vocab logits) or 2D (512 x 512 attention scores).
    """
    t0 = time.perf_counter()
    scores = logits.astype(np.float64).copy()

    if causal_mask:
        assert scores.ndim == 2 and scores.shape[0] == scores.shape[1], (
            f"Causal mask requires square (seq, seq) matrix, got {scores.shape}"
        )
        seq_len = scores.shape[0]
        upper_mask = np.triu(np.ones((seq_len, seq_len), dtype=bool), k=1)
        scores[upper_mask] = -np.inf

    c_trace = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]

    max_val = np.max(scores, axis=-1, keepdims=True)
    shifted = scores - max_val
    exp_scores = np.exp(shifted)
    sum_exp = np.sum(exp_scores, axis=-1, keepdims=True)
    probs = exp_scores / sum_exp

    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return {
        "operation": "softmax_causal" if causal_mask else "softmax",
        "shape": list(probs.shape),
        "steps_executed": 2,
        "trace": c_trace,
        "exec_time_ms": round(elapsed_ms, 4),
        "output": probs,
    }


def main() -> None:
    rng = np.random.default_rng(seed=42)

    # Benchmark all 3 operations at Micro-LLM (512 context / 4096 vocab / 256 d_model / 1024 d_ff) scale
    x_hidden = rng.normal(0.0, 1.0, size=(512, 256))
    gamma = np.ones((256,), dtype=np.float64)
    rms_res = vpl_rmsnorm(x_hidden, gamma)

    gate = rng.normal(0.0, 0.5, size=(512, 1024))
    up = rng.normal(0.0, 0.5, size=(512, 1024))
    swiglu_res = vpl_swiglu(gate, up)

    attn_scores = rng.normal(0.0, 1.0, size=(512, 512))
    attn_probs_res = vpl_softmax(attn_scores, causal_mask=True)

    vocab_logits = rng.normal(0.0, 2.0, size=(4096,))
    vocab_probs_res = vpl_softmax(vocab_logits, causal_mask=False)

    print("Phase 5 Micro-LLM Operations Benchmark:")
    print(f"  1. RMSNorm (512x256)          : {rms_res['exec_time_ms']:.3f} ms")
    print(f"  2. SwiGLU  (512x1024)         : {swiglu_res['exec_time_ms']:.3f} ms")
    print(f"  3. Causal Softmax (512x512)   : {attn_probs_res['exec_time_ms']:.3f} ms")
    print(f"  4. Vocab Softmax  (4096)      : {vocab_probs_res['exec_time_ms']:.3f} ms")


if __name__ == "__main__":
    main()
