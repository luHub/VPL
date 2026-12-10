"""
Phase 5 Validation Suite: RMSNorm, SwiGLU, and Causal/Vocab Softmax at 512 / 4,096 Scale
Location: poc/vpl_llm/tests/software/test_vpl_nonlinear_ops.py
"""

import numpy as np
import pytest

from poc.vpl_llm.operations.nonlinear.vpl_nonlinear_ops import (
    vpl_rmsnorm,
    vpl_softmax,
    vpl_swiglu,
)

TOLERANCE = 1e-10


def test_rmsnorm_512x256():
    """Verify RMSNorm normalizes RMS energy to ~1.0 when gamma=1 across (512, 256)."""
    rng = np.random.default_rng(seed=7)
    x = rng.normal(2.5, 3.0, size=(512, 256))
    gamma = rng.uniform(0.5, 1.5, size=(256,))

    res = vpl_rmsnorm(x, gamma, eps=1e-6)
    y = res["output"]

    # Conventional reference calculation
    ref_y = (x / np.sqrt(np.mean(x**2, axis=-1, keepdims=True) + 1e-6)) * gamma

    assert y.shape == (512, 256)
    assert res["trace"][-1] == [0.0, 0.0, 1.0]
    assert np.allclose(y, ref_y, atol=TOLERANCE)


def test_swiglu_512x1024():
    """Verify SwiGLU(gate, up) = (gate * sigmoid(gate)) * up at Micro-LLM FFN dimensions."""
    rng = np.random.default_rng(seed=11)
    gate = rng.normal(0.0, 2.0, size=(512, 1024))
    up = rng.normal(0.0, 1.0, size=(512, 1024))

    res = vpl_swiglu(gate, up)
    y = res["output"]

    ref_y = (gate / (1.0 + np.exp(-gate))) * up

    assert y.shape == (512, 1024)
    assert np.allclose(y, ref_y, atol=TOLERANCE)


def test_causal_softmax_512x512():
    """Verify 512x512 causal attention softmax enforces strict lower-triangular probability rows."""
    rng = np.random.default_rng(seed=19)
    scores = rng.normal(0.0, 1.5, size=(512, 512))

    res = vpl_softmax(scores, causal_mask=True)
    probs = res["output"]

    assert probs.shape == (512, 512)
    # Every row must sum to 1.0
    assert np.allclose(np.sum(probs, axis=-1), np.ones(512), atol=TOLERANCE)
    # Strictly upper triangle (future tokens j > i) must be exact 0.0
    upper_entries = probs[np.triu_indices(512, k=1)]
    assert np.all(upper_entries == 0.0)


def test_vocab_softmax_4096():
    """Verify 4,096-token vocabulary softmax handles large logit shifts without overflow."""
    rng = np.random.default_rng(seed=23)
    # Add +500.0 offset to test numerical shift invariance
    logits = rng.normal(0.0, 5.0, size=(4096,)) + 500.0

    res = vpl_softmax(logits, causal_mask=False)
    probs = res["output"]

    assert probs.shape == (4096,)
    assert not np.any(np.isnan(probs))
    assert np.isclose(np.sum(probs), 1.0, atol=TOLERANCE)
    assert np.argmax(probs) == np.argmax(logits)
