"""
Phase 6 Validation Suite: Full VPL Micro-Transformer Forward Pass & Autoregressive Generation
Location: poc/vpl_llm/tests/software/test_vpl_transformer.py
"""

import json
from pathlib import Path
import numpy as np

from poc.vpl_llm.translator.vpl_transformer import VPLMicroTransformer

POC_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = POC_ROOT / "model" / "spec_micro_llm.json"


def test_micro_llm_forward_parity_and_generation():
    """Verify full 4-layer 512/4096 Micro-LLM matches NumPy reference and generates tokens."""
    assert SPEC_PATH.exists(), f"Missing spec file at {SPEC_PATH}"
    with SPEC_PATH.open("r", encoding="utf-8") as f:
        spec = json.load(f)

    model = VPLMicroTransformer.from_random_weights(spec, seed=99, compile_vpl=True)
    # 4 layers * 7 linear ops + 1 lm_head = 29 compiled VPL sparse matrix programs
    assert len(model.vpl_programs) == spec["n_layers"] * 7 + 1

    prompt = [5, 19, 255, 1024, 4095]
    vpl_out = model.forward_vpl(prompt)
    ref_logits = model.forward_reference_numpy(prompt)

    assert vpl_out["logits"].shape == (spec["vocab_size"],)
    assert np.isclose(np.sum(vpl_out["probs"]), 1.0, atol=1e-10)
    assert np.allclose(vpl_out["logits"], ref_logits, atol=1e-10)

    gen = model.generate(prompt, max_new_tokens=3, temperature=0.0)
    assert len(gen["new_tokens"]) == 3
    assert len(gen["generated_ids"]) == len(prompt) + 3
    assert all(0 <= tok < spec["vocab_size"] for tok in gen["new_tokens"])
