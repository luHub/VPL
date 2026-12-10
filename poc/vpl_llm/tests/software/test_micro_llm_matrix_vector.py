"""
Phase 1 Scale Validation: Micro-LLM Matrix-Vector Layers (512 context / 4,096 vocab scale)
Location: poc/vpl_llm/tests/software/test_micro_llm_matrix_vector.py
"""

import numpy as np
import pytest

from poc.vpl_llm.operations.matrix_vector.micro_llm_matrix_vector import (
    build_vpl_matrix_vector_program,
    execute_sparse_vem,
)

TOLERANCE = 1e-10


@pytest.mark.parametrize(
    "layer_name,rows,cols",
    [
        ("micro_llm_qkv_proj_256x256", 256, 256),
        ("micro_llm_ffn_up_1024x256", 1024, 256),
        ("micro_llm_lm_head_4096x256", 4096, 256),
    ],
)
def test_micro_llm_layer_parity(layer_name: str, rows: int, cols: int):
    """Verify VEM sparse state evolution matches NumPy across Micro-LLM layer dimensions."""
    rng = np.random.default_rng(seed=123)
    W = rng.normal(0.0, 0.05, size=(rows, cols))
    x = rng.normal(0.0, 1.0, size=(cols,))
    b = rng.normal(0.0, 0.01, size=(rows,))

    expected_y = W @ x + b

    vpl_prog = build_vpl_matrix_vector_program(W, x, b, program_name=layer_name)
    vem_res = execute_sparse_vem(vpl_prog)

    assert vem_res["steps_executed"] == 2
    assert vem_res["trace"][-1]["halted"] is True
    assert vem_res["dimensions"]["total_state_dim"] == 3 + cols + rows
    assert np.allclose(vem_res["y_out"], expected_y, atol=TOLERANCE)
