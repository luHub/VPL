"""
Phase 1 Validation Suite: Matrix-Vector Multiplication & VEM Evolution
Location: poc/vpl_llm/tests/software/test_matrix_vector.py
"""

import json
from pathlib import Path
import numpy as np
import pytest

from poc.vpl_llm.reference.reference import run_vem_affine_evolution

TOLERANCE = 1e-6
POC_ROOT = Path(__file__).resolve().parents[2]
SPEC_PATH = POC_ROOT / "operations" / "matrix_vector" / "matrix_vector.json"
VEM_PATH = POC_ROOT / "results" / "vem_execution.json"


def test_vem_algebraic_evolution():
    """Verify VEM discrete-time state evolution matches y = Wx + b."""
    assert SPEC_PATH.exists(), f"Missing VPL spec at {SPEC_PATH}"

    with SPEC_PATH.open("r", encoding="utf-8") as f:
        vpl_spec = json.load(f)

    W = np.array(vpl_spec["matrices"]["W_weights"], dtype=np.float64)
    x = np.array(vpl_spec["initial_state"]["x0"][: len(W[0])], dtype=np.float64)
    b = np.array(vpl_spec["matrices"]["b_bias"], dtype=np.float64)
    expected_y = W @ x + b

    vem_res = run_vem_affine_evolution(vpl_spec)
    actual_y = np.array(vem_res["outputs"]["y"], dtype=np.float64)

    assert vem_res["steps_executed"] == 2
    assert vem_res["trace"][-1]["halted"] is True
    assert np.allclose(actual_y, expected_y, atol=TOLERANCE), f"{actual_y} != {expected_y}"
    assert np.allclose(actual_y, [6.0, 7.5], atol=TOLERANCE)


@pytest.mark.skipif(not VEM_PATH.exists(), reason="Run reference.py first to generate vem_execution.json")
def test_exported_vem_json():
    """Validate the persisted vem_execution.json artifact and intermediate states."""
    with VEM_PATH.open("r", encoding="utf-8") as f:
        vem_data = json.load(f)

    ref_y = np.array(vem_data["reference_y"], dtype=np.float64)
    vem_y = np.array(vem_data["outputs"]["y"], dtype=np.float64)

    assert ref_y.shape == vem_y.shape
    assert np.allclose(ref_y, vem_y, atol=TOLERANCE)
    # Verify intermediate control states progressed from c_init -> c_exec -> c_halt
    assert vem_data["trace"][0]["c_t"] == [1.0, 0.0, 0.0]
    assert vem_data["trace"][1]["c_t"] == [0.0, 1.0, 0.0]
    assert vem_data["trace"][2]["c_t"] == [0.0, 0.0, 1.0]
