"""
VPL-LLM v2 — Phase 4 Verification: 16x16 Tiled Verilog RTL & ngspice Crossbar Lowering
Location: poc/vpl_llm_v2/tests/test_tiled_crossbar.py
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from poc.vpl_llm_v2.hardware.tiled_lowering import (
    partition_matrix_into_tiles,
    verify_tiled_layer_projection,
)
from poc.vpl_llm_v2.loader.safetensors_to_vpl import load_llama_checkpoint_to_vpl


def test_matrix_tile_partition_reconstruction():
    """Verify non-divisible matrix dimensions pad and reassemble cleanly into 16x16 tiles."""
    rng = np.random.default_rng(11)
    W = rng.normal(0, 0.5, size=(37, 50))
    x = rng.normal(0, 0.5, size=(50,))

    part = partition_matrix_into_tiles(W, x, tile_size=16)
    assert part["tile_grid"] == [3, 4]
    assert part["total_tiles"] == 12

    y_accum = np.zeros(3 * 16, dtype=np.float64)
    for t in part["tiles"]:
        r0 = t["row_tile"] * 16
        y_accum[r0 : r0 + 16] += t["W_tile"] @ t["x_tile"]

    assert np.allclose(y_accum[:37], W @ x, atol=1e-13)


def test_smollm2_135m_q_proj_16x16_hardware_tiles():
    """
    Lower SmolLM2-135M-Instruct Layer 0 q_proj (576x576 -> 1,296 tiles of 16x16)
    into Q4.12 Verilog RTL and ngspice differential conductance crossbars.
    """
    if shutil.which("iverilog") is None or shutil.which("ngspice") is None:
        pytest.skip("iverilog and ngspice required on PATH for full tiled hardware test.")

    pytest.importorskip("safetensors")
    pytest.importorskip("huggingface_hub")

    bundle = load_llama_checkpoint_to_vpl("HuggingFaceTB/SmolLM2-135M-Instruct", max_layers=1)
    W_q = bundle["layers"][0]["q_proj"]["W"]  # (576, 576)

    rng = np.random.default_rng(99)
    x = rng.normal(0.0, 0.25, size=(W_q.shape[1],))

    work_dir = Path("poc/vpl_llm_v2/results/pytest_tiled_smollm2")
    report = verify_tiled_layer_projection(
        W_q,
        x,
        work_dir=work_dir,
        tile_size=16,
        max_analog_tiles=4,
        max_verilog_tiles=16,
    )

    print(
        f"\n[SmolLM2-135M 16x16 Tiled Hardware] Grid={report['tile_grid']} ({report['total_tiles']} tiles) | "
        f"Verilog Tile MaxErr={report['verilog_max_tile_err']:.2e} | "
        f"ngspice Tile MaxErr={report['analog_max_tile_err']:.2e}"
    )

    # Q4.12 LSB = 1/4096 = 2.44e-4; 16-tap accumulation error bounded well under 2e-3
    assert report["verilog_max_tile_err"] <= 2e-3
    # Analog crossbar error bounded well under 1e-3
    assert report["analog_max_tile_err"] <= 1e-3
