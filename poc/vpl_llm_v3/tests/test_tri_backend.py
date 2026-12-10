"""
VPL-LLM v3 — Tri-Backend Simultaneous Parity Test (VEM + Verilog + ngspice + OpenQASM 3.0)
Location: poc/vpl_llm_v3/tests/test_tri_backend.py
"""

import shutil
from pathlib import Path

import numpy as np
import pytest

from poc.vpl_llm_v3.hardware.ir_to_qasm import simulate_vpl_in_qasm_statevector
from poc.vpl_llm_v3.hardware.tiled_biased_lowering import (
    partition_biased_matrix_into_tiles,
    simulate_biased_tile_in_ngspice,
    simulate_biased_tiles_in_verilog,
)
from poc.vpl_llm_v3.loader.safetensors_to_vpl_v3 import (
    compile_matrix_to_vpl_operator_f32,
    execute_vpl_linear_f32,
    load_checkpoint_to_vpl_v3,
)

def test_tri_backend_qwen25_biased_projection_parity(tmp_path: Path):
    """
    Verify 4-way simultaneous parity on Qwen2.5-0.5B-Instruct Layer 0 biased q_proj:
      1. VEM Software (float32 sparse CSR affine operator)
      2. Digital Hardware (IEEE-1364 Verilog-2005 Q4.12 RTL via iverilog/vvp)
      3. Analog Hardware (ngspice 512-resistor differential conductance crossbar + bias current)
      4. Quantum Hardware (OpenQASM 3.0 unitary dilation statevector evolution)
    """
    if shutil.which("iverilog") is None or shutil.which("ngspice") is None:
        pytest.skip("iverilog and ngspice required on PATH for full tri-backend verification.")

    pytest.importorskip("safetensors")
    pytest.importorskip("huggingface_hub")

    bundle = load_checkpoint_to_vpl_v3("Qwen/Qwen2.5-0.5B-Instruct", max_layers=1)
    q_op = bundle["layers"][0]["q_proj"]
    W_full, b_full = q_op["W"], q_op["b"]

    rng = np.random.default_rng(77)
    x_full = rng.normal(0.0, 0.25, size=(W_full.shape[1],)).astype(np.float32)

    # Slice top-left 16x16 biased tile
    part = partition_biased_matrix_into_tiles(W_full, x_full, b=b_full, tile_size=16)
    tile_00 = [t for t in part["tiles"] if t["row_tile"] == 0 and t["col_tile"] == 0][0]
    W_16, x_16, b_16 = tile_00["W_tile"], tile_00["x_tile"], tile_00["b_tile"]

    # 1. VEM Software (FP32 sparse affine operator)
    vem_op = compile_matrix_to_vpl_operator_f32(W_16, b_16)
    y_vem = execute_vpl_linear_f32(vem_op, x_16)

    # 2. Digital Hardware (Verilog Q4.12 RTL)
    y_verilog = simulate_biased_tiles_in_verilog([tile_00], tile_size=16, work_dir=tmp_path / "ver")[0]

    # 3. Analog Hardware (ngspice biased differential crossbar)
    y_spice = simulate_biased_tile_in_ngspice(
        W_16,
        x_16,
        b_tile=b_16,
        work_dir=tmp_path / "spice",
        tile_name="tri_backend_tile_0_0",
    )

    # 4. Quantum Hardware (OpenQASM 3.0 unitary dilation statevector on 4x4 block)
    W_4, x_4, b_4 = W_16[:4, :4].astype(np.float64), x_16[:4].astype(np.float64), b_16[:4].astype(np.float64)
    qasm_res = simulate_vpl_in_qasm_statevector(W_4, x_4, b=b_4)
    y_qasm = qasm_res["y_qasm"]

    err_ver = float(np.max(np.abs(y_verilog - y_vem)))
    err_sp = float(np.max(np.abs(y_spice - y_vem)))
    y_vem_4 = execute_vpl_linear_f32(
        compile_matrix_to_vpl_operator_f32(W_16[:4, :4], b_16[:4]), x_16[:4]
    )
    err_qasm = float(np.max(np.abs(y_qasm - y_vem_4)))

    print(
        f"\n[Tri-Backend Parity: Qwen2.5-0.5B Biased q_proj] "
        f"Verilog MaxErr={err_ver:.2e} | ngspice MaxErr={err_sp:.2e} | "
        f"OpenQASM 3.0 MaxErr={err_qasm:.2e} (UnitarityErr={qasm_res['unitarity_err']:.2e})"
    )

    assert err_ver <= 2e-2
    assert err_sp <= 1e-3
    assert err_qasm <= 1e-6
    assert qasm_res["unitarity_err"] <= 1e-12
