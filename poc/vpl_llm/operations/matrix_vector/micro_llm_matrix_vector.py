"""
Phase 1 (Micro-LLM Scale): Parameterized Matrix-Vector VPL Builder & Sparse VEM Runner
Validates VPL algebraic state evolution at Micro-LLM layer dimensions (e.g., 4096 x 256)
using sparse matrix representation so memory stays O(nnz) instead of O(N^2).

Location: poc/vpl_llm/operations/matrix_vector/micro_llm_matrix_vector.py
"""

import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse


def build_vpl_matrix_vector_program(
    W: np.ndarray,
    x: np.ndarray,
    b: np.ndarray,
    program_name: str = "micro_llm_lm_head_4096x256",
) -> dict:
    """
    Construct a VPL algebraic tuple P = (M_full, c_full, Cp, cp, V0, P_out)
    for arbitrary layer dimensions (rows x cols) using sparse COO/CSR storage.
    """
    rows, cols = W.shape
    assert x.shape == (cols,), f"Expected x shape ({cols},), got {x.shape}"
    assert b.shape == (rows,), f"Expected b shape ({rows},), got {b.shape}"

    # State layout:
    #   Control state c_t: 3 one-hot states [c_init, c_exec, c_halt]
    #   Data state x_t:    [x (cols), y (rows)]
    n_ctrl = 3
    n_data = cols + rows
    total_dim = n_ctrl + n_data

    # Build sparse M_full of shape (total_dim, total_dim)
    row_idx = []
    col_idx = []
    values = []

    # 1. Control transitions: c_init (0) -> c_exec (1) -> c_halt (2)
    row_idx.extend([1, 2])
    col_idx.extend([0, 1])
    values.extend([1.0, 1.0])

    # 2. Input preservation: x_{t+1} = I * x_t (indices n_ctrl .. n_ctrl + cols - 1)
    for j in range(cols):
        idx = n_ctrl + j
        row_idx.append(idx)
        col_idx.append(idx)
        values.append(1.0)

    # 3. Linear weight map: y_{t+1} = W * x_t (rows at n_ctrl + cols .. total_dim - 1)
    # Vectorized index construction for fast assembly of 1M+ weights
    r_grid, c_grid = np.meshgrid(
        np.arange(n_ctrl + cols, total_dim, dtype=np.int32),
        np.arange(n_ctrl, n_ctrl + cols, dtype=np.int32),
        indexing="ij",
    )
    row_idx.extend(r_grid.ravel().tolist())
    col_idx.extend(c_grid.ravel().tolist())
    values.extend(W.ravel().tolist())

    M_full_csr = sparse.coo_matrix(
        (np.array(values, dtype=np.float64), (np.array(row_idx), np.array(col_idx))),
        shape=(total_dim, total_dim),
    ).tocsr()

    # Affine bias vector c_full
    c_full = np.zeros(total_dim, dtype=np.float64)
    c_full[n_ctrl + cols :] = b

    # Initial state V0 = [c0, x0, y0]
    V0 = np.zeros(total_dim, dtype=np.float64)
    V0[0] = 1.0  # c_init = 1
    V0[n_ctrl : n_ctrl + cols] = x

    return {
        "program": program_name,
        "dimensions": {
            "rows": int(rows),
            "cols": int(cols),
            "n_ctrl": n_ctrl,
            "n_data": n_data,
            "total_state_dim": total_dim,
            "nnz": int(M_full_csr.nnz),
        },
        "M_full_csr": M_full_csr,
        "c_full": c_full,
        "V0": V0,
        "halt_ctrl_index": 2,
        "y_slice": (n_ctrl + cols, total_dim),
    }


def execute_sparse_vem(vpl_prog: dict, max_steps: int = 10) -> dict:
    """Execute V_{t+1} = M_full * V_t + c_full using SciPy CSR sparse matrix-vector multiply."""
    M_csr = vpl_prog["M_full_csr"]
    c_full = vpl_prog["c_full"]
    V_t = vpl_prog["V0"].copy()
    halt_idx = vpl_prog["halt_ctrl_index"]
    y_start, y_end = vpl_prog["y_slice"]

    t0 = time.perf_counter()
    trace_summary = []

    for step in range(max_steps):
        halted = bool(np.isclose(V_t[halt_idx], 1.0, atol=1e-9))
        trace_summary.append({
            "t": step,
            "c_t": V_t[:3].tolist(),
            "halted": halted,
            "y_norm": float(np.linalg.norm(V_t[y_start:y_end])),
        })
        if halted:
            break
        V_t = M_csr @ V_t + c_full

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    y_out = V_t[y_start:y_end]

    return {
        "program": vpl_prog["program"],
        "dimensions": vpl_prog["dimensions"],
        "steps_executed": len(trace_summary) - 1,
        "vem_exec_time_ms": round(elapsed_ms, 4),
        "trace": trace_summary,
        "y_out": y_out,
    }


def main() -> None:
    rng = np.random.default_rng(seed=42)

    # Micro-LLM LM-Head projection dimensions:
    # Vocab = 4,096 tokens, Embedding dim (d_model) = 256 -> 1,048,576 weights
    vocab_size = 4096
    d_model = 256

    W = rng.normal(loc=0.0, scale=0.02, size=(vocab_size, d_model))
    x = rng.normal(loc=0.0, scale=1.0, size=(d_model,))
    b = rng.normal(loc=0.0, scale=0.01, size=(vocab_size,))

    # 1. Conventional NumPy reference
    t_ref0 = time.perf_counter()
    ref_y = W @ x + b
    ref_ms = (time.perf_counter() - t_ref0) * 1000.0

    # 2. Build VPL representation & run sparse VEM
    t_build0 = time.perf_counter()
    vpl_prog = build_vpl_matrix_vector_program(W, x, b, program_name="micro_llm_lm_head_4096x256")
    build_ms = (time.perf_counter() - t_build0) * 1000.0

    vem_res = execute_sparse_vem(vpl_prog)
    max_abs_err = float(np.max(np.abs(vem_res["y_out"] - ref_y)))

    # 3. Export lightweight summary report (omitting raw 1M-float dump for fast JSON I/O)
    poc_root = Path(__file__).resolve().parents[2]
    out_path = poc_root / "results" / "vem_micro_llm_4096x256.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    report = {
        "program": vem_res["program"],
        "dimensions": vem_res["dimensions"],
        "timing_ms": {
            "numpy_reference_ms": round(ref_ms, 4),
            "vpl_matrix_assembly_ms": round(build_ms, 4),
            "vem_evolution_ms": vem_res["vem_exec_time_ms"],
        },
        "validation": {
            "max_abs_error": max_abs_err,
            "passed": bool(max_abs_err < 1e-12),
            "top_5_logit_indices": np.argsort(vem_res["y_out"])[-5:][::-1].tolist(),
            "top_5_logit_values": np.sort(vem_res["y_out"])[-5:][::-1].round(6).tolist(),
        },
        "trace": vem_res["trace"],
    }

    with out_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"Micro-LLM LM-Head ({vocab_size}x{d_model} = {vocab_size * d_model:,} weights)")
    print(f"VPL Composite State Dim : {vpl_prog['dimensions']['total_state_dim']} (nnz={vpl_prog['dimensions']['nnz']:,})")
    print(f"NumPy Reference Time    : {ref_ms:.3f} ms")
    print(f"VEM Evolution Time      : {vem_res['vem_exec_time_ms']:.3f} ms")
    print(f"Max Absolute Error      : {max_abs_err:.3e}")
    print(f"Saved report to         : {out_path}")


if __name__ == "__main__":
    main()
