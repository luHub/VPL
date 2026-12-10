"""
Phase 1 VEM Algebraic Reference & Validator for y = Wx + b
Implements the exact VEM evolution equations from the VPL paper:
  V_{t+1} = M_full * V_t + c_full
  Halt when Cp * V_t + cp == 0
  Output extraction: y = P_out * V_T

Location: poc/vpl_llm/reference/reference.py
"""

import json
from pathlib import Path
import numpy as np


def run_vem_affine_evolution(vpl_spec: dict, max_steps: int = 10) -> dict:
    """Execute the VPL program (M_full, c_full, Cp, cp, V0) through VEM dynamics."""
    V_t = np.array(vpl_spec["initial_state"]["V0"], dtype=np.float64)
    M_full = np.array(vpl_spec["matrices"]["M_full"], dtype=np.float64)
    c_full = np.array(vpl_spec["matrices"]["c_full"], dtype=np.float64)
    Cp = np.array(vpl_spec["phasor_halt"]["Cp"], dtype=np.float64)
    cp = np.array(vpl_spec["phasor_halt"]["cp"], dtype=np.float64)
    P_out = np.array(vpl_spec["projections"]["P_out"], dtype=np.float64)

    n_ctrl = vpl_spec["dimensions"]["n_ctrl"]
    trace = []

    for t in range(max_steps):
        halt_residual = Cp @ V_t + cp
        halted = bool(np.allclose(halt_residual, 0.0, atol=1e-9))

        trace.append({
            "t": t,
            "c_t": V_t[:n_ctrl].tolist(),
            "x_t": V_t[n_ctrl:].tolist(),
            "V_t": V_t.tolist(),
            "halted": halted,
        })

        if halted:
            break

        # Core VEM discrete-time evolution rule: V_{t+1} = M_full * V_t + c_full
        V_t = M_full @ V_t + c_full

    y_out = P_out @ V_t

    return {
        "program": vpl_spec["program"],
        "steps_executed": len(trace) - 1,
        "trace": trace,
        "outputs": {
            "y": y_out.tolist()
        }
    }


def main() -> None:
    poc_root = Path(__file__).resolve().parent.parent
    vpl_json_path = poc_root / "operations" / "matrix_vector" / "matrix_vector.json"

    with vpl_json_path.open("r", encoding="utf-8") as f:
        vpl_spec = json.load(f)

    # 1. Conventional NumPy reference
    W = np.array(vpl_spec["matrices"]["W_weights"], dtype=np.float64)
    x = np.array(vpl_spec["initial_state"]["x0"][:2], dtype=np.float64)
    b = np.array(vpl_spec["matrices"]["b_bias"], dtype=np.float64)
    ref_y = (W @ x + b).tolist()

    # 2. VEM state-vector evolution
    vem_result = run_vem_affine_evolution(vpl_spec)
    vem_result["reference_y"] = ref_y

    out_path = poc_root / "results" / "vem_execution.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        json.dump(vem_result, f, indent=2)

    print(f"Reference y : {ref_y}")
    print(f"VEM output y: {vem_result['outputs']['y']}")
    print(f"Saved trace to {out_path}")


if __name__ == "__main__":
    main()
