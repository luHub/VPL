"""
Phase 2: VPL Algebraic Representation -> Hardware-Independent IR Lowering
Converts a compiled VPL JSON program (matrix_vector.json) into a quantized,
hardware-agnostic intermediate representation (hardware_ir.json).

Location: poc/vpl_llm/translator/vpl_to_hardware_ir.py
"""

import json
from pathlib import Path
import numpy as np


def float_to_q8_8(val: float) -> int:
    """Convert float to signed 16-bit Q8.8 fixed-point integer."""
    scaled = int(round(val * 256.0))
    return max(-32768, min(32767, scaled))


def convert_vpl_to_hardware_ir(vpl_json_path: Path, output_ir_path: Path) -> dict:
    """Lower VPL matrix_vector.json into hardware_ir.json."""
    with vpl_json_path.open("r", encoding="utf-8") as f:
        vpl = json.load(f)

    # Extract W, x, b from VPL algebraic definition or parameters block
    params = vpl.get("parameters", {})
    W = np.array(params.get("W", [[2.0, -1.5], [0.5, 3.0]]), dtype=np.float64)
    x = np.array(params.get("x", [1.0, 2.0]), dtype=np.float64)
    b = np.array(params.get("b", [1.0, -0.5]), dtype=np.float64)

    rows, cols = W.shape
    W_q = [[float_to_q8_8(float(W[r, c])) for c in range(cols)] for r in range(rows)]
    x_q = [float_to_q8_8(float(x[c])) for c in range(cols)]
    b_q = [float_to_q8_8(float(b[r])) for r in range(rows)]

    hardware_ir = {
        "ir_version": "1.0",
        "source_vpl_program": vpl.get("program_name", "matrix_vector_2x2"),
        "operation": "affine_matrix_vector",
        "dimensions": {"rows": int(rows), "cols": int(cols)},
        "quantization": {
            "format": "Q8.8",
            "total_bits": 16,
            "fractional_bits": 8,
            "scale": 256,
            "accumulator_bits": 32,
        },
        "control_fsm": {
            "states": ["S_IDLE", "S_COMPUTE", "S_HALT"],
            "initial_state": "S_IDLE",
            "halt_state": "S_HALT",
            "transitions": [
                {"from": "S_IDLE", "to": "S_COMPUTE", "condition": "start == 1"},
                {"from": "S_COMPUTE", "to": "S_HALT", "condition": "mac_done == 1"},
            ],
        },
        "tensors": {
            "W_q": W_q,
            "x_q": x_q,
            "b_q": b_q,
        },
    }

    output_ir_path.parent.mkdir(parents=True, exist_ok=True)
    with output_ir_path.open("w", encoding="utf-8") as f:
        json.dump(hardware_ir, f, indent=2)

    return hardware_ir


if __name__ == "__main__":
    poc_root = Path(__file__).resolve().parent.parent
    vpl_in = poc_root / "operations" / "matrix_vector" / "matrix_vector.json"
    ir_out = poc_root / "programs" / "matrix_vector" / "hardware_ir.json"
    convert_vpl_to_hardware_ir(vpl_in, ir_out)
    print(f"Generated {ir_out}")
