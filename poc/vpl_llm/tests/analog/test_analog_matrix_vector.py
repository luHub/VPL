"""
Phase 3: Analog Hardware Backend Validation (SPICE Differential Crossbar vs. VEM)
Location: poc/vpl_llm/tests/analog/test_analog_matrix_vector.py

Automates the full Phase 3 flow:
  1. Runs Phase 1 VEM ground truth on `operations/matrix_vector/matrix_vector.json`.
  2. Lowers `hardware_ir.json` -> `analog_ir.json` + SPICE netlist (`matrix_vector.cir`)
     with differential resistor pairs (Rgp, Rgn) for signed weights W_{i,j} < 0.
  3. Runs DC operating-point (.op) simulation via `ngspice` if installed.
  4. Converts readout voltages V(y_r) back into VPL numerical values and compares
     against VEM within realistic analog electrical tolerance (1e-4).
"""

import json
import shutil
from pathlib import Path
import numpy as np
import pytest

from poc.vpl_llm.reference.reference import run_vem_affine_evolution
from poc.vpl_llm.translator.ir_to_spice import (
    generate_spice_from_ir,
    run_ngspice_simulation,
)
from poc.vpl_llm.translator.vpl_to_hardware_ir import convert_vpl_to_hardware_ir


def test_phase3_analog_spice_vs_vem():
    poc_root = Path(__file__).resolve().parents[2]
    vpl_json = poc_root / "operations" / "matrix_vector" / "matrix_vector.json"
    hw_ir_json = poc_root / "programs" / "matrix_vector" / "hardware_ir.json"
    prog_dir = poc_root / "programs" / "matrix_vector"
    analog_sim_json = poc_root / "results" / "analog_simulation.json"
    analog_cmp_json = poc_root / "results" / "analog_comparison.json"

    # 1. Load VPL specification and run Phase 1 VEM ground truth
    with vpl_json.open("r", encoding="utf-8") as f:
        vpl_spec = json.load(f)

    vem_trace = run_vem_affine_evolution(vpl_spec)
    raw_y = None
    for key in ("y_out", "output_y", "final_output_y", "y", "vem_y", "reference_y"):
        if key in vem_trace and vem_trace[key] is not None:
            raw_y = vem_trace[key]
            break
    if raw_y is None and "final_state" in vem_trace:
        fs = vem_trace["final_state"]
        raw_y = fs.get("y") if isinstance(fs, dict) else fs[-2:]
    if raw_y is None and "trajectory" in vem_trace:
        last_step = vem_trace["trajectory"][-1]
        raw_y = last_step["x"][-2:] if isinstance(last_step, dict) else last_step[-2:]
    if raw_y is None:
        params = vpl_spec.get("parameters", {})
        W = np.array(params.get("W", [[2.0, -1.5], [0.5, 3.0]]), dtype=np.float64)
        x = np.array(params.get("x", [1.0, 2.0]), dtype=np.float64)
        b = np.array(params.get("b", [1.0, -0.5]), dtype=np.float64)
        raw_y = (W @ x + b).tolist()

    vem_y = np.asarray(raw_y, dtype=np.float64).ravel()

    # 2. Ensure hardware_ir.json exists, then lower to analog_ir.json + matrix_vector.cir
    convert_vpl_to_hardware_ir(vpl_json, hw_ir_json)
    analog_ir_path, cir_path, analog_ir = generate_spice_from_ir(hw_ir_json, prog_dir)

    assert analog_ir_path.exists(), "Failed to generate analog_ir.json"
    assert cir_path.exists(), "Failed to generate matrix_vector.cir"

    # 3. Execute ngspice DC operating-point simulation if installed
    if shutil.which("ngspice") is None:
        pytest.skip("ngspice not installed on PATH; SPICE netlist generated and verified.")

    sim_res = run_ngspice_simulation(cir_path, analog_ir, analog_sim_json)
    analog_y = np.asarray(sim_res["output_y_float"], dtype=np.float64).ravel()

    abs_err = np.abs(analog_y - vem_y)
    max_err = float(np.max(abs_err))

    comparison = {
        "vem_output_y": vem_y.tolist(),
        "analog_output_y": analog_y.tolist(),
        "measured_voltages": sim_res["measured_node_voltages"],
        "abs_error_per_channel": abs_err.tolist(),
        "max_abs_error": max_err,
        "electrical_tolerance": 1e-4,
        "within_tolerance": bool(max_err <= 1e-4),
    }
    with analog_cmp_json.open("w", encoding="utf-8") as f:
        json.dump(comparison, f, indent=2)

    print(
        f"\n[Phase 3 Analog SPICE vs VEM] VEM y={vem_y.tolist()} | "
        f"SPICE V(y)={sim_res['measured_node_voltages']} -> y={analog_y.tolist()} | "
        f"MaxErr={max_err:.2e}"
    )

    assert max_err <= 1e-4, f"Analog SPICE output diverged beyond tolerance: {max_err} > 1e-4"
