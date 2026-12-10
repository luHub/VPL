"""
Phase 3: Hardware IR -> Analog Conductance Crossbar SPICE Netlist Generator
Lowers hardware_ir.json into analog_ir.json and a synthesizable SPICE netlist
(matrix_vector.cir) using differential resistor/conductance pairs (G+, G-) to
realize signed matrix weights W_{r,c} < 0 and signed bias currents I_{b,r}.

Circuit Architecture (Ohm's Law + Kirchhoff's Current Law):
  - Input vector x_c is encoded as differential voltages:
        V(xp_c) = +V_unit * x_c
        V(xn_c) = -V_unit * x_c
  - Weight W_{r,c} is mapped to a differential conductance pair (G_unit = 1 / R_unit):
        If W_{r,c} >= 0: G+ = W_{r,c} * G_unit (connected xp_c -> sum_r), G- = G_min
        If W_{r,c} <  0: G- = |W_{r,c}| * G_unit (connected xn_c -> sum_r), G+ = G_min
  - Bias b_r is injected as a DC current source into virtual-ground node sum_r:
        I_{b,r} = b_r * V_unit * G_unit
  - Each row summing node sum_r is held at virtual ground (0 V) by an ideal
    transimpedance amplifier (VCCS + feedback resistor R_fb = R_unit) so that:
        V(y_r) = -R_fb * I_total_r = (sum_c W_{r,c} * x_c + b_r) * V_unit
  - Dividing V(y_r) by V_unit recovers the exact VPL numerical output y_r.

Location: poc/vpl_llm/translator/ir_to_spice.py
"""

import json
import re
import subprocess
from pathlib import Path
import numpy as np


def generate_spice_from_ir(
    ir_path: Path,
    output_dir: Path,
    v_unit: float = 0.1,
    r_unit: float = 10_000.0,
) -> tuple[Path, Path, dict]:
    """Lower hardware_ir.json into analog_ir.json and matrix_vector.cir."""
    with ir_path.open("r", encoding="utf-8") as f:
        ir = json.load(f)

    rows = ir["dimensions"]["rows"]
    cols = ir["dimensions"]["cols"]
    scale = float(ir["quantization"]["scale"])

    # Dequantize Q8.8 weights/inputs so analog conductances reflect the IR parameters
    W = np.array(ir["tensors"]["W_q"], dtype=np.float64) / scale
    x = np.array(ir["tensors"]["x_q"], dtype=np.float64) / scale
    b = np.array(ir["tensors"]["b_q"], dtype=np.float64) / scale

    g_unit = 1.0 / r_unit
    r_open = 1e12  # 1 T-Ohm open-circuit off-state resistance for differential pair

    analog_ir = {
        "ir_version": "1.0",
        "source_hardware_ir": str(ir_path.name),
        "backend": "analog_differential_crossbar",
        "dimensions": {"rows": int(rows), "cols": int(cols)},
        "electrical_scaling": {
            "v_unit_volts": v_unit,
            "r_unit_ohms": r_unit,
            "g_unit_siemens": g_unit,
            "i_unit_amps": v_unit * g_unit,
            "r_off_ohms": r_open,
        },
        "inputs": [],
        "crossbar_cells": [],
        "biases": [],
    }

    lines = [
        "* Auto-generated from hardware_ir.json (VPL Phase 3 Analog Backend)",
        "* Differential Conductance Crossbar + Virtual-Ground Transimpedance Readout",
        f"* Scaling: V_unit = {v_unit} V, R_unit = {r_unit} Ohm (G_unit = {g_unit:.6e} S)",
        "",
        "* --- Differential Input Voltage Sources ---",
    ]

    for c in range(cols):
        v_val = float(x[c]) * v_unit
        lines.append(f"Vxp_{c} xp_{c} 0 DC {v_val:.8f}")
        lines.append(f"Vxn_{c} xn_{c} 0 DC {-v_val:.8f}")
        analog_ir["inputs"].append({
            "index": c,
            "numerical_x": float(x[c]),
            "v_xp": v_val,
            "v_xn": -v_val,
        })

    lines.append("")
    lines.append("* --- Differential Conductance Crossbar Array (G+, G-) ---")
    for r in range(rows):
        for c in range(cols):
            w_val = float(W[r, c])
            if w_val > 0.0:
                r_pos = r_unit / w_val
                r_neg = r_open
            elif w_val < 0.0:
                r_pos = r_open
                r_neg = r_unit / abs(w_val)
            else:
                r_pos = r_open
                r_neg = r_open

            lines.append(f"Rgp_{r}_{c} xp_{c} sum_{r} {r_pos:.6f}")
            lines.append(f"Rgn_{r}_{c} xn_{c} sum_{r} {r_neg:.6f}")
            analog_ir["crossbar_cells"].append({
                "row": r,
                "col": c,
                "weight": w_val,
                "r_pos_ohms": r_pos,
                "r_neg_ohms": r_neg,
            })

    lines.append("")
    lines.append("* --- Bias Current Injection & Transimpedance Virtual-Ground Readout ---")
    for r in range(rows):
        # SPICE current source I <n+> <n-> DC <val> pushes current from n+ to n-.
        # Connecting from 0 to sum_r injects +I_bias into summing node sum_r.
        i_bias = float(b[r]) * v_unit * g_unit
        lines.append(f"Ib_{r} 0 sum_{r} DC {i_bias:.12e}")
        # High-gain inverting op-amp macro (gain = 1e6) with feedback resistor R_fb = R_unit
        # Forces V(sum_r) -> 0V (virtual ground) and V(y_r) = -R_unit * I_in
        # Inverting buffer Eout_r makes V(y_r) = +R_unit * I_in = y_r * V_unit
        lines.append(f"Eamp_{r} inv_y_{r} 0 0 sum_{r} 1e6")
        lines.append(f"Rfb_{r} sum_{r} inv_y_{r} {r_unit:.6f}")
        lines.append(f"Ebuf_{r} y_{r} 0 0 inv_y_{r} 1.0")
        analog_ir["biases"].append({
            "row": r,
            "numerical_b": float(b[r]),
            "i_bias_amps": i_bias,
        })

    print_nodes = " ".join(f"v(y_{r})" for r in range(rows))
    lines.extend([
        "",
        "* --- DC Operating Point Analysis ---",
        ".op",
        ".control",
        "run",
        f"print {print_nodes}",
        "quit",
        ".endc",
        ".end",
        "",
    ])

    output_dir.mkdir(parents=True, exist_ok=True)
    analog_ir_path = output_dir / "analog_ir.json"
    cir_path = output_dir / "matrix_vector.cir"

    with analog_ir_path.open("w", encoding="utf-8") as f:
        json.dump(analog_ir, f, indent=2)

    cir_path.write_text("\n".join(lines), encoding="utf-8")
    return analog_ir_path, cir_path, analog_ir


def run_ngspice_simulation(
    cir_path: Path,
    analog_ir: dict,
    output_json_path: Path,
) -> dict:
    """Execute ngspice in batch mode and convert measured node voltages back to VPL values."""
    proc = subprocess.run(
        ["ngspice", "-b", str(cir_path)],
        cwd=str(cir_path.parent),
        capture_output=True,
        text=True,
        check=True,
    )

    stdout = proc.stdout
    rows = analog_ir["dimensions"]["rows"]
    v_unit = analog_ir["electrical_scaling"]["v_unit_volts"]

    measured_voltages = []
    for r in range(rows):
        match = re.search(rf"v\(y_{r}\)\s*=\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", stdout)
        if not match:
            raise RuntimeError(
                f"Could not parse v(y_{r}) from ngspice output.\nSTDOUT:\n{stdout}\nSTDERR:\n{proc.stderr}"
            )
        measured_voltages.append(float(match.group(1)))

    output_y_float = [v / v_unit for v in measured_voltages]

    sim_result = {
        "backend": "ngspice_analog_crossbar",
        "v_unit_volts": v_unit,
        "measured_node_voltages": measured_voltages,
        "output_y_float": output_y_float,
    }

    output_json_path.parent.mkdir(parents=True, exist_ok=True)
    with output_json_path.open("w", encoding="utf-8") as f:
        json.dump(sim_result, f, indent=2)

    return sim_result


if __name__ == "__main__":
    poc_root = Path(__file__).resolve().parent.parent
    ir_in = poc_root / "programs" / "matrix_vector" / "hardware_ir.json"
    out_dir = poc_root / "programs" / "matrix_vector"
    sim_out = poc_root / "results" / "analog_simulation.json"

    _, cir_file, a_ir = generate_spice_from_ir(ir_in, out_dir)
    print(f"Generated SPICE netlist: {cir_file}")
    res = run_ngspice_simulation(cir_file, a_ir, sim_out)
    print(f"SPICE simulation complete: V(y)={res['measured_node_voltages']} -> y={res['output_y_float']}")
