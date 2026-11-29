import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# ==============================================================================
# 1. VPL 2-LAYER XOR NEURAL NETWORK TRACE (X(t) = [C(t), D(t)] in R^8)
# ==============================================================================
# Control Subspace C(t) in R^3: [S0 (Layer 1), S1 (Layer 2), HALT]
# Data Subspace    D(t) in R^5: [x1, x2, h1, h2, y]
#
# Layer 1 (with ReLU Hyperplane Guards G1, G2):
#   z1 = x1 + x2 + 0      -> Guard G1: (z1 >= 0) ? ON : OFF  => h1 = max(0, z1)
#   z2 = x1 + x2 - 1      -> Guard G2: (z2 >= 0) ? ON : OFF  => h2 = max(0, z2)
# Layer 2 (Linear Output Readout):
#   y  = h1 - 2*h2 + 0

def run_vpl_xor_trace(x1: float, x2: float):
    """
    Simulates the 2-step VPL state trajectory for a single XOR input (x1, x2).
    Returns state history D(0..2), guard status, and effective 5x5 operator M_DD(t).
    """
    # t = 0: Initial state D(0) = [x1, x2, 0, 0, 0]
    d0 = np.array([x1, x2, 0.0, 0.0, 0.0], dtype=float)

    # Evaluate Layer 1 pre-activations & Hyperplane Guards G: C_p X(t) + c_p >= 0
    z1 = x1 + x2
    z2 = x1 + x2 - 1.0
    g1_on = (z1 > 0.0)   # Active positive branch
    g2_on = (z2 > 0.0)

    # Effective gated operator M_DD(0) for Layer 1 (rows h1, h2 gated by G1, G2)
    M0 = np.eye(5, dtype=float)
    c0 = np.zeros(5, dtype=float)
    if g1_on:
        M0[2, 0] = 1.0
        M0[2, 1] = 1.0
    if g2_on:
        M0[3, 0] = 1.0
        M0[3, 1] = 1.0
        c0[3] = -1.0

    d1 = M0 @ d0 + c0

    # Effective operator M_DD(1) for Layer 2 (y = h1 - 2*h2)
    M1 = np.eye(5, dtype=float)
    M1[4, 2] = 1.0
    M1[4, 3] = -2.0
    d2 = M1 @ d1

    # At t = 2 (HALT absorbing eigenstate), M_DD(2) = I_5
    M2 = np.eye(5, dtype=float)

    return {
        "inputs": (int(x1), int(x2)),
        "d_hist": [d0, d1, d2],
        "m_hist": [M0, M1, M2],
        "z": (z1, z2),
        "guards": (g1_on, g2_on),
        "y_out": int(round(d2[4]))
    }


# ==============================================================================
# 2. MATPLOTLIB ANIMATION GENERATOR
# ==============================================================================

def create_vpl_xor_animation(output_path: str = "vpl_xor_execution.gif"):
    xor_cases = [
        run_vpl_xor_trace(0.0, 0.0),
        run_vpl_xor_trace(0.0, 1.0),
        run_vpl_xor_trace(1.0, 0.0),
        run_vpl_xor_trace(1.0, 1.0),
    ]

    frames_per_step = 14
    hold_frames = 14
    frames_per_case = 2 * frames_per_step + hold_frames
    total_frames = len(xor_cases) * frames_per_case

    fig = plt.figure(figsize=(12.5, 6.8), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.1, 1.3], hspace=0.40, wspace=0.28)

    ax_ctrl = fig.add_subplot(gs[0, 0])
    ax_guard = fig.add_subplot(gs[1, 0])
    ax_data = fig.add_subplot(gs[:, 1])

    # 3-state control ring coordinates: S0 (Layer 1), S1 (Layer 2), HALT
    angles = [np.pi / 2, -np.pi / 6, -5 * np.pi / 6]
    ring_x = [np.cos(a) for a in angles]
    ring_y = [np.sin(a) for a in angles]
    state_labels = ["S0\n(Layer 1 + Guards)", "S1\n(Layer 2 Readout)", "HALT\n(P_halt = 1)"]

    def update(frame):
        ax_ctrl.clear()
        ax_guard.clear()
        ax_data.clear()

        for ax in (ax_ctrl, ax_guard, ax_data):
            ax.set_facecolor("#1e293b")
            for spine in ax.spines.values():
                spine.set_color("#475569")

        case_idx = frame // frames_per_case
        local_f = frame % frames_per_case
        trace = xor_cases[case_idx]
        x1_in, x2_in = trace["inputs"]
        z1, z2 = trace["z"]
        g1_on, g2_on = trace["guards"]

        if local_f < 2 * frames_per_step:
            step = local_f // frames_per_step
            alpha = (local_f % frames_per_step) / frames_per_step
            ease = 0.5 * (1.0 - np.cos(np.pi * alpha))
            d_curr = (1.0 - ease) * trace["d_hist"][step] + ease * trace["d_hist"][step + 1]
            active_idx = step
            phasor_angle = (1.0 - ease) * angles[step] + ease * angles[step + 1]
            phase_desc = (
                "t = 0 -> 1 : Layer 1 Parallel ReLU + Hyperplane Guards G"
                if step == 0 else
                "t = 1 -> 2 : Layer 2 Linear Projection (y = h1 - 2*h2)"
            )
        else:
            d_curr = trace["d_hist"][2]
            active_idx = 2
            phasor_angle = angles[2]
            phase_desc = f"t = 2 : HALT Eigenstate | XOR({x1_in}, {x2_in}) = {trace['y_out']}"

        fig.suptitle(
            f"Vector Phasor Language (VPL) — 2-Layer XOR Network | Input ({x1_in}, {x2_in})\n{phase_desc}",
            color="#f8fafc", fontsize=12.5, fontweight="bold", y=0.97
        )

        # --- PANEL 1: Control Subspace H_C Phasor Ring ---
        circle = plt.Circle((0, 0), 1.0, color="#475569", fill=False, linestyle="--", lw=1.2)
        ax_ctrl.add_patch(circle)
        ax_ctrl.annotate(
            "", xy=(0.80 * np.cos(phasor_angle), 0.80 * np.sin(phasor_angle)), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.5)
        )
        for idx, (rx, ry, lbl) in enumerate(zip(ring_x, ring_y, state_labels)):
            is_halt = (idx == 2 and active_idx == 2)
            is_active = (idx == active_idx)
            color = "#22c55e" if is_halt else ("#38bdf8" if is_active else "#334155")
            ax_ctrl.scatter([rx], [ry], s=320, color=color, edgecolors="#f8fafc", zorder=5)
            ax_ctrl.text(
                rx * 1.48, ry * 1.32, lbl,
                color="#e2e8f0", ha="center", va="center", fontsize=8.5, fontweight="bold"
            )

        ax_ctrl.set_xlim(-2.0, 2.0)
        ax_ctrl.set_ylim(-1.6, 1.65)
        ax_ctrl.set_xticks([])
        ax_ctrl.set_yticks([])
        ax_ctrl.set_title("1. Control Subspace H_C (3-State Ring)", color="#38bdf8", fontsize=10, fontweight="bold")

        # --- PANEL 2: ReLU Hyperplane Guards G: C_p X(t) + c_p >= 0 ---
        z_axis = np.linspace(-1.5, 2.5, 200)
        relu_curve = np.maximum(0.0, z_axis)
        ax_guard.plot(z_axis, relu_curve, color="#64748b", lw=2.0, label="ReLU(z) = max(0, z)")
        ax_guard.axvline(0.0, color="#f59e0b", linestyle="--", lw=1.2, label="Guard Boundary (z = 0)")

        # Plot Guard G1 (h1) and Guard G2 (h2) operating points
        h1_val = max(0.0, z1)
        h2_val = max(0.0, z2)
        c_g1 = "#22c55e" if g1_on else "#ef4444"
        c_g2 = "#22c55e" if g2_on else "#ef4444"

        ax_guard.scatter([z1], [h1_val], s=130, color=c_g1, edgecolors="#f8fafc", zorder=6)
        ax_guard.scatter([z2], [h2_val], s=130, marker="D", color=c_g2, edgecolors="#f8fafc", zorder=6)

        ax_guard.text(
            z1 + 0.12, h1_val + 0.22,
            f"G1 (h1): z={z1:.0f} [{'ON' if g1_on else 'OFF'}]",
            color=c_g1, fontsize=8.5, fontweight="bold"
        )
        ax_guard.text(
            z2 + 0.12, h2_val - 0.35 if z2 <= 0 else h2_val + 0.18,
            f"G2 (h2): z={z2:.0f} [{'ON' if g2_on else 'OFF'}]",
            color=c_g2, fontsize=8.5, fontweight="bold"
        )

        ax_guard.set_xlim(-1.5, 2.7)
        ax_guard.set_ylim(-0.6, 2.7)
        ax_guard.tick_params(colors="#cbd5e1", labelsize=8)
        ax_guard.set_xlabel("Pre-activation z = C_p X(t) + c_p", color="#cbd5e1", fontsize=8.5)
        ax_guard.set_ylabel("Gated Output", color="#cbd5e1", fontsize=8.5)
        ax_guard.grid(color="#334155", linestyle=":", alpha=0.7)
        ax_guard.set_title("2. Hyperplane Guards G (Piecewise Gating)", color="#f59e0b", fontsize=10, fontweight="bold")

        # --- PANEL 3: Unified Data Subspace D(t) = [x1, x2, h1, h2, y] ---
        reg_names = ["x1\n(Input)", "x2\n(Input)", "h1\n(ReLU 1)", "h2\n(ReLU 2)", "y\n(XOR Out)"]
        bar_colors = [
            "#60a5fa",
            "#60a5fa",
            "#22c55e" if g1_on else "#64748b",
            "#22c55e" if g2_on else "#64748b",
            "#22c55e" if active_idx == 2 else "#a78bfa"
        ]
        bars = ax_data.bar(range(5), d_curr, color=bar_colors, edgecolor="#f8fafc", width=0.55)
        for bar, val in zip(bars, d_curr):
            ax_data.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08,
                f"{val:.2f}",
                ha="center", va="bottom", color="#f8fafc", fontsize=9.5, fontweight="bold"
            )

        ax_data.set_ylim(0, 2.4)
        ax_data.set_xticks(range(5))
        ax_data.set_xticklabels(reg_names, color="#e2e8f0", fontsize=9, fontweight="bold")
        ax_data.tick_params(axis="y", colors="#cbd5e1")
        ax_data.set_ylabel("Register Activation Value", color="#e2e8f0", fontsize=9.5)
        ax_data.set_title("3. Data Subspace D(t) Evolution Across Truth Table", color="#34d399", fontsize=10, fontweight="bold")
        ax_data.grid(axis="y", color="#334155", linestyle=":", alpha=0.7)

    anim = FuncAnimation(fig, update, frames=total_frames, interval=75)
    anim.save(output_path, writer=PillowWriter(fps=15))
    plt.close(fig)
    print(f"[OK] Saved VPL XOR execution animation to: {output_path}")


if __name__ == "__main__":
    create_vpl_xor_animation()

