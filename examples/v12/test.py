import cmath
import math
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter


# ==============================================================================
# 1. VPL 8-POINT FFT SIMULATION & OPERATOR BUILDER
# ==============================================================================

def bit_reverse_indices(n: int):
    bits = int(math.log2(n))
    return [int(f"{i:0{bits}b}"[::-1], 2) for i in range(n)]


def run_vpl_fft8_trace(signal: np.ndarray):
    """Returns data states D(0..3), control states C(0..3), and 8x8 matrices M_DD(0..3)."""
    perm = bit_reverse_indices(8)
    d_state = signal[perm].astype(np.complex128)

    d_history = [d_state.copy()]
    c_history = [np.array([1.0, 0.0, 0.0, 0.0], dtype=float)]
    m_history = []

    for stage in range(3):
        m = 1 << (stage + 1)
        half_m = m // 2
        M_stage = np.zeros((8, 8), dtype=np.complex128)

        for k in range(0, 8, m):
            for j in range(half_m):
                u, v = k + j, k + j + half_m
                w = cmath.exp(-2j * cmath.pi * j / m)
                M_stage[u, u] = 1.0
                M_stage[u, v] = w
                M_stage[v, u] = 1.0
                M_stage[v, v] = -w

        m_history.append(M_stage)
        d_state = M_stage @ d_state
        d_history.append(d_state.copy())

        c_next = np.zeros(4, dtype=float)
        c_next[stage + 1] = 1.0
        c_history.append(c_next)

    # At t = 3 (HALT absorbing eigenstate), M_DD = I_8
    m_history.append(np.eye(8, dtype=np.complex128))
    return d_history, c_history, m_history


# ==============================================================================
# 2. MATPLOTLIB ANIMATION GENERATOR
# ==============================================================================

def create_vpl_fft_animation(output_path: str = "vpl_fft8_execution.gif"):
    # Composite test signal: DC(1.0) + cos(2*pi*1*n/8) + 0.5*sin(2*pi*2*n/8)
    n = np.arange(8)
    x_in = 1.0 + np.cos(2 * np.pi * 1 * n / 8) + 0.5 * np.sin(2 * np.pi * 2 * n / 8)
    d_hist, c_hist, m_hist = run_vpl_fft8_trace(x_in)

    frames_per_step = 16
    hold_frames = 14
    total_frames = 3 * frames_per_step + hold_frames

    fig = plt.figure(figsize=(12, 6.5), dpi=120)
    fig.patch.set_facecolor("#0f172a")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.0, 1.35], hspace=0.38, wspace=0.28)

    ax_ctrl = fig.add_subplot(gs[0, 0])
    ax_mat = fig.add_subplot(gs[1, 0])
    ax_data = fig.add_subplot(gs[:, 1])

    stage_titles = [
        "t = 0 -> 1 : Stage 0 (Stride 1, W_8^0)",
        "t = 1 -> 2 : Stage 1 (Stride 2, W_8^0, W_8^2)",
        "t = 2 -> 3 : Stage 2 (Stride 4, W_8^0..W_8^3)",
        "t = 3 : HALT Eigenstate (M_CC * e_halt = e_halt)"
    ]

    # Ring coordinates for 4 one-hot control states
    angles = [np.pi / 2, 0.0, -np.pi / 2, np.pi]
    ring_x = [np.cos(a) for a in angles]
    ring_y = [np.sin(a) for a in angles]
    state_labels = ["S0\n(Stage 0)", "S1\n(Stage 1)", "S2\n(Stage 2)", "HALT\n(P_halt=1)"]

    def update(frame):
        ax_ctrl.clear()
        ax_mat.clear()
        ax_data.clear()

        for ax in (ax_ctrl, ax_mat, ax_data):
            ax.set_facecolor("#1e293b")
            for spine in ax.spines.values():
                spine.set_color("#475569")

        if frame < 3 * frames_per_step:
            step = frame // frames_per_step
            alpha = (frame % frames_per_step) / frames_per_step
            # Smooth ease-in-out interpolation
            ease = 0.5 * (1 - np.cos(np.pi * alpha))
            d_curr = (1 - ease) * d_hist[step] + ease * d_hist[step + 1]
            m_curr = np.abs(m_hist[step])
            active_idx = step
            title_str = stage_titles[step]
            phasor_angle = (1 - ease) * angles[step] + ease * angles[step + 1]
            if step == 2:
                # Rotate clockwise smoothly from -pi/2 to -pi (= +pi)
                phasor_angle = -np.pi / 2 - ease * (np.pi / 2)
        else:
            d_curr = d_hist[3]
            m_curr = np.abs(m_hist[3])
            active_idx = 3
            title_str = stage_titles[3]
            phasor_angle = angles[3]

        fig.suptitle(
            f"Vector Phasor Language (VPL) — 8-Point FFT Execution\n{title_str}",
            color="#f8fafc", fontsize=13, fontweight="bold", y=0.97
        )

        # --- PANEL 1: Control Subspace H_C Phasor Ring ---
        circle = plt.Circle((0, 0), 1.0, color="#475569", fill=False, linestyle="--", lw=1.2)
        ax_ctrl.add_patch(circle)
        ax_ctrl.annotate(
            "", xy=(0.82 * np.cos(phasor_angle), 0.82 * np.sin(phasor_angle)), xytext=(0, 0),
            arrowprops=dict(arrowstyle="->", color="#38bdf8", lw=2.5)
        )
        for idx, (rx, ry, lbl) in enumerate(zip(ring_x, ring_y, state_labels)):
            is_halt = (idx == 3 and active_idx == 3)
            is_active = (idx == active_idx)
            color = "#22c55e" if is_halt else ("#38bdf8" if is_active else "#334155")
            ax_ctrl.scatter([rx], [ry], s=320, color=color, edgecolors="#f8fafc", zorder=5)
            ax_ctrl.text(
                rx * 1.42, ry * 1.35, lbl,
                color="#e2e8f0", ha="center", va="center", fontsize=8.5, fontweight="bold"
            )

        ax_ctrl.set_xlim(-1.85, 1.85)
        ax_ctrl.set_ylim(-1.65, 1.65)
        ax_ctrl.set_xticks([])
        ax_ctrl.set_yticks([])
        ax_ctrl.set_title("1. Control Subspace H_C (Phasor Ring)", color="#38bdf8", fontsize=10, fontweight="bold")

        # --- PANEL 2: Block-Diagonal Sparsity M_DD ---
        ax_mat.imshow(m_curr, cmap="viridis", vmin=0, vmax=1.2)
        ax_mat.set_xticks(range(8))
        ax_mat.set_yticks(range(8))
        ax_mat.tick_params(colors="#cbd5e1", labelsize=8)
        ax_mat.set_title("2. Parallel Operator |M_DD| = M0 (+) M1 (+) M2 (+) M3", color="#a78bfa", fontsize=10, fontweight="bold")

        # --- PANEL 3: Data Subspace D(t) Spectrum Evolution ---
        mags = np.abs(d_curr)
        bars = ax_data.bar(
            range(8), mags,
            color="#38bdf8" if active_idx < 3 else "#22c55e",
            edgecolor="#f8fafc", width=0.6
        )
        for idx, (bar, val) in enumerate(zip(bars, d_curr)):
            ax_data.text(
                bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.25,
                f"{val.real:.2f}{val.imag:+.2f}j",
                ha="center", va="bottom", color="#f8fafc", fontsize=8
            )

        ax_data.set_ylim(0, 9.5)
        ax_data.set_xticks(range(8))
        ax_data.set_xticklabels(
            [f"D[{i}]\n(X[{i}])" if active_idx == 3 else f"D[{i}]" for i in range(8)],
            color="#e2e8f0", fontsize=8.5
        )
        ax_data.tick_params(axis="y", colors="#cbd5e1")
        ax_data.set_ylabel("Complex Magnitude |D[k]|", color="#e2e8f0", fontsize=9.5)
        ax_data.set_title("3. Data Subspace D(t) State Trajectory", color="#34d399", fontsize=10, fontweight="bold")
        ax_data.grid(axis="y", color="#334155", linestyle=":", alpha=0.7)

    anim = FuncAnimation(fig, update, frames=total_frames, interval=70)
    anim.save(output_path, writer=PillowWriter(fps=15))
    plt.close(fig)
    print(f"[OK] Saved VPL FFT-8 execution animation to: {output_path}")


if __name__ == "__main__":
    create_vpl_fft_animation()

