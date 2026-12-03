import numpy as np
import matplotlib.pyplot as plt


class ZeroLagHDMIHUD:
    """Simulates the racing-the-beam HDMI telemetry monitor with a live Phasor Communication Glyph."""
    def __init__(self):
        plt.ion()
        self.fig, self.axes = plt.subplots(2, 2, figsize=(11.5, 6.8))
        self.fig.patch.set_facecolor("#0d1117")
        if self.fig.canvas.manager:
            self.fig.canvas.manager.set_window_title("VPL Spatial Computer — Zero-Lag HDMI HUD")

        self.surprise_hist = [0.0] * 80
        self.last_key = None
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        for ax in self.axes.flat:
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#8b949e", labelsize=8)

        # Panel 1: 64-bit VPL Latent Socket (Input vs Worker 1 Actor)
        ax0 = self.axes[0, 0]
        x_idx = np.arange(8)
        self.bars_in = ax0.bar(x_idx - 0.18, np.zeros(8), width=0.35, color="#58a6ff", label="Analog/FFT In")
        self.bars_w1 = ax0.bar(x_idx + 0.18, np.zeros(8), width=0.35, color="#3fb950", label="Worker 1 Actor")
        ax0.set_ylim(-1.2, 1.5)
        ax0.set_title("64-Bit VPL Latent Socket (Sensor vs Actor)", color="white", fontsize=9)
        ax0.legend(loc="upper right", fontsize=7)

        # Panel 2: Living VPL Phasor Communication Glyph (Fourier Epicycles)
        self.ax1 = self.axes[0, 1]
        self.ax1.axis("off")
        self.theta_grid = np.linspace(0, 2 * np.pi, 180)
        self.glyph_line, = self.ax1.plot([], [], color="#58a6ff", linewidth=2.2)
        self.glyph_glow, = self.ax1.plot([], [], color="#58a6ff", linewidth=6.5, alpha=0.20)
        self.ax1.set_xlim(-1.65, 1.65)
        self.ax1.set_ylim(-1.65, 1.65)
        self.ax1.set_aspect("equal")
        self.ax1.set_title("VPL Communication Glyph | Gates C(x_t)", color="white", fontsize=9)

        # Panel 3: Kalman State Observer Surprise Residual (e_t)
        self.ax2 = self.axes[1, 0]
        self.surprise_line, = self.ax2.plot(self.surprise_hist, color="#d2a8ff", linewidth=1.8)
        self.ax2.axhline(1.25, color="#f85149", linestyle=":", label="DFX Swap Threshold")
        self.ax2.set_ylim(0, 2.0)
        self.ax2.set_title("Kalman Observer Surprise e_t", color="white", fontsize=9)
        self.ax2.legend(loc="upper left", fontsize=7)

        # Panel 4: Multi-FPGA Telemetry & Live Symbolic Voice/Thought Output
        ax3 = self.axes[1, 1]
        ax3.axis("off")
        self.text_artists = []
        for idx in range(7):
            txt = ax3.text(0.01, 0.90 - idx * 0.135, "", color="white", fontsize=8.5, family="monospace")
            self.text_artists.append(txt)

        plt.tight_layout()

    def _on_key(self, event):
        self.last_key = event.key

    def pop_key(self):
        k = self.last_key
        self.last_key = None
        return k

    def _format_thought(self, status: dict, hub) -> tuple[str, str]:
        """Translates internal VPL state, Mamba/SSM output, & surprise into live communication."""
        ssm_out = status.get("ssm_reply", "[IDLE]")
        if hub.worker3.is_reprogramming:
            return f"REWIRING CORTEX -> {hub.worker3.persona}...", "#ffa657"
        if status["recall_conf"] > 0.85:
            return f"RECOGNIZED {status['recall_label']}! ({ssm_out})", "#3fb950"
        if status["surprise"] > 1.45:
            return "SURPRISE SPIKE! WHAT WAS THAT?", "#f85149"
        if status["surprise"] > 0.55:
            return f"OBSERVING NOVEL INPUT... ({ssm_out})", "#79c0ff"
        return f"VIGILANT / LISTENING ({ssm_out})", "#8b949e"

    def render(self, sensor_vec: np.ndarray, status: dict, hub):
        self.surprise_hist.pop(0)
        self.surprise_hist.append(status["surprise"])

        # 1. Update bar heights in place
        for bar, h in zip(self.bars_in, sensor_vec):
            bar.set_height(float(h))
        for bar, h in zip(self.bars_w1, status["w1_out"]):
            bar.set_height(float(h))

        # 2. Update Living VPL Communication Glyph (complex phasor epicycles)
        phi = status["phi"]
        phase_offset = float(np.angle(phi))
        z = 0.65 * np.exp(1j * self.theta_grid)
        for k, amp in enumerate(status["w1_out"][:6], start=2):
            z += 0.22 * float(amp) * np.exp(1j * (k * self.theta_grid + phase_offset * (k * 0.5)))

        if hub.worker3.is_reprogramming:
            g_col = "#ffa657"  # Orange: rewiring silicon
        elif status["recall_conf"] > 0.85:
            g_col = "#3fb950"  # Green: recognized memory
        elif status["surprise"] > 1.45:
            g_col = "#f85149"  # Red: high surprise spike
        else:
            g_col = "#58a6ff"  # Cyan: attentive listening

        gx, gy = np.real(z), np.imag(z)
        self.glyph_line.set_data(gx, gy)
        self.glyph_line.set_color(g_col)
        self.glyph_glow.set_data(gx, gy)
        self.glyph_glow.set_color(g_col)
        self.ax1.set_title(
            f"VPL Glyph (Tick {hub.clock.tick_count}) | Gates C: {hub.gates_C.astype(int)}",
            color="white",
            fontsize=9,
        )

        # 3. Update Kalman surprise curve & die temperature
        self.surprise_line.set_ydata(self.surprise_hist)
        self.ax2.set_title(
            f"Observer Surprise e_t={status['surprise']:.2f} | Die Temp: {status['temp']:.1f}°C",
            color="white",
            fontsize=9,
        )

        # 4. Update Multi-FPGA status & live Voice/Thought output
        w3 = hub.worker3
        if w3.is_reprogramming:
            pct = int(100 * (1 - w3.flash_ticks_remaining / w3.flash_total_ticks))
            w3_str = f"FLASHING [{pct}%] -> {w3.persona}"
            w3_col = "#ffa657"
        else:
            w3_str = f"ONLINE ({w3.persona})"
            w3_col = "#3fb950"

        thought_str, thought_col = self._format_thought(status, hub)
        auto_str = "ON" if hub.auto_adapt else "OFF"

        lines = [
            ("WORKER 1 (Actor):   ONLINE (Shadow Weights)", "#3fb950"),
            (f"WORKER 2 (Learner): ΔW={status['dw_norm']:.3f} | Auto: {auto_str}", "#79c0ff"),
            (f"WORKER 3 (Rolling): {w3_str}", w3_col),
            (f"BRAM MEMORY: {len(hub.memory.keys)} Keys | Recall: {status['recall_conf']:.2f} ({status['recall_label']})", "#d2a8ff"),
            (f"THOUGHT: {thought_str}", thought_col),
            (f"EVENT:   {hub.last_event}", "#f0f6fc"),
            ("[H] Hello | [SPACE] Teach | [1-3] Swap W3 | [A] Auto | [M] Mute | [C] Calib", "#8b949e"),
        ]

        for artist, (txt, col) in zip(self.text_artists, lines):
            artist.set_text(txt)
            artist.set_color(col)

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

