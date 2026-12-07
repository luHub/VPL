import numpy as np
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from spatial_computer.night_witch.hook import read_latest_verdict_badge


class ZeroLagHDMIHUD:
    """Zero-Lag HDMI HUD with 80,000N Cortex, Genetic Evolution, & Calligraphic Scroll."""
    def __init__(self):
        # Unbind Matplotlib's built-in 'g' (grid) & 'f' (fullscreen) hotkeys so VPL receives [G]
        for param in ("keymap.grid", "keymap.grid_minor", "keymap.fullscreen"):
            if param in plt.rcParams:
                plt.rcParams[param] = []

        plt.ion()
        self.fig = plt.figure(figsize=(11.8, 8.2))
        self.fig.patch.set_facecolor("#0d1117")
        if self.fig.canvas.manager:
            self.fig.canvas.manager.set_window_title("VPL Spatial Computer — Zero-Lag HDMI HUD")

        gs = GridSpec(3, 2, height_ratios=[1.0, 1.0, 0.72], figure=self.fig)
        ax0 = self.fig.add_subplot(gs[0, 0])
        self.ax1 = self.fig.add_subplot(gs[0, 1])
        self.ax2 = self.fig.add_subplot(gs[1, 0])
        ax3 = self.fig.add_subplot(gs[1, 1])
        self.ax_scroll = self.fig.add_subplot(gs[2, :])

        self.surprise_hist = [0.0] * 80
        self.last_key = None
        self.fig.canvas.mpl_connect("key_press_event", self._on_key)

        for ax in (ax0, self.ax1, self.ax2, ax3, self.ax_scroll):
            ax.set_facecolor("#161b22")
            ax.tick_params(colors="#8b949e", labelsize=8)

        # Panel 1: 64-bit VPL Latent Socket
        x_idx = np.arange(8)
        self.bars_in = ax0.bar(x_idx - 0.18, np.zeros(8), width=0.35, color="#58a6ff", label="Sensor/Text In")
        self.bars_w1 = ax0.bar(x_idx + 0.18, np.zeros(8), width=0.35, color="#3fb950", label="Worker 1 Actor")
        ax0.set_ylim(-1.2, 1.5)
        ax0.set_title("64-Bit VPL Latent Socket (Sensor/Text vs Actor)", color="white", fontsize=9)
        ax0.legend(loc="upper right", fontsize=7)

        # Panel 2: Living VPL Phasor Communication Glyph
        self.ax1.axis("off")
        self.theta_grid = np.linspace(0, 2 * np.pi, 180)
        self.glyph_line, = self.ax1.plot([], [], color="#58a6ff", linewidth=2.2)
        self.glyph_glow, = self.ax1.plot([], [], color="#58a6ff", linewidth=6.5, alpha=0.22)
        self.ax1.set_xlim(-1.65, 1.65)
        self.ax1.set_ylim(-1.65, 1.65)
        self.ax1.set_aspect("equal")
        self.ax1.set_title("VPL Communication Glyph | Gates C(x_t)", color="white", fontsize=9)

        # Panel 3: Kalman State Observer Surprise Residual (e_t)
        self.surprise_line, = self.ax2.plot(self.surprise_hist, color="#d2a8ff", linewidth=1.8)
        self.ax2.axhline(1.25, color="#f85149", linestyle=":", label="DFX Swap Threshold")
        self.ax2.set_ylim(0, 2.0)
        self.ax2.set_title("Kalman Observer Surprise e_t", color="white", fontsize=9)
        self.ax2.legend(loc="upper left", fontsize=7)

        # Panel 4: Multi-FPGA Telemetry, 80,000N Cortex, & Genetic Fitness
        ax3.axis("off")
        self.text_artists = []
        for idx in range(7):
            txt = ax3.text(0.01, 0.90 - idx * 0.135, "", color="white", fontsize=8.5, family="monospace")
            self.text_artists.append(txt)

        # Panel 5: Live Calligraphic Ink Scroll (7 horizontal ideogram slots)
        self.ax_scroll.axis("off")
        self.ax_scroll.set_xlim(-0.5, 6.5)
        self.ax_scroll.set_ylim(-0.72, 0.62)
        self.ax_scroll.set_title("VPL Calligraphic Ink Scroll (Written Ideograms & Phonetic Script)", color="#f0f6fc", fontsize=9)
        self.scroll_strokes = []
        self.scroll_glows = []
        self.scroll_captions = []
        for slot in range(7):
            glow, = self.ax_scroll.plot([], [], linewidth=5.0, alpha=0.22)
            stroke, = self.ax_scroll.plot([], [], linewidth=1.9)
            cap = self.ax_scroll.text(
                slot, -0.62, "", color="#8b949e", fontsize=7.5, family="monospace", ha="center"
            )
            self.scroll_glows.append(glow)
            self.scroll_strokes.append(stroke)
            self.scroll_captions.append(cap)

        plt.tight_layout()

    def _on_key(self, event):
        if event.key:
            self.last_key = event.key.lower()

    def pop_key(self):
        k = self.last_key
        self.last_key = None
        return k

    def _is_dreaming_state(self, hub) -> bool:
        evt = hub.last_event.upper()
        return ("DREAM" in evt) or ("REM" in evt)

    def _format_thought(self, status: dict, hub, text_reader=None) -> tuple[str, str]:
        ssm_out = status.get("ssm_reply", "[IDLE]")
        evt_up = hub.last_event.upper()
        if hub.worker3.is_reprogramming:
            return f"REWIRING CORTEX -> {hub.worker3.persona}...", "#ffa657"
        if "MITOSIS" in evt_up or "PROMOTED" in evt_up:
            return f"{hub.last_event}", "#7ee787"
        if "NEUROGENESIS" in evt_up:
            return f"GROWING CORTEX -> {status.get('active_neurons', 64)}/80000N!", "#e3b341"
        if text_reader and text_reader.last_inferred_text and "INFER" in evt_up:
            return f"{text_reader.last_inferred_text}", "#79c0ff"
        if self._is_dreaming_state(hub):
            return "REM DREAMING: REPLAYING & COMPRESSING MEMORIES...", "#d2a8ff"
        if status["recall_conf"] > 0.82:
            return f"LEXICOM MATCH: {status['recall_label']} ({ssm_out})", "#3fb950"
        if status["surprise"] > 1.45:
            return "SURPRISE SPIKE! NOVEL STIMULUS DETECTED", "#f85149"
        if status["surprise"] > 0.55:
            return f"OBSERVING NOVEL INPUT... ({ssm_out})", "#79c0ff"
        return f"VIGILANT / LISTENING ({ssm_out})", "#8b949e"
    def render(self, sensor_vec: np.ndarray, status: dict, hub, writer=None, text_reader=None, mitosis=None):
        self.surprise_hist.pop(0)
        self.surprise_hist.append(status["surprise"])

        # 1. Update bar heights
        for bar, h in zip(self.bars_in, sensor_vec):
            bar.set_height(float(h))
        for bar, h in zip(self.bars_w1, status["w1_out"]):
            bar.set_height(float(h))

        # 2. Update Living VPL Communication Glyph
        phi = status["phi"]
        phase_offset = float(np.angle(phi))
        active_n = int(status.get("active_neurons", getattr(hub.worker1, "active_neurons", 64)))
        wm_energy = float(status.get("wm_energy", 0.0))
        neuron_scale = 0.20 + 0.06 * min(1.0, (active_n - 64) / 79936.0)

        z = 0.65 * np.exp(1j * self.theta_grid)
        for k, amp in enumerate(status["w1_out"][:6], start=2):
            z += neuron_scale * float(amp) * np.exp(1j * (k * self.theta_grid + phase_offset * (k * 0.5)))

        evt_up = hub.last_event.upper()
        is_dreaming = self._is_dreaming_state(hub)
        is_growing = "NEUROGENESIS" in evt_up
        is_inferring = "INFER" in evt_up
        is_evolving = ("MITOSIS" in evt_up) or ("PROMOTED" in evt_up)

        if hub.worker3.is_reprogramming:
            g_col = "#ffa657"
        elif is_evolving:
            g_col = "#7ee787"  # Golden-green: mitosis / genome promotion
        elif is_growing:
            g_col = "#e3b341"  # Gold: neurogenesis cortex expansion
        elif is_inferring:
            g_col = "#79c0ff"  # Electric Sky Blue: symbolic text inference
        elif is_dreaming:
            g_col = "#d2a8ff"  # Violet: REM dreaming
        elif status["recall_conf"] > 0.82:
            g_col = "#3fb950"  # Green: recognized lexicom
        elif status["surprise"] > 1.45:
            g_col = "#f85149"  # Red: surprise spike
        else:
            g_col = "#58a6ff"  # Cyan: attentive listening

        gx, gy = np.real(z), np.imag(z)
        self.glyph_line.set_data(gx, gy)
        self.glyph_line.set_color(g_col)
        self.glyph_glow.set_data(gx, gy)
        self.glyph_glow.set_color(g_col)

        gen_num = mitosis.generation if mitosis else 1
        fit_val = mitosis.fitness_ema if mitosis else 0.0
        mode_badge = " [REM DREAM]" if is_dreaming else f" [GEN-{gen_num} | {active_n}N]"
        self.ax1.set_title(
            f"VPL Glyph{mode_badge} (Tick {hub.clock.tick_count}) | Gates C: {hub.gates_C.astype(int)}",
            color="#7ee787" if is_evolving else ("#d2a8ff" if is_dreaming else "white"),
            fontsize=9,
        )

        # 3. Update Kalman surprise curve
        self.surprise_line.set_ydata(self.surprise_hist)
        self.ax2.set_title(
            f"Observer Surprise e_t={status['surprise']:.2f} | Die Temp: {status['temp']:.1f}°C",
            color="white",
            fontsize=9,
        )

        # 4. Update Multi-FPGA, 80,000N Cortex & GEN-N | FIT Telemetry
        w3 = hub.worker3
        if w3.is_reprogramming:
            pct = int(100 * (1 - w3.flash_ticks_remaining / w3.flash_total_ticks))
            w3_str = f"FLASHING [{pct}%] -> {w3.persona}"
            w3_col = "#ffa657"
        else:
            w3_str = f"ONLINE ({w3.persona})"
            w3_col = "#3fb950"

        thought_str, thought_col = self._format_thought(status, hub, text_reader)
        auto_str = "ON" if hub.auto_adapt else "OFF"
        rules_cnt = len(text_reader.rule_graph) if text_reader else 0

        lines = [
            (f"WORKER 1 (Cortex):  {active_n}/80000N | WM: {wm_energy:.2f}", "#e3b341" if active_n > 64 else "#3fb950"),
            (f"EVOLUTION (Gen):    GEN-{gen_num} | FIT: {fit_val:.2f} | ΔW={status['dw_norm']:.3f}", "#7ee787"),
            (f"WORKER 3 (Rolling): {w3_str} | Auto: {auto_str}", w3_col),
            (f"BRAM & RULES: {len(hub.memory.keys)} Keys | {rules_cnt} Text Rules", "#d2a8ff"),
            (f"THOUGHT: {thought_str}", thought_col),
            (f"EVENT:   {hub.last_event}", "#f0f6fc"),
            ("[SPACE] Teach | [G] Mitosis | [N] +4000N | [D] Dream | [1-3] Swap | [X] Wipe", "#8b949e"),
        ]

        for artist, (txt, col) in zip(self.text_artists, lines):
            artist.set_text(txt)
            artist.set_color(col)

        # 5. Render Calligraphic Ink Scroll slots
        if writer is not None:
            history = writer.scroll_history
            for slot in range(7):
                if slot < len(history):
                    item = history[slot]
                    sx = item["gx"] + slot
                    sy = item["gy"]
                    col = item["color"]
                    self.scroll_strokes[slot].set_data(sx, sy)
                    self.scroll_strokes[slot].set_color(col)
                    self.scroll_glows[slot].set_data(sx, sy)
                    self.scroll_glows[slot].set_color(col)
                    self.scroll_captions[slot].set_text(f"{item['word']}\n[{item['tag']}]")
                    self.scroll_captions[slot].set_color(col)
                else:
                    self.scroll_strokes[slot].set_data([], [])
                    self.scroll_glows[slot].set_data([], [])
                    self.scroll_captions[slot].set_text("")

        self.fig.canvas.draw_idle()
        self.fig.canvas.flush_events()

