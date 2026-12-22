from spatial_computer.sim.hud_display import ZeroLagHDMIHUD as _BaseZeroLagHDMIHUD

class ZeroLagHDMIHUD(_BaseZeroLagHDMIHUD):
    """Uses v1's exact HUD panels (live Phasor Clock + Calligraphic Scroll) + System 2 banner."""

    def __init__(self):
        super().__init__()
        try:
            self.fig.subplots_adjust(bottom=0.075)
        except Exception:
            pass

        self.l2_banner = self.fig.text(
            0.50,
            0.012,
            "SYSTEM 2 [L2]: Initializing...",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontfamily="monospace",
            fontweight="bold",
            color="#fbbf24",
            bbox=dict(
                boxstyle="round,pad=0.35",
                facecolor="#12161f",
                edgecolor="#fbbf24",
                linewidth=1.1,
                alpha=0.95,
            ),
        )

    def render(self, sensor_vec, status, hub, writer=None, text_reader=None, mitosis=None):
        l2 = getattr(hub, "layer2", None)
        if l2 is not None and status is not None:
            g_nodes = len(getattr(l2, "graph", {}))
            vocab = status.get("l2_vocab", getattr(l2, "vocab_count", 0))
            q8_cnt = status.get("l2_q8_rules", len(getattr(hub, "l2_q8_fast_rules", {})))
            intr = status.get("l2_interrupts", getattr(hub, "l2_interrupt_count", 0))
            thought = getattr(l2, "latest_thought", "")
            short_thought = (thought[:74] + "...") if len(thought) > 77 else thought
            self.l2_banner.set_text(
                f"SYSTEM 2 | GRAPH:{g_nodes}N | VOCAB:{vocab}W | Q8.8:{q8_cnt} | INTR:{intr} || {short_thought}"
            )
        super().render(sensor_vec, status, hub, writer=writer, text_reader=text_reader, mitosis=mitosis)

