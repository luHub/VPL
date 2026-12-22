import numpy as np
from spatial_computer.sim.hub_router import HubStarRouter as _BaseHubStarRouter


class HubStarRouter(_BaseHubStarRouter):
    """
    VPL Spatial Computer v2 Star Hub:
    Inherits the exact 16-subtick phase-folded cortex, BRAM, and DFX logic from
    spatial_computer.sim.hub_router while coupling System 2 (VPLLayer2Reasoner)
    on x_0 phase boundaries.
    """

    def __init__(self, q88: bool = False):
        super().__init__(q88=q88)
        self.layer2 = None
        self.l2_q8_fast_rules: dict[str, int] = {}
        self.l2_interrupt_count: int = 0
        self.l2_last_reflex_hit: str = ""

    def attach_layer2(self, layer2) -> int:
        """Couples System 2 deliberative reasoner to the Star Hub."""
        self.layer2 = layer2
        return self.sync_layer2_q8_policy()

    def sync_layer2_q8_policy(self) -> int:
        """Loads REM-distilled Q8.8 weights from Layer 2 into the Hub's fast lookup table."""
        if self.layer2 is None:
            return 0
        updated: dict[str, int] = {}
        for item in getattr(self.layer2, "distilled_q8_rules", []):
            src = str(item.get("src", "")).strip().upper()
            q8_w = int(item.get("q8_8_weight", 256))
            if src:
                updated[src] = q8_w
        self.l2_q8_fast_rules = updated
        return len(self.l2_q8_fast_rules)

    def step_tick(self, sensor_vec: np.ndarray, reinforce: bool = False) -> dict:
        status = super().step_tick(sensor_vec, reinforce=reinforce)

        # Evaluate System 2 (Layer 2) on x_0 phase boundaries
        if self.layer2 is not None and status.get("is_x0", False):
            recall_label = str(status.get("recall_label", "")).strip().upper()
            recall_conf = float(status.get("recall_conf", 0.0))
            surprise = float(status.get("surprise", 0.0))

            if recall_label and recall_label in self.l2_q8_fast_rules:
                q8_boost = min(0.25, (self.l2_q8_fast_rules[recall_label] / 256.0) * 0.05)
                status["recall_conf"] = min(1.0, recall_conf + q8_boost)
                self.l2_last_reflex_hit = recall_label

            if surprise > self.layer2.surprise_threshold and recall_label and recall_label != "NONE":
                self.l2_interrupt_count += 1
                self.layer2.on_kalman_interrupt(
                    surprise_et=surprise,
                    seed_concept=recall_label,
                    enable_tts=False,
                )

        status["l2_active"] = self.layer2 is not None
        status["l2_q8_rules"] = len(self.l2_q8_fast_rules)
        status["l2_interrupts"] = self.l2_interrupt_count
        status["l2_vocab"] = getattr(self.layer2, "vocab_count", 0) if self.layer2 is not None else 0
        return status

