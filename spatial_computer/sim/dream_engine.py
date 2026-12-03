import numpy as np


class DreamConsolidator:
    """Autonomous REM consolidation: replays QSPI memories, prunes synapses, & merges prototypes."""
    def __init__(self, idle_threshold_ticks: int = 120):
        self.idle_threshold_ticks = idle_threshold_ticks
        self.quiet_ticks = 0
        self.is_dreaming = False
        self.dream_cycles_completed = 0
        self.pruned_synapses = 0

    def update_idle_state(self, surprise: float, sensor_energy: float, has_memories: bool) -> bool:
        if not has_memories:
            self.quiet_ticks = 0
            self.is_dreaming = False
            return False

        if surprise < 0.25 and sensor_energy < 0.22:
            self.quiet_ticks += 1
        else:
            self.quiet_ticks = 0
            self.is_dreaming = False

        if self.quiet_ticks >= self.idle_threshold_ticks:
            self.is_dreaming = True
        return self.is_dreaming

    def dream_step(self, hub) -> tuple[np.ndarray, bool]:
        """Runs 1 REM replay tick: returns (dream_echo_vec, did_compress)."""
        if not hub.memory.keys:
            self.is_dreaming = False
            return np.zeros(8), False

        idx = hub.clock.tick_count % len(hub.memory.keys)
        base_key = hub.memory.keys[idx]
        dream_vec = np.clip(base_key + np.random.normal(0.0, 0.05, 8), 0.0, 1.5)

        did_compress = False
        if hub.clock.tick_count % 32 == 0:
            did_compress = self.self_compress(hub)
            self.dream_cycles_completed += 1

        return dream_vec, did_compress

    def self_compress(self, hub) -> bool:
        """Merges near-identical BRAM keys (>0.992), prunes weak synapses, & evolves gates C(x_t)."""
        changed = False

        keys = hub.memory.keys
        labels = hub.memory.labels
        if len(keys) >= 2:
            merged_keys = []
            merged_labels = []
            used = set()
            for i in range(len(keys)):
                if i in used:
                    continue
                acc = keys[i].copy()
                count = 1
                for j in range(i + 1, len(keys)):
                    if j in used:
                        continue
                    sim = float(np.dot(keys[i], keys[j]) / (np.linalg.norm(keys[i]) * np.linalg.norm(keys[j]) + 1e-8))
                    if sim > 0.992:
                        acc += keys[j]
                        count += 1
                        used.add(j)
                        changed = True
                merged_keys.append(acc / count)
                merged_labels.append(labels[i])
            hub.memory.keys = merged_keys
            hub.memory.labels = merged_labels

        W = hub.worker1.W
        weak_mask = (np.abs(W) < 0.045) & (~np.eye(8, dtype=bool))
        newly_pruned = int(np.sum(weak_mask & (W != 0.0)))
        if newly_pruned > 0:
            W[weak_mask] = 0.0
            self.pruned_synapses += newly_pruned
            changed = True

        if hub.memory.keys:
            mean_energy = np.mean(np.abs(np.array(hub.memory.keys)), axis=0)
            new_gates = (mean_energy > 0.12).astype(float)
            if np.sum(new_gates) >= 3 and not np.array_equal(new_gates, hub.gates_C):
                hub.gates_C = new_gates
                changed = True

        hub.last_event = (
            f"DREAM CYCLE #{self.dream_cycles_completed + 1}: "
            f"{len(hub.memory.keys)} KEYS | {self.pruned_synapses} PRUNED"
        )
        return changed

