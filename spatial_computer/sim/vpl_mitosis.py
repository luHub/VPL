import json
import os
import subprocess
import sys
import numpy as np
from spatial_computer.night_witch.hook import trigger_background_audit


class VPLMitosisEngine:
    """Evolutionary Mitosis & Swarm Selection: spawns Gen N+1 children & promotes winning genes."""
    def __init__(self, generation: int = 1):
        self.generation = generation
        self.children_spawned = 0
        self.fitness_ema = 0.25
        self.peer_fitness_ema = 0.0
        self.peer_generation = 1
        self.last_promotion_tick = -400
        self.last_mitosis_tick = -800

    def update_fitness(self, hub, status: dict, text_reader=None) -> float:
        """Computes continuous Darwinian fitness (0.0 to 1.0) from accuracy, calm, & sparsity."""
        sparsity = float(np.mean(np.abs(hub.worker1.W) < 1e-4))
        mem_score = min(1.0, len(hub.memory.keys) / 6.0)
        rule_score = min(1.0, (len(text_reader.rule_graph) if text_reader else 0) / 8.0)
        recall_bonus = float(status.get("recall_conf", 0.0)) if status.get("recall_conf", 0.0) > 0.80 else 0.0
        surprise_penalty = min(0.35, float(status.get("surprise", 0.0)) * 0.15)

        inst_fitness = np.clip(
            0.30 * mem_score
            + 0.20 * rule_score
            + 0.25 * sparsity
            + 0.25 * recall_bonus
            - surprise_penalty,
            0.0,
            1.0,
        )
        self.fitness_ema = 0.96 * self.fitness_ema + 0.04 * float(inst_fitness)
        return round(self.fitness_ema, 3)

    def should_auto_mitosis(
        self,
        hub,
        text_reader,
        swarm_peer_online: bool,
        just_finished_dream: bool,
    ) -> bool:
        """Returns True when fitness, memory/rule maturity, & post-REM rest justify division."""
        if self.children_spawned >= 2 or swarm_peer_online:
            return False
        if hub.clock.tick_count - self.last_mitosis_tick < 800:
            return False
        mem_ready = len(hub.memory.keys) >= 2
        rules_ready = (len(text_reader.rule_graph) if text_reader else 0) >= 8
        fit_ready = self.fitness_ema >= 0.58
        return bool(just_finished_dream and mem_ready and rules_ready and fit_ready)

    def spawn_mutated_child(self, hub, vocal_mastery: float, text_reader=None, target_node: int = 2) -> int:
        """Clones & mutates current genome + full rule_graph into Gen N+1 QSPI Flash."""
        next_gen = self.generation + 1
        sim_dir = os.path.dirname(__file__)
        child_flash = os.path.join(sim_dir, f"vpl_qspi_flash_node{target_node}.npz")
        child_rules_json = child_flash.replace(".npz", "_rules.json")

        # 1. Beneficial Gaussian mutation on active synapses
        mutated_W = hub.worker1.W.copy()
        active_mask = np.abs(mutated_W) > 1e-4
        noise = np.random.normal(0.0, 0.018, size=mutated_W.shape)
        mutated_W[active_mask] += noise[active_mask]

        norm = float(np.linalg.norm(mutated_W))
        if norm > 2.8:
            mutated_W *= (2.8 / norm)

        # 2. Save mutated genome, BRAM keys, generation, & full rules into Child QSPI Flash
        keys_arr = np.array(hub.memory.keys) if hub.memory.keys else np.zeros((0, 8))
        labels_arr = np.array(hub.memory.labels, dtype=str)
        rules_dict = dict(text_reader.rule_graph) if text_reader is not None else {}
        rules_json = json.dumps(rules_dict)

        np.savez(
            child_flash,
            bram_keys=keys_arr,
            bram_labels=labels_arr,
            worker1_W=mutated_W,
            vocal_mastery=np.array([min(1.0, vocal_mastery + 0.05)]),
            generation=np.array([next_gen], dtype=int),
            rules_json=np.array([rules_json], dtype=str),
        )
        if text_reader is not None:
            try:
                with open(child_rules_json, "w", encoding="utf-8") as f:
                    json.dump(rules_dict, f, indent=2, sort_keys=True)
            except Exception:
                pass
        # 3. Launch child Swarm process with --child flag
        subprocess.Popen(
            [sys.executable, "-m", "spatial_computer.sim.main", "--node", str(target_node), "--gen", str(next_gen), "--child"],
            cwd=os.path.abspath(os.path.join(sim_dir, "..", "..")),
        )
        self.children_spawned += 1
        self.last_mitosis_tick = hub.clock.tick_count
        hub.last_event = f"MITOSIS -> SPAWNED GEN-{next_gen} (NODE {target_node})"
        return next_gen

    def evaluate_swarm_selection(self, hub, peer_W_list: list | None, peer_fitness: float, peer_gen: int) -> bool:
        """Promotes peer's winning genome into local Worker 1 on x_0 if peer outperforms local node."""
        self.peer_fitness_ema = 0.92 * self.peer_fitness_ema + 0.08 * peer_fitness
        self.peer_generation = peer_gen

        if (
            peer_W_list is not None
            and (hub.clock.tick_count - self.last_promotion_tick > 240)
            and (self.peer_fitness_ema > self.fitness_ema + 0.06)
        ):
            try:
                candidate = np.array(peer_W_list, dtype=float)
                if candidate.shape == (8, 8) and np.all(np.isfinite(candidate)):
                    crossover_W = 0.70 * candidate + 0.30 * hub.worker1.W
                    hub.worker1.shadow_W = crossover_W
                    hub.worker1.pending_swap = True
                    self.generation = max(self.generation, peer_gen)
                    self.last_promotion_tick = hub.clock.tick_count
                    hub.last_event = f"EVOLUTION PROMOTED GEN-{peer_gen} GENOME (FIT {self.peer_fitness_ema:.2f})"
                    return True
            except Exception:
                pass
        return False

