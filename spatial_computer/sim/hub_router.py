import numpy as np


def quantize_q88(arr: np.ndarray) -> np.ndarray:
    """Emulates Q8.8 fixed-point hardware precision (1 sign, 7 int, 8 frac bits)."""
    scaled = np.clip(np.round(arr * 256.0), -32768, 32767)
    return (scaled / 256.0).astype(np.float32)


class MasterPhasorClock:
    """Global complex clock phi_{t+1} = exp(j * 2*pi / N) * phi_t."""
    def __init__(self, steps: int = 16):
        self.steps = steps
        self.omega = np.exp(1j * 2.0 * np.pi / steps)
        self.phi = 1.0 + 0.0j
        self.tick_count = 0

    def step(self) -> tuple[complex, bool]:
        self.phi *= self.omega
        self.phi /= abs(self.phi)
        self.tick_count += 1
        is_x0 = (self.tick_count % self.steps) == 0
        return self.phi, is_x0


class WorkerFPGA:
    """80,000-Neuron Low-Rank Cortical Engine (320,000 phase-folded states, rank=128)."""
    MAX_NEURONS = 80000
    CORTICAL_RANK = 128

    def __init__(self, name: str, persona: str = "VOICE_FORMANT", q88: bool = False):
        self.name = name
        self.persona = persona
        self.q88 = q88

        # Start at 64 active neurons; grows dynamically up to 80,000 via neurogenesis
        self.active_neurons = 64
        self.h_state = np.zeros(self.MAX_NEURONS, dtype=np.float32)

        # Dedicated Working-Memory Scratchpad (persistent slow-decay context register)
        self.wm_scratchpad = np.zeros(self.MAX_NEURONS, dtype=np.float32)
        self.goal_vector = np.zeros(8, dtype=np.float32)
        self.goal_active = False
        self.sim_advantage = 0.0

        # Input & Output projections (~5.1 MB total)
        self.W_in = np.zeros((self.MAX_NEURONS, 8), dtype=np.float32)
        self.W_in[:8, :8] = np.eye(8, dtype=np.float32) * 0.85
        self.W_in[8:64, :8] = np.tile(np.eye(8, dtype=np.float32) * 0.30, (7, 1))

        # 4 Phase-Folded Low-Rank Recurrent Layers: W_rec[q] = U[q] @ V[q] (80000x128 @ 128x80000)
        self.U_layers = np.zeros((4, self.MAX_NEURONS, self.CORTICAL_RANK), dtype=np.float32)
        self.V_layers = np.zeros((4, self.CORTICAL_RANK, self.MAX_NEURONS), dtype=np.float32)
        for q in range(4):
            self.U_layers[q, :64, :64] = np.eye(64, dtype=np.float32) * np.float32(0.52 - 0.04 * q)
            self.V_layers[q, :64, :64] = np.eye(64, dtype=np.float32) * np.float32(0.52 - 0.04 * q)

        self.W_out = np.zeros((8, self.MAX_NEURONS), dtype=np.float32)
        self.W_out[:8, :8] = np.eye(8, dtype=np.float32) * 0.85
        self.W_out[:8, 8:64] = np.tile(np.eye(8, dtype=np.float32) * 0.22, (1, 7))

        # Effective 8x8 projection kept synchronized for Dream pruning & QSPI Flash
        self.W = np.eye(8, dtype=np.float64) * 0.85
        self.shadow_W = self.W.copy()
        self.pending_swap = False

        self.is_reprogramming = False
        self.flash_ticks_remaining = 0
        self.flash_total_ticks = 32
        self.target_persona = persona

    def grow_neurons(self, count: int = 4000) -> bool:
        """Structural Neurogenesis: expands low-rank reasoning cortex up to 80,000 neurons."""
        if self.active_neurons >= self.MAX_NEURONS:
            return False
        old_n = self.active_neurons
        new_n = min(self.MAX_NEURONS, old_n + count)
        rng = np.random.default_rng()

        scale = np.float32(0.14 / np.sqrt(max(1.0, new_n / 32.0)))
        self.W_in[old_n:new_n, :] = rng.normal(0.0, scale, size=(new_n - old_n, 8)).astype(np.float32)
        for q in range(4):
            self.U_layers[q, old_n:new_n, :] = rng.normal(0.0, scale * 0.75, size=(new_n - old_n, self.CORTICAL_RANK)).astype(np.float32)
            self.V_layers[q, :, old_n:new_n] = rng.normal(0.0, scale * 0.75, size=(self.CORTICAL_RANK, new_n - old_n)).astype(np.float32)
        self.W_out[:, old_n:new_n] = rng.normal(0.0, scale, size=(8, new_n - old_n)).astype(np.float32)

        self.active_neurons = new_n
        return True

    def set_goal(self, target_vec: np.ndarray):
        """Latches a target state into the Goal Comparator & Working-Memory Scratchpad."""
        self.goal_vector = np.clip(target_vec.astype(np.float32), -1.5, 1.5)
        self.goal_active = float(np.linalg.norm(self.goal_vector)) > 0.15
        if self.goal_active:
            n = self.active_neurons
            self.wm_scratchpad[:n] = np.tanh(
                0.75 * self.wm_scratchpad[:n] + 0.65 * (self.W_in[:n, :] @ self.goal_vector)
            )

    def mental_simulate_step(self, gated_x: np.ndarray, phi: complex, tick_count: int) -> np.ndarray:
        """Runs a 2-branch internal mental rollout across the 80,000N rank-128 workspace."""
        n = self.active_neurons
        layer_idx = (tick_count % 16) // 4
        U = self.U_layers[layer_idx, :n, :]
        V = self.V_layers[layer_idx, :, :n]
        phase_mod = np.float32(1.0 + 0.22 * float(np.real(phi)))
        W_f32 = self.W.astype(np.float32)

        cortical_bus = V @ self.h_state[:n]
        rec_drive = (self.W_in[:n, :] @ gated_x) + (U @ cortical_bus)

        h_a = np.tanh(0.60 * self.h_state[:n] + 0.50 * rec_drive * phase_mod)
        y_a = np.tanh(0.55 * (self.W_out[:, :n] @ h_a) + 0.45 * (W_f32 @ gated_x) * phase_mod)

        if not self.goal_active:
            self.sim_advantage = 0.0
            return h_a

        h_b = np.tanh(0.55 * self.h_state[:n] + 0.40 * rec_drive * phase_mod + 0.35 * self.wm_scratchpad[:n])
        y_b = np.tanh(0.55 * (self.W_out[:, :n] @ h_b) + 0.45 * (W_f32 @ gated_x) * phase_mod)

        err_a = float(np.linalg.norm(self.goal_vector - y_a))
        err_b = float(np.linalg.norm(self.goal_vector - y_b))
        self.sim_advantage = max(0.0, err_a - err_b)
        return h_b if err_b < err_a else h_a

    def forward(self, x: np.ndarray, phi: complex, gates: np.ndarray, tick_count: int = 0) -> np.ndarray:
        if not np.all(np.isfinite(self.W)) or not np.all(np.isfinite(self.h_state)):
            self.W = np.eye(8, dtype=np.float64) * 0.85
            self.h_state = np.zeros(self.MAX_NEURONS, dtype=np.float32)
            self.wm_scratchpad = np.zeros(self.MAX_NEURONS, dtype=np.float32)

        n = self.active_neurons
        gated_x = (x * gates).astype(np.float32)
        phase_mod = np.float32(1.0 + 0.22 * float(np.real(phi)))

        self.h_state[:n] = self.mental_simulate_step(gated_x, phi, tick_count)
        self.wm_scratchpad[:n] = np.tanh(0.94 * self.wm_scratchpad[:n] + 0.14 * self.h_state[:n])

        y = np.tanh(
            0.60 * (self.W_out[:, :n] @ self.h_state[:n])
            + 0.45 * (self.W.astype(np.float32) @ gated_x) * phase_mod
        )
        out = quantize_q88(y) if self.q88 else y
        return out.astype(np.float64)

    def stage_shadow_weights(
        self,
        new_W: np.ndarray,
        x_in: np.ndarray,
        w1_out: np.ndarray,
        lr: float,
        tick_count: int,
        is_x0: bool,
    ):
        clean_W = np.nan_to_num(new_W, nan=0.0, posinf=1.2, neginf=-1.2)
        norm = float(np.linalg.norm(clean_W))
        if norm > 2.8:
            clean_W *= (2.8 / norm)
        self.shadow_W = quantize_q88(clean_W).astype(np.float64) if self.q88 else clean_W
        self.pending_swap = True

        if not is_x0:
            return

        n = self.active_neurons
        h_act = self.h_state[:n]
        x_f32 = x_in.astype(np.float32)
        y_f32 = w1_out.astype(np.float32)
        layer_idx = (tick_count % 16) // 4
        scaled_lr = np.float32(lr / np.sqrt(max(1.0, n / 64.0)))

        bus_act = self.V_layers[layer_idx, :, :n] @ h_act
        self.W_in[:n, :] = 0.995 * self.W_in[:n, :] + (scaled_lr * 0.7) * np.outer(h_act, x_f32)
        self.U_layers[layer_idx, :n, :] = (
            0.995 * self.U_layers[layer_idx, :n, :] + (scaled_lr * 0.35) * np.outer(h_act, bus_act)
        )
        self.W_out[:, :n] = 0.995 * self.W_out[:, :n] + (scaled_lr * 0.7) * np.outer(y_f32, h_act)

        in_norm = float(np.linalg.norm(self.W_in[:n, :]))
        if in_norm > 16.0:
            self.W_in[:n, :] *= np.float32(16.0 / in_norm)
        out_norm = float(np.linalg.norm(self.W_out[:, :n]))
        if out_norm > 16.0:
            self.W_out[:, :n] *= np.float32(16.0 / out_norm)

    def commit_on_x0(self, is_x0: bool):
        if is_x0 and self.pending_swap:
            self.W = self.shadow_W.copy()
            self.pending_swap = False

    def trigger_dfx_flash(self, new_persona: str, flash_ticks: int = 32):
        self.is_reprogramming = True
        self.target_persona = new_persona
        self.flash_ticks_remaining = flash_ticks
        self.flash_total_ticks = flash_ticks

    def step_flash(self) -> bool:
        if not self.is_reprogramming:
            return False
        self.flash_ticks_remaining -= 1
        if self.flash_ticks_remaining <= 0:
            self.is_reprogramming = False
            self.persona = self.target_persona
            self.W = np.eye(8) * (0.95 if self.persona == "PHASOR_SYNTH" else 0.80)
            self.shadow_W = self.W.copy()
            return True
        return False
class KalmanStateObserver:
    """Predicts next 8D state and tracks instantaneous + sustained surprise residual e_t."""
    def __init__(self):
        self.x_hat = np.zeros(8)
        self.surprise_et = 0.0
        self.surprise_ema = 0.0

    def observe(self, x_t: np.ndarray) -> float:
        x_clean = np.nan_to_num(x_t, nan=0.0, posinf=1.5, neginf=-1.5)
        err = x_clean - self.x_hat
        self.surprise_et = float(np.linalg.norm(err))
        self.surprise_ema = 0.94 * self.surprise_ema + 0.06 * self.surprise_et
        self.x_hat = 0.72 * self.x_hat + 0.28 * x_clean
        return self.surprise_et


class AssociativeMemoryBRAM:
    """On-chip BRAM prototype memory (512 slots) for instant pattern grounding and recall."""
    def __init__(self, max_keys: int = 512):
        self.max_keys = max_keys
        self.keys: list[np.ndarray] = []
        self.labels: list[str] = []

    def store(self, vec: np.ndarray) -> str:
        norm = float(np.linalg.norm(vec))
        if norm < 0.15:
            return "NONE"
        unit_vec = vec / norm
        for k, lbl in zip(self.keys, self.labels):
            k_unit = k / (np.linalg.norm(k) + 1e-8)
            if float(np.dot(unit_vec, k_unit)) > 0.92:
                return lbl
        if len(self.keys) >= self.max_keys:
            self.keys.pop(0)
            self.labels.pop(0)
        label = f"PATTERN_{len(self.keys) + 1}"
        self.keys.append(vec.copy())
        self.labels.append(label)
        return label

    def query(self, vec: np.ndarray) -> tuple[float, str]:
        norm = float(np.linalg.norm(vec))
        if not self.keys or norm < 0.15:
            return 0.0, "NONE"
        unit_vec = vec / norm
        best_sim = 0.0
        best_lbl = "NONE"
        for k, lbl in zip(self.keys, self.labels):
            k_unit = k / (np.linalg.norm(k) + 1e-8)
            sim = float(np.dot(unit_vec, k_unit))
            if sim > best_sim:
                best_sim = sim
                best_lbl = lbl
        return best_sim, best_lbl


class HubStarRouter:
    """Central Hub FPGA coordinating Master Phasor Clock, 80,000N Rank-128 Cortex, & 512 BRAM."""
    def __init__(self, q88: bool = False):
        self.clock = MasterPhasorClock(steps=16)
        self.worker1 = WorkerFPGA("Worker1_Actor", "VOICE_FORMANT", q88=q88)
        self.worker2 = WorkerFPGA("Worker2_Learner", "HEBBIAN_META", q88=q88)
        self.worker3 = WorkerFPGA("Worker3_Rolling", "VOICE_FORMANT", q88=q88)
        self.observer = KalmanStateObserver()
        self.memory = AssociativeMemoryBRAM(max_keys=512)

        self.gates_C = np.ones(8)
        self.auto_adapt = True
        self.die_temp_c = 41.5
        self.last_neurogenesis_tick = -500
        self.last_event = "BOOTED VPL HUB (80,000N RANK-128 CORTEX)"

    def request_worker3_swap(self, persona: str):
        if not self.worker3.is_reprogramming and self.worker3.persona != persona:
            self.worker3.trigger_dfx_flash(persona, flash_ticks=32)
            self.last_event = f"DFX FLASHING WORKER 3 -> {persona}"

    def step_tick(self, sensor_vec: np.ndarray, reinforce: bool = False) -> dict:
        phi, is_x0 = self.clock.step()
        x_in = np.clip(np.nan_to_num(sensor_vec, nan=0.0, posinf=1.5, neginf=-1.5), -1.5, 1.5)

        surprise = self.observer.observe(x_in)

        # Structural Auto-Neurogenesis: grow low-rank cortex (+1,000 neurons) when surprise stays high
        if (
            is_x0
            and self.auto_adapt
            and self.observer.surprise_ema > 1.02
            and (self.clock.tick_count - self.last_neurogenesis_tick > 220)
        ):
            if self.worker1.grow_neurons(count=1000):
                self.last_neurogenesis_tick = self.clock.tick_count
                self.last_event = f"NEUROGENESIS: GREW TO {self.worker1.active_neurons}/80000N"

        w1_out = self.worker1.forward(x_in, phi, self.gates_C, self.clock.tick_count)

        dw_norm = 0.0
        if reinforce or (self.auto_adapt and surprise > 0.65):
            lr = 0.045 if reinforce else 0.012
            hebb = np.outer(w1_out, x_in)
            candidate_W = 0.992 * self.worker1.W + lr * hebb
            dw = candidate_W - self.worker1.W
            dw_norm = float(np.linalg.norm(dw))
            self.worker1.stage_shadow_weights(
                candidate_W, x_in, w1_out, lr, self.clock.tick_count, is_x0 or reinforce
            )

        self.worker1.commit_on_x0(is_x0)

        if self.worker3.step_flash():
            self.last_event = f"WORKER 3 ONLINE: {self.worker3.persona}"

        if reinforce:
            lbl = self.memory.store(x_in)
            self.worker1.set_goal(x_in)
            if lbl != "NONE":
                self.last_event = f"GROUNDED & GOAL-LATCHED {lbl} ({self.worker1.active_neurons}N)"

        recall_conf, recall_label = self.memory.query(x_in)
        if recall_conf > 0.85 and self.memory.keys:
            pat_idx = (int(recall_label.split("_")[-1]) - 1) if "_" in recall_label else 0
            if 0 <= pat_idx < len(self.memory.keys):
                self.worker1.set_goal(self.memory.keys[pat_idx])

        neuron_load = 0.15 * (self.worker1.active_neurons / 8000.0)
        wm_energy = float(np.linalg.norm(self.worker1.wm_scratchpad[:self.worker1.active_neurons]))
        active_load = float(np.linalg.norm(w1_out)) + neuron_load + (0.6 if self.worker3.is_reprogramming else 0.0)
        self.die_temp_c = 0.98 * self.die_temp_c + 0.02 * (41.0 + 3.0 * active_load)

        ssm_reply = recall_label if recall_conf > 0.82 else ("GOAL_SIM" if self.worker1.goal_active else ("NOVEL" if surprise > 0.85 else "CALM"))

        return {
            "phi": phi,
            "is_x0": is_x0,
            "w1_out": w1_out,
            "surprise": surprise,
            "dw_norm": dw_norm,
            "recall_conf": recall_conf,
            "recall_label": recall_label,
            "temp": self.die_temp_c,
            "ssm_reply": ssm_reply,
            "active_neurons": self.worker1.active_neurons,
            "wm_energy": wm_energy,
            "sim_advantage": self.worker1.sim_advantage,
        }

