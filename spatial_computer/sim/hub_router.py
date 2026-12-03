import numpy as np
from .vpl_core import PhasorClock
from .workers import WorkerFPGA, SynapticLearnerFPGA
from .memory_observer import BRAMMemoryFabric, KalmanStateObserver

class HubStarRouter:
    """Hub FPGA Static Shell: Coordinates all organs over 64-bit VPL Latent Sockets."""
    def __init__(self, q88: bool = False):
        self.clock = PhasorClock(period=64)
        self.worker1 = WorkerFPGA(1, "ACTOR_CORTEX", q88=q88)
        self.worker2_learner = SynapticLearnerFPGA(q88=q88)
        self.worker3 = WorkerFPGA(3, "VOICE_FORMANT", q88=q88)
        self.memory = BRAMMemoryFabric()
        self.observer = KalmanStateObserver()

        self.x0_handover_buffer = np.zeros(8)
        self.auto_adapt = True
        self.gates_C = np.zeros(4)  # [wake, actor, memory, adapt]
        self.last_event = "SYSTEM READY (PHASOR LOCKED)"
        self._was_flashing = False

    def request_worker3_swap(self, new_persona: str):
        if not self.worker3.is_reprogramming and self.worker3.persona != new_persona:
            self.x0_handover_buffer = self.worker3.x.copy()
            self.worker3.trigger_reprogram(new_persona)
            self.last_event = f"DFX/SPI FLASHING WORKER 3 -> {new_persona}"

    def step_tick(self, sensor_vec: np.ndarray, reinforce: bool = False) -> dict:
        phi = self.clock.step()
        energy = float(np.linalg.norm(sensor_vec))

        # 1. Analog SPICE Front-End Wake-Up Hyperplane Guard
        wake_gate = 1.0 if energy > 0.06 else 0.0
        surprise = self.observer.update(sensor_vec, active_workers=2 if self.worker3.is_reprogramming else 3)
        recall_conf, recall_label = self.memory.recall(sensor_vec)

        # Diagonal Condition Matrix C(x_t) = diag(gamma_i)
        self.gates_C = np.array([
            wake_gate,
            1.0,
            1.0 if recall_conf > 0.78 else 0.0,
            1.0 if surprise > 0.55 else 0.0,
        ])

        # 2. Check if Worker 3 just completed its ~15ms bitstream reload
        if self._was_flashing and not self.worker3.is_reprogramming:
            self.worker3.inject_state_x0(self.x0_handover_buffer)
            self.last_event = f"HANDOVER x0 COMPLETE: {self.worker3.persona} ONLINE"
        self._was_flashing = self.worker3.is_reprogramming

        # 3. Autonomous Adaptation Trigger (Surprise-driven rolling reconfiguration)
        if self.auto_adapt and surprise > 0.75 and not self.worker3.is_reprogramming:
            next_mode = "ADAPTIVE_DENOISE" if self.worker3.persona != "ADAPTIVE_DENOISE" else "VOICE_FORMANT"
            self.request_worker3_swap(next_mode)

        # 4. Execute Worker Cortex + Fast Synaptic Learner Feedback Loop
        w1_out = self.worker1.tick(sensor_vec, phi)
        dw = self.worker2_learner.compute_delta_w(sensor_vec, w1_out, reinforce, surprise)
        w1_out = self.worker1.tick(sensor_vec, phi, delta_W=dw)
        w3_out = self.worker3.tick(w1_out, phi)

        # 5. Update BRAM Memory Fabric
        self.memory.write_ring(self.clock.phase_idx, w1_out)
        if reinforce:
            self.memory.store_pattern(sensor_vec, f"PATTERN_{len(self.memory.keys)+1}")
            self.last_event = f"GROUNDED NEW PATTERN #{len(self.memory.keys)} IN BRAM"

        return {
            "phi": phi,
            "surprise": surprise,
            "recall_conf": recall_conf,
            "recall_label": recall_label,
            "w1_out": w1_out,
            "w3_out": w3_out,
            "dw_norm": self.worker2_learner.last_delta_norm,
            "temp": self.observer.die_temp_c,
        }

