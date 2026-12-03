import numpy as np

class BRAMMemoryFabric:
    """Hippocampus FPGA: Phasor-indexed circular buffer + associative key-value recall."""
    def __init__(self, ring_size: int = 64, max_keys: int = 32):
        self.ring_buffer = np.zeros((ring_size, 8))
        self.keys = []
        self.labels = []
        self.max_keys = max_keys

    def write_ring(self, phase_idx: int, latent: np.ndarray):
        self.ring_buffer[phase_idx % len(self.ring_buffer)] = latent

    def store_pattern(self, latent: np.ndarray, label: str = "GROUNDED_CUE"):
        norm = np.linalg.norm(latent)
        if norm < 1e-4:
            return
        unit_vec = latent / norm
        if len(self.keys) >= self.max_keys:
            self.keys.pop(0)
            self.labels.pop(0)
        self.keys.append(unit_vec)
        self.labels.append(label)

    def recall(self, latent: np.ndarray) -> tuple[float, str]:
        norm = np.linalg.norm(latent)
        if not self.keys or norm < 0.08:
            return 0.0, "NONE"
        unit_vec = latent / norm
        sims = [float(np.dot(unit_vec, k)) for k in self.keys]
        best_idx = int(np.argmax(sims))
        return sims[best_idx], self.labels[best_idx]

class KalmanStateObserver:
    """Control-Theoretic Self-Model: Estimates hidden state and surprise residual e_t."""
    def __init__(self):
        self.x_hat = np.zeros(8)
        self.A = np.eye(8) * 0.85  # State transition model
        self.K = np.eye(8) * 0.45  # Steady-state Kalman gain
        self.surprise_et = 0.0
        self.die_temp_c = 41.0

    def update(self, y_meas: np.ndarray, active_workers: int) -> float:
        x_pred = self.A @ self.x_hat
        residual = y_meas - x_pred
        self.x_hat = x_pred + self.K @ residual
        self.surprise_et = float(np.linalg.norm(residual))
        # Proprioceptive self-telemetry (x_self): thermal drift from active fabric
        target_temp = 38.0 + active_workers * 2.2 + self.surprise_et * 3.0
        self.die_temp_c += 0.05 * (target_temp - self.die_temp_c)
        return self.surprise_et

