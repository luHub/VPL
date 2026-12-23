import numpy as np
from .vpl_core import quantize_q88

class WorkerFPGA:
    """Standardized 64-bit VPL Latent Socket Worker with DFX/SPI hot-swap support."""
    def __init__(self, worker_id: int, persona: str, q88: bool = False):
        self.worker_id = worker_id
        self.persona = persona
        self.q88 = q88
        self.x = np.zeros(8, dtype=float)
        self.W = np.eye(8) * 0.6 + np.random.randn(8, 8) * 0.15
        self.flash_ticks_remaining = 0  # >0 means FPGA is wiping/reprogramming
        self.flash_total_ticks = 58     # ~15 ms at 3,840 ticks/sec

    @property
    def is_reprogramming(self) -> bool:
        return self.flash_ticks_remaining > 0

    def trigger_reprogram(self, new_persona: str):
        self.persona = new_persona
        self.flash_ticks_remaining = self.flash_total_ticks

    def inject_state_x0(self, x0: np.ndarray):
        self.x = quantize_q88(x0.copy(), self.q88)
        # Load deterministic weights for the newly flashed bitstream persona
        rng = np.random.default_rng(abs(hash(self.persona)) % (2**32))
        self.W = quantize_q88(np.eye(8) * 0.5 + rng.normal(0, 0.2, (8, 8)), self.q88)

    def tick(self, latent_in: np.ndarray, phi: complex, delta_W: np.ndarray = None) -> np.ndarray:
        if self.is_reprogramming:
            self.flash_ticks_remaining -= 1
            return np.zeros(8)  # Hardware-decoupled during SPI/ICAP flashing

        if delta_W is not None:
            self.W = quantize_q88(np.clip(self.W + delta_W, -2.0, 2.0), self.q88)

        # Persona-specific VPL datapath D(c_t, x_t)
        if self.persona == "ACTOR_CORTEX":
            raw = self.W @ latent_in
            self.x = np.maximum(0.0, raw)  # Diode ReLU hyperplane guard
        elif self.persona == "VOICE_FORMANT":
            rot = np.cos(np.angle(phi)) * 0.2
            self.x = np.tanh(self.W @ latent_in + rot)
        elif self.persona == "ADAPTIVE_DENOISE":
            # Soft-threshold spectral noise gate
            gated = np.where(np.abs(latent_in) > 0.12, latent_in * 0.85, 0.0)
            self.x = self.W @ gated
        elif self.persona == "PHASOR_SYNTH":
            harmonics = np.array([np.real(phi**(k+1)) for k in range(8)])
            self.x = 0.5 * latent_in + 0.5 * harmonics

        self.x = quantize_q88(self.x, self.q88)
        return self.x

class SynapticLearnerFPGA:
    """Worker 2: Computes fast Hebbian / error-driven weight updates (Delta-W)."""
    def __init__(self, lr: float = 0.04, q88: bool = False):
        self.lr = lr
        self.q88 = q88
        self.last_delta_norm = 0.0

    def compute_delta_w(self, pre: np.ndarray, post: np.ndarray, reinforce: bool, surprise: float) -> np.ndarray:
        if not reinforce and surprise < 0.35:
            self.last_delta_norm = 0.0
            return np.zeros((8, 8))
        gain = self.lr * (2.5 if reinforce else 0.5)
        # Hebbian outer-product plasticity with weight decay
        dw = gain * (np.outer(post, pre) - 0.1 * np.eye(8))
        dw = quantize_q88(dw, self.q88)
        self.last_delta_norm = float(np.linalg.norm(dw))
        return dw

