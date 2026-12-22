import numpy as np

def quantize_q88(arr: np.ndarray, enabled: bool = False) -> np.ndarray:
    """Emulates 16-bit Q8.8 fixed-point FPGA register precision."""
    if not enabled:
        return arr
    scaled = np.clip(np.round(arr * 256.0), -32768, 32767)
    return scaled / 256.0

class PhasorClock:
    """Counter-less complex-plane phasor clock: phi_{t+1} = exp(j*2*pi/N) * phi_t."""
    def __init__(self, period: int = 64):
        self.period = period
        self.omega = np.exp(1j * 2.0 * np.pi / period)
        self.phi = 1.0 + 0.0j
        self.tick_count = 0

    def step(self) -> complex:
        self.phi *= self.omega
        # Renormalize periodically to prevent floating-point drift
        if self.tick_count % self.period == 0:
            self.phi /= abs(self.phi)
        self.tick_count += 1
        return self.phi

    @property
    def phase_idx(self) -> int:
        angle = np.angle(self.phi) % (2.0 * np.pi)
        return int((angle / (2.0 * np.pi)) * self.period) % self.period

class VPLStateMachine:
    """Discrete-time VPL hardware module: c_{t+1} = C(x_t) M c_t, x_{t+1} = D(c_t, x_t)."""
    def __init__(self, M: np.ndarray, c0: np.ndarray, x0: np.ndarray, q88: bool = False):
        self.M = M
        self.c = c0.copy()
        self.x = x0.copy()
        self.q88 = q88

    def hyperplane_guards(self, x: np.ndarray) -> np.ndarray:
        """Diagonal condition matrix C(x_t) = diag(gamma_i(x_t))."""
        return (x[: len(self.c)] > 0.0).astype(float)

    def step(self, datapath_fn) -> np.ndarray:
        if np.all(self.c == 0):
            return self.x  # Zero-vector halting (c_T = 0)
        C_diag = self.hyperplane_guards(self.x)
        self.c = C_diag * (self.M @ self.c)
        self.x = quantize_q88(datapath_fn(self.c, self.x), self.q88)
        return self.x

