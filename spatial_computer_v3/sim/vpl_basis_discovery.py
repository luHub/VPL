import json
import os
import numpy as np


class RecursiveBasisEngine:
    """
    Recursive Vector Space Discovery via Modified Gram-Schmidt (MGS)
    Orthogonal Basis Expansion with Q8.8 Fixed-Point Quantization.
    """

    def __init__(self, ambient_dim: int = 16, max_dims: int = 16, novelty_thresh: float = 0.32, state_path: str | None = None):
        self.ambient_dim = ambient_dim
        self.max_dims = max_dims
        self.novelty_thresh = novelty_thresh
        self.state_path = state_path or os.path.join(os.path.dirname(__file__), "vpl_discovered_basis.json")

        # Orthonormal basis rows: shape (k, ambient_dim)
        self.basis: list[np.ndarray] = []
        # Recursive lifted evolution operator M^(k): shape (k, k)
        self.M_lifted = np.zeros((0, 0), dtype=np.float32)
        self.labels: list[str] = []
        self.discovery_events: int = 0
        self._load()

    @staticmethod
    def quantize_q88(arr: np.ndarray) -> np.ndarray:
        return np.round(np.clip(arr, -128.0, 127.996) * 256.0) / 256.0

    def orthogonal_residual(self, x: np.ndarray) -> tuple[np.ndarray, float, np.ndarray]:
        """Compute Modified Gram-Schmidt residual e_perp = x - sum <x, v_i> v_i."""
        vec = np.asarray(x, dtype=np.float32).flatten()
        if vec.size < self.ambient_dim:
            vec = np.pad(vec, (0, self.ambient_dim - vec.size))
        else:
            vec = vec[: self.ambient_dim]

        norm_x = float(np.linalg.norm(vec))
        if norm_x < 1e-6:
            return np.zeros(self.ambient_dim, dtype=np.float32), 0.0, np.zeros(len(self.basis), dtype=np.float32)

        unit_x = vec / norm_x
        coords = np.zeros(len(self.basis), dtype=np.float32)
        residual = unit_x.copy()

        # Two-pass Modified Gram-Schmidt for numerical & Q8.8 stability
        for _ in range(2):
            for i, v in enumerate(self.basis):
                proj = float(np.dot(residual, v))
                coords[i] += proj
                residual = residual - proj * v

        res_norm = float(np.linalg.norm(residual))
        return residual, res_norm, coords

    def observe_and_discover(self, x: np.ndarray, surprise: float, label_hint: str = "") -> dict | None:
        """
        If surprise is high and residual ||P_perp x|| exceeds novelty_thresh,
        mint a new orthogonal basis vector v_{k+1} and lift M^(k) -> M^(k+1).
        """
        residual, res_norm, coords = self.orthogonal_residual(x)

        # Update recursive transition couplings between active coordinates
        if len(self.basis) > 0 and np.linalg.norm(coords) > 1e-4:
            c_norm = coords / (float(np.linalg.norm(coords)) + 1e-6)
            self.M_lifted = 0.96 * self.M_lifted + 0.04 * np.outer(c_norm, c_norm)

        if surprise < 1.35 or res_norm < self.novelty_thresh or len(self.basis) >= self.max_dims:
            return None

        # Normalize and quantize new orthogonal axis to Q8.8
        v_new = self.quantize_q88(residual / res_norm)
        v_norm = float(np.linalg.norm(v_new))
        if v_norm < 1e-5:
            return None
        v_new = v_new / v_norm

        k = len(self.basis)
        self.basis.append(v_new)
        tag = label_hint.strip().upper() if label_hint.strip() else f"DIM_{k}_PHI_{k % 16}"
        self.labels.append(tag)
        self.discovery_events += 1

        # Lift evolution matrix M^(k) -> M^(k+1) with cross-coupling terms
        new_M = np.zeros((k + 1, k + 1), dtype=np.float32)
        if k > 0:
            new_M[:k, :k] = self.M_lifted
            coupling = self.quantize_q88(coords * 0.25)
            new_M[k, :k] = coupling
            new_M[:k, k] = coupling
        new_M[k, k] = 0.875  # Q8.8 resonant eigenvalue (224 / 256)
        eig = np.linalg.eigvalsh(new_M)
        spec = float(np.max(np.abs(eig))) if eig.size else 0.0
        if spec > 0.96:
            new_M = self.quantize_q88(new_M * (0.96 / spec))
        self.M_lifted = new_M
        self._save()

        return {
            "dim_index": k,
            "total_dims": k + 1,
            "residual_norm": round(res_norm, 4),
            "label": tag,
        }

    def summary(self) -> str:
        if not self.basis:
            return "[BASIS ENGINE] 0 orthogonal dimensions minted yet (awaiting high-surprise residual)."
        eig = np.linalg.eigvalsh(self.M_lifted)
        spec_rad = float(np.max(np.abs(eig))) if eig.size else 0.0
        dims_preview = ", ".join(f"v{i}:{lbl}" for i, lbl in enumerate(self.labels[:8]))
        return f"[BASIS ENGINE] Dims={len(self.basis)}/{self.max_dims} | SpectralRadius(M)={spec_rad:.3f} | {dims_preview}"

    def _save(self) -> None:
        try:
            data = {
                "ambient_dim": self.ambient_dim,
                "labels": self.labels,
                "basis": [v.tolist() for v in self.basis],
                "M_lifted": self.M_lifted.tolist(),
                "discovery_events": self.discovery_events,
            }
            with open(self.state_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=2)
        except Exception:
            pass

    def _load(self) -> None:
        if not os.path.exists(self.state_path):
            return
        try:
            data = json.load(open(self.state_path, "r", encoding="utf-8"))
            self.labels = list(data.get("labels", []))
            self.basis = [np.asarray(row, dtype=np.float32) for row in data.get("basis", [])]
            m_raw = data.get("M_lifted", [])
            if m_raw:
                self.M_lifted = np.asarray(m_raw, dtype=np.float32)
            self.discovery_events = int(data.get("discovery_events", len(self.basis)))
        except Exception:
            self.basis = []
            self.labels = []
            self.M_lifted = np.zeros((0, 0), dtype=np.float32)
