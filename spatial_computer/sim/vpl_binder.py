import numpy as np


class VPLConceptBinder:
    """Unifies Text, Audio Lexicoms, and Camera Video through shared 8D VPL Attractors."""
    def __init__(self):
        # Maps text_label -> 8D prototype vector
        self.word_to_vec: dict[str, np.ndarray] = {}
        self.active_video_caption: str = ""
        self.caption_ttl: int = 0

    def bind(self, label: str, vec_8d: np.ndarray):
        """Binds a text word/rule to an 8D audio-visual state vector."""
        clean_lbl = label.strip().upper()
        norm = float(np.linalg.norm(vec_8d))
        if clean_lbl and norm > 0.15:
            self.word_to_vec[clean_lbl] = vec_8d.copy()
            self.set_video_caption(f"BOUND: {clean_lbl}", ttl=60)

    def set_video_caption(self, text: str, ttl: int = 45):
        """Displays a live semantic thought/inference caption on the OpenCV camera HUD."""
        self.active_video_caption = text[:42]
        self.caption_ttl = ttl

    def step_caption(self) -> str:
        if self.caption_ttl > 0:
            self.caption_ttl -= 1
            return self.active_video_caption
        return ""

    def match_sensor_to_word(self, sensor_vec: np.ndarray, threshold: float = 0.86) -> str | None:
        """Translates live camera/audio activity back into a bound text concept."""
        norm = float(np.linalg.norm(sensor_vec))
        if norm < 0.20 or not self.word_to_vec:
            return None
        unit_s = sensor_vec / norm
        best_sim = 0.0
        best_word = None
        for word, proto in self.word_to_vec.items():
            sim = float(np.dot(unit_s, proto / (np.linalg.norm(proto) + 1e-8)))
            if sim > best_sim:
                best_sim = sim
                best_word = word
        return best_word if best_sim >= threshold else None

