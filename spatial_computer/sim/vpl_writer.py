import os
from datetime import datetime
import numpy as np

SYLLABLE_ALPHABET = ["KA", "LU", "MI", "SO", "RA", "TE", "NO", "VI"]


class VPLSymbolicWriter:
    """Translates 8D VPL state vectors into calligraphic ink strokes, phonetic words, & journal logs."""
    def __init__(self, node_id: int = 1, max_scroll_glyphs: int = 7):
        self.node_id = node_id
        self.filepath = os.path.join(os.path.dirname(__file__), f"vpl_journal_node{node_id}.md")
        self.last_written_tick = -200
        self.recent_phrase = "READY"
        self.max_scroll_glyphs = max_scroll_glyphs

        # Stores recent written ideograms: list of dicts with x_pts, y_pts, word, color
        self.scroll_history: list[dict] = []

        if not os.path.exists(self.filepath):
            with open(self.filepath, "w", encoding="utf-8") as f:
                f.write(f"# VPL Spatial Computer — Autonomous Calligraphic Journal (Node {node_id})\n\n")

    def state_to_word(self, state_vec: np.ndarray) -> str:
        """Converts the top 3 active channels of an 8D state vector into a pronounceable VPL word."""
        vec = np.abs(np.asarray(state_vec, dtype=float))[:8]
        if np.max(vec) < 0.12:
            return "SIL"
        top3 = np.argsort(vec)[-3:][::-1]
        return "-".join(SYLLABLE_ALPHABET[i] for i in top3)

    def _synthesize_calligraphy_stroke(self, state_vec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Generates a continuous, open calligraphic ink brush stroke from an 8D VPL state vector."""
        vec = np.asarray(state_vec, dtype=float)[:8]
        # Open parametric curve t in [0.15*pi, 1.85*pi] so each glyph looks like a hand-drawn brush character
        t = np.linspace(0.15 * np.pi, 1.85 * np.pi, 90)
        z = 0.28 * np.exp(1j * t)
        for k in range(6):
            amp = float(np.clip(vec[k], -1.2, 1.2))
            z += 0.14 * amp * np.exp(1j * ((k + 2) * t + 0.4 * vec[(k + 2) % 8]))

        # Normalize glyph cleanly into a [-0.42, +0.42] bounding box
        gx, gy = np.real(z), np.imag(z)
        span = max(float(np.ptp(gx)), float(np.ptp(gy)), 1e-4)
        gx = (gx - np.mean(gx)) / span * 0.82
        gy = (gy - np.mean(gy)) / span * 0.82
        return gx, gy

    def write_glyph(self, tick: int, event_type: str, state_vec: np.ndarray, color: str = "#58a6ff", note: str = ""):
        """Inks a new calligraphic ideogram onto the live scroll and logs it to disk."""
        if tick - self.last_written_tick < 45 and event_type == "OBSERVATION":
            return
        self.last_written_tick = tick

        word = self.state_to_word(state_vec)
        gx, gy = self._synthesize_calligraphy_stroke(state_vec)
        self.recent_phrase = f"{word} [{event_type}]"

        self.scroll_history.append({
            "gx": gx,
            "gy": gy,
            "word": word,
            "tag": event_type,
            "color": color,
        })
        if len(self.scroll_history) > self.max_scroll_glyphs:
            self.scroll_history.pop(0)

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        line = f"- **[{ts} | Tick {tick:05d}]** `{word}` — *{event_type}*: {note}\n"
        try:
            with open(self.filepath, "a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass

