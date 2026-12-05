import time
import numpy as np

class VPLRuleFeedbackEngine:
    """Feeds inferred rules back into sensory/output channels for richer multi-hop expression."""
    def __init__(self, cooldown_sec: float = 3.5):
        self.cooldown_sec = cooldown_sec
        self.last_feedback_time = 0.0
        self.last_fed_token = ""

    def compose_rich_vector(self, chain_text: str, text_reader, base_vec: np.ndarray) -> tuple[np.ndarray, int]:
        """Blends 8D phasor vectors across every hop in 'A => B => C' for richer audio & calligraphy."""
        tokens = [t.strip() for t in chain_text.replace("->", "=>").split("=>") if t.strip()]
        depth = max(1, len(tokens))
        if not tokens:
            return base_vec, 1

        composed = base_vec.copy()
        weights = [0.55, 0.30, 0.20, 0.15]
        for i, tok in enumerate(tokens[:4]):
            w = weights[i]
            tok_vec = text_reader.encode_text_to_vector(tok)
            # Phase-rotate each hop slightly so multi-hop thoughts create richer harmonic chords
            shifted = np.roll(tok_vec, i)
            composed = composed + w * shifted

        norm = float(np.linalg.norm(composed))
        if norm > 1.8:
            composed *= (1.8 / norm)
        return composed, depth

    def feedback_conclusion(self, chain_text: str, text_reader) -> str | None:
        """Re-injects the tail concept of an output chain back into VPLTextReader to continue thinking."""
        now = time.time()
        if now - self.last_feedback_time < self.cooldown_sec:
            return None

        tokens = [t.strip().upper() for t in chain_text.replace("->", "=>").split("=>") if t.strip()]
        if len(tokens) < 2:
            return None

        tail = tokens[-1]
        # Only feed back if tail is a subject of another rule we haven't just echoed
        if tail != self.last_fed_token and tail in text_reader.rule_graph:
            self.last_feedback_time = now
            self.last_fed_token = tail
            with text_reader.lock:
                text_reader.pending_lines.append(tail)
            return tail
        return None

