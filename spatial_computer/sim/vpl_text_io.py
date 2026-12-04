import os
import sys
import select
import threading
import numpy as np


class VPLTextReader:
    """Reads non-blocking terminal text or drop-file lines & encodes them into 8D VPL trajectories."""
    def __init__(self, node_id: int = 1):
        self.node_id = node_id
        self.inbox_path = os.path.join(os.path.dirname(__file__), f"vpl_inbox_node{node_id}.txt")
        self.pending_lines: list[str] = []
        self.lock = threading.Lock()
        self.active_token_queue: list[tuple[str, np.ndarray]] = []
        self.last_read_text = ""
        self.last_inferred_text = ""

        # Associative symbolic rule graph: normalized_premise -> conclusion_string
        self.rule_graph: dict[str, str] = {
            "HELLO": "GREETING -> WELCOME",
            "STATUS": "DIAGNOSTIC -> SYSTEM_OK",
            "DREAM": "COMMAND -> REM_SLEEP",
            "GROW": "COMMAND -> NEUROGENESIS",
        }

        if not os.path.exists(self.inbox_path):
            with open(self.inbox_path, "w", encoding="utf-8") as f:
                f.write("")

        # Start non-blocking background console listener so typing never freezes the HUD
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._stdin_worker, daemon=True)
        self._thread.start()

    def _stdin_worker(self):
        while not self._stop_event.is_set():
            try:
                if sys.stdin and not sys.stdin.closed:
                    ready, _, _ = select.select([sys.stdin], [], [], 0.25)
                    if ready:
                        line = sys.stdin.readline()
                        if line and line.strip():
                            with self.lock:
                                self.pending_lines.append(line.strip())
                else:
                    self._stop_event.wait(0.5)
            except Exception:
                self._stop_event.wait(0.5)

    def _poll_inbox_file(self):
        try:
            if os.path.exists(self.inbox_path) and os.path.getsize(self.inbox_path) > 0:
                with open(self.inbox_path, "r", encoding="utf-8") as f:
                    lines = [ln.strip() for ln in f.readlines() if ln.strip()]
                with open(self.inbox_path, "w", encoding="utf-8") as f:
                    f.write("")
                if lines:
                    with self.lock:
                        self.pending_lines.extend(lines)
        except Exception:
            pass

    def encode_text_to_vector(self, text: str) -> np.ndarray:
        """Deterministically maps any word or phrase into a distinct 8D phasor energy signature."""
        clean = text.strip().upper()
        if not clean:
            return np.zeros(8)
        vec = np.zeros(8, dtype=float)
        for pos, ch in enumerate(clean):
            code = ord(ch)
            band = (code * 7 + pos * 3) % 8
            phase_harmonic = np.cos((code + pos * 11) * 0.37)
            vec[band] += 0.55 + 0.35 * phase_harmonic
        norm = float(np.linalg.norm(vec))
        if norm > 1e-6:
            vec = (vec / norm) * 1.25
        return np.clip(vec, 0.0, 1.5)

    def learn_rule(self, raw_rule_text: str) -> str:
        """Parses 'A -> B' or 'A = B' into the associative rule graph."""
        sep = "->" if "->" in raw_rule_text else ("=" if "=" in raw_rule_text else None)
        if not sep:
            return ""
        left, right = [part.strip().upper() for part in raw_rule_text.split(sep, 1)]
        if left and right:
            self.rule_graph[left] = right
            return f"{left} -> {right}"
        return ""

    def infer_chain(self, query_text: str, max_hops: int = 4) -> str:
        """Performs multi-hop deductive inference across learned symbolic rules (A -> B -> C)."""
        curr = query_text.strip().upper()
        visited = {curr}
        chain = [curr]
        for _ in range(max_hops):
            # Exact match or substring key match
            nxt = self.rule_graph.get(curr)
            if nxt is None:
                for k, v in self.rule_graph.items():
                    if k in curr:
                        nxt = v
                        break
            if nxt is None or nxt in visited:
                break
            visited.add(nxt)
            chain.append(nxt)
            curr = nxt
        return " => ".join(chain) if len(chain) > 1 else ""

    def step_text_intake(self) -> tuple[np.ndarray, str | None, str | None]:
        """Returns (text_8d_vec, raw_sentence_read, inferred_conclusion) on each frame."""
        self._poll_inbox_file()

        with self.lock:
            new_lines = list(self.pending_lines)
            self.pending_lines.clear()

        raw_read = None
        inferred = None

        for line in new_lines:
            self.last_read_text = line
            raw_read = line
            learned = self.learn_rule(line)
            if learned:
                inferred = f"LEARNED RULE: {learned}"
                self.last_inferred_text = inferred
                self.active_token_queue.append((learned, self.encode_text_to_vector(learned)))
            else:
                chain = self.infer_chain(line)
                if chain:
                    inferred = chain
                    self.last_inferred_text = chain
                else:
                    self.last_inferred_text = f"READ: {line.upper()}"
                # Stream each word across consecutive frames so the 80,000N cortex integrates sequence order
                for tok in line.split():
                    self.active_token_queue.append((tok, self.encode_text_to_vector(tok)))

        if self.active_token_queue:
            _, vec = self.active_token_queue.pop(0)
            return vec, raw_read, inferred

        return np.zeros(8), raw_read, inferred

    def close(self):
        self._stop_event.set()

