import json
import socket
import numpy as np


class VPLSwarmLink:
    """Zero-lag Multi-Node UDP Swarm Mesh: phase-locking, memory/rule sharing, & Genetic Selection."""
    MAX_SWARM_NODES = 8

    def __init__(self, node_id: int = 1, base_port: int = 50500):
        self.base_port = base_port
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.setblocking(False)

        # Bind to requested node port, or automatically claim next free Swarm port (50501..50508)
        bound_id = node_id
        for candidate_id in [node_id] + [i for i in range(1, self.MAX_SWARM_NODES + 1) if i != node_id]:
            try:
                self.sock.bind(("127.0.0.1", base_port + candidate_id))
                bound_id = candidate_id
                break
            except OSError:
                continue

        self.node_id = bound_id
        self.peer_id = 2 if self.node_id == 1 else 1
        self.local_addr = ("127.0.0.1", base_port + self.node_id)

        self.peer_online = False
        self.peer_last_seen = 0
        self.phase_lock_error = 0.0
        self.pending_reply_word = None
        self.reply_countdown = 0

    def broadcast_state(
        self,
        hub,
        w1_out: np.ndarray,
        taught_vec: np.ndarray | None = None,
        lexicom_spoken: str | None = None,
        learned_rule: str | None = None,
        fitness: float = 0.0,
        generation: int = 1,
    ):
        """Broadcasts 64-bit VPL state + phasor phase + memories/rules + genome to all Swarm peers."""
        share_genome = (hub.clock.tick_count % 32 == 0)
        payload = {
            "node": self.node_id,
            "phi_angle": float(np.angle(hub.clock.phi)),
            "x_state": np.round(w1_out, 4).tolist(),
            "surprise": round(float(hub.observer.surprise_et), 3),
            "persona": hub.worker3.persona,
            "taught_vec": np.round(taught_vec, 4).tolist() if taught_vec is not None else None,
            "lexicom": lexicom_spoken,
            "learned_rule": learned_rule,
            "fitness": round(float(fitness), 3),
            "gen": int(generation),
            "w_genome": np.round(hub.worker1.W, 4).tolist() if share_genome else None,
        }
        raw_bytes = json.dumps(payload).encode("utf-8")
        for target_id in range(1, self.MAX_SWARM_NODES + 1):
            if target_id == self.node_id:
                continue
            try:
                self.sock.sendto(raw_bytes, ("127.0.0.1", self.base_port + target_id))
            except Exception:
                pass

    def poll_peer(self, hub, text_reader=None, mitosis=None) -> tuple[np.ndarray, bool, str | None, bool]:
        """Receives peer packets, phase-locks clock, absorbs memories/rules, & runs selection."""
        peer_vec = np.zeros(8)
        absorbed_memory = False
        synced_rule = None
        promoted_genome = False

        while True:
            try:
                data, _ = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            except Exception:
                break

            try:
                msg = json.loads(data.decode("utf-8"))
            except Exception:
                continue

            sender_id = int(msg.get("node", self.peer_id))
            if sender_id == self.node_id:
                continue

            self.peer_id = sender_id
            self.peer_online = True
            self.peer_last_seen = hub.clock.tick_count

            # 1. Kuramoto Phase-Locking
            local_angle = float(np.angle(hub.clock.phi))
            peer_angle = float(msg.get("phi_angle", local_angle))
            err = np.sin(peer_angle - local_angle)
            self.phase_lock_error = abs(float(err))
            hub.clock.phi *= np.exp(1j * 0.12 * err)
            hub.clock.phi /= abs(hub.clock.phi)

            # 2. Extract peer's 8D latent state vector
            raw_x = msg.get("x_state")
            if raw_x and len(raw_x) == 8:
                peer_vec = np.maximum(peer_vec, np.array(raw_x, dtype=float) * 0.35)

            # 3. Peer-to-Peer Memory Absorption
            taught = msg.get("taught_vec")
            if taught is not None and len(taught) == 8:
                new_proto = np.array(taught, dtype=float)
                already_known = any(
                    float(np.dot(k, new_proto) / (np.linalg.norm(k) * np.linalg.norm(new_proto) + 1e-8)) > 0.92
                    for k in hub.memory.keys
                )
                if not already_known:
                    label = f"PATTERN_{len(hub.memory.keys) + 1}"
                    hub.memory.keys.append(new_proto)
                    hub.memory.labels.append(label)
                    hub.last_event = f"SWARM LEARNED {label} FROM NODE {sender_id}!"
                    absorbed_memory = True

            # 4. Peer-to-Peer Symbolic Text Rule Synchronization
            rule_str = msg.get("learned_rule")
            if rule_str and text_reader is not None:
                learned = text_reader.learn_rule(rule_str)
                if learned:
                    synced_rule = learned
                    hub.last_event = f"SWARM SYNCED RULE: {learned}"

            # 5. Darwinian Swarm Selection (Crossover & Promotion of Superior Genomes)
            if mitosis is not None:
                p_fit = float(msg.get("fitness", 0.0))
                p_gen = int(msg.get("gen", 1))
                p_genome = msg.get("w_genome")
                if mitosis.evaluate_swarm_selection(hub, p_genome, p_fit, p_gen):
                    promoted_genome = True

            # 6. Schedule acknowledging Lexicom reply
            peer_lex = msg.get("lexicom")
            if peer_lex and self.reply_countdown <= 0:
                self.pending_reply_word = "YES_READY" if peer_lex == "HELLO" else "SYSTEM_OK"
                self.reply_countdown = 12

        if self.peer_online and (hub.clock.tick_count - self.peer_last_seen > 120):
            self.peer_online = False

        return peer_vec, absorbed_memory, synced_rule, promoted_genome

    def step_reply_timer(self) -> str | None:
        if self.reply_countdown > 0:
            self.reply_countdown -= 1
            if self.reply_countdown == 0 and self.pending_reply_word:
                word = self.pending_reply_word
                self.pending_reply_word = None
                return word
        return None

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass

