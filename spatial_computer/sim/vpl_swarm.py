import json
import socket
import time
import numpy as np

BASE_PORT = 50500
MAX_SWARM_NODES = 4

class VPLSwarmLink:
    """Multi-Node UDP Swarm Mesh (Nodes 1..4): phase-locks, shares memories/rules, & promotes winning genomes."""
    def __init__(self, node_id: int = 1):
        self.node_id = max(1, min(MAX_SWARM_NODES, node_id))
        self.peer_id = 2 if self.node_id == 1 else 1
        self.local_port = BASE_PORT + self.node_id

        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            self.sock.bind(("127.0.0.1", self.local_port))
        except OSError:
            self.node_id = 2 if self.node_id == 1 else 3
            self.peer_id = 1
            self.local_port = BASE_PORT + self.node_id
            self.sock.bind(("127.0.0.1", self.local_port))

        self.sock.setblocking(False)
        self.peer_online = False
        self.last_peer_rx = 0.0
        self.peer_phase_err = 0.0
        self.peer_gen = 1
        self.peer_fit = 0.0
        self.last_spoken_heard = ""
        self.last_rule_heard = ""
        self.pending_reply_word: str | None = None
        self.reply_delay_frames = 0
        self._sent_hashes: set[int] = set()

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
        payload: dict = {
            "node": self.node_id,
            "gen": int(generation),
            "fit": round(float(fitness), 3),
            "phase": int(hub.clock.tick_count % 16),
            "vec": [round(float(x), 3) for x in w1_out[:8]],
            "W": [[round(float(val), 4) for val in row] for row in hub.worker1.W],
        }
        if taught_vec is not None:
            vec_list = [round(float(x), 3) for x in taught_vec[:8]]
            h = hash(tuple(vec_list))
            if h not in self._sent_hashes:
                self._sent_hashes.add(h)
                payload["taught_vec"] = vec_list
        if lexicom_spoken:
            payload["spoken"] = lexicom_spoken
        if learned_rule:
            payload["rule"] = learned_rule

        raw = json.dumps(payload).encode("utf-8")
        for target_id in range(1, MAX_SWARM_NODES + 1):
            if target_id == self.node_id:
                continue
            try:
                self.sock.sendto(raw, ("127.0.0.1", BASE_PORT + target_id))
            except Exception:
                pass

    def poll_peer(self, hub, text_reader=None, mitosis=None) -> tuple[np.ndarray, bool, str | None, bool]:
        peer_influence = np.zeros(8)
        absorbed_memory = False
        synced_rule = None
        promoted_genome = False

        while True:
            try:
                data, _ = self.sock.recvfrom(8192)
                msg = json.loads(data.decode("utf-8"))
                sender = int(msg.get("node", 0))
                if sender == self.node_id or sender == 0:
                    continue
                self.peer_id = sender
                self.peer_online = True
                self.last_peer_rx = time.time()

                peer_phase = int(msg.get("phase", 0))
                local_phase = int(hub.clock.tick_count % 16)
                diff = ((peer_phase - local_phase + 8) % 16) - 8
                self.peer_phase_err = diff / 8.0
                if diff > 1 and (hub.clock.tick_count % 2 == 0):
                    hub.clock.tick_count += 1

                vec = np.array(msg.get("vec", [0.0] * 8), dtype=float)
                if len(vec) == 8:
                    peer_influence = np.maximum(peer_influence, vec * 0.42)

                if "taught_vec" in msg:
                    t_vec = np.array(msg["taught_vec"], dtype=float)
                    if len(t_vec) == 8 and np.linalg.norm(t_vec) > 0.1:
                        hub.memory.store_or_update(t_vec)
                        absorbed_memory = True
                        hub.last_event = f"SWARM NODE {sender} SYNCED NEW MEMORY"

                if "rule" in msg and text_reader is not None:
                    r_str = str(msg["rule"])
                    if r_str and r_str != self.last_rule_heard:
                        self.last_rule_heard = r_str
                        text_reader.absorb_swarm_rule(r_str, source_node=sender)
                        synced_rule = r_str
                        hub.last_event = f"SWARM RULE FROM NODE {sender}: {r_str}"

                if "spoken" in msg:
                    spoken = str(msg["spoken"])
                    self.last_spoken_heard = spoken
                    if spoken and self.reply_delay_frames == 0:
                        self.pending_reply_word = "YES_READY" if spoken in ("HELLO", "NEW_MODE", "CODE_OK") else "I_SEE_YOU"
                        self.reply_delay_frames = 22
                        hub.last_event = f"HEARD NODE {sender} SAY '{spoken}'"

                self.peer_fit = float(msg.get("fit", 0.0))
                self.peer_gen = int(msg.get("gen", 1))
                if mitosis is not None and "W" in msg:
                    if mitosis.evaluate_swarm_selection(hub, msg["W"], self.peer_fit, self.peer_gen):
                        promoted_genome = True
            except BlockingIOError:
                break
            except Exception:
                break

        if time.time() - self.last_peer_rx > 2.5:
            self.peer_online = False
            self.peer_phase_err = 0.0

        return peer_influence, absorbed_memory, synced_rule, promoted_genome

    def step_reply_timer(self) -> str | None:
        if self.reply_delay_frames > 0:
            self.reply_delay_frames -= 1
            if self.reply_delay_frames == 0:
                word = self.pending_reply_word
                self.pending_reply_word = None
                return word
        return None

    def close(self):
        try:
            self.sock.close()
        except Exception:
            pass

