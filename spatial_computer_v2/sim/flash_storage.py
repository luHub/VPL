import json
import os
import numpy as np

SIM_DIR = os.path.dirname(__file__)
DEFAULT_FLASH_PATH = os.path.join(SIM_DIR, "vpl_qspi_flash.npz")
SHARED_RULES_PATH = os.path.join(SIM_DIR, "vpl_swarm_rules.json")
SHARED_GEN_PATH = os.path.join(SIM_DIR, "vpl_swarm_gen.json")

class QSPIFlashStorage:
    """Emulates non-volatile QSPI Flash backing up BRAM keys, Weights, mastery, Rules, & GEN status."""
    def __init__(self, filepath: str = DEFAULT_FLASH_PATH):
        self.filepath = filepath
        self.rules_json_path = SHARED_RULES_PATH
        self.gen_json_path = SHARED_GEN_PATH

    def _read_highest_swarm_gen(self, local_gen: int = 1) -> int:
        best = max(1, int(local_gen))
        if os.path.exists(self.gen_json_path):
            try:
                with open(self.gen_json_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                best = max(best, int(data.get("generation", 1)))
            except Exception:
                pass
        for fname in os.listdir(SIM_DIR):
            if fname.startswith("vpl_qspi_flash_node") and fname.endswith(".npz"):
                try:
                    other = np.load(os.path.join(SIM_DIR, fname), allow_pickle=False)
                    if "generation" in other:
                        best = max(best, int(other["generation"][0]))
                except Exception:
                    pass
        return best

    def save_checkpoint(self, hub, vocal_mastery: float, text_reader=None, generation: int = 1):
        keys_arr = np.array(hub.memory.keys) if hub.memory.keys else np.zeros((0, 8))
        labels_arr = np.array(hub.memory.labels, dtype=str)
        safe_W = np.nan_to_num(hub.worker1.W, nan=0.0, posinf=1.2, neginf=-1.2)
        norm = float(np.linalg.norm(safe_W))
        if norm > 2.8:
            safe_W *= (2.8 / norm)

        best_gen = self._read_highest_swarm_gen(generation)
        rules_dict = dict(text_reader.rule_graph) if text_reader is not None else {}
        rules_json = json.dumps(rules_dict)

        np.savez(
            self.filepath,
            bram_keys=keys_arr,
            bram_labels=labels_arr,
            worker1_W=safe_W,
            vocal_mastery=np.array([float(np.clip(vocal_mastery, 0.0, 1.0))]),
            generation=np.array([best_gen], dtype=int),
            rules_json=np.array([rules_json], dtype=str),
        )

        # Persist highest Swarm generation immediately so kill -9 never regresses GEN-N
        try:
            with open(self.gen_json_path, "w", encoding="utf-8") as f:
                json.dump({"generation": best_gen}, f)
        except Exception:
            pass

        if text_reader is not None and len(rules_dict) > 0:
            merged = {}
            if os.path.exists(self.rules_json_path):
                try:
                    with open(self.rules_json_path, "r", encoding="utf-8") as f:
                        existing = json.load(f)
                    if isinstance(existing, dict):
                        merged.update(existing)
                except Exception:
                    pass
            merged.update(rules_dict)
            with open(self.rules_json_path, "w", encoding="utf-8") as f:
                json.dump(merged, f, indent=2, sort_keys=True)

    def load_checkpoint(self, hub, text_reader=None) -> tuple[float, int]:
        if text_reader is not None and os.path.exists(self.rules_json_path):
            try:
                with open(self.rules_json_path, "r", encoding="utf-8") as f:
                    restored_rules = json.load(f)
                if isinstance(restored_rules, dict):
                    with text_reader.lock:
                        text_reader.rule_graph.update(restored_rules)
                print(f"[QSPI FLASH] Restored {len(text_reader.rule_graph)} rules from {os.path.basename(self.rules_json_path)}")
            except Exception as e:
                print(f"[QSPI FLASH WARN] Could not read rules JSON: {e}")

        highest_gen = self._read_highest_swarm_gen(1)
        if not os.path.exists(self.filepath):
            return 0.0, highest_gen

        try:
            data = np.load(self.filepath, allow_pickle=False)
            keys_arr = data["bram_keys"]
            labels_arr = data["bram_labels"]
            if len(keys_arr) > 0:
                hub.memory.keys = [np.nan_to_num(keys_arr[i], nan=0.0) for i in range(len(keys_arr))]
                hub.memory.labels = [str(lbl) for lbl in labels_arr]

            loaded_W = data["worker1_W"]
            if not np.all(np.isfinite(loaded_W)) or np.linalg.norm(loaded_W) > 3.5:
                loaded_W = np.eye(8) * 0.85
            hub.worker1.W = loaded_W
            hub.worker1.shadow_W = loaded_W.copy()

            if text_reader is not None and "rules_json" in data:
                try:
                    npz_rules = json.loads(str(data["rules_json"][0]))
                    if isinstance(npz_rules, dict):
                        with text_reader.lock:
                            text_reader.rule_graph.update(npz_rules)
                except Exception:
                    pass

            mastery = float(np.clip(data["vocal_mastery"][0], 0.0, 1.0))
            local_gen = int(data["generation"][0]) if "generation" in data else 1
            saved_gen = max(highest_gen, local_gen)
            rules_cnt = len(text_reader.rule_graph) if text_reader is not None else 0
            hub.last_event = f"LOADED GEN-{saved_gen} ({len(hub.memory.keys)} KEYS | {rules_cnt} RULES)"
            return mastery, saved_gen
        except Exception as e:
            print(f"[QSPI FLASH WARN] Flash load fallback: {e}")
            return 0.0, highest_gen

    def erase_flash(self, hub, text_reader=None) -> tuple[float, int]:
        for path in (self.filepath, self.rules_json_path, self.gen_json_path):
            if os.path.exists(path):
                os.remove(path)
        hub.memory.keys.clear()
        hub.memory.labels.clear()
        hub.worker1.W = np.eye(8) * 0.85
        hub.worker1.shadow_W = hub.worker1.W.copy()
        if text_reader is not None:
            with text_reader.lock:
                text_reader.rule_graph = {
                    "HELLO": "GREETING -> WELCOME",
                    "STATUS": "DIAGNOSTIC -> SYSTEM_OK",
                    "DREAM": "COMMAND -> REM_SLEEP",
                    "GROW": "COMMAND -> NEUROGENESIS",
                }
        hub.last_event = "ERASED FLASH, RULES & RESET TO GEN-1"
        return 0.0, 1

