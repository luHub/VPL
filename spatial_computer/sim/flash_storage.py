import json
import os
import numpy as np

DEFAULT_FLASH_PATH = os.path.join(os.path.dirname(__file__), "vpl_qspi_flash.npz")


class QSPIFlashStorage:
    """Emulates non-volatile QSPI Flash backing up BRAM keys, Shadow Weights, mastery, & Text Rules."""
    def __init__(self, filepath: str = DEFAULT_FLASH_PATH):
        self.filepath = filepath
        self.rules_json_path = filepath.replace(".npz", "_rules.json")

    def save_checkpoint(self, hub, vocal_mastery: float, text_reader=None):
        keys_arr = np.array(hub.memory.keys) if hub.memory.keys else np.zeros((0, 8))
        labels_arr = np.array(hub.memory.labels, dtype=str)
        safe_W = np.nan_to_num(hub.worker1.W, nan=0.0, posinf=1.2, neginf=-1.2)
        norm = float(np.linalg.norm(safe_W))
        if norm > 2.8:
            safe_W *= (2.8 / norm)

        rules_dict = dict(text_reader.rule_graph) if text_reader is not None else {}
        rules_json = json.dumps(rules_dict)

        np.savez(
            self.filepath,
            bram_keys=keys_arr,
            bram_labels=labels_arr,
            worker1_W=safe_W,
            vocal_mastery=np.array([float(np.clip(vocal_mastery, 0.0, 1.0))]),
            rules_json=np.array([rules_json], dtype=str),
        )

        # Also export a clean, human-readable JSON file of all learned rules
        if text_reader is not None:
            try:
                with open(self.rules_json_path, "w", encoding="utf-8") as f:
                    json.dump(rules_dict, f, indent=2, sort_keys=True)
            except Exception:
                pass

    def load_checkpoint(self, hub, text_reader=None) -> float:
        if not os.path.exists(self.filepath):
            return 0.0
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

            if text_reader is not None:
                if os.path.exists(self.rules_json_path):
                    with open(self.rules_json_path, "r", encoding="utf-8") as f:
                        restored_rules = json.load(f)
                    if isinstance(restored_rules, dict):
                        text_reader.rule_graph.update(restored_rules)
                elif "rules_json" in data:
                    restored_rules = json.loads(str(data["rules_json"][0]))
                    if isinstance(restored_rules, dict):
                        text_reader.rule_graph.update(restored_rules)

            mastery = float(np.clip(data["vocal_mastery"][0], 0.0, 1.0))
            rules_cnt = len(text_reader.rule_graph) if text_reader is not None else 0
            hub.last_event = f"LOADED FLASH ({len(hub.memory.keys)} KEYS | {rules_cnt} RULES)"
            return mastery
        except Exception:
            return 0.0

    def erase_flash(self, hub, text_reader=None) -> float:
        for path in (self.filepath, self.rules_json_path):
            if os.path.exists(path):
                os.remove(path)
        hub.memory.keys.clear()
        hub.memory.labels.clear()
        hub.worker1.W = np.eye(8) * 0.85
        hub.worker1.shadow_W = hub.worker1.W.copy()
        if text_reader is not None:
            text_reader.rule_graph = {
                "HELLO": "GREETING -> WELCOME",
                "STATUS": "DIAGNOSTIC -> SYSTEM_OK",
                "DREAM": "COMMAND -> REM_SLEEP",
                "GROW": "COMMAND -> NEUROGENESIS",
            }
        hub.last_event = "ERASED QSPI FLASH, BRAM & TEXT RULES"
        return 0.0

