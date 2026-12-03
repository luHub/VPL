import os
import numpy as np

DEFAULT_FLASH_PATH = os.path.join(os.path.dirname(__file__), "vpl_qspi_flash.npz")


class QSPIFlashStorage:
    """Emulates non-volatile QSPI Flash backing up BRAM keys, Shadow Weights, & vocal mastery."""
    def __init__(self, filepath: str = DEFAULT_FLASH_PATH):
        self.filepath = filepath

    def save_checkpoint(self, hub, vocal_mastery: float):
        keys_arr = np.array(hub.memory.keys) if hub.memory.keys else np.zeros((0, 8))
        labels_arr = np.array(hub.memory.labels, dtype=str)
        np.savez(
            self.filepath,
            bram_keys=keys_arr,
            bram_labels=labels_arr,
            worker1_W=hub.worker1.W,
            vocal_mastery=np.array([vocal_mastery]),
        )

    def load_checkpoint(self, hub) -> float:
        if not os.path.exists(self.filepath):
            return 0.0
        try:
            data = np.load(self.filepath, allow_pickle=False)
            keys_arr = data["bram_keys"]
            labels_arr = data["bram_labels"]
            if len(keys_arr) > 0:
                hub.memory.keys = [keys_arr[i] for i in range(len(keys_arr))]
                hub.memory.labels = [str(lbl) for lbl in labels_arr]
            hub.worker1.W = data["worker1_W"]
            mastery = float(data["vocal_mastery"][0])
            hub.last_event = f"LOADED QSPI FLASH ({len(hub.memory.keys)} KEYS | MASTERY {int(mastery*100)}%)"
            return mastery
        except Exception:
            return 0.0

    def erase_flash(self, hub) -> float:
        if os.path.exists(self.filepath):
            os.remove(self.filepath)
        hub.memory.keys.clear()
        hub.memory.labels.clear()
        hub.last_event = "ERASED QSPI FLASH & BRAM MEMORY"
        return 0.0

