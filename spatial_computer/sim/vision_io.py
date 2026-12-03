import cv2
import numpy as np


class CameraVisionIO:
    """Simulates MIPI Camera input & VPL foveated ROI video output with auto noise calibration."""
    def __init__(self, cam_idx: int = 0):
        self.cap = cv2.VideoCapture(cam_idx)
        self.prev_gray = None
        self.noise_floor = np.full(8, 0.04, dtype=float)
        self.calib_frames = 30  # Auto-calibrates ambient pixel flicker on first 30 frames

    def read_visual_bands(self) -> tuple[np.ndarray, np.ndarray | None]:
        if not self.cap or not self.cap.isOpened():
            return np.zeros(8), None
        ok, frame = self.cap.read()
        if not ok:
            return np.zeros(8), None

        frame = cv2.flip(frame, 1)
        small = cv2.resize(frame, (320, 240))
        # Slight Gaussian blur removes webcam sensor salt-and-pepper grain
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32) / 255.0

        if self.prev_gray is None:
            self.prev_gray = gray
            return np.zeros(8), small

        diff = np.abs(gray - self.prev_gray)
        self.prev_gray = gray

        tiles = np.array_split(diff, 8, axis=1)
        raw_bands = np.array([float(np.mean(t)) for t in tiles])

        # Automatically learn room lighting / sensor noise floor during startup
        if self.calib_frames > 0:
            self.noise_floor = np.maximum(self.noise_floor, raw_bands * 1.35 + 0.01)
            self.calib_frames -= 1
            return np.zeros(8), small

        clean_bands = np.maximum(0.0, raw_bands - self.noise_floor) * 6.0
        return np.clip(clean_bands, 0.0, 1.5), small

    def show_vpl_video(self, frame: np.ndarray | None, vis_bands: np.ndarray, surprise: float, persona: str):
        if frame is None:
            return
        hud = frame.copy()
        h, w, _ = hud.shape
        tile_w = w // 8

        if self.calib_frames > 0:
            cv2.putText(hud, f"CALIBRATING NOISE FLOOR ({self.calib_frames})...", (8, 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 200, 255), 1)
        else:
            for i, energy in enumerate(vis_bands):
                if energy > 0.25:
                    x1, x2 = i * tile_w, (i + 1) * tile_w
                    cv2.rectangle(hud, (x1 + 2, 24), (x2 - 2, h - 4), (0, 255, 120), 2)

            border_col = (0, 255, 120) if surprise < 1.15 else (0, 140, 255)
            cv2.rectangle(hud, (2, 2), (w - 2, h - 2), border_col, 2)
            cv2.putText(hud, f"VPL VISION | e_t:{surprise:.2f} | W3:{persona}", (8, 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, border_col, 1)

        cv2.imshow("VPL Zero-Lag Camera Reflex", hud)
        cv2.waitKey(1)

    def close(self):
        if self.cap and self.cap.isOpened():
            self.cap.release()
        cv2.destroyAllWindows()

