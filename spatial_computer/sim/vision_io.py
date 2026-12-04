import cv2
import numpy as np


class CameraVisionIO:
    """Captures webcam spatial motion across 8 zones & renders VPL multimodal video overlay."""
    def __init__(self, cam_index: int = 0):
        self.cap = None
        self.prev_gray = None
        self.noise_floor = np.full(8, 0.04, dtype=float)
        self.calib_frames = 30
        try:
            self.cap = cv2.VideoCapture(cam_index)
            if not self.cap.isOpened():
                self.cap = None
        except Exception:
            self.cap = None

    def read_visual_bands(self) -> tuple[np.ndarray, np.ndarray | None]:
        if self.cap is None:
            return np.zeros(8), None
        ok, frame = self.cap.read()
        if not ok or frame is None:
            return np.zeros(8), None

        frame = cv2.flip(frame, 1)
        small = cv2.resize(frame, (160, 120))
        gray = cv2.GaussianBlur(cv2.cvtColor(small, cv2.COLOR_BGR2GRAY), (5, 5), 0)

        if self.prev_gray is None:
            self.prev_gray = gray
            return np.zeros(8), frame

        diff = cv2.absdiff(gray, self.prev_gray).astype(float) / 255.0
        self.prev_gray = gray

        # Split 120x160 into 2 rows x 4 columns = 8 spatial VPL sensor channels
        bands = np.zeros(8)
        h, w = diff.shape
        bh, bw = h // 2, w // 4
        idx = 0
        for r in range(2):
            for c in range(4):
                patch = diff[r * bh:(r + 1) * bh, c * bw:(c + 1) * bw]
                bands[idx] = float(np.mean(patch)) * 12.0
                idx += 1

        if self.calib_frames > 0:
            self.noise_floor = np.maximum(self.noise_floor, bands * 1.3 + 0.02)
            self.calib_frames -= 1
            return np.zeros(8), frame

        clean = np.clip(np.maximum(0.0, bands - self.noise_floor) * 2.2, 0.0, 1.5)
        return clean, frame

    def show_vpl_video(
        self,
        frame: np.ndarray | None,
        vis_bands: np.ndarray,
        surprise: float,
        persona: str,
        caption_text: str = "",
    ):
        if frame is None:
            return
        disp = frame.copy()
        h, w, _ = disp.shape
        bh, bw = h // 2, w // 4

        # Draw 8 spatial VPL grid tiles
        idx = 0
        for r in range(2):
            for c in range(4):
                val = float(vis_bands[idx])
                x1, y1 = c * bw, r * bh
                x2, y2 = (c + 1) * bw, (r + 1) * bh
                color = (80, 220, 100) if val > 0.25 else (90, 90, 90)
                thickness = 2 if val > 0.25 else 1
                cv2.rectangle(disp, (x1 + 2, y1 + 2), (x2 - 2, y2 - 2), color, thickness)
                cv2.putText(
                    disp,
                    f"V{idx}:{val:.2f}",
                    (x1 + 8, y1 + 22),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    color,
                    1,
                )
                idx += 1

        # Top telemetry bar
        cv2.rectangle(disp, (0, 0), (w, 26), (15, 20, 28), -1)
        cv2.putText(
            disp,
            f"VPL VISION | {persona} | e_t={surprise:.2f}",
            (10, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (255, 210, 90),
            1,
        )

        # Bottom Multimodal Text + Inference Overlay Banner
        if caption_text:
            cv2.rectangle(disp, (0, h - 38), (w, h), (18, 28, 42), -1)
            cv2.rectangle(disp, (0, h - 38), (w, h), (255, 195, 80), 1)
            cv2.putText(
                disp,
                caption_text,
                (12, h - 13),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.56,
                (130, 225, 255),
                2,
            )

        cv2.imshow("VPL Spatial Vision Socket", disp)
        cv2.waitKey(1)

    def close(self):
        if self.cap is not None:
            self.cap.release()
        try:
            cv2.destroyAllWindows()
        except Exception:
            pass

