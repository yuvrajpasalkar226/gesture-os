import cv2
import numpy as np


class AdaptiveLighting:
    """
    Lightweight lighting monitor that stays completely passive (NORMAL) in well-lit rooms.
    Only engages BACKLIT or LOW-LIGHT correction when the center subject is genuinely dark.
    """

    def __init__(self):
        self.state = "NORMAL"
        self._frame_idx = 0
        self._clahe_backlit = cv2.createCLAHE(clipLimit=1.8, tileGridSize=(8, 8))
        self._clahe_low = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
        self._lut_backlit = self._build_gamma_lut(1.30)
        self._lut_low = self._build_gamma_lut(1.50)

    @staticmethod
    def _build_gamma_lut(gamma: float) -> np.ndarray:
        inv = 1.0 / gamma
        return np.array([((i / 255.0) ** inv) * 255.0 for i in range(256)], dtype=np.uint8)

    def _update_state(self, bgr: np.ndarray):
        # Downsample for instant (<0.2 ms) brightness estimation
        small = cv2.resize(bgr, (160, 120), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        h, w = gray.shape
        center = gray[h // 4 : (3 * h) // 4, w // 4 : (3 * w) // 4]
        center_mean = float(np.mean(center))
        global_mean = float(np.mean(gray))

        # Top & side edges where bright windows/lamps cause real silhouetting
        top_strip = gray[: h // 5, :]
        left_strip = gray[:, : w // 6]
        right_strip = gray[:, (5 * w) // 6 :]
        border_mean = float((np.mean(top_strip) + np.mean(left_strip) + np.mean(right_strip)) / 3.0)

        if self.state == "NORMAL":
            if center_mean < 72.0 and border_mean > 155.0 and (border_mean - center_mean) > 55.0:
                self.state = "BACKLIT"
            elif center_mean < 60.0 and global_mean < 68.0:
                self.state = "LOW-LIGHT"
        elif self.state == "BACKLIT":
            if center_mean > 86.0 or (border_mean - center_mean) < 35.0:
                self.state = "NORMAL"
        elif self.state == "LOW-LIGHT":
            if center_mean > 74.0 or global_mean > 82.0:
                self.state = "NORMAL"

    def process(self, bgr_frame: np.ndarray) -> np.ndarray:
        self._frame_idx += 1
        if self._frame_idx % 6 == 1:
            self._update_state(bgr_frame)

        if self.state == "NORMAL":
            return bgr_frame

        lut = self._lut_backlit if self.state == "BACKLIT" else self._lut_low
        clahe = self._clahe_backlit if self.state == "BACKLIT" else self._clahe_low

        lifted = cv2.LUT(bgr_frame, lut)
        lab = cv2.cvtColor(lifted, cv2.COLOR_BGR2LAB)
        l_chan, a_chan, b_chan = cv2.split(lab)
        l_chan = clahe.apply(l_chan)
        return cv2.cvtColor(cv2.merge((l_chan, a_chan, b_chan)), cv2.COLOR_LAB2BGR)