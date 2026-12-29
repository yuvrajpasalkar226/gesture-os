import math
import time
import numpy as np

MODES = ["IDLE", "NAV", "MEDIA", "CURSOR", "NUM", "WRITE"]


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


def _hand_axial_angle(landmarks, aspect: float = 4.0 / 3.0) -> float | None:
    """Measures forearm axial spin (doorknob twist) around the wrist-to-knuckle axis."""
    pts = np.array([[lm.x * aspect, lm.y, lm.z * aspect] for lm in landmarks], dtype=np.float32)

    axis = pts[9] - pts[0]
    axis_norm = float(np.linalg.norm(axis))
    if axis_norm < 1e-4:
        return None
    u = axis / axis_norm

    cam_z = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    e1 = np.cross(cam_z, u)
    e1_norm = float(np.linalg.norm(e1))
    if e1_norm < 0.15:
        return None
    e1 /= e1_norm
    e2 = np.cross(u, e1)

    palm_vec = pts[17] - pts[5]
    a = float(np.dot(palm_vec, e1))
    b = float(np.dot(palm_vec, e2))
    return math.degrees(math.atan2(b, a))


class ModeStateMachine:
    def __init__(self, rotate_deg: float = 35.0, reset_deg: float = 15.0, grace: float = 0.25):
        self.mode_idx = 0
        self.rotate_deg = rotate_deg
        self.reset_deg = reset_deg
        self.grace = grace

        self._shaka_base_angle = None
        self._shaka_last_seen = 0.0
        self._shaka_locked = False
        self._shaka_last_delta = 0.0

        self._flash_text = ""
        self._flash_until = 0.0

    @property
    def mode(self) -> str:
        return MODES[self.mode_idx]

    def set_mode_index(self, idx: int):
        if 0 <= idx < len(MODES):
            self.mode_idx = idx

    def update(self, hands_data: list[tuple]):
        now = time.perf_counter()

        # Only Shaka [1, 0, 0, 0, 1] + forearm twist switches modes (no accidental palm IDLE)
        shaka_hand = next((h for h in hands_data if h[2] == [1, 0, 0, 0, 1]), None)

        if shaka_hand is not None:
            angle = _hand_axial_angle(shaka_hand[0])
            if angle is not None:
                if self._shaka_base_angle is None:
                    self._shaka_base_angle = angle
                    self._shaka_locked = False

                self._shaka_last_seen = now
                delta = _wrap_deg(angle - self._shaka_base_angle)
                self._shaka_last_delta = delta

                if self._shaka_locked:
                    if abs(delta) <= self.reset_deg:
                        self._shaka_locked = False
                    if now < self._flash_until:
                        return self.mode, self._flash_text, 0.0
                    return self.mode, "TWIST BACK TO RE-ARM", 0.0

                if abs(delta) >= self.rotate_deg:
                    if delta > 0:
                        self.mode_idx = (self.mode_idx + 1) % len(MODES)
                        self._flash_text = f"NEXT -> {self.mode}"
                    else:
                        self.mode_idx = (self.mode_idx - 1) % len(MODES)
                        self._flash_text = f"PREV -> {self.mode}"
                    self._shaka_locked = True
                    self._flash_until = now + 0.6
                    return self.mode, self._flash_text, 0.0

                progress = max(-1.0, min(1.0, delta / self.rotate_deg))
                return self.mode, f"ROTATE SHAKA ({delta:+.0f} deg)", progress

        if self._shaka_base_angle is not None:
            if (now - self._shaka_last_seen) <= self.grace:
                progress = max(-1.0, min(1.0, self._shaka_last_delta / self.rotate_deg))
                return self.mode, f"ROTATE SHAKA ({self._shaka_last_delta:+.0f} deg)", progress
            self._reset_shaka()

        if now < self._flash_until:
            return self.mode, self._flash_text, 0.0
        return self.mode, "", 0.0

    def _reset_shaka(self):
        self._shaka_base_angle = None
        self._shaka_locked = False
        self._shaka_last_delta = 0.0