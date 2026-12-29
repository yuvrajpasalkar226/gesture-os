import math
import time
from collections import deque
import numpy as np


def palm_scale(landmarks, aspect: float = 4.0 / 3.0) -> float:
    p0 = np.array([landmarks[0].x * aspect, landmarks[0].y, landmarks[0].z * aspect], dtype=np.float32)
    p9 = np.array([landmarks[9].x * aspect, landmarks[9].y, landmarks[9].z * aspect], dtype=np.float32)
    return float(np.linalg.norm(p9 - p0)) + 1e-6


def palm_scale_2d(landmarks, aspect: float = 4.0 / 3.0) -> float:
    """Apparent 2D palm size in the camera plane (used for depth comparison vs face width)."""
    dx = (landmarks[9].x - landmarks[0].x) * aspect
    dy = landmarks[9].y - landmarks[0].y
    return math.hypot(dx, dy) + 1e-6


def palm_center(landmarks) -> tuple[float, float]:
    """Stable center of the palm (stays reliable even when viewed sideways)."""
    idxs = (0, 5, 9, 17)
    cx = sum(landmarks[i].x for i in idxs) / 4.0
    cy = sum(landmarks[i].y for i in idxs) / 4.0
    return cx, cy


def pinch_ratio(landmarks, idx_a: int, idx_b: int, aspect: float = 4.0 / 3.0) -> float:
    """Distance between two landmarks divided by palm size (distance-invariant)."""
    pa = np.array([landmarks[idx_a].x * aspect, landmarks[idx_a].y, landmarks[idx_a].z * aspect], dtype=np.float32)
    pb = np.array([landmarks[idx_b].x * aspect, landmarks[idx_b].y, landmarks[idx_b].z * aspect], dtype=np.float32)
    return float(np.linalg.norm(pa - pb)) / palm_scale(landmarks, aspect)


def thumb_index_side_gap(landmarks, aspect: float = 4.0 / 3.0) -> float:
    """Normalized distance from thumb tip (4) to side of index finger (knuckle 5 / PIP 6)."""
    return min(pinch_ratio(landmarks, 4, 5, aspect), pinch_ratio(landmarks, 4, 6, aspect))


def _joint_angle_deg(pts: np.ndarray, a: int, b: int, c: int) -> float:
    v1 = pts[a] - pts[b]
    v2 = pts[c] - pts[b]
    n1 = float(np.linalg.norm(v1))
    n2 = float(np.linalg.norm(v2))
    if n1 < 1e-6 or n2 < 1e-6:
        return 180.0
    cos_val = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
    return math.degrees(math.acos(cos_val))


def is_volume_dial_grip(
    landmarks,
    fingers: list[int],
    relaxed: bool = False,
    aspect: float = 4.0 / 3.0,
) -> bool:
    """
    Detects gripping an invisible palm-sized round slider/dial (curved fingers around a circle
    OR a 5-finger pinch), while rejecting flat open palms, tight fists, and pointing poses.
    """
    if not relaxed:
        if fingers in (
            [1, 0, 0, 0, 1],  # Shaka
            [0, 1, 1, 0, 0],  # Peace
            [0, 1, 1, 1, 0],  # Three
            [1, 0, 0, 0, 0],  # Thumbs Up/Down
            [0, 1, 0, 0, 0],  # Index Point
            [1, 1, 0, 0, 0],  # Index + Thumb Point
        ):
            return False

    pts = np.array([[lm.x * aspect, lm.y, lm.z * aspect] for lm in landmarks], dtype=np.float32)
    scale = float(np.linalg.norm(pts[9] - pts[0])) + 1e-6

    tips = pts[[4, 8, 12, 16, 20]]
    centroid = np.mean(tips, axis=0)
    spread = float(np.mean(np.linalg.norm(tips - centroid, axis=1))) / scale

    pip_angles = [
        _joint_angle_deg(pts, m, p, t)
        for m, p, t in ((5, 6, 8), (9, 10, 12), (13, 14, 16), (17, 18, 20))
    ]
    mean_angle = sum(pip_angles) / 4.0

    d_tips_wrist = [float(np.linalg.norm(pts[t] - pts[0])) / scale for t in (8, 12, 16, 20)]
    d_pips_wrist = [float(np.linalg.norm(pts[p] - pts[0])) / scale for p in (6, 10, 14, 18)]
    tip_over_pip = sum(dt / (dp + 1e-6) for dt, dp in zip(d_tips_wrist, d_pips_wrist)) / 4.0
    d_thumb_to_fingers = sum(float(np.linalg.norm(pts[t] - pts[4])) / scale for t in (8, 12, 16, 20)) / 4.0

    # Reject a tightly balled fist (tips tucked below PIP knuckles & tightly bent)
    not_tight_fist = (tip_over_pip >= 0.86) or (mean_angle >= 76.0)
    if not not_tight_fist:
        return False

    if relaxed:
        is_flat_open = (mean_angle > 158.0) and (spread > 0.76)
        return (not is_flat_open) and (spread < 0.88) and (d_thumb_to_fingers < 1.35)

    # All 4 fingertips sit at roughly similar reach around the rim (not half extended / half curled)
    fingers_uniform = (max(d_tips_wrist) - min(d_tips_wrist)) < 0.75

    # Mode A: Palm-sized round knob / jar-lid claw grip
    curved_count = sum(1 for a in pip_angles if a < 154.0)
    is_knob_claw = (
        curved_count >= 3
        and mean_angle < 150.0
        and 0.22 <= spread <= 0.78
        and d_thumb_to_fingers < 1.18
        and fingers_uniform
    )

    # Mode B: 5-finger pinched cone grip
    is_five_pinch = (spread < 0.46) and (d_thumb_to_fingers < 0.68) and fingers_uniform

    return is_knob_claw or is_five_pinch


def volume_dial_pose(landmarks, aspect: float = 4.0 / 3.0) -> tuple[float, float, float, float, float, float, float]:
    """
    Returns (cx, cy, radius_norm, bar_angle, bar_w, axis_angle, axis_w) for the palm-sized dial.
    Both angles increase clockwise in screen coordinates for both Left and Right hands.
    """
    tips_x = sum(landmarks[i].x for i in (4, 8, 12, 16, 20)) / 5.0
    tips_y = sum(landmarks[i].y for i in (4, 8, 12, 16, 20)) / 5.0
    px, py = palm_center(landmarks)
    cx = 0.60 * tips_x + 0.40 * px
    cy = 0.60 * tips_y + 0.40 * py

    p2d = palm_scale_2d(landmarks, aspect)
    radius_norm = max(0.065, min(0.145, p2d * 0.78))

    bx = (landmarks[17].x - landmarks[5].x) * aspect
    by = landmarks[17].y - landmarks[5].y
    bar_w = math.hypot(bx, by)
    bar_angle = math.degrees(math.atan2(by, bx))

    ax = (landmarks[9].x - landmarks[0].x) * aspect
    ay = landmarks[9].y - landmarks[0].y
    axis_w = math.hypot(ax, ay)
    axis_angle = math.degrees(math.atan2(ay, ax))

    return cx, cy, radius_norm, bar_angle, bar_w, axis_angle, axis_w


def is_palm_rotated(landmarks, aspect: float = 4.0 / 3.0) -> bool:
    """True when the palm is rotated ~20+ degrees around the forearm axis."""
    scale = palm_scale(landmarks, aspect)
    dx = (landmarks[17].x - landmarks[5].x) * aspect
    dy = landmarks[17].y - landmarks[5].y
    dz = abs(landmarks[17].z - landmarks[5].z) * aspect

    width_2d = math.hypot(dx, dy)
    yaw_deg = math.degrees(math.atan2(dz, width_2d + 1e-6))
    foreshortened = (width_2d / scale) < 0.62
    return yaw_deg >= 19.0 or foreshortened


def detect_static_pose(landmarks, fingers: list[int], aspect: float = 4.0 / 3.0) -> str | None:
    """Classifies unmistakable static poses without overlapping mode-switch or dial gestures."""
    if fingers == [1, 0, 0, 0, 1]:
        return None  # Reserved for Shaka mode dial

    if fingers[2] == 1 and fingers[3] == 1 and fingers[4] == 1 and not is_palm_rotated(landmarks, aspect):
        if pinch_ratio(landmarks, 4, 8, aspect) < 0.34:
            return "OK"

    if fingers == [0, 0, 0, 0, 0]:
        return "FIST"
    if fingers == [0, 1, 1, 0, 0]:
        return "PEACE"
    if fingers == [0, 1, 1, 1, 0]:
        return "THREE"

    if fingers == [1, 0, 0, 0, 0]:
        scale = palm_scale(landmarks, aspect)
        dy_norm = (landmarks[4].y - landmarks[2].y) / scale
        if dy_norm < -0.28:
            return "THUMBS_UP"
        if dy_norm > 0.24:
            return "THUMBS_DOWN"

    return None


class SwipeDetector:
    """4-way velocity swipe detector that works both palm-front and sideways (karate-chop)."""

    def __init__(self, window_sec: float = 0.25, cooldown_sec: float = 0.55):
        self.window_sec = window_sec
        self.cooldown_sec = cooldown_sec
        self._history = deque()
        self._cooldown_until = 0.0

    def reset(self):
        self._history.clear()

    def update(self, landmarks, fingers: list[int]) -> str | None:
        now = time.perf_counter()
        if now < self._cooldown_until:
            self._history.clear()
            return None

        if fingers == [0, 0, 0, 0, 0] or fingers == [1, 0, 0, 0, 1]:
            self._history.clear()
            return None

        cx, cy = palm_center(landmarks)
        self._history.append((now, cx, cy))

        while self._history and (now - self._history[0][0]) > self.window_sec:
            self._history.popleft()

        if len(self._history) < 4:
            return None

        t0, x0, y0 = self._history[0]
        if (now - t0) < 0.05:
            return None

        dx = cx - x0
        dy = cy - y0

        _, px, py = self._history[-2]
        vx, vy = cx - px, cy - py

        swipe = None
        if abs(dx) > 0.14 and abs(dx) > abs(dy) * 1.4 and (dx * vx > 0):
            swipe = "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"
        elif abs(dy) > 0.13 and abs(dy) > abs(dx) * 1.4 and (dy * vy > 0):
            swipe = "SWIPE_DOWN" if dy > 0 else "SWIPE_UP"

        if swipe:
            self._history.clear()
            self._cooldown_until = now + self.cooldown_sec
        return swipe