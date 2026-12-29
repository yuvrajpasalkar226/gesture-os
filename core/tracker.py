import os
import time
import threading
import urllib.request
from collections import namedtuple
import cv2
import numpy as np
import mediapipe as mp

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
)
MODEL_PATH = os.path.join("assets", "hand_landmarker.task")

Landmark = namedtuple("Landmark", ["x", "y", "z"])

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (0, 17), (17, 18), (18, 19), (19, 20),
]


def ensure_model():
    if not os.path.exists(MODEL_PATH):
        os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
        print("Downloading hand_landmarker.task (~7.5 MB)...")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Model downloaded.")


class LandmarkOneEuroFilter:
    """Adaptive low-pass filter: steady when still, snappy when moving fast."""

    def __init__(self, min_cutoff: float = 1.4, beta: float = 3.0, d_cutoff: float = 1.0):
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    @staticmethod
    def _alpha(cutoff, dt: float):
        tau = 1.0 / (2.0 * np.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def reset(self):
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def filter(self, x: np.ndarray, t: float) -> np.ndarray:
        if self._x_prev is None or (t - self._t_prev) > 0.3:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = t
            return x

        dt = max(t - self._t_prev, 1e-4)
        dx = (x - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.min_cutoff + self.beta * np.abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_hat
        self._dx_prev = dx_hat
        self._t_prev = t
        return x_hat


class HandTracker:
    def __init__(self, num_hands: int = 2, min_conf: float = 0.45):
        ensure_model()
        self.num_hands = num_hands
        self._lock = threading.Lock()
        self._latest_hands = []
        self._result_id = 0
        self._result_ts = 0.0
        self._last_ts = 0

        self._smoothers = [LandmarkOneEuroFilter(1.4, 3.0) for _ in range(num_hands)]
        self._prev_wrists = [None] * num_hands

        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            num_hands=num_hands,
            min_hand_detection_confidence=min(min_conf, 0.45),
            min_hand_presence_confidence=0.40,
            min_tracking_confidence=0.40,
            result_callback=self._on_result,
        )
        self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _assign_slots(self, wrists: list[np.ndarray]) -> list[int]:
        n = len(wrists)
        if n == 0:
            return []
        if n == 1:
            best_slot, best_dist = 0, float("inf")
            for idx, prev in enumerate(self._prev_wrists):
                if prev is not None:
                    d = float(np.linalg.norm(wrists[0] - prev))
                    if d < best_dist:
                        best_dist, best_slot = d, idx
            return [best_slot]
        if n == 2 and self.num_hands >= 2:
            p0, p1 = self._prev_wrists[0], self._prev_wrists[1]
            if p0 is not None and p1 is not None:
                d_straight = np.linalg.norm(wrists[0] - p0) + np.linalg.norm(wrists[1] - p1)
                d_swap = np.linalg.norm(wrists[0] - p1) + np.linalg.norm(wrists[1] - p0)
                return [0, 1] if d_straight <= d_swap else [1, 0]
            if p0 is not None:
                return [0, 1] if np.linalg.norm(wrists[0] - p0) <= np.linalg.norm(wrists[1] - p0) else [1, 0]
            if p1 is not None:
                return [1, 0] if np.linalg.norm(wrists[0] - p1) <= np.linalg.norm(wrists[1] - p1) else [0, 1]
            return [0, 1]
        return list(range(min(n, self.num_hands)))

    def _on_result(self, result, output_image, timestamp_ms: int):
        hands_out = []
        used_slots = set()
        t_sec = timestamp_ms / 1000.0

        if result and result.hand_landmarks:
            raw_arrays = [
                np.array([[lm.x, lm.y, lm.z] for lm in hl], dtype=np.float32)
                for hl in result.hand_landmarks[: self.num_hands]
            ]
            wrists = [arr[0, :2] for arr in raw_arrays]
            slots = self._assign_slots(wrists)

            for i, (arr, slot) in enumerate(zip(raw_arrays, slots)):
                used_slots.add(slot)
                smoothed = self._smoothers[slot].filter(arr, t_sec)
                self._prev_wrists[slot] = smoothed[0, :2].copy()
                lms = [Landmark(float(p[0]), float(p[1]), float(p[2])) for p in smoothed]

                raw_label = (
                    result.handedness[i][0].category_name
                    if result.handedness and i < len(result.handedness)
                    else "Unknown"
                )
                label = "Right" if raw_label == "Left" else ("Left" if raw_label == "Right" else raw_label)
                hands_out.append((lms, label))

        for slot in range(self.num_hands):
            if slot not in used_slots:
                self._smoothers[slot].reset()
                self._prev_wrists[slot] = None

        with self._lock:
            self._latest_hands = hands_out
            self._result_id += 1
            self._result_ts = t_sec

    def process_async(self, bgr_frame: np.ndarray):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.perf_counter() * 1000)
        ts = max(now_ms, self._last_ts + 1)
        self._last_ts = ts
        self._landmarker.detect_async(mp_image, ts)

    def get_latest(self) -> list[tuple[list[Landmark], str]]:
        with self._lock:
            return list(self._latest_hands)

    def get_latest_with_meta(self) -> tuple[list[tuple[list[Landmark], str]], int, float]:
        with self._lock:
            return list(self._latest_hands), self._result_id, self._result_ts

    def close(self):
        self._landmarker.close()


def normalize_landmarks(landmarks) -> np.ndarray:
    """Returns wrist-centered, palm-scale-normalized 63D feature vector."""
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    centered = coords - coords[0]
    palm_scale = float(np.linalg.norm(centered[9])) + 1e-6
    return (centered / palm_scale).flatten()


def get_finger_states(landmarks, aspect: float = 4.0 / 3.0) -> list[int]:
    """Returns [thumb, index, middle, ring, pinky] as 1 (extended) or 0 (curled)."""
    pts = np.array([[lm.x * aspect, lm.y, lm.z * aspect] for lm in landmarks], dtype=np.float32)
    palm_len = float(np.linalg.norm(pts[9] - pts[0])) + 1e-6

    thumb_out = np.linalg.norm(pts[4] - pts[17]) > np.linalg.norm(pts[2] - pts[17]) * 1.12
    thumb_spread = np.linalg.norm(pts[4] - pts[5]) > np.linalg.norm(pts[3] - pts[5]) * 0.95
    thumb_up = int(thumb_out and thumb_spread)

    fingers = [thumb_up]
    for tip, pip, mcp in [(8, 6, 5), (12, 10, 9), (16, 14, 13), (20, 18, 17)]:
        d_tip = float(np.linalg.norm(pts[tip] - pts[0]))
        d_pip = float(np.linalg.norm(pts[pip] - pts[0]))
        d_mcp = float(np.linalg.norm(pts[mcp] - pts[0]))

        z_forward = (pts[pip, 2] - pts[tip, 2]) > (palm_len * 0.16) and d_tip > (d_mcp * 0.80)
        is_up = int((d_tip > d_pip * 1.04 and d_tip > d_mcp * 1.12) or z_forward)
        fingers.append(is_up)
    return fingers


def draw_hand(frame: np.ndarray, landmarks, label: str = ""):
    h, w = frame.shape[:2]
    px = [(int(lm.x * w), int(lm.y * h)) for lm in landmarks]
    line_color = (0, 220, 180) if label == "Right" else (255, 190, 60)
    joint_color = (0, 160, 255) if label == "Right" else (255, 120, 180)

    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, px[a], px[b], line_color, 2, cv2.LINE_AA)
    for i, (x, y) in enumerate(px):
        color = (255, 255, 255) if i in (4, 8, 12, 16, 20) else joint_color
        cv2.circle(frame, (x, y), 4 if i in (4, 8, 12, 16, 20) else 3, color, -1, cv2.LINE_AA)

    if label:
        wx, wy = px[0]
        cv2.putText(frame, label[0], (wx - 8, wy + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, line_color, 2, cv2.LINE_AA)