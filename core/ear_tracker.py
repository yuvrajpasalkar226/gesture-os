import os
import time
import threading
import urllib.request
import cv2
import numpy as np
import mediapipe as mp

FACE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_detector/blaze_face_short_range/float16/1/blaze_face_short_range.tflite"
)
FACE_MODEL_PATH = os.path.join("assets", "blaze_face_short_range.tflite")


def ensure_face_model():
    if not os.path.exists(FACE_MODEL_PATH):
        os.makedirs(os.path.dirname(FACE_MODEL_PATH), exist_ok=True)
        print("Downloading blaze_face_short_range.tflite (~230 KB)...")
        urllib.request.urlretrieve(FACE_MODEL_URL, FACE_MODEL_PATH)
        print("Face detector model downloaded.")


class EarTracker:
    """Async MediaPipe FaceDetector that tracks both ear positions with occlusion memory."""

    def __init__(self, min_conf: float = 0.50, hold_sec: float = 0.90):
        ensure_face_model()
        self.hold_sec = hold_sec
        self._lock = threading.Lock()
        self._ears = None  # ((x_left, y_left), (x_right, y_right)) in normalized [0..1]
        self._last_seen = 0.0
        self._last_ts = 0

        options = mp.tasks.vision.FaceDetectorOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=FACE_MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.LIVE_STREAM,
            min_detection_confidence=min_conf,
            result_callback=self._on_result,
        )
        self._detector = mp.tasks.vision.FaceDetector.create_from_options(options)

    def _on_result(self, result, output_image, timestamp_ms: int):
        if not result or not result.detections:
            return

        det = result.detections[0]
        if not det.keypoints or len(det.keypoints) < 6:
            return

        e1 = (float(det.keypoints[4].x), float(det.keypoints[4].y))
        e2 = (float(det.keypoints[5].x), float(det.keypoints[5].y))
        # In mirrored camera view: smaller x = physical Left ear, larger x = physical Right ear
        new_ears = (e1, e2) if e1[0] <= e2[0] else (e2, e1)

        now = time.perf_counter()
        with self._lock:
            if self._ears is not None and (now - self._last_seen) < 0.5:
                a = 0.45
                smoothed = tuple(
                    (a * n[0] + (1.0 - a) * o[0], a * n[1] + (1.0 - a) * o[1])
                    for n, o in zip(new_ears, self._ears)
                )
                self._ears = (smoothed[0], smoothed[1])
            else:
                self._ears = new_ears
            self._last_seen = now

    def process_async(self, bgr_frame: np.ndarray):
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        now_ms = int(time.perf_counter() * 1000)
        ts = max(now_ms, self._last_ts + 1)
        self._last_ts = ts
        self._detector.detect_async(mp_image, ts)

    def get_ears(self) -> tuple[tuple[float, float], tuple[float, float]] | None:
        now = time.perf_counter()
        with self._lock:
            if self._ears is not None and (now - self._last_seen) <= self.hold_sec:
                return self._ears
            return None

    def close(self):
        self._detector.close()


def draw_ears(frame: np.ndarray, ears, pending_side: str | None = None, flash_side: str | None = None):
    if ears is None:
        return
    h, w = frame.shape[:2]
    ear_span = np.hypot((ears[1][0] - ears[0][0]) * w, (ears[1][1] - ears[0][1]) * h)
    radius = int(max(16, min(30, ear_span * 0.22)))

    for side, (ex, ey) in (("LEFT", ears[0]), ("RIGHT", ears[1])):
        px, py = int(ex * w), int(ey * h)
        if flash_side == side or flash_side == "BOTH":
            color, thickness = (80, 255, 140), 3
        elif pending_side == side:
            color, thickness = (255, 220, 40), 3
        else:
            color, thickness = (180, 200, 120), 1

        cv2.circle(frame, (px, py), radius, color, thickness, cv2.LINE_AA)
        cv2.circle(frame, (px, py), 3, color, -1, cv2.LINE_AA)
        tag = "L" if side == "LEFT" else "R"
        cv2.putText(frame, tag, (px - 5, py - radius - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, cv2.LINE_AA)