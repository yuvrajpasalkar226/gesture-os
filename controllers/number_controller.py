import math
import os
import time
from collections import deque
import cv2
import numpy as np
import torch

from core.gestures import SwipeDetector, palm_center
from core.tracker import normalize_landmarks
from ml.number_model import DigitClassifierNet, extract_features_from_norm63


class NumberController:
    """Runs the custom PyTorch 0-9 single-hand classifier with dwell-to-type debouncing."""

    def __init__(
        self,
        actions,
        model_path: str = os.path.join("assets", "number_classifier.pt"),
        hold_sec: float = 0.60,
        min_conf: float = 0.72,
    ):
        self.actions = actions
        self.model_path = model_path
        self.hold_sec = hold_sec
        self.min_conf = min_conf
        self.typing_enabled = True

        self._model = None
        self._mean = None
        self._std = None
        self.available = False
        self._load_model()

        self.swipes = SwipeDetector(window_sec=0.24, cooldown_sec=0.55)
        self._prob_buf = deque(maxlen=6)
        self._last_result_id = -1
        self._prev_palm = None

        self._candidate_digit = None
        self._candidate_start = 0.0
        self._locked_digit = None
        self._suppress_until = 0.0

        self.pred_digit = None
        self.pred_conf = 0.0
        self.hold_progress = 0.0
        self.typed_buffer = ""

        self._status_text = ""
        self._status_until = 0.0

    def _load_model(self):
        if not os.path.exists(self.model_path):
            print(f"[NumberController] Model not found at {self.model_path}.")
            return
        try:
            ckpt = torch.load(self.model_path, map_location="cpu", weights_only=False)
            model = DigitClassifierNet()
            model.load_state_dict(ckpt["state_dict"])
            model.eval()
            self._model = model
            self._mean = ckpt["mean"].astype(np.float32)
            self._std = ckpt["std"].astype(np.float32)
            self.available = True
            val_acc = ckpt.get("val_acc", 0.0) * 100.0
            print(f"[NumberController] Loaded {self.model_path} (Val Acc: {val_acc:.1f}%)")
        except Exception as exc:
            print(f"[NumberController] Failed to load model: {exc}")

    def _flash(self, text: str, duration: float = 0.85):
        self._status_text = text
        self._status_until = time.perf_counter() + duration

    def clear_buffer(self):
        self.typed_buffer = ""
        self._flash("Cleared Number Buffer", 0.6)

    def reset(self):
        self.swipes.reset()
        self._prob_buf.clear()
        self._prev_palm = None
        self._candidate_digit = None
        self._locked_digit = None
        self.pred_digit = None
        self.pred_conf = 0.0
        self.hold_progress = 0.0

    def update(self, hands_data: list[tuple], paused: bool = False, result_id: int = 0) -> str:
        now = time.perf_counter()

        if not self.available:
            return "No 0-9 model found - run ml/collect_numbers.py & ml/train_numbers.py"

        if paused or not hands_data:
            self.reset()
            return self._status_text if now < self._status_until else ""

        landmarks, _, fingers = hands_data[0]
        is_new = result_id != self._last_result_id
        if is_new:
            self._last_result_id = result_id

        # Quick utility swipes (Left = Backspace, Right = Space)
        swipe = self.swipes.update(landmarks, fingers)
        if swipe == "SWIPE_LEFT":
            if self.typing_enabled:
                self.actions.run_action("backspace")
            self.typed_buffer = self.typed_buffer[:-1]
            self._prob_buf.clear()
            self._candidate_digit = None
            self.hold_progress = 0.0
            self._suppress_until = now + 0.45
            self._flash("Backspace", 0.65)
            return self._status_text
        elif swipe == "SWIPE_RIGHT":
            if self.typing_enabled:
                self.actions.run_action("space")
            self.typed_buffer = (self.typed_buffer + " ")[-24:]
            self._prob_buf.clear()
            self._candidate_digit = None
            self.hold_progress = 0.0
            self._suppress_until = now + 0.45
            self._flash("Space", 0.65)
            return self._status_text

        # Pause dwell while hand is moving rapidly so transitions never misfire
        cx, cy = palm_center(landmarks)
        moving_fast = False
        if is_new:
            if self._prev_palm is not None:
                moving_fast = math.hypot(cx - self._prev_palm[0], cy - self._prev_palm[1]) > 0.020
            self._prev_palm = (cx, cy)

        if now < self._suppress_until or moving_fast:
            self._candidate_digit = None
            self.hold_progress = 0.0
            return self._status_text if now < self._status_until else ""

        # Run PyTorch inference on each new hand detection
        if is_new:
            norm63 = normalize_landmarks(landmarks)
            feat78 = extract_features_from_norm63(norm63)
            x = ((feat78 - self._mean) / self._std)[None, :]
            with torch.no_grad():
                logits = self._model(torch.from_numpy(x))
                probs = torch.softmax(logits, dim=1).numpy()[0]
            self._prob_buf.append(probs)

        if not self._prob_buf:
            return self._status_text if now < self._status_until else ""

        avg_probs = np.mean(self._prob_buf, axis=0)
        digit = int(np.argmax(avg_probs))
        conf = float(avg_probs[digit])
        self.pred_digit = digit
        self.pred_conf = conf

        if conf < self.min_conf:
            self._candidate_digit = None
            self._locked_digit = None
            self.hold_progress = 0.0
            return self._status_text if now < self._status_until else ""

        if digit == self._locked_digit:
            self.hold_progress = 0.0
            return self._status_text if now < self._status_until else f"LOCKED {digit} (change/drop pose to re-arm)"

        # New confident digit -> unlock previous and run hold-to-type timer
        self._locked_digit = None
        if digit != self._candidate_digit:
            self._candidate_digit = digit
            self._candidate_start = now

        self.hold_progress = min((now - self._candidate_start) / self.hold_sec, 1.0)
        if self.hold_progress >= 1.0:
            if self.typing_enabled:
                self.actions.keyboard.type(str(digit))
            self.typed_buffer = (self.typed_buffer + str(digit))[-24:]
            self._locked_digit = digit
            self._candidate_digit = None
            self.hold_progress = 0.0
            self._flash(f"TYPED: {digit} ({conf * 100:.0f}%)", 0.85)
            return self._status_text

        return self._status_text if now < self._status_until else f"HOLDING {digit} ({conf * 100:.0f}%)"

    def draw_overlay(self, frame: np.ndarray):
        h, w = frame.shape[:2]

        # Top-right live digit card
        card_x1, card_y1, card_x2, card_y2 = w - 138, 78, w - 14, 186
        overlay = frame.copy()
        cv2.rectangle(overlay, (card_x1, card_y1), (card_x2, card_y2), (20, 24, 32), -1)
        cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
        cv2.rectangle(frame, (card_x1, card_y1), (card_x2, card_y2), (0, 190, 255), 1, cv2.LINE_AA)

        if self.pred_digit is not None and self.pred_conf >= self.min_conf:
            cv2.putText(
                frame,
                str(self.pred_digit),
                (card_x1 + 40, card_y1 + 66),
                cv2.FONT_HERSHEY_SIMPLEX,
                2.0,
                (0, 220, 255),
                3,
                cv2.LINE_AA,
            )
            cv2.putText(
                frame,
                f"{self.pred_conf * 100:4.0f}%",
                (card_x1 + 38, card_y1 + 92),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (210, 220, 230),
                1,
                cv2.LINE_AA,
            )
        else:
            cv2.putText(
                frame,
                "-",
                (card_x1 + 48, card_y1 + 64),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.7,
                (110, 115, 125),
                2,
                cv2.LINE_AA,
            )

        # Hold progress bar inside digit card
        bx1, by1, bx2, by2 = card_x1 + 10, card_y2 - 12, card_x2 - 10, card_y2 - 5
        cv2.rectangle(frame, (bx1, by1), (bx2, by2), (45, 48, 56), -1)
        if self.hold_progress > 0:
            fill_x = bx1 + int((bx2 - bx1) * self.hold_progress)
            cv2.rectangle(frame, (bx1, by1), (fill_x, by2), (80, 255, 160), -1)

        # Bottom-right typed preview strip
        if self.typed_buffer:
            txt = f"NUM: {self.typed_buffer}"
            cv2.putText(frame, txt, (w - 280, h - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.56, (0, 230, 255), 2, cv2.LINE_AA)