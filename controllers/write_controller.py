import math
import queue
import threading
import time
import cv2
import numpy as np
import torch
from PIL import Image

from core.gestures import detect_static_pose


def _middle_lift_ratio(landmarks, aspect: float = 4.0 / 3.0) -> float:
    """
    Continuous measure of how far the middle finger is rising.
    Curled while drawing is ~0.65-0.88; starting to lift toward Peace crosses ~0.94.
    """
    p0 = np.array([landmarks[0].x * aspect, landmarks[0].y, landmarks[0].z * aspect], dtype=np.float32)
    p10 = np.array([landmarks[10].x * aspect, landmarks[10].y, landmarks[10].z * aspect], dtype=np.float32)
    p12 = np.array([landmarks[12].x * aspect, landmarks[12].y, landmarks[12].z * aspect], dtype=np.float32)
    return float(np.linalg.norm(p12 - p0) / (np.linalg.norm(p10 - p0) + 1e-6))


def _trim_exit_tail(stroke: list[tuple[float, float]]) -> list[tuple[float, float]]:
    """Removes any abrupt jump segments left at the very end of a stroke."""
    if len(stroke) < 6:
        return stroke
    segs = [
        math.hypot(stroke[i][0] - stroke[i - 1][0], stroke[i][1] - stroke[i - 1][1])
        for i in range(1, len(stroke))
    ]
    med = float(np.median(segs))
    if med <= 1e-6:
        return stroke

    trimmed = list(stroke)
    for _ in range(3):
        if len(trimmed) < 5:
            break
        last_len = math.hypot(trimmed[-1][0] - trimmed[-2][0], trimmed[-1][1] - trimmed[-2][1])
        if last_len > med * 2.0:
            trimmed.pop()
        else:
            break
    return trimmed


def _chaikin_smooth(stroke: list[tuple[float, float]], iterations: int = 2) -> list[tuple[float, float]]:
    """Smooths jittery air-written polylines into fluid cursive ink while preserving endpoints."""
    pts = list(stroke)
    for _ in range(iterations):
        if len(pts) < 3:
            break
        nxt = [pts[0]]
        for i in range(len(pts) - 1):
            x0, y0 = pts[i]
            x1, y1 = pts[i + 1]
            nxt.append((0.75 * x0 + 0.25 * x1, 0.75 * y0 + 0.25 * y1))
            nxt.append((0.25 * x0 + 0.75 * x1, 0.25 * y0 + 0.75 * y1))
        nxt.append(pts[-1])
        pts = nxt
    return pts


def _split_into_word_groups(
    strokes: list[list[tuple[float, float]]], aspect: float = 4.0 / 3.0
) -> list[list[list[tuple[float, float]]]]:
    """
    Groups overlapping/close strokes into words (keeps cursive loops, 't' crosses, and 'i' dots together)
    while splitting separate words whenever there is a deliberate horizontal space.
    """
    valid = [s for s in strokes if len(s) >= 2]
    if not valid:
        return []

    all_y = [p[1] for s in valid for p in s]
    line_h = max(max(all_y) - min(all_y), 0.08)
    space_thresh = max(0.095, line_h * 0.72)

    items = []
    for s in valid:
        xs = [p[0] * aspect for p in s]
        items.append((min(xs), max(xs), s))
    items.sort(key=lambda it: it[0])

    groups: list[list[list[tuple[float, float]]]] = []
    cur_group = [items[0][2]]
    cur_max_x = items[0][1]

    for x0, x1, s in items[1:]:
        if (x0 - cur_max_x) > space_thresh:
            groups.append(cur_group)
            cur_group = [s]
            cur_max_x = x1
        else:
            cur_group.append(s)
            cur_max_x = max(cur_max_x, x1)
    groups.append(cur_group)
    return groups


def _render_word_for_trocr(
    strokes: list[list[tuple[float, float]]], aspect: float = 4.0 / 3.0
) -> np.ndarray | None:
    """
    Renders a cursive or print word onto a clean paper-like strip tuned for Microsoft TrOCR.
    """
    valid = [s for s in strokes if len(s) >= 2]
    if not valid:
        return None

    xs = [p[0] * aspect for s in valid for p in s]
    ys = [p[1] for s in valid for p in s]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    span_x = max(max_x - min_x, 0.015)
    span_y = max(max_y - min_y, 0.045)

    target_h = 112.0
    scale = min(target_h / span_y, 760.0 / max(span_x, 0.04))
    draw_w = span_x * scale
    draw_h = span_y * scale

    pad_x = 34
    pad_y = 26
    # Keep single narrow letters from being stretched flat when ViT resizes to 384x384
    img_h = max(140, int(round(draw_h)) + pad_y * 2)
    img_w = max(int(round(img_h * 1.15)), int(round(draw_w)) + pad_x * 2)

    off_x = (img_w - draw_w) * 0.5
    off_y = (img_h - draw_h) * 0.5

    canvas = np.full((img_h, img_w), 252, dtype=np.uint8)
    thickness = max(4, min(7, int(round(target_h * 0.048))))

    for stroke in valid:
        smooth = _chaikin_smooth(stroke, iterations=2)
        pts = [
            (
                int(round((p[0] * aspect - min_x) * scale + off_x)),
                int(round((p[1] - min_y) * scale + off_y)),
            )
            for p in smooth
        ]
        for i in range(1, len(pts)):
            cv2.line(canvas, pts[i - 1], pts[i], 20, thickness, cv2.LINE_AA)

    # Soft pen-on-paper anti-aliasing (matches IAM handwriting dataset texture)
    return cv2.GaussianBlur(canvas, (3, 3), 0.75)


def _clean_trocr_word(raw: str) -> str:
    """Strips stray IAM sentence-end punctuation hallucinated on standalone words."""
    text = raw.strip().strip('"\'.,;:!?-_()[]')
    return text.strip()


class WriteController:
    """Cursive & print air-writing canvas powered by Microsoft TrOCR with zero-hook pen lift."""

    MODEL_ID = "microsoft/trocr-base-handwritten"

    def __init__(self, actions, auto_submit_sec: float = 1.5, lift_rollback_sec: float = 0.11):
        self.actions = actions
        self.typing_enabled = True
        self.auto_submit_sec = auto_submit_sec
        self.lift_rollback_sec = lift_rollback_sec

        self.strokes: list[list[tuple[float, float]]] = []
        self._active_stroke: list[tuple[float, float, float]] | None = None  # (x, y, timestamp)
        self._stroke_start_t = 0.0
        self._draw_arm_frames = 0
        self._smooth_pt: tuple[float, float] | None = None
        self._cursor_pt: tuple[float, float] | None = None
        self._pen_down = False
        self._last_result_id = -1

        # Hands-free auto-submit timer when hand leaves frame
        self._idle_since: float | None = None

        # Gesture hold timers (Submit / Undo / Clear)
        self._hold_kind = None
        self._hold_start = 0.0
        self._hold_locked = False
        self.hold_label = ""
        self.hold_progress = 0.0

        # Background TrOCR worker (lazy-initialized on first entry to WRITE mode)
        self._jobs: queue.Queue = queue.Queue(maxsize=2)
        self._lock = threading.Lock()
        self._ocr_started = False
        self._ocr_ready = False
        self._ocr_busy = False
        self._ocr_error = ""
        self._pending_result: str | None = None
        self._preview_img: np.ndarray | None = None
        self._running = True
        self._worker_thread = None

        self.last_text = ""
        self._status_text = ""
        self._status_until = 0.0

    def _ensure_ocr_started(self):
        if self._ocr_started:
            return
        self._ocr_started = True
        self._worker_thread = threading.Thread(target=self._ocr_loop, daemon=True)
        self._worker_thread.start()

    def _ocr_loop(self):
        try:
            from transformers import TrOCRProcessor, VisionEncoderDecoderModel

            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            print(f"[WriteController] Loading {self.MODEL_ID} on {device} (first run downloads ~1.3 GB)...")
            processor = TrOCRProcessor.from_pretrained(self.MODEL_ID)
            model = VisionEncoderDecoderModel.from_pretrained(self.MODEL_ID).to(device)
            if device.type == "cuda":
                model = model.half()
            model.eval()

            with self._lock:
                self._ocr_ready = True
            print(f"[WriteController] TrOCR handwriting/cursive engine ready on {device}.")
        except Exception as exc:
            with self._lock:
                self._ocr_error = f"TrOCR load error: {exc}"
            print(f"[WriteController] Failed to load TrOCR: {exc}")
            return

        while self._running:
            try:
                job_strokes = self._jobs.get(timeout=0.2)
            except queue.Empty:
                continue

            if job_strokes is None:
                break

            with self._lock:
                self._ocr_busy = True

            words_out = []
            preview_strips = []
            try:
                word_groups = _split_into_word_groups(job_strokes)
                for grp in word_groups:
                    strip = _render_word_for_trocr(grp)
                    if strip is None:
                        continue
                    preview_strips.append(strip)
                    pil_img = Image.fromarray(strip).convert("RGB")
                    pixel_values = processor(images=pil_img, return_tensors="pt").pixel_values.to(device)
                    if device.type == "cuda":
                        pixel_values = pixel_values.half()

                    with torch.no_grad():
                        gen_ids = model.generate(
                            pixel_values,
                            max_new_tokens=24,
                            num_beams=4,
                            early_stopping=True,
                        )
                    raw_word = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]
                    cleaned = _clean_trocr_word(raw_word)
                    if cleaned:
                        words_out.append(cleaned)
            except Exception as exc:
                print(f"[WriteController] TrOCR inference error: {exc}")

            full_text = " ".join(words_out).strip()

            preview = None
            if preview_strips:
                target_h = 56
                resized = []
                for idx, st in enumerate(preview_strips):
                    sh, sw = st.shape[:2]
                    nw = max(24, int(round(sw * (target_h / float(sh)))))
                    resized.append(cv2.resize(st, (nw, target_h), interpolation=cv2.INTER_AREA))
                    if idx < len(preview_strips) - 1:
                        resized.append(np.full((target_h, 14), 235, dtype=np.uint8))
                preview = np.hstack(resized)

            with self._lock:
                self._preview_img = preview
                self._pending_result = full_text
                self._ocr_busy = False

    def _flash(self, text: str, duration: float = 1.5):
        self._status_text = text
        self._status_until = time.perf_counter() + duration

    def _finish_stroke(self, rollback: bool = True):
        """
        Finalizes the current stroke and rolls back the last ~110 ms of transition points
        so lifting your middle finger into Peace never leaves a stray hook/line.
        """
        self._draw_arm_frames = 0
        if self._active_stroke is not None:
            pts_t = self._active_stroke
            duration = (pts_t[-1][2] - self._stroke_start_t) if pts_t else 0.0

            if rollback and len(pts_t) >= 4:
                cutoff = pts_t[-1][2] - self.lift_rollback_sec
                kept = [(x, y) for (x, y, t) in pts_t if t <= cutoff]
                if len(kept) < 2:
                    # Short deliberate stroke (e.g. 'i' dot): keep if held long enough
                    kept = [(x, y) for (x, y, _) in pts_t[: max(2, len(pts_t) - 1)]] if duration >= 0.14 else []
            else:
                kept = [(x, y) for (x, y, _) in pts_t]

            if len(kept) >= 2:
                cleaned = _trim_exit_tail(kept)
                path_len = sum(
                    math.hypot(cleaned[i][0] - cleaned[i - 1][0], cleaned[i][1] - cleaned[i - 1][1])
                    for i in range(1, len(cleaned))
                )
                # Discard accidental micro-glitches while preserving real strokes & deliberate 'i' dots
                if path_len >= 0.016 or duration >= 0.15:
                    self.strokes.append(cleaned)

            self._active_stroke = None
        self._smooth_pt = None
        self._pen_down = False

    def clear_canvas(self):
        self._finish_stroke(rollback=False)
        self.strokes.clear()
        self._idle_since = None
        self.hold_label = ""
        self.hold_progress = 0.0
        self._flash("Canvas Cleared", 0.65)

    def undo_stroke(self):
        self._finish_stroke(rollback=False)
        self._idle_since = None
        if self.strokes:
            self.strokes.pop()
            self._flash("Undo Stroke", 0.6)
        else:
            self._flash("Canvas Empty", 0.5)

    def submit_canvas(self):
        self._finish_stroke(rollback=True)
        self._idle_since = None
        if not self.strokes:
            self._flash("Write a word first", 0.7)
            return

        with self._lock:
            ready = self._ocr_ready
            busy = self._ocr_busy
        if not ready:
            self._flash("TrOCR still loading... check terminal", 1.0)
            return
        if busy:
            return

        snapshot = [list(s) for s in self.strokes]
        try:
            self._jobs.put_nowait(snapshot)
            self.strokes.clear()
            self.hold_label = ""
            self.hold_progress = 0.0
            self._flash("Reading cursive / handwriting...", 1.6)
        except queue.Full:
            pass

    def reset_transient(self):
        self._finish_stroke(rollback=True)
        self._cursor_pt = None
        self._idle_since = None
        self._hold_kind = None
        self._hold_locked = False
        self.hold_label = ""
        self.hold_progress = 0.0

    def update(self, hands_data: list[tuple], paused: bool = False, result_id: int = 0) -> str:
        self._ensure_ocr_started()
        now = time.perf_counter()

        ocr_text = None
        with self._lock:
            if self._pending_result is not None:
                ocr_text = self._pending_result
                self._pending_result = None
            ready = self._ocr_ready
            busy = self._ocr_busy
            err = self._ocr_error

        if ocr_text is not None:
            if ocr_text:
                self.last_text = ocr_text
                if self.typing_enabled:
                    self.actions.keyboard.type(ocr_text + " ")
                self._flash(f'TYPED: "{ocr_text}"', 2.0)
            else:
                self._flash("Could not read - try slightly larger letters", 1.4)

        if err:
            return err

        if paused:
            self.reset_transient()
            return self._status_text if now < self._status_until else ""

        # Hand left frame -> auto-read whole word after 1.5s while Notepad/target app keeps focus
        if not hands_data:
            self._finish_stroke(rollback=True)
            self._cursor_pt = None
            self._hold_kind = None
            self._hold_locked = False

            if not ready:
                self._idle_since = None
                self.hold_label = ""
                self.hold_progress = 0.0
                return "Loading TrOCR Cursive Model (first run downloads ~1.3 GB)..."
            if busy:
                self._idle_since = None
                self.hold_label = ""
                self.hold_progress = 0.0
                return "Reading handwriting..."

            if self.strokes:
                if self._idle_since is None:
                    self._idle_since = now
                elapsed = now - self._idle_since
                rem = max(0.0, self.auto_submit_sec - elapsed)
                self.hold_label = f"AUTO-READ IN {rem:.1f}s..."
                self.hold_progress = min(elapsed / self.auto_submit_sec, 1.0)
                if elapsed >= self.auto_submit_sec:
                    self.submit_canvas()
                    return "Reading handwriting..."
                return self.hold_label

            self._idle_since = None
            self.hold_label = ""
            self.hold_progress = 0.0
            return self._status_text if now < self._status_until else ""

        self._idle_since = None
        landmarks, _, fingers = hands_data[0]
        is_new = result_id != self._last_result_id
        if is_new:
            self._last_result_id = result_id

        # Early Middle-Lift Guard: stops ink the instant middle finger starts rising (zero Peace hooks!)
        mid_ratio = _middle_lift_ratio(landmarks)
        middle_lifting = (fingers[2] == 1) or (mid_ratio > 0.94)

        # 1. Pen Down (Draw Cursive or Print): Index up, middle firmly curled, ring & pinky curled
        draw_pose = (fingers[1] == 1) and (not middle_lifting) and (fingers[3] == 0) and (fingers[4] == 0)
        if draw_pose:
            self._hold_kind = None
            self._hold_locked = False
            self.hold_label = ""
            self.hold_progress = 0.0

            if is_new:
                self._draw_arm_frames += 1
                rx, ry = landmarks[8].x, landmarks[8].y
                self._cursor_pt = (rx, ry)

                # 2-frame debounce before dropping ink so hand entry never drops stray dots
                if self._draw_arm_frames >= 2:
                    self._pen_down = True
                    if self._smooth_pt is None:
                        sx, sy = rx, ry
                    else:
                        # Responsive EMA preserves tight cursive loops (e, l, o, a, s)
                        sx = 0.68 * rx + 0.32 * self._smooth_pt[0]
                        sy = 0.68 * ry + 0.32 * self._smooth_pt[1]
                    self._smooth_pt = (sx, sy)
                    self._cursor_pt = (sx, sy)

                    if self._active_stroke is None:
                        self._active_stroke = [(sx, sy, now)]
                        self._stroke_start_t = now
                    else:
                        px, py, _ = self._active_stroke[-1]
                        if math.hypot(sx - px, sy - py) > 0.0040:
                            self._active_stroke.append((sx, sy, now))

            return "DRAWING (Cursive/Print) | Lift Middle: Pen Up | Drop Hand: Read"

        # Pen lifted (middle began rising or pose changed) -> finish & roll back last 110ms twitch
        self._finish_stroke(rollback=True)

        # 2. Hover / Lift Pen: Index up + middle rising/up (Peace)
        hover_pose = (fingers[1] == 1) and middle_lifting and (fingers[3] == 0) and (fingers[4] == 0)
        if hover_pose:
            self._hold_kind = None
            self._hold_locked = False
            self.hold_label = ""
            self.hold_progress = 0.0
            self._cursor_pt = (landmarks[8].x, landmarks[8].y)
            return self._status_text if now < self._status_until else "PEN UP (Clean Lift) - Curl Middle to Draw"

        self._cursor_pt = None

        # 3. Canvas Actions (Thumbs Up = Instant Read, Fist = Undo, Open Palm = Clear)
        pose = detect_static_pose(landmarks, fingers)
        target_action = None
        hold_dur = 0.45

        if pose == "THUMBS_UP" and self.strokes:
            target_action = "SUBMIT"
            hold_dur = 0.45
            self.hold_label = "HOLD THUMBS UP -> READ WORD"
        elif pose == "FIST" and self.strokes:
            target_action = "UNDO"
            hold_dur = 0.45
            self.hold_label = "HOLD FIST -> UNDO STROKE"
        elif fingers == [1, 1, 1, 1, 1] and self.strokes:
            target_action = "CLEAR"
            hold_dur = 0.60
            self.hold_label = "HOLD PALM -> CLEAR CANVAS"

        if target_action is not None:
            if not self._hold_locked:
                if self._hold_kind != target_action:
                    self._hold_kind = target_action
                    self._hold_start = now
                self.hold_progress = min((now - self._hold_start) / hold_dur, 1.0)
                if self.hold_progress >= 1.0:
                    self._hold_locked = True
                    self.hold_progress = 0.0
                    self.hold_label = ""
                    if target_action == "SUBMIT":
                        self.submit_canvas()
                    elif target_action == "UNDO":
                        self.undo_stroke()
                    elif target_action == "CLEAR":
                        self.clear_canvas()
        else:
            self._hold_kind = None
            self._hold_locked = False
            self.hold_label = ""
            self.hold_progress = 0.0

        if not ready:
            return "Loading TrOCR Cursive Model (first run downloads ~1.3 GB)..."
        if busy:
            return "Reading handwriting..."
        if self.hold_label:
            return self.hold_label
        return self._status_text if now < self._status_until else (
            "Write cursive/print word along guide | Lift Middle: Pen Up | Drop Hand: Read"
        )

    def draw_overlay(self, frame: np.ndarray):
        h, w = frame.shape[:2]

        # Subtle horizontal writing guide band for straight cursive/print words
        gx1, gx2 = int(w * 0.06), int(w * 0.94)
        gy_top, gy_bot = int(h * 0.34), int(h * 0.68)
        cv2.line(frame, (gx1, gy_top), (gx2, gy_top), (75, 85, 100), 1, cv2.LINE_AA)
        for x in range(gx1, gx2, 18):
            cv2.line(frame, (x, gy_bot), (min(x + 9, gx2), gy_bot), (110, 130, 155), 1, cv2.LINE_AA)

        # Draw completed (smoothed) + active strokes
        for stroke in self.strokes:
            smooth = _chaikin_smooth(stroke, iterations=1)
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in smooth], dtype=np.int32)
            cv2.polylines(frame, [pts], False, (255, 160, 40), 6, cv2.LINE_AA)
            cv2.polylines(frame, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)

        if self._active_stroke and len(self._active_stroke) >= 2:
            pts = np.array([[int(p[0] * w), int(p[1] * h)] for p in self._active_stroke], dtype=np.int32)
            cv2.polylines(frame, [pts], False, (80, 220, 255), 6, cv2.LINE_AA)
            cv2.polylines(frame, [pts], False, (255, 255, 255), 2, cv2.LINE_AA)

        # Pen cursor indicator
        if self._cursor_pt is not None:
            cx, cy = int(self._cursor_pt[0] * w), int(self._cursor_pt[1] * h)
            if self._pen_down:
                cv2.circle(frame, (cx, cy), 7, (80, 255, 180), -1, cv2.LINE_AA)
            else:
                cv2.circle(frame, (cx, cy), 8, (220, 220, 220), 2, cv2.LINE_AA)

        # Top-right mini ink preview of the exact strip sent to TrOCR
        with self._lock:
            prev = self._preview_img
        if prev is not None:
            ph, pw = prev.shape[:2]
            max_w = 220
            if pw > max_w:
                scale = max_w / float(pw)
                prev_disp = cv2.resize(prev, (max_w, max(24, int(round(ph * scale)))), interpolation=cv2.INTER_AREA)
            else:
                prev_disp = prev
            dh, dw = prev_disp.shape[:2]
            x1, y1 = w - dw - 14, 78
            if x1 > 10 and y1 + dh < h - 60:
                frame[y1 : y1 + dh, x1 : x1 + dw] = cv2.cvtColor(prev_disp, cv2.COLOR_GRAY2BGR)
                cv2.rectangle(frame, (x1 - 1, y1 - 1), (x1 + dw, y1 + dh), (80, 180, 255), 1)

        if self.hold_label and self.hold_progress > 0:
            bar_w = 240
            x0, y0 = (w - bar_w) // 2, h - 54
            cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + 14), (40, 42, 48), -1)
            cv2.rectangle(frame, (x0, y0), (x0 + int(bar_w * self.hold_progress), y0 + 14), (80, 220, 255), -1)

        if self.last_text:
            cv2.putText(
                frame,
                f'LAST: "{self.last_text}"',
                (w - 280, h - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.54,
                (120, 220, 255),
                2,
                cv2.LINE_AA,
            )

    def close(self):
        self._running = False
        try:
            self._jobs.put_nowait(None)
        except queue.Full:
            pass