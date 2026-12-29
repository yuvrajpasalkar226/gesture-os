import os
import sys
import time
import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.camera import ThreadedCamera
from core.lighting import AdaptiveLighting
from core.tracker import HandTracker, draw_hand, normalize_landmarks

DATASET_PATH = os.path.join("data", "numbers_dataset.npz")
SAMPLES_PER_BURST = 80
COUNTDOWN_SEC = 1.2


def load_existing() -> dict[int, list[np.ndarray]]:
    buckets = {d: [] for d in range(10)}
    if os.path.exists(DATASET_PATH):
        npz = np.load(DATASET_PATH)
        X, y = npz["X"], npz["y"]
        for feat, label in zip(X, y):
            d = int(label)
            if 0 <= d <= 9:
                buckets[d].append(feat.astype(np.float32))
        print(f"Loaded existing dataset ({len(y)} samples).")
    return buckets


def save_dataset(buckets: dict[int, list[np.ndarray]]):
    X_list, y_list = [], []
    for d in range(10):
        for feat in buckets[d]:
            X_list.append(feat)
            y_list.append(d)
    if not X_list:
        print("No samples recorded; nothing saved.")
        return
    os.makedirs(os.path.dirname(DATASET_PATH), exist_ok=True)
    np.savez_compressed(
        DATASET_PATH,
        X=np.array(X_list, dtype=np.float32),
        y=np.array(y_list, dtype=np.int64),
    )
    print(f"Saved {len(y_list)} samples to {DATASET_PATH}")


def main():
    buckets = load_existing()
    cam = ThreadedCamera(src=0, width=640, height=480, fps=60)
    lighting = AdaptiveLighting()
    tracker = HandTracker(num_hands=1, min_conf=0.45)

    active_digit = None
    burst_target = 0
    burst_collected = 0
    ready_at = 0.0
    last_res_id = -1

    print("Press 0-9 to record a digit (1.2s countdown -> 80 frames). 'r' clears last digit, 'q' saves & quits.")
    try:
        while True:
            ok, frame = cam.read()
            if not ok:
                continue

            frame = lighting.process(frame)
            tracker.process_async(frame)
            hands_raw, res_id, _ = tracker.get_latest_with_meta()
            is_new = res_id != last_res_id
            if is_new:
                last_res_id = res_id

            if hands_raw:
                draw_hand(frame, hands_raw[0][0], hands_raw[0][1])

            now = time.perf_counter()
            status_text = "Press key 0-9 to record that digit  |  'q' Save & Quit"
            status_color = (220, 220, 220)

            if active_digit is not None:
                if now < ready_at:
                    rem = ready_at - now
                    status_text = f"DIGIT {active_digit}: Hold pose... {rem:.1f}s"
                    status_color = (0, 210, 255)
                else:
                    if is_new and hands_raw:
                        feat63 = normalize_landmarks(hands_raw[0][0])
                        buckets[active_digit].append(feat63)
                        burst_collected += 1
                    status_text = f"RECORDING DIGIT {active_digit}: {burst_collected}/{burst_target} (tilt hand slightly)"
                    status_color = (80, 255, 140)
                    if burst_collected >= burst_target:
                        active_digit = None

            # Top HUD
            h, w = frame.shape[:2]
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, 0), (w, 58), (18, 18, 22), -1)
            cv2.rectangle(overlay, (0, h - 42), (w, h), (18, 18, 22), -1)
            cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

            cv2.putText(frame, status_text, (14, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.56, status_color, 2, cv2.LINE_AA)

            # Bottom per-digit counts
            step_w = w // 10
            for d in range(10):
                cnt = len(buckets[d])
                c = (80, 255, 140) if cnt >= SAMPLES_PER_BURST else ((0, 210, 255) if cnt > 0 else (130, 130, 140))
                cv2.putText(
                    frame,
                    f"{d}:{cnt}",
                    (8 + d * step_w, h - 14),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    c,
                    1,
                    cv2.LINE_AA,
                )

            cv2.imshow("GestureOS - 0-9 Dataset Recorder", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif ord("0") <= key <= ord("9"):
                active_digit = key - ord("0")
                burst_collected = 0
                burst_target = SAMPLES_PER_BURST
                ready_at = time.perf_counter() + COUNTDOWN_SEC
            elif key == ord("r") and active_digit is None:
                # Quick clear: press 'r' then immediately press a digit, or reset all with Shift+R
                pass
            elif key == ord("C"):
                buckets = {d: [] for d in range(10)}
                print("Cleared all recorded samples.")
    finally:
        save_dataset(buckets)
        tracker.close()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()