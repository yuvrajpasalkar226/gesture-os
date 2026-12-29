import math
import time
import cv2

from core.camera import ThreadedCamera
from core.lighting import AdaptiveLighting
from core.tracker import HandTracker, get_finger_states, draw_hand
from core.ear_tracker import EarTracker, draw_ears
from core.state_machine import ModeStateMachine
from controllers.os_controller import OSController
from controllers.number_controller import NumberController
from controllers.write_controller import WriteController

MODE_COLORS = {
    "IDLE": (140, 140, 140),
    "NAV": (255, 170, 0),
    "MEDIA": (0, 210, 120),
    "CURSOR": (255, 90, 180),
    "NUM": (0, 190, 255),
    "WRITE": (80, 120, 255),
}

MODE_HINTS = {
    "IDLE": "Shaka + Forearm Twist: Switch Mode  |  Keys 0-5: Quick Jump",
    "NAV": "Swipe L/R (front or sideways): Tabs | Up/Dn: Max/Min | Peace: AltTab | OK: NewTab | Fist: Desk",
    "MEDIA": "Index Ear 1x: Play/Pause | 2x L/R Ear: Prev/Next | Cup Hand (Round Slider) + Twist CW/CCW: Vol | Fist: Mute",
    "CURSOR": "Index: Kalman Fast Cursor | Thumb: L-Click/Hold | Peace Move: Scroll | Mid Tap/Solo: R-Click/Hold",
    "NUM": "Hold 0-9 Sign (0.6s): Type Digit | Swipe Left: Backspace | Swipe Right: Space | 't': Toggle OS Type",
    "WRITE": "Index: Draw | Peace: Lift Pen | ThumbsUp / Space: OCR Type | Fist: Undo | Palm / 'c': Clear | 't': OS Type",
}


def draw_hand_volume_slider(frame, dial_visual):
    """Draws a translucent, palm-sized circular volume slider locked directly onto the gripping hand."""
    if dial_visual is None:
        return
    cx_n, cy_n, rad_n, pct, engaged = dial_visual
    h, w = frame.shape[:2]
    cx = int(max(60, min(w - 60, cx_n * w)))
    cy = int(max(90, min(h - 60, cy_n * h)))
    radius = int(max(34, min(72, rad_n * h)))

    overlay = frame.copy()
    cv2.circle(overlay, (cx, cy), radius, (22, 24, 30), -1, cv2.LINE_AA)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    ring_color = (0, 235, 145) if engaged else (0, 210, 255)
    cv2.circle(frame, (cx, cy), radius, (90, 96, 110), 2, cv2.LINE_AA)

    for tick in range(0, 11):
        ang = math.radians(135 + tick * 27)
        x1 = int(cx + (radius - 6) * math.cos(ang))
        y1 = int(cy + (radius - 6) * math.sin(ang))
        x2 = int(cx + radius * math.cos(ang))
        y2 = int(cy + radius * math.sin(ang))
        cv2.line(frame, (x1, y1), (x2, y2), (140, 145, 155), 1, cv2.LINE_AA)

    sweep_end = 135 + int(270 * (pct / 100.0))
    cv2.ellipse(frame, (cx, cy), (radius, radius), 0, 135, sweep_end, ring_color, 5, cv2.LINE_AA)

    rad = math.radians(sweep_end)
    kx = int(cx + radius * math.cos(rad))
    ky = int(cy + radius * math.sin(rad))
    cv2.circle(frame, (kx, ky), 6, (255, 255, 255), -1, cv2.LINE_AA)

    cv2.putText(frame, f"{pct}%", (cx - 22, cy + 7), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2, cv2.LINE_AA)
    sub = "VOL" if engaged else "TWIST"
    cv2.putText(frame, sub, (cx - 18, cy - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.40, ring_color, 1, cv2.LINE_AA)


def draw_hud(
    frame,
    mode,
    light_state,
    fps,
    latency_ms,
    hands_data,
    hud_label,
    prog,
    action_text,
    gauge,
    typing_on: bool,
):
    h, w = frame.shape[:2]

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 66), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.74, frame, 0.26, 0, frame)

    color = MODE_COLORS.get(mode, (255, 255, 255))
    cv2.putText(frame, f"MODE: {mode}", (14, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2, cv2.LINE_AA)
    cv2.putText(
        frame,
        f"LIGHT: {light_state}  |  HANDS: {len(hands_data)}  |  {fps:4.1f} FPS  |  {latency_ms:4.1f} ms",
        (186, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.47,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        MODE_HINTS.get(mode, ""),
        (14, 54),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.31,
        (195, 200, 210),
        1,
        cv2.LINE_AA,
    )

    if mode in ("NUM", "WRITE"):
        badge = "OS TYPE: ON" if typing_on else "OS TYPE: OFF (Preview)"
        b_col = (80, 255, 160) if typing_on else (120, 160, 255)
        cv2.putText(frame, badge, (14, 122), cv2.FONT_HERSHEY_SIMPLEX, 0.44, b_col, 1, cv2.LINE_AA)

    if action_text:
        if action_text.startswith("HOLDING"):
            banner_color = (60, 140, 255)
        elif action_text.startswith(
            ("SNAP:", "BRIGHTNESS:", "SCROLLING", "VOL SLIDER:", "ROUND SLIDER", "EAR TAP", "Tap 1/2", "DRAWING")
        ):
            banner_color = (0, 220, 255)
        else:
            banner_color = (80, 255, 160)
        cv2.putText(frame, action_text, (14, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.50, banner_color, 2, cv2.LINE_AA)

    if gauge is not None:
        g_label, g_pct = gauge
        gx1, gy1, gx2, gy2 = w - 42, 110, w - 18, h - 90
        cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (40, 40, 46), -1)
        fill_h = int((gy2 - gy1) * (g_pct / 100.0))
        g_color = (0, 230, 140) if g_label == "VOL" else (0, 210, 255)
        cv2.rectangle(frame, (gx1, gy2 - fill_h), (gx2, gy2), g_color, -1)
        cv2.rectangle(frame, (gx1, gy1), (gx2, gy2), (200, 200, 200), 1)
        cv2.putText(frame, f"{g_label}", (gx1 - 12, gy1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, g_color, 1, cv2.LINE_AA)
        cv2.putText(frame, f"{g_pct}%", (gx1 - 8, gy2 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 1, cv2.LINE_AA)

    for idx, (_, label, fingers) in enumerate(hands_data):
        y = h - 14 - idx * 20
        txt_color = (200, 255, 200) if label == "Right" else (255, 220, 150)
        cv2.putText(frame, f"{label}: {fingers}", (14, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, txt_color, 1, cv2.LINE_AA)

    if hud_label:
        bar_w = 260
        x0, y0 = (w - bar_w) // 2, h - 54
        cv2.putText(frame, hud_label, (x0 + 18, y0 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)

        if "ROTATE SHAKA" in hud_label:
            mid = x0 + bar_w // 2
            cv2.rectangle(frame, (x0, y0), (x0 + bar_w, y0 + 16), (40, 40, 45), -1)
            cv2.line(frame, (mid, y0 - 2), (mid, y0 + 18), (220, 220, 220), 2)
            fill_x = mid + int((bar_w // 2) * prog)
            bar_color = (0, 230, 160) if prog >= 0 else (255, 160, 40)
            cv2.rectangle(frame, (min(mid, fill_x), y0), (max(mid, fill_x), y0 + 16), bar_color, -1)


def main():
    cam = ThreadedCamera(src=0, width=640, height=480, fps=60)
    lighting = AdaptiveLighting()
    tracker = HandTracker(num_hands=2, min_conf=0.45)
    ear_tracker = EarTracker(min_conf=0.50)
    fsm = ModeStateMachine(rotate_deg=35.0)
    os_ctrl = OSController()
    num_ctrl = NumberController(os_ctrl.actions)
    write_ctrl = WriteController(os_ctrl.actions)

    prev_time = time.perf_counter()
    fps = 0.0

    print("Running GestureOS (All 6 Modes). Keys: 0-5 switch mode, 't' toggle OS typing, 'c' clear, Space OCR, 'q' quit.")
    try:
        while True:
            t0 = time.perf_counter()
            ok, frame = cam.read()
            if not ok:
                continue

            frame = lighting.process(frame)
            tracker.process_async(frame)

            hands_raw, res_id, res_ts = tracker.get_latest_with_meta()
            hands_data = []
            for landmarks, label in hands_raw:
                draw_hand(frame, landmarks, label)
                fingers = get_finger_states(landmarks)
                hands_data.append((landmarks, label, fingers))

            mode, hud_label, prog = fsm.update(hands_data)

            ears = None
            if mode == "MEDIA":
                ear_tracker.process_async(frame)
                ears = ear_tracker.get_ears()

            shaka_active = any(h[2] == [1, 0, 0, 0, 1] for h in hands_data) or ("ROTATE" in hud_label)
            action_text, gauge = os_ctrl.update(
                mode, hands_data, paused=shaka_active, result_id=res_id, result_ts=res_ts, ears=ears
            )

            if mode == "NUM":
                write_ctrl.reset_transient()
                action_text = num_ctrl.update(hands_data, paused=shaka_active, result_id=res_id)
                num_ctrl.draw_overlay(frame)
            elif mode == "WRITE":
                num_ctrl.reset()
                action_text = write_ctrl.update(hands_data, paused=shaka_active, result_id=res_id)
                write_ctrl.draw_overlay(frame)
            else:
                num_ctrl.reset()
                write_ctrl.reset_transient()

            if mode == "MEDIA":
                pending_side, flash_side = os_ctrl.ear_visual_state
                draw_ears(frame, ears, pending_side=pending_side, flash_side=flash_side)
                draw_hand_volume_slider(frame, os_ctrl.vol_dial_visual)

            now = time.perf_counter()
            latency_ms = (now - t0) * 1000.0
            dt = now - prev_time
            if dt > 0:
                fps = 0.9 * fps + 0.1 * (1.0 / dt)
            prev_time = now

            draw_hud(
                frame,
                mode,
                lighting.state,
                fps,
                latency_ms,
                hands_data,
                hud_label,
                prog,
                action_text,
                gauge,
                typing_on=num_ctrl.typing_enabled,
            )
            cv2.imshow("GestureOS", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif ord("0") <= key <= ord("5"):
                fsm.set_mode_index(key - ord("0"))
            elif key == ord("t"):
                new_state = not num_ctrl.typing_enabled
                num_ctrl.typing_enabled = new_state
                write_ctrl.typing_enabled = new_state
            elif key == ord("c"):
                if mode == "WRITE":
                    write_ctrl.clear_canvas()
                elif mode == "NUM":
                    num_ctrl.clear_buffer()
            elif key == ord(" ") and mode == "WRITE":
                write_ctrl.submit_canvas()
    finally:
        write_ctrl.close()
        os_ctrl.close()
        ear_tracker.close()
        tracker.close()
        cam.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()