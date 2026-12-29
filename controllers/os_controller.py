import json
import math
import os
import time
import numpy as np
from core.gestures import (
    SwipeDetector,
    detect_static_pose,
    is_palm_rotated,
    is_volume_dial_grip,
    palm_center,
    palm_scale_2d,
    pinch_ratio,
    thumb_index_side_gap,
    volume_dial_pose,
)
from controllers.system_actions import SystemActions
from controllers.magnetic_snap import MagneticSnapper


def _dist_to_rect(x: float, y: float, rect: tuple[int, int, int, int]) -> float:
    left, top, right, bottom = rect
    dx = max(left - x, 0.0, x - right)
    dy = max(top - y, 0.0, y - bottom)
    return math.hypot(dx, dy)


def _wrap_deg(angle: float) -> float:
    return (angle + 180.0) % 360.0 - 180.0


class AdaptiveKalman2D:
    """4-state [x, y, vx, vy] Constant-Velocity Kalman Filter with adaptive noise scaling."""

    def __init__(self):
        self._x = None
        self._P = None
        self._t = None
        self._H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)
        self._I = np.eye(4, dtype=np.float64)

    def reset(self):
        self._x = None
        self._P = None
        self._t = None

    def update(self, mx: float, my: float, t: float) -> tuple[float, float, float, float]:
        if self._x is None or (t - self._t) > 0.25:
            self._x = np.array([mx, my, 0.0, 0.0], dtype=np.float64)
            self._P = np.diag([1e-4, 1e-4, 1e-2, 1e-2])
            self._t = t
            return mx, my, 0.0, 0.0

        dt = max(0.008, min(0.08, t - self._t))
        self._t = t

        F = np.array(
            [
                [1.0, 0.0, dt, 0.0],
                [0.0, 1.0, 0.0, dt],
                [0.0, 0.0, 0.92, 0.0],
                [0.0, 0.0, 0.0, 0.92],
            ],
            dtype=np.float64,
        )
        q = 18.0
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = q * np.array(
            [
                [0.25 * dt4, 0.0, 0.5 * dt3, 0.0],
                [0.0, 0.25 * dt4, 0.0, 0.5 * dt3],
                [0.5 * dt3, 0.0, dt2, 0.0],
                [0.0, 0.5 * dt3, 0.0, dt2],
            ],
            dtype=np.float64,
        )

        x_pred = F @ self._x
        P_pred = F @ self._P @ F.T + Q

        z = np.array([mx, my], dtype=np.float64)
        innov = z - (self._H @ x_pred)
        innov_mag = float(math.hypot(innov[0], innov[1]))
        r_var = 5.5e-5 if innov_mag < 0.004 else (1.5e-5 if innov_mag < 0.015 else 3.0e-6)
        R = np.diag([r_var, r_var])

        S = self._H @ P_pred @ self._H.T + R
        K = P_pred @ self._H.T @ np.linalg.inv(S)

        self._x = x_pred + K @ innov
        self._P = (self._I - K @ self._H) @ P_pred

        return float(self._x[0]), float(self._x[1]), float(self._x[2]), float(self._x[3])


class OSController:
    def __init__(self, bindings_path: str = os.path.join("config", "bindings.json")):
        with open(bindings_path, "r", encoding="utf-8") as f:
            self.bindings = json.load(f)

        self.actions = SystemActions()
        self.swipes = SwipeDetector()
        self.snapper = MagneticSnapper(snap_margin_px=12.0)
        self._kalman = AdaptiveKalman2D()

        # Static pose debouncer (8 steady frames)
        self._candidate_pose = None
        self._candidate_frames = 0
        self._locked_pose = None
        self._confirm_frames = 8
        self._prev_palm = None
        self._suppress_static_until = 0.0
        self._last_mode = "IDLE"

        # Ear Tap state (depth-checked, pose-checked, micro-bounce 2x tap!)
        self._ear_enter_frames = 0
        self._ear_prev_tip = None
        self._ear_in_touch = False
        self._ear_min_dist = 999.0
        self._ear_pending_side = None
        self._ear_pending_time = 0.0
        self._ear_double_window = 0.85
        self._ear_cooldown_until = 0.0
        self._ear_flash_side = None
        self._ear_flash_until = 0.0

        # Palm-Sized Round Volume Slider state
        self._knob_arm_frames = 0
        self._knob_armed = False
        self._knob_engaged = False
        self._knob_accum_deg = 0.0
        self._knob_prev_bar = None
        self._knob_prev_axis = None
        self._vol_level = 0.5
        self._suppress_fist_until = 0.0
        self.vol_dial_visual = None  # (cx, cy, radius_norm, pct, engaged)

        # Predictive fast trackpad state
        self._aim_label = None
        self._last_result_id = -1
        self._prev_kf_pos = None
        self._prev_res_ts = None
        self._recent_speed = 0.0
        self._cx = None
        self._cy = None
        self._cursor_freeze_until = 0.0
        self._click_cooldown_until = 0.0

        # Left Click & Hold/Drag = Thumb
        self._thumb_open_frames = 0
        self._thumb_armed = False
        self._thumb_close_frames = 0
        self._thumb_holding = False
        self._thumb_release_frames = 0

        # Scrolling (Peace up/down) & Quick Right Click (Middle Tap) & Right Hold/Drag (Solo Middle)
        self._last_pointer_seen = 0.0
        self._mid_tap_pending = False
        self._mid_tap_start = 0.0
        self._mid_up_frames = 0
        self._mid_start_y = None
        self._mid_scrolled = False
        self._scroll_prev_y = None
        self._scroll_accum = 0.0
        self._solo_mid_frames = 0
        self._solo_mid_holding = False

        # Brightness = Rotate Palm + Pinch Index & Thumb + Drag Up/Down
        self._bright_arm_frames = 0
        self._bright_active = False
        self._bright_start_y = 0.0
        self._bright_start_pct = 60.0
        self._bright_ema = None

        # 2-Hand Click & Hold Pad
        self._aux_fist_frames = 0
        self._aux_fist_holding = False
        self._aux_peace_frames = 0
        self._aux_peace_holding = False

        # HUD feedback banner
        self._status_text = ""
        self._status_until = 0.0

    @property
    def ear_visual_state(self) -> tuple[str | None, str | None]:
        now = time.perf_counter()
        flash = self._ear_flash_side if now < self._ear_flash_until else None
        return self._ear_pending_side, flash

    def _flash(self, text: str, duration: float = 0.85):
        self._status_text = text
        self._status_until = time.perf_counter() + duration

    def _reset_trackpad(self):
        self._kalman.reset()
        self._prev_kf_pos = None
        self._prev_res_ts = None
        self._recent_speed = 0.0
        self.actions.pause_cursor()
        self.snapper.update_query(False, 0, 0)

    def _reset_volume_knob(self):
        if self._knob_engaged:
            self.actions.finish_volume_drag()
        self._knob_arm_frames = 0
        self._knob_armed = False
        self._knob_engaged = False
        self._knob_accum_deg = 0.0
        self._knob_prev_bar = None
        self._knob_prev_axis = None
        self.vol_dial_visual = None

    def _release_thumb_hold(self):
        if self._thumb_holding:
            self.actions.left_up()
            self._thumb_holding = False
        self._thumb_open_frames = 0
        self._thumb_armed = False
        self._thumb_close_frames = 0
        self._thumb_release_frames = 0

    def _release_right_hold(self):
        if self._solo_mid_holding:
            self.actions.right_up()
            self._solo_mid_holding = False
        self._solo_mid_frames = 0

    def _release_aux_holds(self):
        if self._aux_fist_holding:
            self.actions.left_up()
            self._aux_fist_holding = False
        if self._aux_peace_holding:
            self.actions.right_up()
            self._aux_peace_holding = False
        self._aux_fist_frames = 0
        self._aux_peace_frames = 0

    def _reset_transient(self):
        self.actions.release_all_buttons()
        self.swipes.reset()
        self._reset_trackpad()
        self._reset_volume_knob()
        self._release_thumb_hold()
        self._release_right_hold()
        self._release_aux_holds()
        self._ear_enter_frames = 0
        self._ear_prev_tip = None
        self._ear_in_touch = False
        self._ear_min_dist = 999.0
        self._ear_pending_side = None
        self._candidate_pose = None
        self._candidate_frames = 0
        self._locked_pose = None
        self._prev_palm = None
        self._aim_label = None
        self._last_result_id = -1
        self._cx = None
        self._cy = None
        self._mid_tap_pending = False
        self._mid_up_frames = 0
        self._mid_scrolled = False
        self._scroll_prev_y = None
        self._scroll_accum = 0.0
        self._bright_arm_frames = 0
        self._bright_active = False
        self._bright_ema = None

    def _flush_pending_ear_tap(self, now: float):
        """Fires Play/Pause once the double-tap window expires (works even if hand leaves frame)."""
        if self._ear_pending_side is not None and (now - self._ear_pending_time) >= self._ear_double_window:
            self.actions.run_action("media_play_pause")
            self._ear_flash_side = self._ear_pending_side
            self._ear_flash_until = now + 0.55
            self._ear_pending_side = None
            self._ear_cooldown_until = now + 0.35
            self._flash("Play / Pause (Ear Tap)", 0.95)

    def update(
        self,
        mode: str,
        hands_data: list[tuple],
        paused: bool = False,
        result_id: int = 0,
        result_ts: float = 0.0,
        ears=None,
    ):
        now = time.perf_counter()
        if mode != self._last_mode:
            self._reset_transient()
            self._last_mode = mode

        if mode == "MEDIA" and not paused:
            self._flush_pending_ear_tap(now)

        if paused or not hands_data or mode not in ("NAV", "MEDIA", "CURSOR"):
            self.actions.release_all_buttons()
            self._release_thumb_hold()
            self._release_right_hold()
            self._release_aux_holds()
            self._scroll_prev_y = None
            self._mid_tap_pending = False
            self._bright_active = False
            self._bright_arm_frames = 0
            self._reset_volume_knob()
            self._ear_enter_frames = 0
            self._ear_in_touch = False
            self._ear_prev_tip = None
            if paused or mode != "MEDIA":
                self._ear_pending_side = None
            self._reset_trackpad()
            if paused:
                self.swipes.reset()
            return (self._status_text if now < self._status_until else ""), None

        if mode == "CURSOR":
            self.vol_dial_visual = None
            return self._update_cursor_mode(hands_data, now, result_id, result_ts)

        # NAV & MEDIA modes
        self.actions.release_all_buttons()
        self.actions.pause_cursor()
        self.snapper.update_query(False, 0, 0)

        is_new_detection = result_id != self._last_result_id
        if is_new_detection:
            self._last_result_id = result_id

        mode_map = self.bindings.get(mode, {})
        gauge = None

        # --- MEDIA Mode Controls: Depth-Checked Ear 1x/2x Tap + Palm-Sized Volume Slider ---
        if mode == "MEDIA":
            near_ear = self._handle_ear_tap(hands_data, ears, now, is_new_detection)
            if near_ear or self._ear_pending_side is not None:
                self._reset_volume_knob()
                self.swipes.reset()
                self._suppress_static_until = now + 0.45
                if self._ear_pending_side is not None and now >= self._status_until:
                    action_hint = "Next" if self._ear_pending_side == "RIGHT" else "Prev"
                    return f"EAR TAP 1/2 (Tap {self._ear_pending_side} again -> {action_hint})", None
                return (self._status_text if now < self._status_until else ""), None

            primary = hands_data[0]
            gauge = self._handle_volume_knob(primary[0], primary[2], now, is_new_detection)
            if self._knob_engaged and gauge is not None:
                self.swipes.reset()
                return f"VOL SLIDER: {gauge[1]}% (Rotate CW + / CCW -)", gauge
            elif self._knob_armed:
                self.swipes.reset()
                return "ROUND SLIDER LOCKED - Rotate CW (+) / CCW (-)", ("VOL", int(round(self._vol_level * 100)))
        else:
            self.vol_dial_visual = None

        # --- Swipes & Static Poses (NAV & idle MEDIA) ---
        primary = hands_data[0]
        landmarks, _, fingers = primary

        swipe = self.swipes.update(landmarks, fingers)
        if swipe and swipe in mode_map:
            entry = mode_map[swipe]
            self.actions.run_action(entry["action"])
            self._suppress_static_until = now + 0.50
            self._flash(f"{entry['label']} ({swipe})")
            return self._status_text, gauge

        self._update_static_poses(landmarks, fingers, mode_map, now, block_peace=False)
        status = self._status_text if now < self._status_until else ""
        return status, gauge

    def _handle_ear_tap(self, hands_data: list[tuple], ears, now: float, is_new_detection: bool) -> bool:
        """
        Depth-filtered & pose-filtered ear tap detector:
        - Rejects hands held ahead of the face (hand palm size vs face ear span).
        - Requires a tapping finger pose (index up, ring & pinky curled) and low fly-by speed.
        - Supports micro-bounce re-arming so double-tapping Left (Prev) / Right (Next) is effortless.
        """
        if ears is None:
            self._ear_enter_frames = 0
            self._ear_in_touch = False
            self._ear_prev_tip = None
            return False

        aspect = 4.0 / 3.0
        ear_span = math.hypot((ears[1][0] - ears[0][0]) * aspect, ears[1][1] - ears[0][1])
        if ear_span < 0.08:
            return False

        hit_radius = max(0.055, min(0.115, ear_span * 0.25))
        bounce_pullback = max(0.020, hit_radius * 0.28)

        best = None  # (dist, side, tx, ty)
        for landmarks, _, fingers in hands_data:
            # 1. Pose check: deliberate tapping finger (index up, ring & pinky curled)
            if not (fingers[1] == 1 and fingers[3] == 0 and fingers[4] == 0):
                continue

            # 2. Depth check: hand at ear plane has palm_2d / ear_span ~0.50-0.75; ahead of face is >0.85
            depth_ratio = palm_scale_2d(landmarks, aspect) / ear_span
            if depth_ratio > 0.84:
                continue

            tx, ty = landmarks[8].x, landmarks[8].y
            for side_name, (ex, ey) in (("LEFT", ears[0]), ("RIGHT", ears[1])):
                d = math.hypot((tx - ex) * aspect, ty - ey)
                if best is None or d < best[0]:
                    best = (d, side_name, tx, ty)

        if best is None:
            self._ear_enter_frames = 0
            self._ear_in_touch = False
            self._ear_prev_tip = None
            return False

        dist, side, tx, ty = best

        # Compute fingertip frame-to-frame speed to reject fast fly-bys across the face
        tip_step = 0.0
        if is_new_detection:
            if self._ear_prev_tip is not None:
                tip_step = math.hypot((tx - self._ear_prev_tip[0]) * aspect, ty - self._ear_prev_tip[1])
            self._ear_prev_tip = (tx, ty)

        # Already counted a touch -> wait for either leaving circle OR tiny ~2 cm pull-back bounce
        if self._ear_in_touch:
            self._ear_min_dist = min(self._ear_min_dist, dist)
            pulled_back = (dist > hit_radius * 1.05) or ((dist - self._ear_min_dist) >= bounce_pullback)
            if pulled_back:
                self._ear_in_touch = False
                self._ear_enter_frames = 0
            return dist <= hit_radius * 1.35

        # Inside ear circle and ready for a new tap
        if dist <= hit_radius:
            if now >= self._ear_cooldown_until:
                waiting_for_second = (
                    self._ear_pending_side == side
                    and (now - self._ear_pending_time) < self._ear_double_window
                )
                # Tap 2 fires fast (1 steady/inward detection); Tap 1 requires 2 slow detections (anti-fly-by)
                needed_frames = 1 if waiting_for_second else 2
                max_step = 0.085 if waiting_for_second else 0.042

                if is_new_detection:
                    if tip_step <= max_step:
                        self._ear_enter_frames += 1
                    else:
                        self._ear_enter_frames = 0

                if self._ear_enter_frames >= needed_frames:
                    self._ear_in_touch = True
                    self._ear_min_dist = dist
                    self._ear_enter_frames = 0

                    if waiting_for_second:
                        if side == "RIGHT":
                            self.actions.run_action("media_next")
                            self._flash("Next Track (2x Right Ear)", 1.0)
                        else:
                            self.actions.run_action("media_previous")
                            self._flash("Prev Track (2x Left Ear)", 1.0)
                        self._ear_flash_side = side
                        self._ear_flash_until = now + 0.65
                        self._ear_pending_side = None
                        self._ear_cooldown_until = now + 0.60
                    else:
                        self._ear_pending_side = side
                        self._ear_pending_time = now
                        next_label = "Next" if side == "RIGHT" else "Prev"
                        self._flash(f"Tap 1/2 - Tap {side} again -> {next_label}", self._ear_double_window)
            return True

        self._ear_enter_frames = 0
        return False

    def _handle_volume_knob(self, landmarks, fingers: list[int], now: float, is_new_detection: bool):
        """
        Palm-sized round rotary slider: grip an invisible palm-sized circle (or pinch 5 fingers)
        and rotate clockwise (+vol) / counter-clockwise (-vol).
        """
        gripped = is_volume_dial_grip(landmarks, fingers, relaxed=self._knob_armed)

        if not gripped:
            if self._knob_engaged:
                self._suppress_fist_until = now + 0.75
                self._suppress_static_until = now + 0.55
                self._flash(f"Volume Set: {int(round(self._vol_level * 100))}%", 0.7)
            self._reset_volume_knob()
            return None

        self._suppress_fist_until = now + 0.75
        self._suppress_static_until = now + 0.50

        cx, cy, radius_norm, bar_ang, bar_w, axis_ang, axis_w = volume_dial_pose(landmarks)

        if not self._knob_armed:
            if is_new_detection:
                self._knob_arm_frames += 1
            if self._knob_arm_frames >= 2:
                self._knob_armed = True
                self._knob_accum_deg = 0.0
                self._vol_level = self.actions.get_volume()
                self._knob_prev_bar = bar_ang
                self._knob_prev_axis = axis_ang
                pct = int(round(self._vol_level * 100))
                self.vol_dial_visual = (cx, cy, radius_norm, pct, False)
            return None

        if is_new_detection and self._knob_prev_bar is not None and self._knob_prev_axis is not None:
            d_bar = _wrap_deg(bar_ang - self._knob_prev_bar)
            d_axis = _wrap_deg(axis_ang - self._knob_prev_axis)
            # Length-weighted average of knuckle bar & wrist axis -> rock-solid rotation at any angle
            delta = (bar_w * d_bar + axis_w * d_axis) / (bar_w + axis_w + 1e-6)
            self._knob_prev_bar = bar_ang
            self._knob_prev_axis = axis_ang

            if abs(delta) < 35.0:
                if not self._knob_engaged:
                    self._knob_accum_deg += delta
                    if abs(self._knob_accum_deg) >= 3.5:
                        self._knob_engaged = True
                        self._vol_level = max(0.0, min(1.0, self._vol_level + self._knob_accum_deg * 0.0135))
                        self.actions.set_volume(self._vol_level)
                elif abs(delta) > 0.35:
                    # ~1.35% per degree -> smooth 60 deg wrist turn sweeps ~80% volume
                    self._vol_level = max(0.0, min(1.0, self._vol_level + delta * 0.0135))
                    self.actions.set_volume(self._vol_level)

        pct = int(round(self._vol_level * 100))
        self.vol_dial_visual = (cx, cy, radius_norm, pct, self._knob_engaged)
        return ("VOL", pct) if self._knob_engaged else None

    def _update_static_poses(self, landmarks, fingers, mode_map, now: float, block_peace: bool):
        cx, cy = palm_center(landmarks)
        moving_fast = False
        if self._prev_palm is not None:
            moving_fast = math.hypot(cx - self._prev_palm[0], cy - self._prev_palm[1]) > 0.015
        self._prev_palm = (cx, cy)

        if now < self._suppress_static_until or moving_fast:
            self._candidate_pose = None
            self._candidate_frames = 0
            return

        pose = detect_static_pose(landmarks, fingers)
        if pose == "FIST" and now < self._suppress_fist_until:
            pose = None
        if block_peace and pose == "PEACE":
            pose = None

        if pose is None:
            self._candidate_pose = None
            self._candidate_frames = 0
            self._locked_pose = None
        elif pose != self._locked_pose:
            if pose == self._candidate_pose:
                self._candidate_frames += 1
            else:
                self._candidate_pose = pose
                self._candidate_frames = 1

            if self._candidate_frames >= self._confirm_frames:
                self._locked_pose = pose
                if pose in mode_map:
                    entry = mode_map[pose]
                    self.actions.run_action(entry["action"])
                    self._flash(f"{entry['label']} ({pose})")

    def _pick_cursor_hands(self, hands_data: list[tuple]):
        if len(hands_data) == 1:
            self._aim_label = hands_data[0][1]
            return hands_data[0], None

        if self._aim_label is not None:
            aim = next((h for h in hands_data if h[1] == self._aim_label), None)
            if aim is not None:
                aux = next((h for h in hands_data if h[1] != self._aim_label), None)
                return aim, aux

        pointing = next((h for h in hands_data if h[2][1] == 1 and h[2][2:] == [0, 0, 0]), None)
        aim = pointing if pointing is not None else hands_data[0]
        self._aim_label = aim[1]
        aux = next((h for h in hands_data if h is not aim), None)
        return aim, aux

    def _sync_cursor_if_needed(self):
        if self._cx is None:
            self._cx, self._cy = self.actions.sync_cursor()
            return
        moved, _, _ = self.actions.physical_mouse_moved()
        if moved:
            self._cx, self._cy = self.actions.sync_cursor()

    def _step_predictive_cursor(
        self,
        landmarks,
        now: float,
        result_ts: float,
        allow_snap: bool,
        frozen: bool,
    ) -> str:
        self._sync_cursor_if_needed()
        raw_ax, raw_ay = palm_center(landmarks)
        kx, ky, kvx, kvy = self._kalman.update(raw_ax, raw_ay, result_ts)
        snap_hint = ""

        if self._prev_kf_pos is not None and self._prev_res_ts is not None:
            dt = max(0.010, min(0.08, result_ts - self._prev_res_ts))
            ux = (kx - self._prev_kf_pos[0]) * (4.0 / 3.0)
            uy = ky - self._prev_kf_pos[1]
            dist = math.hypot(ux, uy)

            if dist < 0.22 and now >= self._cursor_freeze_until and not frozen:
                deadzone = 0.0011
                move_x = 0.0
                move_y = 0.0
                speed = 0.0
                pred_vx = 0.0
                pred_vy = 0.0

                if dist > deadzone:
                    eff = dist - deadzone
                    speed = eff / dt
                    t = min(speed / 0.58, 1.0)
                    gain = 2400.0 + 9600.0 * (t ** 1.5)
                    step = min(eff * gain, 260.0)
                    move_x = (ux / dist) * step
                    move_y = (uy / dist) * step
                    self._cx = max(0.0, min(self.actions.screen_w - 1.0, self._cx + move_x))
                    self._cy = max(0.0, min(self.actions.screen_h - 1.0, self._cy + move_y))

                    pred_vx = kvx * (4.0 / 3.0) * gain * 0.65
                    pred_vy = kvy * gain * 0.65

                self._recent_speed = 0.55 * speed + 0.45 * self._recent_speed

                want_snap = allow_snap and self._recent_speed < 0.055
                self.snapper.update_query(want_snap, self._cx, self._cy)
                if want_snap:
                    target = self.snapper.get_target()
                    if target is not None:
                        tx, ty, t_label, rect = target
                        if _dist_to_rect(self._cx, self._cy, rect) <= 12.0:
                            pushing_away = (move_x * (tx - self._cx) + move_y * (ty - self._cy)) < -0.5
                            if not pushing_away:
                                self._cx += (tx - self._cx) * 0.18
                                self._cy += (ty - self._cy) * 0.18
                                pred_vx = pred_vy = 0.0
                                snap_hint = f"SNAP: {t_label}"

                self.actions.set_cursor_target(self._cx, self._cy, pred_vx, pred_vy)
            elif frozen:
                self.actions.set_cursor_target(self._cx, self._cy, 0.0, 0.0)

        self._prev_kf_pos = (kx, ky)
        self._prev_res_ts = result_ts
        return snap_hint

    def _update_cursor_mode(self, hands_data: list[tuple], now: float, result_id: int, result_ts: float):
        aim_hand, aux_hand = self._pick_cursor_hands(hands_data)
        landmarks, aim_lbl, fingers = aim_hand
        is_new_detection = result_id != self._last_result_id
        if is_new_detection:
            self._last_result_id = result_id
        hint = ""

        # --- 1. Brightness: Rotate palm a bit + Pinch Index & Thumb + Drag Up/Down ---
        pinch_ti = pinch_ratio(landmarks, 4, 8)
        rotated = is_palm_rotated(landmarks)

        if self._bright_active:
            if pinch_ti < 0.44:
                self._reset_trackpad()
                self._release_thumb_hold()
                self._release_right_hold()
                self._mid_tap_pending = False
                self._suppress_static_until = now + 0.50
                cur_y = 0.5 * (landmarks[4].y + landmarks[8].y)
                delta_pct = (self._bright_start_y - cur_y) * 280.0
                target_pct = max(5.0, min(100.0, self._bright_start_pct + delta_pct))
                self._bright_ema = (
                    target_pct if self._bright_ema is None else (0.35 * target_pct + 0.65 * self._bright_ema)
                )
                pct = self.actions.set_brightness(self._bright_ema / 100.0)
                return f"BRIGHTNESS: {pct}% (Drag Up/Down)", ("BRIGHT", pct)
            else:
                self._bright_active = False
                self._bright_arm_frames = 0
                self._bright_ema = None
                self._click_cooldown_until = now + 0.40
                self._suppress_static_until = now + 0.50
                self._flash(f"Brightness Locked ({self.actions.get_brightness()}%)", 0.7)
        elif rotated and pinch_ti < 0.34 and not self._thumb_holding and not self._solo_mid_holding:
            self._reset_trackpad()
            if is_new_detection:
                self._bright_arm_frames += 1
            if self._bright_arm_frames >= 3:
                self._bright_active = True
                self._bright_start_y = 0.5 * (landmarks[4].y + landmarks[8].y)
                self._bright_start_pct = float(self.actions.get_brightness())
                self._bright_ema = self._bright_start_pct
                pct = int(round(self._bright_start_pct))
                return f"BRIGHTNESS: {pct}% (Drag Up/Down)", ("BRIGHT", pct)
            return "Hold Pinch -> Brightness...", None
        else:
            self._bright_arm_frames = 0

        # --- 2. Smooth Scrolling (Peace up/down) OR Quick Right-Click Tap (Middle up & down) ---
        mid_up_pose = fingers[1] == 1 and fingers[2] == 1 and fingers[3] == 0 and fingers[4] == 0
        if mid_up_pose:
            self._reset_trackpad()
            self._release_thumb_hold()
            self._release_right_hold()
            self._suppress_static_until = now + 0.45

            cur_mid_y = 0.5 * (landmarks[8].y + landmarks[12].y)
            if not self._mid_tap_pending and self._scroll_prev_y is None:
                came_from_aim = (now - self._last_pointer_seen) < 0.35
                self._mid_tap_pending = came_from_aim
                self._mid_tap_start = now
                self._mid_up_frames = 0
                self._mid_start_y = cur_mid_y
                self._mid_scrolled = not came_from_aim
                self._scroll_prev_y = cur_mid_y
                self._scroll_accum = 0.0

            if is_new_detection:
                self._mid_up_frames += 1

                if not self._mid_scrolled and self._mid_start_y is not None:
                    if abs(cur_mid_y - self._mid_start_y) > 0.015:
                        self._mid_scrolled = True

                if self._mid_scrolled and self._scroll_prev_y is not None:
                    delta = self._scroll_prev_y - cur_mid_y
                    self._scroll_accum += delta * 42.0
                    steps = int(self._scroll_accum)
                    if steps != 0:
                        self.actions.scroll(steps)
                        self._scroll_accum -= steps
                        self._flash("SCROLLING UP" if steps > 0 else "SCROLLING DOWN", 0.35)
                self._scroll_prev_y = cur_mid_y

            label = "SCROLLING (Move Up/Down)" if self._mid_scrolled else "Move Up/Down: Scroll | Drop Middle: R-Click"
            return (self._status_text if now < self._status_until else label), None

        # --- 3. Hold Right Click & Drag: Solo Middle Finger [0, 0, 1, 0, 0] ---
        if fingers == [0, 0, 1, 0, 0]:
            self._release_thumb_hold()
            self._mid_tap_pending = False
            self._scroll_prev_y = None
            self._suppress_static_until = now + 0.45

            if is_new_detection:
                if not self._solo_mid_holding and now >= self._click_cooldown_until:
                    self._solo_mid_frames += 1
                    if self._solo_mid_frames >= 3:
                        self.actions.right_down()
                        self._solo_mid_holding = True
                        self._cursor_freeze_until = now + 0.08
                if self._solo_mid_holding and result_ts > 0.0:
                    self._step_predictive_cursor(landmarks, now, result_ts, allow_snap=False, frozen=False)

            label = "HOLDING R-CLICK (Move to Drag, Drop Pose to Release)" if self._solo_mid_holding else "Arming R-Click Hold..."
            return label, None
        elif self._solo_mid_holding:
            self._release_right_hold()
            self._click_cooldown_until = now + 0.30
            self._flash("Right Click Released", 0.55)
        else:
            self._solo_mid_frames = 0

        # --- 4. Pointer Aim (Kalman Fast Trackpad) + Thumb Left Click / Hold-Drag ---
        min_pinch = 0.30 if self._thumb_holding else 0.38
        pointer_posture = fingers[1] == 1 and fingers[2:] == [0, 0, 0] and pinch_ti > min_pinch
        if pointer_posture:
            self._suppress_static_until = now + 0.45

            if self._mid_tap_pending:
                elapsed = now - self._mid_tap_start
                if (
                    self._mid_up_frames >= 2
                    and not self._mid_scrolled
                    and elapsed <= 0.55
                    and now >= self._click_cooldown_until
                ):
                    self.actions.right_click()
                    self._click_cooldown_until = now + 0.35
                    self._cursor_freeze_until = now + 0.12
                    self._flash("Right Click (Middle Tap)", 0.55)
                self._mid_tap_pending = False
                self._mid_up_frames = 0
                self._mid_scrolled = False
            self._scroll_prev_y = None
            self._scroll_accum = 0.0
            self._last_pointer_seen = now

            gap = thumb_index_side_gap(landmarks)
            entering_click = False

            if is_new_detection:
                if self._thumb_holding:
                    if gap > 0.49 or (fingers[0] == 1 and gap > 0.46):
                        self._thumb_release_frames += 1
                        if self._thumb_release_frames >= 2:
                            self.actions.left_up()
                            self._thumb_holding = False
                            self._thumb_armed = False
                            self._thumb_open_frames = 0
                            self._thumb_close_frames = 0
                            self._thumb_release_frames = 0
                            self._click_cooldown_until = now + 0.28
                            self._flash("Left Click / Drop", 0.50)
                    else:
                        self._thumb_release_frames = 0
                else:
                    if fingers[0] == 1 and gap > 0.52:
                        self._thumb_open_frames += 1
                        self._thumb_close_frames = 0
                        if self._thumb_open_frames >= 2:
                            self._thumb_armed = True
                    elif self._thumb_armed:
                        if gap < 0.44:
                            entering_click = True
                        if (gap < 0.40) or (fingers[0] == 0 and gap < 0.44):
                            self._thumb_close_frames += 1
                            if self._thumb_close_frames >= 2 and now >= self._click_cooldown_until:
                                self.actions.left_down()
                                self._thumb_holding = True
                                self._thumb_close_frames = 0
                                self._thumb_release_frames = 0
                                self._cursor_freeze_until = now + 0.08
                        else:
                            self._thumb_close_frames = 0
                    else:
                        self._thumb_open_frames = 0
                        self._thumb_close_frames = 0

            if is_new_detection and result_ts > 0.0:
                dragging = self._thumb_holding or self._aux_fist_holding or self._aux_peace_holding
                snap_hint = self._step_predictive_cursor(
                    landmarks, now, result_ts, allow_snap=not dragging, frozen=entering_click
                )
                if snap_hint:
                    hint = snap_hint

            if self._thumb_holding or self._aux_fist_holding:
                hint = "HOLDING L-CLICK (Move to Drag, Lift Thumb/Open Fist to Release)"
            elif self._aux_peace_holding:
                hint = "HOLDING R-CLICK (2nd Hand - Open Hand to Release)"
            elif not hint:
                if self._thumb_armed:
                    hint = f"AIM ({aim_lbl}) | L-READY (Press Thumb = Click/Drag) | Peace = Scroll"
                else:
                    hint = f"AIM ({aim_lbl}) | Extend Thumb to Arm L-Click | Peace = Scroll"
        else:
            self._reset_trackpad()
            self._release_thumb_hold()
            self._mid_tap_pending = False
            self._mid_up_frames = 0
            self._scroll_prev_y = None

        # --- 5. Two-Hand Hold/Click Pad ---
        if aux_hand is not None:
            _, _, aux_f = aux_hand
            if aux_f == [0, 0, 0, 0, 0]:
                if not self._aux_fist_holding and now >= self._click_cooldown_until:
                    if is_new_detection:
                        self._aux_fist_frames += 1
                    if self._aux_fist_frames >= 2:
                        self.actions.left_down()
                        self._aux_fist_holding = True
                        self._cursor_freeze_until = now + 0.08
            else:
                if self._aux_fist_holding:
                    self.actions.left_up()
                    self._aux_fist_holding = False
                    self._click_cooldown_until = now + 0.25
                    self._flash("L-Click Released (2nd Hand)", 0.50)
                self._aux_fist_frames = 0

            if aux_f == [0, 1, 1, 0, 0]:
                if not self._aux_peace_holding and now >= self._click_cooldown_until:
                    if is_new_detection:
                        self._aux_peace_frames += 1
                    if self._aux_peace_frames >= 3:
                        self.actions.right_down()
                        self._aux_peace_holding = True
                        self._cursor_freeze_until = now + 0.08
            else:
                if self._aux_peace_holding:
                    self.actions.right_up()
                    self._aux_peace_holding = False
                    self._click_cooldown_until = now + 0.25
                    self._flash("R-Click Released (2nd Hand)", 0.50)
                self._aux_peace_frames = 0
        else:
            self._release_aux_holds()

        # --- 6. Static shortcuts in CURSOR mode ---
        if not pointer_posture and not self._solo_mid_holding:
            mode_map = self.bindings.get("CURSOR", {})
            self._update_static_poses(landmarks, fingers, mode_map, now, block_peace=True)

        status = self._status_text if now < self._status_until else hint
        return status, None

    def close(self):
        self.snapper.stop()
        self.actions.close()