import ctypes
import math
import threading
import time
from pynput.keyboard import Controller as KeyController, Key
from pynput.mouse import Controller as MouseController, Button

try:
    ctypes.windll.user32.SetProcessDPIAware()
except Exception:
    pass

SPECIAL_KEYS = {
    "ctrl": Key.ctrl_l,
    "shift": Key.shift,
    "alt": Key.alt_l,
    "win": Key.cmd,
    "tab": Key.tab,
    "up": Key.up,
    "down": Key.down,
    "left": Key.left,
    "right": Key.right,
    "space": Key.space,
    "enter": Key.enter,
    "backspace": Key.backspace,
    "esc": Key.esc,
    "media_play_pause": Key.media_play_pause,
    "media_next": Key.media_next,
    "media_previous": Key.media_previous,
    "media_volume_mute": Key.media_volume_mute,
}


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class SmoothCursorMover:
    """120 Hz predictive cursor engine bridging 30 FPS webcam updates cleanly."""

    def __init__(self, screen_w: int, screen_h: int):
        self.screen_w = screen_w
        self.screen_h = screen_h
        self._lock = threading.Lock()
        self._active = False
        self._cur_x = screen_w / 2.0
        self._cur_y = screen_h / 2.0
        self._target_x = self._cur_x
        self._target_y = self._cur_y
        self._vx = 0.0
        self._vy = 0.0
        self._last_update_t = 0.0
        self._last_sent = (-1, -1)
        self._running = True

        try:
            ctypes.windll.winmm.timeBeginPeriod(1)
            self._timer_boosted = True
        except Exception:
            self._timer_boosted = False

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    @staticmethod
    def _get_os_pos() -> tuple[int, int]:
        pt = _POINT()
        ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def sync_from_os(self) -> tuple[float, float]:
        rx, ry = self._get_os_pos()
        with self._lock:
            self._cur_x = self._target_x = float(rx)
            self._cur_y = self._target_y = float(ry)
            self._vx = 0.0
            self._vy = 0.0
            self._last_sent = (rx, ry)
        return float(rx), float(ry)

    def set_target(self, tx: float, ty: float, vx: float = 0.0, vy: float = 0.0):
        tx = max(0.0, min(self.screen_w - 1.0, tx))
        ty = max(0.0, min(self.screen_h - 1.0, ty))
        with self._lock:
            self._target_x = tx
            self._target_y = ty
            self._vx = vx
            self._vy = vy
            self._last_update_t = time.perf_counter()
            self._active = True

    def pause(self):
        with self._lock:
            self._active = False
            self._vx = 0.0
            self._vy = 0.0

    def physical_mouse_moved(self) -> tuple[bool, int, int]:
        rx, ry = self._get_os_pos()
        with self._lock:
            lx, ly = self._last_sent
        if lx < 0:
            return True, rx, ry
        return math.hypot(rx - lx, ry - ly) > 16.0, rx, ry

    def _loop(self):
        while self._running:
            now = time.perf_counter()
            with self._lock:
                active = self._active
                if active:
                    lead = min(max(now - self._last_update_t, 0.0), 0.018)
                    pred_x = max(0.0, min(self.screen_w - 1.0, self._target_x + self._vx * lead))
                    pred_y = max(0.0, min(self.screen_h - 1.0, self._target_y + self._vy * lead))

                    dx = pred_x - self._cur_x
                    dy = pred_y - self._cur_y
                    dist = math.hypot(dx, dy)
                    if dist >= 0.35:
                        alpha = 0.48 if dist > 4.0 else 0.62
                        self._cur_x += dx * alpha
                        self._cur_y += dy * alpha
                        ix = int(round(self._cur_x))
                        iy = int(round(self._cur_y))
                        if (ix, iy) != self._last_sent:
                            self._last_sent = (ix, iy)
                            send_pos = (ix, iy)
                        else:
                            send_pos = None
                    else:
                        send_pos = None
                else:
                    send_pos = None

            if send_pos is not None:
                ctypes.windll.user32.SetCursorPos(send_pos[0], send_pos[1])

            time.sleep(0.008 if active else 0.025)

    def stop(self):
        self._running = False
        self._thread.join(timeout=0.5)
        if self._timer_boosted:
            try:
                ctypes.windll.winmm.timeEndPeriod(1)
            except Exception:
                pass


class AudioController:
    """
    Asynchronous Windows Core Audio worker thread.
    Prevents COM/pycaw calls from ever lagging the webcam/tracking loop.
    """

    def __init__(self):
        self._lock = threading.Lock()
        self._current_level = 0.5
        self._target_level = None
        self._last_applied_pct = -1
        self._mute_pending = False
        self._available = False
        self._running = True
        self._event = threading.Event()

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass

        endpoint = None
        try:
            from pycaw.pycaw import AudioUtilities

            device = AudioUtilities.GetSpeakers()
            if hasattr(device, "EndpointVolume"):
                endpoint = device.EndpointVolume
            else:
                from comtypes import CLSCTX_ALL
                from pycaw.pycaw import IAudioEndpointVolume

                interface = device.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                endpoint = interface.QueryInterface(IAudioEndpointVolume)

            cur = float(endpoint.GetMasterVolumeLevelScalar())
            with self._lock:
                self._current_level = cur
                self._last_applied_pct = int(round(cur * 100))
                self._available = True
        except Exception as exc:
            print(f"[AudioController] pycaw unavailable ({exc}); using media key fallback.")
            return

        last_poll = time.perf_counter()
        while self._running:
            self._event.wait(timeout=0.25)
            self._event.clear()

            with self._lock:
                target = self._target_level
                do_mute = self._mute_pending
                self._mute_pending = False

            if do_mute:
                try:
                    muted = bool(endpoint.GetMute())
                    endpoint.SetMute(int(not muted), None)
                except Exception:
                    pass

            if target is not None:
                pct = int(round(target * 100))
                if pct != self._last_applied_pct:
                    try:
                        endpoint.SetMasterVolumeLevelScalar(target, None)
                        self._last_applied_pct = pct
                    except Exception:
                        pass
                time.sleep(0.014)  # Smooth ~70 Hz updates with zero main-loop lag
            else:
                # Periodically sync if user adjusted volume via keyboard keys
                now = time.perf_counter()
                if (now - last_poll) > 0.6:
                    try:
                        cur = float(endpoint.GetMasterVolumeLevelScalar())
                        with self._lock:
                            if self._target_level is None:
                                self._current_level = cur
                                self._last_applied_pct = int(round(cur * 100))
                    except Exception:
                        pass
                    last_poll = now

    def get_volume(self) -> float:
        with self._lock:
            return float(self._current_level)

    def set_volume(self, level_0_to_1: float) -> int:
        clamped = max(0.0, min(1.0, float(level_0_to_1)))
        with self._lock:
            self._current_level = clamped
            self._target_level = clamped
        self._event.set()
        return int(round(clamped * 100))

    def finish_volume_drag(self):
        with self._lock:
            self._target_level = None

    def toggle_mute(self, keyboard: KeyController):
        with self._lock:
            avail = self._available
            if avail:
                self._mute_pending = True
        if avail:
            self._event.set()
        else:
            keyboard.tap(Key.media_volume_mute)

    def stop(self):
        self._running = False
        self._event.set()


class BrightnessWorker:
    """Applies laptop screen brightness on a background thread so webcam FPS never stalls."""

    def __init__(self):
        self._target = None
        self._last_applied = 60
        self._running = True
        self._event = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        try:
            import comtypes
            comtypes.CoInitialize()
        except Exception:
            pass

        try:
            import screen_brightness_control as sbc
            cur = sbc.get_brightness(display=0)
            if isinstance(cur, list) and cur:
                self._last_applied = int(cur[0])
            elif isinstance(cur, (int, float)):
                self._last_applied = int(cur)
        except Exception:
            return

        while self._running:
            self._event.wait(timeout=0.2)
            self._event.clear()
            target = self._target
            if target is not None and target != self._last_applied:
                try:
                    sbc.set_brightness(target)
                    self._last_applied = target
                except Exception:
                    pass
                time.sleep(0.04)

    def get_brightness(self) -> int:
        return int(self._target if self._target is not None else self._last_applied)

    def set_brightness(self, level_0_to_1: float) -> int:
        percent = max(5, min(100, int(round(level_0_to_1 * 100))))
        self._target = percent
        self._event.set()
        return percent

    def stop(self):
        self._running = False
        self._event.set()


class SystemActions:
    def __init__(self):
        self.keyboard = KeyController()
        self.mouse = MouseController()
        self.audio = AudioController()
        self.brightness = BrightnessWorker()
        self.screen_w = ctypes.windll.user32.GetSystemMetrics(0)
        self.screen_h = ctypes.windll.user32.GetSystemMetrics(1)
        self.cursor_mover = SmoothCursorMover(self.screen_w, self.screen_h)
        self._left_held = False
        self._right_held = False

    def run_action(self, action_str: str):
        if action_str == "audio_mute_toggle":
            self.audio.toggle_mute(self.keyboard)
            return

        parts = [p.strip().lower() for p in action_str.split("+") if p.strip()]
        keys = [SPECIAL_KEYS.get(p, p) for p in parts]
        if not keys:
            return

        modifiers, main_key = keys[:-1], keys[-1]
        for mod in modifiers:
            self.keyboard.press(mod)
        self.keyboard.tap(main_key)
        for mod in reversed(modifiers):
            self.keyboard.release(mod)

    def sync_cursor(self) -> tuple[float, float]:
        return self.cursor_mover.sync_from_os()

    def set_cursor_target(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0):
        self.cursor_mover.set_target(x, y, vx, vy)

    def pause_cursor(self):
        self.cursor_mover.pause()

    def physical_mouse_moved(self) -> tuple[bool, int, int]:
        return self.cursor_mover.physical_mouse_moved()

    def left_down(self):
        if not self._left_held:
            self.mouse.press(Button.left)
            self._left_held = True

    def left_up(self):
        if self._left_held:
            self.mouse.release(Button.left)
            self._left_held = False

    def right_down(self):
        if not self._right_held:
            self.mouse.press(Button.right)
            self._right_held = True

    def right_up(self):
        if self._right_held:
            self.mouse.release(Button.right)
            self._right_held = False

    def release_all_buttons(self):
        self.left_up()
        self.right_up()

    def left_click(self):
        self.left_up()
        self.mouse.click(Button.left, 1)

    def right_click(self):
        self.right_up()
        self.mouse.click(Button.right, 1)

    def scroll(self, dy: int):
        if dy != 0:
            self.mouse.scroll(0, dy)

    def get_volume(self) -> float:
        return self.audio.get_volume()

    def set_volume(self, level_0_to_1: float) -> int:
        return self.audio.set_volume(level_0_to_1)

    def finish_volume_drag(self):
        self.audio.finish_volume_drag()

    def get_brightness(self) -> int:
        return self.brightness.get_brightness()

    def set_brightness(self, level_0_to_1: float) -> int:
        return self.brightness.set_brightness(level_0_to_1)

    def close(self):
        self.release_all_buttons()
        self.cursor_mover.stop()
        self.audio.stop()
        self.brightness.stop()