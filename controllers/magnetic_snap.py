import math
import threading
import time

CLICKABLE_TYPES = {
    "ButtonControl",
    "TabItemControl",
    "MenuItemControl",
    "CheckBoxControl",
    "RadioButtonControl",
    "HyperlinkControl",
}

WRAPPER_TYPES = {"TextControl", "ImageControl", "CustomControl"}


def _dist_to_rect(x: float, y: float, left: int, top: int, right: int, bottom: int) -> float:
    dx = max(left - x, 0.0, x - right)
    dy = max(top - y, 0.0, y - bottom)
    return math.hypot(dx, dy)


class MagneticSnapper:
    """
    Asynchronous Windows UI Automation target detector.
    Runs on a background thread so webcam FPS stays completely unaffected.
    """

    def __init__(self, snap_margin_px: float = 14.0):
        self.snap_margin_px = snap_margin_px
        self._lock = threading.Lock()
        self._active = False
        self._cursor = (0, 0)
        self._target = None  # (tx, ty, label, rect_tuple)
        self._running = True

        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def update_query(self, active: bool, x: float, y: float):
        with self._lock:
            self._active = active
            self._cursor = (int(x), int(y))
            if not active:
                self._target = None

    def get_target(self):
        with self._lock:
            return self._target

    def _inspect_point(self, auto, px: int, py: int, cx: int, cy: int):
        try:
            ctrl = auto.ControlFromPoint(px, py)
        except Exception:
            return None
        if ctrl is None:
            return None

        # Step up one level if cursor hit an icon/text inside a clickable button
        if ctrl.ControlTypeName in WRAPPER_TYPES:
            try:
                parent = ctrl.GetParentControl()
                if parent is not None and parent.ControlTypeName in CLICKABLE_TYPES:
                    ctrl = parent
            except Exception:
                pass

        if ctrl.ControlTypeName not in CLICKABLE_TYPES:
            return None

        try:
            if not ctrl.IsEnabled or ctrl.IsOffscreen:
                return None
            rect = ctrl.BoundingRectangle
            w, h = rect.width(), rect.height()
            if w < 8 or h < 8 or w > 220 or h > 72:
                return None

            edge_dist = _dist_to_rect(cx, cy, rect.left, rect.top, rect.right, rect.bottom)
            if edge_dist > self.snap_margin_px:
                return None

            tx, ty = rect.xcenter(), rect.ycenter()
            label = (ctrl.Name or ctrl.ControlTypeName.replace("Control", "")).strip()[:24]
            # Prefer closer targets and smaller buttons (so a Close 'X' beats the wider tab behind it)
            score = edge_dist + 0.04 * max(w, h)
            return (score, tx, ty, label, (rect.left, rect.top, rect.right, rect.bottom))
        except Exception:
            return None

    def _loop(self):
        try:
            import uiautomation as auto
        except Exception:
            return

        with auto.UIAutomationInitializerInThread():
            while self._running:
                with self._lock:
                    active = self._active
                    cx, cy = self._cursor

                if not active:
                    time.sleep(0.05)
                    continue

                probes = [
                    (cx, cy),
                    (cx + 10, cy),
                    (cx - 10, cy),
                    (cx, cy + 10),
                    (cx, cy - 10),
                ]

                best = None
                for px, py in probes:
                    hit = self._inspect_point(auto, px, py, cx, cy)
                    if hit is not None and (best is None or hit[0] < best[0]):
                        best = hit
                        # Early exit if already hovering directly over a small button (e.g., Close 'X')
                        if px == cx and py == cy and hit[0] < 3.0:
                            break

                with self._lock:
                    self._target = None if best is None else (best[1], best[2], best[3], best[4])

                time.sleep(0.04)

    def stop(self):
        self._running = False