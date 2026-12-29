import threading
import cv2


class ThreadedCamera:
    def __init__(self, src: int = 0, width: int = 640, height: int = 480, fps: int = 60):
        self.cap = cv2.VideoCapture(src, cv2.CAP_DSHOW)
        if not self.cap.isOpened():
            self.cap = cv2.VideoCapture(src)

        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self._lock = threading.Lock()
        self._new_frame = threading.Event()
        self._frame = None
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _reader(self):
        while self._running:
            ok, frame = self.cap.read()
            if ok:
                frame = cv2.flip(frame, 1)
                with self._lock:
                    self._frame = frame
                    self._new_frame.set()

    def read(self, timeout: float = 0.05):
        if not self._new_frame.wait(timeout):
            return False, None
        with self._lock:
            self._new_frame.clear()
            if self._frame is None:
                return False, None
            return True, self._frame.copy()

    def stop(self):
        self._running = False
        self._thread.join(timeout=1.0)
        self.cap.release()