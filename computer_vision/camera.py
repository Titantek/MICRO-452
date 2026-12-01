"""Camera access: open a webcam and grab BGR frames, or load test images from disk."""

import os
import threading
import time

import cv2


class Camera:
    """Thin wrapper around cv2.VideoCapture.

    Usage:
        with Camera(index=0) as camera:
            frame = camera.read()
            age = time.monotonic() - camera.frame_time    # how old the frame is (s)

    latest_only=True (live cameras): a background thread reads the camera all the time and
    keeps only the newest frame. Otherwise OpenCV queues old frames whenever the program is
    slower than the camera, and read() can return images that are a second old.
    """

    def __init__(self, index=0, width=1920, height=1080, backend=None, warmup_frames=5,
                 latest_only=True):
        """
        index         : camera index (0 = default webcam) or a video file path.
        width, height : requested resolution (the camera may pick the closest one it supports).
        backend       : cv2.CAP_* backend (e.g. cv2.CAP_DSHOW or cv2.CAP_MSMF on Windows).
                        None = OpenCV's default. If the given backend fails, the default is tried.
        warmup_frames : frames discarded after opening, while exposure / white balance settle.
        """
        self.index = index
        self.width = width
        self.height = height
        self.backend = cv2.CAP_ANY if backend is None else backend
        self.warmup_frames = warmup_frames
        self.latest_only = latest_only and not isinstance(index, (str, os.PathLike))
        self.capture = None
        self.frame_time = None          # time.monotonic() when the last returned frame arrived
        self._frame = None
        self._frame_id = self._read_id = 0
        self._thread = None
        self._new_frame = threading.Condition()

    def open(self):
        if self.is_open:
            return self
        backends = [self.backend] if self.backend == cv2.CAP_ANY else [self.backend, cv2.CAP_ANY]
        for backend in backends:
            self.capture = cv2.VideoCapture(self.index, backend)
            if self.capture.isOpened():
                break
            self.capture.release()
            self.capture = None
        if self.capture is None:
            raise RuntimeError(f"Could not open camera {self.index!r} (is it connected / used by another app?)")
        # MJPG: most USB webcams only give ~5 fps at 1080p in the default (raw YUY2) format.
        self.capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        # Keep at most one old frame in the driver buffer -> lower latency (ignored if unsupported).
        self.capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if self.width:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if self.height:
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self.capture.set(cv2.CAP_PROP_FPS, 30)
        for _ in range(self.warmup_frames):
            self.capture.read()
        if self.latest_only:
            self._thread = threading.Thread(target=self._grab_loop, daemon=True)
            self._thread.start()
        return self

    def _grab_loop(self):
        capture = self.capture
        while self._thread is not None and capture is self.capture:
            ok, frame = capture.read()
            with self._new_frame:
                if ok and frame is not None:
                    self._frame, self._time = frame, time.monotonic()
                    self._frame_id += 1
                else:
                    self._frame_id = -1        # tells read() the camera failed
                self._new_frame.notify_all()
            if not ok:
                return

    @property
    def is_open(self):
        return self.capture is not None and self.capture.isOpened()

    @property
    def resolution(self):
        """Actual (width, height) delivered by the camera."""
        if not self.is_open:
            return None
        return (int(self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)),
                int(self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)))

    def read(self):
        """Return the next BGR frame. Opens the camera on first use."""
        if not self.is_open:
            self.open()
        if self.latest_only:
            with self._new_frame:   # wait for a frame we have not returned yet (newest one)
                self._new_frame.wait_for(lambda: self._frame_id != self._read_id, timeout=2.0)
                if self._frame_id <= 0 or self._frame_id == self._read_id:
                    raise RuntimeError("Could not read a frame from the camera")
                self._read_id, self.frame_time = self._frame_id, self._time
                return self._frame
        ok, frame = self.capture.read()
        if not ok or frame is None:
            raise RuntimeError("Could not read a frame from the camera")
        self.frame_time = time.monotonic()
        return frame

    def release(self):
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def __enter__(self):
        return self.open()

    def __exit__(self, *exc):
        self.release()

    def __del__(self):
        self.release()


def load_image(path):
    """Load a BGR image from disk, raising a clear error instead of returning None."""
    image = cv2.imread(os.fspath(path))
    if image is None:
        raise FileNotFoundError(f"Could not load image {path!r}")
    return image
