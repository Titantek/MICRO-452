"""Camera access: open a webcam and grab BGR frames, or load test images from disk.

A camera is a dict made by open_camera(); pass it to read_frame() / release_camera():

    camera = open_camera(index=0)
    frame = read_frame(camera)
    age = time.monotonic() - camera["frame_time"]    # how old the frame is (s)
    release_camera(camera)

or, closed automatically:

    with opened_camera(index=0) as camera:
        frame = read_frame(camera)

latest_only=True (live cameras): a background thread reads the camera all the time and
keeps only the newest frame. Otherwise OpenCV queues old frames whenever the program is
slower than the camera, and read_frame() can return images that are a second old.
"""

import contextlib
import os
import threading
import time

import cv2


def _grab_loop(camera, capture):
    """Background thread: keep only the newest frame of `capture` in camera["frame"]."""
    while camera["running"] and capture is camera["capture"]:
        ok, frame = capture.read()
        with camera["new_frame"]:
            if ok and frame is not None:
                camera["frame"], camera["time"] = frame, time.monotonic()
                camera["frame_id"] += 1
            else:
                camera["frame_id"] = -1        # tells read_frame() the camera failed
            camera["new_frame"].notify_all()
        if not ok:
            return


def open_camera(index=0, width=1920, height=1080, backend=None, warmup_frames=5, latest_only=True):
    """Open a camera and return its dict.

    index         : camera index (0 = default webcam) or a video file path.
    width, height : requested resolution (the camera may pick the closest one it supports).
    backend       : cv2.CAP_* backend (e.g. cv2.CAP_DSHOW or cv2.CAP_MSMF on Windows).
                    None = OpenCV's default. If the given backend fails, the default is tried.
    warmup_frames : frames discarded after opening, while exposure / white balance settle.
    """
    backend = cv2.CAP_ANY if backend is None else backend
    capture = None
    for candidate in ([backend] if backend == cv2.CAP_ANY else [backend, cv2.CAP_ANY]):
        capture = cv2.VideoCapture(index, candidate)
        if capture.isOpened():
            break
        capture.release()
        capture = None
    if capture is None:
        raise RuntimeError(f"Could not open camera {index!r} (is it connected / used by another app?)")

    # MJPG: most USB webcams only give ~5 fps at 1080p in the default (raw YUY2) format.
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    # Keep at most one old frame in the driver buffer -> lower latency (ignored if unsupported).
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if width:
        capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    if height:
        capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, 30)
    for _ in range(warmup_frames):
        capture.read()

    camera = {
        "index": index,
        "capture": capture,
        "latest_only": latest_only and not isinstance(index, (str, os.PathLike)),
        "frame_time": None,          # time.monotonic() when the last returned frame arrived
        "frame": None,
        "time": None,
        "frame_id": 0,
        "read_id": 0,
        "running": False,
        "thread": None,
        "new_frame": threading.Condition(),
    }
    if camera["latest_only"]:
        camera["running"] = True
        camera["thread"] = threading.Thread(target=_grab_loop, args=(camera, capture), daemon=True)
        camera["thread"].start()
    return camera


def camera_is_open(camera):
    return camera["capture"] is not None and camera["capture"].isOpened()


def camera_resolution(camera):
    """Actual (width, height) delivered by the camera, or None if it is closed."""
    if not camera_is_open(camera):
        return None
    capture = camera["capture"]
    return int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))


def read_frame(camera):
    """Return the next BGR frame (the newest one with latest_only)."""
    if not camera_is_open(camera):
        raise RuntimeError("The camera is closed")
    if camera["latest_only"]:
        condition = camera["new_frame"]
        with condition:   # wait for a frame we have not returned yet (newest one)
            condition.wait_for(lambda: camera["frame_id"] != camera["read_id"], timeout=2.0)
            if camera["frame_id"] <= 0 or camera["frame_id"] == camera["read_id"]:
                raise RuntimeError("Could not read a frame from the camera")
            camera["read_id"], camera["frame_time"] = camera["frame_id"], camera["time"]
            return camera["frame"]
    ok, frame = camera["capture"].read()
    if not ok or frame is None:
        raise RuntimeError("Could not read a frame from the camera")
    camera["frame_time"] = time.monotonic()
    return frame


def release_camera(camera):
    camera["running"] = False
    thread, camera["thread"] = camera["thread"], None
    if thread is not None and thread is not threading.current_thread():
        thread.join(timeout=1.0)
    if camera["capture"] is not None:
        camera["capture"].release()
        camera["capture"] = None


@contextlib.contextmanager
def opened_camera(*args, **kwargs):
    """`with opened_camera(index=1) as camera:` -> the camera is released at the end."""
    camera = open_camera(*args, **kwargs)
    try:
        yield camera
    finally:
        release_camera(camera)


def load_image(path):
    """Load a BGR image from disk, raising a clear error instead of returning None."""
    image = cv2.imread(os.fspath(path))
    if image is None:
        raise FileNotFoundError(f"Could not load image {path!r}")
    return image
