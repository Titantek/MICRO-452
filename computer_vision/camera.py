"""Camera access: open a webcam and grab BGR frames, or load test images from disk.

A camera is a dict made by open_camera(); pass it to read_frame() / release_camera():

    camera = open_camera(index=0)
    frame = read_frame(camera)
    release_camera(camera)

or, closed automatically:

    with opened_camera(index=0) as camera:
        frame = read_frame(camera)

Focus / exposure are left at the camera's defaults.
"""

import contextlib
import os

import cv2

from .constants import CAMERA_FPS, CAMERA_HEIGHT, CAMERA_WIDTH, WARMUP_FRAMES


def open_camera(index=0):
    """Open a camera and return its dict.

    Args:
        index (int or str): camera index (0 = default webcam) or a video file path.
    Returns:
        (dict): camera dict with keys: "index" (int or str), "capture" (cv2.VideoCapture).
    """
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open camera {index!r} (is it connected / used by another app?)")

    # MJPG: most USB webcams only give ~5 fps at 1080p in the default (raw YUY2) format.
    capture.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    # Keep at most one old frame in the driver buffer -> lower latency (ignored if unsupported).
    capture.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    capture.set(cv2.CAP_PROP_FPS, CAMERA_FPS)
    for _ in range(WARMUP_FRAMES):
        capture.read()

    return {"index": index, "capture": capture}


def camera_is_open(camera):
    """Return True if the camera is open and ready to read frames.
    Args:
        camera (dict): camera dict returned by open_camera().
    Returns:
        bool: True if the camera is open and ready to read frames, False otherwise.
    """
    return camera["capture"] is not None and camera["capture"].isOpened()


def camera_resolution(camera):
    """Actual (width, height) delivered by the camera, or None if it is closed.
    Args:
        camera (dict): camera dict returned by open_camera().
    Returns:
        tuple: (width, height) if the camera is open, None otherwise.
    """
    if not camera_is_open(camera):
        return None
    capture = camera["capture"]
    return int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))


def read_frame(camera):
    """Return the next BGR frame.
    Args:
        camera (dict): camera dict returned by open_camera().
    Returns:
        numpy.ndarray: the next BGR frame.
    """
    if not camera_is_open(camera):
        raise RuntimeError("The camera is closed")
    ok, frame = camera["capture"].read()
    if not ok or frame is None:
        raise RuntimeError("Could not read a frame from the camera")
    return frame


def release_camera(camera):
    """Release the camera.
    Args:
        camera (dict): camera dict returned by open_camera().
    """
    if camera["capture"] is not None:
        camera["capture"].release()
        camera["capture"] = None


@contextlib.contextmanager
def opened_camera(*args, **kwargs):
    """`with opened_camera(index=1) as camera:` -> the camera is released at the end.
    Args:
        *args, **kwargs: passed to open_camera().
    Yields:
            dict: camera dict returned by open_camera().
    """
    camera = open_camera(*args, **kwargs)
    try:
        yield camera
    finally:
        release_camera(camera)


def load_image(path):
    """Load a BGR image from disk, raising a clear error instead of returning None.
    Args:
        path (str or pathlib.Path): path to the image file.
    Returns:
        numpy.ndarray: the BGR image.
    """
    image = cv2.imread(os.fspath(path))
    if image is None:
        raise FileNotFoundError(f"Could not load image {path!r}")
    return image
