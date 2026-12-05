"""Camera selection and a countdown to put every ArUco marker in the frame."""

import time

import cv2
import numpy as np

from computer_vision import (ALL_MARKER_IDS, CORNER_IDS, DEFAULT_SIZE, PLAYGROUND_MM, camera_below_image_centre,
                             camera_position, combine_camera_positions, compute_transform, detect_markers,
                             mm_to_px, read_frame, upright_image, upright_rotation)

WINDOW = "Camera setup"
GREEN, RED, WHITE, BLACK = (0, 200, 0), (0, 0, 255), (255, 255, 255), (0, 0, 0)


def _fit(image, max_width=1280, max_height=720):
    scale = min(max_width / image.shape[1], max_height / image.shape[0], 1.0)
    if scale == 1.0:
        return image.copy(), 1.0
    return cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA), scale


def _text(image, text, origin, scale=0.8, color=WHITE, thickness=2):
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, BLACK, thickness + 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def list_cameras(max_index=8, backend=None, warmup_frames=5):
    """Probe camera indices 0 .. max_index-1. Returns [(index, frame), ...] of working cameras."""
    backend = cv2.CAP_ANY if backend is None else backend
    cameras = []
    log_level = cv2.getLogLevel() if hasattr(cv2, "getLogLevel") else None
    if log_level is not None:
        cv2.setLogLevel(0)                        # silence "camera index out of range" errors
    try:
        for index in range(max_index):
            capture = cv2.VideoCapture(index, backend)
            try:
                if not capture.isOpened():
                    continue
                ok, frame = False, None
                for _ in range(warmup_frames):    # first frames are often black / badly exposed
                    ok, frame = capture.read()
                if ok and frame is not None:
                    cameras.append((index, frame))
            finally:
                capture.release()
    finally:
        if log_level is not None:
            cv2.setLogLevel(log_level)
    return cameras


def _camera_mosaic(cameras, camera_markers, tile_width=480):
    tiles = []
    for (index, frame), markers in zip(cameras, camera_markers):
        count = len(markers)
        frame = upright_image(frame, markers)[0]          # ArUco 0 at the top left
        tile = cv2.resize(frame, (tile_width, int(frame.shape[0] * tile_width / frame.shape[1])))
        color = GREEN if count == len(ALL_MARKER_IDS) else WHITE
        _text(tile, f"[{index}]  {count}/{len(ALL_MARKER_IDS)} markers", (10, 30), 0.8, color)
        tiles.append(tile)
    height = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, height - t.shape[0], 0, 4, cv2.BORDER_CONSTANT) for t in tiles]
    columns = min(len(tiles), 3)
    while len(tiles) % columns:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]
    mosaic = np.vstack(rows)
    _text(mosaic, "Press the camera number | Enter = most markers | Esc = cancel",
          (10, mosaic.shape[0] - 15), 0.7)
    return mosaic


def choose_camera(cameras):
    """Show a thumbnail of every camera (with its number of detected markers) and let the
    user press its index. Returns the chosen camera index. One camera -> chosen directly."""
    if not cameras:
        raise RuntimeError("No camera found (is it plugged in / used by another program?)")
    camera_markers = [detect_markers(frame, ALL_MARKER_IDS) for _, frame in cameras]
    counts = [len(markers) for markers in camera_markers]
    if len(cameras) == 1:
        print(f"Only one camera found: index {cameras[0][0]}")
        return cameras[0][0]
    indices = [index for index, _ in cameras]
    best = indices[int(np.argmax(counts))]
    cv2.imshow(WINDOW, _fit(_camera_mosaic(cameras, camera_markers), 1600, 900)[0])
    try:
        while True:
            key = cv2.waitKey(50) & 0xFF
            if key in (13, 10):                   # Enter
                return best
            if key == 27:                         # Esc
                raise RuntimeError("Camera selection cancelled")
            if ord("0") <= key <= ord("9") and key - ord("0") in indices:
                return key - ord("0")
            if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("Camera selection window closed")
    finally:
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)


def _draw_alignment(image, markers, required, remaining, streak, stable_frames, rotation=0):
    image, markers, _ = upright_image(image, markers, rotation)   # ArUco 0 at the top left
    preview, scale = _fit(image)
    for marker_id, quad in markers.items():
        points = np.round(quad * scale).astype(np.int32)
        cv2.polylines(preview, [points], True, GREEN, 3)
        _text(preview, str(marker_id), tuple(points.mean(axis=0).astype(int)), 0.9, GREEN)

    missing = [i for i in required if i not in markers]
    if remaining > 0:
        title = f"Get all markers in view: {remaining:4.1f} s"
    elif missing:
        title = f"Time up - missing: {missing}"
    else:
        title = f"All markers seen, hold still ({streak}/{stable_frames})"
    size = min(0.9, preview.shape[1] / 650)       # keep the text inside narrow previews
    _text(preview, title, (15, 40), size)

    x = 15
    for marker_id in required:                    # one chip per marker: green = seen, red = missing
        color = GREEN if marker_id in markers else RED
        cv2.rectangle(preview, (x, 60), (x + 44, 100), color, -1)
        _text(preview, str(marker_id), (x + 12, 92), 0.9)
        x += 54
    _text(preview, "Space = go now | Esc = cancel", (15, preview.shape[0] - 15), 0.7 * size / 0.9)
    return preview


def wait_for_markers(camera, seconds=10.0, required=ALL_MARKER_IDS, stable_frames=3, timeout=None):
    """Live preview with a countdown while the camera / markers are placed.

    When the countdown ends, the frame is returned as soon as every `required` marker has been
    seen on `stable_frames` consecutive frames (Space skips the countdown once they are all seen).
    Returns (image, markers). Raises RuntimeError on Esc / closed window / `timeout` seconds.
    """
    required = tuple(required)
    start = time.monotonic()
    streak = 0
    rotation = 0                                  # display turn putting ArUco 0 top left (kept when unsure)
    cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
    try:
        while True:
            image = read_frame(camera)
            markers = detect_markers(image, required)
            all_seen = all(i in markers for i in required)
            new_rotation = upright_rotation(markers)
            rotation = rotation if new_rotation is None else new_rotation
            streak = streak + 1 if all_seen else 0
            elapsed = time.monotonic() - start
            remaining = max(seconds - elapsed, 0.0)

            cv2.imshow(WINDOW, _draw_alignment(image, markers, required, remaining, streak, stable_frames,
                                               rotation))
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                raise RuntimeError("Marker alignment cancelled")
            if all_seen and (key == ord(" ") or (remaining == 0 and streak >= stable_frames)):
                return image, markers
            if timeout is not None and elapsed > timeout:
                missing = [i for i in required if i not in markers]
                raise RuntimeError(f"Markers still missing after {timeout:.0f} s: {missing}")
    finally:
        cv2.destroyWindow(WINDOW)
        cv2.waitKey(1)


def measure_camera(camera, size=DEFAULT_SIZE, n_frames=30, height_mm=None, nadir_mm=None, verbose=True):
    """Camera position (nadir, height) in top-view pixels, measured ONCE at setup.

    nadir = floor point right below the camera (can be outside the field), height = camera height.
    Values measured by hand are used first; what is missing is estimated from the image on
    `n_frames` frames (median). The estimate assumes an ideal camera (no lens distortion, optical
    centre in the middle of the image), so it can be quite wrong: measure by hand when possible.
    height_mm : camera lens height above the floor (tape measure).
    nadir_mm  : (x, y) of the floor point below the camera, in playground mm from the top-left
                corner of ArUco 0 (x to the right, y down; y > 830 = beyond the bottom edge).
                None = estimated, or the image centre if it cannot be estimated.
    Returns None if the height is unknown (the marker height correction is then off).
    """
    estimates, transform, shape = [], None, None
    for _ in range(n_frames):
        image = read_frame(camera)
        try:
            transform = compute_transform(detect_markers(image, CORNER_IDS), size)
        except ValueError:
            continue
        shape = image.shape
        estimates.append(camera_position(transform, shape))
    estimate = combine_camera_positions(estimates)
    found = sum(e is not None for e in estimates)

    nadir, height, sources = None, None, []
    if nadir_mm is not None:
        nadir = np.asarray(mm_to_px(nadir_mm, size), dtype=float)
        sources.append("nadir: by hand")
    elif estimate is not None:
        nadir = estimate[0]
        sources.append(f"nadir: estimated ({found}/{n_frames} frames)")
    elif transform is not None:
        nadir = camera_below_image_centre(transform, shape, 0)[0]
        sources.append("nadir: image centre")
    if height_mm:
        height = float(mm_to_px(height_mm, size))
        sources.append("height: by hand")
    elif estimate is not None:
        height = estimate[1]
        sources.append(f"height: estimated ({found}/{n_frames} frames)")
    result = None if nadir is None or height is None else (nadir, height)

    if verbose:
        mm = PLAYGROUND_MM[0] / size[0]
        if estimate is not None:
            (ex, ey), eh = estimate
            print(f"Estimate from the image: camera {eh * mm:.0f} mm high, above ({ex * mm:.0f}, {ey * mm:.0f}) mm")
        if result is None:
            print("Camera position unknown: marker height correction OFF "
                  "(set config camera_height_mm to the camera height measured by hand)")
        else:
            (nx, ny), h = result
            print(f"Used: camera {h * mm:.0f} mm high, above ({nx * mm:.0f}, {ny * mm:.0f}) mm "
                  f"[{', '.join(sources)}]")
    return result
