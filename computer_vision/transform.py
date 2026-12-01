"""ArUco detection and camera image -> top-view playground transform.

Playground coordinate system (pixels of the top view):
    (0, 0)                      = top-left corner of ArUco 0
    (width, height)             = bottom-right corner of ArUco 2
    x to the right, y downwards.
"""

import cv2
import numpy as np

ARUCO_DICTIONARY = cv2.aruco.DICT_6X6_250
CORNER_IDS = (0, 1, 2, 3)        # top-left, top-right, bottom-right, bottom-left
DEFAULT_SIZE = (1188, 840)      # (width, height) of the top view in pixels
# Real playground size in mm: 4 x 4 A4 sheets minus 1 cm (same as global_navigation.NavigationConfig).
PLAYGROUND_MM = (1178, 830)


def _detector_parameters(threshold_constant):
    if hasattr(cv2.aruco, "DetectorParameters"):
        parameters = cv2.aruco.DetectorParameters()
    else:  # OpenCV < 4.7
        parameters = cv2.aruco.DetectorParameters_create()
    parameters.adaptiveThreshConstant = threshold_constant
    parameters.adaptiveThreshWinSizeMax = 53
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return parameters


def _detect_once(channel, dictionary, parameters):
    if hasattr(cv2.aruco, "ArucoDetector"):
        quads, ids, _ = cv2.aruco.ArucoDetector(dictionary, parameters).detectMarkers(channel)
    else:
        quads, ids, _ = cv2.aruco.detectMarkers(channel, dictionary, parameters=parameters)
    if ids is None or len(ids) == 0:
        return {}
    return {int(i): q.reshape(4, 2).astype(np.float32) for q, i in zip(quads, ids.ravel())}


def detect_markers(image, marker_ids=None, roi=None):
    """Return {marker_id: (4, 2) float32 corners} in camera-image pixels.

    Corners are in ArUco order: the marker's own top-left, top-right, bottom-right,
    bottom-left. The corner markers sit on the paper edge with no white margin,
    so a single detector pass misses some of them; several preprocessed versions
    of the image are tried (closing / median remove the thin paper-edge shadow,
    the red channel makes the beige carpet bright) and the detections are merged.

    marker_ids : iterable of IDs to look for. None = keep every marker found
                 (all passes are run). With IDs, stops as soon as all are found.
    roi        : (x0, y0, x1, y1) camera-pixel window to search in (much faster for
                 tracking one marker); returned corners are still full-image pixels.
    """
    offset = np.zeros(2, np.float32)
    if roi is not None:
        height, width = image.shape[:2]
        x0, y0 = max(int(roi[0]), 0), max(int(roi[1]), 0)
        x1, y1 = min(int(roi[2]), width), min(int(roi[3]), height)
        if x1 - x0 < 20 or y1 - y0 < 20:
            return {}
        image, offset = image[y0:y1, x0:x1], np.array([x0, y0], np.float32)
    wanted = None if marker_ids is None else set(marker_ids)
    dictionary = cv2.aruco.getPredefinedDictionary(ARUCO_DICTIONARY)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    red = image[:, :, 2] if image.ndim == 3 else image
    kernel = np.ones((5, 5), np.uint8)
    passes = [
        lambda: (gray, 7),
        lambda: (cv2.morphologyEx(gray, cv2.MORPH_CLOSE, kernel), 15),
        lambda: (cv2.morphologyEx(red, cv2.MORPH_CLOSE, kernel), 15),
        lambda: (cv2.medianBlur(gray, 5), 15),
        lambda: (red, 15),
    ]

    found = {}
    for make_pass in passes:
        channel, threshold_constant = make_pass()
        for marker_id, quad in _detect_once(channel, dictionary, _detector_parameters(threshold_constant)).items():
            if (wanted is None or marker_id in wanted) and marker_id not in found:
                found[marker_id] = quad + offset
        if wanted is not None and wanted <= found.keys():
            break
    return found


def _source_corners(markers):
    """Outer corners of the four corner markers in camera pixels, (4, 2) float32,
    ordered top-left, top-right, bottom-right, bottom-left (in the image).
    Raises ValueError if a corner marker is missing.
    """
    missing = [i for i in CORNER_IDS if i not in markers]
    if missing:
        raise ValueError(f"Corner markers not detected: {missing} (found {sorted(markers)})")
    quads = [markers[i] for i in CORNER_IDS]
    field_center = np.mean([q.mean(axis=0) for q in quads], axis=0)
    outer = np.array([q[np.argmax(np.linalg.norm(q - field_center, axis=1))] for q in quads],
                     dtype=np.float32)
    # Order by position in the image: top-left, top-right, bottom-right, bottom-left.
    sums = outer.sum(axis=1)
    diffs = outer[:, 1] - outer[:, 0]
    return np.array([outer[np.argmin(sums)], outer[np.argmin(diffs)],
                     outer[np.argmax(sums)], outer[np.argmax(diffs)]], dtype=np.float32)


def _transform_from_corners(source, size, margin):
    width, height = int(size[0]), int(size[1])
    if width <= 2 * margin or height <= 2 * margin:
        raise ValueError("Output size must be larger than twice the margin")
    m = int(margin)
    destination = np.array([[m, m], [width - m, m], [width - m, height - m], [m, height - m]],
                           dtype=np.float32)
    return cv2.getPerspectiveTransform(np.asarray(source, dtype=np.float32), destination)


def compute_transform(markers, size=DEFAULT_SIZE, margin=0):
    """Perspective transform (3x3) from camera pixels to playground pixels.

    markers : output of detect_markers(); must contain the four CORNER_IDS.
    The outer corner of each corner marker (farthest from the field centre)
    is mapped to a corner of the top view, so all four markers are fully visible.
    Raises ValueError if a corner marker is missing.
    """
    return _transform_from_corners(_source_corners(markers), size, margin)


class TransformStabilizer:
    """Removes frame-to-frame jitter of the playground transform in a video.

    The four source corners (camera pixels) are smoothed with an exponential
    moving average: corners = (1 - alpha) * corners + alpha * new_corners.
    - If a corner moves by more than `jump_threshold` pixels (camera really moved),
      the new corners are taken directly instead of being smoothed.
    - If a corner marker is hidden, the last smoothed corners are reused.

    Usage:
        stabilizer = TransformStabilizer()
        while ...:
            frame = analyse_frame(image, stabilizer=stabilizer)
    """

    def __init__(self, alpha=0.2, jump_threshold=20.0, size=DEFAULT_SIZE, margin=0):
        if not 0 < alpha <= 1:
            raise ValueError("alpha must be in (0, 1]")
        self.alpha = float(alpha)
        self.jump_threshold = float(jump_threshold)
        self.size = size
        self.margin = margin
        self.corners = None

    def reset(self):
        self.corners = None

    def update(self, markers):
        """Feed the markers of a new frame, return the stabilized transform.
        Raises ValueError only if no corners have ever been seen.
        """
        try:
            new = _source_corners(markers)
        except ValueError:
            if self.corners is None:
                raise
        else:
            if (self.corners is None
                    or np.max(np.linalg.norm(new - self.corners, axis=1)) > self.jump_threshold):
                self.corners = new
            else:
                self.corners = (1 - self.alpha) * self.corners + self.alpha * new
        return _transform_from_corners(self.corners, self.size, self.margin)


def camera_position(transform, image_shape):
    """Where the camera is, from the playground transform alone (no calibration needed).

    Returns (nadir, height): `nadir` = (x, y) of the point on the floor right below the
    camera and `height` = camera height, both in top-view pixels (can be outside the image).
    None if it cannot be estimated (e.g. camera looking exactly straight down).

    The floor -> image homography is G = K [r1 r2 t] with K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]
    (square pixels, principal point at the image centre). r1 ⟂ r2 and |r1| = |r2| give f,
    then the camera centre is C = -R^T t. Assumes square top-view pixels (true for DEFAULT_SIZE).
    """
    height_px, width_px = image_shape[:2]
    cx, cy = width_px / 2, height_px / 2
    G = np.linalg.inv(transform)
    G = G / G[2, 2]
    Gc = G.copy()
    Gc[0] -= cx * G[2]
    Gc[1] -= cy * G[2]
    (a1, a2, _), (b1, b2, _), (c1, c2, _) = Gc

    estimates = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for f2 in (-(a1 * a2 + b1 * b2) / (c1 * c2),
                   (a1 ** 2 + b1 ** 2 - a2 ** 2 - b2 ** 2) / (c2 ** 2 - c1 ** 2)):
            if np.isfinite(f2) and f2 > 0:
                estimates.append(np.sqrt(f2))
    # Both estimates must exist and agree, else the view is too close to straight-down
    # (or the image is cropped / off-centre) and the result is not reliable.
    if len(estimates) < 2 or abs(estimates[0] - estimates[1]) > 0.2 * max(estimates):
        return None
    f = float(np.mean(estimates))

    K = np.array([[f, 0, cx], [0, f, cy], [0, 0, 1]])
    A = np.linalg.inv(K) @ G
    scale = 2 / (np.linalg.norm(A[:, 0]) + np.linalg.norm(A[:, 1]))
    r1, r2, t = A[:, 0] * scale, A[:, 1] * scale, A[:, 2] * scale
    if t[2] < 0:                      # the floor must be in front of the camera
        r1, r2, t = -r1, -r2, -t
    R = np.column_stack((r1, r2, np.cross(r1, r2)))
    centre = -R.T @ t
    if not np.isfinite(centre).all() or abs(centre[2]) < 1e-6:
        return None
    return centre[:2].astype(float), float(abs(centre[2]))


def correct_height(points, camera, height):
    """Top-view position of points that are `height` above the floor -> floor position below them.

    The transform assumes everything lies on the floor, so a raised point appears pushed away
    from the camera nadir by a factor H / (H - h). camera = camera_position(...) (None = no change).
    `height` in top-view pixels.
    """
    points = np.asarray(points, dtype=float)
    if camera is None or height <= 0:
        return points
    nadir, camera_height = camera
    if camera_height <= height:
        return points
    return nadir + (points - nadir) * (camera_height - height) / camera_height


def find_playground_transform(image, size=DEFAULT_SIZE, margin=0):
    """Detect the corner markers in `image` and return the playground transform."""
    return compute_transform(detect_markers(image, CORNER_IDS), size, margin)


def warp_playground(image, transform, size=DEFAULT_SIZE):
    """Black-and-white top view of the playground, `size` = (width, height).

    The image is converted to grayscale before warping. The result is returned
    as a 3-channel BGR image (all channels equal) so callers can still draw
    coloured overlays and use BGR conversions on it.
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_top_view = cv2.warpPerspective(image, transform, (int(size[0]), int(size[1])))
    return cv2.cvtColor(gray_top_view, cv2.COLOR_GRAY2BGR)


def to_playground(points, transform):
    """Map camera-image points (N, 2) to playground coordinates (N, 2)."""
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, transform).reshape(-1, 2)


def playground_rectangle(markers, transform):
    """(start, end) of the playground: top-left of ArUco 0 and bottom-right of ArUco 2."""
    if 0 not in markers or 2 not in markers:
        raise ValueError(f"ArUco 0 and 2 must be detected (found {sorted(markers)})")
    corners_0 = to_playground(markers[0], transform)
    corners_2 = to_playground(markers[2], transform)
    start = corners_0[np.argmin(corners_0.sum(axis=1))]
    end = corners_2[np.argmax(corners_2.sum(axis=1))]
    return tuple(int(round(v)) for v in start), tuple(int(round(v)) for v in end)
