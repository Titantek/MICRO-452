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
    """Return the ArUco detector parameters.
    Args:
        threshold_constant (float): the adaptive threshold constant.
    Returns:
        cv2.aruco.DetectorParameters: the detector parameters.
    """
    if hasattr(cv2.aruco, "DetectorParameters"):
        parameters = cv2.aruco.DetectorParameters()
    else:  # OpenCV < 4.7
        parameters = cv2.aruco.DetectorParameters_create()
    parameters.adaptiveThreshConstant = threshold_constant
    parameters.adaptiveThreshWinSizeMax = 53
    parameters.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return parameters


def _detect_once(channel, dictionary, parameters):
    """Detect ArUco markers in a single channel image, return {id: (4, 2) float32 corners}.
    The corners are in ArUco order: the marker's own top-left, top-right, bottom-right, bottom-left.
    Args:
        channel (numpy.ndarray): the single-channel image to detect markers in.
        dictionary (cv2.aruco.Dictionary): the ArUco dictionary to use.
        parameters (cv2.aruco.DetectorParameters): the detector parameters.
    Returns:
        dict: a dictionary mapping marker IDs to their corners.
    """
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

    Args:
        image (numpy.ndarray): the camera image (BGR or grayscale).
        marker_ids (list or set): optional list of marker IDs to detect (None = all).
        roi (tuple): optional region of interest (x0, y0, x1, y1) in camera-image pixels; only markers inside this rectangle are returned.
    Returns:
        dict: a dictionary mapping marker IDs to their corners.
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
    Args:
        markers (dict): a dictionary mapping marker IDs to their corners.
    Returns:
        numpy.ndarray: the outer corners of the four corner markers in camera pixels.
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
    """Perspective transform (3x3) from camera pixels to top-view pixels.
    The outer corner of each corner marker (farthest from the field centre) is mapped to a corner of the top view, so all four markers are fully visible.
    Args:
        source (numpy.ndarray): the outer corners of the four corner markers in camera pixels.
        size (tuple): the (width, height) of the top view in pixels.
        margin (float): the number of pixels to leave as a margin around the playground.
    Returns:
        numpy.ndarray: the perspective transform (3x3) from camera pixels to top-view pixels.
    """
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

    Args:
        markers (dict): a dictionary mapping marker IDs to their corners.
        size (tuple): the (width, height) of the top view in pixels.
        margin (float): the number of pixels to leave as a margin around the playground.
    Returns:
        numpy.ndarray: the perspective transform (3x3) from camera pixels to top-view pixels.
    """
    return _transform_from_corners(_source_corners(markers), size, margin)


def make_stabilizer(alpha=0.2, jump_threshold=20.0, size=DEFAULT_SIZE, margin=0):
    """Removes frame-to-frame jitter of the playground transform in a video.

    The four source corners (camera pixels) are smoothed with an exponential
    moving average: corners = (1 - alpha) * corners + alpha * new_corners.
    - If a corner moves by more than `jump_threshold` pixels (camera really moved),
      the new corners are taken directly instead of being smoothed.
    - If a corner marker is hidden, the last smoothed corners are reused.

    Returns the stabilizer dict. Usage:
        stabilizer = make_stabilizer()
        while ...:
            frame = analyse_frame(image, stabilizer=stabilizer)

    Args:
        alpha (float): smoothing factor for the exponential moving average (0 < alpha <= 1).
        jump_threshold (float): maximum allowed corner jump in pixels before corners are reset.
        size (tuple): the (width, height) of the top view in pixels.
        margin (float): the number of pixels to leave as a margin around the playground.
    Returns:
        dict: the stabilizer state, to be passed to update_stabilizer() for eachs frame.
    """
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")
    return {"alpha": float(alpha), "jump_threshold": float(jump_threshold),
            "size": size, "margin": margin, "corners": None}


# def reset_stabilizer(stabilizer):
#     """Forget the last corners seen, so the next frame will reset the smoothing."""
#     stabilizer["corners"] = None


def update_stabilizer(stabilizer, markers):
    """Feed the markers of a new frame, return the stabilized transform.
    Raises ValueError only if no corners have ever been seen.

    Args:
        stabilizer (dict): the stabilizer state, as returned by make_stabilizer().
        markers (dict): a dictionary mapping marker IDs to their corners.
    Returns:
        numpy.ndarray: the perspective transform (3x3) from camera pixels to top-view pixels.
    """
    corners = stabilizer["corners"]
    try:
        new = _source_corners(markers)
    except ValueError:
        if corners is None:
            raise
    else:
        if corners is None or np.max(np.linalg.norm(new - corners, axis=1)) > stabilizer["jump_threshold"]:
            stabilizer["corners"] = new
        else:
            stabilizer["corners"] = (1 - stabilizer["alpha"]) * corners + stabilizer["alpha"] * new
    return _transform_from_corners(stabilizer["corners"], stabilizer["size"], stabilizer["margin"])


def camera_position(transform, image_shape):
    """Where the camera is, from the playground transform alone (no calibration needed).

    Returns (nadir, height): `nadir` = (x, y) of the point on the floor right below the
    camera and `height` = camera height, both in top-view pixels (can be outside the image).
    None if it cannot be estimated (e.g. camera looking exactly straight down).

    The floor -> image homography is G = K [r1 r2 t] with K = [[f, 0, cx], [0, f, cy], [0, 0, 1]]
    (square pixels, principal point at the image centre). r1 ⟂ r2 and |r1| = |r2| give f,
    then the camera centre is C = -R^T t. Assumes square top-view pixels (true for DEFAULT_SIZE).

    Args:
        transform (numpy.ndarray): the perspective transform (3x3) from camera pixels to top-view pixels.
        image_shape (tuple): the shape of the camera image (height, width, channels).
    Returns:
        tuple: (nadir, height) where `nadir` is the (x, y) of the point on the floor right below the camera and `height` is the camera height, both in top-view pixels. Returns None if it cannot be estimated.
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


def combine_camera_positions(estimates):
    """Median of several camera_position() results (None entries are skipped), or None.
    One estimate is noisy (it depends on a focal length found from 4 points); the median of
    a few seconds of frames is stable enough to be used as a fixed value.
    
    Args:
        estimates (list): a list of camera position estimates, each of which is a tuple (nadir, height) or None.

    Returns:
        tuple: the combined camera position (nadir, height) or None if no valid estimates are available.
    """
    valid = [e for e in estimates if e is not None]
    if not valid:
        return None
    nadirs = np.array([nadir for nadir, _ in valid], dtype=float)
    heights = np.array([height for _, height in valid], dtype=float)
    return np.median(nadirs, axis=0), float(np.median(heights))


def camera_below_image_centre(transform, image_shape, height):
    """Fallback camera position when it cannot be estimated (camera looking almost straight
    down): nadir = top-view point at the image centre, `height` measured by hand (top-view px).
    Args:
        transform (numpy.ndarray): the perspective transform (3x3) from camera pixels to top-view pixels.
        image_shape (tuple): the shape of the camera image (height, width, channels).
        height (float): the camera height, measured by hand (top-view pixels).

    Returns:
        tuple: the fallback camera position (nadir, height) or None if it cannot be determined.
    """
    centre = np.array([[image_shape[1] / 2, image_shape[0] / 2]], dtype=np.float32)
    return to_playground(centre, transform)[0].astype(float), float(height)


# def correct_height(points, camera, height):
#     """Top-view position of points that are `height` above the floor -> floor position below them.

#     The transform assumes everything lies on the floor, so a raised point appears pushed away
#     from the camera nadir by a factor H / (H - h). camera = camera_position(...) (None = no change).
#     `height` in top-view pixels.

#     Args:
#         points (array-like): the top-view positions of the points to correct.
#         camera (tuple): the camera position (nadir, height) as returned by camera_position().
#         height (float): the height of the points above the floor, in top-view pixels.
#     Returns:
#         numpy.ndarray: the corrected top-view positions of the points on the floor.
#     """
#     points = np.asarray(points, dtype=float)
#     if camera is None or height <= 0:
#         return points
#     nadir, camera_height = camera
#     if camera_height <= height:
#         return points
#     return nadir + (points - nadir) * (camera_height - height) / camera_height


# def find_playground_transform(image, size=DEFAULT_SIZE, margin=0):
#     """Detect the corner markers in `image` and return the playground transform.
    
#     Args:
#         image (numpy.ndarray): the camera image.
#         size (tuple): the desired size of the playground (width, height).
#         margin (int): the margin to add around the playground.

#     Returns:
#         numpy.ndarray: the perspective transform (3x3) from camera pixels to top-view pixels.
#     """
#     return compute_transform(detect_markers(image, CORNER_IDS), size, margin)


def warp_playground(image, transform, size=DEFAULT_SIZE):
    """Black-and-white top view of the playground, `size` = (width, height).

    The image is converted to grayscale before warping. The result is returned
    as a 3-channel BGR image (all channels equal) so callers can still draw
    coloured overlays and use BGR conversions on it.

    Args:
        image (numpy.ndarray): the camera image.
        transform (numpy.ndarray): the perspective transform (3x3) from camera pixels to top-view pixels.
        size (tuple): the desired size of the playground (width, height).
    Returns:
        numpy.ndarray: the warped top-view image in BGR format.
    """
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray_top_view = cv2.warpPerspective(image, transform, (int(size[0]), int(size[1])))
    return cv2.cvtColor(gray_top_view, cv2.COLOR_GRAY2BGR)


def to_playground(points, transform):
    """Map camera-image points (N, 2) to playground coordinates (N, 2).
    
    Args:
        points (array-like): the camera-image points to map.
        transform (numpy.ndarray): the perspective transform (3x3) from camera pixels to top-view pixels.
    Returns:
        numpy.ndarray: the corrected top-view positions of the points on the floor.
    """
    points = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(points, transform).reshape(-1, 2)


def playground_rectangle(markers, transform):
    """(start, end) of the playground: top-left of ArUco 0 and bottom-right of ArUco 2.
    
    Args:
        markers (dict): the detected ArUco markers.
        transform (numpy.ndarray): the perspective transform (3x3) from camera pixels to top-view pixels.
    Returns:
        tuple: the top-left and bottom-right coordinates of the playground.
    """
    if 0 not in markers or 2 not in markers:
        raise ValueError(f"ArUco 0 and 2 must be detected (found {sorted(markers)})")
    corners_0 = to_playground(markers[0], transform)
    corners_2 = to_playground(markers[2], transform)
    start = corners_0[np.argmin(corners_0.sum(axis=1))]
    end = corners_2[np.argmax(corners_2.sum(axis=1))]
    return tuple(int(round(v)) for v in start), tuple(int(round(v)) for v in end)


# ------------------------------------------------------------------
# Display: camera image turned so that ArUco 0 is at the top left
# ------------------------------------------------------------------

# Where each corner marker should be, seen from the middle of the playground (x right, y down).
_CORNER_DIRECTIONS = {0: (-1, -1), 1: (1, -1), 2: (1, 1), 3: (-1, 1)}


def _rotate_vectors(vectors, k):
    """Directions turned by k quarter turns clockwise (as on screen, y down).
    Args:
        vectors (array-like): the input vectors to rotate.
        k (int): the number of quarter turns to rotate by.
    Returns:
        numpy.ndarray: the rotated vectors.
    """
    dx, dy = np.asarray(vectors, dtype=float).T
    return np.stack([(dx, dy), (-dy, dx), (-dx, -dy), (dy, -dx)][k % 4], axis=-1)


def upright_rotation(markers, image_shape=None):
    """Number of quarter turns clockwise (0-3) that puts ArUco 0 at the top left of the camera image
    (and 1 top right, 2 bottom right, 3 bottom left), from the detected corner markers.

    Needs 2 corner markers, or 1 with `image_shape` (its direction from the image centre).
    Returns None if that is not enough: keep the previous rotation then.

    Args:
        markers (dict): a dictionary mapping marker IDs to their corners.
        image_shape (tuple): the shape of the camera image (height, width, channels).
    Returns:
        int: the number of quarter turns clockwise (0-3) that puts ArUco 0 at the top left of the camera image, or None if it cannot be determined.
    """
    centres = {i: np.asarray(markers[i], dtype=float).reshape(-1, 2).mean(axis=0)
               for i in _CORNER_DIRECTIONS if i in markers}
    if len(centres) >= 2:
        middle = np.mean(list(centres.values()), axis=0)
    elif len(centres) == 1 and image_shape is not None:
        middle = np.array([image_shape[1] / 2, image_shape[0] / 2])
    else:
        return None
    ids = list(centres)
    offsets = np.array([centres[i] - middle for i in ids])
    expected = np.array([_CORNER_DIRECTIONS[i] for i in ids], dtype=float)
    scores = [np.sum(_rotate_vectors(offsets, k) * expected) for k in range(4)]
    return int(np.argmax(scores))


def rotate_image(image, k):
    """Image turned by k quarter turns clockwise.
    Args:
        image (numpy.ndarray): the input image to rotate.
        k (int): the number of quarter turns to rotate by.
    Returns:
        numpy.ndarray: the rotated image.
    """
    k = (k or 0) % 4
    if k == 0:
        return image
    return cv2.rotate(image, (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)[k - 1])


def rotate_points(points, k, image_shape):
    """Pixel points of an image of `image_shape` -> same points in rotate_image(image, k).
    Args:
        points (array-like): the input points to rotate.
        k (int): the number of quarter turns to rotate by.
        image_shape (tuple): the shape of the image (height, width, channels).
    Returns:
        numpy.ndarray: the rotated points.
    """
    k = (k or 0) % 4
    points = np.asarray(points, dtype=float)
    x, y = points[..., 0], points[..., 1]
    height, width = image_shape[:2]
    turned = [(x, y), (height - 1 - y, x), (width - 1 - x, height - 1 - y), (y, width - 1 - x)][k]
    return np.stack(turned, axis=-1)


def upright_image(image, markers, k=None):
    """(image, markers, k) turned so that ArUco 0 is at the top left. k = rotation to use
    (None = from these markers, 0 if they are not enough).
    Args:
        image (numpy.ndarray): the input image to rotate.
        markers (dict): a dictionary mapping marker IDs to their corners.
        k (int): the number of quarter turns to rotate by, or None to determine from markers.
    Returns:
        tuple: a tuple containing the rotated image, the rotated markers, and the rotation used.
    """
    if k is None:
        k = upright_rotation(markers, image.shape) or 0
    turned = {i: rotate_points(q, k, image.shape).astype(np.float32) for i, q in markers.items()}
    return rotate_image(image, k), turned, k
