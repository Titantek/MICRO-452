"""Positions on the playground: Thymio / goal pose and black obstacles."""

import cv2
import numpy as np

from .transform import (CORNER_IDS, DEFAULT_SIZE, PLAYGROUND_MM, compute_transform, detect_markers, to_playground,
                        update_stabilizer, warp_playground)

THYMIO_ID = 4
GOAL_ID = 5
# The Thymio position is the centre of its ArUco marker (no height or offset correction).
ALL_MARKER_IDS = (*CORNER_IDS, THYMIO_ID, GOAL_ID)


# An obstacle is a dict:
#     "corners" : (N, 2) int polygon in playground pixels (usually 4 corners)
#     "center"  : (x, y) centroid in playground pixels
#     "area"    : pixels^2
#
# A frame (result of analyse_frame) is a dict:
#     "warped"    : top view (BGR)
#     "transform" : 3x3 camera -> playground
#     "thymio"    : (x, y, theta) or None if not visible
#     "goal"      : (x, y, theta) or None if not visible
#     "obstacles" : list of obstacle dicts
#     "markers"   : raw detections, camera pixels
#     "obstacle_threshold" : gray level used for the obstacles (None = Otsu)
#     "darkest_spot"       : (x, y) of the darkest spot used for the "auto" threshold, else None


def _quad_center(corners):
    """Intersection of the two diagonals of a quad: its true centre, also under perspective
    (the mean of the 4 corners is not)."""
    p0, p1, p2, p3 = np.asarray(corners, dtype=float)
    d1, d2 = p2 - p0, p3 - p1
    denominator = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(denominator) < 1e-9:
        return np.mean([p0, p1, p2, p3], axis=0)
    t = ((p1[0] - p0[0]) * d2[1] - (p1[1] - p0[1]) * d2[0]) / denominator
    return p0 + t * d1


def marker_pose(markers, transform, marker_id, heading_offset=0.0):
    """(x, y, theta) of a detected marker in playground pixels, or None if it is missing.

    x, y  : marker centre. theta: radians in (-pi, pi], from +x towards +y
    (clockwise on screen, because y points down); 0 = marker top edge pointing
    right. heading_offset rotates theta if the robot's front is not the marker's top.
    """
    if marker_id not in markers:
        return None
    corners = to_playground(markers[marker_id], transform)
    forward = (corners[0] + corners[1]) / 2 - (corners[3] + corners[2]) / 2
    theta = np.arctan2(forward[1], forward[0]) + heading_offset
    theta = np.arctan2(np.sin(theta), np.cos(theta))
    x, y = _quad_center(corners)
    return float(x), float(y), float(theta)


def mm_to_px(value_mm, size=DEFAULT_SIZE):
    """Distance in mm -> top-view pixels (works on numbers and arrays)."""
    return np.asarray(value_mm, dtype=float) * size[0] / PLAYGROUND_MM[0]


def get_position(camera_image, transform, marker_id=THYMIO_ID, heading_offset=0.0):
    """Detect one marker in a camera image and return its (x, y, theta), or None."""
    return marker_pose(detect_markers(camera_image, (marker_id,)), transform, marker_id, heading_offset)


def aruco_mask(markers, transform, size=DEFAULT_SIZE, grow=1.35):
    """Top-view mask (255 = ignore) covering every marker in `markers`, scaled by `grow`."""
    width, height = int(size[0]), int(size[1])
    mask = np.zeros((height, width), np.uint8)
    for quad in markers.values():
        projected = to_playground(quad, transform)
        center = projected.mean(axis=0)
        projected = center + (projected - center) * grow
        cv2.fillConvexPoly(mask, np.round(projected).astype(np.int32), 255)
    return mask


def obstacle_gray(warped_image):
    """Blurred grayscale top view, the image the obstacle threshold is applied to."""
    return cv2.GaussianBlur(cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY), (5, 5), 0)


def obstacle_mask(warped_image, ignore_mask=None, threshold=None):
    """Binary mask (255 = obstacle) of the dark pixels of the top view.

    threshold: gray level (0-255); pixels <= threshold are obstacles. None = Otsu's automatic
    threshold. Pixels under `ignore_mask` (ArUco markers) are ignored.
    """
    gray = obstacle_gray(warped_image)
    if threshold is None:
        _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        _, dark = cv2.threshold(gray, float(threshold), 255, cv2.THRESH_BINARY_INV)
    if ignore_mask is not None:
        dark[ignore_mask > 0] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)


def threshold_from_obstacle(obstacle_values, margin=20):
    """Gray threshold from sampled obstacle pixels only: the lightest obstacle pixel (98th
    percentile, so a few bright outliers do not count) plus `margin` gray levels."""
    obstacle_values = np.asarray(obstacle_values, dtype=float).ravel()
    if obstacle_values.size == 0:
        raise ValueError("No obstacle samples")
    return float(min(np.percentile(obstacle_values, 98) + margin, 254))


def darkest_spot(warped_image, ignore_mask=None, radius=15):
    """Centre (x, y) of the darkest disk of `radius` pixels in the top view.

    The gray image is averaged over the disk first, so one dark noise pixel does not count.
    Spots touching `ignore_mask` (ArUco markers, also black) or the image border are skipped.
    """
    gray = obstacle_gray(warped_image).astype(np.float32)
    size = 2 * radius + 1
    disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)).astype(np.float32)
    mean = cv2.filter2D(gray, -1, disk / disk.sum(), borderType=cv2.BORDER_REPLICATE)
    allowed = np.zeros(gray.shape, np.uint8)
    allowed[radius:-radius, radius:-radius] = 255
    if ignore_mask is not None:
        allowed[cv2.dilate(ignore_mask, disk.astype(np.uint8)) > 0] = 0
    if not allowed.any():
        raise ValueError("No place left to look for the darkest spot")
    _, _, (x, y), _ = cv2.minMaxLoc(mean, allowed)
    return int(x), int(y)


def auto_obstacle_threshold(warped_image, ignore_mask=None, radius=15, margin=20):
    """Threshold from the darkness of the darkest spot, taken as an obstacle without asking.

    Returns (threshold, (x, y)): threshold = lightest pixel of the spot + `margin`
    (threshold_from_obstacle). Raise `margin` if lighter obstacles are missed.
    """
    x, y = darkest_spot(warped_image, ignore_mask, radius)
    spot = np.zeros(warped_image.shape[:2], np.uint8)
    cv2.circle(spot, (x, y), radius, 255, -1)
    return threshold_from_obstacle(obstacle_gray(warped_image)[spot > 0], margin), (x, y)


def detect_obstacles(warped_image, ignore_mask=None, min_area=2000, threshold=None):
    """Black obstacles in the top view, sorted top to bottom.

    Dark pixels are found with `threshold` (gray level, see obstacle_mask(); None = Otsu);
    pixels under `ignore_mask` (ArUco markers) are ignored; regions smaller than `min_area`
    are discarded.
    """
    dark = obstacle_mask(warped_image, ignore_mask, threshold)
    obstacles = []
    contours, _ = cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area:
            continue
        hull = cv2.convexHull(contour)
        corners = cv2.approxPolyDP(hull, 0.02 * cv2.arcLength(hull, True), True).reshape(-1, 2)
        moments = cv2.moments(contour)
        center = (moments["m10"] / moments["m00"], moments["m01"] / moments["m00"])
        obstacles.append({"corners": corners, "center": center, "area": area})
    obstacles.sort(key=lambda o: (o["center"][1], o["center"][0]))
    return obstacles


def analyse_frame(camera_image, size=DEFAULT_SIZE, previous_transform=None,
                  heading_offset=0.0, find_obstacles=True, stabilizer=None,
                  marker_ids=ALL_MARKER_IDS, roi=None, obstacle_threshold=None,
                  obstacle_margin=20):
    """Full pipeline on one camera image -> frame dict (see the top of this file).

    Markers are detected once and reused for the transform, the poses and the mask.
    If `stabilizer` (from make_stabilizer()) is given, it provides a smoothed transform
    (for video) and handles hidden corner markers itself; `previous_transform` is then
    ignored. Otherwise, if a corner marker is hidden and `previous_transform` is given,
    that transform is reused instead of failing; else ValueError is raised.
    marker_ids / roi: only look for these markers, in this camera-pixel window (fast tracking;
    with a stabilizer, the corner markers may be left out and their last position is reused).
    obstacle_threshold: gray level for the obstacles; "auto" = from the darkest spot of the top view
    (auto_obstacle_threshold, + obstacle_margin gray levels); None = Otsu.
    """
    markers = detect_markers(camera_image, marker_ids, roi)
    if stabilizer is not None:
        stabilizer["size"] = size
        transform = update_stabilizer(stabilizer, markers)
    else:
        try:
            transform = compute_transform(markers, size)
        except ValueError:
            if previous_transform is None:
                raise
            transform = previous_transform

    warped = warp_playground(camera_image, transform, size)
    obstacles, spot = [], None
    if find_obstacles:
        ignore = aruco_mask(markers, transform, size)
        if isinstance(obstacle_threshold, str) and obstacle_threshold == "auto":
            obstacle_threshold, spot = auto_obstacle_threshold(warped, ignore, margin=obstacle_margin)
        obstacles = detect_obstacles(warped, ignore, threshold=obstacle_threshold)
    return {
        "warped": warped,
        "transform": transform,
        "thymio": marker_pose(markers, transform, THYMIO_ID, heading_offset),
        "goal": marker_pose(markers, transform, GOAL_ID),
        "obstacles": obstacles,
        "markers": markers,
        "obstacle_threshold": obstacle_threshold if find_obstacles else None,
        "darkest_spot": spot,
    }
