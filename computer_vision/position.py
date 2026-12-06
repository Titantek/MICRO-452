"""Positions on the playground: Thymio / goal pose and black obstacles."""

import cv2
import numpy as np

from .constants import (ALL_MARKER_IDS, ARUCO_MASK_GROW, CORNER_IDS, DEFAULT_SIZE, GOAL_ID, OBSTACLE_BLUR,
                        OBSTACLE_KERNEL, OBSTACLE_MIN_AREA, OBSTACLE_THRESHOLD, PLAYGROUND_MM, THYMIO_ID)
from .transform import (compute_transform, detect_markers, to_playground,
                        update_stabilizer, warp_playground)

# The Thymio position is the centre of its ArUco marker (no height or offset correction).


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
#     "obstacle_threshold" : gray level used for the obstacles (None if they were not looked for)


def _quad_center(corners):
    """Intersection of the two diagonals of a quad: its true centre, also under perspective
    (the mean of the 4 corners is not).
    Args:
        corners (array-like): 4x2 array of the quad corners in order.
    Returns:
        numpy.ndarray: the true centre of the quad.
    """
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

    Args:
        markers (dict): detected markers, from detect_markers().
        transform (array-like): 3x3 camera -> playground transform.
        marker_id (int): the marker to look for.
        heading_offset (float): radians to add to the marker's heading.
    Returns:
        tuple: (x, y, theta) in playground pixels, or None if the marker is not detected.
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
    """Distance in mm -> top-view pixels (works on numbers and arrays).
    Args:
        value_mm (float or array-like): distance in mm.
        size (tuple): the size of the top-view image in pixels.
    Returns:
        float or numpy.ndarray: the distance in top-view pixels.
    """
    return np.asarray(value_mm, dtype=float) * size[0] / PLAYGROUND_MM[0]


def get_position(camera_image, transform, marker_id=THYMIO_ID):
    """Detect one marker in a camera image and return its (x, y, theta), or None.
    Args:
        camera_image (numpy.ndarray): the camera image.
        transform (array-like): 3x3 camera -> playground transform.
        marker_id (int): the marker to look for.
    Returns:
        tuple: (x, y, theta) in playground pixels, or None if the marker is not detected.
    """
    return marker_pose(detect_markers(camera_image, (marker_id,)), transform, marker_id)


def aruco_mask(markers, transform, size=DEFAULT_SIZE, grow=ARUCO_MASK_GROW):
    """Top-view mask (255 = ignore) covering every marker in `markers`, scaled by `grow`.
    Args:
        markers (dict): detected markers, from detect_markers().
        transform (array-like): 3x3 camera -> playground transform.
        size (tuple): the size of the top-view image in pixels.
        grow (float): the amount to scale the marker by.
    Returns:
        numpy.ndarray: the top-view mask.
    """
    width, height = int(size[0]), int(size[1])
    mask = np.zeros((height, width), np.uint8)
    for quad in markers.values():
        projected = to_playground(quad, transform)
        center = projected.mean(axis=0)
        projected = center + (projected - center) * grow
        cv2.fillConvexPoly(mask, np.round(projected).astype(np.int32), 255)
    return mask


def obstacle_gray(warped_image):
    """Blurred grayscale top view, the image the obstacle threshold is applied to.
    Args:
        warped_image (numpy.ndarray): the top-view BGR image.
    Returns:
        numpy.ndarray: the blurred grayscale top view.
    """
    return cv2.GaussianBlur(cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY), (OBSTACLE_BLUR, OBSTACLE_BLUR), 0)


def obstacle_mask(warped_image, ignore_mask=None, threshold=OBSTACLE_THRESHOLD):
    """Binary mask (255 = obstacle) of the dark pixels of the top view.

    threshold: gray level (0-255); pixels <= threshold are obstacles.
    Pixels under `ignore_mask` (ArUco markers) are ignored.    
    Args:
        warped_image (numpy.ndarray): the top-view BGR image.
        ignore_mask (numpy.ndarray): optional mask (255 = ignore) of pixels to ignore.
        threshold (float): gray level for the obstacles.
    Returns:
        numpy.ndarray: the binary mask of the dark pixels.
    """
    _, dark = cv2.threshold(obstacle_gray(warped_image), float(threshold), 255, cv2.THRESH_BINARY_INV)
    if ignore_mask is not None:
        dark[ignore_mask > 0] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OBSTACLE_KERNEL, OBSTACLE_KERNEL))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    return cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)


def detect_obstacles(warped_image, ignore_mask=None, min_area=OBSTACLE_MIN_AREA, threshold=OBSTACLE_THRESHOLD):
    """Black obstacles in the top view, sorted top to bottom.

    Dark pixels are found with `threshold` (gray level, see obstacle_mask());
    pixels under `ignore_mask` (ArUco markers) are ignored; regions smaller than `min_area`
    are discarded.
    Args:
        warped_image (numpy.ndarray): the top-view BGR image.
        ignore_mask (numpy.ndarray): optional mask (255 = ignore) of pixels to ignore.
        min_area (float): minimum area in pixels^2 for an obstacle to be kept.
        threshold (float): gray level for the obstacles.
    Returns:
        list: a list of obstacle dicts, sorted top to bottom.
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
                  marker_ids=ALL_MARKER_IDS, roi=None, obstacle_threshold=OBSTACLE_THRESHOLD):
    """Full pipeline on one camera image -> frame dict (see the top of this file).

    Markers are detected once and reused for the transform, the poses and the mask.
    If `stabilizer` (from make_stabilizer()) is given, it provides a smoothed transform
    (for video) and handles hidden corner markers itself; `previous_transform` is then
    ignored. Otherwise, if a corner marker is hidden and `previous_transform` is given,
    that transform is reused instead of failing; else ValueError is raised.
    marker_ids / roi: only look for these markers, in this camera-pixel window (fast tracking;
    with a stabilizer, the corner markers may be left out and their last position is reused).
    obstacle_threshold: gray level for the obstacles (pixels at most this dark).
    Args:
        camera_image (numpy.ndarray): the camera image.
        size (tuple): the size of the top-view image in pixels.
        previous_transform (array-like): 3x3 camera -> playground transform to reuse if a corner marker is missing.
        heading_offset (float): radians to add to the marker's heading.
        find_obstacles (bool): whether to detect obstacles.
        stabilizer (dict): optional stabilizer state, from make_stabilizer().
        marker_ids (iterable): only look for these markers.
        roi (tuple): optional camera-pixel window (x, y, w, h) to look for the markers.
        obstacle_threshold (float): gray level for the obstacles.
    Returns:
        dict: a frame dict with the warped image, transform, poses, obstacles, markers and obstacle threshold.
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
    obstacles = []
    if find_obstacles:
        obstacles = detect_obstacles(warped, aruco_mask(markers, transform, size), threshold=obstacle_threshold)
    return {
        "warped": warped,
        "transform": transform,
        "thymio": marker_pose(markers, transform, THYMIO_ID, heading_offset),
        "goal": marker_pose(markers, transform, GOAL_ID),
        "obstacles": obstacles,
        "markers": markers,
        "obstacle_threshold": obstacle_threshold if find_obstacles else None,
    }
