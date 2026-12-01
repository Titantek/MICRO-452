"""Positions on the playground: Thymio / goal pose and black obstacles."""

from dataclasses import dataclass, field

import cv2
import numpy as np

from .transform import (CORNER_IDS, DEFAULT_SIZE, PLAYGROUND_MM, camera_position, compute_transform,
                        correct_height, detect_markers, to_playground, warp_playground)

THYMIO_ID = 4
GOAL_ID = 5
THYMIO_MARKER_HEIGHT_MM = 50     # the ArUco on top of the Thymio is ~5 cm above the floor
ALL_MARKER_IDS = (*CORNER_IDS, THYMIO_ID, GOAL_ID)


@dataclass
class Obstacle:
    corners: np.ndarray      # (N, 2) int polygon in playground pixels (usually 4 corners)
    center: tuple            # (x, y) centroid in playground pixels
    area: float              # pixels^2


@dataclass
class Frame:
    warped: np.ndarray                   # top view (BGR)
    transform: np.ndarray                # 3x3 camera -> playground
    thymio: tuple = None                 # (x, y, theta) or None if not visible
    goal: tuple = None                   # (x, y, theta) or None if not visible
    obstacles: list = field(default_factory=list)
    markers: dict = field(default_factory=dict)   # raw detections, camera pixels
    camera: tuple = None                 # (nadir (x, y), height) in playground pixels, or None


def marker_pose(markers, transform, marker_id, heading_offset=0.0, camera=None, height=0.0):
    """(x, y, theta) of a detected marker in playground pixels, or None if it is missing.

    x, y  : marker centre. theta: radians in (-pi, pi], from +x towards +y
    (clockwise on screen, because y points down); 0 = marker top edge pointing
    right. heading_offset rotates theta if the robot's front is not the marker's top.
    camera, height: for a raised marker (Thymio), camera_position(...) and the marker height
    in playground pixels; the position is moved back to the floor point below the marker.
    The heading is not affected by the height.
    """
    if marker_id not in markers:
        return None
    corners = correct_height(to_playground(markers[marker_id], transform), camera, height)
    x, y = corners.mean(axis=0)
    forward = (corners[0] + corners[1]) / 2 - (corners[3] + corners[2]) / 2
    theta = np.arctan2(forward[1], forward[0]) + heading_offset
    theta = np.arctan2(np.sin(theta), np.cos(theta))
    return float(x), float(y), float(theta)


def thymio_height_px(size=DEFAULT_SIZE, height_mm=THYMIO_MARKER_HEIGHT_MM):
    return height_mm * size[0] / PLAYGROUND_MM[0]


def get_position(camera_image, transform, marker_id=THYMIO_ID, heading_offset=0.0,
                 size=DEFAULT_SIZE, height_mm=None):
    """Detect one marker in a camera image and return its (x, y, theta), or None.
    height_mm: marker height above the floor (default: Thymio height for THYMIO_ID, else 0)."""
    if height_mm is None:
        height_mm = THYMIO_MARKER_HEIGHT_MM if marker_id == THYMIO_ID else 0
    camera = camera_position(transform, camera_image.shape) if height_mm else None
    return marker_pose(detect_markers(camera_image, (marker_id,)), transform, marker_id, heading_offset,
                       camera, thymio_height_px(size, height_mm))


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


def detect_obstacles(warped_image, ignore_mask=None, min_area=2000):
    """Black obstacles in the top view, sorted top to bottom.

    Dark pixels are found with Otsu's threshold; pixels under `ignore_mask`
    (ArUco markers) are ignored; regions smaller than `min_area` are discarded.
    """
    gray = cv2.GaussianBlur(cv2.cvtColor(warped_image, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    _, dark = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if ignore_mask is not None:
        dark[ignore_mask > 0] = 0
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    dark = cv2.morphologyEx(dark, cv2.MORPH_OPEN, kernel)
    dark = cv2.morphologyEx(dark, cv2.MORPH_CLOSE, kernel)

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
        obstacles.append(Obstacle(corners=corners, center=center, area=area))
    obstacles.sort(key=lambda o: (o.center[1], o.center[0]))
    return obstacles


def analyse_frame(camera_image, size=DEFAULT_SIZE, previous_transform=None,
                  heading_offset=0.0, find_obstacles=True, stabilizer=None,
                  thymio_height_mm=THYMIO_MARKER_HEIGHT_MM, marker_ids=ALL_MARKER_IDS, roi=None,
                  camera=None):
    """Full pipeline on one camera image -> Frame.

    Markers are detected once and reused for the transform, the poses and the mask.
    If `stabilizer` (a TransformStabilizer) is given, it provides a smoothed transform
    (for video) and handles hidden corner markers itself; `previous_transform` is then
    ignored. Otherwise, if a corner marker is hidden and `previous_transform` is given,
    that transform is reused instead of failing; else ValueError is raised.
    The Thymio position is corrected for its marker height (`thymio_height_mm`, 0 = off),
    using the camera position estimated from the transform.
    marker_ids / roi: only look for these markers, in this camera-pixel window (fast tracking;
    with a stabilizer, the corner markers may be left out and their last position is reused).
    camera: fixed (nadir, height) from a calibration; None = estimated from this frame.
    """
    markers = detect_markers(camera_image, marker_ids, roi)
    if stabilizer is not None:
        stabilizer.size = size
        transform = stabilizer.update(markers)
    else:
        try:
            transform = compute_transform(markers, size)
        except ValueError:
            if previous_transform is None:
                raise
            transform = previous_transform

    if camera is None:
        camera = camera_position(transform, camera_image.shape)
    warped = warp_playground(camera_image, transform, size)
    obstacles = detect_obstacles(warped, aruco_mask(markers, transform, size)) if find_obstacles else []
    return Frame(
        warped=warped,
        transform=transform,
        thymio=marker_pose(markers, transform, THYMIO_ID, heading_offset,
                           camera, thymio_height_px(size, thymio_height_mm)),
        goal=marker_pose(markers, transform, GOAL_ID),
        obstacles=obstacles,
        markers=markers,
        camera=camera,
    )
