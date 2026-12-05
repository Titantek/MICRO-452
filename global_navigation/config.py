"""All the values we can change are here. Distances are in metres.

The navigation config is a dict: make_navigation_config(resolution_m=0.01) returns the defaults
with some values changed.
"""

from math import hypot, isfinite, sqrt

DEFAULT_NAVIGATION_CONFIG = {
    # Playground = 4 x 4 A4 sheets (297 x 210 mm each) minus 1 cm per side length,
    # measured between the outer corners of the corner ArUco markers.
    "arena_width_m": 4 * 0.297 - 0.01,     # 1.178 m
    "arena_height_m": 4 * 0.210 - 0.01,    # 0.830 m
    "resolution_m": 0.005,
    # Thymio size. Real width 11 cm, 12 cm used for some room. The footprint is taken as a
    # width x width square around the marker centre: radius = half-diagonal (see robot_radius_m()).
    "robot_width_m": 0.12,
    # Height of the ArUco on top of the Thymio. The camera sees it shifted away from the point
    # below the camera by up to parallax_margin_m(), which is added to every clearance.
    "robot_height_m": 0.05,
    # Camera lens height above the floor (tape measure), for the parallax margin. None = no margin.
    "camera_height_m": 1.5,
    # (x, y) floor point below the camera, metres from the top-left corner. None = playground centre.
    "camera_nadir_m": None,
    # Extra room for the other tracking / localization errors (was 0.01, reduced: the parallax
    # margin is already a worst case).
    "safety_margin_m": 0.0,
    # Distance kept between the robot centre and the playground edges, before the parallax margin.
    # The edges are only the paper border (no wall), so this can be smaller than the obstacle
    # clearance. Was 0.055 (half the real Thymio width) = 8.0 cm in total with the parallax margin;
    # halved to 4.0 cm in total: 0.015 + 0.025 parallax. None = same as the obstacles.
    "edge_clearance_m": 0.015,
    "smoothing_radius_m": 0.04,
    "waypoint_spacing_m": 0.01,
}


def robot_radius_m(config):
    """Half-diagonal of the width x width footprint: the farthest robot point from the marker centre."""
    return config["robot_width_m"] / 2 * sqrt(2)


def parallax_margin_m(config):
    """Worst-case position error of the raised marker (robot_height_m) seen from the camera.

    A point at height h, horizontal distance d from the point below the camera (height H), is seen
    on the floor at d * H / (H - h): error = d * h / (H - h). d = farthest playground corner from
    the camera nadir. 0 if camera_height_m is None.
    """
    camera_height, height = config["camera_height_m"], config["robot_height_m"]
    if camera_height is None or height <= 0:
        return 0.0
    width, depth = config["arena_width_m"], config["arena_height_m"]
    nx, ny = config["camera_nadir_m"] if config["camera_nadir_m"] is not None else (width / 2, depth / 2)
    distance = max(hypot(cx - nx, cy - ny) for cx in (0, width) for cy in (0, depth))
    return distance * height / (camera_height - height)


def clearance_m(config):
    """Distance kept between the robot centre and the obstacles."""
    return robot_radius_m(config) + config["safety_margin_m"] + parallax_margin_m(config)


def edge_clearance_m(config):
    """Distance kept between the robot centre and the playground edges."""
    edge = config.get("edge_clearance_m")
    return clearance_m(config) if edge is None else edge + parallax_margin_m(config)


def check_navigation_config(config):
    positive = (
        config["arena_width_m"],
        config["arena_height_m"],
        config["resolution_m"],
        config["waypoint_spacing_m"],
    )
    nonnegative = (config["robot_width_m"], config["robot_height_m"], config["safety_margin_m"],
                   config["smoothing_radius_m"], config["edge_clearance_m"] or 0.0)

    if any(not isfinite(v) or v <= 0 for v in positive):
        raise ValueError("Arena size, resolution and waypoint spacing must be positive")
    if any(not isfinite(v) or v < 0 for v in nonnegative):
        raise ValueError("Robot size, margins and smoothing must be nonnegative")
    camera_height = config["camera_height_m"]
    if camera_height is not None and (not isfinite(camera_height) or camera_height <= config["robot_height_m"]):
        raise ValueError("camera_height_m must be higher than robot_height_m (or None)")


def make_navigation_config(**overrides):
    """Copy of DEFAULT_NAVIGATION_CONFIG with some values changed (checked)."""
    unknown = set(overrides) - set(DEFAULT_NAVIGATION_CONFIG)
    if unknown:
        raise KeyError(f"Unknown navigation config keys: {sorted(unknown)}")
    config = {**DEFAULT_NAVIGATION_CONFIG, **overrides}
    check_navigation_config(config)
    return config
