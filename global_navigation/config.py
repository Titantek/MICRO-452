"""All the values we can change are here. Distances are in metres.

The navigation config is a dict: make_navigation_config(resolution_m=0.01) returns the defaults
with some values changed.
"""

from math import isfinite

DEFAULT_NAVIGATION_CONFIG = {
    # Playground = 4 x 4 A4 sheets (297 x 210 mm each) minus 1 cm per side length,
    # measured between the outer corners of the corner ArUco markers.
    "arena_width_m": 4 * 0.297 - 0.01,     # 1.178 m
    "arena_height_m": 4 * 0.210 - 0.01,    # 0.830 m
    "resolution_m": 0.005,
    # Thymio footprint is 11 x 11 cm: radius = half-diagonal = 0.055 * sqrt(2) from the marker centre.
    "robot_radius_m": 0.078,
    # Extra room for tracking / localization errors. The Thymio position is corrected for
    # its 5 cm marker height (computer_vision.correct_height), so 1 cm is enough.
    "safety_margin_m": 0.01,
    "smoothing_radius_m": 0.04,
    "waypoint_spacing_m": 0.01,
}


def clearance_m(config):
    """Distance kept between the robot centre and the obstacles / arena edges."""
    return config["robot_radius_m"] + config["safety_margin_m"]


def check_navigation_config(config):
    positive = (
        config["arena_width_m"],
        config["arena_height_m"],
        config["resolution_m"],
        config["waypoint_spacing_m"],
    )
    nonnegative = (config["robot_radius_m"], config["safety_margin_m"], config["smoothing_radius_m"])

    if any(not isfinite(v) or v <= 0 for v in positive):
        raise ValueError("Arena size, resolution and waypoint spacing must be positive")
    if any(not isfinite(v) or v < 0 for v in nonnegative):
        raise ValueError("Robot radius, margin and smoothing must be nonnegative")


def make_navigation_config(**overrides):
    """Copy of DEFAULT_NAVIGATION_CONFIG with some values changed (checked)."""
    unknown = set(overrides) - set(DEFAULT_NAVIGATION_CONFIG)
    if unknown:
        raise KeyError(f"Unknown navigation config keys: {sorted(unknown)}")
    config = {**DEFAULT_NAVIGATION_CONFIG, **overrides}
    check_navigation_config(config)
    return config
