"""All the values we can change are here. Distances are in metres."""

from dataclasses import dataclass
from math import isfinite


@dataclass
class NavigationConfig:
    # Playground = 4 x 4 A4 sheets (297 x 210 mm each) minus 1 cm per side length,
    # measured between the outer corners of the corner ArUco markers.
    arena_width_m: float = 4 * 0.297 - 0.01     # 1.178 m
    arena_height_m: float = 4 * 0.210 - 0.01    # 0.830 m
    resolution_m: float = 0.005
    # Thymio footprint is 11 x 11 cm: radius = half-diagonal = 0.055 * sqrt(2) from the marker centre.
    robot_radius_m: float = 0.078
    # Extra room for tracking / localization errors. The Thymio position is corrected for
    # its 5 cm marker height (computer_vision.correct_height), so 1 cm is enough.
    safety_margin_m: float = 0.01
    smoothing_radius_m: float = 0.04
    waypoint_spacing_m: float = 0.01

    @property
    def clearance_m(self):
        return self.robot_radius_m + self.safety_margin_m

    def __post_init__(self):
        positive = (
            self.arena_width_m,
            self.arena_height_m,
            self.resolution_m,
            self.waypoint_spacing_m,
        )
        nonnegative = (self.robot_radius_m, self.safety_margin_m, self.smoothing_radius_m)

        if any(not isfinite(v) or v <= 0 for v in positive):
            raise ValueError("Arena size, resolution and waypoint spacing must be positive")
        if any(not isfinite(v) or v < 0 for v in nonnegative):
            raise ValueError("Robot radius, margin and smoothing must be nonnegative")
