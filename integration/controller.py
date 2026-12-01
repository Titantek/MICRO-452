"""Motion control: follow the global path, avoid local obstacles (from Local_Navigation.ipynb)."""

import numpy as np

from .kalman import wrap_angle

GOAL_TRACKING, AVOIDANCE, CLEARANCE = 0, 1, 2
STATE_NAMES = {GOAL_TRACKING: "PATH FOLLOWING", AVOIDANCE: "OBSTACLE AVOIDANCE", CLEARANCE: "CLEARANCE"}


class PathFollower:
    """Proportional heading controller towards a lookahead waypoint of the global path (mm)."""

    def __init__(self, waypoints_mm, config):
        self.config = config
        self.set_path(waypoints_mm)

    def set_path(self, waypoints_mm):
        self.waypoints = np.asarray(waypoints_mm, dtype=float).reshape(-1, 2)
        self.index = 0

    @property
    def goal(self):
        return self.waypoints[-1]

    def distance_to_goal(self, pose):
        return float(np.hypot(*(self.goal - pose[:2])))

    def goal_reached(self, pose):
        return self.distance_to_goal(pose) < self.config.goal_tolerance_mm

    def target(self, pose):
        """First waypoint (not yet passed) farther than the lookahead distance."""
        position = np.asarray(pose[:2])
        while (self.index < len(self.waypoints) - 1
               and np.hypot(*(self.waypoints[self.index] - position)) < self.config.lookahead_mm):
            self.index += 1
        return self.waypoints[self.index]

    def command(self, pose):
        c = self.config
        x, y, theta = pose
        tx, ty = self.target(pose)
        error = wrap_angle(np.arctan2(ty - y, tx - x) - theta)
        correction = np.clip(c.kp * error, -c.max_turn_correction, c.max_turn_correction)
        if abs(error) > c.turn_in_place_rad:
            return correction, -correction
        forward = c.speed0 if self.distance_to_goal(pose) > c.slow_radius_mm else c.slow_speed
        return forward + correction, forward - correction


class LocalAvoidance:
    """State machine: path following -> avoidance (proximity sensors) -> clearance -> path following.

    `just_cleared` is True on the step where clearance finishes (the caller can replan).
    """

    def __init__(self, config):
        self.config = config
        self.state = GOAL_TRACKING
        self.clearance_start = None
        self.just_cleared = False

    def update(self, prox, pose):
        c = self.config
        detected = any(value > c.obst_threshold_high for value in prox)
        gone = all(value < c.obst_threshold_low for value in prox)
        self.just_cleared = False

        if self.state == GOAL_TRACKING:
            if detected:
                self.state = AVOIDANCE
        elif self.state == AVOIDANCE:
            if gone:
                self.state = CLEARANCE
                self.clearance_start = np.asarray(pose[:2], dtype=float)
        elif self.state == CLEARANCE:
            if detected:
                self.state = AVOIDANCE
            elif np.hypot(*(np.asarray(pose[:2]) - self.clearance_start)) >= c.clearance_mm:
                self.state = GOAL_TRACKING
                self.clearance_start = None
                self.just_cleared = True
        return self.state

    def avoidance_command(self, prox):
        c = self.config
        gains = c.obst_speed_gain
        left = right = c.speed0
        for i in range(5):
            left += prox[i] * gains[i] // 100
            right += prox[i] * gains[4 - i] // 100
        return left, right

    def clearance_command(self):
        return self.config.clearance_speed, self.config.clearance_speed
