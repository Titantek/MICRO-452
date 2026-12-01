"""All tunable values of the full pipeline. Distances in mm, angles in rad, speeds in Thymio units."""

from dataclasses import dataclass

import numpy as np


@dataclass
class RunConfig:
    # --- Camera ---
    camera_index: int = None          # None = probe the cameras and let the user choose
    camera_backend: int = None        # e.g. cv2.CAP_DSHOW on Windows, None = OpenCV default
    max_camera_index: int = 8         # indices 0 .. max_camera_index-1 are probed
    align_seconds: float = 10.0       # countdown to put every marker in the frame
    stable_frames: int = 3            # all markers must be seen on this many frames in a row

    # --- Main loop ---
    ts: float = 0.1                   # control period (s)
    max_duration_s: float = 180.0     # safety stop
    full_detection_every: int = 10    # look for every marker each N frames, else only the Thymio
    heading_offset: float = 0.0       # rad, if the Thymio front is not the marker's top edge
    goal_moved_mm: float = 50.0       # replan if the goal marker moved more than this

    # --- Odometry (from Filtering.ipynb) ---
    wheel_separation_mm: float = 95.0
    speed_conv: float = 0.3375        # mm/s per Thymio speed unit

    # --- Kalman filter (from Filtering.ipynb) ---
    q_diag: tuple = (5.0 ** 2, 5.0 ** 2, 0.05 ** 2)   # process noise  (mm^2, mm^2, rad^2)
    r_diag: tuple = (2.0 ** 2, 2.0 ** 2, 0.02 ** 2)   # camera noise   (mm^2, mm^2, rad^2)
    kidnap_position_mm: float = 100.0
    kidnap_heading_rad: float = 0.6

    # --- Path following (from Local_Navigation.ipynb) ---
    kp: float = 80.0
    speed0: float = 90.0
    max_speed: float = 150.0
    max_turn_correction: float = 55.0
    turn_in_place_rad: float = np.deg2rad(25)
    lookahead_mm: float = 60.0
    goal_tolerance_mm: float = 30.0
    slow_radius_mm: float = 100.0
    slow_speed: float = 40.0

    # --- Local obstacle avoidance (from Local_Navigation.ipynb) ---
    obst_threshold_low: int = 10      # all sensors below -> obstacle gone
    obst_threshold_high: int = 20     # any sensor above  -> obstacle detected
    obst_speed_gain: tuple = (6, 4, -2, -6, -8)   # /100, sensor 0 (far left) .. 4 (far right)
    clearance_mm: float = 150.0       # drive straight this far after the obstacle is gone
    clearance_speed: float = 70.0
    replan_after_avoidance: bool = True
