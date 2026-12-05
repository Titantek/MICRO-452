"""Full pipeline used by robot.ipynb (functions only).

config            : DEFAULT_CONFIG / make_config(), camera and main-loop settings (a dict)
camera_setup      : camera selection, countdown to get all markers in the frame, camera position
filtering         : extended Kalman filter, from Filtering.ipynb
local_navigation  : goal tracking + obstacle avoidance state machine, from Local_Navigation.ipynb
thymio            : tdmclient connection to the robot
runner            : the main control loop (vision + global navigation + the two parts above)
"""

from . import filtering, local_navigation
from .camera_setup import choose_camera, list_cameras, measure_camera, wait_for_markers
from .config import DEFAULT_CONFIG, make_config
from .filtering import calc_speeds, initial_state, kalman_filter
from .local_navigation import motor_commands, state_names, update_state
from .runner import mm_per_px, next_target_index, plan_from, points_to_px, pose_to_mm, pose_to_px, run
from .thymio import (close_thymio, connect_thymio, read_prox, read_wheel_speeds, set_motors, stop_motors,
                     top_leds_off)
