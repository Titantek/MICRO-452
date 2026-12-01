"""Full pipeline used by Final_Notebook.ipynb.

config        : RunConfig, every tunable value
camera_setup  : camera selection and countdown to get all markers in the frame
kalman        : extended Kalman filter (odometry + camera)
controller    : global path following and local obstacle avoidance
thymio        : tdmclient connection to the robot
runner        : the main control loop
"""

from .camera_setup import choose_camera, list_cameras, wait_for_markers
from .config import RunConfig
from .controller import STATE_NAMES, LocalAvoidance, PathFollower
from .kalman import PoseEKF, wrap_angle
from .runner import LogEntry, Units, plan_from, run
from .thymio import Thymio
