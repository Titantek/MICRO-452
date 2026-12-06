"""All the fixed values of the computer vision, in one place.

The other files of computer_vision import them from here; they are also available as
`computer_vision.<NAME>` (e.g. vision.THYMIO_ID).
"""

import cv2 as _cv2

# --- ArUco markers ---
ARUCO_DICTIONARY = _cv2.aruco.DICT_6X6_250
CORNER_IDS = (0, 1, 2, 3)          # playground corners: top-left, top-right, bottom-right, bottom-left
THYMIO_ID = 4                      # marker on top of the Thymio (its position = the marker centre)
GOAL_ID = 5
ALL_MARKER_IDS = (*CORNER_IDS, THYMIO_ID, GOAL_ID)

# --- Playground and top view ---
# Real playground size in mm: 4 x 4 A4 sheets minus 1 cm (same as global_navigation's config).
PLAYGROUND_MM = (1178, 830)
DEFAULT_SIZE = (1188, 840)         # (width, height) of the top view in pixels

# --- Camera (camera.py) ---
CAMERA_WIDTH, CAMERA_HEIGHT = 1920, 1080   # requested resolution (the camera may pick the closest one)
CAMERA_FPS = 30
WARMUP_FRAMES = 5                  # frames discarded after opening, while exposure settles

# --- Marker detection (transform.py) ---
ARUCO_WINDOW_MAX = 53              # largest adaptive-threshold window of the ArUco detector (pixels)
MIN_ROI_PX = 20                    # a search window smaller than this (either side) finds nothing

# --- Smoothing of the playground corners in a video (transform.make_stabilizer) ---
STABILIZER_ALPHA = 0.2             # weight of the new corners in the moving average (0 < alpha <= 1)
STABILIZER_JUMP_PX = 20.0          # a corner moving more than this = camera moved: no smoothing

# --- Obstacles (position.py) ---
OBSTACLE_THRESHOLD = 120           # gray level (0-255): pixels at most this dark are obstacles
OBSTACLE_MIN_AREA = 2000           # px^2: smaller dark regions are not obstacles
OBSTACLE_BLUR = 5                  # Gaussian blur of the gray top view before the threshold (odd, px)
OBSTACLE_KERNEL = 7                # opening / closing of the obstacle mask (removes specks and holes, px)
ARUCO_MASK_GROW = 1.35             # markers are black too: their area, grown by this factor, is ignored

# --- Drawing (visualization.py) ---
RED = (0, 0, 255)                  # BGR
BLUE = (255, 0, 0)
GREEN = (0, 160, 0)
ORANGE = (0, 200, 255)
WHITE = (255, 255, 255)
FIGURE_SIZE = (14, 7)              # matplotlib figure of show() when no axes are given (inches)
