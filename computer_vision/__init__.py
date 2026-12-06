"""Computer vision for the Thymio playground.

camera        : open a webcam / load images (a camera is a dict, see camera.py)
transform     : ArUco detection and camera -> top-view playground transform
position      : Thymio / goal pose and obstacle detection (frames and obstacles are dicts)
visualization : drawing helpers
constants     : all the fixed values (marker ids, sizes, thresholds, colors)
"""

from .constants import *  # noqa: F401,F403  (every constant is available as computer_vision.<NAME>)

from .camera import (camera_is_open, camera_resolution, load_image, open_camera, opened_camera, read_frame,
                     release_camera)
from .transform import (camera_below_image_centre, camera_position,
                        combine_camera_positions,
                        compute_transform, detect_markers,
                        make_stabilizer, playground_rectangle,  to_playground,
                        update_stabilizer, warp_playground, rotate_image, rotate_points, upright_image,
                        upright_rotation)
from .position import (analyse_frame, aruco_mask, detect_obstacles, get_position, marker_pose, mm_to_px, obstacle_gray, obstacle_mask)
from .visualization import (draw_frame, draw_label, draw_obstacles, draw_playground_outline,
                            draw_pose, show)
