"""Computer vision for the Thymio playground.

camera        : open a webcam / load images (a camera is a dict, see camera.py)
transform     : ArUco detection and camera -> top-view playground transform
position      : Thymio / goal pose and obstacle detection (frames and obstacles are dicts)
visualization : drawing helpers
"""

from .camera import (camera_is_open, camera_resolution, load_image, open_camera, opened_camera, read_frame,
                     release_camera)
from .transform import (CORNER_IDS, DEFAULT_SIZE, PLAYGROUND_MM, camera_below_image_centre, camera_position,
                        combine_camera_positions,
                        compute_transform, correct_height, detect_markers,
                        find_playground_transform, make_stabilizer, playground_rectangle, reset_stabilizer, to_playground,
                        update_stabilizer, warp_playground, rotate_image, rotate_points, upright_image,
                        upright_rotation)
from .position import (ALL_MARKER_IDS, GOAL_ID, THYMIO_ID, analyse_frame, aruco_mask, detect_obstacles,
                       get_position, marker_pose, mm_to_px, obstacle_gray, obstacle_mask, threshold_from_obstacle,
                       auto_obstacle_threshold, darkest_spot)
from .visualization import (draw_frame, draw_label, draw_obstacles, draw_playground_outline,
                            draw_pose, show)
