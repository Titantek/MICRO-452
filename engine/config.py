"""Settings of the camera setup and the main loop.

The filter parameters are in engine/filtering.py (from Filtering.ipynb), the local navigation
parameters in engine/local_navigation.py (from Local_Navigation.ipynb) and the map / clearance
in global_navigation/config.py.
"""

DEFAULT_CONFIG = {
    # --- Camera ---
    "camera_index": None,           # None = probe the cameras and let the user choose
    "camera_backend": None,         # e.g. cv2.CAP_DSHOW on Windows, None = OpenCV default
    "max_camera_index": 8,          # indices 0 .. max_camera_index-1 are probed
    "align_seconds": 10.0,          # countdown to put every marker in the frame
    "stable_frames": 3,             # all markers must be seen on this many frames in a row
    "obstacle_threshold": 120,      # gray level (0-255) for the obstacles; "auto" = darkest spot of the
                                    # top view + obstacle_margin; None = Otsu
    "obstacle_margin": 20,          # gray levels above the darkest spot still counted as obstacle

    # --- Main loop (period = filtering.TS) ---
    "view_fraction": 0.9,           # live window (raw | top view | filter) opens at this share of the screen;
                                    # it can then be resized with the mouse
    "full_detection_every": 10,     # look for every marker each N frames, else only the Thymio
    "heading_offset": 0.0,          # rad, if the Thymio front is not the marker's top edge

    # --- Link between global and local navigation ---
    "lookahead_mm": 60.0,           # steer to the first waypoint farther than this

    # --- Kidnapping (Thymio accelerometer, z axis; ~22 units = 1 g) ---
    "kidnap_acc_threshold": 6,      # |acc z - rest value| above this = robot lifted: motors stopped
    "kidnap_still_acc": 2,          # |acc z - rest value| below this counts as "no acceleration"
    "kidnap_still_s": 3.0,          # resume after this long without acceleration (and the marker seen)
}


def make_config(**overrides):
    """Copy of DEFAULT_CONFIG with some values changed, e.g. make_config(camera_index=1)."""
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    return {**DEFAULT_CONFIG, **overrides}
