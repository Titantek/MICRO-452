"""Settings of the camera setup and the main loop.

The filter parameters are in engine/filtering.py (from Filtering.ipynb), the local navigation
parameters in engine/local_navigation.py (from Local_Navigation.ipynb) and the map / clearance
in global_navigation/config.py.
"""

DEFAULT_CONFIG = {
    # --- Camera ---
    "camera_index": None,           # None = probe the cameras and let the user choose
    "max_camera_index": 8,          # indices 0 .. max_camera_index-1 are probed
    "align_seconds": 10.0,          # countdown to put every marker in the frame
    "stable_frames": 3,             # all markers must be seen on this many frames in a row
    "obstacle_threshold": 120,      # gray level (0-255): pixels of the top view at most this dark are obstacles

    # --- Main loop (period = filtering.TS) ---
    "view_fraction": 0.9,           # live window (raw | top view | filter) opens at this share of the screen;
                                    # it can then be resized with the mouse
    "full_detection_every": 10,     # look for every marker each N frames, else only the Thymio
    "view_every": 3,                # redraw the live window every N steps (drawing is the slowest part)
    "roi_margin_px": 100,           # look for the Thymio only this far (camera px) around where it should be
    "roi_grow_px": 40,              # ... + this much per step it has not been seen
    "heading_offset": 0.0,          # rad, if the Thymio front is not the marker's top edge

    # --- Link between global and local navigation ---
    "lookahead_mm": 60.0,           # steer to the first waypoint farther than this

    # --- Kidnapping (Thymio ground sensors, prox.ground.delta) ---
    # The robot is lifted only when BOTH ground sensors read 0, for kidnap_lift_steps steps in a row:
    # motors stopped. Any value above 0 counts as floor.
    "kidnap_lift_steps": 2,         # steps in a row with both sensors at 0 to count as lifted
    "kidnap_ground_s": 1.0,         # resume after the floor is seen again for this long (and the marker seen)
}


def make_config(**overrides):
    """Copy of DEFAULT_CONFIG with some values changed, e.g. make_config(camera_index=1)."""
    unknown = set(overrides) - set(DEFAULT_CONFIG)
    if unknown:
        raise KeyError(f"Unknown config keys: {sorted(unknown)}")
    return {**DEFAULT_CONFIG, **overrides}
