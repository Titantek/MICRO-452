"""Main loop: vision -> Kalman filter (Filtering.ipynb) -> global path + local navigation
(Local_Navigation.ipynb) -> Thymio motors."""

import time

import cv2
import numpy as np

import computer_vision as vision
import global_navigation as nav

from . import local_navigation as local
from .filtering import TS, initial_state, kalman_filter
from .run_view import LiveWindow, draw_views
from .thymio import poll, read_prox, read_wheel_speeds, set_motors, stop_motors, wait

WINDOW = "Thymio navigation"


# ------------------------------------------------------------------
# Units: top-view pixels <-> playground mm
# ------------------------------------------------------------------

def mm_per_px(image_size, nav_config):
    """(sx, sy) scale from top-view pixels to mm, from the arena size of the navigation config."""
    width, height = image_size
    return np.array([nav_config["arena_width_m"] * 1000 / width, nav_config["arena_height_m"] * 1000 / height])


def pose_to_mm(pose, scale):
    if pose is None:
        return None
    x, y, theta = pose
    sx, sy = scale
    return np.array([x * sx, y * sy, np.arctan2(np.sin(theta) * sy, np.cos(theta) * sx)])


def pose_to_px(pose, scale):
    x, y, theta = pose
    sx, sy = scale
    return float(x / sx), float(y / sy), float(np.arctan2(np.sin(theta) / sy, np.cos(theta) / sx))


def points_to_px(points_mm, scale):
    return np.asarray(points_mm, dtype=float) / scale


# ------------------------------------------------------------------
# Global planning and the link to local navigation
# ------------------------------------------------------------------

def plan_from(setup_frame, pose_px, nav_config):
    """Global path from `pose_px` to the goal of `setup_frame`, using its obstacles.
    Returns (plan, waypoints_mm). Raises ValueError if no path exists."""
    frame = {**setup_frame, "thymio": pose_px}
    plan = nav.plan_path(frame, nav_config)
    return plan, plan["waypoints"] * 1000.0


def replan(setup_frame, pose_mm, scale, nav_config, waypoints, reason, start, verbose):
    """New waypoints from the current pose, or the old ones if planning fails."""
    try:
        _, new_waypoints = plan_from(setup_frame, pose_to_px(pose_mm, scale), nav_config)
    except ValueError as error:
        log_event(start, f"Replanning ({reason}) failed, keeping the old path: {error}", verbose)
        return waypoints
    log_event(start, f"Replanned ({reason})", verbose)
    return new_waypoints


def next_target_index(pose, waypoints, index, lookahead):
    """Index of the first waypoint (not yet passed) farther than `lookahead` mm: the point
    local navigation steers to in GOAL TRACKING."""
    position = np.asarray(pose[:2])
    while index < len(waypoints) - 1 and np.hypot(*(waypoints[index] - position)) < lookahead:
        index += 1
    return index


# ------------------------------------------------------------------
# Display / logging
# ------------------------------------------------------------------

class StatusLine:
    """One line of the notebook cell output, rewritten in place (IPython display), else a \\r line."""

    def __init__(self):
        self.handle = None
        try:
            from IPython import get_ipython
            from IPython.display import Pretty, display
            if get_ipython() is not None:
                self.pretty = Pretty
                self.handle = display(Pretty(""), display_id=True)
        except ImportError:
            pass

    def update(self, text):
        if self.handle is not None:
            self.handle.update(self.pretty(text))
        else:
            print(f"\r{text}   ", end="")


def kalman_status(pose, P, camera_pose):
    """Kalman pose and 1-sigma uncertainty as text."""
    sigma = np.sqrt(np.clip(np.diag(P), 0, None))
    text = (f"Kalman: x {pose[0]:6.0f} mm, y {pose[1]:6.0f} mm, theta {np.degrees(pose[2]):6.1f} deg | "
            f"sigma x {sigma[0]:5.1f} mm, y {sigma[1]:5.1f} mm, theta {np.degrees(sigma[2]):4.1f} deg")
    if camera_pose is None:
        return text + " | camera LOST"
    return text + f" | camera - kalman {np.hypot(*(np.asarray(camera_pose[:2]) - pose[:2])):5.1f} mm"


def log_event(start, message, verbose):
    if verbose:
        print(f"\n[{time.monotonic() - start:6.1f} s] {message}")

def draw_run(warped, scale, waypoints, camera_pose, estimate, target, state, goal_distance, note, P=None, magnify=5.0,
             max_width=1000, show_path=True):
    image = warped.copy()
    if show_path:   # global path, its end and the current target waypoint
        path = np.round(points_to_px(waypoints, scale)).astype(np.int32)
        cv2.polylines(image, [path], False, (0, 180, 0), 3, cv2.LINE_AA)
        cv2.circle(image, tuple(np.round(points_to_px(waypoints[-1], scale)).astype(int)), 12, (0, 160, 0), -1)
        if target is not None:
            cv2.circle(image, tuple(np.round(points_to_px(target, scale)).astype(int)), 8, (0, 200, 255), -1)
    # Poses without a moving caption (the numbers are in the notebook cell output), short arrows,
    # then the uncertainty on top so the ellipse and the heading wedge are never hidden.
    if camera_pose is not None:
        vision.draw_pose(image, pose_to_px(camera_pose, scale), None, (255, 0, 0), arrow_length=50)
    if estimate is not None:
        vision.draw_pose(image, pose_to_px(estimate, scale), None, (200, 0, 200), arrow_length=50)
    if estimate is not None and P is not None:
        draw_uncertainty(image, estimate, P, scale, magnify)
    distance = "-" if goal_distance is None or not np.isfinite(goal_distance) else f"{goal_distance:.0f} mm"
    text = (f"{local.state_names[state]} | goal {distance} | blue: camera, purple: kalman, ellipse x{magnify:g}"
            + (f" | {note}" if note else ""))
    vision.draw_label(image, text, (10, 10), color=(0, 0, 0))
    if max_width is None:
        return image
    factor = min(max_width / image.shape[1], 1.0)
    return cv2.resize(image, None, fx=factor, fy=factor) if factor < 1 else image

def draw_uncertainty(image, estimate, P, scale, magnify=1.0, wedge_mm=150):
    """Overlay 95% position and heading uncertainty.

    estimate: [x, y, theta] in mm, mm, rad
    P:        3x3 state covariance in the same units
    magnify:  enlarges the position ellipse only, for visibility
    """
    x, y, theta = np.asarray(estimate, dtype=float).ravel()[:3]
    to_px = lambda pts: np.asarray(points_to_px(np.asarray(pts, dtype=float), scale), dtype=float)
    colour = (200, 0, 200)

    # Position ellipse (chi-square, 2 dof, 95% = 5.991)
    vals, vecs = np.linalg.eigh(P[:2, :2])
    axes = np.sqrt(5.991 * np.clip(vals, 0, None)) * magnify
    a = np.linspace(0, 2 * np.pi, 60)
    circle = np.stack([np.cos(a), np.sin(a)])
    ellipse = np.array([x, y]) + (vecs @ (axes[:, None] * circle)).T
    ellipse_px = np.round(to_px(ellipse)).astype(np.int32)

    # Heading wedge (1 dof, 95% = 1.96 sigma)
    half = min(1.96 * np.sqrt(max(P[2, 2], 0)), np.pi)
    angles = np.linspace(theta - half, theta + half, 30)
    arc = np.stack([x + wedge_mm * np.cos(angles), y + wedge_mm * np.sin(angles)], axis=1)
    wedge_px = np.round(to_px(np.vstack([[x, y], arc]))).astype(np.int32)

    # Semi-transparent fill, then solid outlines
    overlay = image.copy()
    cv2.fillPoly(overlay, [wedge_px], (0, 200, 255))
    cv2.fillPoly(overlay, [ellipse_px], colour)
    cv2.addWeighted(overlay, 0.3, image, 0.7, 0, dst=image)
    cv2.polylines(image, [ellipse_px], True, colour, 2, cv2.LINE_AA)
    cv2.polylines(image, [wedge_px], True, (0, 150, 220), 2, cv2.LINE_AA)


def read_camera_frame(camera, size, stabilizer, full, config):
    """Read and analyse one camera image. Returns (camera image, frame dict); the frame is None if
    the playground is not found."""
    ids = vision.ALL_MARKER_IDS if full else (vision.THYMIO_ID,)
    image = vision.read_frame(camera)
    try:
        return image, vision.analyse_frame(image, size=size, stabilizer=stabilizer,
                                           find_obstacles=False, marker_ids=ids,
                                           heading_offset=config["heading_offset"])
    except ValueError:
        return image, None


# ------------------------------------------------------------------
# Main loop
# ------------------------------------------------------------------

async def run(camera, setup_frame, nav_config, config, thymio=None, show=True, verbose=True):
    """Drive the Thymio to the goal of `setup_frame` (an analysed frame with obstacles).

    thymio = (client, node) from connect_thymio(), or None for a dry run (nothing is sent,
    move the robot by hand to test the tracking).
    Stops when the goal is reached, after config["max_duration_s"], or on 'q' in the window.
    Returns a list of dicts: t, camera, estimate, state, command, kidnapped.
    """
    c = config
    client, node = thymio if thymio is not None else (None, None)
    if setup_frame["thymio"] is None or setup_frame["goal"] is None:
        raise ValueError("The setup frame must contain the Thymio and the goal")
    size = setup_frame["warped"].shape[1::-1]
    scale = mm_per_px(size, nav_config)
    _, waypoints = plan_from(setup_frame, setup_frame["thymio"], nav_config)

    stabilizer = vision.make_stabilizer(size=size)
    vision.update_stabilizer(stabilizer, setup_frame["markers"])

    # Filtering.ipynb state
    x_est, P_est = initial_state()
    localized = False                     # becomes True with the first camera measurement
    # Local_Navigation.ipynb state
    state, obstacle_encountered, clearance_start = local.INITIAL_STATE, False, None
    previous_state = None
    target_index = 0
    warped, transform = setup_frame["warped"], setup_frame["transform"]
    log = []
    window = LiveWindow(WINDOW, c["view_fraction"])
    status = StatusLine() if verbose else None

    def view(camera_image, frame, camera_pose, estimate, covariance, target, distance, kidnapped=False, note=""):
        """Show the multi-view window (fitted to its current size); True if 'q' was pressed or it was closed."""
        return show and window.show(draw_views(
            camera_image, frame, transform, warped, scale, waypoints, log, camera_pose, estimate, covariance,
            target, state, distance, kidnapped, note, window.size()))

    start = time.monotonic()
    iteration = 0
    try:
        while time.monotonic() - start < c["max_duration_s"]:
            loop_start = time.monotonic()

            # 1. Vision: Thymio every frame, all markers every N frames (camera / goal moves)
            full = iteration % c["full_detection_every"] == 0
            iteration += 1
            camera_image, frame = read_camera_frame(camera, size, stabilizer, full, c)
            if frame is not None:
                warped, transform = frame["warped"], frame["transform"]
            cv_position = pose_to_mm(frame["thymio"], scale) if frame is not None else None

            # 2. Robot sensors
            if node is not None:
                poll(client)
                speed, obst = read_wheel_speeds(node), read_prox(node)
            else:
                speed, obst = (0, 0), [0] * 5

            # 3. Kalman filter (Filtering.ipynb)
            first_measurement = not localized
            if first_measurement:
                if cv_position is None:   # no camera pose yet: wait, do not move
                    if view(camera_image, frame, None, None, None, None, None, note="waiting for the Thymio marker"):
                        break
                    await wait(client, TS - (time.monotonic() - loop_start))
                    continue
                localized = True
                x_est = np.asarray(cv_position, dtype=float).reshape(3, 1)   # start at the first camera pose
            x_est, P_est, kidnapped = kalman_filter(cv_position, speed, x_est, P_est)
            if first_measurement:
                kidnapped = False         # starting at the first camera pose is not a kidnapping
            x, y, theta = x_est.reshape(3)
            theta = float(np.arctan2(np.sin(theta), np.cos(theta)))
            pose = np.array([x, y, theta])
            if kidnapped:
                log_event(start, "Kidnapping detected, position reset to the camera", verbose)
                state, obstacle_encountered, clearance_start = local.INITIAL_STATE, False, None
                waypoints = replan(setup_frame, pose, scale, nav_config, waypoints, "kidnapping", start, verbose)
                target_index = 0

            # Goal moved (seen on a full detection) -> new path
            if full and frame is not None and frame["goal"] is not None:
                moved = np.hypot(*(pose_to_mm(frame["goal"], scale)[:2] - pose_to_mm(setup_frame["goal"], scale)[:2]))
                if moved > c["goal_moved_mm"]:
                    setup_frame = {**setup_frame, "goal": frame["goal"]}
                    waypoints = replan(setup_frame, pose, scale, nav_config, waypoints,
                                       f"goal moved {moved:.0f} mm", start, verbose)
                    target_index = 0

            # Stop when goal is reached
            distance = float(np.hypot(*(waypoints[-1] - pose[:2])))
            if distance < local.goal_tolerance:
                log_event(start, "Goal reached!", verbose)
                break

            # 4. Local navigation (Local_Navigation.ipynb), steering to the next global waypoint
            old_state = state
            state, obstacle_encountered, clearance_start = local.update_state(
                state, obst, x, y, obstacle_encountered, clearance_start)
            if old_state == local.CLEARANCE and state == local.GOAL_TRACKING and c["replan_after_avoidance"]:
                waypoints = replan(setup_frame, pose, scale, nav_config, waypoints,
                                   "after obstacle avoidance", start, verbose)
                target_index = 0
            target_index = next_target_index(pose, waypoints, target_index, c["lookahead_mm"])
            x_goal, y_goal = waypoints[target_index]
            spLeft, spRight = local.motor_commands(state, obst, x, y, theta, x_goal, y_goal, distance)
            if node is not None:
                await set_motors(node, spLeft, spRight)

            # 5. Logging / display
            log.append({
                "t": time.monotonic() - start,
                "camera": None if cv_position is None else tuple(map(float, cv_position)),
                "estimate": tuple(map(float, pose)),
                "state": state,
                "command": (spLeft, spRight),
                "kidnapped": kidnapped,
            })
            if state != previous_state:
                log_event(start, f"State changed to {state}: {local.state_names[state]}", verbose)
                previous_state = state
            if verbose:
                status.update(f"State: {local.state_names[state]} | Distance: {distance:.0f} mm | "
                              f"Left: {spLeft} | Right: {spRight} | Prox: {obst}\n"
                              + kalman_status(pose, P_est, cv_position))
            if show:
                target = (x_goal, y_goal) if state == local.GOAL_TRACKING else None
                note = "camera hidden" if cv_position is None else ""
                if view(camera_image, frame, cv_position, pose, P_est, target, distance, kidnapped, note):
                    log_event(start, "Stopped by user", verbose)
                    break

            # Control loop delay (filter period TS)
            await wait(client, TS - (time.monotonic() - loop_start))
        else:
            log_event(start, f"Time limit of {c['max_duration_s']:.0f} s reached", verbose)
    finally:
        if node is not None:
            await stop_motors(node)
        window.close()
    return log
