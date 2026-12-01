"""Main loop: vision -> Kalman filter -> global path + local avoidance -> Thymio motors."""

import dataclasses
import time

import cv2
import numpy as np

import computer_vision as vision
import global_navigation as nav

from .controller import AVOIDANCE, CLEARANCE, GOAL_TRACKING, STATE_NAMES, LocalAvoidance, PathFollower
from .kalman import PoseEKF
from .thymio import sleep

WINDOW = "Thymio navigation"


class Units:
    """Top-view pixels <-> playground mm (scales taken from the navigation config)."""

    def __init__(self, image_size, nav_config):
        width, height = image_size
        self.mm_per_px = np.array([nav_config.arena_width_m * 1000 / width,
                                   nav_config.arena_height_m * 1000 / height])

    def pose_to_mm(self, pose):
        if pose is None:
            return None
        x, y, theta = pose
        sx, sy = self.mm_per_px
        return np.array([x * sx, y * sy, np.arctan2(np.sin(theta) * sy, np.cos(theta) * sx)])

    def pose_to_px(self, pose):
        x, y, theta = pose
        sx, sy = self.mm_per_px
        return float(x / sx), float(y / sy), float(np.arctan2(np.sin(theta) / sy, np.cos(theta) / sx))

    def points_to_px(self, points_mm):
        return np.asarray(points_mm, dtype=float) / self.mm_per_px


def plan_from(setup_frame, pose_px, nav_config):
    """Global path (in mm) from `pose_px` to the goal of `setup_frame`, using its obstacles.
    Returns (plan, waypoints_mm). Raises ValueError if no path exists."""
    frame = dataclasses.replace(setup_frame, thymio=pose_px)
    plan = nav.plan_path(frame, nav_config)
    return plan, plan.waypoints * 1000.0


@dataclasses.dataclass
class LogEntry:
    t: float
    camera: tuple            # measured pose (mm) or None
    estimate: tuple          # filtered pose (mm)
    state: int
    command: tuple           # (left, right) sent to the motors
    kidnapped: bool


def _draw(warped, units, follower, camera_pose, estimate, target, state, distance, note):
    image = warped.copy()
    path = np.round(units.points_to_px(follower.waypoints)).astype(np.int32)
    cv2.polylines(image, [path], False, (0, 180, 0), 3, cv2.LINE_AA)
    cv2.circle(image, tuple(np.round(units.points_to_px(follower.goal)).astype(int)), 12, (0, 160, 0), -1)
    if target is not None:
        cv2.circle(image, tuple(np.round(units.points_to_px(target)).astype(int)), 8, (0, 200, 255), -1)
    if camera_pose is not None:
        vision.draw_pose(image, units.pose_to_px(camera_pose), "camera", (255, 0, 0))
    if estimate is not None:
        vision.draw_pose(image, units.pose_to_px(estimate), "kalman", (200, 0, 200))
    text = f"{STATE_NAMES[state]} | goal {distance:.0f} mm" + (f" | {note}" if note else "")
    vision.draw_label(image, text, (10, 10), color=(0, 0, 0))
    scale = min(1000 / image.shape[1], 1.0)
    return cv2.resize(image, None, fx=scale, fy=scale) if scale < 1 else image


async def run(camera, setup_frame, nav_config, config, thymio=None, show=True, verbose=True):
    """Drive the Thymio to the goal of `setup_frame` (an analysed frame with obstacles).

    thymio = None: dry run, nothing is sent (move the robot by hand to test the tracking).
    Stops when the goal is reached, after config.max_duration_s, or on 'q' in the window.
    Returns the list of LogEntry.
    """
    c = config
    size = setup_frame.warped.shape[1::-1]
    units = Units(size, nav_config)
    if setup_frame.thymio is None or setup_frame.goal is None:
        raise ValueError("The setup frame must contain the Thymio and the goal")
    _, waypoints = plan_from(setup_frame, setup_frame.thymio, nav_config)

    follower = PathFollower(waypoints, c)
    avoidance = LocalAvoidance(c)
    ekf = PoseEKF(c)
    stabilizer = vision.TransformStabilizer(size=size)
    stabilizer.update(setup_frame.markers)
    goal_px = setup_frame.goal
    log = []

    def log_event(message):
        if verbose:
            print(f"\n[{time.monotonic() - start:6.1f} s] {message}")

    def replan(pose_mm, reason):
        try:
            _, new_waypoints = plan_from(setup_frame, units.pose_to_px(pose_mm), nav_config)
        except ValueError as error:
            log_event(f"Replanning ({reason}) failed, keeping the old path: {error}")
            return
        follower.set_path(new_waypoints)
        log_event(f"Replanned ({reason})")

    start = last = time.monotonic()
    warped = setup_frame.warped
    previous_state = None
    iteration = 0
    try:
        while time.monotonic() - start < c.max_duration_s:
            loop_start = time.monotonic()

            # 1. Vision: Thymio (every frame) and all markers (every N frames, for camera / goal moves)
            full = iteration % c.full_detection_every == 0
            iteration += 1
            ids = vision.ALL_MARKER_IDS if full else (vision.THYMIO_ID,)
            try:
                frame = vision.analyse_frame(camera.read(), size=size, stabilizer=stabilizer,
                                             find_obstacles=False, marker_ids=ids,
                                             heading_offset=c.heading_offset)
                warped = frame.warped
            except ValueError:
                frame = None
            measurement = units.pose_to_mm(frame.thymio) if frame is not None else None

            # 2. Robot sensors
            if thymio is not None:
                thymio.poll()
                wheel_speeds, prox = thymio.wheel_speeds(), thymio.prox()
            else:
                wheel_speeds, prox = (0, 0), [0] * 5

            # 3. Kalman filter
            now = time.monotonic()
            dt, last = now - last, now
            kidnapped = ekf.step(measurement, wheel_speeds, dt)
            if not ekf.initialized:
                note = "waiting for the Thymio marker"
                if show:
                    cv2.imshow(WINDOW, _draw(warped, units, follower, None, None, None,
                                             avoidance.state, np.nan, note))
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                await sleep(thymio, c.ts - (time.monotonic() - loop_start))
                continue
            pose = np.array(ekf.pose)
            if kidnapped:
                log_event("Kidnapping detected, position reset to the camera")
                avoidance = LocalAvoidance(c)
                replan(pose, "kidnapping")

            # Goal moved (seen on a full detection) -> new path
            if frame is not None and frame.goal is not None and full:
                moved = np.hypot(*(units.pose_to_mm(frame.goal)[:2] - units.pose_to_mm(goal_px)[:2]))
                if moved > c.goal_moved_mm:
                    goal_px = frame.goal
                    setup_frame = dataclasses.replace(setup_frame, goal=goal_px)
                    replan(pose, f"goal moved {moved:.0f} mm")

            if follower.goal_reached(pose):
                log_event("Goal reached!")
                break

            # 4. Local avoidance state machine + motor command
            state = avoidance.update(prox, pose)
            if avoidance.just_cleared and c.replan_after_avoidance:
                replan(pose, "after obstacle avoidance")
            target = None
            if state == GOAL_TRACKING:
                target = follower.target(pose)
                left, right = follower.command(pose)
            elif state == AVOIDANCE:
                left, right = avoidance.avoidance_command(prox)
            else:
                left, right = avoidance.clearance_command()
            left = int(np.clip(left, -c.max_speed, c.max_speed))
            right = int(np.clip(right, -c.max_speed, c.max_speed))
            if thymio is not None:
                await thymio.set_motors(left, right)

            # 5. Logging / display
            log.append(LogEntry(now - start, None if measurement is None else tuple(map(float, measurement)),
                                tuple(map(float, pose)), state, (left, right), kidnapped))
            if state != previous_state:
                log_event(f"State: {STATE_NAMES[state]}")
                previous_state = state
            distance = follower.distance_to_goal(pose)
            if verbose:
                print(f"\r{STATE_NAMES[state]:<18} | goal {distance:6.0f} mm | motors {left:4d} {right:4d}"
                      f" | prox {prox} | camera {'ok ' if measurement is not None else 'LOST'}   ", end="")
            if show:
                note = "camera hidden" if measurement is None else ""
                cv2.imshow(WINDOW, _draw(warped, units, follower, measurement, pose, target,
                                         state, distance, note))
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    log_event("Stopped by user")
                    break

            await sleep(thymio, c.ts - (time.monotonic() - loop_start))
        else:
            log_event(f"Time limit of {c.max_duration_s:.0f} s reached")
    finally:
        if thymio is not None:
            await thymio.stop()
        if show:
            cv2.destroyWindow(WINDOW)
            cv2.waitKey(1)
    return log
