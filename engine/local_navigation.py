
"""
Local navigation for the Thymio robot.

Three-state navigation:
    0 - GOAL TRACKING
    1 - OBSTACLE AVOIDANCE
    2 - CLEARANCE

The robot starts in GOAL TRACKING.

When an obstacle is detected, it switches to OBSTACLE AVOIDANCE.
Once the obstacle is no longer detected, the robot moves straight
ahead for 2.5 seconds (CLEARANCE).

After clearance, the runner calls select_waypoint_after_clearance()
to resume navigation 3 waypoints ahead of the closest remaining
waypoint.
"""

import numpy as np
import time


# ============================================================
# 1. PARAMETERS
# ============================================================

# --- Goal tracking ---
Kp = 80
speed0 = 90
max_speed = 150

# Angle above which the robot turns in place before moving forward
angle_threshold = np.deg2rad(25)

# Distance to the final goal required to consider it reached
goal_tolerance = 35  # pixels

# --- Obstacle avoidance ---
obstThrL = 700
obstThrH = 1500

obstSpeedGain = [6, 4, -2, -6, -8]

# --- Clearance ---
clearance_duration = 2.5  # seconds
clearance_speed = 70

# --- Waypoint selection after clearance ---
lookahead_steps = 10

# --- State machine ---
GOAL_TRACKING = 0
OBSTACLE_AVOIDANCE = 1
CLEARANCE = 2

INITIAL_STATE = GOAL_TRACKING

state_names = {
    GOAL_TRACKING: "GOAL TRACKING",
    OBSTACLE_AVOIDANCE: "OBSTACLE AVOIDANCE",
    CLEARANCE: "CLEARANCE"
}


# ============================================================
# 2. STATE MACHINE
# ============================================================

def update_state(
    state,
    obst,
    clearance_start
):
    """
    Update the navigation state.

    Parameters
    ----------
    state : int
        Current navigation state.

    obst : array-like
        Values from the five front proximity sensors.

    x, y : float
        Current robot position (unused for timed clearance).

    clearance_start : float or None
        Timestamp when clearance started.

    Returns
    -------
    state, clearance_start
    """

    if state == GOAL_TRACKING:

        # Switch to obstacle avoidance if at least
        # one sensor detects an obstacle
        if any(value > obstThrH for value in obst):

            state = OBSTACLE_AVOIDANCE

    elif state == OBSTACLE_AVOIDANCE:

        # Check whether the obstacle has disappeared
        obstacle_gone = all(
            value < obstThrL for value in obst
        )

        if obstacle_gone:

            # Start clearance phase
            state = CLEARANCE

            # Save start time
            clearance_start = time.monotonic()

    elif state == CLEARANCE:

        # Return to avoidance if an obstacle reappears
        if any(value > obstThrH for value in obst):

            state = OBSTACLE_AVOIDANCE
            clearance_start = None

        else:

            # Time elapsed since clearance started
            elapsed_time = (
                time.monotonic() - clearance_start
            )

            # Resume goal tracking after 2.5 seconds
            if elapsed_time >= clearance_duration:

                state = GOAL_TRACKING
                clearance_start = None

    return state, clearance_start


# ============================================================
# 3. WAYPOINT SELECTION AFTER CLEARANCE
# ============================================================

def select_waypoint_after_clearance(
    x,
    y,
    waypoints_px,
    waypoint_index,
    grid
):
    """
    Select a waypoint after obstacle avoidance.

    1. Find the closest remaining waypoint.
    2. Look 3 waypoints further along the global path.
    3. Check that the segment is free of known obstacles.
    4. Return the selected waypoint index.

    Returns None if no valid waypoint is found.

    Note: temporary obstacles are not added to the map.
    """

    # Current robot position
    robot_position = np.array([x, y])

    waypoints_px = np.asarray(waypoints_px)

    # Consider only remaining waypoints
    remaining_waypoints = waypoints_px[
        waypoint_index:
    ]

    if len(remaining_waypoints) == 0:
        return None

    # Calculate distances to remaining waypoints
    distances = np.linalg.norm(
        remaining_waypoints - robot_position,
        axis=1
    )

    # Find closest remaining waypoint
    closest_index = (
        waypoint_index + np.argmin(distances)
    )

    # Select a waypoint 3 steps further
    target_index = min(
        closest_index + lookahead_steps,
        len(waypoints_px) - 1
    )

    # Convert robot position to meters
    robot_m = grid.pixels_to_meters(
        robot_position
    )

    selected_waypoint = None

    # Try the lookahead waypoint and later ones
    for j in range(
        target_index,
        len(waypoints_px)
    ):

        waypoint_m = grid.pixels_to_meters(
            waypoints_px[j]
        )

        # Check known obstacles in global map
        if grid.segment_is_free(
            robot_m,
            waypoint_m
        ):

            selected_waypoint = j
            break

    return selected_waypoint


# ============================================================
# 4. MOTOR COMMANDS + MOTOR LIMITS
# ============================================================

def motor_commands(
    state,
    obst,
    x,
    y,
    theta,
    x_goal,
    y_goal,
    distance
):
    """
    Calculate motor commands for the current state.

    x_goal, y_goal:
        Coordinates of the current waypoint.

    distance:
        Distance from robot to the final goal.

    Returns:
        spLeft, spRight
    """

    if state == GOAL_TRACKING:

        # ----------------------------------------
        # GOAL TRACKING
        # ----------------------------------------

        # Desired heading toward current waypoint
        theta_goal = np.arctan2(
            y_goal - y,
            x_goal - x
        )

        # Angular error normalized to [-pi, pi]
        error = np.arctan2(
            np.sin(theta_goal - theta),
            np.cos(theta_goal - theta)
        )

        # Proportional controller
        correction = np.clip(
            Kp * error,
            -55,
            55
        )

        if abs(error) > angle_threshold:

            # Turn in place
            spLeft = correction
            spRight = -correction

        else:

            # Reduce speed near final goal
            forward_speed = (
                speed0 if distance > 100 else 40
            )

            spLeft = forward_speed + correction
            spRight = forward_speed - correction

    elif state == OBSTACLE_AVOIDANCE:

        # ----------------------------------------
        # OBSTACLE AVOIDANCE
        # ----------------------------------------

        spLeft = speed0
        spRight = speed0

        # Reactive obstacle avoidance
        for i in range(5):

            spLeft += (
                obst[i] * obstSpeedGain[i] // 100
            )

            spRight += (
                obst[i] * obstSpeedGain[4 - i] // 100
            )

    else:

        # ----------------------------------------
        # CLEARANCE
        # ----------------------------------------

        # Move straight ahead
        spLeft = clearance_speed
        spRight = clearance_speed

    # --------------------------------------------
    # MOTOR LIMITS
    # --------------------------------------------

    spLeft = int(
        np.clip(spLeft, -max_speed, max_speed)
    )

    spRight = int(
        np.clip(spRight, -max_speed, max_speed)
    )

    return spLeft, spRight
