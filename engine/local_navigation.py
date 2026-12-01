"""Local navigation, taken from Local_Navigation.ipynb ("the code with everything put together").

Same parameters, state machine (C) and motor commands (D, E) as the notebook. Only difference:
the point the robot steers to in GOAL TRACKING is the current waypoint of the global path
(the runner gives it as x_goal, y_goal) instead of the goal marker itself.
"""

import numpy as np

# ============================================================
# 1. PARAMETERS
# ============================================================

# --- Goal tracking ---
Kp = 80                             # Gain du contrôleur proportionnel
speed0 = 90                         # Vitesse de base des roues
max_speed = 150                     # Valeur maximale autorisée pour chaque commande moteur

angle_threshold = np.deg2rad(25)    # Si le robot est mal orienté, il commence par tourner sur place
goal_tolerance = 35  # pixels       la distance entre le robot et le goal à laquelle il considère l'avoir atteint

# --- Obstacle avoidance ---
obstThrL = 10                       # Seuil pour considérer que l'obstacle a disparu
obstThrH = 20                       # Seuil pour considérer qu'un obstacle est détecté

obstSpeedGain = [6, 4, -2, -6, -8]

# --- Clearance ---
clearance_distance = 150  # pixels  la distance que le robot doit parcourir après avoir tourné pour éviter un obstacle
clearance_speed = 70                # la vitesse à laquelle le robot part tout droit après avoir évité l'obstacle

# --- State machine ---
# 0 = Goal tracking
# 1 = Obstacle avoidance
# 2 = Clearance
GOAL_TRACKING, OBSTACLE_AVOIDANCE, CLEARANCE = 0, 1, 2
INITIAL_STATE = 1                   # as in the notebook: goes to 0 at once if there is no obstacle

state_names = {
    0: "GOAL TRACKING",
    1: "OBSTACLE AVOIDANCE",
    2: "CLEARANCE"
}


# ============================================================
# C. STATE MACHINE
# ============================================================

def update_state(state, obst, x, y, obstacle_encountered, clearance_start):
    """One step of the notebook state machine.
    obst = five front proximity sensors. Returns (state, obstacle_encountered, clearance_start)."""

    if state == 0:
        # GOAL TRACKING

        # Switch to avoidance if obstacle detected
        if any(value > obstThrH for value in obst):
            state = 1
            obstacle_encountered = True

    elif state == 1:
        # OBSTACLE AVOIDANCE

        # Register obstacle detection
        if any(value > obstThrH for value in obst):
            obstacle_encountered = True

        # Check if obstacle is no longer detected
        obstacle_gone = all(value < obstThrL for value in obst)

        if obstacle_gone:
            if obstacle_encountered:
                # Start clearance phase
                state = 2
                # Store current robot position
                clearance_start = (x, y)
            else:
                # No obstacle at initialization
                state = 0

    elif state == 2:
        # CLEARANCE

        # If an obstacle reappears, avoid it
        if any(value > obstThrH for value in obst):
            state = 1
        else:
            # Distance traveled since clearance started
            distance_cleared = np.hypot(x - clearance_start[0], y - clearance_start[1])

            # Resume goal tracking after clearance
            if distance_cleared >= clearance_distance:
                state = 0
                obstacle_encountered = False
                clearance_start = None

    return state, obstacle_encountered, clearance_start


# ============================================================
# D. MOTOR COMMANDS  +  E. MOTOR LIMITS
# ============================================================

def motor_commands(state, obst, x, y, theta, x_goal, y_goal, distance):
    """(spLeft, spRight) for the current state, limited to +-max_speed.
    (x_goal, y_goal) = point to steer to, distance = distance to the final goal."""

    if state == 0:
        # GOAL TRACKING

        # Desired heading
        theta_goal = np.arctan2(y_goal - y, x_goal - x)

        # Angular error normalized to [-pi, pi]
        error = np.arctan2(np.sin(theta_goal - theta), np.cos(theta_goal - theta))

        # Proportional controller
        correction = np.clip(Kp * error, -55, 55)

        # Turn in place if heading error is large
        if abs(error) > angle_threshold:
            spLeft = correction
            spRight = -correction
        else:
            # Reduce speed near goal
            forward_speed = speed0 if distance > 100 else 40
            spLeft = forward_speed + correction
            spRight = forward_speed - correction

    elif state == 1:
        # OBSTACLE AVOIDANCE
        spLeft = speed0
        spRight = speed0
        for i in range(5):
            spLeft += obst[i] * obstSpeedGain[i] // 100
            spRight += obst[i] * obstSpeedGain[4 - i] // 100

    else:
        # CLEARANCE: move straight ahead before returning to goal tracking
        spLeft = clearance_speed
        spRight = clearance_speed

    # Motor limits
    spLeft = int(np.clip(spLeft, -max_speed, max_speed))
    spRight = int(np.clip(spRight, -max_speed, max_speed))
    return spLeft, spRight
