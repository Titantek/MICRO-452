"""Extended Kalman filter, taken from Filtering.ipynb ("Global Variables", calc_speeds, kalman_filter).

State x = [x, y, theta] (mm, mm, rad) in the playground top view, input = measured Thymio wheel
speeds, measurement = camera pose (None when the camera is blocked).

Only change to the notebook logic: the sign of the angular speed (see calc_speeds).
"""

import numpy as np

# ------------------------------------------------------------------
# Global variables (Filtering.ipynb)
# ------------------------------------------------------------------
WHEEL_SEPARATION = 94
# Measured at speed 90 = speed0 of the run (camera speed on the straight drive of
# output/kalman_calibration.npz). At SPEED 150 it is 0.3144 (output/kalman_calibration_150.npz): using
# that value made the estimate fall ~7 % behind the robot while the marker was hidden.
SPEED_CONV_FACTOR = (278/(12.09-2.94))/90   # mm/s per Thymio speed unit
# 1 top-view pixel = 1 mm (DEFAULT_SIZE in computer_vision/transform.py), the runner converts to mm.
TS = 0.1
POS_ERR_KIDNAP = 100
THETA_ERR_KIDNAP = 0.1
KIDNAP_DETECTION = False   # disabled for now: every camera measurement goes through the normal update

Q_FILTER = np.diag([
    9.69030282e-03,   # x process variance: mm^2
    2.69227821e-02,   # y process variance: mm^2
    2.86146453e-06,   # heading process variance: rad^2 (0.93 deg std)
])

R_FILTER = np.diag([
    0.30**2,   # camera x variance: mm^2
    0.47**2,   # camera y variance: mm^2
    0.009075712**2,   # camera heading variance: rad^2 (0.30 deg std)
])


def initial_state():
    """Initial estimate of the notebook pipeline: x_est = 0, P_est = 1000 * I.
    The caller starts x_est at the first camera measurement (runner.run) instead, so this also works
    with KIDNAP_DETECTION off."""
    return np.zeros((3, 1)), 1000 * np.eye(3)


def calc_speeds(thymio_speed):
    left_speed, right_speed = np.asarray(thymio_speed, dtype=float) * SPEED_CONV_FACTOR
    lin_speed = (right_speed + left_speed) / 2
    # The notebook has (right_speed - left_speed). In the camera top view y points DOWN, so theta
    # grows clockwise seen from above: a right turn (left wheel faster) must increase theta.
    # This is also the convention of the Local_Navigation.ipynb controller
    # (spLeft = speed0 + Kp * error turns towards a larger theta).
    ang_speed = (left_speed - right_speed) / WHEEL_SEPARATION
    return lin_speed, ang_speed


def kalman_filter(cv_position, speed, x_est_prev, P_est_prev, dt=TS):
    """
    Estimates the current state using input sensor data and the previous state

    param cv_position: measured position from the computer vision module
    param speed: measured speed (Thymio units)
    param x_est_prev: previous state a posteriori estimation
    param P_est_prev: previous state a posteriori covariance
    param dt: time since the previous estimate (s); the loop is often slower than TS. Q_FILTER is per
              TS, so the process noise is scaled by dt / TS.

    return x_est: new a posteriori state estimation
    return P_est: new a posteriori state covariance
    return kidnapped: True if the measurement was too far from the prediction
    """
    kidnapped = False

    ## Prediction through the a priori estimate
    # estimated mean of the state
    x_prev, y_prev, theta_prev = np.asarray(x_est_prev, dtype=float).reshape(3)
    v, omega = calc_speeds(speed)

    x_est_a_priori = np.array([[x_prev + v*dt*np.cos(theta_prev + (omega*dt)/2)],
                               [y_prev + v*dt*np.sin(theta_prev + (omega*dt)/2)],
                               [theta_prev + omega*dt]])

    G = np.array([
        [1, 0, -v * dt * np.sin(theta_prev + (omega*dt)/2)],
        [0, 1, v * dt * np.cos(theta_prev + (omega*dt)/2)],
        [0, 0, 1],
    ])

    # Estimated covariance of the state
    # G P G^T propagates the previous uncertainty, Q adds the uncertainty of the motion model.
    P_est_a_priori = G @ P_est_prev @ G.T + Q_FILTER * (dt / TS)

    ## Update
    if cv_position is None:  # no cv (camera blocked), use only the speed
        x_est = x_est_a_priori
        P_est = P_est_a_priori
    else:
        H = np.array([
            [1, 0, 0],
            [0, 1, 0],
            [0, 0, 1],
        ])

        # innovation / measurement residual
        z = np.asarray(cv_position, dtype=float).reshape(3, 1)
        i = z - np.dot(H, x_est_a_priori)
        i[2, 0] = (i[2, 0] + np.pi) % (2 * np.pi) - np.pi

        position_error = np.linalg.norm(i[:2, 0])
        heading_error = abs(i[2, 0])

        if KIDNAP_DETECTION and (position_error > POS_ERR_KIDNAP or heading_error > THETA_ERR_KIDNAP):  # Could also use accelerometer in thymio
            kidnapped = True
            x_est = z
            P_est = 1000 * np.eye(3)
        else:
            # measurement prediction covariance
            S = np.dot(H, np.dot(P_est_a_priori, H.T)) + R_FILTER

            # Kalman gain (tells how much the predictions should be corrected based on the measurements)
            K = np.dot(P_est_a_priori, np.dot(H.T, np.linalg.inv(S)))

            # a posteriori estimate
            x_est = x_est_a_priori + np.dot(K, i)
            P_est = P_est_a_priori - np.dot(K, np.dot(H, P_est_a_priori))

    return x_est, P_est, kidnapped
