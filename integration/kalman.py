"""Extended Kalman filter on the Thymio pose (x, y, theta), from Filtering.ipynb.

Prediction: wheel speeds (odometry). Update: camera pose (skipped when the camera is blocked).
Units: mm and rad, in the playground frame (x right, y DOWN, theta from +x towards +y).
Because y points down, theta grows clockwise seen from above, so a robot turning right
(left wheel faster) has a positive omega: omega = (v_left - v_right) / L.
"""

import numpy as np


def wrap_angle(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


class PoseEKF:
    def __init__(self, config):
        self.config = config
        self.Q = np.diag(config.q_diag)
        self.R = np.diag(config.r_diag)
        self.x = None                         # (3,) state [x, y, theta]
        self.P = None                         # (3, 3) covariance

    @property
    def initialized(self):
        return self.x is not None

    @property
    def pose(self):
        return None if self.x is None else tuple(float(v) for v in self.x)

    def reset(self, measurement):
        self.x = np.asarray(measurement, dtype=float).copy()
        self.P = self.R.copy()

    def wheel_to_motion(self, wheel_speeds):
        """Thymio speed units (left, right) -> (v mm/s, omega rad/s)."""
        left, right = np.asarray(wheel_speeds, dtype=float) * self.config.speed_conv
        return (left + right) / 2, (left - right) / self.config.wheel_separation_mm

    def predict(self, wheel_speeds, dt):
        v, omega = self.wheel_to_motion(wheel_speeds)
        x, y, theta = self.x
        mid = theta + omega * dt / 2
        self.x = np.array([x + v * dt * np.cos(mid), y + v * dt * np.sin(mid), wrap_angle(theta + omega * dt)])
        G = np.array([[1, 0, -v * dt * np.sin(mid)],
                      [0, 1, v * dt * np.cos(mid)],
                      [0, 0, 1]])
        # Q is given for the nominal period ts; scale it with the real time step.
        self.P = G @ self.P @ G.T + self.Q * (dt / self.config.ts)

    def update(self, measurement):
        """Camera correction (H = identity). Returns True if the robot was kidnapped
        (measurement far from the prediction): the state is then reset to the measurement."""
        z = np.asarray(measurement, dtype=float)
        innovation = z - self.x
        innovation[2] = wrap_angle(innovation[2])
        if (np.linalg.norm(innovation[:2]) > self.config.kidnap_position_mm
                or abs(innovation[2]) > self.config.kidnap_heading_rad):
            self.reset(z)
            return True
        S = self.P + self.R
        K = self.P @ np.linalg.inv(S)
        self.x = self.x + K @ innovation
        self.x[2] = wrap_angle(self.x[2])
        self.P = (np.eye(3) - K) @ self.P
        return False

    def step(self, measurement, wheel_speeds, dt):
        """One filter iteration. measurement = camera (x, y, theta) or None. Returns kidnapped."""
        if not self.initialized:
            if measurement is None:
                return False
            self.reset(measurement)
            return False
        self.predict(wheel_speeds, dt)
        return False if measurement is None else self.update(measurement)
