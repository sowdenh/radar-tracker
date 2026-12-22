"""Step 3: estimate the real path from the noisy readings.

This is a Kalman filter with a constant-velocity motion model. It keeps
  state: [x, y, vx, vy], the best estimate so far
  cov:   a 4x4 covariance, how unsure it is about that estimate
"""

import numpy as np

# The radar sees position but not velocity, so H picks x and y out of the state.
H = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0]])


class KalmanTracker:
    def __init__(self, position, position_cov, accel_sigma=10.0, speed_sigma=300.0):
        """Start a track from one position reading.

        accel_sigma (m/s^2) is how much unplanned acceleration to allow for.
        The default, 10, is about the pull of the demo turns (6 to 10 m/s^2).
        Small values give smooth tracks that lag in turns; large values follow
        turns but let more noise through.
        speed_sigma (m/s) is how unsure we are about the starting velocity.
        """
        self.accel_sigma = accel_sigma
        self.state = np.array([position[0], position[1], 0.0, 0.0])
        self.cov = np.zeros((4, 4))
        self.cov[:2, :2] = position_cov
        self.cov[2:, 2:] = np.eye(2) * speed_sigma**2

    def predict(self, dt):
        """Move the estimate forward in time. Uncertainty grows."""
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        # A random acceleration a, held for dt, moves position by a*dt^2/2
        # and velocity by a*dt.
        G = np.array([[dt**2 / 2, 0], [0, dt**2 / 2], [dt, 0], [0, dt]])
        Q = G @ G.T * self.accel_sigma**2
        self.state = F @ self.state
        self.cov = F @ self.cov @ F.T + Q

    def update(self, position, position_cov):
        """Correct the estimate with a new reading. Uncertainty shrinks."""
        surprise = position - H @ self.state
        surprise_cov = H @ self.cov @ H.T + position_cov
        gain = self.cov @ H.T @ np.linalg.inv(surprise_cov)
        self.state = self.state + gain @ surprise
        # Joseph form: same answer as (I - KH)P, but stays symmetric and
        # positive when rounding errors build up.
        A = np.eye(4) - gain @ H
        self.cov = A @ self.cov @ A.T + gain @ position_cov @ gain.T


def track(readings, radar, dt, accel_sigma=10.0):
    """Run the filter over all readings of one target.

    Returns (states, covs). Rows before the first detection are NaN. When a
    reading is missed, the filter predicts and skips the update ("coasting").
    """
    states = np.full((len(readings), 4), np.nan)
    covs = np.full((len(readings), 4, 4), np.nan)
    kf = None
    for k, reading in enumerate(readings):
        if kf is not None:
            kf.predict(dt)
        if not np.isnan(reading).any():
            position, position_cov = radar.to_xy(reading)
            if kf is None:
                kf = KalmanTracker(position, position_cov, accel_sigma)
            else:
                kf.update(position, position_cov)
        if kf is not None:
            states[k], covs[k] = kf.state, kf.cov
    return states, covs
