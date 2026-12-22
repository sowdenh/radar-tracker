"""Step 2: simulate what the radar reports about a target.

A radar measures range (distance) and bearing (angle), not x and y. Each
reading has random error, and sometimes the target is missed entirely.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Radar:
    """Made-up, round-number performance figures. Not any real system."""

    range_sigma: float = 50.0  # metres
    bearing_sigma: float = np.radians(0.3)  # radians
    detection_probability: float = 0.9
    false_alarms: float = 10.0  # average number per scan
    max_range: float = 40_000.0  # metres; false alarms appear anywhere inside

    def observe(self, path, rng):
        """Return one [range, bearing] row per path row; NaN means missed.

        Bearing is measured anticlockwise from east, in radians.
        """
        x, y = path[:, 0], path[:, 1]
        n = len(path)
        ranges = np.hypot(x, y) + rng.normal(0, self.range_sigma, n)
        bearings = np.arctan2(y, x) + rng.normal(0, self.bearing_sigma, n)
        readings = np.column_stack([ranges, bearings])
        readings[rng.random(n) >= self.detection_probability] = np.nan
        return readings

    def scan(self, paths, rng):
        """Return what the radar reports at each step, without any labels.

        Each scan is an array of [range, bearing] rows, mixing real readings
        with false alarms in random order. Nothing says which is which.
        """
        observed = np.stack([self.observe(path, rng) for path in paths], axis=1)
        scans = []
        for readings in observed:
            real = readings[~np.isnan(readings[:, 0])]
            count = rng.poisson(self.false_alarms)
            # The square root spreads points evenly over the area of a circle.
            ranges = self.max_range * np.sqrt(rng.random(count))
            bearings = rng.uniform(-np.pi, np.pi, count)
            false = np.column_stack([ranges, bearings])
            scans.append(rng.permutation(np.vstack([real, false])))
        return scans

    def to_xy(self, reading):
        """Convert one reading to an x, y position and its 2x2 covariance.

        The covariance says how uncertain the position is in each direction.
        Bearing error matters more far away: the sideways error in metres is
        range times bearing error. So the uncertainty is a stretched ellipse,
        rotated to line up with the bearing.
        """
        r, b = reading
        c, s = np.cos(b), np.sin(b)
        position = np.array([r * c, r * s])
        rotation = np.array([[c, -s], [s, c]])
        variances = np.diag([self.range_sigma**2, (r * self.bearing_sigma) ** 2])
        return position, rotation @ variances @ rotation.T
