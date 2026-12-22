"""Measure how far readings and tracks are from the truth."""

import numpy as np

from .tracker import track

WARM_UP = 10  # steps to skip while the filter learns the target's velocity


def position_error(estimate_xy, path):
    """Distance in metres from the truth at each step."""
    return np.linalg.norm(estimate_xy - path[:, :2], axis=1)


def rms(errors):
    """Root mean square, ignoring missing values."""
    return float(np.sqrt(np.nanmean(np.square(errors))))


def readings_to_xy(readings):
    r, b = readings[:, 0], readings[:, 1]
    return np.column_stack([r * np.cos(b), r * np.sin(b)])


def compare(path, radar, dt, runs=200, seed=0, accel_sigma=10.0):
    """Average many random runs, so the result isn't down to one lucky seed.

    Returns (raw reading error, track error) in metres, both after warm-up.
    The track is scored at every step, including those the radar missed.
    """
    rng = np.random.default_rng(seed)
    raw, tracked = [], []
    for _ in range(runs):
        readings = radar.observe(path, rng)
        states, _ = track(readings, radar, dt, accel_sigma)
        raw.append(position_error(readings_to_xy(readings), path)[WARM_UP:])
        tracked.append(position_error(states[:, :2], path)[WARM_UP:])
    return rms(raw), rms(tracked)
