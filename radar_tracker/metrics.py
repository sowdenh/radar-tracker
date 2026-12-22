"""Measure how far readings and tracks are from the truth."""

import numpy as np

from .multi_tracker import track_all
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


def match_tracks(tracks, paths, limit=500.0):
    """Decide which track is following which aircraft, for scoring only.

    Returns an array with a row per step and a column per aircraft, holding a
    track's index in tracks, or -1. A track must be within limit metres. An
    aircraft keeps its track while that stays true, so two tracks passing close
    together only count as swapped if they part with the wrong aircraft.
    """
    steps = len(paths[0])
    matches = np.full((steps, len(paths)), -1)
    current = {}  # aircraft -> track
    for k in range(steps):
        gaps = {
            (a, t): np.hypot(*(track.history[k][:2] - path[k, :2]))
            for a, path in enumerate(paths)
            for t, track in enumerate(tracks)
            if k in track.history
        }
        gaps = {pair: gap for pair, gap in gaps.items() if gap <= limit}
        current = {a: t for a, t in current.items() if (a, t) in gaps}
        for a, t in sorted(gaps, key=gaps.get):
            if a not in current and t not in current.values():
                current[a] = t
        for a, t in current.items():
            matches[k, a] = t
    return matches


def score_sky(sky, radar, dt, runs=50, seed=0, **settings):
    """Score the multi-aircraft tracker over many random runs.

    Returns (per_aircraft, false_tracks). per_aircraft maps each name to
      followed: share of steps after warm-up with a track on the aircraft
      error:    RMS position error of that track, in metres
      swaps:    average times per run that a different track took over
    false_tracks is the average number per run of confirmed tracks that spent
    most of their life following nothing.
    """
    rng = np.random.default_rng(seed)
    names, paths = list(sky), list(sky.values())
    followed, errors = np.zeros(len(names)), [[] for _ in names]
    swaps, false_tracks = np.zeros(len(names)), 0
    for _ in range(runs):
        tracks = track_all(radar.scan(paths, rng), radar, dt, **settings)
        matches = match_tracks(tracks, paths)
        for a, path in enumerate(paths):
            column = matches[:, a]
            followed[a] += np.mean(column[WARM_UP:] >= 0)
            errors[a] += [
                np.hypot(*(tracks[t].history[k][:2] - path[k, :2]))
                for k, t in enumerate(column)
                if t >= 0 and k >= WARM_UP
            ]
            seen = column[column >= 0]
            swaps[a] += np.count_nonzero(np.diff(seen))
        for t, track_ in enumerate(tracks):
            if np.count_nonzero(matches == t) < len(track_.history) / 2:
                false_tracks += 1
    per_aircraft = {
        name: {
            "followed": followed[a] / runs,
            "error": rms(errors[a]) if errors[a] else float("nan"),
            "swaps": swaps[a] / runs,
        }
        for a, name in enumerate(names)
    }
    return per_aircraft, false_tracks / runs
