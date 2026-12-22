"""Step 6: track many aircraft when nothing says which reading is whose.

Each scan is a mix of real readings and false alarms. For every scan:
  1. Predict where each known track should be now.
  2. Pair readings with tracks, closest match first.
  3. Update the tracks that got a reading. The others coast.
  4. Start a tentative track from every reading left over.
  5. Confirm tracks that keep getting readings, and drop those that don't.
"""

from dataclasses import dataclass, field

import numpy as np

from .tracker import H, KalmanTracker

# A real reading lands inside this limit 99% of the time (the chi-squared
# distribution with 2 degrees of freedom, one each for x and y).
GATE = 9.21


@dataclass
class Track:
    """One suspected aircraft."""

    kf: KalmanTracker
    age: int = 1  # scans since it started, including the first
    hits: int = 1  # scans in which it got a reading
    misses_in_a_row: int = 0
    confirmed: bool = False
    history: dict = field(default_factory=dict)  # step -> state, once confirmed


def match_scores(kf, positions, covs):
    """Score every reading against one track. Lower is better, inf is no match.

    The distance is measured in units of expected error, so 500 m can be a good
    match for an uncertain track and a bad one for a precise track.
    """
    surprise = positions - kf.state[:2]
    surprise_cov = H @ kf.cov @ H.T + covs
    scaled = np.linalg.solve(surprise_cov, surprise[:, :, None])[:, :, 0]
    distance = np.sum(surprise * scaled, axis=1)
    # The log term stops a very uncertain track, which is "close" to
    # everything, from taking readings that fit a precise track well.
    score = distance + np.log(np.linalg.det(surprise_cov))
    return np.where(distance <= GATE, score, np.inf)


def pair_up(tracks, positions, covs):
    """Pair tracks with readings, best score first. Each is used at most once.

    Confirmed tracks choose before tentative ones. Returns {track: reading},
    both as indexes.
    """
    pairs, taken = {}, set()
    if not len(positions):
        return pairs
    scores = [match_scores(track.kf, positions, covs) for track in tracks]
    options = sorted(
        (not track.confirmed, scores[t][r], t, r)
        for t, track in enumerate(tracks)
        for r in np.flatnonzero(np.isfinite(scores[t]))
    )
    for _, _, t, r in options:
        if t not in pairs and r not in taken:
            pairs[t] = r
            taken.add(r)
    return pairs


def track_all(scans, radar, dt, accel_sigma=10.0, confirm_hits=4,
              confirm_scans=6, drop_after=5):
    """Follow every aircraft in a list of scans. Returns the confirmed tracks.

    A tentative track is confirmed once it has confirm_hits readings within
    its first confirm_scans scans, and dropped if it can't get there. A
    confirmed track is dropped after drop_after misses in a row.
    """
    live, confirmed = [], []
    for k, scan in enumerate(scans):
        converted = [radar.to_xy(reading) for reading in scan]
        positions = np.array([p for p, _ in converted]).reshape(-1, 2)
        covs = np.array([c for _, c in converted]).reshape(-1, 2, 2)

        for track in live:
            track.kf.predict(dt)
            track.age += 1
        pairs = pair_up(live, positions, covs)

        for t, track in enumerate(live):
            if t in pairs:
                track.kf.update(positions[pairs[t]], covs[pairs[t]])
                track.hits += 1
                track.misses_in_a_row = 0
            else:
                track.misses_in_a_row += 1
            if not track.confirmed and track.hits >= confirm_hits:
                track.confirmed = True
                confirmed.append(track)

        live = [t for t in live if _keep(t, confirm_hits, confirm_scans, drop_after)]
        used = set(pairs.values())
        live += [
            Track(KalmanTracker(positions[r], covs[r], accel_sigma))
            for r in range(len(positions))
            if r not in used
        ]
        for track in live:
            if track.confirmed:
                track.history[k] = track.kf.state
    return confirmed


def _keep(track, confirm_hits, confirm_scans, drop_after):
    if track.confirmed:
        return track.misses_in_a_row < drop_after
    scans_left = confirm_scans - track.age
    return track.hits + scans_left >= confirm_hits
