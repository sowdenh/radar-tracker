import numpy as np
import pytest

from radar_tracker.metrics import compare
from radar_tracker.radar import Radar
from radar_tracker.targets import demo_targets, fly
from radar_tracker.tracker import KalmanTracker, track

PERFECT = Radar(range_sigma=1e-3, bearing_sigma=1e-9, detection_probability=1.0)


# Step 1: targets

def test_straight_flight():
    path = fly((0, 0), (100, 50), np.zeros(10), dt=1.0)
    assert path[-1] == pytest.approx([1000, 500, 100, 50])


def test_turn_changes_heading_but_not_speed():
    path = fly((0, 0), (200, 0), np.full(30, 3.0), dt=1.0)  # 90 degrees left
    assert path[-1, 2:] == pytest.approx([0, 200], abs=1e-6)
    radius = 200 / np.radians(3)
    assert path[-1, :2] == pytest.approx([radius, radius])


# Step 2: radar

def test_reading_converts_back_to_position():
    path = fly((-3000, 4000), (0, 0), np.zeros(1), dt=1.0)
    reading = PERFECT.observe(path, np.random.default_rng(0))[0]
    position, _ = PERFECT.to_xy(reading)
    assert position == pytest.approx([-3000, 4000], abs=0.1)


def test_noise_and_miss_rate_match_settings():
    radar = Radar()
    path = np.tile([20_000.0, 0, 0, 0], (50_000, 1))
    readings = radar.observe(path, np.random.default_rng(0))
    assert np.isnan(readings[:, 0]).mean() == pytest.approx(0.1, abs=0.01)
    assert np.nanstd(readings[:, 0]) == pytest.approx(radar.range_sigma, rel=0.03)
    assert np.nanstd(readings[:, 1]) == pytest.approx(radar.bearing_sigma, rel=0.03)


def test_position_covariance_matches_scatter():
    radar = Radar(detection_probability=1.0)
    path = np.tile([15_000.0, 20_000.0, 0, 0], (50_000, 1))
    readings = radar.observe(path, np.random.default_rng(1))
    points = np.array([radar.to_xy(r)[0] for r in readings])
    _, predicted = radar.to_xy((25_000.0, np.arctan2(20_000, 15_000)))
    assert np.cov(points.T) == pytest.approx(predicted, rel=0.05)


# Step 3: tracker

def test_learns_velocity_it_never_measures():
    path = fly((10_000, 5_000), (-150, 80), np.zeros(30), dt=1.0)
    readings = PERFECT.observe(path, np.random.default_rng(0))
    states, _ = track(readings, PERFECT, dt=1.0)
    assert states[-1, 2:] == pytest.approx([-150, 80], abs=1.0)


def test_predict_grows_and_update_shrinks_uncertainty():
    kf = KalmanTracker(np.zeros(2), np.eye(2) * 100)
    before = np.trace(kf.cov[:2, :2])
    kf.predict(1.0)
    grown = np.trace(kf.cov[:2, :2])
    kf.update(np.zeros(2), np.eye(2) * 100)
    assert grown > before
    assert np.trace(kf.cov[:2, :2]) < grown


def test_coasts_through_missed_readings():
    path = fly((10_000, 5_000), (-150, 80), np.zeros(40), dt=1.0)
    readings = PERFECT.observe(path, np.random.default_rng(0))
    readings[25:30] = np.nan
    states, covs = track(readings, PERFECT, dt=1.0)
    assert states[29, :2] == pytest.approx(path[29, :2], abs=10)
    assert covs[29, 0, 0] > covs[24, 0, 0]


def test_handles_missed_start_and_no_detections():
    path = fly((10_000, 0), (100, 0), np.zeros(9), dt=1.0)
    readings = PERFECT.observe(path, np.random.default_rng(0))
    readings[:3] = np.nan
    states, _ = track(readings, PERFECT, dt=1.0)
    assert np.isnan(states[:3]).all() and not np.isnan(states[3:]).any()
    states, _ = track(np.full((10, 2), np.nan), PERFECT, dt=1.0)
    assert np.isnan(states).all()


@pytest.mark.parametrize("name", ["Straight", "One turn", "Weaving"])
def test_tracking_beats_raw_readings(name):
    raw, tracked = compare(demo_targets()[name], Radar(), dt=1.0, runs=50)
    assert tracked < raw


def test_filter_is_honest_about_its_uncertainty():
    """On motion that matches its model, error should agree with covariance.

    The squared error divided by the covariance (called NEES) should average
    4, the number of values in the state.
    """
    rng = np.random.default_rng(2)
    radar, dt, accel = Radar(), 1.0, 5.0
    scores = []
    for _ in range(300):
        path = np.zeros((40, 4))
        path[0] = [20_000, 10_000, *rng.normal(0, 300, 2)]
        for k in range(1, 40):
            a = rng.normal(0, accel, 2)
            path[k, :2] = path[k - 1, :2] + path[k - 1, 2:] * dt + a * dt**2 / 2
            path[k, 2:] = path[k - 1, 2:] + a * dt
        states, covs = track(radar.observe(path, rng), radar, dt, accel)
        e = states[-1] - path[-1]
        scores.append(e @ np.linalg.solve(covs[-1], e))
    assert np.mean(scores) == pytest.approx(4.0, abs=0.5)
