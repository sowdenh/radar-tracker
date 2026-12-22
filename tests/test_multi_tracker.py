import numpy as np
import pytest

from radar_tracker.metrics import match_tracks, score_sky
from radar_tracker.multi_tracker import Track, pair_up, track_all
from radar_tracker.radar import Radar
from radar_tracker.targets import busy_sky, fly
from radar_tracker.tracker import KalmanTracker

PRECISE = np.eye(2) * 50.0**2


def make_track(x, y, confirmed=True):
    return Track(KalmanTracker(np.array([x, y]), PRECISE), confirmed=confirmed)


def fake_track(path):
    track = make_track(0.0, 0.0)
    track.history = dict(enumerate(path))
    return track


# Radar scans

def test_scan_mixes_real_readings_with_false_alarms():
    radar = Radar(false_alarms=10)
    path = np.tile([20_000.0, 0, 0, 0], (5_000, 1))
    scans = radar.scan([path, path], np.random.default_rng(0))
    # Two aircraft seen 90% of the time, plus 10 false alarms.
    assert np.mean([len(s) for s in scans]) == pytest.approx(11.8, abs=0.2)


def test_false_alarms_spread_evenly_over_the_area():
    radar = Radar(detection_probability=0, false_alarms=20)
    path = np.zeros((2_000, 4))
    ranges = np.vstack(radar.scan([path], np.random.default_rng(0)))[:, 0]
    assert ranges.max() <= radar.max_range
    # Half the radius covers a quarter of the area.
    assert np.mean(ranges < radar.max_range / 2) == pytest.approx(0.25, abs=0.01)


# Pairing

def test_pairs_each_track_with_its_own_reading():
    tracks = [make_track(0.0, 0.0), make_track(10_000.0, 0.0)]
    readings = np.array([[10_020.0, 10.0], [5.0, -30.0]])
    assert pair_up(tracks, readings, np.array([PRECISE] * 2)) == {0: 1, 1: 0}


def test_ignores_readings_too_far_away():
    readings = np.array([[5_000.0, 0.0]])
    assert pair_up([make_track(0.0, 0.0)], readings, np.array([PRECISE])) == {}


def test_reading_is_used_once_and_confirmed_track_chooses_first():
    tracks = [make_track(0.0, 0.0, confirmed=False), make_track(60.0, 0.0)]
    readings = np.array([[0.0, 0.0]])
    assert pair_up(tracks, readings, np.array([PRECISE])) == {1: 0}


def test_handles_scans_with_no_readings():
    assert track_all([np.empty((0, 2))] * 5, Radar(), dt=1.0) == []


# Starting and dropping tracks

def test_track_is_confirmed_then_dropped_when_readings_stop():
    radar = Radar(detection_probability=1.0, false_alarms=0)
    path = fly((10_000, 5_000), (-150, 80), np.zeros(40), dt=1.0)
    scans = radar.scan([path], np.random.default_rng(0))
    scans[20:] = [np.empty((0, 2))] * len(scans[20:])
    tracks = track_all(scans, radar, dt=1.0, confirm_hits=4, drop_after=5)
    assert len(tracks) == 1
    # Confirmed on the 4th reading; coasts for 4 scans and is dropped on the 5th.
    assert (min(tracks[0].history), max(tracks[0].history)) == (3, 23)


def test_false_alarms_alone_rarely_make_a_track():
    radar = Radar(detection_probability=0, false_alarms=10)
    path = np.zeros((1_000, 4))
    scans = radar.scan([path], np.random.default_rng(0))
    assert len(track_all(scans, radar, dt=1.0)) <= 2


# Scoring

def test_scoring_counts_a_swap_when_tracks_part_with_the_wrong_aircraft():
    a = fly((0, 0), (200, 100), np.zeros(40), dt=1.0)
    b = fly((0, 4_000), (200, -100), np.zeros(40), dt=1.0)
    right = match_tracks([fake_track(a), fake_track(b)], [a, b])
    assert (right == [0, 1]).all()

    swapped = [fake_track(np.vstack([a[:20], b[20:]])),
               fake_track(np.vstack([b[:20], a[20:]]))]
    matches = match_tracks(swapped, [a, b])
    assert list(matches[0]) == [0, 1] and list(matches[-1]) == [1, 0]


def test_scoring_ignores_a_track_far_from_every_aircraft():
    a = fly((0, 0), (200, 0), np.zeros(10), dt=1.0)
    assert (match_tracks([fake_track(a + 5_000)], [a]) == -1).all()


# The whole thing

def test_follows_every_aircraft_through_false_alarms():
    results, false_tracks = score_sky(busy_sky(), Radar(), dt=1.0, runs=10)
    for name, result in results.items():
        assert result["followed"] > 0.95, name
        assert result["error"] < 110, name
        assert result["swaps"] <= 0.3, name
    assert false_tracks <= 0.3
