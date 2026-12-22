# Radar tracking simulator

Simulates aircraft, a noisy radar watching them, and a Kalman filter that
estimates where each aircraft really is. The physics is textbook and the radar
figures are made up; nothing here models a real system.

## Run it

Needs Python 3.11 or newer.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python demo.py
python -m pytest
```

`demo.py` prints an accuracy table and saves `output/tracks.png`.
Try `python demo.py --accel 0.5` and `--accel 40` to see the main tuning
trade-off: smooth tracks that lag in turns, or responsive but noisier ones.

## How it fits together

| File | Job |
| --- | --- |
| `radar_tracker/targets.py` | True flight paths |
| `radar_tracker/radar.py` | Noisy range and bearing readings, with misses |
| `radar_tracker/tracker.py` | Kalman filter |
| `radar_tracker/metrics.py` | Error compared with the truth |
| `demo.py` | Table and picture |
| `tests/` | Checks for each part |

## Limits

- Two dimensions, one radar at the origin.
- Each target is tracked separately, and the tracker is told which reading
  belongs to which target. Real systems must work that out (data association).
- No false alarms.
- The motion model assumes near-constant velocity, so error rises in turns.
