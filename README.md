# Radar tracking simulator

Simulates aircraft and a noisy radar watching them, then works out where each
aircraft really is. The radar's readings are unlabelled and mixed with false
alarms, so the tracker also has to decide which reading belongs to which
aircraft. The physics is textbook and the radar figures are made up; nothing
here models a real system.

![Left: 1,742 radar readings, mostly false alarms. Right: the five tracks found in them.](docs/busy_sky.png)

Over 200 random runs with about 10 false alarms per scan, the tracker followed
all five aircraft at least 99.9% of the time after a 10 second warm-up, with a
typical error of 60 to 80 m and no false tracks.

## Run it

Needs Python 3.11 or newer.

```
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python demo.py
python demo_busy_sky.py
python -m pytest
```

`demo.py` tracks three aircraft one at a time, with labelled readings. It
prints an accuracy table and saves `output/tracks.png`.
Try `python demo.py --accel 0.5` and `--accel 40` to see the main tuning
trade-off: smooth tracks that lag in turns, or responsive but noisier ones.

`demo_busy_sky.py` tracks five aircraft together among false alarms and saves
`output/busy_sky.png`. Try `python demo_busy_sky.py --false-alarms 50`.

## How it fits together

| File | Job |
| --- | --- |
| `radar_tracker/targets.py` | True flight paths |
| `radar_tracker/radar.py` | Noisy range and bearing readings, with misses and false alarms |
| `radar_tracker/tracker.py` | Kalman filter for one aircraft |
| `radar_tracker/multi_tracker.py` | Matches readings to aircraft, starts and drops tracks |
| `radar_tracker/metrics.py` | Error compared with the truth |
| `demo.py`, `demo_busy_sky.py` | Tables and pictures |
| `tests/` | Checks for each part |

## Limits

- Two dimensions, one radar at the origin.
- Readings are matched closest first, one scan at a time. Aircraft flying side
  by side could still be confused; methods that weigh several possible matches
  at once handle that better.
- False alarms are spread evenly. Real clutter gathers around things like hills
  and weather.
- The motion model assumes near-constant velocity, so error rises in turns.
