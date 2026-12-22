"""Track five aircraft among false alarms: python demo_busy_sky.py

Prints an accuracy table and saves a picture to output/busy_sky.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, so no display is needed
import matplotlib.pyplot as plt
import numpy as np

from radar_tracker.metrics import readings_to_xy, score_sky
from radar_tracker.multi_tracker import track_all
from radar_tracker.radar import Radar
from radar_tracker.targets import busy_sky

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
READING, TRACK = "#f47230", "#257de0"


def plot(sky, radar, dt, seed, filename):
    """Left: everything the radar reported. Right: what the tracker made of it."""
    plt.rcParams.update({
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    scans = radar.scan(list(sky.values()), np.random.default_rng(seed))
    tracks = track_all(scans, radar, dt)
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(14, 7.4), sharex=True, sharey=True, layout="constrained")

    points = readings_to_xy(np.vstack(scans)) / 1000
    left.scatter(*points.T, s=7, color=READING, alpha=0.6, linewidths=0)
    left.set_title(f"What the radar reports: {len(points):,} unlabelled readings",
                   loc="left", fontweight="bold")

    for path in sky.values():
        right.plot(*path[:, :2].T / 1000, color=INK, lw=1.2, ls="--", zorder=4)
    for number, track in enumerate(tracks, start=1):
        states = np.array(list(track.history.values())) / 1000
        right.plot(states[:, 0], states[:, 1], color=TRACK, lw=3, zorder=3)
        right.annotate(f"Track {number}", states[0, :2], (-6, 6),
                       textcoords="offset points", ha="right", zorder=5)
    right.plot([], [], color=INK, lw=1.2, ls="--", label="True path")
    right.plot([], [], color=TRACK, lw=3, label="Tracker estimate")
    right.legend(loc="lower right", frameon=False)
    right.set_title(f"What the tracker finds: {len(tracks)} tracks",
                    loc="left", fontweight="bold")

    left.set_ylabel("km north of radar")
    for ax in (left, right):
        ax.plot(0, 0, "^", color=INK, ms=8)
        ax.annotate("radar", (0, 0), (0, -16), textcoords="offset points", ha="center")
        ax.set_aspect("equal")
        ax.set_xlabel("km east of radar")
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=110)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Busy sky tracking demo")
    parser.add_argument("--seed", type=int, default=7, help="random seed for the picture")
    parser.add_argument("--runs", type=int, default=50, help="random runs behind the table")
    parser.add_argument("--false-alarms", type=float, default=10.0,
                        help="average false alarms per scan")
    parser.add_argument("--output", type=Path, default=Path("output/busy_sky.png"))
    args = parser.parse_args()

    sky, radar, dt = busy_sky(), Radar(false_alarms=args.false_alarms), 1.0
    results, false_tracks = score_sky(sky, radar, dt, args.runs)
    print(f"{args.runs} random runs, about {args.false_alarms:g} false alarms per scan")
    print(f"{'Aircraft':<12}{'Followed':>10}{'Error':>10}{'Swaps per run':>15}")
    for name, r in results.items():
        print(f"{name:<12}{r['followed']:>10.1%}{r['error']:>8.0f} m{r['swaps']:>15.2f}")
    print(f"False tracks per run: {false_tracks:.2f}")

    plot(sky, radar, dt, args.seed, args.output)
    print(f"Picture saved to {args.output}")


if __name__ == "__main__":
    main()
