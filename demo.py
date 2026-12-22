"""Run the whole simulation: python demo.py

Prints an accuracy table and saves a picture to output/tracks.png.
"""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to a file, so no display is needed
import matplotlib.pyplot as plt
import numpy as np

from radar_tracker.metrics import compare, position_error, readings_to_xy
from radar_tracker.radar import Radar
from radar_tracker.targets import demo_targets
from radar_tracker.tracker import track

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
TRUTH, TRACK, READING = "#191919", "#257de0", "#f47230"


def plot(targets, radar, dt, accel_sigma, seed, filename):
    """Top row: the flight from above. Bottom row: error over time."""
    plt.rcParams.update({
        "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
        "xtick.color": MUTED, "ytick.color": MUTED, "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False,
    })
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(
        2, len(targets), figsize=(14, 7.2), height_ratios=[1.7, 1],
        sharey="row", squeeze=False, layout="constrained",
    )
    half_width = max(np.ptp(p[:, :2], axis=0).max() for p in targets.values()) / 2000 + 1

    for col, (name, path) in enumerate(targets.items()):
        readings = radar.observe(path, rng)
        xy = readings_to_xy(readings)
        states, _ = track(readings, radar, dt, accel_sigma)
        start = path[0, :2]

        top = axes[0, col]
        km = lambda points: (points - start) / 1000
        top.scatter(*km(xy).T, s=20, color=READING, alpha=0.65, linewidths=0,
                    label="Radar reading")
        top.plot(*km(path[:, :2]).T, color=TRUTH, lw=1.5, ls="--", label="True path", zorder=4)
        top.plot(*km(states[:, :2]).T, color=TRACK, lw=2, label="Tracker estimate", zorder=3)
        top.plot(0, 0, "o", color=TRUTH, ms=8, mec="white", mew=2, zorder=5)
        top.annotate("start", (0, 0), (0, 10), textcoords="offset points", ha="center")
        middle = km((path[:, :2].min(axis=0) + path[:, :2].max(axis=0)) / 2)
        top.set_xlim(middle[0] - half_width, middle[0] + half_width)
        top.set_aspect("equal", adjustable="box")
        top.set_title(name, loc="left", fontweight="bold")
        top.set_xlabel("km east of start")

        bottom = axes[1, col]
        t = np.arange(len(path)) * dt
        bottom.scatter(t, position_error(xy, path), s=20, color=READING, alpha=0.65,
                       linewidths=0)
        bottom.plot(t, position_error(states[:, :2], path), color=TRACK, lw=2)
        bottom.set_ylim(bottom=0)
        bottom.set_xlabel("seconds")

    axes[0, 0].set_ylabel("km north of start")
    axes[1, 0].set_ylabel("distance from truth (m)")
    for ax in axes.flat:
        ax.grid(color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper left", ncols=3, frameon=False)
    filename.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(filename, dpi=130)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Radar tracking simulator demo")
    parser.add_argument("--seed", type=int, default=7, help="random seed for the picture")
    parser.add_argument("--runs", type=int, default=200, help="random runs behind the table")
    parser.add_argument("--accel", type=float, default=10.0,
                        help="acceleration the tracker allows for, in m/s^2")
    parser.add_argument("--output", type=Path, default=Path("output/tracks.png"))
    args = parser.parse_args()

    targets, radar, dt = demo_targets(), Radar(), 1.0
    print(f"Typical (RMS) position error over {args.runs} random runs")
    print(f"{'Target':<10}{'Readings':>10}{'Tracker':>10}{'Reduction':>11}")
    for name, path in targets.items():
        raw, tracked = compare(path, radar, dt, args.runs, accel_sigma=args.accel)
        print(f"{name:<10}{raw:>8.0f} m{tracked:>8.0f} m{1 - tracked / raw:>11.0%}")

    plot(targets, radar, dt, args.accel, args.seed, args.output)
    print(f"Picture saved to {args.output}")


if __name__ == "__main__":
    main()
