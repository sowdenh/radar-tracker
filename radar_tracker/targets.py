"""Step 1: simulate where each aircraft really is (the "truth").

Positions are in metres, with the radar at (0, 0), x pointing east and
y pointing north. A path is an array with one row per time step:
[x, y, vx, vy].
"""

import numpy as np


def fly(position, velocity, turn_rates_deg, dt):
    """Fly at constant speed, turning by the given rate at each step.

    turn_rates_deg holds one turn rate per step, in degrees per second.
    Zero means straight ahead and a positive rate turns left. The result has
    one more row than turn_rates_deg, because it includes the start.
    """
    x, y = position
    vx, vy = velocity
    path = [(x, y, vx, vy)]
    for rate in np.radians(turn_rates_deg):
        if rate == 0:
            x += vx * dt
            y += vy * dt
        else:
            # Exact motion along a circular arc.
            s, c = np.sin(rate * dt), np.cos(rate * dt)
            x += (vx * s - vy * (1 - c)) / rate
            y += (vx * (1 - c) + vy * s) / rate
            vx, vy = vx * c - vy * s, vx * s + vy * c
        path.append((x, y, vx, vy))
    return np.array(path)


def demo_targets(steps=120, dt=1.0):
    """Three aircraft: one straight, one making a single turn, one weaving."""
    straight = np.zeros(steps)

    one_turn = np.zeros(steps)
    one_turn[45:75] = 3.0  # 30 seconds at 3 deg/s is a 90 degree turn

    weave = np.zeros(steps)
    weave[20:40] = 2.0
    weave[40:80] = -2.0
    weave[80:100] = 2.0

    return {
        "Straight": fly((-25_000, 18_000), (220, 0), straight, dt),
        "One turn": fly((8_000, -20_000), (180, 60), one_turn, dt),
        "Weaving": fly((-22_000, -14_000), (150, 100), weave, dt),
    }


def busy_sky(steps=120, dt=1.0):
    """The three demo aircraft, plus two whose paths cross halfway through.

    The crossing pair reach the same point at the same moment, which is the
    hardest case for deciding which reading belongs to which aircraft.
    """
    straight = np.zeros(steps)
    meeting_point = np.array([10_000, 10_000])
    half = steps * dt / 2

    sky = demo_targets(steps, dt)
    for name, velocity in {"Crossing A": (200, 0), "Crossing B": (170, 100)}.items():
        start = meeting_point - np.array(velocity) * half
        sky[name] = fly(start, velocity, straight, dt)
    return sky
