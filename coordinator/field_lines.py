"""Measures the picture of the field with its own yard lines, which are 5 yards apart.

Ground (playview.py) first guesses the camera from the size of the players. That can be off by
half for how far away things are. This changes the guess until the white lines in the picture
land 5 yards apart.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import minimize

APART = 5.0  # yards between lines
MOST = 4000  # points of paint to look at
BEHIND, AHEAD, ACROSS = 14.0, 32.0, 24.0  # yards from the ball worth looking at
TRUST = np.array([0.15, 0.6, 0.6, 0.1])  # how far off the first guess tends to be:
#   size, slope and slant as logarithms, and tilt in radians
SHARP = 0.5  # yards: paint closer than this to a line counts as on it


def find_paint(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Points on thin white marks on the grass, in pixels."""
    import cv2

    scale = min(1.0, 1280 / frame.shape[1])
    small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hue, strong, bright = cv2.split(cv2.cvtColor(small, cv2.COLOR_BGR2HSV))
    thin = cv2.morphologyEx(bright, cv2.MORPH_TOPHAT, np.ones((11, 11), np.uint8))
    grass = ((hue > 30) & (hue < 90) & (strong > 50)).astype(np.float32)
    on_field = cv2.boxFilter(grass, -1, (41, 41)) > 0.5
    marks = (thin > 28) & (strong < 110) & on_field
    for x1, y1, x2, y2 in (np.asarray(boxes) * scale).astype(int):
        marks[max(0, y1 - 3) : max(0, y2 + 3), max(0, x1 - 3) : max(0, x2 + 3)] = False
    y, x = np.nonzero(marks)
    if len(x) > MOST:
        keep = np.random.default_rng(0).choice(len(x), MOST, replace=False)
        x, y = x[keep], y[keep]
    return np.c_[x, y] / scale


def on_lines(downfield: np.ndarray) -> float:
    """0 to 1: how well points sit on evenly spaced lines, every one of them painted."""
    if len(downfield) < 200:
        return 0.0
    phase = np.angle(np.exp(2j * np.pi * downfield / APART).mean()) * APART / (2 * np.pi)
    place = (downfield - phase) / APART
    near = np.exp(-0.5 * ((place - np.round(place)) * APART / SHARP) ** 2)
    teeth = np.round(place).astype(int)
    filled = np.bincount(teeth - teeth.min(), near)
    filled = np.minimum(filled / (0.35 * filled.mean() + 1e-9), 1)
    chance = np.sqrt(2 * np.pi) * SHARP / APART  # what scattered points would score
    return float((near.mean() - chance) / (1 - chance) * filled.mean())


def measure(ground, paint: np.ndarray, feet: np.ndarray) -> bool:
    """Adjust ground in place. False when the lines don't settle it. feet are the players'.

    From the sideline, the lines say nothing about distance across the field, so the players
    keep the spread they had."""
    ball = ground.to_picture(np.zeros((1, 2)))
    first = ground.camera()
    spread = np.std(ground.to_field(feet)[:, 1])

    def spots():
        return ground.to_field(paint)

    def near(points):
        return (points[:, 0] > -BEHIND) & (points[:, 0] < AHEAD) & (np.abs(points[:, 1]) < ACROSS)

    def change_to(change):
        ground.adjust(first, change, ball)
        if ground.sideways:
            now = np.std(ground.to_field(feet)[:, 1])
            ground.adjust(first, change + [0, 0, np.log(now / spread), 0], ball)

    def score(change):
        change_to(change)
        points = spots()
        inside = near(points)
        return on_lines(points[inside, 0]) - 0.03 * float(((change / TRUST) ** 2).sum())

    start = score(np.zeros(4))
    tries = [
        np.array([size, slope, slant, tilt])
        for size in (-0.12, 0.0, 0.12)
        for slope in (-0.5, -0.25, 0.0, 0.25, 0.5, 0.9)
        for slant in ([0.0] if ground.sideways else np.linspace(-0.8, 1.2, 16))
        for tilt in (-0.12, 0.0, 0.12)
    ]
    whole, paint = paint, paint[::4]  # a rough look is enough to choose where to start
    tries.sort(key=score, reverse=True)
    paint = whole
    simplex = np.vstack([np.zeros(4), np.diag([0.04, 0.08, 0.05, 0.03])])
    best = max(
        (
            minimize(
                lambda c: -score(c),
                t,
                method="Nelder-Mead",
                options=dict(initial_simplex=t + simplex, maxfev=160, xatol=1e-3, fatol=1e-4),
            )
            for t in tries[:6]
        ),
        key=lambda found: -found.fun,
    )
    good = -best.fun > max(0.25, start + 0.03)
    if good:
        change_to(best.x)
    else:
        ground.adjust(first, np.zeros(4), ball)
    return good
