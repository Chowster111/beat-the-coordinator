"""Works out where the camera is from the yard lines, which are 5 yards apart.

Ground (playview.py) first guesses the camera from the size of the players. That can be off by
a lot for how far away things are, and says little about which way the field runs. Here the
white lines in the picture settle both: on the field they must be parallel and 5 yards apart.
"""

from __future__ import annotations

from itertools import product
from typing import Optional

import numpy as np
from scipy.optimize import minimize

APART = 5.0  # yards between lines
SHARP = 0.35  # yards: an end of a line closer than this to where it should be counts as right
SIZES = np.linspace(-0.3, 0.3, 7)  # how far off the players' size may be, as logarithms
SLOPES = np.geomspace(0.02, 0.6, 14)  # how much taller a player looks a pixel lower down
SLANTS = np.geomspace(0.06, 0.85, 22)  # a yard of depth against a yard across
CAMERA = 55.0  # yards from a usual camera to the play
MOST = 64  # dashes to look at
ENOUGH = 0.45  # how well the lines must fit


def find_paint(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """A mask of thin white marks on the grass, the size of the frame or 1280 across."""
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
    return marks.astype(np.uint8)


def find_marks(frame: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Long straight marks as (lines, 2 ends, x and y), longest first, each once. Then the
    short dashes, which are mostly hash marks, as (dashes, x and y)."""
    import cv2

    paint = find_paint(frame, boxes)
    wide = paint.shape[1]
    _, _, stats, middles = cv2.connectedComponentsWithStats(paint)
    length = np.hypot(stats[:, 2], stats[:, 3])
    short = (length > 0.005 * wide) & (length < 0.05 * wide) & (stats[:, 4] > 6)
    short &= stats[:, 4] < 0.25 * length**2  # long and thin
    dashes = middles[short] * frame.shape[1] / wide
    if len(dashes) > MOST:
        dashes = dashes[np.linspace(0, len(dashes) - 1, MOST).astype(int)]
    found = cv2.HoughLinesP(
        paint, 1, np.pi / 360, 40, minLineLength=0.08 * wide, maxLineGap=0.011 * wide
    )
    if found is None:
        return np.zeros((0, 2, 2)), dashes
    found = found.reshape(-1, 2, 2).astype(float)
    kept: list[np.ndarray] = []
    for line in sorted(found, key=lambda q: -np.linalg.norm(q[1] - q[0])):
        for other in kept:
            along = (other[1] - other[0]) / np.linalg.norm(other[1] - other[0])
            away = (line - other[0]) @ np.array([-along[1], along[0]])
            if np.abs(away).max() < 0.007 * wide:
                break
        else:
            kept.append(line)
    return np.array(kept[:40]) * frame.shape[1] / wide, dashes


def _rows(dashes, yard, slope, slant, turn, middle, center) -> np.ndarray:
    """Hash marks run downfield in straight rows. The share of dashes that have others at the
    same distance across the field, for each camera."""
    yard, slope, slant, turn = (np.asarray(v, float)[:, None] for v in (yard, slope, slant, turn))
    size = np.maximum(yard + slope * (dashes[None, :, 1] - middle), 0.1 * yard)
    across = (dashes[None, :, 0] - center) / size
    depth = (1 / yard - 1 / size) * yard / (slope * slant)
    place = np.cos(turn) * depth - np.sin(turn) * across
    near = np.exp(-0.5 * ((place[:, :, None] - place[:, None]) / 0.3) ** 2).sum(2) - 1
    return np.minimum(near / 5, 1).mean(1)


def _fit(lines, weight, yard, slope, slant, middle, center) -> tuple[np.ndarray, np.ndarray]:
    """How well cameras explain the lines, 0 to 1, and which way downfield is for each, as an
    angle. yard, slope and slant are arrays, one entry per camera."""
    yard, slope, slant = (np.asarray(v, float)[:, None, None] for v in (yard, slope, slant))
    x, y = lines[None, :, :, 0], lines[None, :, :, 1]
    size = yard + slope * (y - middle)  # pixels per yard at that height
    good = size.min((1, 2)) > 0.12 * yard[:, 0, 0]  # below the horizon
    size = np.maximum(size, 1e-3)
    across = (x - center) / size
    depth = (1 / yard - 1 / size) * yard / (slope * slant)
    dx, dy = across[..., 1] - across[..., 0], depth[..., 1] - depth[..., 0]
    angle = np.arctan2(dy, dx)
    # The direction most of the lines share. A sideline runs the other way.
    apart = np.abs(np.sin(angle[:, :, None] - angle[:, None]))
    votes = (np.exp(-0.5 * (apart / 0.04) ** 2) * weight[None, None]).sum(2)
    main = np.take_along_axis(angle, votes.argmax(1)[:, None], 1)
    same = np.exp(-0.5 * (np.sin(angle - main) / 0.06) ** 2) * weight
    turn = np.angle((same * np.exp(2j * angle)).sum(1)) / 2 + np.pi / 2
    down = across * np.cos(turn)[:, None, None] + depth * np.sin(turn)[:, None, None]
    place = down / APART
    each = same / (same.sum(1, keepdims=True) + 1e-9)
    phase = np.angle((each[..., None] * np.exp(2j * np.pi * place)).sum((1, 2))) / (2 * np.pi)
    place = place - phase[:, None, None]
    # Both ends of a line belong on the same yard.
    tooth = np.round(place.mean(2))
    off = np.abs(place - tooth[..., None]).max(2) * APART
    right = np.exp(-0.5 * (off / SHARP) ** 2)
    fit = (right * weight).sum(1)
    for k in np.nonzero(good)[0]:  # every yard line in between is painted too
        seen = np.unique(tooth[k][right[k] > 0.3])
        fit[k] *= min(len(seen), 5) / 5 * len(seen) / (np.ptp(seen) + 1) if len(seen) > 1 else 0
    # A sideline must come out square to the yard lines.
    square = np.exp(-0.5 * (np.cos(angle - main) / 0.06) ** 2)
    return np.where(good, fit + 0.7 * (square * weight).sum(1), 0.0), turn


def find_camera(
    lines: np.ndarray,
    dashes: np.ndarray,
    yard: float,
    slope: float,
    middle: float,
    center: float,
    last: Optional[tuple[float, float, float]] = None,
) -> Optional[tuple[float, float, float, float]]:
    """(yard, slope, slant, turn), or None when the lines don't settle it. yard and slope are
    the guess from the players' size, and middle the height in the picture it is for. last is
    the (yard, slope, slant) found a moment ago, which fewer lines are enough to confirm."""
    if len(lines) < 3:
        return None
    weight = np.minimum(np.linalg.norm(lines[:, 1] - lines[:, 0], axis=1), 0.3 * 2 * center)
    weight = weight / weight.sum()

    def score(cameras: np.ndarray, rows: bool = True) -> tuple[np.ndarray, np.ndarray]:
        size, steep, slant = cameras.T
        fit, turn = _fit(
            lines, weight, yard * np.exp(size), np.exp(steep), np.exp(slant), middle, center
        )
        # From the sideline, yard lines say nothing about how far apart players are across the
        # field. That comes down to how far away the camera is.
        away = -(steep + slant) - np.log(CAMERA)
        doubt = (size / 0.15) ** 2 + (steep - np.log(slope)) ** 2 + (away / 0.35) ** 2
        fit -= 0.03 * doubt
        if rows and len(dashes) >= 8:
            shape = yard * np.exp(size), np.exp(steep), np.exp(slant), turn
            fit += 0.5 * _rows(dashes, *shape, middle, center)
        return fit, turn

    tries = np.array(list(product(SIZES, np.log(SLOPES), np.log(SLANTS))))
    first = np.concatenate([score(part, False)[0] for part in np.array_split(tries, 8)])
    tries = tries[first.argsort()[::-1][:120]]
    starts = list(tries[score(tries)[0].argsort()[::-1][: 6 if last is None else 2]])
    if last is not None:
        known = np.log([last[0] / yard, last[1], last[2]])
        starts.append(known)
    best = None
    for start in starts:
        found = minimize(
            lambda c: -score(c[None])[0][0],
            start,
            method="Nelder-Mead",
            options=dict(
                initial_simplex=start + np.vstack([np.zeros(3), np.diag([0.05, 0.12, 0.08])]),
                maxfev=150,
                xatol=1e-3,
                fatol=1e-4,
            ),
        )
        if best is None or found.fun < best.fun:
            best = found
    if score(best.x[None], False)[0][0] < ENOUGH:
        if last is None or score(known[None], False)[0][0] < 0.5 * ENOUGH:
            return None
        best.x = known
    size, steep, slant = best.x
    return yard * np.exp(size), np.exp(steep), np.exp(slant), float(score(best.x[None])[1][0])
