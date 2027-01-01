"""Reads a play as it develops: who is running which route, run or pass, and who gets the ball.

Works in field yards. The first number is how far past the line of scrimmage, the second is
across the field. Everything here comes from positions alone, so it runs on what the tracker
sees. The learned numbers are in data/play_reader.json, made by training/train_routes.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Optional

import numpy as np

STEP = 0.1  # seconds between points on a route
LONGEST = 4.5  # seconds
AHEAD = 2.5  # seconds of route drawn in front of a player
BLOCK = "BLOCK"
LINE_WIDTH = 6.5  # yards from one tackle to the other
BLUR = 1.5  # yards players stray from a route that has just started
KEEP = 1.6  # how much likelier another route must be before the name changes to it
FAVOR = 2.0  # above 1, likelier routes count for more than their chance in the line
SWAY = 0.3  # seconds for which current movement outweighs the route
FLIGHT = 0.7  # seconds a typical throw is in the air

# Corners of each route, as (yards downfield, yards toward the ball). Negative is outside.
SHAPES: dict[str, list[list[tuple[float, float]]]] = {
    "GO": [[(0, 0), (12, -1), (45, -3)], [(0, 0), (45, 0)], [(0, 0), (12, 1), (45, 4)]],
    "POST": [[(0, 0), (11, 0), (40, 12)]],
    "CORNER": [[(0, 0), (10, 0.5), (32, -14)]],
    "IN/DIG": [[(0, 0), (11, 0), (12, 25)]],
    "DEEP OUT": [[(0, 0), (11, 0), (11, -16)]],
    "HITCH/CURL": [
        [(0, 0), (6, 0), (5, 0.7)],
        [(0, 0), (6, -1), (5, -1.5)],
        [(0, 0), (5, 1.5), (5, 2.5)],
        [(0, 0), (12, 0), (10, 1.5)],
    ],
    "SLANT": [[(0, 0), (3, 0), (14, 16)]],
    "QUICK OUT": [[(0, 0), (4.5, 0), (5, -14)]],
    "SHALLOW CROSS/DRAG": [[(0, 0), (2, 1), (6, 28)]],
    "SCREEN": [[(0, 0), (-1, 1.5)], [(0, 0), (-0.5, -3)]],
    "SWING": [[(0, 0), (-0.5, -5), (3, -14)]],
    "TEXAS/ANGLE": [[(0, 0), (4, -3), (12, 7)]],
    "WHEEL": [[(0, 0), (1, -6), (35, -9)]],
    BLOCK: [[(0, 0), (0.3, 0)], [(0, 0), (3, 1)]],
}
ONLY_BACKS = {"SWING", "TEXAS/ANGLE", "WHEEL"}
ONLY_WIDE = {"POST", "CORNER", "IN/DIG", "DEEP OUT"}


def run_route(corners: np.ndarray, pace: float) -> np.ndarray:
    """Positions every STEP seconds. Players build up speed, then slow through sharp cuts."""
    legs = np.diff(corners, axis=0)
    lengths = np.linalg.norm(legs, axis=1)
    ends = np.cumsum(lengths)
    heading = legs / np.maximum(lengths, 1e-6)[:, None]
    points, along, speed = [corners[0].astype(float)], 0.0, 0.0
    for _ in range(round(LONGEST / STEP)):
        speed = min(pace, speed + 6.0 * STEP)
        for i, end in enumerate(ends[:-1]):
            if along < end <= along + speed * STEP:
                speed *= 0.55 + 0.45 * max(0.0, float(heading[i] @ heading[i + 1]))
        along = min(ends[-1], along + speed * STEP)
        points.append(np.array([np.interp(along, [0, *ends], corners[:, k]) for k in (0, 1)]))
    return np.array(points)


def drawn_routes() -> tuple[list[str], np.ndarray]:
    """Every route in SHAPES at several speeds and depths. Used to name real ones."""
    names, paths = [], []
    for name, shapes in SHAPES.items():
        for shape in shapes:
            for depth in (0.75, 1.0, 1.3):
                for pace in (5.0, 6.5, 8.0):
                    names.append(name)
                    paths.append(run_route(np.array(shape, float) * depth, pace))
    return names, np.array(paths)


@dataclass
class Roles:
    """Row numbers into the offense's positions."""

    quarterback: Optional[int]
    line: list[int]
    runners: list[int]  # everyone who can catch a pass
    ball: np.ndarray  # where the ball is snapped, in the same units as the input


def downfield(offense: np.ndarray, defense: np.ndarray) -> int:
    """+1 or -1: the way the offense is going along the first axis."""
    return 1 if np.median(defense[:, 0]) > np.median(offense[:, 0]) else -1


def find_roles(offense: np.ndarray, groups: Optional[list[Optional[str]]] = None) -> Roles:
    """Before the snap. offense is (players, 2), going toward larger first numbers.
    groups can hold known positions, such as "qb" or "rec", from jersey numbers."""
    groups = groups or [None] * len(offense)
    front = np.median(offense[:, 0]) + 0.5  # most of the offense is on or near the line
    near = [i for i in range(len(offense)) if -0.6 < front - offense[i, 0] < 2.2 and not groups[i]]
    near += [i for i, g in enumerate(groups) if g == "ol"]
    # The line is the five players packed closest together.
    order = sorted(near, key=lambda i: offense[i, 1])
    # Under center the quarterback stands on top of the center, a step deeper.
    passer = next((i for i, g in enumerate(groups) if g == "qb"), None)
    if passer is None:
        stacked = [
            (abs(offense[a, 1] - offense[b, 1]), a if offense[a, 0] < offense[b, 0] else b)
            for a, b in zip(order, order[1:])
            if abs(offense[a, 1] - offense[b, 1]) < 0.7
            and abs(offense[a, 1] - np.median(offense[order, 1])) < 1.7
        ]
        passer = min(stacked)[1] if stacked else None
    order = [i for i in order if i != passer]
    line: list[int] = []
    for size in (5, 4, 3):
        best = np.inf
        for some in combinations(order, size):
            spots = offense[list(some)]
            gaps = np.diff(spots[:, 1])
            if gaps.min() < 0.7 or gaps.max() > 4 or np.ptp(spots[:, 1]) > 7.8:
                continue
            usual = LINE_WIDTH if size > 3 else LINE_WIDTH / 2  # one hidden lineman is fine
            messy = abs(np.ptp(spots[:, 1]) - usual) + 3 * np.ptp(spots[:, 0])
            if passer is not None:
                messy += 2 * abs(spots[[0, -1], 1].mean() - offense[passer, 1])
            if messy < best:
                line, best = list(some), messy
        if line:
            break
    known = [i for i, g in enumerate(groups) if g == "ol"]
    if len(known) >= 3:
        line = known
    center = np.median(offense[line or near, 1])
    if len(line) >= 4:
        center = (offense[line, 1].min() + offense[line, 1].max()) / 2
    depth = front - offense[:, 0]
    back = [i for i in range(len(offense)) if 2.5 < depth[i] < 9]
    behind = np.median(offense[back, 1]) if back else center
    if len(line) < 5 and abs(behind - center) > 2 or not line:
        # Linemen often blend together on video, so go by who stands behind them.
        center = behind
        line = [i for i in near if abs(offense[i, 1] - center) < 4.5 and not groups[i]]
    ball = np.array([np.median(offense[line, 0]) + 0.4 if line else front, center])
    rest = [i for i in range(len(offense)) if i not in line and groups[i] != "ol" and i != passer]
    if passer is None:
        behind = [
            (abs(offense[i, 1] - center) + 0.3 * abs(ball[0] - offense[i, 0] - 5), i)
            for i in rest
            if groups[i] is None and abs(offense[i, 1] - center) < 2.2
        ]
        behind = [(cost, i) for cost, i in behind if ball[0] - offense[i, 0] > 2]
        passer = min(behind)[1] if behind else None
    return Roles(passer, line, [i for i in rest if i != passer], ball)


class Learned:
    """Numbers fitted on real NFL tracking data."""

    def __init__(self, path: Path = Path(__file__).parent / "data" / "play_reader.json"):
        saved = json.loads(path.read_text())
        self.names: list[str] = saved["names"]  # one per path
        self.paths = np.array(saved["paths"]) / 10  # (paths, steps, 2), stored in tenths
        self.common = np.array(saved["common"], float)  # how many real routes looked like it
        self.backfield = np.array(saved["backfield"], bool)  # run from behind the line
        self.pass_times: list[float] = saved["pass_times"]
        self.pass_weights = np.array(saved["pass_weights"])  # (times, features + 1)
        self.open_weight: float = saved["open_weight"]


@dataclass
class RouteGuess:
    routes: list[tuple[str, float]]  # name and chance, best first
    path: np.ndarray  # where the player goes from here, every STEP seconds


def read_route(
    learned: Learned,
    moved: np.ndarray,
    inside: int,
    in_backfield: bool,
    passing: float,
    share: Optional[dict[str, float]] = None,
    speed: Optional[np.ndarray] = None,
    current: Optional[str] = None,
) -> RouteGuess:
    """moved is where the player has gone since the snap, every STEP seconds, starting at 0.
    inside is +1 or -1, the way toward the ball. share is how often this player runs each
    route, when known. speed is a steadier reading than the last few steps of moved.
    current is the route shown so far, which stays unless another is clearly likelier."""
    names = np.array(learned.names)
    weight = learned.common * np.where(learned.backfield == in_backfield, 1.0, 1e-4)
    block = names == BLOCK
    if share:
        for name in set(learned.names) - {BLOCK}:
            mine = names == name
            weight[mine] *= (share.get(name, 0.0) + 0.01) / max(weight[mine].sum(), 1e-6)
        weight[~block] *= learned.common[~block].sum() / weight[~block].sum()
    stay = weight[block].sum() / weight.sum()
    stay = 1 - passing * (1 - stay)  # on a run nobody runs a route
    weight[block] *= stay / max(weight[block].sum(), 1e-9)
    weight[~block] *= (1 - stay) / max(weight[~block].sum(), 1e-9)

    paths, now = learned.paths * [1, inside], len(moved) - 1
    now = min(now, paths.shape[1] - 1)
    moved = moved[: now + 1]
    drift = None
    if now >= 3:
        steps = np.arange(now + 1)
        miss = ((paths[:, : now + 1] - moved) ** 2).sum(2)
        room = (BLUR * (0.35 + 0.65 * np.minimum(steps * STEP, 2.0))) ** 2
        drift = (moved[-1] - moved[-4]) / (3 * STEP) if speed is None else speed
        theirs = (paths[:, now] - paths[:, now - 3]) / (3 * STEP)
        fit = -0.5 * (miss / room).mean(1) * min(2.0, 1 + now * 0.2)
        fit -= 0.5 * ((theirs - drift) ** 2).sum(1)
        weight = weight * np.exp(fit - fit.max())
    weight = weight / weight.sum()

    chances = {name: float(weight[names == name].sum()) for name in set(learned.names)}
    routes = sorted(chances.items(), key=lambda item: -item[1])
    if current in chances and chances[current] * KEEP > routes[0][1]:
        routes.sort(key=lambda item: item[0] != current)
    routes = routes[:3]
    # One line through all the possible routes, weighted by chance. It misses by less than the
    # likeliest route alone, and doesn't jump when two routes trade places.
    favored = weight * np.array([chances[name] for name in names]) ** (FAVOR - 1)
    return RouteGuess(routes, _ahead(paths, favored, now, drift) + moved[-1])


def _ahead(paths: np.ndarray, weight: np.ndarray, now: int, drift) -> np.ndarray:
    """The average way forward, starting out in the direction the player is moving."""
    span = np.minimum(now + np.arange(round(AHEAD / STEP) + 1), paths.shape[1] - 1)
    ahead = paths[:, span] - paths[:, [now]]
    ahead = np.tensordot(weight / max(weight.sum(), 1e-12), ahead, 1)
    if drift is None:
        return ahead
    trust = np.exp(-np.arange(len(ahead)) * STEP / SWAY)[:, None]
    steps = trust * drift * STEP + (1 - trust) * np.diff(ahead, axis=0, prepend=ahead[:1])
    steps[0] = 0
    return np.cumsum(steps, axis=0)


def pass_features(moved: np.ndarray, start: np.ndarray, roles: Roles) -> Optional[np.ndarray]:
    """What tells a pass from a run just after the snap. moved and start are (players, 2)."""
    if roles.quarterback is None or len(roles.line) < 1:
        return None
    now = start + moved
    line = np.median(moved[roles.line, 0])
    passer = moved[roles.quarterback]
    backs = [i for i in roles.runners if start[i, 0] < roles.ball[0] - 2]
    gap = min((np.linalg.norm(now[i] - now[roles.quarterback]) for i in backs), default=5.0)
    wide = [i for i in roles.runners if i not in backs]
    outside = np.median(moved[wide, 0]) if wide else 0.0
    return np.array([line, passer[0], abs(passer[1]), min(gap, 8.0), outside])


def pass_chance(learned: Learned, before: float, seconds: float, features) -> float:
    """Update the chance of a pass from the first moments after the snap."""
    if features is None or seconds < learned.pass_times[0]:
        return before
    k = max(i for i, t in enumerate(learned.pass_times) if t <= seconds)
    weights = learned.pass_weights[k]
    before = min(0.97, max(0.03, before))
    odds = np.log(before / (1 - before)) + features @ weights[:-1] + weights[-1]
    return float(1 / (1 + np.exp(-odds)))


def openness(player, velocity, defense, defense_velocity) -> float:
    """Yards to the nearest defender in about the time a throw takes, if nobody turns."""
    if not len(defense):
        return 3.0
    later = defense + defense_velocity * FLIGHT - player - velocity * FLIGHT
    return float(min(6.0, np.linalg.norm(later, axis=1).min()))


def target_chances(learned: Learned, gaps: np.ndarray, share: np.ndarray) -> np.ndarray:
    """Chance each receiver is the target. share is how often each one is thrown to."""
    score = learned.open_weight * gaps + np.log(np.maximum(share, 0.02))
    score = np.exp(score - score.max())
    return score / score.sum()


def thrown_to(times, ball, spots, speeds, fall: float = 0.0) -> np.ndarray:
    """Once the ball is in the air: chance that each receiver is where it comes down.

    ball is (points, 2) at the given times. spots and speeds describe the receivers at the
    last of them. Everything is in yards. fall is gravity along the second axis, for points
    taken from a picture. Tracking data has no height, so there it is 0.
    """
    t = np.asarray(times, float) - times[-1]
    level = np.asarray(ball, float) - np.c_[np.zeros(len(t)), 0.5 * fall * t**2]
    speed, now = np.polyfit(t, level, 1)
    ahead = np.arange(0.0, 1.6, 0.05)[:, None]
    path = now + speed * ahead + np.c_[np.zeros(len(ahead)), 0.5 * fall * ahead[:, 0] ** 2]
    theirs = np.asarray(spots)[:, None] + np.asarray(speeds)[:, None] * ahead
    miss = np.linalg.norm(path - theirs, axis=2) + 0.8 * ahead[:, 0]
    score = np.exp(-0.5 * (miss.min(1) / 1.8) ** 2) + 1e-4
    return score / score.sum()
