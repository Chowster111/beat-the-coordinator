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
AHEAD = 3.0  # seconds of route drawn in front of a player
WHOLE = 4.2  # seconds of it before the snap, enough to see every cut
BLOCK = "BLOCK"
LINE_WIDTH = 6.5  # yards from one tackle to the other
BLUR = 1.5  # yards players stray from a route that has just started
KEEP = 1.6  # how much likelier another route must be before the name changes to it
SWAY = 0.5  # seconds for which current movement outweighs the route
CLOSE = 0.55  # how near the second likeliest route must be to the first to be drawn too
FLIGHT = 0.7  # seconds a typical throw is in the air
VARIANTS = 90  # ways to run each route that real movement is compared with

# Every route is two straight legs with a cut between them. Each row gives the least and most
# of: yards to the cut, its direction, yards after the cut, its direction, and yards a second.
# Directions are degrees from straight upfield. Positive turns toward the ball.
ROUTES: dict[str, list[tuple]] = {
    "GO": [((1, 20), (-30, 12), (40, 40), (0, 0), (6.5, 8.8))],  # second leg keeps going
    "POST": [((8, 15), (-8, 10), (40, 40), (25, 50), (6.5, 8.5))],
    "CORNER": [((8, 14), (-10, 15), (30, 30), (-60, -35), (6.0, 8.2))],
    "IN/DIG": [((9, 16), (-10, 12), (25, 25), (72, 100), (6.0, 8.0))],
    "DEEP OUT": [((9, 16), (-15, 15), (12, 12), (-105, -68), (6.0, 8.0))],
    "QUICK OUT": [((2, 7), (-25, 25), (10, 10), (-100, -62), (5.0, 7.5))],
    "SLANT": [((1.5, 6), (-10, 15), (25, 25), (35, 62), (5.5, 7.5))],
    "SHALLOW CROSS/DRAG": [
        ((0.5, 3), (0, 60), (30, 30), (68, 95), (5.5, 7.8)),
        ((2, 5), (0, 35), (30, 30), (42, 68), (5.5, 7.8)),
    ],
    "HITCH/CURL": [  # turns back to face the passer
        ((4, 8), (-35, 35), (1.5, 1.5), (130, 230), (5.0, 7.0)),
        ((8, 14), (-30, 30), (2, 2), (130, 230), (5.5, 7.5)),
    ],
    "SCREEN": [((0.3, 2.5), (90, 270), (0.5, 0.5), (90, 270), (3.0, 5.0))],
    "SWING": [
        ((4, 8), (-115, -75), (14, 14), (-70, 0), (4.5, 7.0)),
        ((1, 6), (75, 105), (14, 14), (70, 95), (4.5, 7.0)),
    ],
    "TEXAS/ANGLE": [((3, 6), (-75, -25), (14, 14), (35, 75), (4.5, 6.5))],
    "WHEEL": [((4, 8), (-100, -55), (35, 35), (-15, 10), (5.0, 7.5))],
    BLOCK: [
        ((0, 1), (-60, 60), (0.3, 0.3), (-60, 60), (2.0, 4.0)),
        ((1, 3.5), (-60, 60), (0.3, 0.3), (-60, 60), (3.0, 5.0)),
    ],
}
WAIT = 0.0, 0.5  # seconds after the snap before someone gets going
CUTS_AT_CATCH = ("IN/DIG", "DEEP OUT", "QUICK OUT", "HITCH/CURL")  # caught as deep as the cut
# After the cut: yards and direction. Some turn back to either side, so the average of all ways
# to run them would fold onto the way out and look like a short straight line.
HOOKS = {"HITCH/CURL": (3.0, 142.0), "SCREEN": (3.0, 95.0)}
STAYS_IN = {"back": 0.15, "tight": 0.12, "slot": 0.03, "wide": 0.02}  # blocks on a pass, assumed


def run_routes(legs: np.ndarray) -> np.ndarray:
    """Positions every STEP seconds for rows like those in ROUTES. Returns (rows, steps, 2).
    A last column holds the seconds before they start. Players build up speed, then slow through sharp cuts.
    """
    first, turn, second, out, pace, wait = np.asarray(legs, float).T
    one = np.stack([np.cos(np.radians(turn)), np.sin(np.radians(turn))], 1)
    two = np.stack([np.cos(np.radians(out)), np.sin(np.radians(out))], 1)
    kept = 0.55 + 0.45 * np.maximum(0.0, (one * two).sum(1))
    along, speed = np.zeros(len(legs)), np.zeros(len(legs))
    points = [np.zeros((len(legs), 2))]
    for step in range(round(LONGEST / STEP)):
        going = np.clip((step + 1) - wait / STEP, 0, 1)
        speed = np.minimum(pace, speed + 6.0 * STEP * going)
        cutting = (along < first) & (along + speed * STEP >= first)
        speed = np.where(cutting, speed * kept, speed)
        along = np.minimum(along + speed * STEP, first + second)
        after = np.maximum(along - first, 0)
        points.append(np.minimum(along, first)[:, None] * one + after[:, None] * two)
    return np.stack(points, 1)


class RouteBook:
    """Many ways to run each route, to compare real movement with."""

    def __init__(self):
        rng = np.random.default_rng(0)
        names, kinds, legs = [], [], []
        for name, versions in ROUTES.items():
            for version in versions:
                count = VARIANTS // len(versions)
                rows = np.stack([rng.uniform(*span, count) for span in version], 1)
                rows = np.c_[rows, rng.uniform(*WAIT, count)]
                if name == "GO":
                    rows[:, 3] = rows[:, 1]
                if name == "HITCH/CURL":
                    rows[:, 3] += rows[:, 1]
                kinds += [len(legs)] * count
                names += [name] * count
                legs.append(rows)
        self.names, self.kinds = np.array(names), np.array(kinds)
        self.legs = np.concatenate(legs)
        self.paths = run_routes(self.legs)
        self.cut = self.legs[:, 0] * np.cos(np.radians(self.legs[:, 1]))  # yards downfield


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
    near = [i for i in range(len(offense)) if -2.5 < front - offense[i, 0] < 2.2 and not groups[i]]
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
            and abs(offense[a, 0] - offense[b, 0]) > 0.4  # or it is two boxes on one player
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
            if gaps.min() < 0.7 or gaps.max() > 4 or np.ptp(spots[:, 1]) > 9:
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
    if len(line) >= 3:  # whoever is in between them is one too, or is a second box on one
        left, right = offense[line, 1].min(), offense[line, 1].max()
        line += [
            i
            for i in near
            if i not in line and i != passer and not groups[i] and left < offense[i, 1] < right
        ]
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
        self.book = RouteBook()
        self.pass_times: list[float] = saved["pass_times"]
        self.pass_weights = np.array(saved["pass_weights"])  # (times, features + 1)
        self.open_weight: float = saved["open_weight"]


@dataclass
class RouteGuess:
    routes: list[tuple[str, float]]  # name and chance, best first
    path: np.ndarray  # where the player goes from here on the first, every STEP seconds
    other: Optional[np.ndarray] = None  # the same on the second, while it is nearly as likely


def read_route(
    book: RouteBook,
    moved: np.ndarray,
    inside: int,
    expected: dict[str, float],
    stays: float = 0.0,
    depths: Optional[dict[str, float]] = None,
    speed: Optional[np.ndarray] = None,
    current: Optional[str] = None,
    first: Optional[str] = None,
    missed: int = 0,
    deep: float = 0.0,
) -> RouteGuess:
    """moved is where the player has gone since the snap, every STEP seconds, starting at 0.
    inside is +1 or -1, the way toward the ball. expected is the chance of each route before
    the snap, and stays the chance of running none. depths is where each is usually caught.
    speed is a steadier reading than the last few steps of moved. current is the route shown
    so far, which stays unless another is clearly likelier. first is the route to show
    unless it has become far less likely than another. For someone first seen after the snap, moved starts there,
    missed is how many steps that was, and deep how far downfield."""
    flip = np.array([1, inside])
    weight = np.zeros(len(book.names))
    chances = {name: chance * (1 - stays) for name, chance in expected.items()}
    chances[BLOCK] = stays
    for name, chance in chances.items():
        mine = book.names == name
        likely = np.ones(mine.sum())
        if depths and name in CUTS_AT_CATCH:
            room = 1.0 + 0.25 * depths[name]
            likely = np.exp(-0.5 * ((book.cut[mine] - depths[name]) / room) ** 2) + 1e-3
        weight[mine] = chance * likely / likely.sum()

    now = min(missed + len(moved) - 1, book.paths.shape[1] - 1)
    moved = moved[: max(1, now - missed + 1)]
    drift = None
    if len(moved) > 3:
        steps = np.arange(len(moved))
        ran = book.paths[:, now - len(moved) + 1 : now + 1]
        miss = ((ran - ran[:, :1] * (missed > 0) - moved * flip) ** 2).sum(2)
        room = (BLUR * (0.35 + 0.65 * np.minimum(steps * STEP, 2.0))) ** 2
        drift = (moved[-1] - moved[-4]) / (3 * STEP) if speed is None else speed
        theirs = (book.paths[:, now] - book.paths[:, now - 3]) / (3 * STEP)
        fit = -0.5 * (miss / room).mean(1) * min(2.0, 1 + steps[-1] * 0.2)
        fit -= 0.25 * ((theirs - drift * flip) ** 2).sum(1)
        if missed:
            fit -= 0.5 * ((ran[:, 0, 0] - 1 - deep) / 2.5) ** 2  # most line up a yard back
        weight = weight * np.exp(fit - fit.max())
    weight = weight / weight.sum()

    chances = {name: float(weight[book.names == name].sum()) for name in chances}
    routes = sorted(chances.items(), key=lambda item: -item[1])
    if current in chances and chances[current] * KEEP > routes[0][1]:
        routes.sort(key=lambda item: item[0] != current)
    if chances.get(first, 0) > 0.3 * routes[0][1]:
        routes.sort(key=lambda item: item[0] != first)
    drawn = routes[:1]
    if now * STEP < 1.2 and routes[1][1] > CLOSE * routes[0][1] and routes[1][0] != BLOCK:
        drawn = routes[:2]
    paths = run_routes(np.array([_typical(book, weight, name) for name, _ in drawn])) * flip
    return RouteGuess(routes[:3], *(_ahead(path, now, drift) + moved[-1] for path in paths))


def _typical(book: RouteBook, weight: np.ndarray, name: str) -> np.ndarray:
    """One way to run this route: the average depth, angles and pace of those that fit.
    Averaging these, and not the paths themselves, keeps the cut sharp."""
    mine = weight * (book.names == name)
    kind = np.bincount(book.kinds, mine).argmax()
    mine = np.where(book.kinds == kind, mine, 0)
    legs = mine @ book.legs / mine.sum()
    if name in HOOKS:
        legs[2:4] = HOOKS[name]
    return legs


def _ahead(path: np.ndarray, now: int, drift) -> np.ndarray:
    """The rest of the route, starting out in the direction the player is moving."""
    seconds = WHOLE if now == 0 else AHEAD
    span = np.minimum(now + np.arange(round(seconds / STEP) + 1), len(path) - 1)
    ahead = path[span] - path[now]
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
