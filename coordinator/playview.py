"""Turns tracked players on the picture into a play: routes, the likely target and the ball."""

from __future__ import annotations

from copy import copy
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from . import coverage, field_lines, routes
from .coverage import AHEADS, CoverageReader, CoverageShown
from .models import Coverage, Player, Situation
from .motion import PAST, MotionModel
from .playbook import PastCalls, Playbook, likely_plays, spots as places
from .route_calls import Look, RouteCaller, lined_up
from .routes import STEP, Learned, Roles
from .steady import WOBBLE, Held, HeldWord, SmoothSpot, SteadyLine
from .targets import TargetPicker, how_open, runner_chances
from .track import PLAYER_YARDS, PlayerTracker, Track

LOWEST = 10.0  # yards up: routes can't be drawn for a camera lower than this
FALL = 9.5  # yards a second, each second, as seen from a raised camera
BOX = 7.0  # yards from the ball. Matches the league's count in 69 of 100 plays of one game
UNDER_CENTER = -3.0  # yards. A quarterback farther back is in the shotgun
SWITCH = 1.25  # how much likelier another receiver must be before the highlight moves
STAY = 0.5  # seconds a route name or the highlight stays put before the throw
ZONE = 3.0, 4.5  # yards a zone defender is drawn covering, deep and across
ROUTE_BLUR = 0.8  # steps of smoothing, little enough to keep a route's cut
BACK_SHARE, OTHER_SHARE = 0.17, 0.21  # of the throws, for a player whose name isn't known
SURE = 0.3  # seconds of flight before the ball says more than who is open
HIDDEN = 0.3  # how much to trust a box that may be on the wrong player
SETTLE = 0.35  # seconds for the chances to make most of a change


class Camera:
    """How the picture of the field has moved, turned and zoomed since the players were set.

    Follows corners of the painted lines and numbers from frame to frame. Points are kept as
    they were in the first frame ("fixed"), so players can be measured against the field.
    """

    def __init__(self):
        self.moved = np.eye(3)  # fixed to current
        self.step = np.eye(3)  # previous frame to current
        self._gray: Optional[np.ndarray] = None
        self._scale = 1.0

    def update(self, frame: np.ndarray, boxes: np.ndarray) -> None:
        import cv2

        self._scale = min(1.0, 960 / frame.shape[1])
        small = cv2.resize(frame, None, fx=self._scale, fy=self._scale)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        before, self._gray = self._gray, gray
        self.step = np.eye(3)
        if before is None or before.shape != gray.shape or len(boxes) < 6:
            return
        boxes = boxes * self._scale
        field = np.zeros_like(gray)
        field[max(0, int(np.percentile(boxes[:, 3], 5))) :] = 255
        for x1, y1, x2, y2 in boxes.astype(int):
            field[max(0, y1 - 4) : max(0, y2 + 4), max(0, x1 - 4) : max(0, x2 + 4)] = 0
        corners = cv2.goodFeaturesToTrack(before, 160, 0.01, 9, mask=field)
        if corners is None or len(corners) < 12:
            return
        found, good, _ = cv2.calcOpticalFlowPyrLK(before, gray, corners, None, winSize=(21, 21))
        good = good.ravel() == 1
        if good.sum() < 12:
            return
        a, b = corners[good].reshape(-1, 2), found[good].reshape(-1, 2)
        step = None
        if len(a) >= 30:
            step, kept = cv2.findHomography(a, b, cv2.RANSAC, 1.5)
            if step is not None and kept.sum() < 0.5 * len(a):
                step = None
        if step is None:
            part, _ = cv2.estimateAffinePartial2D(a, b, ransacReprojThreshold=1.5)
            if part is None:
                return
            step = np.vstack([part, [0, 0, 1]])
        if not 0.8 < np.linalg.det(step[:2, :2]) < 1.25:
            return
        size = np.diag([self._scale, self._scale, 1.0])
        self.step = np.linalg.inv(size) @ step @ size
        self.moved = self.step @ self.moved

    @staticmethod
    def _apply(matrix: np.ndarray, points) -> np.ndarray:
        rows = np.c_[np.asarray(points, float).reshape(-1, 2), np.ones(np.size(points) // 2)]
        rows = rows @ matrix.T
        return rows[:, :2] / rows[:, 2:]

    def fixed(self, points) -> np.ndarray:
        return self._apply(np.linalg.inv(self.moved), points)

    def current(self, points) -> np.ndarray:
        return self._apply(self.moved, points)


class Ground:
    """Converts between the picture (camera movement removed) and yards on the field.

    Players look smaller farther away, which gives a first guess at the scale at every height
    in the picture. The paint on the field gives the rest, in measure.
    """

    def __init__(self, feet: np.ndarray, heights: np.ndarray):
        apart = np.linalg.norm(feet[:, None] - feet[None], axis=2) < 1.2 * np.median(heights)
        alone = apart.sum(1) < 3  # linemen crouch and hide each other
        if alone.sum() >= 6:
            feet, heights = feet[alone], heights[alone]
        y = feet[:, 1]
        i, j = np.triu_indices(len(y), 1)
        far = np.abs(y[i] - y[j]) > 0.5 * np.median(heights)
        slopes = (heights[i] - heights[j])[far] / (y[i] - y[j])[far]
        slope = float(np.median(slopes)) if len(slopes) else 0.0
        self._slope = float(np.clip(slope, 0.04, 0.4)) / PLAYER_YARDS
        self._middle = float(np.median(y))
        flat = heights / PLAYER_YARDS - self._slope * (y - self._middle)
        self._yard = float(np.percentile(flat, 60))
        self._center = float(np.median(feet[:, 0]))
        self._slant = 0.4  # a yard of depth against a yard across
        self._turn = np.eye(2)
        self._origin = np.zeros(2)
        self._downfield: Optional[np.ndarray] = None  # across the yard lines, once measured

    def yard(self, y) -> np.ndarray:
        """Pixels per yard across the picture, at a height in it."""
        return np.maximum(self._yard + self._slope * (np.asarray(y) - self._middle), 1.0)

    def _flat(self, points: np.ndarray) -> np.ndarray:
        x, y = np.asarray(points, float).reshape(-1, 2).T
        scale = self.yard(y)
        depth = (1 / self._yard - 1 / scale) * self._yard / (self._slope * self._slant)
        return np.c_[(x - self._center) / scale, depth]

    def to_field(self, points: np.ndarray) -> np.ndarray:
        """(yards downfield, yards across) for picture points."""
        return (self._flat(points) - self._origin) @ self._turn.T

    def to_picture(self, spots: np.ndarray) -> np.ndarray:
        across, depth = (np.asarray(spots, float).reshape(-1, 2) @ self._turn + self._origin).T
        part = 1 / self._yard - depth * self._slope * self._slant / self._yard
        scale = 1 / np.maximum(part, 0.15 / self._yard)
        y = self._middle + (scale - self._yard) / self._slope
        return np.c_[self._center + across * scale, y]

    def measure(
        self, marks: tuple[np.ndarray, np.ndarray], width: int, last: Optional[Ground] = None
    ) -> bool:
        """Take the camera from the marks that find_marks found instead. False when they don't
        settle it. last is how the field looked a moment ago."""
        known = None
        if last is not None and last._downfield is not None:
            size = float(last.yard(self._middle))  # the same camera, seen from this height
            known = size, last._slope, last._slant * size / last._yard
        found = field_lines.find_camera(
            *marks, self._yard, self._slope, self._middle, width / 2, known
        )
        if found is None or found[1] > 1 / LOWEST:
            return False
        self._yard, self._slope, self._slant, turn = found
        self._center = width / 2
        self._downfield = np.array([np.cos(turn), np.sin(turn)])
        return True

    def line_up(self, offense: np.ndarray, defense: np.ndarray, groups) -> Roles:
        """Point the field the way the offense is going. Both are feet in the picture."""
        self._origin, self._turn = np.zeros(2), np.eye(2)
        a, d = self._flat(offense), self._flat(defense)
        way = np.median(d @ self._downfield) - np.median(a @ self._downfield)
        forward = self._downfield * (1.0 if way > 0 else -1.0)
        self._turn = np.array([forward, [-forward[1], forward[0]]])
        self._origin = routes.find_roles(a @ self._turn.T, groups).ball @ self._turn
        return routes.find_roles(self.to_field(offense), groups)


@dataclass
class RouteLine:
    """What the overlay draws for one receiver. Points are pixels in the current frame."""

    name: str
    chance: float  # of that route
    points: np.ndarray
    target: float  # chance of getting the ball
    chosen: bool = False
    routes: list[tuple[str, float]] = field(default_factory=list)  # best three, with chances
    other: Optional[np.ndarray] = None  # the second of them, while it is nearly as likely
    depth: Optional[int] = None  # yards downfield where the route cuts
    room: Optional[float] = None  # yards to the nearest defender, for the target of a pass
    deep: Optional[float] = None  # yards past the line, for the same


@dataclass
class CallShown:
    """Which play is likely, and what the one calling the plays did here before."""

    plays: list[str]  # passing plays, likeliest first
    running: float  # chance of a run
    outside: bool  # where a run would go
    look: Look
    seen: dict[str, float]  # cues for the call model, such as shotgun and defenders in the box
    past: Optional[PastCalls] = None


@dataclass
class PlayShown:
    lines: dict[int, RouteLine] = field(default_factory=dict)  # by box id
    passing: Optional[float] = None  # chance this is a pass, right now
    seconds: Optional[float] = None  # since the snap
    ball: list[tuple[float, float, bool]] = field(default_factory=list)  # x, y, really seen
    away: set[int] = field(default_factory=set)  # boxes of people off the field
    resting: set[int] = field(default_factory=set)  # offense players who run no route
    paths: dict[int, np.ndarray] = field(default_factory=dict)  # forecasts for everyone else
    defense: CoverageShown = field(default_factory=CoverageShown)
    carrier: Optional[int] = None  # box id, when the ball has been thrown or handed off
    call: Optional[CallShown] = None  # before the snap


class BallFinder:
    """Looks for a throw: something small and fast that leaves the quarterback."""

    def __init__(self):
        self._before: Optional[np.ndarray] = None
        self._specks: deque = deque(maxlen=4)  # (time, points) for recent frames
        self.flight: list[tuple[float, float, float]] = []  # time and fixed x, y
        self.landed = False

    def update(self, frame, camera: Camera, now: float, yard: float, source, may_throw) -> None:
        """source is where the quarterback's shoulders are, as a fixed point."""
        points = self._moving_specks(frame, camera, yard)
        if self.flight and not self.landed:
            self._follow(points, now, yard)
        elif not self.flight and may_throw and source is not None:
            self._specks.append((now, points))
            self._look_for_throw(source, yard)

    def _moving_specks(self, frame, camera, yard) -> np.ndarray:
        import cv2

        blue, green, red = (frame[..., k].astype(np.int16) for k in range(3))
        before, self._before = self._before, frame
        if before is None or before.shape != frame.shape:
            return np.zeros((0, 2))
        height, width = frame.shape[:2]
        old = cv2.warpPerspective(
            before, camera.step, (width, height), borderMode=cv2.BORDER_REPLICATE
        )
        changed = cv2.absdiff(frame, old).max(2) > 28
        # Leather is brown: more red than green, more green than blue, and not bright.
        leather = (red > green + 12) & (green > blue - 12) & (red < 215) & (red > blue + 18)
        mask = (changed & leather).astype(np.uint8)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask, connectivity=8)
        wide, tall, area = stats[:, 2], stats[:, 3], stats[:, 4]
        size = np.maximum(wide, tall) / yard
        good = (area >= max(4, 0.01 * yard**2)) & (size > 0.12) & (size < 0.9)
        good &= area > 0.35 * wide * tall
        good[0] = False  # the background
        return camera.fixed(centers[good]) if good.any() else np.zeros((0, 2))

    def _look_for_throw(self, source: np.ndarray, yard: float) -> None:
        """Three points in a row on one line, at throwing speed, that started at the passer."""
        if len(self._specks) < 3:
            return
        (t1, a), (t2, b), (t3, c) = list(self._specks)[-3:]
        best = None
        for p in a:
            for q in b:
                speed = (q - p) / max(t2 - t1, 1e-3)
                fast = np.hypot(*speed) / yard
                if not 9 < fast < 40:
                    continue
                away = p - source
                if np.hypot(*away) > 5.5 * yard:
                    continue
                back = np.clip(away @ speed / (speed @ speed), 0, 0.5)
                start = np.hypot(*(away - speed * back)) / yard
                if start > 1.6:
                    continue
                for r in c:
                    miss = np.hypot(*(r - q - speed * (t3 - t2))) / yard
                    if miss < 0.1 * fast * (t3 - t2) + 0.6 and (best is None or miss < best[0]):
                        best = miss, [(t1, *p), (t2, *q), (t3, *r)]
        if best:
            self.flight = best[1]

    def _follow(self, points: np.ndarray, now: float, yard: float) -> None:
        last = self.flight[-1]
        if now - last[0] > 0.35:
            # Most throws are followed for longer than this, so it was probably something else.
            if last[0] - self.flight[0][0] < 0.3:
                self.flight = []
                self._specks.clear()
                return
            self.landed = True
        if self.landed or not len(points):
            return
        seen = np.array(self.flight[-6:])
        since = seen[:, 0] - last[0]
        level = seen[:, 1:] - np.c_[np.zeros(len(seen)), 0.5 * FALL * yard * since**2]
        speed, spot = np.polyfit(since, level, 1)
        gone = now - last[0]
        expected = spot + speed * gone + np.array([0, 0.5 * FALL * yard * gone**2])
        gap = np.hypot(*(points - expected).T) / yard
        if gap.min() > 0.45 + 1.5 * gone:
            return
        spot = points[gap.argmin()]
        went = (spot - seen[-1, 1:]) / max(gone, 1e-3)
        first = np.array(self.flight[1][1:]) - np.array(self.flight[0][1:])
        first /= max(self.flight[1][0] - self.flight[0][0], 1e-3)
        if went @ first < 0.35 * (first @ first):  # slowed or turned, so somebody has it
            self.landed = True
        else:
            self.flight.append((now, *spot))


def _group(player: Optional[Player]) -> Optional[str]:
    if player is None:
        return None
    return "te" if player.position == "TE" else player.group


class PlayView:
    def __init__(self, learned: Optional[Learned] = None):
        self.learned, self.motion = learned or Learned(), MotionModel()
        self.coverage, self.caller = CoverageReader(), RouteCaller()
        self.playbook, self.picker = Playbook(), TargetPicker()
        self.shown = PlayShown()
        self._clear()

    def _clear(self) -> None:
        self._ground: Optional[Ground] = None
        self._roles: Optional[Roles] = None
        self._order: list[int] = []  # box ids of the offense, in the order roles uses
        self._start: Optional[np.ndarray] = None  # where they lined up, in yards
        self._last: Optional[np.ndarray] = None
        self._paths: dict[int, list[tuple[float, np.ndarray]]] = {}
        self._snap: Optional[float] = None
        self._target: Optional[np.ndarray] = None
        self._chosen: Optional[int] = None
        self._caught: Optional[int] = None
        self._thrown: Optional[float] = None
        self._in_the_open = 0  # times the ball was seen clear of every player
        self._doubts: set[int] = set()  # boxes too doubtful to highlight
        self._late: dict[int, float] = {}  # receivers first seen after the snap: row, seconds
        self._guessed: set[int] = set()  # boxes taken to be a player who was hidden
        self._strangers: set[int] = set()  # already on screen at the snap, but in no role
        self._ball = BallFinder()
        self._camera = Camera()
        self._spots: dict[int, SmoothSpot] = {}  # by box id
        self._lines: dict[int, SteadyLine] = {}
        self._others: dict[int, SteadyLine] = {}  # for the second likeliest routes
        self._names: dict[int, str] = {}  # likeliest route for each box
        self._named_at: dict[int, float] = {}  # when that last changed
        self._said: dict[int, Held] = {}  # chance shown for each box
        self._passing = Held(SETTLE, 0.02)
        self._lined_up: dict[int, np.ndarray] = {}  # where each defender stood at the snap
        self._guards: dict[int, int] = {}  # receiver to defender, box ids
        self._matched: dict[int, int] = {}  # defender's box to the receiver across at the snap
        self._alignment = np.zeros(4)  # how close they stood
        self._kinds: Optional[np.ndarray] = None  # chance of each coverage
        self._call = HeldWord(0.7)
        self._chosen_at = -1.0
        self._rivals: list[int] = []  # boxes of the defense
        self._read_at: Optional[float] = None
        self._set_up_at = -1.0
        self.shown = PlayShown()

    def update(
        self,
        frame: np.ndarray,
        tracker: PlayerTracker,
        phase: str,
        now: float,
        before: float = 0.58,
        offense_color: Optional[int] = None,
        player_of: Callable[[Track], Optional[Player]] = lambda track: None,
        route_names: Optional[list[str]] = None,
        target_share: Callable[[Player], float] = lambda player: 0.0,
        situation: Optional[Situation] = None,
        told: Optional[Coverage] = None,
        outside: float = 0.4,
    ) -> PlayShown:
        """before is the chance of a pass before the snap, and outside the chance that a run
        goes wide. told is the coverage, when someone said it. Call once per frame."""
        self._situation, self._told, self._outside = situation, told, outside
        if tracker.scene_cut or (phase == "waiting" and self._snap is not None):
            self._clear()
        tracks = {t.id: t for t in tracker.live()}
        players = {i: player_of(t) for i, t in tracks.items()}
        self._now = now
        still = np.mean(tracker.speeds() > 1.2) < 0.15 if tracks else False
        if self._ground is not None:
            self._camera.update(frame, np.array([t.box for t in tracks.values()]))
        if phase == "set" and now - self._set_up_at > 0.4 and still:
            self._set_up(frame, tracker, tracks, players, offense_color, now)
        if self._ground is None:
            return self.shown
        if phase == "live" and self._snap is None:
            self._find_snap(now)
        self._move(tracks, now)
        self.shown = self._read(tracks, players, now, before, route_names, target_share)
        self._watch_ball(frame, tracks, now)
        return self.shown

    # ---- before the snap -------------------------------------------------
    def _set_up(self, frame, tracker, tracks, players, offense_color, now) -> None:
        self._set_up_at = now
        camera = Camera()
        camera.update(frame, np.zeros((0, 4)))  # so the next frame is compared with this one
        whole = _drop_doubles(list(tracks.values()))
        sides = {k: [t for t in whole if t.group == k] for k in (0, 1)}
        if min(map(len, sides.values())) < 4 or len(sides[0]) + len(sides[1]) < 12:
            return
        everyone = sides[0] + sides[1]
        feet = np.array([t.feet for t in everyone])
        heights = np.array([t.height for t in everyone])
        marks = field_lines.find_marks(frame, np.array([t.box for t in tracks.values()]))
        whole_field = Ground(feet, heights)
        if not whole_field.measure(marks, frame.shape[1], self._ground):
            return  # a close or low view, where routes would land in the wrong place
        best = None
        for color in (0, 1) if offense_color is None else (offense_color,):
            ground = copy(whole_field)
            mine = self._drop_far(ground, sides[color])
            offense = np.array([t.feet for t in mine])
            defense = np.array([t.feet for t in sides[1 - color]])
            groups = [p.group if (p := players[t.id]) else None for t in mine]
            roles = ground.line_up(offense, defense, groups)
            spots = ground.to_field(offense)
            odd = (np.abs(spots[:, 1]) > 28) | (spots[:, 0] < -10) | (spots[:, 0] > 4)
            if odd.any() and (~odd).sum() >= 4:  # staff at the sideline, officials
                mine = [t for t, out in zip(mine, odd) if not out]
                offense = offense[~odd]
                groups = [g for g, out in zip(groups, odd) if not out]
                roles = ground.line_up(offense, defense, groups)
            # The defense has players deep downfield. The offense has a quarterback.
            a, d = ground.to_field(offense)[:, 0], ground.to_field(defense)[:, 0]
            score = len(roles.line) + 2 * (roles.quarterback is not None)
            score += 0.4 * (d.max() + a.min())
            if best is None or score > best[0]:
                best = score, ground, roles, [t.id for t in mine], color
        if best is None:
            return
        _, self._ground, self._roles, self._order, self.color = best
        spots = np.array([tracks[i].feet for i in self._order])
        self._start = self._ground.to_field(spots)
        self._last = self._start.copy()
        self._paths, self._spots, self._target, self._camera = {}, {}, None, camera
        for i, t in tracks.items():  # they have been standing, so the past few frames still fit
            trail = np.array(t.trail)[-12:]
            for when, *spot in trail:
                self._look(i, when, np.array(spot) + tracker.pan, t.height)

    @staticmethod
    def _drop_far(ground: Ground, people: list[Track]) -> list[Track]:
        """Staff on the sidelines sometimes wear a team's color."""
        across = ground.yard([t.feet[1] for t in people])
        x = np.array([t.feet[0] for t in people])
        gap = np.abs(x - np.median(x)) / across
        near = [t for t, far in zip(people, gap) if far < 27]
        return near if len(near) >= 4 else people

    def _find_snap(self, now: float) -> None:
        """The clock notices the snap a moment late. Look back for when people started."""
        times = np.arange(now - 1.0, now + 0.01, 0.1)
        moves = []
        for path in self._paths.values():
            if len(path) > 3 and path[0][0] < now - 0.9:
                line = _sample(path, times)
                moves.append(np.linalg.norm(line - line[0], axis=1))
        self._strangers = set(self._paths) - set(self._order)
        self._snap = now - 0.4
        if len(moves) >= 6:
            started = (np.array(moves) > 0.45).mean(0) > 0.35
            if started.any():
                self._snap = float(times[started.argmax()] - 0.2)

    # ---- as it happens ---------------------------------------------------
    def _move(self, tracks, now: float) -> None:
        """Note where everyone is, in yards."""
        if not tracks:
            return
        spots = self._camera.fixed([t.feet for t in tracks.values()])
        for (i, t), spot in zip(tracks.items(), spots):
            if t.seen_at == now or i not in self._paths:
                self._look(i, now, spot, t.height)
            else:
                self._spots[i].coast(now)
        self._pick_up_lost(tracks, now)
        for row, i in enumerate(self._order):
            if self._paths.get(i):
                self._last[row] = self._paths[i][-1][1]

    def _look(self, i: int, now: float, feet: np.ndarray, height: float) -> None:
        """One look at a player. feet is a fixed point in the picture."""
        off = WOBBLE * height * np.array([[0, 0], [1, 0], [0, 1]])
        spot, right, down = self._ground.to_field(feet + off)
        across, along = right - spot, down - spot  # a pixel of depth is worth more yards
        noise = np.outer(across, across) + np.outer(along, along) + 0.01 * np.eye(2)
        if i in self._spots:
            self._spots[i].see(now, spot, noise)
        else:
            self._spots[i] = SmoothSpot(now, spot, noise)
        self._paths.setdefault(i, []).append((now, self._spots[i].spot))

    def _pick_up_lost(self, tracks, now: float) -> None:
        """A player who was hidden comes back as a new box. Match them by where they should be."""
        if self._snap is None:
            return
        new = [
            i
            for i, t in tracks.items()
            if i not in self._order and t.group in (self.color, -1) and i not in self._strangers
        ]
        pairs = []
        for row, old in enumerate(self._order):
            path = self._paths.get(old)
            seen = old in tracks and now - tracks[old].seen_at < 0.2
            if seen or not path or not new:
                continue
            gone = now - path[-1][0]
            expected = path[-1][1] + self._speed(old) * min(gone, 0.8)
            for i in new:
                gap = np.linalg.norm(self._paths[i][-1][1] - expected)
                if gap < 1.5 + 2.5 * gone:
                    pairs.append((gap, row, old, i))
        # The closest pair first, or a receiver could take over a lineman's new box.
        for _, row, old, i in sorted(pairs):
            if self._order[row] == old and i in new:
                new.remove(i)
                path = self._paths[old]
                self._order[row] = i
                self._guessed.add(i)
                if old in tracks:
                    before, after = tracks[old], tracks[i]
                    if before.name and not after.name:
                        after.name, after.team, after.jersey = (
                            before.name,
                            before.team,
                            before.jersey,
                        )
                        after.side, before.name = before.side, None
                self._paths[i] = path + [p for p in self._paths[i] if p[0] > path[-1][0]]
                for kept in (self._lines, self._others, self._names, self._named_at, self._said):
                    if old in kept:
                        kept[i] = kept.pop(old)
                if self._chosen == old:
                    self._chosen = i

    def _speed(self, i: int) -> np.ndarray:
        """Yards a second."""
        return self._spots[i].speed

    def _moved(self, row: int, now: float) -> np.ndarray:
        """Movement since the snap, every STEP seconds."""
        path = self._paths.get(self._order[row], [])
        if self._snap is None or now - self._snap < STEP or len(path) < 2:
            return np.zeros((1, 2))
        began = self._snap + self._late.get(row, 0.0)
        times = began + np.arange(max(0, int((now - began) / STEP)) + 1) * STEP
        line = _sample(path, times) - self._start[row]
        line[0] = 0
        return line

    def _read(self, tracks, players, now, before, route_names, target_share) -> PlayShown:
        roles, seconds = self._roles, None if self._snap is None else now - self._snap
        look = self._look_of(players)
        passing = before
        if seconds is not None:
            features = self._pass_signs()
            passing = routes.pass_chance(self.learned, before, seconds, features)
            if self._thrown is not None:
                passing = max(passing, self._sure_of_throw())
        gone = now - (self._read_at if self._read_at is not None else now)
        self._read_at = now
        said = self._passing.update(now, passing)
        passing = self._passing.value
        shown = PlayShown(passing=said, seconds=seconds, ball=self.shown.ball)
        shown.away = {
            i for i in tracks if self._paths.get(i) and abs(self._paths[i][-1][1][1]) > 29
        }
        shown.resting = {i for r, i in enumerate(self._order) if r not in roles.runners}
        self._add_receivers(tracks)
        shown.paths = self._everyone_else(tracks, now, seconds, passing)
        self._quarterback_drop(tracks, seconds, passing, now, shown)
        rows = [
            r
            for r in roles.runners
            if (t := tracks.get(self._order[r])) is not None
            and t.group != 1 - self.color  # a box can slide onto the defender next to them
            and now - t.seen_at < 0.5
        ]
        if not rows:
            return shown

        # Lines show the routes of a pass until it clearly is a run.
        likely = max(passing, 0.95) if passing > 0.35 else passing
        guesses, speeds, situation = [], [], self._situation
        depths = {name: self.caller.depth(name, situation) for name in routes.CUTS_AT_CATCH}
        calls = []
        for r in rows:
            player, back = players[self._order[r]], self._is_back(r)
            habits = None
            if player and player.routes and route_names:
                habits = dict(zip(route_names, player.routes))
            man = self.shown.defense.man if self.shown.defense.words else 0.3
            calls.append(
                self.caller.chances(
                    _group(player), self._start[r, 1], back, situation, man, habits,
                    seconds or 0.0, look, player.name if player else "",
                )  # fmt: skip
            )
        early = seconds is None and len(rows) <= 6
        first = []
        if early:
            where = places(list(self._start[rows, 1]), [self._is_back(r) for r in rows])
            plays = likely_plays(calls, where)
            first = plays[0][1]
            past = situation and self.playbook.past(situation, look)
            names = [name for name, _ in plays[:3]]
            seen = self._cues(tracks, look)
            shown.call = CallShown(names, 1 - said, self._outside > 0.5, look, seen, past or None)
        for r, expected, name in zip(rows, calls, first or [None] * len(rows)):
            i, across = self._order[r], self._start[r, 1]
            place = lined_up(across, self._is_back(r))
            if name is None and now - self._named_at.get(i, -1.0) < STAY:
                name = self._names.get(i)  # shown long enough to read before it changes
            missed = round(self._late.get(r, 0.0) / STEP)
            stays = 1 - likely * (1 - routes.STAYS_IN[place])
            guesses.append(
                routes.read_route(
                    self.learned.book,
                    self._moved(r, now),
                    -1 if across > 0 else 1,
                    expected,
                    stays,
                    depths,
                    self._speed(i),
                    self._names.get(i),
                    name,
                    missed,
                    self._start[r, 0],
                )
            )
            speeds.append(self._speed(i))
        speeds = np.array(speeds)
        spots = self._last[rows]
        shares = np.array(
            [target_share(p) if (p := players[self._order[r]]) else 0.0 for r in rows]
        )
        backs = np.array([self._is_back(r) for r in rows])
        shares = np.where(shares > 0, shares, np.where(backs, BACK_SHARE, OTHER_SHARE))
        others = [i for i, t in tracks.items() if t.group == 1 - self.color and self._paths.get(i)]
        self._rivals = others
        self._read_coverage(rows, others, tracks, now, gone, passing, shown)
        full, self._doubts = np.zeros(len(self._order)), set()
        q = roles.quarterback
        if passing >= 0.5:  # also once the ball is thrown
            d = [self._spots[i].spot for i in others]
            seen = how_open(spots, speeds, d, [self._speed(i) for i in others])
            down, distance = (situation.down, situation.distance) if situation else (1, 10)
            if (seconds or 0) < STEP:  # everybody is standing, so only the usual counts
                seen.room[:], seen.loose[:], seen.deep[:], seen.still[:] = 3, 3, 5, False
            chances = self.picker.chances(seen, shares, down, distance)
            trust = np.array([self._trust(r, tracks, now, seconds or 0) for r in rows])
            chances *= trust
            chances /= chances.sum()
            if self._thrown is not None:
                sure = self._sure_of_throw()
                lands = self._where_it_lands([self._order[r] for r in rows], tracks, trust)
                chances = (1 - sure) * chances + sure * lands
            full[rows] = chances
            self._doubts = {self._order[r] for r, t in zip(rows, trust) if t < HIDDEN * 0.7}
        elif seconds is not None and q is not None and self._paths.get(self._order[q]):
            full[[*rows, q]] = self._who_runs(rows, q, now)
        else:
            full[rows] = shares * (backs if backs.any() else 1)
            full /= full.sum()
        blend = 1 - np.exp(-gone / (0.1 if self._thrown is not None else SETTLE))
        self._target = full if self._target is None else (1 - blend) * self._target + blend * full

        self._choose(rows if passing >= 0.5 or q is None else [*rows, q])
        for r, guess, spot in zip(rows, guesses, spots):
            i = self._order[r]
            name, chance = guess.routes[0]
            if name != self._names.get(i):
                self._names[i], self._named_at[i] = name, now
            path = self._start[r] + guess.path
            if (seconds or 0) > 1.5 and spot[0] < 1 and np.hypot(*self._speed(i)) < 2:
                name = routes.BLOCK  # still standing behind the line
            running = i == self._chosen and passing < 0.5
            points = None if running else self._steady(i, path, now, ROUTE_BLUR)
            other = None
            if guess.other is not None and not running and not early:
                line = self._others.setdefault(i, SteadyLine(STEP, ROUTE_BLUR))
                other = line.update(now, self._start[r] + guess.other, spot)
                other = self._drawn(other)
            target = float(self._target[r] * (passing if passing >= 0.5 else 1 - passing))
            if running:
                name = "run"
                points = self._steady(i, self._run_path(r, seconds, len(path)), now)
            said = self._said.setdefault(i, Held())
            shown.lines[i] = RouteLine(
                name,
                chance,
                points,
                said.update(now, target),
                i == self._chosen and i not in self._doubts,
                [] if running else guess.routes,
                other,
                round(float(guess.path[:, 0].max())) if name in routes.CUTS_AT_CATCH else None,
            )
            near = self.nearest_opponent(i) if i == self._chosen and not running else None
            if seconds is not None and near:
                shown.lines[i].room, shown.lines[i].deep = near[1], float(spot[0])
        if q is not None and self._chosen == self._order[q] and self._chosen in tracks:
            path = self._steady(self._chosen, self._run_path(q, seconds, 16), now)
            keeps = float(self._target[q] * (1 - passing))
            shown.lines[self._chosen] = RouteLine("run", 1.0, path, keeps, True)
        return shown

    def _cues(self, tracks, look: Look) -> dict[str, float]:
        """What the call model wants to know, as far as it can be seen."""
        seen = {}
        if self._roles.quarterback is not None:
            seen = {"shotgun": float(look.gun == "gun"), "under": float(look.gun == "under")}
            seen["bf"] = float(sum(self._is_back(r) for r in self._roles.runners))
        rivals = [
            self._spots[i].spot
            for i, t in tracks.items()
            if t.group == 1 - self.color and i in self._spots
        ]
        if len(rivals) in (10, 11, 12):  # with more of them hidden the count would be too low
            seen["box"] = float(sum(deep < BOX and abs(across) < BOX for deep, across in rivals))
        return seen

    def _look_of(self, players) -> Look:
        """Who is on the field and how the quarterback stands, from where everyone lined up."""
        roles, backs, tight = self._roles, 0, 0
        for r in roles.runners:
            if r >= len(self._start) or r in self._late:
                continue
            player = players.get(self._order[r])
            if self._is_back(r):
                backs += 1
            elif player is not None:
                tight += player.position == "TE"
            else:
                tight += lined_up(self._start[r, 1], False) == "tight"
        q = roles.quarterback
        gun = q is None or self._start[q, 0] < UNDER_CENTER
        known = 4 <= len(roles.runners) <= 6
        people = f"{min(backs, 2)}{min(tight, 3)}" if known else ""
        return Look(people, "gun" if gun else "under")

    def _steady(self, i: int, path: np.ndarray, now: float, blur: float = 2.0) -> np.ndarray:
        """Ease a box's line toward this path. Returns pixels in the current frame."""
        line = self._lines.setdefault(i, SteadyLine(STEP, blur))
        return self._drawn(line.update(now, path, self._spots[i].spot))

    def _everyone_else(self, tracks, now, seconds, passing) -> dict[int, np.ndarray]:
        """Where defenders are heading. Players still locked up at the line get no path."""
        ids = [i for i in tracks if len(self._paths.get(i, [])) > 3]
        if seconds is None or len(ids) < 6:
            return {}
        times = now - np.arange(PAST, -1, -1) * STEP
        past = np.stack([_sample(self._paths[i], times) for i in ids], 1)
        paths, steps = {}, np.arange(0, 1.55, STEP)
        for i, forecast in zip(ids, self.motion.predict(past, STEP)):
            if i in self._order or (passing >= 0.35 and i in self._lined_up):
                continue
            spot = self._spots[i].spot
            ends = np.vstack([[0, 0], forecast.path])
            path = spot + np.stack([np.interp(steps, (0, 0.5, 1, 1.5), e) for e in ends.T], 1)
            points = self._steady(i, path, now)
            if np.linalg.norm(path[-1] - spot) > 1.5 and not (abs(spot) < (3, 5)).all():
                paths[i] = points
        return paths

    def _run_path(self, r: int, seconds: Optional[float], steps: int) -> np.ndarray:
        """Where a runner is likely to go: through the line or around it, then upfield."""
        times = np.arange(steps) * STEP
        if seconds is not None and seconds > 0.6:
            return self._spots[self._order[r]].spot + self._speed(self._order[r]) * times[:, None]
        start, across = self._start[r], self._start[self._roles.runners, 1]
        strong = 1.0 if np.sum(np.sign(across)) >= 0 else -1.0  # the side with more receivers
        gap = np.array([0.0, strong * (6.5 if self._outside > 0.5 else 1.5)])
        first, turn = np.linalg.norm(gap - start), np.degrees(np.arctan2(*(gap - start)[::-1]))
        path = start + routes.run_routes([[first, turn, 7.0, strong * 4, 5.5, 0.2]])[0]
        path = path[min(round((seconds or 0) / STEP), len(path) - 1) :][:steps]
        return np.vstack([path, np.repeat(path[-1:], steps - len(path), 0)])

    def _read_coverage(self, rows, rivals, tracks, now, gone, passing, shown) -> None:
        """Which coverage it looks like, who is on whom, and where each defender is going."""
        seconds = shown.seconds
        if seconds is None:
            self._lined_up = {i: self._spots[i].spot for i in rivals}
        ids = [i for i in self._lined_up if i in tracks and i in self._spots]
        if passing < 0.35:
            return  # on a run everyone goes to the ball, which the motion model knows
        # With too many out of sight, or everyone chasing a thrown ball, there is nothing new.
        if len(ids) < 5 or self._thrown is not None:
            shown.defense = CoverageShown(self.shown.defense.words, self.shown.defense.man)
            return
        starts = np.array([self._lined_up[i] for i in ids])
        here = np.array([self._spots[i].spot for i in ids])
        covering = coverage.in_coverage(starts)
        runners = [self._order[r] for r in rows]
        before = {
            runners.index(r): ids.index(d)
            for r, d in self._guards.items()
            if r in runners and d in ids
        }
        pairs = coverage.who_guards([self._spots[i].spot for i in runners], here, covering, before)
        self._guards = {runners[r]: ids[d] for r, d in pairs.items()}

        deep = int(((starts[:, 0] > coverage.DEEP[0]) & (np.abs(starts[:, 1]) < 17)).sum())
        dropped = int((here[:, 0] > coverage.DEEP[1]).sum()) if (seconds or 0) > 1.4 else None
        signs = self._coverage_signs(pairs, rows, ids, starts, here, deep, seconds)
        chances = self.coverage.chances(
            self._situation, deep, dropped, signs, seconds or 0.0, self._told
        )
        ease = 1 - np.exp(-gone / SETTLE)
        self._kinds = (
            chances if self._kinds is None else self._kinds + ease * (chances - self._kinds)
        )
        words, man = coverage.call(self._kinds, self.shown.defense.words)
        shown.defense = CoverageShown(self._call.update(now, words), man)

        on = {d: r for r, d in self._guards.items()}
        steps = np.arange(0, AHEADS[-1] + STEP / 2, STEP)
        for i, start, spot in zip(ids, starts, here):
            if not coverage.in_coverage(start[None])[0]:
                continue
            r = on.get(i)
            theirs = None if r is None else self._spots[r].spot
            ends = self.coverage.path(
                seconds or 0.0, start, spot - start, self._speed(i),
                theirs, None if r is None else self._speed(r),
            )  # fmt: skip
            ends = np.vstack([[0, 0], ends])
            path = np.stack([np.interp(steps, (0, *AHEADS), e) for e in ends.T], 1) + spot
            shown.paths[i] = self._steady(i, path, now)
            if shown.defense.words.startswith("ZONE"):
                turn = np.linspace(0, 2 * np.pi, 25)
                around = np.stack([ZONE[0] * np.cos(turn), ZONE[1] * np.sin(turn)], 1)
                middle = self._lines[i].end
                shown.defense.zones[i] = self._drawn(middle + around)
        if shown.defense.words.startswith("MAN"):
            shown.defense.guards = {d: r for d, r in on.items()}

    def _coverage_signs(self, pairs, rows, ids, starts, here, deep, seconds) -> np.ndarray:
        """What separates man from zone. Each defender is judged by the receiver they lined up
        on, also when somebody else is nearer later."""
        if seconds is None:
            self._matched = {ids[d]: rows[r] for r, d in pairs.items()}
            gaps = [starts[d] - self._start[rows[r]] for r, d in pairs.items()]
            self._alignment = coverage.lined_up(np.reshape(gaps, (-1, 2)), deep)
        on = [(d, self._matched[i]) for d, i in enumerate(ids) if i in self._matched]
        d, r = [d for d, _ in on], [r for _, r in on]
        gaps = starts[d] - self._start[r]
        moves = coverage.followed(gaps, self._last[r] - self._start[r], here[d] - starts[d])
        return np.r_[self._alignment, moves if seconds else np.zeros(4)]

    def _quarterback_drop(self, tracks, seconds, passing, now, shown) -> None:
        """Before a pass the quarterback backs up to about seven and a half yards deep."""
        q = self._roles.quarterback
        if q is None or passing < 0.5 or (seconds or 0) > 0.8 or self._order[q] not in tracks:
            return
        spot = self._spots[self._order[q]].spot
        depth = np.linspace(spot[0], min(spot[0], -7.5), 16)
        path = np.c_[depth, np.full(16, spot[1])]
        shown.paths[self._order[q]] = self._steady(self._order[q], path, now)

    def _pass_signs(self) -> Optional[np.ndarray]:
        early = Roles(
            self._roles.quarterback,
            self._roles.line,
            [r for r in self._roles.runners if r not in self._late],
            self._roles.ball,
        )
        return routes.pass_features(self._last - self._start, self._start, early)

    def _add_receivers(self, tracks) -> None:
        """Someone in the offense's color well away from the line is a receiver, even if they
        were hidden or in the wrong color before the snap."""
        if self._snap is None:
            return
        for i, t in tracks.items():
            path = self._paths.get(i)
            if i in self._order or t.group != self.color or t.hits < 6 or not path:
                continue
            deep, across = path[-1][1]
            if abs(across) < 7 and deep < 6 and self._crowd(i, tracks) >= 2:
                continue  # a blocker in the pile, in a new box
            if 26 > abs(across) and (abs(across) > 7 or deep > 3) and deep < 45:
                self._order.append(i)
                self._guessed.add(i)
                first = next((s for when, s in path if when >= self._snap), path[-1][1])
                self._start = np.vstack([self._start, first])
                self._last = np.vstack([self._last, path[-1][1]])
                self._roles.runners.append(len(self._order) - 1)
                if path[0][0] > self._snap + 0.3:
                    self._late[len(self._order) - 1] = path[0][0] - self._snap
                if self._target is not None:
                    self._target = np.append(self._target, 0.0)

    def _sure_of_throw(self) -> float:
        """A brown speck that soon stops, or is never clear of the players, may be a sleeve."""
        flight = self._ball.flight
        if self._caught is not None:
            return 1.0
        sure = min(1.0, (flight[-1][0] - flight[0][0]) / SURE)
        sure *= 1.0 if self._in_the_open >= 2 else 0.2
        return 0.4 * sure if self._ball.landed else sure

    def _where_it_lands(self, ids: list[int], tracks, trust) -> np.ndarray:
        """Compare the ball's arc with the receivers, in the picture."""
        flight = np.array(self._ball.flight)
        feet = self._camera.fixed([tracks[i].feet for i in ids])
        chest = self._camera.fixed([tracks[i].feet - [0, 0.65 * tracks[i].height] for i in ids])
        yard = self._ground.yard(feet[:, 1]).mean()
        since = max(0.0, self._now - flight[-1, 0])
        ahead = np.array([self._last[self._order.index(i)] + self._speed(i) * 0.3 for i in ids])
        now = np.array([self._last[self._order.index(i)] for i in ids])
        speeds = (self._ground.to_picture(ahead) - self._ground.to_picture(now)) / 0.3 / yard
        reach = np.linalg.norm(chest - flight[-1, 1:], axis=1) / yard
        best = int(reach.argmin())
        long = flight[-1, 0] - flight[0, 0] > 0.35 and self._in_the_open >= 2
        if long and reach[best] < 1.2 and trust[best] >= HIDDEN and not self._ball.landed:
            self._ball.landed = True
            self._caught = ids[best]
        if self._caught in ids:
            return np.array([0.97 if i == self._caught else 0.03 / len(ids) for i in ids])
        spots = chest / yard - speeds * since
        return routes.thrown_to(flight[:, 0], flight[:, 1:] / yard, spots, speeds, fall=FALL)

    def _drawn(self, spots: np.ndarray) -> np.ndarray:
        """Field yards to pixels in the current frame."""
        return self._camera.current(self._ground.to_picture(spots))

    def _is_back(self, r: int) -> bool:
        """Behind the line, and not a receiver who lined up a step back out wide."""
        return bool(self._start[r, 0] < -2 and abs(self._start[r, 1]) < 6)

    def _who_runs(self, rows, q: int, now: float) -> np.ndarray:
        """Chance each of these, and last the quarterback, has the ball on a run."""
        times = np.arange(self._snap, max(now, self._snap + STEP), STEP)
        paths = np.array([_sample(self._paths[self._order[r]], times) for r in (*rows, q)])
        speeds = np.array([self._speed(self._order[r]) for r in (*rows, q)])
        backs = np.array([self._is_back(r) for r in rows])
        return runner_chances(paths[:-1], speeds[:-1], paths[-1], speeds[-1], backs)

    def _trust(self, r: int, tracks, now: float, seconds: float) -> float:
        """Lower when this may be somebody else: a box picked up later, one on top of another
        player, or one in the middle of the blocking."""
        i = self._order[r]
        sure = HIDDEN if i in self._guessed or r in self._late else 1.0
        if now - tracks[i].seen_at > 0.15:
            sure *= 0.5
        x1, y1, x2, y2 = tracks[i].box
        for j, t in tracks.items():
            wide = min(x2, t.box[2]) - max(x1, t.box[0])
            tall = min(y2, t.box[3]) - max(y1, t.box[1])
            if j != i and wide > 0 and tall > 0 and wide * tall > 0.6 * (x2 - x1) * (y2 - y1):
                sure *= HIDDEN
                break
        here = self._spots[i].spot
        if seconds > 0.8 and abs(here[1]) < 5 and -3 < here[0] < 4:
            sure *= HIDDEN / 2 if self._crowd(i, tracks) >= 2 else 1.0
        return sure

    def _crowd(self, i: int, tracks) -> int:
        """Players within two yards of this one."""
        here = self._paths[i][-1][1]
        others = [self._paths[j][-1][1] for j in tracks if j != i and self._paths.get(j)]
        return sum(np.linalg.norm(there - here) < 2 for there in others)

    def _choose(self, rows) -> None:
        """Highlight the likeliest to get the ball, without jumping back and forth."""
        score = self._target
        best = max(rows, key=lambda r: score[r])
        current = self._order.index(self._chosen) if self._chosen in self._order else None
        early = self._thrown is None and self._now - self._chosen_at < STAY
        if current not in rows or (not early and score[best] > SWITCH * score[current]):
            if self._order[best] != self._chosen:
                self._chosen_at = self._now
            self._chosen = self._order[best]

    def speed_of(self, i: int) -> Optional[float]:
        """Yards a second, once the play has started."""
        if self._snap is None or i not in self._spots:
            return None
        return float(np.linalg.norm(self._spots[i].speed))

    def opposite(self, i: int) -> Optional[int]:
        """The box of the defender likeliest to be on this receiver, or the other way around."""
        pairs = {**self._guards, **{d: r for r, d in self._guards.items()}}
        return pairs.get(i)

    def nearest_opponent(self, i: int) -> Optional[tuple[int, float]]:
        """The closest defender's box and how many yards away they are."""
        gaps = {
            j: float(np.linalg.norm(self._spots[j].spot - self._spots[i].spot))
            for j in self._rivals
            if j in self._spots and i in self._spots
        }
        return min(gaps.items(), key=lambda item: item[1]) if gaps else None

    # ---- the ball --------------------------------------------------------
    def _watch_ball(self, frame, tracks, now) -> None:
        if self._snap is None:
            return
        roles, camera = self._roles, self._camera
        passer = None if roles.quarterback is None else tracks.get(self._order[roles.quarterback])
        hands, foot = None, self._ground.to_picture(np.zeros(2))[0]
        if passer:
            hands, foot = camera.fixed(
                [(passer.feet[0], passer.box[1] + 0.3 * passer.height), passer.feet]
            )
        yard = float(self._ground.yard(foot[1]))
        before = len(self._ball.flight)
        self._ball.update(frame, camera, now, yard, hands, now - self._snap > 0.5)
        flight = self._ball.flight
        if not flight:
            self._in_the_open = 0
        for _, *spot in flight[before:] if before else flight[-1:]:
            (x, y), *_ = camera.current([spot])
            boxes = np.array([t.box for t in tracks.values()])
            inside = (boxes[:, 0] < x) & (x < boxes[:, 2]) & (boxes[:, 1] < y) & (y < boxes[:, 3])
            self._in_the_open += not inside.any()
        self._thrown = flight[0][0] if flight else None
        spots = [(*self._ground.to_picture(np.zeros(2))[0], False)]
        if flight:
            spots += [(x, y, True) for _, x, y in flight]
        elif hands is not None:
            spots.append((*hands, False))
        points = camera.current([spot[:2] for spot in spots])
        ball = [(float(x), float(y), spot[2]) for (x, y), spot in zip(points, spots)]
        if self._ball.landed and self._chosen in tracks:
            # Out of sight, so it is probably with the receiver it was going to.
            self.shown.carrier = self._chosen
            t = tracks[self._chosen]
            ball.append((float(t.feet[0]), float(t.feet[1] - 0.6 * t.height), False))
        self.shown.ball = ball


def _drop_doubles(people: list[Track]) -> list[Track]:
    """One player sometimes gets two boxes. Keep the taller."""
    kept: list[Track] = []
    for t in sorted(people, key=lambda t: -t.height):
        area = (t.box[2] - t.box[0]) * t.height
        doubled = False
        for other in kept:
            low, high = np.maximum(t.box[:2], other.box[:2]), np.minimum(t.box[2:], other.box[2:])
            doubled |= t.group == other.group and np.clip(high - low, 0, None).prod() > 0.6 * area
        if not doubled:
            kept.append(t)
    return kept


def _sample(path: list[tuple[float, np.ndarray]], times: np.ndarray) -> np.ndarray:
    when = np.array([t for t, _ in path])
    spots = np.array([p for _, p in path])
    return np.stack([np.interp(times, when, spots[:, k]) for k in (0, 1)], 1)
