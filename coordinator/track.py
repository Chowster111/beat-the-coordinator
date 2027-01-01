"""Follows detected players from frame to frame and forecasts where they are heading."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .motion import PAST, Forecast, MotionModel

PLAYER_YARDS = 2.05  # a standing player in a helmet
SQUASH = 0.5  # how much shorter a yard of depth looks than a yard across, from a TV angle
STRIDE = (
    4.0  # how much farther to look for someone when frames come slowly, in player heights a second
)
LOST_AFTER = 0.8  # seconds without a detection
MOST_OFFICIALS = 6  # in one picture


@dataclass
class Track:
    """One person followed across frames. Positions are pixels, with camera movement removed."""

    id: int
    box: np.ndarray  # x1, y1, x2, y2 in the current frame
    seen_at: float
    trail: deque = field(default_factory=lambda: deque(maxlen=60))  # (time, x, y) at the feet
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))  # pixels a second
    hits: int = 1
    color: Optional[np.ndarray] = None  # what the uniform looks like, from uniform()
    stripes: float = 0.0  # 0 to 1, how often they looked like an official lately
    official: bool = False
    group: int = -1  # 0 or 1, the two jersey colors
    side: Optional[str] = None  # offense or defense, once read
    jersey: Optional[int] = None
    name: Optional[str] = None
    team: Optional[str] = None
    forecast: Optional[Forecast] = None

    @property
    def feet(self) -> np.ndarray:
        return np.array([(self.box[0] + self.box[2]) / 2, self.box[3]])

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])


def camera_shift(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """Pixels the picture moved between two small gray frames, by phase correlation."""
    window = np.outer(np.hanning(before.shape[0]), np.hanning(before.shape[1]))
    a = np.fft.rfft2((before - before.mean()) * window)
    b = np.fft.rfft2((after - after.mean()) * window)
    cross = b * np.conj(a)
    surface = np.fft.irfft2(cross / (np.abs(cross) + 1e-6), before.shape)
    peak = np.array(np.unravel_index(surface.argmax(), surface.shape), float)
    for axis, size in enumerate(surface.shape):
        # fit a curve through the peak and its neighbors for a fraction of a pixel
        around = [int(p) for p in peak]
        values = []
        for step in (-1, 0, 1):
            around[axis] = (int(peak[axis]) + step) % size
            values.append(surface[tuple(around)])
        bend = values[0] - 2 * values[1] + values[2]
        if abs(bend) > 1e-9:
            peak[axis] += np.clip(0.5 * (values[0] - values[2]) / bend, -0.5, 0.5)
        if peak[axis] > size / 2:
            peak[axis] -= size
    return peak[::-1]  # x, y


def grass_share(frame: np.ndarray, points: np.ndarray) -> float:
    """Share of pixels that are green, among the points inside the picture."""
    height, width = frame.shape[:2]
    x, y = points.round().astype(int).T
    inside = (x >= 0) & (x < width) & (y >= 0) & (y < height)
    if not inside.any():
        return 0.0
    return float(is_grass(frame[y[inside], x[inside]]).mean())


def is_grass(pixels: np.ndarray) -> np.ndarray:
    blue, green, red = np.moveaxis(pixels.astype(int), -1, 0)
    return (green > blue + 12) & (green > red + 8)


def uniform(pixels: np.ndarray) -> np.ndarray:
    """A few numbers that are close for two players of the same team. Shares of plain colors
    hold up when a player is small or in shadow, where the average color turns gray."""
    blue, green, red = pixels.astype(float).T
    top = pixels.max(1) + 20.0
    warm, rosy = (red - blue) / top, (red - green) / top
    plain = [
        warm < -0.2,  # blue
        rosy > 0.25,  # red
        (warm > 0.25) & (rosy <= 0.25),  # yellow
        pixels.min(1) > 150,  # white
        pixels.max(1) < 75,  # black
    ]
    light = (blue + green + red) / 3
    tint = [0.24 * light, 0.6 * (blue - green), 0.6 * (red - green)]
    return np.r_[[120.0 * p.mean() for p in plain], [t.mean() for t in tint]]


def looks_official(shirt: np.ndarray, legs: np.ndarray) -> bool:
    """Black and white above, black below."""
    above, below = np.median(shirt, 0), np.median(legs, 0)
    return bool(
        np.median(np.ptp(shirt.astype(int), axis=1)) < 45
        and (shirt.mean(1) > 150).mean() > 0.12
        and np.ptp(below) < 25
        and below.mean() < min(80, 0.55 * above.mean())
    )


class FieldEdge:
    """Where the field ends: the outline of the grass, and a wide white sideline if one shows.

    Finding it takes a while, so it is found a few times a second and moved along with the
    camera in between."""

    EVERY = 0.8  # seconds

    def __init__(self):
        self._found_at: Optional[float] = None
        self._outline: Optional[np.ndarray] = None
        self._sideline: Optional[np.ndarray] = None  # the two ends, in pixels

    def inside(self, frame, boxes: np.ndarray, pan: np.ndarray, now: float) -> np.ndarray:
        """Which boxes have their feet on the field. All of them when it can't be made out.
        pan is the total camera movement."""
        import cv2

        keep = np.ones(len(boxes), bool)
        if len(boxes) < 8:
            return keep
        if self._found_at is None or not 0 <= now - self._found_at < self.EVERY:
            self._found_at = now
            self._find(frame, boxes, pan)
        feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]] - pan
        tall = float(np.median(boxes[:, 3] - boxes[:, 1]))
        if self._outline is not None:
            keep = np.array(
                [cv2.pointPolygonTest(self._outline, tuple(map(float, f)), True) for f in feet]
            )
            keep = keep > -0.15 * tall
        if self._sideline is not None:
            keep &= self._beyond(self._sideline, feet) < 0.1 * tall
        return keep

    @staticmethod
    def _beyond(line: np.ndarray, points: np.ndarray) -> np.ndarray:
        """How far to the left of the line each point is, walking from its first end."""
        along = (line[1] - line[0]) / np.linalg.norm(line[1] - line[0])
        return (points - line[0]) @ np.array([along[1], -along[0]])

    def _find(self, frame: np.ndarray, boxes: np.ndarray, pan: np.ndarray) -> None:
        import cv2

        self._outline = self._sideline = None
        scale = min(1.0, 960 / frame.shape[1])
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        boxes = boxes[:, :4] * scale
        feet = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
        tall = float(np.median(boxes[:, 3] - boxes[:, 1]))
        grass = is_grass(small).astype(np.uint8)
        whole = cv2.morphologyEx(grass, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        # joins the grass on both sides of a yard line
        whole = cv2.morphologyEx(whole, cv2.MORPH_CLOSE, np.ones((17, 17), np.uint8))
        _, labels, stats, _ = cv2.connectedComponentsWithStats(whole)
        if len(stats) < 2 or stats[1:, 4].max() < 0.2 * labels.size:
            return
        field_ = (labels == 1 + stats[1:, 4].argmax()).astype(np.uint8)
        edges, _ = cv2.findContours(field_, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        outline = cv2.convexHull(np.concatenate(edges)).reshape(-1, 2)
        self._outline = (outline / scale - pan).astype(np.float32)
        wide = max(3, round(0.07 * tall))  # yard lines are thinner than this
        near = cv2.boxFilter(grass.astype(np.float32), -1, (8 * wide, 8 * wide)) > 0.25
        white = (small.min(2) > 140) & (np.ptp(small.astype(int), axis=2) < 45) & near
        for x1, y1, x2, y2 in boxes.astype(int):
            white[max(0, y1) : max(0, y2), max(0, x1) : max(0, x2)] = False
        white = cv2.morphologyEx(white.astype(np.uint8), cv2.MORPH_OPEN, np.ones((wide, wide)))
        lines = cv2.HoughLinesP(white, 1, np.pi / 360, 60, minLineLength=240, maxLineGap=60)
        y, x = np.nonzero(field_[::8, ::8])
        ground, longest = np.c_[x, y] * 8.0, 0.0
        for line in [] if lines is None else lines.reshape(-1, 2, 2).astype(float)[:200]:
            length = float(np.linalg.norm(line[1] - line[0]))
            along = np.linspace(line[0], line[1], 60)
            painted = white[tuple(along.round().astype(int).T[::-1])].mean()
            if (self._beyond(line, ground) > 0).mean() > 0.5:
                line = line[::-1]  # the field is on the right
            few = (self._beyond(line, ground) > 2 * wide).mean() < 0.2
            outside = (self._beyond(line, feet) > 0.1 * tall).mean()
            if length * painted > longest and painted > 0.3 and few and outside < 0.6:
                longest, self._sideline = length * painted, line / scale - pan


def on_field(frame: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Drops the rows of people standing along the sidelines.

    A sideline shows up as many feet on one straight line with everyone else on the same
    side of it, and no grass beyond them. The line of scrimmage is straight too, but has
    grass on both sides.
    """
    keep = np.arange(len(boxes))
    rng = np.random.default_rng(0)
    for _ in range(3):
        rows = boxes[keep]
        if len(rows) < 16:
            break
        feet = np.c_[(rows[:, 0] + rows[:, 2]) / 2, rows[:, 3]]
        near = 0.4 * np.median(rows[:, 3] - rows[:, 1])
        best = None
        for i, j in rng.integers(0, len(rows), (400, 2)):
            along = feet[j] - feet[i]
            length = np.hypot(*along)
            if length < 6 * near:
                continue
            away = (
                along[0] * (feet[:, 1] - feet[i, 1]) - along[1] * (feet[:, 0] - feet[i, 0])
            ) / length
            line = np.abs(away) < near
            rest = away[~line]
            if line.sum() < 8 or len(rest) < 8:
                continue
            outside = min((rest > 0).sum(), (rest < 0).sum())
            if outside <= 0.12 * len(rest) and (best is None or line.sum() > best[0]):
                inward = 1 if (rest > 0).sum() > (rest < 0).sum() else -1
                normal = np.array([-along[1], along[0]]) / length
                beyond = feet[line] - normal * inward * 4.5 * near
                if grass_share(frame, beyond) > 0.35:
                    continue
                best = (line.sum(), away * inward > near)
        if best is None or best[1].sum() < 8:
            break
        keep = keep[best[1]]
    return keep


class PlayerTracker:
    def __init__(self, motion: Optional[MotionModel] = None):
        self.tracks: list[Track] = []
        self.motion = motion or MotionModel()
        self.pan = np.zeros(2)  # total camera movement so far
        self.pan_speed = np.zeros(2)  # pixels a second
        self._gray: Optional[np.ndarray] = None
        self._time: Optional[float] = None
        self._next_id = 1
        self._teams: Optional[np.ndarray] = None  # the two jersey colors
        self._edge = FieldEdge()
        self.scene_cut = False

    def reset(self) -> None:
        self.tracks, self._gray, self._time = [], None, None
        self.pan, self._edge = np.zeros(2), FieldEdge()

    def update(self, frame: np.ndarray, detections: np.ndarray, now: float) -> list[Track]:
        """frame is BGR, detections are x1, y1, x2, y2, score. Returns the live tracks."""
        shift = self._camera(frame)
        self.pan += shift
        if self.scene_cut:
            self._edge = FieldEdge()
        detections = detections[on_field(frame, detections)]
        detections = detections[self._edge.inside(frame, detections, self.pan, now)]
        elapsed = now - self._time if self._time is not None else 0.0
        self._time = now
        if self.scene_cut:
            self.tracks = []
            self.pan_speed = np.zeros(2)
        if elapsed > 0:
            self.pan_speed = 0.5 * self.pan_speed + 0.5 * shift / elapsed
        for t in self.tracks:
            t.box = t.box + np.tile(shift + t.velocity * elapsed, 2)
        unused = self._match(
            detections, now, 0.45 + STRIDE * float(np.clip(elapsed - 0.1, 0, 0.15))
        )
        for i in unused:
            track = Track(self._next_id, detections[i, :4].copy(), now)
            self._next_id += 1
            self._place(track, now)
            self.tracks.append(track)
        self.tracks = [t for t in self.tracks if now - t.seen_at < LOST_AFTER]
        self._uniforms(frame)
        live = self.live()
        self._teams_apart(live)
        self._forecast(live, now)
        return live

    def live(self) -> list[Track]:
        """The players. Officials are followed too, but left out here."""
        seen = [t for t in self.tracks if t.hits >= 3]
        players = [t for t in seen if not t.official]
        # More than that is a team in white shirts and black pants.
        return players if len(seen) - len(players) <= MOST_OFFICIALS else seen

    def _camera(self, frame: np.ndarray) -> np.ndarray:
        step = max(1, frame.shape[1] // 320)
        gray = frame[::step, ::step, 1].astype(np.float32)
        before, self._gray = self._gray, gray
        self.scene_cut = False
        if before is None or before.shape != gray.shape:
            return np.zeros(2)
        shift = camera_shift(before, gray)
        dx, dy = shift.round().astype(int)
        moved = np.roll(before, (dy, dx), (0, 1))
        self.scene_cut = bool(np.abs(moved - gray).mean() > 38)
        return np.zeros(2) if self.scene_cut else shift * step

    def _match(self, detections: np.ndarray, now: float, reach: float) -> list[int]:
        """Pair tracks with detections, best fit first. Returns detections left over.
        reach is how far someone can be from where they were expected, in player heights."""
        free = set(range(len(detections)))
        if not self.tracks or not free:
            return sorted(free)
        old = np.array([t.box for t in self.tracks])
        new = detections[:, :4]
        low = np.maximum(old[:, None, :2], new[None, :, :2])
        high = np.minimum(old[:, None, 2:], new[None, :, 2:])
        shared = np.clip(high - low, 0, None).prod(2)
        area = lambda b: (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])  # noqa: E731
        overlap = shared / (area(old)[:, None] + area(new)[None] - shared + 1e-6)
        feet = lambda b: np.c_[(b[:, 0] + b[:, 2]) / 2, b[:, 3]]  # noqa: E731
        gap = np.linalg.norm(feet(old)[:, None] - feet(new)[None], axis=2)
        far = gap / np.maximum(old[:, 3] - old[:, 1], 1)[:, None]
        fit = overlap - 0.5 * far
        fit[(overlap < 0.1) & (far > reach)] = -np.inf
        busy: set[int] = set()
        for flat in fit.ravel().argsort()[::-1]:
            i, j = divmod(int(flat), fit.shape[1])
            if fit[i, j] == -np.inf:
                break
            if i in busy or j not in free:
                continue
            busy.add(i)
            free.discard(j)
            track = self.tracks[i]
            track.box = 0.3 * track.box + 0.7 * new[j]
            track.seen_at, track.hits = now, track.hits + 1
            self._place(track, now)
        return sorted(free)

    def _place(self, track: Track, now: float) -> None:
        track.trail.append((now, *(track.feet - self.pan)))
        recent = np.array([p for p in track.trail if now - p[0] <= 0.5])
        if len(recent) < 3:  # a slow computer
            recent = np.array(track.trail)[-3:]
        if len(recent) >= 3:
            times = recent[:, 0] - recent[:, 0].mean()
            track.velocity = times @ recent[:, 1:] / max((times**2).sum(), 1e-6)

    def _uniforms(self, frame: np.ndarray) -> None:
        for t in self.tracks:
            if t.hits > 8 and t.hits % 3:  # well known by now, so look less often
                continue
            upper = self._cloth(frame, t, 0.0, 0.48)
            shirt, legs = self._cloth(frame, t, 0.2, 0.48), self._cloth(frame, t, 0.55, 0.8)
            if upper is None or legs is None or shirt is None:
                continue
            color = np.r_[uniform(upper), 0.4 * uniform(legs)]
            t.color = color if t.color is None else 0.9 * t.color + 0.1 * color
            t.stripes += max(0.15, 1 / t.hits) * (looks_official(shirt, legs) - t.stripes)
            t.official = t.stripes > (0.15 if t.official else 0.5)

    def _cloth(self, frame, track: Track, top: float, bottom: float) -> Optional[np.ndarray]:
        """Pixels from the middle of a player, between two heights from 0 at the top of the
        box to 1 at the feet. Leaves out grass and whoever stands in front of them."""
        x1, y1, x2, y2 = track.box
        w, h = x2 - x1, y2 - y1
        left, high = max(int(x1 + 0.3 * w), 0), max(int(y1 + top * h), 0)
        patch = frame[high : max(int(y1 + bottom * h), 0), left : max(int(x1 + 0.7 * w), 0)]
        if patch.size < 30:
            return None
        clear = np.ones(patch.shape[:2], bool)
        for other in self.tracks:
            a1, b1, a2, b2 = other.box
            if other is not track and b2 > y2 + 2 and a1 < x2 and a2 > x1 and b1 < y2:
                edge = 0.15 * (a2 - a1)  # the corners of a box are mostly grass
                rows = slice(max(int(b1) - high, 0), max(int(b2) - high, 0))
                clear[rows, max(int(a1 + edge) - left, 0) : max(int(a2 - edge) - left, 0)] = False
        if clear.mean() < 0.25:
            if track.color is not None:
                return None  # go by how they looked before
            clear[:] = True
        seen = patch[clear]
        cloth = seen[~is_grass(seen)]
        return cloth if len(cloth) > max(10, 0.15 * len(seen)) else seen

    def _teams_apart(self, live: list[Track]) -> None:
        known = [t for t in live if t.color is not None]
        if len(known) < 8:
            return
        colors = np.array([t.color for t in known])
        light = colors[:, 5]
        # Two-color clustering from a few starting pairs. A couple of odd ones out, such as an
        # official, must not end up as a team of their own.
        spread = np.linalg.norm(colors[:, None] - colors[None], axis=2)
        pairs = [np.unravel_index(k, spread.shape) for k in spread.ravel().argsort()[::-1][:120:10]]
        best = None
        for pair in pairs:
            centers = colors[list(pair)]
            for _ in range(4):
                group = np.linalg.norm(colors[:, None] - centers[None], axis=2).argmin(1)
                if not 0 < group.sum() < len(group):
                    break
                centers = np.array([colors[group == k].mean(0) for k in (0, 1)])
            smaller = min(group.sum(), len(group) - group.sum()) / len(group)
            loss = (np.linalg.norm(colors - centers[group], axis=1) ** 2).sum()
            loss *= 1 + 4 * max(0.0, 0.3 - smaller)
            if best is None or loss < best[0]:
                best = loss, group
        group = best[1]
        centers = np.array([colors[group == k].mean(0) for k in (0, 1)])
        if self._teams is None:  # group 0 starts as the lighter jersey, then keeps its number
            swap = light[group == 0].mean() < light[group == 1].mean()
        else:
            gap = np.linalg.norm(centers[:, None] - self._teams[None], axis=2)
            swap = gap[0, 0] + gap[1, 1] > gap[0, 1] + gap[1, 0]
        if swap:
            group, centers = 1 - group, centers[::-1]
        self._teams = centers if self._teams is None else 0.8 * self._teams + 0.2 * centers
        for t, k in zip(known, group):
            t.group = int(k)

    def crowd(self) -> Optional[tuple[float, float, float]]:
        """The square around the most crowded spot, which is the line before the snap."""
        live = self.live()
        if len(live) < 8:
            return None
        feet = np.array([(t.feet[0], t.feet[1] - t.height / 2) for t in live])
        near = np.linalg.norm(feet[:, None] - feet[None], axis=2) < 4 * self.yard()
        group = near[near.sum(1).argmax()]
        spot = feet[group].mean(0)
        yard = np.max([t.height for t, here in zip(live, group) if here]) / PLAYER_YARDS
        return float(spot[0]), float(spot[1]), float(9.5 * yard)

    def yard(self) -> float:
        """Pixels per yard across the screen, from how tall the players look."""
        live = self.live()
        heights = [t.height for t in live]
        return float(np.percentile(heights, 70)) / PLAYER_YARDS if heights else 1.0

    def _forecast(self, live: list[Track], now: float) -> None:
        step, ready, rows = 0.1, [], []
        times = now - np.arange(PAST, -1, -1) * step
        for t in live:
            t.forecast = None
            trail = np.array(t.trail)
            if len(trail) >= 4 and trail[0, 0] <= times[0] + step / 2:
                ready.append(t)
                rows.append(
                    np.stack([np.interp(times, trail[:, 0], trail[:, k]) for k in (1, 2)], 1)
                )
        if len(ready) < 6:
            return
        scale = np.array([self.yard(), self.yard() * SQUASH])
        past = np.stack(rows, 1) / scale
        for t, forecast in zip(ready, self.motion.predict(past, step)):
            t.forecast = forecast

    def on_screen(self, track: Track, offset_yards: np.ndarray) -> np.ndarray:
        """Turn offsets in yards from a player into pixels."""
        yard = self.yard()
        return track.feet + np.asarray(offset_yards) * np.array([yard, yard * SQUASH])

    def speeds(self) -> np.ndarray:
        """Yards a second for everyone being followed."""
        yard = self.yard()
        velocity = np.array([t.velocity for t in self.live()]).reshape(-1, 2)
        return np.linalg.norm(velocity / [yard, yard * SQUASH], axis=1)
