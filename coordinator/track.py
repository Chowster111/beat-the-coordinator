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


@dataclass
class Track:
    """One person followed across frames. Positions are pixels, with camera movement removed."""

    id: int
    box: np.ndarray  # x1, y1, x2, y2 in the current frame
    seen_at: float
    trail: deque = field(default_factory=lambda: deque(maxlen=60))  # (time, x, y) at the feet
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))  # pixels a second
    hits: int = 1
    color: Optional[np.ndarray] = None  # average jersey color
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
    blue, green, red = frame[y[inside], x[inside]].astype(int).T
    return float(((green > blue + 12) & (green > red + 8)).mean())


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
        self.scene_cut = False

    def reset(self) -> None:
        self.tracks, self._gray, self._time = [], None, None
        self.pan = np.zeros(2)

    def update(self, frame: np.ndarray, detections: np.ndarray, now: float) -> list[Track]:
        """frame is BGR, detections are x1, y1, x2, y2, score. Returns the live tracks."""
        shift = self._camera(frame)
        detections = detections[on_field(frame, detections)]
        elapsed = now - self._time if self._time is not None else 0.0
        self._time = now
        if self.scene_cut:
            self.tracks = []
            self.pan_speed = np.zeros(2)
        self.pan += shift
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
        live = self.live()
        self._jersey_colors(frame, live)
        self._forecast(live, now)
        return live

    def live(self) -> list[Track]:
        return [t for t in self.tracks if t.hits >= 3]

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
        if len(recent) >= 3:
            times = recent[:, 0] - recent[:, 0].mean()
            track.velocity = times @ recent[:, 1:] / max((times**2).sum(), 1e-6)

    def _jersey_colors(self, frame: np.ndarray, live: list[Track]) -> None:
        for t in live:
            x1, y1, x2, y2 = t.box
            w, h = x2 - x1, y2 - y1
            top, bottom = int(y1 + 0.2 * h), int(y1 + 0.48 * h)
            left, right = int(x1 + 0.3 * w), int(x1 + 0.7 * w)
            patch = frame[max(top, 0) : bottom, max(left, 0) : right]
            if patch.size:
                pixels = patch.reshape(-1, 3).astype(int)
                blue, green, red = pixels.T
                cloth = pixels[~((green > blue + 12) & (green > red + 8))]  # not grass
                if len(cloth) > 0.2 * len(pixels):
                    pixels = cloth
                color = np.median(pixels, axis=0)
                t.color = color if t.color is None else 0.9 * t.color + 0.1 * color
        known = [t for t in live if t.color is not None]
        if len(known) < 8:
            return
        # White numbers wash a jersey out, so judge mostly by tint and less by brightness.
        blue, green, red = np.array([t.color for t in known]).T
        light = (blue + green + red) / 3
        colors = np.c_[0.6 * light, 1.5 * (blue - green), 1.5 * (red - green)]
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
