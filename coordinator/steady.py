"""Keeps what is drawn from shaking: smooth player positions, and lines that ease into change.

Boxes around players wobble by a few pixels in every frame, which on the far side of the field
is a yard or more. Drawn as they come, the routes would jump with them.
"""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

PUSH = 6.0  # yards a second, each second: how hard players usually speed up or turn
FASTEST = 9.5  # yards a second
WOBBLE = 0.04  # how far a box edge strays, as a share of the player's height
ODD = 13.8  # a position this unlikely (1 in 1,000) is a mistake, not a move
EASE = 0.3  # seconds for a line to make most of a change
LOST = 2.0  # yards. A player farther than this from the line gets a new one
JOIN = 0.4  # seconds of line that bend to meet the player


class SmoothSpot:
    """One player's position and speed on the field, from noisy looks (a Kalman filter)."""

    def __init__(self, now: float, spot: np.ndarray, noise: np.ndarray):
        self._filter = cv2.KalmanFilter(4, 2, 0, cv2.CV_64F)
        self._filter.measurementMatrix = np.eye(2, 4)
        self._restart(now, spot, noise)

    def _restart(self, now: float, spot: np.ndarray, noise: np.ndarray) -> None:
        self._filter.statePost = np.array([[spot[0]], [spot[1]], [0.0], [0.0]])
        spread = np.diag([0.0, 0.0, 9.0, 9.0])
        spread[:2, :2] = noise
        self._filter.errorCovPost = spread
        self._now, self._missed = now, 0

    def _go_to(self, now: float) -> None:
        gone = max(now - self._now, 1e-3)
        self._now = now
        one, zero = np.eye(2), np.zeros((2, 2))
        self._filter.transitionMatrix = np.block([[one, gone * one], [zero, one]])
        self._filter.processNoiseCov = (
            PUSH**2
            * gone
            * np.block([[gone**2 / 3 * one, gone / 2 * one], [gone / 2 * one, one]])
            * 0.5
        )
        self._filter.predict()

    def _hold_back(self) -> None:
        """Nobody runs faster than a person, whatever the boxes say."""
        state = self._filter.statePost
        state[2:] *= min(1.0, FASTEST / max(np.linalg.norm(state[2:]), 1e-6))
        self._filter.statePost = state

    def coast(self, now: float) -> None:
        """Nobody saw the player this time, so assume they are slowing down."""
        gone = now - self._now
        self._go_to(now)
        state = self._filter.statePost
        state[2:] *= np.exp(-gone / 0.6)
        self._filter.statePost = state

    def see(self, now: float, spot: np.ndarray, noise: np.ndarray) -> None:
        """noise is how uncertain this look is, as a 2 by 2 covariance in yards."""
        self._go_to(now)
        gap = spot - self._filter.statePre[:2, 0]
        room = self._filter.errorCovPre[:2, :2] + noise
        if gap @ np.linalg.solve(room, gap) > ODD:
            # Once is a bad box. Several in a row means the player really is there.
            self._missed += 1
            if self._missed >= 5:
                self._restart(now, spot, noise)
            return
        self._missed = 0
        self._filter.measurementNoiseCov = noise
        self._filter.correct(np.asarray(spot, float).reshape(2, 1))
        self._hold_back()

    @property
    def spot(self) -> np.ndarray:
        return self._filter.statePost[:2, 0].copy()

    @property
    def speed(self) -> np.ndarray:
        return self._filter.statePost[2:, 0].copy()


class SteadyLine:
    """A forecast path on the field that eases toward each new forecast.

    Points are yards, step seconds apart, starting with where the player is now. As time
    passes, the part already run drops off the front, so a forecast that comes true
    doesn't move at all.
    """

    def __init__(self, step: float, smooth: float = 2.0):
        self._step, self._smooth = step, smooth  # smooth is in steps
        self._points: Optional[np.ndarray] = None
        self._now = 0.0

    @property
    def end(self) -> np.ndarray:
        return self._points[-1]

    def update(self, now: float, points: np.ndarray, start: np.ndarray) -> np.ndarray:
        points = gaussian_filter1d(points, self._smooth, axis=0, mode="nearest")
        old = self._points
        if old is not None and len(old) == len(points):
            gone = now - self._now
            times = np.arange(len(old)) * self._step
            last = old[-1] + (old[-1] - old[-2]) * gone / self._step
            old = np.stack(
                [
                    np.interp(times + gone, [*times, times[-1] + gone], [*old[:, k], last[k]])
                    for k in (0, 1)
                ],
                axis=1,
            )
            if np.linalg.norm(old[0] - start) < LOST:
                points = old + (1 - np.exp(-gone / EASE)) * (points - old)
        self._now, self._points = now, points
        bend = np.exp(-((np.arange(len(points)) * self._step / JOIN) ** 2))[:, None]
        return points + bend * (start - points[0])


class Held:
    """A number for people to read. It eases, and only changes on screen when it matters."""

    def __init__(self, ease: float = EASE, least: float = 0.04):
        self._ease, self._least = ease, least
        self.value: Optional[float] = None
        self._said: Optional[float] = None
        self._now = 0.0

    def update(self, now: float, value: float) -> float:
        if self.value is None:
            self.value = self._said = value
        self.value += (1 - np.exp(-(now - self._now) / self._ease)) * (value - self.value)
        self._now = now
        if abs(self.value - self._said) >= self._least:
            self._said = self.value
        return self._said


class HeldWord:
    """A word for people to read. It stays up long enough to be read."""

    def __init__(self, stay: float):
        self._stay = stay
        self._word: Optional[str] = None
        self._since = 0.0

    def update(self, now: float, word: str) -> str:
        if word != self._word and (self._word is None or now - self._since > self._stay):
            self._word, self._since = word, now
        return self._word
