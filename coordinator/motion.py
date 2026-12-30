"""Where each player is likely to be over the next second and a half."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HORIZONS = (0.5, 1.0, 1.5)  # seconds ahead
PAST = 5  # steps of history, a tenth of a second each
NEIGHBORS = 4


def motion_features(past: np.ndarray, step: float):
    """Describe how everyone is moving, from each player's own point of view.

    past has shape (PAST + 1, players, 2), in yards, oldest first.
    Returns features (players, k), each player's axes (players, 2, 2), and velocity in
    yards a second (players, 2). The first axis points the way the player is running,
    or toward the middle of the group when nearly still.
    """
    steps = len(past) - 1
    times = (np.arange(steps + 1) - steps / 2) * step
    velocity = np.tensordot(times, past, (0, 0)) / (times**2).sum()
    half = steps // 2 + 1
    early = (past[half - 1] - past[0]) / ((half - 1) * step)
    late = (past[-1] - past[-half]) / ((half - 1) * step)
    turn = (late - early) / (step * (steps + 1 - half))
    now = past[-1]
    center = now.mean(0)
    speed = np.linalg.norm(velocity, axis=1, keepdims=True)
    inward = center - now
    inward /= np.linalg.norm(inward, axis=1, keepdims=True) + 1e-6
    trust = np.clip(speed / 1.5, 0, 1)
    forward = velocity / (speed + 1e-6) * trust + inward * (1 - trust)
    forward /= np.linalg.norm(forward, axis=1, keepdims=True) + 1e-6
    axes = np.stack([forward, np.c_[-forward[:, 1], forward[:, 0]]], 1)

    def mine(vectors):  # (players, ..., 2) turned into each player's axes
        return np.einsum("nij,n...j->n...i", axes, vectors)

    gap = now[None] - now[:, None]
    distance = np.linalg.norm(gap, axis=2) + np.eye(len(now)) * 1e6
    near = np.argsort(distance, axis=1)[:, :NEIGHBORS]
    row = np.arange(len(now))[:, None]
    closeness = 1 / (1 + distance[row, near])[..., None]
    near_gap = mine(gap[row, near]) * closeness
    near_velocity = mine(velocity[near] - velocity[:, None]) * closeness
    group = np.repeat(velocity.mean(0)[None], len(now), 0)
    features = np.concatenate(
        [
            mine(velocity),
            np.clip(mine(turn), -15, 15),
            speed,
            speed**2 / 8,
            mine(center - now) / 10,
            mine(group),
            near_gap.reshape(len(now), -1),
            near_velocity.reshape(len(now), -1),
        ],
        axis=1,
    )
    return features, axes, velocity


@dataclass(frozen=True)
class Forecast:
    """Offsets from where the player is now, in yards."""

    path: np.ndarray  # (horizons, 2)
    likely: np.ndarray  # radius holding the player half the time, per horizon
    possible: np.ndarray  # radius holding the player 80% of the time
    speed: float  # yards a second


class MotionModel:
    """A small linear model learned from NFL player tracking. See training/train_motion.py."""

    def __init__(self, path: Path = Path(__file__).parent / "data" / "motion.json"):
        saved = json.loads(path.read_text())
        self._mean = np.array(saved["mean"])
        self._scale = np.array(saved["scale"])
        self._weights = np.array(saved["weights"])
        self._bands = np.array(saved["bands"])
        self._radius = np.array(saved["radius"])

    def predict(self, past: np.ndarray, step: float) -> list[Forecast]:
        """past is (PAST + 1, players, 2) in yards. One forecast per player."""
        if past.shape[1] <= NEIGHBORS:
            return []
        features, axes, velocity = motion_features(past, step)
        rows = np.c_[(features - self._mean) / self._scale, np.ones(len(features))]
        ahead = (rows @ self._weights).reshape(len(rows), len(HORIZONS), 2)
        ahead = np.einsum("nij,nhi->nhj", axes, ahead)
        speed = np.linalg.norm(velocity, axis=1)
        band = np.clip(np.digitize(speed, self._bands) - 1, 0, len(self._radius) - 1)
        return [
            Forecast(ahead[i], self._radius[band[i], 0], self._radius[band[i], 1], float(speed[i]))
            for i in range(len(rows))
        ]
