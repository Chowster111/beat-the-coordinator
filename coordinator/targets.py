"""Who the ball is going to, from the snap until the throw or the handoff.

On a pass, every receiver is weighed by how much room they will have when a throw arrives, how
far the nearest defender is now, how deep they are, and whether that depth is what this down
needs. How often they are thrown to counts too, but only for so much. Nobody gets it for being
a running back: one who stays in to block, or waits behind the line, scores low however open
they are.

On a run it is whoever is meeting the quarterback, also when that is a receiver, or the
quarterback who keeps it.

The weights are set by hand and checked on the one game with published player tracking
(training/train_targets.py), since 70 passes are too few to fit them.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .routes import FLIGHT, STEP

ROOM, LOOSE = 0.25, 0.05  # per yard of room when the throw arrives, and now
ROOM_BEHIND = 0.15  # the same behind the line, where there is always room
BEHIND = 0.25  # short throws are easy, but they gain little
NEED, USUAL, STAYS_IN = 0.5, 0.5, -1.5
MOST = 6.0  # yards. More room than this doesn't help
RARE = 0.02  # share of throws for someone who hardly gets any
CLOSE = 0.8  # yards from the quarterback: near enough to take the ball


@dataclass
class Openness:
    """Yards, one number per receiver."""

    room: np.ndarray  # to the nearest defender when a throw would arrive
    loose: np.ndarray  # to the nearest defender now
    deep: np.ndarray  # past the line of scrimmage when a throw would arrive
    still: np.ndarray  # standing behind the line, so probably blocking


def how_open(spots, speeds, rivals, rival_speeds) -> Openness:
    """Yards past the line come first in each spot, then yards across."""
    spots, speeds = np.reshape(spots, (-1, 2)), np.reshape(speeds, (-1, 2))
    rivals, rival_speeds = np.reshape(rivals, (-1, 2)), np.reshape(rival_speeds, (-1, 2))
    later = spots + speeds * FLIGHT
    still = (spots[:, 0] < 1) & (np.linalg.norm(speeds, axis=1) < 2)
    if not len(rivals):
        unknown = np.full(len(spots), 3.0)
        return Openness(unknown, unknown, later[:, 0], still)

    def nearest(ours, theirs):
        gaps = np.linalg.norm(ours[:, None] - theirs[None], axis=2)
        return np.minimum(gaps.min(1), MOST)

    room = nearest(later, rivals + rival_speeds * FLIGHT)
    return Openness(room, nearest(spots, rivals), later[:, 0], still)


class TargetPicker:
    def __init__(self, path: Path = Path(__file__).parent / "data" / "target_needs.json"):
        saved = json.loads(path.read_text())
        self._depths: list[float] = saved["depths"]
        # [3rd or 4th down, most yards to go, how much likelier each depth is than usual (log)]
        self._needs: list[tuple[bool, int, list[float]]] = saved["needs"]

    def need(self, down: int, distance: int, deep: np.ndarray) -> np.ndarray:
        """How well each depth fits the down: above 0 when teams throw there more than usual."""
        late = down >= 3
        row = next(row for when, most, row in self._needs if when == late and distance <= most)
        return np.interp(deep, self._depths, row)

    def chances(self, seen: Openness, shares: np.ndarray, down: int, distance: int) -> np.ndarray:
        """Chance each receiver is thrown to. shares is how often each of them is."""
        behind = seen.deep <= 0.5
        score = np.where(
            behind, ROOM_BEHIND * seen.room + BEHIND, ROOM * seen.room + LOOSE * seen.loose
        )
        score = score + NEED * self.need(down, distance, seen.deep) + STAYS_IN * seen.still
        return _share_out(score + USUAL * np.log(np.maximum(shares, RARE)))


def runner_chances(
    paths: np.ndarray, speeds: np.ndarray, passer: np.ndarray, passer_speed, backs: np.ndarray
) -> np.ndarray:
    """Chance each player has the ball on a run, and last the quarterback.

    paths is (players, steps, 2) since the snap, every STEP seconds, and passer (steps, 2).
    Where people lined up says something only until somebody reaches the quarterback.
    """
    seconds = (len(passer) - 1) * STEP
    since = np.linalg.norm(paths - passer[None], axis=2).min(1)
    ahead = np.arange(0, FLIGHT, STEP)[:, None, None]
    apart = (paths[:, -1] - passer[-1]) + (speeds - passer_speed) * ahead
    nearest = np.minimum(since, np.linalg.norm(apart, axis=2).min(0))
    moved = np.linalg.norm(paths[:, -1] - paths[:, 0], axis=1)
    score = 0.3 * np.minimum(moved, 4) - np.maximum(nearest, CLOSE)
    score = score + 2 * np.maximum(0, 1 - seconds) * backs
    past = passer[-1, 0] > -1.5 and passer_speed[0] > 2  # running with it, not handing it off
    keeps = score.max() + 1 if past and since.min() > 1.5 else score.min() - 2
    return _share_out(2 * np.append(score, keeps))


def _share_out(score: np.ndarray) -> np.ndarray:
    score = np.exp(score - score.max())
    return score / score.sum()
