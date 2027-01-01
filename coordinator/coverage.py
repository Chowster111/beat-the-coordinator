"""Reads the defense: which coverage is likely, who guards whom, and where defenders go.

Works in the same field yards as routes.py. The numbers are in data/coverage.json, made by
training/train_coverage.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.optimize import linear_sum_assignment

from .models import Coverage, Situation

KINDS = ("Cover 0", "Cover 1", "2-man", "Cover 2", "Cover 3", "Cover 4")
MAN = ("Cover 0", "Cover 1", "2-man")
LINED_UP = {"Cover 0": 0, "Cover 1": 1, "2-man": 2, "Cover 2": 2, "Cover 3": 1, "Cover 4": 2}
DROPPED = {"Cover 0": 0, "Cover 1": 1, "2-man": 2, "Cover 2": 2, "Cover 3": 3, "Cover 4": 4}
DEEP = 8.0, 12.0  # yards past the line that count as deep, before the snap and after
SHOWS = 0.65  # assumed: how often the deep safeties line up the way the coverage plays out
SHRINK = 150  # plays of league average mixed into a team's habits
NOWS = (0.0, 0.5, 1.0, 1.5, 2.0)  # seconds after the snap with their own weights
AHEADS = (0.5, 1.0, 1.5, 2.0)  # seconds forecast
FRONT = 2.8, 7.0  # defenders nearer the ball than this, deep and across, rush the passer
FAR = 30.0  # cost in yards of a pairing that can't be


def situation_features(down, distance, to_goal, lead, half_left, habits) -> np.ndarray:
    """What is known before the snap. habits is the team's share of plays in each coverage."""
    late = down >= 3
    return np.array(
        [
            down == 1,
            late,
            min(distance, 20) / 10,
            late * min(distance, 15) / 10,
            late and distance <= 3,
            to_goal <= 20,
            to_goal <= 10,
            to_goal <= 3,
            np.clip(lead, -21, 21) / 14,
            half_left < 120,
            *np.log(np.maximum(habits, 0.01)),
        ],
        float,
    )


def in_coverage(spots: np.ndarray) -> np.ndarray:
    """Which defenders are off the line when the ball is snapped."""
    return ~((spots[:, 0] < FRONT[0]) & (np.abs(spots[:, 1]) < FRONT[1]))


def who_guards(receivers, defenders, covering, before: Optional[dict] = None) -> dict[int, int]:
    """Row of each receiver to the row of the defender on them, the best set of pairs overall.

    Being across from someone counts for more than depth. before is the last answer, which
    gets the benefit of the doubt so pairs don't flicker."""
    receivers, defenders = np.asarray(receivers, float), np.asarray(defenders, float)
    if not len(receivers) or not covering.any():
        return {}
    gap = defenders[None] - receivers[:, None]
    cost = np.hypot(0.45 * gap[..., 0], gap[..., 1])
    for r, d in (before or {}).items():
        if r < len(cost) and d < cost.shape[1]:
            cost[r, d] -= 2.0
    cost[:, ~covering] += FAR
    rows, columns = linear_sum_assignment(cost)
    return {int(r): int(d) for r, d in zip(rows, columns) if cost[r, d] < 0.7 * FAR}


def follow_features(start, moved, speed, receiver, receiver_speed) -> tuple[np.ndarray, float]:
    """One defender's view, mirrored so the near sideline is always on the same side."""
    side = 1.0 if start[1] >= 0 else -1.0
    flip = np.array([1.0, side])
    here = start + moved
    gap = (receiver - here) * flip if receiver is not None else np.zeros(2)
    theirs = receiver_speed * flip if receiver is not None else np.zeros(2)
    row = [1.0, start[0] / 10, (start[0] / 10) ** 2, abs(start[1]) / 10]
    return np.array([*row, *moved * flip, *speed * flip, *gap, *theirs]), side


def mirroring(pairs: list[tuple[np.ndarray, np.ndarray]]) -> Optional[float]:
    """How closely defenders copy the receivers they are on, from both moves since the snap.
    0 is a perfect copy and 1 is standing still."""
    misses = [
        np.linalg.norm(mine - theirs) / np.linalg.norm(theirs)
        for mine, theirs in pairs
        if np.linalg.norm(theirs) > 3
    ]
    return float(np.median(misses)) if len(misses) >= 2 else None


@dataclass
class CoverageShown:
    """What the overlay draws for the defense, by box id."""

    words: str = ""
    man: float = 0.0  # chance of man coverage
    guards: dict[int, int] = field(default_factory=dict)  # defender to receiver
    zones: dict[int, np.ndarray] = field(default_factory=dict)  # defender to an outline


class CoverageReader:
    def __init__(self, path: Path = Path(__file__).parent / "data" / "coverage.json"):
        saved = json.loads(path.read_text())
        self._weights, self._start = np.array(saved["weights"]), np.array(saved["start"])
        self._habits = {team: np.array(row) for team, row in saved["habits"].items()}
        self._league = np.array(saved["league"])
        self._follow = np.array(saved["follow"])  # (nows, guarding or free, features, outputs)
        self._copying = saved["copying"]  # mean and spread of mirroring in man, then in zone

    def chances(
        self,
        s: Optional[Situation],
        deep: Optional[int] = None,
        dropped: Optional[int] = None,
        mirrored: Optional[float] = None,
        told: Optional[Coverage] = None,
    ) -> np.ndarray:
        """Chance of each of KINDS. deep is how many safeties line up deep, and dropped how
        many defenders are deep once the play is under way. told is what the announcer said
        or you entered."""
        odds = np.log(self._league)
        if s is not None:
            row = situation_features(
                s.down,
                s.distance,
                s.yards_to_goal,
                s.offense_score - s.defense_score,
                s.half_seconds,
                self._habits.get(s.defense, self._league),
            )
            odds = row @ self._weights + self._start
        man = np.array([k in MAN for k in KINDS])
        if deep is not None:
            fits = np.array([LINED_UP[k] == min(deep, 2) for k in KINDS])
            odds = odds + np.log(np.where(fits, SHOWS, (1 - SHOWS) / 2))
        if dropped is not None:
            gap = np.array([DROPPED[k] - min(dropped, 4) for k in KINDS])
            odds = odds - 0.5 * (gap / 1.1) ** 2
        if mirrored is not None:
            (a, b), (c, d) = self._copying
            change = ((mirrored - c) / d) ** 2 / 2 - ((mirrored - a) / b) ** 2 / 2 + np.log(d / b)
            odds = odds + man * np.clip(change, -2, 2)
        if told:
            odds = odds + 4.0 * (man == (told == "man"))
        chance = np.exp(odds - odds.max())
        return chance / chance.sum()

    def path(self, seconds, start, moved, speed, receiver, receiver_speed) -> np.ndarray:
        """Where a defender is likely to go from here: yards, every AHEADS seconds."""
        row, side = follow_features(start, moved, speed, receiver, receiver_speed)
        kind = int(receiver is None)
        outputs = np.array([row @ weights for weights in self._follow[:, kind]])
        seconds = min(max(seconds, NOWS[0]), NOWS[-1])
        ahead = np.array([np.interp(seconds, NOWS, outputs[:, k]) for k in range(outputs.shape[1])])
        return ahead.reshape(-1, 2) * [1.0, side]
