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
PRESS = 3.5  # yards off a receiver that count as up close
# Middle values of the tells: share up close, yards off, yards to the side, deep
# safeties, share within 3 yards now, yards apart now, copying (0 is perfect) and how much of a sideways move is matched.
TYPICAL = np.array([0.5, 4.0, 2.0, 1.5, 0.5, 3.5, 0.7, 0.6])
TELL_TIMES = (0.0, 0.5, 1.0, 1.5, 2.0, 2.5)
# Chance needed to call man or zone. Zone needs more, because seven plays in ten are zone anyway.
SURE = {"MAN": 0.6, "ZONE": 0.8}
STILL = 0.07  # less is needed to keep saying what was said before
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


def lined_up(gaps: np.ndarray, deep: int) -> np.ndarray:
    """The tells before the snap: how close defenders stand to the receivers they are on.
    gaps is from each receiver to that defender, in yards downfield and across, and deep how
    many safeties are deep."""
    safeties = min(deep, 3) - TYPICAL[3]
    if len(gaps) < 2:
        return np.array([0, 0, 0, safeties])
    off, across = gaps[:, 0], np.abs(gaps[:, 1])
    near = np.array([np.mean(off < PRESS), np.median(off), np.median(across)]) - TYPICAL[:3]
    return np.r_[near, safeties]


def followed(gaps: np.ndarray, theirs: np.ndarray, mine: np.ndarray) -> np.ndarray:
    """The tells during the play: how close defenders stay to the receiver they lined up on,
    and how well they copy them. theirs and mine are both moves since the snap."""
    out = np.zeros(4)
    if len(gaps) < 2:
        return out
    apart = np.linalg.norm(gaps + mine - theirs, axis=1)
    out[:2] = np.array([np.mean(apart < 3), np.median(apart)]) - TYPICAL[4:6]
    went, across = np.linalg.norm(theirs, axis=1), np.abs(theirs[:, 1])
    copy = np.linalg.norm(mine - theirs, axis=1)[went > 2] / went[went > 2]
    if len(copy):
        out[2] = np.median(np.minimum(copy, 2)) - TYPICAL[6]
    side = mine[across > 2, 1] / theirs[across > 2, 1]
    if len(side):
        out[3] = np.median(np.clip(side, -1, 1.5)) - TYPICAL[7]
    return out


def call(chances: np.ndarray, before: str = "") -> tuple[str, float]:
    """What to say about the coverage, and the chance of man. before is what was said last."""
    man = float(sum(c for c, k in zip(chances, KINDS) if k in MAN))
    for side, chance in (("MAN", man), ("ZONE", 1 - man)):
        if chance >= SURE[side] - STILL * before.startswith(side):
            alike = [k for k in range(len(KINDS)) if (KINDS[k] in MAN) == (side == "MAN")]
            return (
                f"{side} {chance:.0%}, likeliest {KINDS[max(alike, key=lambda k: chances[k])]}",
                man,
            )
    return f"Man or zone: not sure ({man:.0%} man)", man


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
        self._tells = np.array(saved["tells"])  # (times, a start and a weight for each tell)

    def chances(
        self,
        s: Optional[Situation],
        deep: Optional[int] = None,
        dropped: Optional[int] = None,
        signs: Optional[np.ndarray] = None,
        seconds: float = 0.0,
        told: Optional[Coverage] = None,
    ) -> np.ndarray:
        """Chance of each of KINDS. deep is how many safeties line up deep, and dropped how
        many defenders are deep once the play is under way. signs comes from
        lined_up and followed. told is what the announcer said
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
        before = np.exp(odds - odds.max())
        if deep is not None:
            fits = np.array([LINED_UP[k] == min(deep, 2) for k in KINDS])
            odds = odds + np.log(np.where(fits, SHOWS, (1 - SHOWS) / 2))
        if dropped is not None:
            gap = np.array([DROPPED[k] - min(dropped, 4) for k in KINDS])
            odds = odds - 0.5 * (gap / 1.1) ** 2
        # How deep the safeties are is also one of the signs, which say man or zone. So up to
        # here it only picks among the man coverages, and among the zones.
        for side in (man, ~man):
            odds[side] += np.log(before[side].sum() / np.exp(odds[side]).sum())
        if signs is not None:
            lean = self._tells @ np.r_[1.0, signs]
            odds = odds + man * np.clip(np.interp(seconds, TELL_TIMES, lean), -3, 3)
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
