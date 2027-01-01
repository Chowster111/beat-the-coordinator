"""Which route a receiver is likely to run, before the snap, and how deep.

Learned from every charted pass of 2023 to 2025: the position, the player's own habits, the
down and distance, the field position and the coverage. The numbers are in
data/route_calls.json, made by training/train_route_calls.py.
"""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Optional

import numpy as np

from .models import Situation

GROUPS = ("rec", "te", "rb")  # wide receivers, tight ends, running backs
SAME = 0.7  # how often neighbors share a route, against chance: 11 of 157 pairs in one game
WIDE, SLOT = 13.0, 4.5  # yards from the ball: outside receivers, and everyone off the line


def features(group: str, down, distance, to_goal, lead, half_left, man, habits) -> np.ndarray:
    """man is the chance of man coverage. habits is how often the player runs each route."""
    late = down >= 3
    place = [group == g for g in GROUPS]
    shared = [
        late,
        min(distance, 20) / 10,
        late * min(distance, 15) / 10,
        late and distance <= 3,
        to_goal <= 20,
        to_goal <= 10,
        to_goal <= 4,
        np.clip(lead, -21, 21) / 14,
        half_left < 120,
        man,
    ]
    own = [p * s for p in place for s in shared]
    return np.array([*place, *own, *np.log(np.maximum(habits, 0.004))], float)


def lined_up(across: float, in_backfield: bool) -> str:
    if in_backfield:
        return "back"
    return "wide" if abs(across) > WIDE else "slot" if abs(across) > SLOT else "tight"


class RouteCaller:
    def __init__(self, path: Path = Path(__file__).parent / "data" / "route_calls.json"):
        saved = json.loads(path.read_text())
        self.names: list[str] = saved["names"]
        self._weights, self._start = np.array(saved["weights"]), np.array(saved["start"])
        self._usual = {g: np.array(row) for g, row in saved["usual"].items()}
        self._untargeted = {k: np.array(row) for k, row in saved["untargeted"].items()}
        self._depth = np.array(saved["depth"])  # (routes, 3): start, per yard to go, goal line

    def chances(
        self,
        group: Optional[str],
        across: float,
        in_backfield: bool,
        situation: Optional[Situation] = None,
        man: float = 0.3,
        habits: Optional[dict[str, float]] = None,
        seconds: float = 0.0,
    ) -> dict[str, float]:
        """across is yards from the ball, either side. habits is from Player.routes.
        The charted routes are only of players thrown to. The correction for everyone else
        comes from one game, so it counts for half until the play is a while old."""
        if group not in GROUPS:
            group = "rb" if in_backfield else "rec" if abs(across) > SLOT else "te"
        own = self._usual[group]
        if habits:
            own = np.array([habits.get(name, 0.0) for name in self.names])
        s = situation or Situation("", "", 1, 10, 60, 1, "15:00")
        lead = s.offense_score - s.defense_score
        x = features(group, s.down, s.distance, s.yards_to_goal, lead, s.half_seconds, man, own)
        score = self._weights @ x + self._start
        score += min(0.5 + seconds, 1.0) * self._untargeted[lined_up(across, in_backfield)]
        score = np.exp(score - score.max())
        return dict(zip(self.names, score / score.sum()))

    @staticmethod
    def together(chances: list[dict[str, float]], across: list[float]) -> list[str]:
        """The likeliest set of routes. Neighbors rarely run the same one."""
        order = np.argsort(across)
        side = [(a, b) for a, b in zip(order, order[1:]) if across[a] * across[b] > 0]
        best = [sorted(c, key=lambda name, c=c: -c[name])[:3] for c in chances]

        def score(routes):
            total = sum(np.log(c[name]) for c, name in zip(chances, routes))
            return total + np.log(SAME) * sum(routes[a] == routes[b] for a, b in side)

        return list(max(product(*best), key=score))

    def depth(self, name: str, situation: Optional[Situation] = None) -> Optional[float]:
        """Yards past the line where this route is usually caught."""
        if name not in self.names:
            return None
        s = situation or Situation("", "", 1, 10, 60, 1, "15:00")
        start, to_go, short = self._depth[self.names.index(name)]
        room = s.yards_to_goal + 7.0  # the back half of the end zone
        return float(min(start + to_go * min(s.distance, 15) + short * (s.down >= 3), room))
