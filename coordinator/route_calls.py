"""Which route a receiver is likely to run, before the snap, and how deep.

Learned from every charted pass since 2021: who calls the plays, the team, who is on the
field, the player's own habits, the defensive coordinator, the down and distance, the field
position and the coverage. The numbers are in
data/route_calls.json, made by training/train_route_calls.py.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .models import Situation

GROUPS = ("rec", "te", "rb")  # wide receivers, tight ends, running backs
PEOPLE = ("12", "21", "13", "22", "10", "20", "01")  # backs and tight ends. 11 is the usual
LEAST = 0.004  # share of a route nobody has been seen running
WIDE, SLOT = 13.0, 4.5  # yards from the ball: outside receivers, and everyone off the line


def need(down, distance) -> str:
    """How much the offense needs: 1st, 2nd or 3rd and 4th down, and short, medium or long."""
    if down >= 3:
        return "3s" if distance <= 3 else "3m" if distance <= 7 else "3l"
    return "2s" if down == 2 and distance <= 5 else "2l" if down == 2 else "1"


def features(group: str, down, distance, to_goal, lead, half_left, man, people, gun) -> np.ndarray:
    """man is the chance of man coverage. people is like "12": one back, two tight ends."""
    late = down >= 3
    shared = [
        1.0,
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
        gun == "gun",
        *(people == some for some in PEOPLE),
    ]
    return np.array([(group == g) * s for g in GROUPS for s in shared], np.float32)


def lined_up(across: float, in_backfield: bool) -> str:
    if in_backfield:
        return "back"
    return "wide" if abs(across) > WIDE else "slot" if abs(across) > SLOT else "tight"


@dataclass(frozen=True)
class Look:
    """What the offense shows before the snap."""

    people: str = "11"  # backs, then tight ends. Empty when unknown
    gun: str = "gun"  # or "under"


class RouteCaller:
    """Mixes how often each route is run by this player, for this coordinator, by this team,
    against this defensive coordinator, and by everyone in the same spot."""

    def __init__(self, path: Path = Path(__file__).parent / "data" / "route_calls.json"):
        saved = json.loads(path.read_text())
        self.names: list[str] = saved["names"]
        self._weights, self._trust = np.array(saved["weights"]), saved["trust"]
        self._usual = {g: np.array(row) for g, row in saved["usual"].items()}
        self._seen: dict[str, dict[str, list[float]]] = saved["seen"]
        self._untargeted = {k: np.array(row) for k, row in saved["untargeted"].items()}
        self._depth = np.array(saved["depth"])  # (routes, 3): start, per yard to go, goal line

    def history(self, kind: str, *where: str) -> Optional[np.ndarray]:
        """Share of each route, from past plays like this. None when there are none."""
        row = self._seen[kind].get("|".join(where))
        return None if row is None else np.array(row)

    def chances(
        self,
        group: Optional[str],
        across: float,
        in_backfield: bool,
        situation: Optional[Situation] = None,
        man: float = 0.3,
        habits: Optional[dict[str, float]] = None,
        seconds: float = 0.0,
        look: Look = Look(),
        player: str = "",
    ) -> dict[str, float]:
        """across is yards from the ball, either side. habits is from Player.routes.
        The charted routes are only of players thrown to. The correction for everyone else
        comes from one game, so it counts for half until the play is a while old."""
        if group not in GROUPS:
            group = "rb" if in_backfield else "rec" if abs(across) > SLOT else "te"
        usual = self._usual[group]
        own = usual
        if habits:
            own = np.array([habits.get(name, 0.0) for name in self.names])
        s = situation or Situation("", "", 1, 10, 60, 1, "15:00")
        when = need(s.down, s.distance)
        spot = self.history("spot", group, look.people, look.gun, when)
        if spot is None:
            spot = self.history("spot", group, "", look.gun, when)
        spot = usual if spot is None else spot
        by_caller = self.history("caller", s.offense, group)
        by_caller = usual if by_caller is None else by_caller

        def first(*found):
            return next(row for row in found if row is not None)

        past = {
            "player": own,
            "player_caller": first(self.history("player_caller", s.offense, player), own),
            "spot": spot,
            "caller_look": first(
                self.history("caller_look", s.offense, group, look.people, look.gun), by_caller
            ),
            "caller_need": first(
                self.history("caller_need", s.offense, group, look.gun, when), by_caller
            ),
            "team": first(self.history("team", s.offense, group), usual),
            "defense": first(self.history("defense", s.defense, group), usual),
        }
        lead = s.offense_score - s.defense_score
        x = features(
            group, s.down, s.distance, s.yards_to_goal, lead, s.half_seconds, man,
            look.people, look.gun,
        )  # fmt: skip
        score = x @ self._weights
        for kind, row in past.items():
            score = score + self._trust[kind] * np.log(np.maximum(row, LEAST))
        score += min(0.5 + seconds, 1.0) * self._untargeted[lined_up(across, in_backfield)]
        score = np.exp(score - score.max())
        return dict(zip(self.names, score / score.sum()))

    def depth(self, name: str, situation: Optional[Situation] = None) -> Optional[float]:
        """Yards past the line where this route is usually caught."""
        if name not in self.names:
            return None
        s = situation or Situation("", "", 1, 10, 60, 1, "15:00")
        start, to_go, short = self._depth[self.names.index(name)]
        room = s.yards_to_goal + 7.0  # the back half of the end zone
        return float(min(start + to_go * min(s.distance, 15) + short * (s.down >= 3), room))
