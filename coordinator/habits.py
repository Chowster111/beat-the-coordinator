"""How often each coordinator and team passes, screens, fakes or runs inside, by the look they
show and the down and distance.

The same list of rates feeds the training and the live app. Each rate leans on a broader one
until there are enough plays: a coordinator's on everyone's, a team's on its coordinator's.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import NamedTuple, Optional

from .models import Cues, Situation
from .route_calls import need

NAN = float("nan")


class Rate(NamedTuple):
    name: str  # names that start with _ only support others
    by: tuple[str, ...]
    of: str  # pass, screen, fake (of passes), inside (of runs) or gun
    prior: int  # plays of the broader rate mixed in
    base: Optional[str] = None


RATES = [
    Rate("look", ("gun", "need"), "pass", 50),
    Rate("look_box", ("gun", "need", "box", "backs"), "pass", 50, "look"),
    Rate("_gun", ("gun",), "pass", 50),
    Rate("caller_look", ("caller", "gun", "need"), "pass", 25, "look"),
    Rate("caller_gun", ("caller", "gun"), "pass", 40, "_gun"),
    Rate("team_look", ("team", "gun", "need"), "pass", 15, "caller_look"),
    Rate("defense_look", ("defense", "gun", "need"), "pass", 40, "look"),
    Rate("_need", ("need",), "pass", 50),
    Rate("caller_need", ("caller", "need"), "pass", 30, "_need"),
    Rate("team_need", ("team", "need"), "pass", 20, "caller_need"),
    Rate("_need_gun", ("need",), "gun", 50),
    Rate("caller_shows", ("caller", "need"), "gun", 30, "_need_gun"),
]
for what in ("inside", "screen", "fake"):
    RATES += [
        Rate(f"_{what}_gun", ("gun",), what, 50),
        Rate(f"caller_{what}", ("caller", "gun"), what, 40, f"_{what}_gun"),
        Rate(f"team_{what}", ("team", "gun"), what, 30, f"caller_{what}"),
        Rate(f"_{what}_need", ("need",), what, 50),
        Rate(f"caller_{what}_need", ("caller", "need"), what, 40, f"_{what}_need"),
    ]
FEATURES = ["by_" + rate.name for rate in RATES if rate.name[0] != "_"]


def box_key(defenders: float) -> str:
    return str(int(min(8, max(5, defenders))))


class Habits:
    def __init__(self, path: Path = Path(__file__).parent / "data" / "habits.json"):
        self._tables: dict[str, dict[str, float]] = json.loads(path.read_text())

    def features(self, s: Situation, cues: Cues) -> dict[str, float]:
        """Every rate for this snap. Those that need a look nobody has seen yet are not numbers."""
        gun, box, backs = cues.shotgun, cues.box, cues.bf
        keys = {
            "need": need(s.down, s.distance),
            "gun": None if gun is None else "gun" if gun else "under",
            "box": None if box is None else box_key(box),
            "backs": None if backs is None else str(int(min(2, max(0, backs)))),
            "caller": s.offense,  # the tables are kept by today's team
            "team": s.offense,
            "defense": s.defense,
        }
        found: dict[str, float] = {}
        for rate in RATES:
            parts = [keys[part] for part in rate.by]
            value = None
            if None not in parts:
                value = self._tables[rate.name].get("|".join(parts))
                if value is None and rate.base:
                    value = found[rate.base]
            found[rate.name] = NAN if value is None or math.isnan(value) else value
        return {"by_" + name: value for name, value in found.items() if name[0] != "_"}
