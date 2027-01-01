"""Which play is coming: whole plays instead of separate routes, and what this coordinator
called before in the same spot.

A passing play gives everyone a route that fits the others. Only the route thrown to is
charted for real games, so nobody publishes which play was called. The plays here are common
ones written down by hand. The likeliest is the one whose routes, taken together, come out
likeliest in coordinator/route_calls.py. Their names are our reading, not the team's.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .models import Situation
from .route_calls import Look, need

GO, POST, CORNER, DIG, OUT, FLAT, SLANT, DRAG, CURL, SCREEN, SWING, ANGLE, WHEEL = (
    "GO", "POST", "CORNER", "IN/DIG", "DEEP OUT", "QUICK OUT", "SLANT", "SHALLOW CROSS/DRAG",
    "HITCH/CURL", "SCREEN", "SWING", "TEXAS/ANGLE", "WHEEL",
)  # fmt: skip

# Routes from the outside in, on the side with more receivers, on the other side, and for
# the running backs.
PLAYS: dict[str, tuple[tuple, tuple, tuple]] = {
    "Four verticals": ((GO, GO, POST), (GO, GO), (SWING, FLAT)),
    "Curl and flat": ((CURL, FLAT, CURL), (CURL, FLAT), (SWING, FLAT)),
    "All curls": ((CURL, CURL, CURL), (CURL, CURL), (ANGLE, SWING)),
    "Slant and flat": ((SLANT, FLAT, CURL), (SLANT, FLAT), (SWING, FLAT)),
    "Double slants": ((SLANT, SLANT, FLAT), (SLANT, SLANT), (SWING, FLAT)),
    "Stick": ((GO, FLAT, CURL), (SLANT, CURL), (SWING, FLAT)),
    "Smash": ((CURL, CORNER, DIG), (CURL, CORNER), (SWING, ANGLE)),
    "Flood": ((GO, OUT, FLAT), (POST, DRAG), (SWING, FLAT)),
    "Bootleg": ((CORNER, FLAT, DRAG), (DIG, DRAG), (FLAT, SWING)),
    "Double outs": ((OUT, FLAT, GO), (OUT, FLAT), (SWING, ANGLE)),
    "Quick outs": ((FLAT, FLAT, CURL), (FLAT, CURL), (SWING, FLAT)),
    "Fade and out": ((GO, FLAT, DRAG), (GO, FLAT), (SWING, FLAT)),
    "Mesh": ((CORNER, DRAG, CURL), (DRAG, FLAT), (WHEEL, SWING)),
    "Shallow cross": ((DRAG, DIG, CORNER), (GO, CURL), (SWING, FLAT)),
    "Dagger": ((DIG, GO, DRAG), (CURL, DRAG), (SWING, FLAT)),
    "Deep cross": ((GO, DIG, DRAG), (POST, DRAG), (SWING, FLAT)),
    "Post and dig": ((POST, DIG, DRAG), (CURL, DRAG), (SWING, FLAT)),
    "Post and deep cross": ((POST, FLAT, DRAG), (DIG, DRAG), (FLAT, SWING)),
    "Scissors": ((POST, CORNER, FLAT), (DIG, CURL), (SWING, FLAT)),
    "Post and wheel": ((POST, WHEEL, DRAG), (DIG, CURL), (WHEEL, SWING)),
    "Texas": ((GO, CORNER, FLAT), (CURL, DRAG), (ANGLE, FLAT)),
    "Receiver screen": ((SCREEN, GO, GO), (SLANT, CURL), (SWING, FLAT)),
    "Running back screen": ((GO, DRAG, CURL), (GO, DRAG), (SCREEN, SWING)),
}
ENOUGH = 25  # past plays before they say anything


def spots(across: list[float], backs: list[bool]) -> list[tuple[int, int]]:
    """Where each receiver is in a row of PLAYS: which group, and how far in from the outside."""
    wide = [i for i, back in enumerate(backs) if not back]
    left = [i for i in wide if across[i] < 0]
    right = [i for i in wide if across[i] >= 0]
    strong, weak = (left, right) if len(left) > len(right) else (right, left)
    out: list[tuple[int, int]] = [(2, 0)] * len(across)
    behind = [i for i, back in enumerate(backs) if back]
    for group, some in enumerate((strong, weak, behind)):
        for place, i in enumerate(sorted(some, key=lambda i: -abs(across[i]))):
            out[i] = group, place
    return out


def route_in(play: str, spot: tuple[int, int]) -> str:
    row = PLAYS[play][spot[0]]
    return row[min(spot[1], len(row) - 1)]


def likely_plays(
    chances: list[dict[str, float]], where: list[tuple[int, int]]
) -> list[tuple[str, list[str]]]:
    """Plays and the route each gives every receiver, best first. chances holds every
    receiver's routes, where comes from spots."""
    found = []
    for name in PLAYS:
        mine = [route_in(name, spot) for spot in where]
        found.append((sum(np.log(c[r]) for c, r in zip(chances, mine)), name, mine))
    return [(name, mine) for _, name, mine in sorted(found, reverse=True)]


@dataclass
class PastCalls:
    """What the one calling the plays did in the same spot."""

    who: str
    where: str  # "11 personnel, shotgun, 3rd and long"
    plays: int
    passed: float
    fields: dict[str, float]  # share of passes that were play-action, screens and deep
    routes: list[tuple[str, float]]  # the routes thrown to most


NEEDS = {
    "1": "1st down", "2s": "2nd and short", "2l": "2nd and long",
    "3s": "3rd or 4th and short", "3m": "3rd or 4th and medium", "3l": "3rd or 4th and long",
}  # fmt: skip


class Playbook:
    def __init__(self, path: Path = Path(__file__).parent / "data" / "past_calls.json"):
        saved = json.loads(path.read_text())
        self.names: list[str] = saved["routes"]
        self.callers: dict[str, str] = saved["callers"]
        self.defenses: dict[str, str] = saved["defenses"]
        self._counts: dict[str, dict[str, list[float]]] = saved["counts"]
        self._teams: dict[str, dict[str, list[float]]] = saved["teams"]  # this season, any caller
        self._league, self._weight = saved["league"], saved["weight"]

    def _add_up(self, rows: dict, people: Optional[str], gun: Optional[str], when: str):
        total = np.zeros(5 + len(self.names))
        for key, row in rows.items():
            theirs = key.split("|")
            if all(want in (None, has) for want, has in zip((people, gun, when), theirs)):
                total += row
        return total

    def past(self, s: Situation, look: Look) -> Optional[PastCalls]:
        """The narrowest group of past calls that is big enough."""
        when, caller = need(s.down, s.distance), self.callers.get(s.offense, "")
        theirs, team = self._counts.get(s.offense, {}), self._teams.get(s.offense, {})
        for who, rows, people, gun in (
            (caller, theirs, look.people, look.gun),
            (caller, theirs, None, look.gun),
            (caller, theirs, None, None),
            (f"{s.offense} this season", team, None, look.gun),
            (f"{s.offense} this season", team, None, None),
        ):
            row = self._add_up(rows, people, gun, when)
            plays, passes, charted = row[0], row[1], row[5:].sum()
            if plays < ENOUGH or charted < ENOUGH / 3 or people == "":
                continue
            words = [f"{people} personnel"] * bool(people)
            words += [{"gun": "shotgun", "under": "under center"}[gun]] * bool(gun)
            order = np.argsort(-row[5:])[:3]
            return PastCalls(
                who, ", ".join([*words, NEEDS[when]]), int(plays),
                float(passes / plays),
                {k: float(n / max(passes, 1)) for k, n in zip(("fake", "screen", "deep"), row[2:5])},
                [(self.names[i], float(row[5 + i] / charted)) for i in order],
            )  # fmt: skip
        return None

    def pass_chance(self, before: float, s: Situation, look: Look) -> float:
        """Moves the chance of a pass by how this coordinator differs from everyone else."""
        when = need(s.down, s.distance)
        usual = self._league.get(f"{look.gun}|{when}")
        row = self._add_up(self._counts.get(s.offense, {}), None, look.gun, when)
        if usual is None or not row[0]:
            return before
        rate = (row[1] + 30 * usual) / (row[0] + 30)
        before = min(0.97, max(0.03, before))
        odds = np.log(before / (1 - before))
        odds += self._weight * (np.log(rate / (1 - rate)) - np.log(usual / (1 - usual)))
        return float(1 / (1 + np.exp(-odds)))
