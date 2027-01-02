"""The plain data objects that every other module passes around."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Literal, Optional

CALLS = [
    "Inside run",
    "Outside run",
    "Screen",
    "Play-action pass",
    "Dropback pass",
    "Field goal",
    "Punt",
]
RUNS = range(0, 2)
PASSES = range(2, 5)

Source = Literal["feed", "sound", "video", "typed", "you", "assumed"]
Coverage = Literal["man", "zone"]


@dataclass(frozen=True)
class Player:
    name: str
    number: int
    position: str
    group: str  # ol, qb, rb, rec, dl, lb or db
    usage: float  # share of recent snaps, 0 to 1
    routes: Optional[list[float]] = None  # receivers: chance of each route
    base_value: float = 0.0  # receivers: expected points per target
    zone_edge: dict[str, float] = field(default_factory=dict)  # by opponent
    coverage: Optional[dict] = None  # defenders: {e: edge, a: yards allowed, n: targets}


@dataclass(frozen=True)
class Situation:
    offense: str
    defense: str
    down: int
    distance: int
    yards_to_goal: int
    quarter: int
    clock: str
    offense_score: int = 0
    defense_score: int = 0
    offense_timeouts: int = 3
    defense_timeouts: int = 3

    @property
    def quarter_seconds(self) -> float:
        minutes, _, seconds = self.clock.partition(":")
        return int(minutes or 0) * 60 + float(seconds or 0)

    @property
    def half_seconds(self) -> float:
        return self.quarter_seconds + (900 if self.quarter in (1, 3) else 0)

    @property
    def game_seconds(self) -> float:
        left = max(0, 4 - self.quarter) * 900 if self.quarter <= 4 else 0
        return self.quarter_seconds + left

    def same_down(self, down: Optional[int], distance: Optional[int]) -> bool:
        """True unless a score graphic clearly shows a different down."""
        return down in (None, self.down) and distance in (None, self.distance)


@dataclass
class Cues:
    """What the offense and defense show before the snap. None means not seen."""

    shotgun: Optional[float] = None
    no_huddle: Optional[float] = None
    under: Optional[float] = None
    box: Optional[float] = None
    bf: Optional[float] = None  # running backs in the backfield
    mot: Optional[float] = None
    source: dict[str, Source] = field(default_factory=dict)

    @classmethod
    def names(cls) -> list[str]:
        return [f.name for f in fields(cls) if f.name != "source"]

    def known(self) -> dict[str, float]:
        pairs = ((name, getattr(self, name)) for name in self.names())
        return {name: value for name, value in pairs if value is not None}

    def set(self, values: dict[str, Optional[float]], source: Source) -> None:
        for name, value in values.items():
            if name not in self.names():
                continue
            setattr(self, name, value)
            if value is None:
                self.source.pop(name, None)
            else:
                self.source[name] = source

    def labels(self) -> list[str]:
        return describe_cues(self.known())


def describe_cues(values: dict[str, float]) -> list[str]:
    out = []
    if values.get("shotgun"):
        out.append("Shotgun")
    if values.get("under"):
        out.append("Under center")
    if values.get("no_huddle"):
        out.append("No huddle")
    if values.get("mot"):
        out.append("Motion")
    if "box" in values:
        out.append(f"{int(values['box'])} in the box")
    if "bf" in values:
        backs = int(values["bf"])
        out.append("Empty backfield" if not backs else f"{backs} back{'s' * (backs > 1)}")
    return out


@dataclass
class Prediction:
    situation: Situation
    chances: list[float]  # one per call, adds up to 1
    values: list[float]  # expected points added, one per call
    allowed: list[bool]  # calls common enough here to rate
    predicted: int
    optimal: int
    pass_chance: float
    half_seconds: float
    late: bool  # under five minutes left


@dataclass
class PlayRecord:
    """One finished play next to what was predicted before it."""

    prediction: Prediction
    kind: str  # a name from CALLS, or "Pass" when the type is not known
    text: str
    points: float = 0.0  # expected points added
    player: str = ""

    @property
    def is_pass(self) -> bool:
        return self.kind == "Pass" or self.kind in CALLS[2:5]

    @property
    def is_kick(self) -> bool:
        return self.kind in CALLS[5:]

    @property
    def correct(self) -> bool:
        if self.kind == "Pass":
            return self.prediction.predicted in PASSES
        return CALLS[self.prediction.predicted] == self.kind


@dataclass
class Heard:
    """Facts found in one sentence of commentary."""

    cues: dict[str, float] = field(default_factory=dict)
    injuries: list[tuple[str, str]] = field(default_factory=list)  # (team, name)
    pairs: list[tuple[str, str]] = field(default_factory=list)  # (receiver, defender)
    coverage: Optional[Coverage] = None


@dataclass
class Note:
    """One line in the "heard and seen" list."""

    text: str
    facts: list[str]
