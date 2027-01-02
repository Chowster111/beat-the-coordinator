"""The trained models, the team data and the pool of real plays behind the simulator."""

from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path

import lightgbm as lgb
import numpy as np

from .habits import Habits
from .models import Cues, Player, Prediction, Situation

DATA = Path(__file__).parent / "data"
LOST_BALL = (2, 6)  # result codes for an interception and a lost fumble


def plain(name: str) -> str:
    """Lower-case letters only, without Jr. or III, so names match across sources."""
    return re.sub(r"[^a-z]", "", re.sub(r"\b(jr|sr|ii|iii|iv)\b\.?", "", name.lower()))


class Brain:
    """Read-only once loaded, so one Brain can serve any number of games."""

    def __init__(self, folder: Path = DATA):
        with open(folder / "models.pkl", "rb") as handle:
            saved = pickle.load(handle)
        self.feature_names: list[str] = saved["F"]
        self.value_names: list[str] = saved["SIT"] + saved["STR"]
        self.cue_names: list[str] = saved["VIS"]
        self._habit_names: list[str] = saved["HABITS"]
        self._habits = Habits(folder / "habits.json")
        self._ridge = saved["ridge"]
        self._calls = lgb.Booster(model_str=saved["pred"])
        self._points = lgb.Booster(model_str=saved["ep"])

        teams = json.loads((folder / "teams.json").read_text())
        self.week: int = teams["week"]
        self.strength: dict[str, dict[str, float]] = teams["teams"]
        self.usage: dict[str, dict] = teams["players"]
        self.quarterbacks: dict[str, float] = teams["qb"]
        self.new_quarterback: float = teams["qb_new"]
        keys = next(iter(self.strength.values()))
        self.average_team = {
            key: float(np.mean([team[key] for team in self.strength.values()])) for key in keys
        }

        lineups = json.loads((folder / "lineups.json").read_text())
        self.routes: list[str] = lineups["routes"]
        self.rosters = {
            team: [self._player(row) for row in rows] for team, rows in lineups["teams"].items()
        }

        pool = np.load(folder / "pool.npz")
        look = np.c_[pool["down"], np.log(pool["ydstogo"].clip(1, 25)), pool["yardline_100"]]
        result = np.c_[pool["gain"], pool["air"], pool["side"], pool["r"]].astype(int)
        self._pool = {
            call: (look[pool["ai"] == call], result[pool["ai"] == call]) for call in range(5)
        }
        self._rng = np.random.default_rng()

    @staticmethod
    def _player(row: dict) -> Player:
        return Player(
            row["n"], row["j"], row["p"], row["g"], row["u"],
            row.get("r"), row.get("b", 0.0), row.get("e", {}), row.get("c"),
        )  # fmt: skip

    def team(self, name: str) -> dict[str, float]:
        """Season strength, or the league average for a team we don't know."""
        return self.strength.get(name, self.average_team)

    def expected_points(self, down: int, distance: int, to_goal: int, half_seconds: float) -> float:
        row = np.array([[down, distance, to_goal, half_seconds]], float)
        return float(self._points.predict(row)[0])

    def _call_values(self, f: dict[str, float]) -> list[float]:
        distance, to_goal, down = f["ydstogo"], f["yardline_100"], f["down"]
        log_distance = math.log(min(max(distance, 1), 25))
        row = [float(f[name]) for name in self.value_names] + [log_distance]
        for d in (1, 2, 3, 4):
            row += [float(down == d), log_distance * (down == d)]
        short = distance <= 2
        row += [
            float(to_goal <= 20),
            float(to_goal <= 4),
            (to_goal / 50) ** 2,
            float(short),
            float(short and down >= 3),
        ]
        x = np.array(row)
        return [
            float(((x - np.array(mean)) / np.array(scale)) @ np.array(weights) + base)
            for mean, scale, weights, base in self._ridge
        ]

    def predict(self, situation: Situation, features: dict[str, float], cues: Cues) -> Prediction:
        """The likely call from the classifier, the best call from the points model."""
        seen = cues.known()
        row = [float(features[name]) for name in self.feature_names]
        row += [seen.get(name, np.nan) for name in self.cue_names]
        habits = self._habits.features(situation, cues)
        row += [habits[name] for name in self._habit_names]
        chances = self._calls.predict(np.array([row], float))[0]
        values = self._call_values(features)
        fourth, to_goal = situation.down == 4, situation.yards_to_goal
        ending = situation.half_seconds < 45
        possible = [True] * 5 + [(fourth or ending) and to_goal <= 45, fourth and to_goal >= 33]
        allowed = [bool(ok and chance >= 0.04) for ok, chance in zip(possible, chances)]
        scrimmage = float(sum(chances[:5]))
        return Prediction(
            situation=situation,
            chances=[float(c) for c in chances],
            values=values,
            allowed=allowed,
            predicted=int(np.argmax(chances)),
            optimal=max((i for i in range(7) if allowed[i]), key=lambda i: values[i]),
            pass_chance=float(sum(chances[2:5]) / scrimmage) if scrimmage else 0.5,
            half_seconds=situation.half_seconds,
            late=situation.game_seconds < 300,
        )

    def simulate(self, call: int, s: Situation, similar: int = 300, shown: int = 36) -> dict:
        """What happened on the most similar real plays that used this call."""
        look, result = self._pool[call]
        gap = np.abs(look[:, 0] - s.down) * np.where((s.down < 3) & (look[:, 0] < 3), 0.5, 1.2)
        gap += np.abs(look[:, 1] - math.log(max(1, min(s.distance, 25)))) * 1.1
        gap += np.abs(look[:, 2] - s.yards_to_goal) / (8 if s.yards_to_goal <= 20 else 35)
        plays = result[np.argpartition(gap, similar)[:similar]].copy()
        plays[:, 0] = np.minimum(plays[:, 0], s.yards_to_goal)
        gain, kept = plays[:, 0], ~np.isin(plays[:, 3], LOST_BALL)

        def percent(mask):
            return round(100 * float(mask.mean()))

        return dict(
            m=round(float(np.where(kept, gain, 0).mean()), 1),
            f=percent((gain >= s.distance) & kept),
            t=percent((gain >= s.yards_to_goal) & kept),
            x=percent(~kept),
            # share of plays that end incomplete, sacked, intercepted, fumbled away
            b=[round(100 * float((plays[:, 3] == r).mean()), 1) for r in (1, 3, 2, 6)],
            s=plays[self._rng.permutation(similar)[:shown]].reshape(-1).tolist(),
        )

    def lineup(
        self, team: str, opponent: str, out: set[str], named: set[str] = frozenset()
    ) -> dict:
        """Likely eleven on each side by recent snaps.

        out holds plain() names to leave off. named players were just mentioned or
        seen, so they always make it. Rows are [name, number, position, usage, extra].
        """
        ranked = sorted(
            (p for p in self.rosters.get(team, []) if plain(p.name) not in out),
            key=lambda p: (p.name not in named, -p.usage),
        )
        used: set[str] = set()

        def extra(p: Player):
            if p.routes:
                return dict(r=p.routes, b=p.base_value, e=p.zone_edge.get(opponent, 0))
            return p.coverage

        def take(count, groups=(), positions=()):
            chosen = [
                p
                for p in ranked
                if p.name not in used and (p.group in groups or p.position in positions)
            ][:count]
            used.update(p.name for p in chosen)
            return [[p.name, p.number, p.position, p.usage, extra(p)] for p in chosen]

        eleven = dict(
            ol=take(5, ["ol"]),
            qb=take(1, ["qb"]),
            rb=take(1, ["rb"]),
            te=take(1, positions=["TE"]),
            wr=take(3, positions=["WR"]),
            te2=[],
            cb=take(3, positions=["CB", "DB"]),
            s=take(2, positions=["S", "FS", "SS", "SAF"]),
            dl=take(4, ["dl"]),
            lb=take(2, ["lb"]),
        )
        fill = [
            ("dl", 4, ["lb"]), ("cb", 3, ["db"]), ("s", 2, ["db"]), ("lb", 2, ["db", "dl"]),
            ("wr", 3, ["rec"]), ("te", 1, ["rec", "ol"]), ("rb", 1, ["rec"]),
        ]  # fmt: skip
        for spot, count, groups in fill:
            if len(eleven[spot]) < count:
                eleven[spot] += take(count - len(eleven[spot]), groups)
        for spot in ("wr", "te", "rb"):
            for row in eleven[spot]:
                if not (row[4] and "r" in row[4]):
                    row[4] = dict(r=[1 / 13] * 13, b=0, e=0)
        for spot in ("cb", "s", "lb"):
            for row in eleven[spot]:
                if not (row[4] and "n" in row[4]):
                    row[4] = dict(e=0, a=None, n=0)
        return eleven
