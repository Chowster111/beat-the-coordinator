"""One game in progress: its history, the current situation, and what has been heard or seen."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Optional

from .brain import Brain, plain
from .listen import NameFinder, call_heard, hear
from .models import (
    CALLS,
    Coverage,
    Cues,
    Note,
    PlayRecord,
    Prediction,
    Situation,
    Source,
    describe_cues,
)

BY_HAND = ("you", "typed")  # beats anything heard or seen
HOLD_SECONDS = 75


@dataclass
class Setting:
    """Facts about the game that don't change during it."""

    home: str
    away: str
    home_spread: float = 0.0  # points the home team is favored by
    total: float = 44.5
    dome: bool = True
    wind: float = 0.0


@dataclass
class HeldLook:
    """A formation read before the play feed reached that down."""

    offense: str
    down: Optional[int]
    distance: Optional[int]
    cues: dict[str, float]
    coverage: Optional[Coverage]
    at: float


class Game:
    """All changes go through these methods, which take the lock, so threads can share one Game."""

    def __init__(self, brain: Brain, setting: Setting):
        self.brain = brain
        self.setting = setting
        self.teams = (setting.home, setting.away)
        self.lock = threading.RLock()
        self.history: list[PlayRecord] = []
        self.pending: Optional[Situation] = None
        self.prediction: Optional[Prediction] = None
        self.cues = Cues()
        self.coverage: Optional[Coverage] = None
        self.coverage_source: Source = "assumed"
        self.guards: dict[str, dict[str, tuple[str, Source]]] = {t: {} for t in self.teams}
        self.quarterback: dict[str, str] = {}
        self.tonight: dict[str, list[str]] = {}  # plain() name to stats in this game
        self.health: dict[str, str] = {}  # plain() name to injury status
        self.out: dict[str, set[str]] = {
            team: {row[0] for row in self._line(team) if row[3]} for team in self.teams
        }
        self.marked_out: set[tuple[str, str]] = set()
        self.maybe_hurt: list[tuple[str, str]] = []
        self.notes: list[Note] = []
        self.held: Optional[HeldLook] = None
        self.heard_call: Optional[str] = None  # the last play, as the announcer told it
        self.names = NameFinder(brain.rosters, self.teams)
        self.status: dict[str, str] = {}
        self._simulations: tuple = (None, {})

    # ---- who is playing -------------------------------------------------
    def _line(self, team: str) -> list:
        return self.brain.usage.get(team, {}).get("line", [])

    def other(self, team: str) -> str:
        return self.setting.away if team == self.setting.home else self.setting.home

    def absent(self, team: str) -> set[str]:
        """plain() names of everyone out for this team."""
        marked = {name for t, name in self.marked_out if t == team}
        return {plain(name) for name in self.out[team] | marked}

    def report_injuries(self, names: dict[str, set[str]]) -> None:
        """names: team to plain() names listed as out."""
        with self.lock:
            for team in self.teams:
                known = [row[0] for row in self._line(team)]
                known += [p.name for p in self.brain.rosters.get(team, [])]
                self.out[team] |= {n for n in known if plain(n) in names.get(team, ())}

    def mark_player(self, team: str, name: str, out: bool) -> None:
        with self.lock:
            self.maybe_hurt = [m for m in self.maybe_hurt if m != (team, name)]
            (self.marked_out.add if out else self.marked_out.discard)((team, name))
            self._predict()

    # ---- the situation and the prediction -------------------------------
    def features(self, s: Situation) -> dict[str, float]:
        """Model inputs. Everything here is known before the snap."""
        brain, setting = self.brain, self.setting
        offense, defense = brain.team(s.offense), brain.team(s.defense)
        at_home = s.offense == setting.home

        def missing(team, group):
            gone = self.absent(team)
            return sum(r[2] for r in self._line(team) if r[1] == group and plain(r[0]) in gone)

        mine = [p for p in self.history if p.prediction.situation.offense == s.offense]
        plays = [p for p in mine if not p.is_kick]
        passes = [p for p in plays if p.is_pass]
        runs = [p for p in plays if not p.is_pass]
        surprise = sum(p.is_pass - p.prediction.pass_chance for p in plays)
        qb = self.quarterback.get(s.offense)
        return dict(
            down=s.down,
            ydstogo=s.distance,
            yardline_100=s.yards_to_goal,
            goal_to_go=int(s.distance >= s.yards_to_goal),
            game_seconds_remaining=s.game_seconds,
            half_seconds_remaining=s.half_seconds,
            score_differential=s.offense_score - s.defense_score,
            posteam_timeouts_remaining=s.offense_timeouts,
            defteam_timeouts_remaining=s.defense_timeouts,
            half=1 if s.quarter <= 2 else 2,
            spread=setting.home_spread if at_home else -setting.home_spread,
            total_line=setting.total,
            home=int(at_home),
            dome=int(setting.dome),
            wind=setting.wind,
            off_poe=offense["off_poe"],
            def_poe=defense["def_poe"],
            off_deep=offense["off_deep"],
            off_short=offense["off_short"],
            off_ins=offense["off_ins"],
            def_deep=defense["def_deep"],
            off_pass=offense["off_pass"],
            def_pass=defense["def_pass"],
            off_run=offense["off_run"],
            def_run=defense["def_run"],
            qb_epa=(
                brain.quarterbacks.get(qb, brain.new_quarterback) if qb else offense["off_pass"]
            ),
            g_poe=surprise / (len(plays) + 12),
            g_pass=sum(p.points for p in passes) / (len(passes) + 12),
            g_run=sum(p.points for p in runs) / (len(runs) + 12),
            prev_pass=float(mine[-1].is_pass) if mine else 0.5,
            prev2=float(mine[-2].is_pass) if len(mine) > 1 else 0.5,
            prev_epa=max(-4, min(4, mine[-1].points)) if mine else 0.0,
            last_call=self._kind(mine[-1]) if mine else -1,
            last_down=mine[-1].prediction.situation.down if mine else 0,
            miss_ol=missing(s.offense, "ol"),
            miss_rec=missing(s.offense, "rec"),
            miss_rb=missing(s.offense, "rb"),
            miss_dl=missing(s.defense, "dl"),
            miss_lb=missing(s.defense, "lb"),
            miss_db=missing(s.defense, "db"),
        )

    @staticmethod
    def _kind(play: PlayRecord) -> int:
        """The feed doesn't tell kinds of passes apart, so neither does this."""
        return 4 if play.is_pass else CALLS.index(play.kind)

    def predict(self, s: Situation, cues: Optional[Cues] = None) -> Prediction:
        with self.lock:
            return self.brain.predict(s, self.features(s), cues or Cues())

    def history_mark(self) -> tuple:
        """Changes when a play is added or the next snap changes."""
        return len(self.history), self.pending

    def record(self, play: PlayRecord) -> None:
        """Add a finished play. The ESPN feed rebuilds the history itself instead."""
        with self.lock:
            self.history = self.history + [play]

    def _predict(self) -> None:
        self.prediction = self.predict(self.pending, self.cues) if self.pending else None

    def set_pending(self, s: Optional[Situation], new_play: bool) -> None:
        """Move to the next snap. new_play clears what was seen before the last one."""
        with self.lock:
            self.pending = s
            if new_play:
                self.cues = Cues()
                self.coverage = None
                held = self.held
                if (
                    held
                    and s
                    and held.offense == s.offense
                    and s.same_down(held.down, held.distance)
                    and time.time() - held.at < HOLD_SECONDS
                ):
                    self.observe(held.cues, held.coverage, [], "video")
                    self.held = None
            self._predict()

    # ---- what is heard and seen -----------------------------------------
    def observe(
        self,
        cues: dict[str, Optional[float]],
        coverage: Optional[Coverage],
        pairs: list[tuple[str, str]],
        source: Source,
    ) -> None:
        with self.lock:
            offense = self.pending.offense if self.pending else None
            guards = self.guards[offense] if offense else {}
            if source not in BY_HAND:
                cues = {k: v for k, v in cues.items() if self.cues.source.get(k) not in BY_HAND}
                if self.coverage and self.coverage_source in BY_HAND:
                    coverage = None
                fixed = {r for r, (_, by) in guards.items() if by in BY_HAND}
                taken = {d for d, by in guards.values() if by in BY_HAND}
                pairs = [(r, d) for r, d in pairs if r not in fixed and d not in taken]
            self.cues.set(cues, source)
            if coverage:
                self.coverage, self.coverage_source = coverage, source
            for receiver, defender in pairs if offense else []:
                for other in [r for r, (d, _) in guards.items() if d == defender]:
                    del guards[other]
                guards[receiver] = (defender, source)
            if cues:
                self._predict()

    def set_coverage(self, coverage: Optional[Coverage]) -> None:
        with self.lock:
            self.coverage, self.coverage_source = coverage, "you"

    def note(self, text: str, facts: list[str]) -> list[str]:
        self.notes = (self.notes + [Note(text, facts)])[-8:]
        return facts

    def say(self, text: str, source: Source = "sound") -> list[str]:
        """Take one sentence of commentary, or something typed."""
        with self.lock:
            heard = hear(text, self.names, self.pending.offense if self.pending else None)
            self.observe(heard.cues, heard.coverage, heard.pairs, source)
            for team, name in heard.injuries:
                if (team, name) not in self.maybe_hurt and plain(name) not in self.absent(team):
                    self.maybe_hurt.append((team, name))
            facts = facts_of(heard.cues, heard.coverage, heard.pairs)
            self.heard_call = call_heard(text) or self.heard_call
            return self.note(text, facts + [f"{n} may be hurt" for _, n in heard.injuries])

    def hold(self, look: HeldLook) -> None:
        with self.lock:
            self.held = look

    def matchups(self, lineups: dict[str, dict]) -> dict[str, list[str]]:
        """Receiver to [defender, how we know]. Starts from an assumed alignment."""
        if not self.pending:
            return {}
        offense, defense = self.pending.offense, self.pending.defense
        receivers = [row[0] for spot in ("wr", "te", "rb") for row in lineups[offense][spot]]
        defenders = [row[0] for spot in ("cb", "lb", "s") for row in lineups[defense][spot]]
        pairs = dict(zip(receivers, defenders))
        known = self.guards[offense]
        for receiver, (defender, _) in known.items():
            if receiver in pairs and defender in defenders:
                other = next((r for r, d in pairs.items() if d == defender), None)
                if other:
                    pairs[other] = pairs[receiver]
                pairs[receiver] = defender
        return {
            r: [d, known[r][1] if known.get(r, ("",))[0] == d else "assumed"]
            for r, d in pairs.items()
        }

    # ---- what the screens show ------------------------------------------
    def simulations(self) -> dict[int, dict]:
        if not self.prediction:
            return {}
        s, allowed = self.pending, self.prediction.allowed
        key = (s.down, s.distance, s.yards_to_goal, tuple(allowed))
        if self._simulations[0] != key:
            runs = {i: self.brain.simulate(i, s) for i in range(5) if allowed[i]}
            self._simulations = (key, runs)
        return self._simulations[1]

    def lineups(self) -> dict[str, dict]:
        out = {}
        for team in self.teams:
            named = set(self.guards[team])
            named |= {d for d, _ in self.guards[self.other(team)].values()}
            out[team] = self.brain.lineup(team, self.other(team), self.absent(team), named)
        return out

    def _players(self, team: str) -> dict:
        usage, gone = self.brain.usage.get(team), self.absent(team)
        if not usage:
            return dict(rec=[], run=[], out=[], qb=None)

        def table(rows, count):
            total = sum(r[2] for r in rows if plain(r[0]) not in gone and r[5]) or 1
            return [
                [
                    r[1],
                    None if plain(r[0]) in gone or not r[5] else round(100 * r[2] / total),
                    r[3],
                    r[4],
                ]
                for r in rows
            ][:count]

        return dict(
            rec=table(usage["rec"], 7),
            run=table(usage["run"], 4),
            out=[[r[0], r[1]] for r in usage["line"] if plain(r[0]) in gone],
            qb=self.quarterback.get(team),
        )

    def view(self) -> dict:
        """Everything the page and the overlay need, ready for JSON."""
        with self.lock:
            lineups = self.lineups()
            return dict(
                calls=CALLS,
                home=self.setting.home,
                away=self.setting.away,
                now=as_row(self.prediction) if self.prediction else None,
                log=[
                    dict(
                        as_row(p.prediction),
                        kind=p.kind,
                        e=round(p.points, 2),
                        x=p.text,
                        w=p.player,
                        hit=p.correct,
                    )
                    for p in self.history
                ],
                P={team: self._players(team) for team in self.teams},
                L=lineups,
                guard=self.matchups(lineups),
                sim=self.simulations(),
                routes=self.brain.routes,
                cue=self.cues.known(),
                src=self.cues.source,
                cov=self.coverage,
                heard=[[n.text, n.facts] for n in self.notes],
                maybe=[list(m) for m in self.maybe_hurt],
                **{
                    key: self.status.get(key, "")
                    for key in ("err", "at", "ear", "eye", "mode", "cost")
                },
            )


def facts_of(cues: dict, coverage: Optional[str], pairs: list[tuple[str, str]]) -> list[str]:
    facts = describe_cues(cues)
    if coverage:
        facts.append(f"{coverage.capitalize()} coverage")
    return facts + [f"{defender} on {receiver}" for receiver, defender in pairs]


def as_row(p: Prediction) -> dict:
    s = p.situation
    return dict(
        o=s.offense,
        d=s.defense,
        q=s.quarter,
        t=s.clock,
        dn=s.down,
        yd=s.distance,
        y=s.yards_to_goal,
        s=[s.offense_score, s.defense_score],
        p=[round(100 * c, 1) for c in p.chances],
        v=[round(v, 2) for v in p.values],
        k=[int(a) for a in p.allowed],
        pr=p.predicted,
        op=p.optimal,
        xp=p.pass_chance,
        late=int(p.late),
    )
