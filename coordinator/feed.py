"""ESPN's unofficial play feed, turned into situations and finished plays."""

from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import replace
from datetime import datetime, timedelta
from typing import Optional

from .brain import Brain, plain
from .game import Game, Setting
from .models import Cues, PlayRecord, Prediction, Situation

API = "https://site.api.espn.com/apis/site/v2/sports/football/nfl/"
RENAMED = {"WSH": "WAS", "LAR": "LA", "JAC": "JAX"}
NAME = r"[A-Z][\w'-]*\.(?:St\. )?[A-Z][\w'-]+"


def fetch(path: str) -> dict:
    request = urllib.request.Request(API + path, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request, timeout=15) as reply:
        return json.load(reply)


def team_name(code: str) -> str:
    return RENAMED.get(code, code)


def list_games() -> list[dict]:
    """Yesterday's, today's and tomorrow's games."""
    events, today = [], datetime.now()
    for days in (-1, 0, 1):
        day = (today + timedelta(days)).strftime("%Y%m%d")
        events += fetch("scoreboard?dates=" + day)["events"]
    return events


def find_game(team: str) -> Optional[str]:
    def plays(event):
        sides = event["competitions"][0]["competitors"]
        codes = {team_name(s["team"]["abbreviation"]) for s in sides}
        return team_name(team.upper()) in codes

    order = {"in": 0, "pre": 1, "post": 2}
    games = [e for e in list_games() if plays(e)]
    games.sort(key=lambda e: order.get(e["status"]["type"]["state"], 3))
    return games[0]["id"] if games else None


def call_from_text(play: dict) -> Optional[str]:
    """The call as far as ESPN's text shows it. Passes are never split into types."""
    kind, text = play.get("type", {}).get("text", ""), play.get("text", "")
    if "Field Goal" in kind:
        return "Field goal"
    if "Punt" in kind or re.search(r"\bpunts\b", text):
        return "Punt"
    dead = r"kneels|spiked|TWO-POINT|kicks \d+ yards|extra point"
    if re.search(dead, text) and not re.search(r"\bpass\b.*\byards?\b", text):
        return None
    if re.search(r"\bNo Play\b", text, re.I) or kind == "Penalty":
        return None
    if re.search(r"\bpass(es)?\b|\bsacked\b|\bscrambles\b", text):
        return "Pass"
    if re.search(r"\b(left|right) (end|tackle)\b", text):
        return "Outside run"
    if re.search(r"\b(up the middle|(left|right) guard)\b", text):
        return "Inside run"
    return "Inside run" if kind in ("Rush", "Rushing Touchdown") else None


def player_from_text(text: str, is_pass: bool) -> str:
    before = r"(?:to|for|intended for) " if is_pass else ""
    match = re.search(f"{before}({NAME})", text)
    return match[1] if match else ""


class EspnFeed:
    """Applies ESPN's summary to a Game.

    ESPN edits plays after the fact, so every update re-reads the whole game. The
    prediction shown before each snap is kept, so later edits can't improve it.
    """

    def __init__(self, brain: Brain, data: dict, replay: bool = False):
        sides = data["header"]["competitions"][0]["competitors"]
        self.team_by_id = {s["team"]["id"]: team_name(s["team"]["abbreviation"]) for s in sides}
        home = next(s for s in sides if s["homeAway"] == "home")["team"]["id"]
        away = next(i for i in self.team_by_id if i != home)
        odds = (data.get("pickcenter") or [{}])[0]
        place = data.get("gameInfo", {})
        weather = place.get("weather") or {}
        dome = bool(place.get("venue", {}).get("indoor")) or not weather
        self.game = Game(
            brain,
            Setting(
                home=self.team_by_id[home],
                away=self.team_by_id[away],
                home_spread=-float(odds.get("spread") or 0),
                total=float(odds.get("overUnder") or 44.5),
                dome=dome,
                wind=0 if dome else float(weather.get("gust") or 0) * 0.6,
            ),
        )
        self.replay = replay
        self._before_snap: dict[str, Prediction] = {}
        self._position: Optional[tuple] = None
        if not replay:  # ESPN lists today's injuries, which would be wrong for an old game
            self.read_injuries(data)

    @property
    def position(self) -> Optional[tuple]:
        """Changes whenever a play is added."""
        return self._position

    def read_injuries(self, data: dict) -> None:
        out: dict[str, set[str]] = {}
        for side in data.get("injuries") or []:
            team = team_name(side["team"]["abbreviation"])
            for row in side.get("injuries", []):
                self.game.health[plain(row["athlete"]["displayName"])] = _injury(row)
                if re.search(r"\bout\b|doubtful|reserve", str(row.get("status", "")), re.I):
                    out.setdefault(team, set()).add(plain(row["athlete"]["displayName"]))
        self.game.report_injuries(out)

    @staticmethod
    def _plays(data: dict) -> list[dict]:
        drives = data.get("drives") or {}
        every = list(drives.get("previous") or [])
        current = drives.get("current")
        if current and current.get("id") not in {d.get("id") for d in every}:
            every.append(current)
        plays = {p["id"]: p for d in every for p in d.get("plays", [])}
        return list(plays.values())

    def _side(self, spot: dict) -> Optional[str]:
        return self.team_by_id.get(str((spot.get("team") or {}).get("id")))

    def _situation(self, spot, play, scores, timeouts) -> Optional[Situation]:
        offense = self._side(spot)
        down, to_goal = spot.get("down"), spot.get("yardsToEndzone")
        if not offense or down not in (1, 2, 3, 4) or not to_goal:
            return None
        # On some punts ESPN counts from the wrong end, but the text ("CIN 45") is right.
        text = re.fullmatch(r"(\w+) (\d+)", spot.get("possessionText") or "")
        if text and team_name(text[1]) in self.game.teams:
            to_goal = 100 - int(text[2]) if team_name(text[1]) == offense else int(text[2])
        defense = self.game.other(offense)
        return Situation(
            offense, defense, down, spot["distance"], to_goal,
            play["period"]["number"], play["clock"]["displayValue"],
            scores[offense], scores[defense], timeouts[offense], timeouts[defense],
        )  # fmt: skip

    def _find_quarterback(self, offense: str, text: str) -> None:
        game = self.game
        match = re.search(
            r"([A-Z][\w'.-]*\.[A-Z][\w'-]+(?: [A-Z][a-z]+)?) (?:pass|sacked|scrambles)", text
        )
        if not match or offense in game.quarterback:
            return
        parts = match[1].split(".")
        first, last = parts[0][0], parts[-1].split()[-1].lower()
        for name in game.brain.quarterbacks:
            if name[0] == first and name.split()[-1].lower() == last:
                game.quarterback[offense] = name
                return

    def _points(self, play: dict, s: Situation, scores: dict) -> float:
        """Expected points added by a finished play, from the offense's side."""
        points = self.game.brain.expected_points
        before = points(s.down, s.distance, s.yards_to_goal, s.half_seconds)
        home, away = self.game.teams
        scored = (play["homeScore"] - scores[home]) - (play["awayScore"] - scores[away])
        scored *= 1 if s.offense == home else -1
        end = play.get("end") or {}
        if scored:
            kickoff = -0.9 if scored > 0 else 0.9
            extra_point = 1 if scored == 6 else -1 if scored == -6 else 0
            after = scored + kickoff + extra_point
        elif end.get("down") in (1, 2, 3, 4) and end.get("yardsToEndzone"):
            after = points(end["down"], end["distance"], end["yardsToEndzone"], s.half_seconds)
            after *= 1 if self._side(end) == s.offense else -1
        else:
            after = before
        return after - before

    def update(self, data: dict, first: Optional[int] = None) -> None:
        """Bring the game up to date. first limits it to that many plays, for replays."""
        game = self.game
        with game.lock:
            if not self.replay:  # a finished game's totals would give away the ending
                game.tonight = box_score(data)
            plays = self._plays(data)[:first]
            home, away = game.teams
            scores, timeouts, half = {home: 0, away: 0}, {home: 3, away: 3}, 1
            upcoming: Optional[Situation] = None
            game.history = []
            for play in plays:
                quarter = play["period"]["number"]
                now_half = 1 if quarter <= 2 else 2 if quarter <= 4 else 3
                each = 3 if now_half < 3 else 2
                if now_half != half:
                    timeouts, half = {home: each, away: each}, now_half
                called = re.search(r"Timeout #(\d) by (\w+)", play.get("text", ""))
                if called and team_name(called[2]) in timeouts:
                    timeouts[team_name(called[2])] = max(0, each - int(called[1]))

                call = call_from_text(play)
                s = self._situation(play.get("start") or {}, play, scores, timeouts)
                if call and s:
                    self._find_quarterback(s.offense, play["text"])
                    game.history.append(
                        PlayRecord(
                            prediction=self._prediction(play, s, play is plays[-1]),
                            kind=call,
                            text=play["text"],
                            points=self._points(play, s, scores),
                            player=player_from_text(play["text"], call == "Pass"),
                        )
                    )
                scores = {home: play["homeScore"], away: play["awayScore"]}
                upcoming = self._situation(play.get("end") or {}, play, scores, timeouts)
            position = (len(plays), plays[-1]["id"] if plays else 0)
            new_play, self._position = position != self._position, position
            game.set_pending(upcoming, new_play)

    def _prediction(self, play: dict, s: Situation, latest: bool) -> Prediction:
        kept = self._before_snap.get(play["id"])
        if kept and _spot(kept.situation) == _spot(s):
            return kept
        # The formation cues still on the game belong to the snap that just finished.
        made = self.game.predict(s, replace(self.game.cues) if latest else Cues())
        self._before_snap[play["id"]] = made
        return made


def _injury(row: dict) -> str:
    what = (row.get("details") or {}).get("type")
    return ", ".join(str(part) for part in (row.get("status"), what and what.lower()) if part)


# For each kind of ESPN box score row: the numbers worth reading, and how to say them.
BOX_SCORE = {
    "passing": (("C/ATT", "{}"), ("YDS", "{} yards"), ("TD", "{} TD"), ("INT", "{} INT")),
    "receiving": (
        ("REC", "{} caught"),
        ("TGTS", "{} targets"),
        ("YDS", "{} yards"),
        ("TD", "{} TD"),
    ),
    "rushing": (("CAR", "{} carries"), ("YDS", "{} yards"), ("TD", "{} TD")),
    "defensive": (
        ("TOT", "{} tackles"),
        ("SACKS", "{} sacks"),
        ("PD", "{} passes broken up"),
        ("QB HTS", "{} QB hits"),
    ),
    "interceptions": (("INT", "{} INT"),),
}
ALWAYS = {"C/ATT", "YDS", "REC", "CAR", "TOT"}  # said even when it is zero


def _one(found: re.Match) -> str:
    return "1 carry" if found[1] == "carr" else f"1 {found[1]}"


def box_score(data: dict) -> dict[str, list[str]]:
    """plain() player names to what they have done in this game, one line per kind."""
    out: dict[str, list[str]] = {}
    for side in (data.get("boxscore") or {}).get("players") or []:
        for table in side.get("statistics") or []:
            wanted, labels = BOX_SCORE.get(table.get("name"), ()), table.get("labels") or []
            for row in table.get("athletes") or [] if wanted else []:
                have = dict(zip(labels, row.get("stats") or []))
                parts = [
                    words.format(have[key])
                    for key, words in wanted
                    if key in have and (key in ALWAYS or have[key] not in ("0", "0.0", "--"))
                ]
                if parts:
                    name = plain(row["athlete"]["displayName"])
                    line = re.sub(
                        r"\b1 (carr|tackle|sack|target|pass)(ies|es|s)\b", _one, ", ".join(parts)
                    )
                    out.setdefault(name, []).append(line)
    return out


def _spot(s: Situation) -> tuple:
    return s.offense, s.down, s.distance, s.yards_to_goal
