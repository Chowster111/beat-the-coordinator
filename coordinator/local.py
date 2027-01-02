"""Free reading, all on this computer.

Text recognition (RapidOCR) reads the score graphic. A small vision model (Qwen3.5, run by
Ollama) reads jersey numbers from close-ups. The roster turns numbers into names, and shows
which team wears which color and who has the ball. Plays come from the change in the score
graphic and from the commentary, because small models can't tell a run from a pass.
"""

from __future__ import annotations

import base64
import json
import re
import threading
import time
import urllib.error
import urllib.request
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Optional

import numpy as np

from .brain import Brain
from .game import Game, Setting
from .models import CALLS, Player, PlayRecord, Situation
from .vision import PlayReading, ReadingFailed
from .watch import OFFENSE, Watcher

OLLAMA = "http://127.0.0.1:11434"
JERSEY_MODEL = "qwen3.5:2b"
JERSEY_PROMPT = (
    "What is the jersey number on this football player? "
    "Reply with only the digits, or none if it is not readable."
)
AGREE = 2  # readings of the same number before a name is shown

NICKNAMES = {
    "cardinals": "ARI", "falcons": "ATL", "ravens": "BAL", "bills": "BUF", "panthers": "CAR",
    "bears": "CHI", "bengals": "CIN", "browns": "CLE", "cowboys": "DAL", "broncos": "DEN",
    "lions": "DET", "packers": "GB", "texans": "HOU", "colts": "IND", "jaguars": "JAX",
    "chiefs": "KC", "rams": "LA", "chargers": "LAC", "raiders": "LV", "dolphins": "MIA",
    "vikings": "MIN", "patriots": "NE", "saints": "NO", "giants": "NYG", "jets": "NYJ",
    "eagles": "PHI", "steelers": "PIT", "seahawks": "SEA", "49ers": "SF", "buccaneers": "TB",
    "titans": "TEN", "commanders": "WAS",
}  # fmt: skip
SPELLINGS = {"LAR": "LA", "WSH": "WAS", "JAC": "JAX", "ARZ": "ARI", "GNB": "GB", "KAN": "KC"}
ORDINALS = {"1st": 1, "2nd": 2, "3rd": 3, "4th": 4, "ot": 5}
DOWN = re.compile(r"\b(1st|2nd|3rd|4th)\s*(?:&|and)\s*(\d{1,2}|goal|inches)", re.I)
QUARTER = re.compile(r"\b(1st|2nd|3rd|4th|ot)\b(?!\s*(?:&|and))", re.I)
CLOCK = re.compile(r"(?<![\d:])(\d{1,2}:\d\d)\b")


@dataclass
class Word:
    """One piece of text found on screen."""

    text: str
    left: float
    top: float
    right: float
    bottom: float

    @property
    def height(self) -> float:
        return self.bottom - self.top

    @property
    def middle(self) -> float:
        return (self.top + self.bottom) / 2


@dataclass
class ScoreGraphic:
    teams: tuple[str, str]
    scores: dict[str, int]
    down: int
    distance: Optional[int]  # None for goal to go
    quarter: Optional[int] = None
    clock: Optional[str] = None


def team_in(text: str) -> Optional[str]:
    first = re.match(r"\s*([A-Za-z0-9]+)", text)
    if not first:
        return None
    word = first[1]
    if word.lower() in NICKNAMES:
        return NICKNAMES[word.lower()]
    code = SPELLINGS.get(word.upper(), word.upper())
    return code if word.isupper() and code in NICKNAMES.values() else None


def parse_score(words: list[Word]) -> Optional[ScoreGraphic]:
    """Find the score graphic among everything written on screen."""
    downs = [(w, m) for w in words if (m := DOWN.search(w.text))]
    if not downs:
        return None
    anchor, found = downs[0]
    size = anchor.height

    # Field numbers and signs are all over the picture. Only keep words near the down.
    def near(w: Word) -> bool:
        return abs(w.middle - anchor.middle) < 9 * size and abs(w.left - anchor.left) < 45 * size

    words = [w for w in words if near(w) and 0.4 * size < w.height < 3 * size]
    named = [(w, team) for w in words if (team := team_in(w.text))]
    teams = list(dict.fromkeys(team for _, team in named))
    if len(teams) != 2:
        return None
    scores: dict[str, int] = {}
    for w, team in named:
        same_word = re.search(r"\s(\d{1,2})$", w.text)
        if same_word:
            scores[team] = int(same_word[1])
            continue
        numbers = [
            n
            for n in words
            if re.fullmatch(r"\d{1,2}", n.text.strip())
            and abs(n.middle - w.middle) < 0.6 * w.height
            and 0 < n.left - w.right < 12 * w.height
        ]
        if numbers:
            scores[team] = int(min(numbers, key=lambda n: n.left).text)
    ball = found[2].lower()
    quarter = next((m for w in words if (m := QUARTER.search(w.text))), None)
    clock = next((m for w in words if (m := CLOCK.search(w.text))), None)
    return ScoreGraphic(
        (teams[0], teams[1]),
        scores,
        ORDINALS[found[1].lower()],
        None if ball == "goal" else 1 if ball == "inches" else int(ball),
        ORDINALS[quarter[1].lower()] if quarter else None,
        clock[1] if clock else None,
    )


class ScoreReader:
    """Reads the score graphic. After the first find it only looks where the graphic was."""

    def __init__(self):
        from rapidocr import RapidOCR

        self._ocr = RapidOCR(params={"Global.log_level": "error"})
        self._area: Optional[tuple[int, int, int, int]] = None

    def read(self, frame: np.ndarray) -> Optional[ScoreGraphic]:
        if self._area:
            x1, y1, x2, y2 = self._area
            graphic = parse_score(self._words(frame[y1:y2, x1:x2]))
            if graphic:
                return graphic
            self._area = None
        words = self._words(frame)
        graphic = parse_score(words)
        if graphic:
            self._remember(words, frame.shape)
        return graphic

    def _remember(self, words: list[Word], shape: tuple) -> None:
        anchor = next(w for w in words if DOWN.search(w.text))
        group = [w for w in words if team_in(w.text) or w is anchor]
        margin = 4 * anchor.height
        self._area = (
            int(max(0, min(w.left for w in group) - margin)),
            int(max(0, min(w.top for w in group) - margin)),
            int(min(shape[1], max(w.right for w in group) + 2 * margin)),
            int(min(shape[0], max(w.bottom for w in group) + margin)),
        )

    def _words(self, picture: np.ndarray) -> list[Word]:
        found = self._ocr(picture, use_det=True, use_cls=False, use_rec=True)
        if found.txts is None:
            return []
        return [
            Word(text, *np.min(corners, axis=0), *np.max(corners, axis=0))
            for text, corners in zip(found.txts, found.boxes)
        ]


class JerseyReader:
    """Asks the local vision model for the number in a close-up of one player."""

    def __init__(self, model: str = JERSEY_MODEL):
        self.model = model

    def problem(self) -> str:
        """Empty when the model is ready to use."""
        try:
            with urllib.request.urlopen(OLLAMA + "/api/tags", timeout=3) as reply:
                names = [m["name"] for m in json.load(reply)["models"]]
        except (OSError, ValueError, KeyError):
            return "Start Ollama to read jersey numbers"
        ready = self.model in names or self.model + ":latest" in names
        return "" if ready else f'Run "ollama pull {self.model}" to read jersey numbers'

    def read(self, frame: np.ndarray, box: np.ndarray) -> Optional[int]:
        import cv2

        x1, y1, x2, y2 = box
        tall = y2 - y1
        top, bottom = max(0, int(y1 + 0.1 * tall)), int(y1 + 0.6 * tall)
        torso = frame[top:bottom, max(0, int(x1 - 3)) : int(x2 + 3)]
        if min(torso.shape[:2]) < 12:
            return None
        grow = max(1.0, 240 / torso.shape[0])
        torso = cv2.resize(torso, None, fx=grow, fy=grow, interpolation=cv2.INTER_CUBIC)
        picture = base64.b64encode(cv2.imencode(".png", torso)[1]).decode()
        body = dict(
            model=self.model,
            stream=False,
            think=False,
            keep_alive="30m",
            options=dict(temperature=0, num_predict=8),
            messages=[dict(role="user", content=JERSEY_PROMPT, images=[picture])],
        )
        request = urllib.request.Request(
            OLLAMA + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as reply:
                text = json.load(reply)["message"]["content"]
        except (OSError, ValueError, KeyError) as error:
            raise ReadingFailed("The local model stopped answering") from error
        number = re.fullmatch(r"\D*(\d{1,2})\D*", text)
        return int(number[1]) if number else None


@dataclass
class SideFinder:
    """Works out which color each team wears, and which side has the ball, from numbers.

    A quarterback's or lineman's number only fits one side of one team, so a few readings
    are enough to rule out the other combinations.
    """

    rosters: dict[str, list[Player]]
    teams: tuple[str, str]
    colors: Counter = field(default_factory=Counter)  # evidence that teams[0] wears color 0

    def player(self, team: str, number: int, attacking: bool) -> Optional[Player]:
        fits = [
            p
            for p in self.rosters.get(team, [])
            if p.number == number and (p.group in OFFENSE) == attacking
        ]
        return max(fits, key=lambda p: p.usage) if fits else None

    def solve(
        self, seen: list[tuple[int, int]], offense: Optional[str] = None
    ) -> tuple[Optional[str], Optional[int]]:
        """seen is (jersey color, number) per player. Returns the offense and the color it
        wears, or None for whatever isn't clear yet."""
        ranked = []
        for attacking in self.teams if offense is None else (offense,):
            defending = self.teams[1] if attacking == self.teams[0] else self.teams[0]
            for color in (0, 1):
                hits = sum(
                    self.player(attacking if c == color else defending, n, c == color) is not None
                    for c, n in seen
                )
                first = color if attacking == self.teams[0] else 1 - color
                ranked.append((hits + min(2, 0.5 * self.colors[first]), attacking, color))
        ranked.sort(key=lambda r: -r[0])
        best = ranked[0]
        clear = [r for r in ranked if best[0] - r[0] < 1.5]
        attacking = best[1] if len({r[1] for r in clear}) == 1 else None
        color = best[2] if len(clear) == 1 else None
        return attacking, color

    def remember(self, offense: str, color: int) -> None:
        self.colors[color if offense == self.teams[0] else 1 - color] += 1


class FreeWatcher(Watcher):
    """A Watcher that reads the picture on this computer instead of asking Claude."""

    def __init__(self, brain: Brain, source=None, game: Optional[Game] = None, jerseys=None):
        super().__init__(brain, source, None, game)
        self.auto_read = True
        self.status = "Following players"
        self._score_reader: Optional[ScoreReader] = None
        self._jerseys = jerseys or JerseyReader()
        self._sides: Optional[SideFinder] = None
        self._votes: dict[int, Counter] = {}  # box id to numbers read
        self._tries: Counter = Counter()
        self._offense_known = False
        self._offense_color: Optional[int] = None

    def start(self) -> None:
        super().start()
        threading.Thread(target=self._read_jerseys, daemon=True).start()

    def _can_read(self) -> bool:
        return True

    # ---- the score graphic -----------------------------------------------
    def read_formation(self) -> bool:
        if self.from_feed:
            return False  # the play feed already has the down and the score
        with self._lock:
            current = self._frame
        if current is None or not self._reading.acquire(blocking=False):
            return False

        def work():
            try:
                if self._score_reader is None:
                    self._score_reader = ScoreReader()
                self.apply_score(self._score_reader.read(current[0]))
            except ImportError:
                self.status = 'Run "pip install rapidocr" to read the score graphic'
            finally:
                self._reading.release()

        threading.Thread(target=work, daemon=True).start()
        return True

    def apply_score(self, graphic: Optional[ScoreGraphic]) -> None:
        if graphic is None:
            self.status = "No score graphic found"
            return
        old = self.game.pending if self.game else None
        if old and set(self.game.teams) != set(graphic.teams):
            old = None
        same_down = old and (graphic.down, graphic.distance or old.distance) == (
            old.down,
            old.distance,
        )
        if same_down and not (graphic.down == 1 and self.game.heard_call):
            self.status = f"Still down {old.down}"
            return
        offense, known = self._who_has_it(graphic, old)
        defense = next(t for t in graphic.teams if t != offense)
        gained = self._finish_play(graphic, old, offense) if old else None
        to_goal = 60
        if old and old.offense == offense:
            to_goal = min(99, max(1, old.yards_to_goal - (gained or 0)))
        if graphic.distance is None:
            to_goal = min(to_goal, 10)
        s = Situation(
            offense=offense,
            defense=defense,
            down=graphic.down,
            distance=min(graphic.distance or to_goal, to_goal),
            yards_to_goal=to_goal,
            quarter=graphic.quarter or (old.quarter if old else 1),
            clock=graphic.clock or (old.clock if old else "15:00"),
            offense_score=graphic.scores.get(offense, old.offense_score if old else 0),
            defense_score=graphic.scores.get(defense, old.defense_score if old else 0),
        )
        if self.game is None or old is None:
            self.game = Game(self.brain, Setting(home=defense, away=offense))
        self._offense_known = known
        self.game.set_pending(s, new_play=s != old)
        self.game.heard_call = None
        self.status = f"Score read. {'' if known else 'Guessing '}{offense} has the ball"

    def _who_has_it(self, graphic: ScoreGraphic, old: Optional[Situation]) -> tuple[str, bool]:
        """A later down in the same series means the same offense."""
        if old is None:
            return graphic.teams[0], False
        if graphic.down > old.down:
            return old.offense, self._offense_known
        # A new first down. After a score or a fourth down the other team usually has it.
        scored = graphic.scores.get(old.offense, old.offense_score) > old.offense_score
        return (old.defense if scored or old.down == 4 else old.offense), False

    def _finish_play(self, new: ScoreGraphic, old: Situation, offense: str) -> Optional[int]:
        """Work out the last play from what changed. Returns the yards gained when known."""
        yards = None
        result, story = "unknown", "The down changed"
        rose = new.scores.get(old.offense, old.offense_score) - old.offense_score
        if rose >= 6:
            result, yards, story = "touchdown", old.yards_to_goal, "Touchdown"
        elif new.down == old.down + 1 and new.distance is not None:
            yards = old.distance - new.distance
            what = "Gained" if yards >= 0 else "Lost"
            story = f"{what} {abs(yards)} yard{'s' * (abs(yards) != 1)}"
        elif new.down == 1 and offense == old.offense:
            yards, story = old.distance, f"First down, at least {old.distance} yards"
        call = self.game.heard_call or "unclear"
        reading = PlayReading(
            call="Dropback pass" if call == "Pass" else call,
            concept=None,
            coverage="unclear",
            result=result,
            yards=yards,
            summary=story,
        )
        before = self.game.prediction
        self.last_play = story if call == "unclear" else f"{call}. {story}"
        if call != "unclear" and before:
            points = 0.0 if call in CALLS[5:] else self._points(reading, before.situation)
            self.game.record(PlayRecord(prediction=before, kind=call, text=story, points=points))
        return yards

    def _play_frames_done(self) -> None:
        self._play_frames.clear()  # the next score graphic says what happened

    def swap_offense(self) -> None:
        """The other team has the ball."""
        game = self.game
        if self.from_feed or game is None or game.pending is None:
            return
        s = game.pending
        game.set_pending(
            replace(
                s,
                offense=s.defense,
                defense=s.offense,
                offense_score=s.defense_score,
                defense_score=s.offense_score,
            ),
            new_play=True,
        )
        self._offense_known = True
        self.status = f"{s.defense} has the ball"

    # ---- jersey numbers --------------------------------------------------
    def _read_jerseys(self) -> None:
        problem, checked = self._jerseys.problem(), time.monotonic()
        while not self._stop.is_set():
            if problem:
                self.status = problem
                if time.monotonic() - checked > 10:
                    problem, checked = self._jerseys.problem(), time.monotonic()
                time.sleep(1)
                continue
            try:
                if self.paused or not self.read_one_jersey():
                    time.sleep(0.2)
            except ReadingFailed as error:
                problem = str(error)

    def read_one_jersey(self) -> bool:
        """Read the most promising player without a name. False if nobody is left to read."""
        with self._lock:
            current = self._frame
        if current is None or self.game is None:
            return False
        frame, boxes = current
        live = {t.id: t for t in self._tracker.live()}
        waiting = [
            (self._tries[i], -(box[3] - box[1]), i, box)
            for i, box in boxes
            if i in live and live[i].name is None and self._tries[i] < 12
        ]
        if not waiting:
            return False
        _, _, number, box = min(waiting, key=lambda w: w[:3])
        self._tries[number] += 1
        jersey = self._jerseys.read(frame, box)
        if jersey is not None:
            self._votes.setdefault(number, Counter())[jersey] += 1
            self.name_players()
        return True

    def name_players(self) -> None:
        """Turn agreed numbers into names, using the roster to settle the teams."""
        game = self.game
        with game.lock:
            s = game.pending
            if s is None:
                return
            if self._sides is None or set(self._sides.teams) != set(game.teams):
                self._sides = SideFinder(self.brain.rosters, game.teams)
            agreed = {}
            for track in self._tracker.live():
                votes = self._votes.get(track.id, Counter()).most_common(2)
                if votes and votes[0][1] >= AGREE and track.group in (0, 1):
                    if len(votes) == 1 or votes[0][1] > votes[1][1]:
                        agreed[track.id] = track, votes[0][0]
            # Players seen from the front often all get the same made-up number. Two teammates
            # on the field never share one, so repeated numbers are thrown out.
            count = Counter((track.group, number) for track, number in agreed.values())
            agreed = {i: (t, n) for i, (t, n) in agreed.items() if count[t.group, n] == 1}
            seen = [(track.group, number) for track, number in agreed.values()]
            fixed = s.offense if self.from_feed or self._offense_known else None
            offense, color = self._sides.solve(seen, fixed)
            if color is None:
                return
            if offense != s.offense:
                self.swap_offense()
                s = game.pending
            if not self._offense_known or color != self._offense_color:
                self._sides.remember(offense, color)
            self._offense_known, self._offense_color = True, color
            self._side_color = {"offense": color, "defense": 1 - color}
            taken = {(t.team, t.name) for t in self._tracker.live() if t.name}
            for track, number in agreed.values():
                attacking = track.group == color
                team = s.offense if attacking else s.defense
                player = self._sides.player(team, number, attacking)
                if player and track.name is None and (team, player.name) not in taken:
                    track.side = "offense" if attacking else "defense"
                    track.jersey, track.team, track.name = number, team, player.name
                    taken.add((team, player.name))
            self.status = f"{len(taken)} players named"
