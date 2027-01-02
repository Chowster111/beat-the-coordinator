"""Watches a picture source: follows players, spots snaps, and keeps the Game up to date."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .brain import Brain
from .cards import Card, CardMaker, Moment
from .detect import MODEL_FILE, PlayerDetector
from .game import Game, HeldLook, Setting, facts_of
from .models import CALLS, Player, PlayRecord, Situation
from .playview import CallShown, PlayShown, PlayView
from .routes import BLOCK
from .screen import PictureSource, PlayClock
from .track import PlayerTracker, Track
from .vision import FormationReading, FrameReader, PlayReading, ReadingFailed

OFFENSE = ("qb", "rb", "rec", "ol")
STEADY = 0.3  # seconds a formation is seen before it counts
READ_GAP = 6.0  # seconds between automatic readings


@dataclass
class ShownPlayer:
    """What the overlay draws for one player. Positions are fractions of the picture."""

    id: int
    box: tuple[float, float, float, float]
    velocity: tuple[float, float]  # a second
    group: int
    label: str
    ends: list[tuple[float, float]]  # likely path over the next 1.5 seconds
    spread: tuple[float, float]  # radii holding the player half the time, 1.5 seconds on
    card: Optional[Card] = None
    route: list[tuple[float, float]] = field(default_factory=list)  # likely path from here
    route_name: str = ""
    route_chance: float = 0.0
    depth: Optional[int] = None  # yards downfield where the route cuts
    other: list[tuple[float, float]] = field(default_factory=list)  # nearly as likely
    other_name: str = ""
    other_chance: float = 0.0
    target: Optional[float] = None  # chance of getting the ball
    chosen: bool = False
    why: str = ""  # how open they are and how deep, once the play has started


@dataclass
class Shown:
    at: float = 0.0
    players: list[ShownPlayer] = field(default_factory=list)
    phase: str = "waiting"
    frame_ms: float = 0.0
    passing: Optional[float] = None  # chance of a pass, updated through the play
    coverage: str = ""  # what the defense looks like, in words
    guards: dict[int, int] = field(default_factory=dict)  # defender's box to receiver's box
    zones: dict[int, list[tuple[float, float]]] = field(default_factory=dict)  # outlines
    call: list[str] = field(default_factory=list)  # the likely play and where it comes from


WORDS = {BLOCK: "", "IN/DIG": "dig", "SHALLOW CROSS/DRAG": "cross", "TEXAS/ANGLE": "angle"}


def route_word(name: str) -> str:
    """How to say a route on screen. Blocking isn't a route."""
    return WORDS.get(name, name.split("/")[0].lower())


def call_words(call: CallShown) -> list[str]:
    """The likely play, then what the one calling the plays did in the same spot before."""
    first, *rest = call.plays
    if call.running >= 0.5:
        lines = [f"Likely {'outside' if call.outside else 'inside'} run, {call.running:.0%}"]
        lines.append(f"If it's a pass: {first.lower()}, then {rest[0].lower()}")
    else:
        lines = [f"Likely pass, {1 - call.running:.0%}: {first.lower()}"]
        lines.append("Or " + " or ".join(name.lower() for name in rest))
    if past := call.past:
        lines.append(
            f"{past.who}, {past.where}: passed on {past.passed:.0%} of {past.plays:,} plays"
        )
        most = ", ".join(f"{route_word(name)} {share:.0%}" for name, share in past.routes)
        lines.append(f"Threw most to: {most}")
    return lines


class Watcher:
    """Two jobs on separate threads: following players many times a second, and slower
    readings by Claude. Only the first is needed for boxes and movement forecasts."""

    def __init__(
        self,
        brain: Brain,
        source: Optional[PictureSource] = None,
        reader: Optional[FrameReader] = None,
        game: Optional[Game] = None,
        budget: float = 2.0,
        detector: Optional[PlayerDetector] = None,
    ):
        self.brain, self.source, self.reader = brain, source, reader
        self.game = game
        self.from_feed = game is not None  # then the feed supplies the down and the results
        self.budget = budget  # dollars, for this run
        self.auto_read = reader is not None
        self.paused = False
        self.finished = False
        self.status = "Following players"
        if reader is None:
            self.status = "Boxes only"
        self.shown = Shown()
        self.last_play = ""
        self._detector = detector or (PlayerDetector() if source else None)
        self._tracker, self._clock = PlayerTracker(), PlayClock()
        self._play = PlayView()
        self._cards = CardMaker(brain)
        self._lock = threading.Lock()
        self._reading = threading.Lock()
        self._frame: Optional[tuple[np.ndarray, list[tuple[int, np.ndarray]]]] = None
        self._play_frames: deque = deque(maxlen=60)
        self._last_read = -READ_GAP
        self._seen: tuple[dict, float] = {}, 0.0  # the formation on video, and since when
        self._side_color: dict[str, int] = {}  # which jersey color each side wears
        self._stop = threading.Event()

    # ---- following players ----------------------------------------------
    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        while not self._stop.is_set():
            if self.paused:
                time.sleep(0.1)
                continue
            try:
                if not self.step():
                    self.status = "The video has ended"
                    self._play_frames_done()
                    self.finished = True
                    return
            except Exception as error:
                self.status = f"Can't read the picture ({type(error).__name__}: {error})"
                time.sleep(1)

    def step(self) -> bool:
        picture = self.source.grab()
        if picture is None:
            return False
        frame, now = picture
        began = time.monotonic()
        if frame[::16, ::16].mean() < 3:
            self.status = "The picture is black. The streaming app may block screen capture"
            return True
        tracks = self._tracker.update(frame, self._detector.find(frame, self._tracker.crowd()), now)
        if self._tracker.scene_cut:
            self._play_frames_done()
        event = self._clock.update(self._tracker.speeds(), now, self._tracker.scene_cut)
        play = self._follow_play(frame, now)
        height, width = frame.shape[:2]
        with self._lock:
            self._frame = frame, [(t.id, t.box.copy()) for t in tracks]
            self.shown = Shown(
                began,
                [
                    self._show(t, frame.shape)
                    for t in tracks
                    if t.id not in play.away and now - t.seen_at < 0.35
                ],
                self._clock.phase,
                1000 * (time.monotonic() - began),
                play.passing,
                play.defense.words,
                play.defense.guards,
                {
                    i: [(x / width, y / height) for x, y in outline]
                    for i, outline in play.defense.zones.items()
                },
                call_words(play.call) if play.call and self._clock.phase == "set" else [],
            )
        if self._clock.phase == "live":
            self._play_frames.append(frame)
        if event == "set" and self.auto_read and now - self._last_read >= READ_GAP:
            self._last_read = now
            self.read_formation()
        elif event == "snap":
            self._play_frames.clear()
        elif event == "over":
            self._play_frames_done()
        return True

    def _follow_play(self, frame: np.ndarray, now: float) -> PlayShown:
        before = self.game.prediction if self.game else None
        play = self._play.update(
            frame,
            self._tracker,
            self._clock.phase,
            now,
            before.pass_chance if before else 0.58,
            self._side_color.get("offense"),
            lambda t: self._player(t.team, t.name) if t.name and t.team else None,
            self.brain.routes,
            self._target_share,
            self.game.pending if self.game else None,
            self.game.coverage if self.game and self.game.coverage_source != "assumed" else None,
            before.chances[1] / max(before.chances[0] + before.chances[1], 1e-6) if before else 0.4,
        )
        game, call = self.game, play.call
        if game and game.pending and call:
            if call.seen != self._seen[0]:
                self._seen = call.seen, now
            known, source = game.cues.known(), game.cues.source
            new = {
                name: value
                for name, value in call.seen.items()
                if known.get(name) != value and source.get(name, "video") == "video"
            }
            if new and now - self._seen[1] >= STEADY:
                game.observe(new, None, [], "video")
        return play

    def _target_share(self, player: Player) -> float:
        """Share of the team's throws that go to this player."""
        if not self.game or not self.game.pending:
            return 0.0
        rows = self.brain.usage.get(self.game.pending.offense, {}).get("rec", [])
        total = sum(row[2] for row in rows) or 1
        return next((row[2] / total for row in rows if row[0] == player.name), 0.01)

    def _show(self, t: Track, shape: tuple) -> ShownPlayer:
        size = np.array([shape[1], shape[0]])
        ends, spread, label, card = [], (0.0, 0.0), "", None
        play = self._play.shown
        if play.lines:  # paths measured on the field, so camera moves don't bend them
            ends = [tuple(p / size) for p in play.paths.get(t.id, [])]
        elif t.forecast is not None and t.id not in play.resting:
            ends = [tuple(self._tracker.on_screen(t, p) / size) for p in t.forecast.path]
            reach = self._tracker.on_screen(t, np.full(2, t.forecast.likely[-1])) - t.feet
            spread = tuple(reach / size)
        if t.name and t.team:
            label = t.name.split(" ", 1)[-1]
            player = self._player(t.team, t.name)
            if player:
                card = self._cards.make(t.team, player, self.game, self._moment(t))
            else:
                card = Card(t.name)
        elif t.jersey is not None:
            label = f"#{t.jersey}"
        shown = ShownPlayer(
            t.id,
            tuple(t.box / np.tile(size, 2)),
            tuple((t.velocity + self._tracker.pan_speed) / size),
            self._side_color.get(t.side, t.group),
            label,
            ends,
            spread,
            card,
        )
        line = self._play.shown.lines.get(t.id)
        if line:
            shown.route = [tuple(p / size) for p in line.points]
            shown.route_name = route_word(line.name)
            shown.route_chance = line.chance
            shown.depth = line.depth
            shown.target, shown.chosen = line.target, line.chosen
            if line.room is not None:
                place = "behind the line" if line.deep < 0 else f"{line.deep:.0f} deep"
                shown.why = f"{line.room:.0f} yd open, {place}"
            if line.other is not None:
                shown.other = [tuple(p / size) for p in line.other]
                second = next((r for r in line.routes if r[0] != line.name), ("", 0.0))
                shown.other_name, shown.other_chance = route_word(second[0]), second[1]
        return shown

    def _moment(self, t: Track) -> Moment:
        now = Moment(speed=self._play.speed_of(t.id))
        names = {o.id: o.name or "" for o in self._tracker.tracks}
        now.across = names.get(self._play.opposite(t.id), "")
        line = self._play.shown.lines.get(t.id)
        if line:
            now.route, now.route_chance = route_word(line.name), line.chance
            now.others = [(route_word(n), c) for n, c in line.routes if n not in (line.name, BLOCK)]
            now.target = line.target
            if near := self._play.nearest_opponent(t.id):
                other, now.space = near
                now.nearest = names.get(other, "")
        return now

    def _player(self, team: str, name: str) -> Optional[Player]:
        return next((p for p in self.brain.rosters.get(team, []) if p.name == name), None)

    # ---- reading with Claude --------------------------------------------
    def _can_read(self) -> bool:
        if self.reader is None:
            self.status = "Following players only. Sign in to the Claude API to read plays."
        elif self.reader.dollars >= self.budget:
            self.status = f"Stopped reading at the ${self.budget:.2f} limit"
        else:
            return True
        return False

    def read_formation(self) -> bool:
        """Read the current picture in the background. False if a reading is under way."""
        with self._lock:
            current = self._frame
        if current is None or not self._can_read() or not self._reading.acquire(blocking=False):
            return False
        self.status = "Reading the formation"
        position = self.game.history_mark() if self.game else None

        def work():
            try:
                reading = self.reader.before_snap(numbered_jpeg(*current))
                self.apply_formation(reading, position)
            except ReadingFailed as error:
                self.status = str(error)
            finally:
                self._reading.release()

        threading.Thread(target=work, daemon=True).start()
        return True

    def read_jpeg(self, data: bytes) -> bool:
        """Read one picture sent by the web page."""
        import cv2

        frame = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return False
        if self._detector is None and MODEL_FILE.exists():
            self._detector = PlayerDetector()
        found = self._detector.find(frame) if self._detector else []
        with self._lock:
            self._frame = frame, [(i + 1, row[:4]) for i, row in enumerate(found)]
        return self.read_formation()

    def _play_frames_done(self) -> None:
        """The play is over, so have it read from about five frames."""
        frames = list(self._play_frames)
        self._play_frames.clear()
        game = self.game
        if len(frames) < 5 or not self.auto_read or game is None or game.pending is None:
            return
        if not self._can_read():
            return
        picks = [frames[i] for i in np.linspace(0, len(frames) - 1, 5).round().astype(int)]
        before = game.prediction

        def work():
            with self._reading:
                try:
                    s = before.situation
                    context = f"{s.offense} has the ball against {s.defense}, down {s.down}, {s.distance} to go."
                    self.apply_play(
                        self.reader.after_play([jpeg(f) for f in picks], context), before
                    )
                except ReadingFailed as error:
                    self.status = str(error)

        threading.Thread(target=work, daemon=True).start()

    def apply_formation(self, reading: FormationReading, position=None) -> None:
        if reading.view != "presnap":
            self.status = "That wasn't a view before the snap"
            return
        if not self.from_feed and not self._situation_from(reading):
            self.status = "Couldn't read the teams and the down from the score graphic"
            return
        game = self.game
        with game.lock:
            s = game.pending
            if s is None:
                self.status = "Waiting for the play feed"
                return
            jerseys = {p.box: p for p in reading.players if p.jersey is not None}
            names = self._name_tracks(reading, s)
            pairs, used = [], set()
            for pair in reading.pairs:
                receiver, defender = names.get(pair.receiver_box), names.get(pair.defender_box)
                right = receiver and defender and receiver.group in ("rec", "rb")
                if (
                    right
                    and defender.group in ("db", "lb")
                    and not {receiver.name, defender.name} & used
                ):
                    pairs.append((receiver.name, defender.name))
                    used |= {receiver.name, defender.name}
            coverage = None if reading.coverage == "unclear" else reading.coverage
            cues = reading.cues()
            same = s.same_down(reading.down, reading.distance)
            if self.from_feed and not (same and game.history_mark() == position):
                game.observe({}, None, pairs, "video")
                game.hold(
                    HeldLook(s.offense, reading.down, reading.distance, cues, coverage, time.time())
                )
                self.status = "Formation read, waiting for the play feed to catch up"
            else:
                game.observe(cues, coverage, pairs, "video")
                self.status = f"Formation read, {len(names)} of {len(jerseys)} jerseys matched"
            game.note("Formation on screen", facts_of(cues, coverage, pairs))

    def _situation_from(self, r: FormationReading) -> bool:
        """Video only: the score graphic is the source for the down and score."""
        rosters = self.brain.rosters
        if r.offense not in rosters or r.defense not in rosters or r.offense == r.defense:
            return False
        if r.down not in (1, 2, 3, 4) or not (r.distance or r.goal_to_go):
            return False
        to_goal = r.yards_to_goal if r.yards_to_goal and 1 <= r.yards_to_goal <= 99 else None
        old = self.game.pending if self.game else None
        if to_goal is None:
            to_goal = old.yards_to_goal if old and old.offense == r.offense else 60
        distance = to_goal if r.goal_to_go else min(r.distance, to_goal)
        s = Situation(
            offense=r.offense,
            defense=r.defense,
            down=r.down,
            distance=distance,
            yards_to_goal=to_goal,
            quarter=r.quarter if r.quarter and 1 <= r.quarter <= 6 else (old.quarter if old else 1),
            clock=r.clock if r.clock and ":" in r.clock else (old.clock if old else "15:00"),
            offense_score=r.offense_score or 0,
            defense_score=r.defense_score or 0,
        )
        if self.game is None or set(self.game.teams) != {s.offense, s.defense}:
            # The graphic doesn't say who is at home, and it matters little to the models.
            self.game = Game(self.brain, Setting(home=s.defense, away=s.offense))
        self.game.set_pending(s, new_play=s != old)
        return True

    def _name_tracks(self, reading: FormationReading, s: Situation) -> dict[int, Player]:
        """Match jerseys to the roster. A number nobody wears is dropped, not guessed."""
        live = {t.id: t for t in self._tracker.tracks}
        names: dict[int, Player] = {}
        taken: set[tuple[str, str]] = set()
        for seen in reading.players:
            attacking = seen.side == "offense"
            team = s.offense if attacking else s.defense
            fits = [
                p
                for p in self.brain.rosters.get(team, [])
                if p.number == seen.jersey and (p.group in OFFENSE) == attacking
            ]
            track = live.get(seen.box)
            if track:
                track.side, track.jersey, track.team = seen.side, seen.jersey, team
                track.name = None
            if not fits or (team, fits[0].name) in taken:
                continue
            player = max(fits, key=lambda p: p.usage)
            names[seen.box] = player
            taken.add((team, player.name))
            if track:
                track.name = player.name
        votes = [t.group * 2 - 1 for t in live.values() if t.side == "offense" and t.group >= 0]
        votes += [1 - t.group * 2 for t in live.values() if t.side == "defense" and t.group >= 0]
        if sum(votes):
            offense = int(sum(votes) > 0)
            self._side_color = {"offense": offense, "defense": 1 - offense}
        return names

    def apply_play(self, reading: PlayReading, before) -> None:
        detail = f", {reading.concept}" if reading.concept else ""
        call = reading.call if reading.call != "unclear" else "Call unclear"
        self.last_play = f"{call}{detail}. {reading.summary}"
        self.status = "Play read"
        if self.from_feed or reading.call == "unclear":
            return
        self.game.record(
            PlayRecord(
                prediction=before,
                kind=reading.call,
                text=reading.summary,
                points=self._points(reading, before.situation),
            )
        )

    def _points(self, r: PlayReading, s: Situation) -> float:
        """Rough expected points added, from what the video showed."""
        half = s.half_seconds
        start = self.brain.expected_points(s.down, s.distance, s.yards_to_goal, half)
        if r.result == "touchdown":
            return 6.95 - start
        lost = r.result in ("intercepted", "fumble_lost")
        if r.call in CALLS[5:] or (r.yards is None and r.result != "incomplete" and not lost):
            return 0.0
        spot = min(99, max(1, s.yards_to_goal - (r.yards or 0)))
        if lost or (s.down == 4 and (r.yards or 0) < s.distance):
            return -self.brain.expected_points(1, min(10, 100 - spot), 100 - spot, half) - start
        if (r.yards or 0) >= s.distance:
            return self.brain.expected_points(1, min(10, spot), spot, half) - start
        left = s.distance - (r.yards or 0)
        return self.brain.expected_points(s.down + 1, left, spot, half) - start


def jpeg(frame: np.ndarray, width: int = 1280) -> bytes:
    import cv2

    if frame.shape[1] > width:
        frame = cv2.resize(frame, (width, round(frame.shape[0] * width / frame.shape[1])))
    return cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()


def numbered_jpeg(frame: np.ndarray, boxes: list[tuple[int, np.ndarray]]) -> bytes:
    """The frame with a thin numbered box on every tracked person, big enough to read."""
    import cv2

    width = 1920
    scale = width / frame.shape[1]
    big = cv2.resize(frame, (width, round(frame.shape[0] * scale)), interpolation=cv2.INTER_CUBIC)
    for number, box in boxes:
        x1, y1, x2, y2 = (box * scale).astype(int)
        cv2.rectangle(big, (x1, y1), (x2, y2), (0, 255, 255), 1)
        cv2.putText(big, str(number), (x1, max(12, y1 - 4)), 0, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(big, str(number), (x1, max(12, y1 - 4)), 0, 0.55, (0, 255, 255), 1, cv2.LINE_AA)
    return jpeg(big, width)
