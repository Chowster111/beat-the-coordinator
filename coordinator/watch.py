"""Watches a picture source: follows players, spots snaps, and keeps the Game up to date."""

from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .brain import Brain
from .detect import MODEL_FILE, PlayerDetector
from .game import Game, HeldLook, Setting, facts_of
from .models import CALLS, Player, PlayRecord, Situation
from .playview import PlayShown, PlayView
from .routes import BLOCK
from .screen import PictureSource, PlayClock
from .track import PlayerTracker, Track
from .vision import FormationReading, FrameReader, PlayReading, ReadingFailed

OFFENSE = ("qb", "rb", "rec", "ol")
READ_GAP = 6.0  # seconds between automatic readings


@dataclass
class ShownPlayer:
    """What the overlay draws for one player. Positions are fractions of the picture."""

    id: int
    box: tuple[float, float, float, float]
    velocity: tuple[float, float]  # a second
    group: int
    label: str
    ends: list[tuple[float, float]]  # likely place in 0.5, 1 and 1.5 seconds
    spread: tuple[float, float]  # radii holding the player half the time, 1.5 seconds on
    card: list[str] = field(default_factory=list)
    route: list[tuple[float, float]] = field(default_factory=list)  # likely path from here
    other_route: list[tuple[float, float]] = field(default_factory=list)
    route_name: str = ""
    target: Optional[float] = None  # chance of getting the ball
    chosen: bool = False


@dataclass
class Shown:
    at: float = 0.0
    players: list[ShownPlayer] = field(default_factory=list)
    phase: str = "waiting"
    frame_ms: float = 0.0
    passing: Optional[float] = None  # chance of a pass, updated through the play
    ball: list[tuple[float, float, bool]] = field(default_factory=list)  # x, y, really seen


def player_card(brain: Brain, team: str, player: Player) -> list[str]:
    """The stats shown when a name is expanded."""
    lines = [
        f"{player.name}, {player.position}, {team} #{player.number}",
        f"On the field for {player.usage:.0%} of recent snaps",
    ]
    usage = brain.usage.get(team, {})
    for kind, share, good in (("rec", "targets", "caught"), ("run", "carries", "successful")):
        rows = usage.get(kind, [])
        total = sum(row[2] for row in rows if row[5]) or 1
        for row in rows:
            if row[0] == player.name:
                lines.append(
                    f"{row[2] / total:.0%} of team {share}, {row[4]}% {good}, "
                    f"{row[3]:+.2f} points each"
                )
    if player.group == "qb" and player.name in brain.quarterbacks:
        lines.append(f"{brain.quarterbacks[player.name]:+.2f} expected points per dropback")
    if player.routes:
        best = sorted(zip(player.routes, brain.routes), reverse=True)[:3]
        lines.append("Runs most: " + ", ".join(f"{n.lower()} {p:.0%}" for p, n in best))
    if player.coverage and player.coverage.get("n"):
        c = player.coverage
        lines.append(f"Allows {c['a']} yards per target ({c['n']} targets)")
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
        self._lock = threading.Lock()
        self._reading = threading.Lock()
        self._frame: Optional[tuple[np.ndarray, list[tuple[int, np.ndarray]]]] = None
        self._play_frames: deque = deque(maxlen=60)
        self._last_read = -READ_GAP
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
                [(x / width, y / height, seen) for x, y, seen in play.ball],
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
        return self._play.update(
            frame,
            self._tracker,
            self._clock.phase,
            now,
            before.pass_chance if before else 0.58,
            self._side_color.get("offense"),
            lambda t: self._player(t.team, t.name) if t.name and t.team else None,
            self.brain.routes,
            self._target_share,
        )

    def _target_share(self, player: Player) -> float:
        """Share of the team's throws that go to this player."""
        if not self.game or not self.game.pending:
            return 0.0
        rows = self.brain.usage.get(self.game.pending.offense, {}).get("rec", [])
        total = sum(row[2] for row in rows) or 1
        return next((row[2] / total for row in rows if row[0] == player.name), 0.01)

    def _show(self, t: Track, shape: tuple) -> ShownPlayer:
        size = np.array([shape[1], shape[0]])
        ends, spread, label, card = [], (0.0, 0.0), "", []
        if t.forecast is not None and t.id not in self._play.shown.resting:
            ends = [tuple(self._tracker.on_screen(t, p) / size) for p in t.forecast.path]
            reach = self._tracker.on_screen(t, np.full(2, t.forecast.likely[-1])) - t.feet
            spread = tuple(reach / size)
        if t.name and t.team:
            label = t.name.split(" ", 1)[-1]
            player = self._player(t.team, t.name)
            card = player_card(self.brain, t.team, player) if player else [t.name]
        elif t.jersey is not None:
            label = f"#{t.jersey}"
        if card and t.forecast is not None:
            card = card + [f"Moving {t.forecast.speed * 2.045:.0f} mph (estimate)"]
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
            if line.other is not None:
                shown.other_route = [tuple(p / size) for p in line.other]
            shown.route_name = "" if line.name == BLOCK else line.name.split("/")[0].lower()
            shown.target, shown.chosen = line.target, line.chosen
        return shown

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
