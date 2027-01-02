"""Beat the coordinator.

python -m coordinator games           list games from yesterday to tomorrow
python -m coordinator live BAL        follow a team's game with the play feed
python -m coordinator replay 401873155   replay a finished game
python -m coordinator watch           float over any video on your screen
python -m coordinator watch BAL       the same, with the play feed for a live game
python -m coordinator get-speech      download the speech model (about 480 MB)
"""

from __future__ import annotations

import argparse
import threading
import time
from datetime import datetime
from typing import Optional

from . import feed
from .brain import Brain
from .server import App, serve
from .watch import Watcher


def make_reader(choice: str):
    """A Claude reader. None when the anthropic package or a sign-in is missing. The rest still works."""
    try:
        from .vision import FrameReader

        return FrameReader(choice)
    except ImportError as error:
        print(f"Reading plays is off: {error}")
        return None


class FeedLoop:
    """Polls ESPN and applies it, held back by app.delay to match a stream that runs behind."""

    def __init__(self, brain: Brain, game_id: str, app: App, replay: bool, speed: float):
        self._path, self._app, self._replay, self._speed = (
            "summary?event=" + game_id,
            app,
            replay,
            speed,
        )
        self._data = feed.fetch(self._path)
        self.feed = feed.EspnFeed(brain, self._data, replay)
        self._waiting: list[tuple[float, dict]] = []

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        shown, status = 0, self.feed.game.status
        while True:
            try:
                if self._replay:
                    shown += 1
                    self.feed.update(self._data, shown)
                else:
                    self._waiting.append((time.time(), feed.fetch(self._path)))
                    self._apply_due()
                status["err"], status["at"] = "", datetime.now().strftime("%H:%M:%S")
            except Exception as error:  # a bad download shouldn't end the game
                status["err"] = f"Feed problem: {type(error).__name__}: {error}"
            time.sleep(self._speed if self._replay else 5)

    def _apply_due(self) -> None:
        due = [item for item in self._waiting if item[0] <= time.time() - self._app.delay]
        if due:
            self._waiting = [item for item in self._waiting if item[0] > due[-1][0]]
            self.feed.read_injuries(due[-1][1])
            self.feed.update(due[-1][1])


def follow(args) -> Optional[tuple[Brain, App, FeedLoop]]:
    game_id = args.id if args.command == "replay" else feed.find_game(args.team)
    if not game_id:
        print(f"No game found for {args.team} between yesterday and tomorrow.")
        return None
    brain = Brain()
    app = App(lambda: loop.feed.game)
    loop = FeedLoop(brain, game_id, app, args.command == "replay", getattr(args, "speed", 6))
    app.replay = args.command == "replay"
    loop.start()
    return brain, app, loop


def run_page(args) -> None:
    started = follow(args)
    if not started:
        return
    brain, app, loop = started
    game = loop.feed.game
    if args.reader == "local":
        print("Pictures sent from the page need --reader claude or --reader haiku.")
    reader = None if args.reader == "local" else make_reader(args.reader)
    watcher = Watcher(brain, reader=reader, game=game, budget=args.budget)

    def on_frame(data: bytes) -> bool:
        reading = watcher.read_jpeg(data)
        game.status["eye"] = watcher.status
        return reading

    app.on_frame = on_frame
    serve(app, args.port)
    print(f"{game.setting.away} at {game.setting.home}: open http://localhost:{args.port}")
    while True:
        game.status["eye"] = watcher.status if watcher.reader and watcher.reader.dollars else ""
        game.status["cost"] = round(watcher.reader.dollars, 2) if watcher.reader else 0
        time.sleep(0.5)


def run_overlay(args) -> None:
    from .detect import download_detector
    from .listen import speech_ready
    from .local import FreeWatcher
    from .overlay import Overlay
    from .screen import ScreenSource, SystemSound

    download_detector()
    current: dict[str, Watcher] = {}
    game = None
    if args.team:
        started = follow(args)
        if not started:
            return
        brain, app, loop = started
        game = loop.feed.game
    else:
        brain = Brain()
        app = App(lambda: current["watcher"].game if current else None)
    reader = None if args.reader == "local" else make_reader(args.reader)

    def make_watcher(region, pixel_ratio) -> Watcher:
        old = current.get("watcher")
        source = ScreenSource(region, pixel_ratio)
        if args.reader == "local":
            current["watcher"] = FreeWatcher(brain, source, game)
        else:
            current["watcher"] = Watcher(brain, source, reader, game, args.budget)
        if old and not game:
            current["watcher"].game = old.game  # keep the history when the area is moved
        return current["watcher"]

    sound = SystemSound(app.add_sound) if speech_ready() and not args.mute else None
    serve(app, args.port)
    Overlay(
        make_watcher,
        f"http://localhost:{args.port}",
        args.show_in_recordings,
        lambda: sound.problem if sound else "",
    ).run()


def run_film(args) -> None:
    from .detect import download_detector
    from .film import draw_over

    download_detector()
    draw_over(Brain(), args.video, args.out, args.offense, args.defense, args.every, args.open)


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m coordinator",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("games")
    commands.add_parser("get-speech")
    live = commands.add_parser("live")
    live.add_argument("team")
    replay = commands.add_parser("replay")
    replay.add_argument("id")
    replay.add_argument("--speed", type=float, default=6, help="seconds per play")
    watch = commands.add_parser("watch")
    watch.add_argument("team", nargs="?")
    watch.add_argument("--mute", action="store_true", help="don't listen to the sound")
    watch.add_argument(
        "--show-in-recordings",
        action="store_true",
        help="let screen recordings and shares capture the overlay",
    )
    film = commands.add_parser("film", help="draw routes, targets and names onto a video file")
    film.add_argument("video")
    film.add_argument("out", help="the new .mp4")
    film.add_argument("--offense", help="team code, when the clip has no score graphic")
    film.add_argument("--defense")
    film.add_argument("--every", type=int, default=1, help="use every 2nd, 3rd... frame")
    film.add_argument("--open", metavar="NAME", help="show this player's whole card")
    for command in (live, replay, watch):
        command.add_argument("--port", type=int, default=8765)
        command.add_argument(
            "--reader",
            choices=("local", "haiku", "claude"),
            default="local",
            help="local is free. The other two use the Claude API and are billed",
        )
        command.add_argument(
            "--budget", type=float, default=2.0, help="most to spend on Claude, in dollars"
        )
    args = parser.parse_args()

    if args.command == "games":
        for event in feed.list_games():
            print(
                event["shortName"],
                event["date"],
                event["status"]["type"]["description"],
                event["id"],
            )
    elif args.command == "get-speech":
        from .listen import download_speech_model

        download_speech_model()
    elif args.command == "watch":
        run_overlay(args)
    else:
        run_page(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
