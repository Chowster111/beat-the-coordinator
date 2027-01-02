"""The local web page with the 3D view. Only this computer can reach it."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Callable, Optional

from .listen import SpeechListener, speech_ready

WEB = Path(__file__).parent / "web"
PAGES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/field.js": ("field.js", "text/javascript"),
    "/players.js": ("players.js", "text/javascript"),
    "/live.js": ("live.js", "text/javascript"),
    "/live.css": ("live.css", "text/css"),
    "/three.min.js": ("three.min.js", "text/javascript"),
}
MAX_BODY = 4_000_000


class App:
    """What the page's buttons do. get_game is called each time, since a video can switch games."""

    def __init__(self, get_game: Callable, on_frame: Optional[Callable[[bytes], bool]] = None):
        self.get_game = get_game
        self.on_frame = on_frame
        self.delay = 0.0  # seconds to hold the play feed back
        self.replay = False
        self.ear = ""
        self._listener: Optional[SpeechListener] = None
        self._loading = threading.Lock()

    def state(self) -> Optional[dict]:
        game = self.get_game()
        if game is None:
            return None
        view = game.view()
        view.update(delay=self.delay, speech=speech_ready(), replay=self.replay)
        view["ear"] = self.ear or view["ear"]
        return view

    def add_sound(self, samples: bytes) -> None:
        if not speech_ready():
            self.ear = 'Run "python -m coordinator get-speech" once to turn on listening'
            return
        if self._listener is None:
            if not self._loading.acquire(blocking=False):
                return  # still loading the model
            self.ear = "Loading the speech model"
            try:
                self._listener = SpeechListener(self._heard)
            except ImportError:
                self.ear = 'Run "pip install sherpa-onnx" to turn on listening'
                return
            finally:
                self._loading.release()
        self._listener.add(samples)
        self.ear = self._listener.error or "Listening"

    def _heard(self, text: str) -> None:
        if game := self.get_game():
            game.say(text)

    def act(self, path: str, body: dict):
        """Returns the reply, or None if there is no such action."""
        game = self.get_game()
        if game is None:
            return {}
        if path == "/say":
            return game.say(str(body["text"])[:2000], "typed")
        if path == "/cue":
            known = {k: v for k, v in body.items() if k in game.brain.cue_names}
            game.observe(
                {k: None if v is None else float(v) for k, v in known.items()}, None, [], "you"
            )
        elif path == "/cov":
            game.set_coverage(body.get("v") if body.get("v") in ("man", "zone") else None)
        elif path == "/guard":
            game.observe({}, None, [(str(body["r"]), str(body["d"]))], "you")
        elif path == "/player":
            game.mark_player(str(body["team"]), str(body["name"]), bool(body.get("out")))
        elif path == "/delay":
            self.delay = max(0.0, min(120.0, float(body["s"])))
        else:
            return None
        return {}


def handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _send(self, body: bytes, kind: str = "application/json") -> None:
            self.send_response(200)
            self.send_header("Content-Type", kind)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _is_local(self) -> bool:
            """Stops other websites from reaching the app through a borrowed host name."""
            return self.headers.get("Host", "").split(":")[0] in ("localhost", "127.0.0.1")

        def do_GET(self):
            if not self._is_local():
                return self.send_error(403)
            if self.path == "/state":
                state = app.state()
                return self._send(json.dumps(state or {"waiting": True}).encode())
            if self.path not in PAGES:
                return self.send_error(404)
            name, kind = PAGES[self.path]
            self._send((WEB / name).read_bytes(), kind)

        def do_POST(self):
            # Other websites can't send these two content types here without permission.
            kind = self.headers.get("Content-Type", "")
            length = int(self.headers.get("Content-Length") or 0)
            if not self._is_local():
                return self.send_error(403)
            if kind not in ("application/json", "application/octet-stream"):
                return self.send_error(415)
            if not 0 <= length <= MAX_BODY:
                return self.send_error(413)
            body = self.rfile.read(length)
            if self.path == "/audio":
                app.add_sound(body)
                return self._send(b"{}")
            if self.path == "/frame":
                if body[:2] != b"\xff\xd8" or app.on_frame is None:
                    return self.send_error(415)
                return self._send(json.dumps({"ok": app.on_frame(body)}).encode())
            try:
                reply = app.act(self.path, json.loads(body))
            except (ValueError, KeyError, TypeError, AttributeError):
                return self.send_error(400)
            if reply is None:
                return self.send_error(404)
            self._send(json.dumps(reply).encode())

    return Handler


def serve(app: App, port: int) -> ThreadingHTTPServer:
    """Start serving on a background thread."""
    server = ThreadingHTTPServer(("127.0.0.1", port), handler(app))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server
