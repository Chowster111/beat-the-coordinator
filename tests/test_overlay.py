"""The overlay end to end on a virtual screen: a video window, boxes over it, a stand-in
for the Claude API, names on the boxes, and an expanded card.

Run with: xvfb-run -s "-screen 0 1700x760x24" python tests/test_overlay.py
"""

import json
import os
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, ".")
truth = json.load(open("data/f_tv.json"))
OFFENSE, DEFENSE = "DET", "NYG"
requests, current = [], {}


class StandIn(BaseHTTPRequestHandler):
    """Answers like the Claude API, from the known positions."""

    def log_message(self, *args):
        pass

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        images = [c for c in body["messages"][0]["content"] if c["type"] == "image"]
        requests.append((len(images), body["model"]))
        reply = formation() if len(images) == 1 else PLAY
        message = dict(
            id="msg_1", type="message", role="assistant", model=body["model"],
            stop_reason="end_turn", stop_sequence=None,
            content=[dict(type="text", text=json.dumps(reply))],
            usage=dict(input_tokens=3000, output_tokens=700),
        )  # fmt: skip
        data = json.dumps(message).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


PLAY = dict(
    call="Dropback pass", concept="mesh", coverage="man", result="complete", yards=9,
    summary="Short crossing pass, tackled right away.",
)  # fmt: skip


def formation() -> dict:
    watcher = current["watcher"]
    frame, boxes = watcher._frame
    scale, players = frame.shape[1] / 1280, []
    for number, box in boxes:
        x, y = (box[0] + box[2]) / 2 / scale, box[3] / scale
        near = min(truth[8], key=lambda w: abs(w["feet"][0] - x) + abs(w["feet"][1] - y))
        side = "offense" if near["o"] else "defense"
        players.append(dict(box=number, side=side, jersey=near["j"]))
    return dict(
        view="presnap", offense=OFFENSE, defense=DEFENSE, offense_score=7, defense_score=3,
        quarter=2, clock="8:41", down=2, distance=6, goal_to_go=False, yards_to_goal=44,
        quarterback="shotgun", backs=1, box=6, players=players, pairs=[], coverage="unclear",
    )  # fmt: skip


api = HTTPServer(("127.0.0.1", 0), StandIn)
threading.Thread(target=api.serve_forever, daemon=True).start()
os.environ["ANTHROPIC_BASE_URL"] = f"http://127.0.0.1:{api.server_port}"
os.environ["ANTHROPIC_API_KEY"] = "test"
os.environ["NO_PROXY"] = "127.0.0.1"

from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtGui import QCursor  # noqa: E402

from coordinator.brain import Brain  # noqa: E402
from coordinator.overlay import Overlay  # noqa: E402
from coordinator.screen import FileSource, Region  # noqa: E402
from coordinator.vision import FrameReader  # noqa: E402
from coordinator.watch import Watcher  # noqa: E402

brain, log = Brain(), []


def make_watcher(region, ratio):
    current["watcher"] = Watcher(brain, FileSource("data/f_tv.mp4", speed=0.6), FrameReader())
    return current["watcher"]


overlay = Overlay(make_watcher, "http://localhost:8765")
overlay.panel.move(1300, 10)


def snap(name):
    layer = overlay.layer.grab()
    layer.save(f"data/overlay_{name}.png")
    overlay.panel.grab().save(f"data/panel_{name}.png")
    log.append((name, current["watcher"]._tracker._time))


def check():
    w = current["watcher"]
    named = [p for p in w.shown.players if p.card]
    if len(named) >= 5 and not log:
        QCursor.setPos(5, 5)
        overlay.layer.pinned = named[2].id
        snap("named")
    if w.shown.phase == "live" and len(log) == 1 and w._clock._snapped + 1.2 < w._tracker._time:
        snap("live")
    if w.finished or time.time() - began > 45:
        time.sleep(1)
        overlay._refresh()
        snap("end")
        overlay.quit()


timer = QTimer()
timer.timeout.connect(check)
timer.start(100)
began = time.time()
QTimer.singleShot(0, lambda: overlay.use(Region(0, 0, 1280, 620)))
overlay.app.exec()
w = current["watcher"]
print(log, requests, w.status, w.last_play, round(w.reader.dollars, 3))
print([p.card for p in w.shown.players if p.card][:3])
assert [name for name, _ in log] == ["named", "live", "end"]
assert (
    [images for images, _ in requests] == [1, 5]
    and "mesh" in w.last_play
    and w.game.pending.offense == "DET"
)
print("overlay: boxes, names, an expanded card and the play reading all appeared")
