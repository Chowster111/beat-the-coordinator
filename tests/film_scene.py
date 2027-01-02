"""Films one simulated play from the 3D view, with every player's true position, for the
tracking and overlay tests.

    python tests/film_scene.py tv 8 f_tv
    python tests/film_scene.py back 20 f_back

With a real play instead, the players move as they did in Chiefs at Patriots, September 7,
2017. The number is the play's id in the tracking data. Needs training/download.py.

    python tests/film_scene.py back 870 r_back real
"""

import functools
import http.server
import json
import sys
import threading

import cv2
import numpy as np
from playwright.sync_api import sync_playwright

FPS, BEFORE_SNAP, FRAMES = 12, 30, 87
WIDTH, HEIGHT = 1280, 620
MIDDLE = 26.6  # yards from the sideline to where the scene puts the ball
START = """([view, index]) => {
  const game = getGame(), play = game.plays[index], call = play.sim[4] ? 4 : 3;
  const results = play.sim[call].s;
  let i = 0;  // the first completed pass of 8 yards or more
  while (results[i + 3] != 0 || results[i] < 8) i += 4;
  window.requestAnimationFrame = () => 0;
  const spot = { y: play.y, yd: play.yd, home: game.home || "DET", man: true, guard: {} };
  Field.setup(game.L, play.o, play.d, spot);
  Field.plain(true);
  Field.view(view);
  Field.show(0);
  Field.run(call, results.slice(i, i + 4), {}, game.routes, () => {});
}"""
FILL = "#fld{position:fixed;left:0;top:0;width:1280px!important;z-index:9;border-radius:0}"


# Lets a real play's paths, [seconds, downfield, across], replace the simulator's.
ACT_OUT = """  window.actOut = (paths, thrown, flight, target) => {
    P.forEach((p, i) => (p.path = paths[i]));
    ball = { path: thrown, fly: flight };
    S = { who: P[target], loose: false, end: 99, fall: false, dead: false };
    dirty = true;
  };
  const flat = (t) => {"""


def real_play(number: int, lined_up: list[dict]) -> list:
    """Paths for the scene's 22 players from the tracking data, each taking the nearest role."""
    sys.path[:0] = [".", "training"]
    from scipy.optimize import linear_sum_assignment

    from tracked_plays import plays

    p = next(p for p in plays if p["id"] == number)
    last = p["throw"] + 30 if p["throw"] else p["snap"] + 57
    span = range(p["snap"], min(len(p["off"]), last))
    paths, roles, got = [None] * 22, p["roles"], p["target"]
    if not p["throw"]:  # a run: whoever is with the ball two and a half seconds in
        k = span[25]
        got = int(np.linalg.norm(p["off"][k] - p["ball"][k], axis=1).argmin())
    for side, people in ((1, p["off"]), (0, p["dfn"])):
        actors = [i for i, w in enumerate(lined_up) if w["o"] == side]
        spots = np.array([lined_up[i]["yards"] for i in actors])
        cost = np.linalg.norm(spots[:, None] - people[p["snap"]][None], axis=2)
        if side:
            kinds = np.array([lined_up[i]["k"] for i in actors])
            for r in range(11):
                kind = "ol" if r in roles.line else "qb" if r == roles.quarterback else "other"
                same = np.where(np.isin(kinds, ("ol", "qb")), kinds, "other") == kind
                cost[:, r] += np.where(same, 0, 99)
        for a, r in zip(*linear_sum_assignment(cost)):
            paths[actors[a]] = [
                [(k - p["snap"]) / 10, *(people[k, r] + [0, MIDDLE]).tolist()] for k in span
            ]
            if side and r == got:
                target = actors[a]
    ball = [[(k - p["snap"]) / 10, *(p["ball"][k] + [0, MIDDLE]).tolist()] for k in span]
    flight = [(p[k] - p["snap"]) / 10 for k in ("throw", "arrives")] if p["throw"] else [99, 100]
    return [paths, ball, flight, target]


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main(view: str, play: int, name: str, real: str = "") -> None:
    folder = functools.partial(Quiet, directory="coordinator/web")
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), folder)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_port}"
    script = open("coordinator/web/replay.js").read()
    assert "Field.mount" in script
    script = script.replace("Field.mount", "window.getGame = () => G;\nField.mount", 1)
    film = cv2.VideoWriter(
        f"data/{name}.mp4", cv2.VideoWriter_fourcc(*"mp4v"), FPS, (WIDTH, HEIGHT)
    )
    truth, balls = [], []
    with sync_playwright() as play_wright:
        browser = play_wright.chromium.launch(
            executable_path="/usr/bin/google-chrome",
            args=["--no-sandbox", "--use-angle=swiftshader", "--enable-unsafe-swiftshader"],
        )
        page = browser.new_page(viewport=dict(width=WIDTH, height=HEIGHT))
        page.route("**/fonts.g*/**", lambda route: route.abort())
        act = open("coordinator/web/field.js").read()
        assert act.count("  const flat = (t) => {") == 1
        act = act.replace("  const flat = (t) => {", ACT_OUT)
        page.route("**/field.js", lambda r: r.fulfill(body=act, content_type="text/javascript"))
        page.route("**/replay.js", lambda r: r.fulfill(body=script, content_type="text/javascript"))
        page.goto(base + "/replay.html")
        page.add_style_tag(content=FILL)
        page.wait_for_function("window.getGame && getGame() && getGame().plays")
        page.wait_for_timeout(500)
        page.evaluate(START, [view, 8 if real else play])
        if real:
            page.evaluate("Field.show(0)")
            page.evaluate(
                "play => actOut(...play)", real_play(play, page.evaluate("Field.where().players"))
            )
        for frame in range(FRAMES):
            seconds = max(0, (frame - BEFORE_SNAP) / FPS)
            seen = page.evaluate("t => { Field.show(t); return Field.where(); }", seconds)
            truth.append(seen["players"])
            balls.append(dict(spot=seen["ball"], thrown=seen["thrown"], to=seen["to"], at=seconds))
            area = dict(x=0, y=0, width=WIDTH, height=HEIGHT)
            shot = page.screenshot(type="jpeg", quality=90, clip=area)
            film.write(cv2.imdecode(np.frombuffer(shot, np.uint8), cv2.IMREAD_COLOR))
        browser.close()
    film.release()
    json.dump(truth, open(f"data/{name}.json", "w"))
    json.dump(balls, open(f"data/{name}_ball.json", "w"))
    print(f"filmed {FRAMES} frames to data/{name}.mp4")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), *sys.argv[3:])
