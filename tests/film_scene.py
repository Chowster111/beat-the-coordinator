"""Films one simulated play from the 3D view, with every player's true position, for the
tracking and overlay tests.

    python tests/film_scene.py tv 8 f_tv
    python tests/film_scene.py back 20 f_back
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
START = """([view, index]) => {
  const game = getGame(), play = game.plays[index], call = play.sim[4] ? 4 : 3;
  const results = play.sim[call].s;
  let i = 0;  // the first completed pass of 8 yards or more
  while (results[i + 3] != 0 || results[i] < 8) i += 4;
  window.requestAnimationFrame = () => 0;
  const spot = { y: play.y, yd: play.yd, home: "DET", man: true, guard: {} };
  Field.setup(game.L, play.o, play.d, spot);
  Field.plain(true);
  Field.view(view);
  Field.show(0);
  Field.run(call, results.slice(i, i + 4), {}, game.routes, () => {});
}"""
FILL = "#fld{position:fixed;left:0;top:0;width:1280px!important;z-index:9;border-radius:0}"


class Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):
        pass


def main(view: str, play: int, name: str) -> None:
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
        page.route("**/replay.js", lambda r: r.fulfill(body=script, content_type="text/javascript"))
        page.goto(base + "/replay.html")
        page.add_style_tag(content=FILL)
        page.wait_for_function("window.getGame && getGame() && getGame().plays")
        page.wait_for_timeout(500)
        page.evaluate(START, [view, play])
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
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
