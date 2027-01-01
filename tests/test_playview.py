"""Routes, target and ball on filmed simulator plays, where the truth is known.

    python tests/film_scene.py tv 8 g_tv
    python tests/test_playview.py g_tv [every]

every=2 uses half the frames, about what a laptop manages. Rendered video, not real football.
"""

import json
import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from coordinator import playview, track  # noqa: E402
from coordinator.detect import PlayerDetector  # noqa: E402
from coordinator.playview import PlayView  # noqa: E402
from coordinator.routes import BLOCK, RouteBook, read_route  # noqa: E402
from coordinator.screen import PlayClock  # noqa: E402
from coordinator.track import PlayerTracker  # noqa: E402

# The simulator draws its players about a fifth taller than real ones.
playview.PLAYER_YARDS = track.PLAYER_YARDS = 2.45

SNAP = 30  # frames, from film_scene.py
name, every = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2
film = cv2.VideoCapture(f"data/{name}.mp4")
truth, balls = json.load(open(f"data/{name}.json")), json.load(open(f"data/{name}_ball.json"))
fps = film.get(cv2.CAP_PROP_FPS)
detector, tracker, clock, view = PlayerDetector(), PlayerTracker(), PlayClock(), PlayView()
ahead, scale, ball_miss, log, told = [], [], [], [], {}
jumps, renamed, last_line = [], 0, {}  # how steady the lines are


def pace(f, n):
    """True speed just now, for comparison with a straight line."""
    now, before = (next(w for w in truth[k] if w["n"] == n)["yards"] for k in (f, f - 3))
    return (np.array(now) - before) / 3 * fps


def nearest(feet, people):
    return min(people, key=lambda w: np.hypot(*(np.array(w["feet"]) - feet)))


for f in range(len(truth)):
    ok, frame = film.read()
    if f % every:
        continue
    now = f / fps
    live = tracker.update(frame, detector.find(frame, tracker.crowd()), now)
    clock.update(tracker.speeds(), now, tracker.scene_cut)
    shown = view.update(frame, tracker, clock.phase, now)
    for i, line in shown.lines.items():
        box = next(t for t in live if t.id == i)
        if now - box.seen_at > 0.35:
            continue  # hidden, so the overlay leaves it out
        feet = box.feet
        who = nearest(feet, truth[f])
        if balls[f]["at"] < balls[f]["thrown"][0] + 0.1:
            told[who["n"]] = line.name
        spots = view._ground.to_field(view._camera.fixed(line.points))
        if len(spots) > 10:
            # Where the line says the player will be, one second from the same moment.
            old = last_line.get(who["n"])
            if old and f - old[0] == every:
                gone = every / fps
                then = [np.interp(1.0, np.arange(len(old[1])) / 10, old[1][:, k]) for k in (0, 1)]
                same = [
                    np.interp(1.0 - gone, np.arange(len(spots)) / 10, spots[:, k]) for k in (0, 1)
                ]
                jumps.append(np.hypot(*(np.array(then) - same)) / gone)
                renamed += old[2] != line.name
            last_line[who["n"]] = f, spots, line.name
        for tenths in (5, 10, 15):
            g = f + round(tenths / 10 * fps)
            if (
                not shown.seconds
                or shown.seconds < 0.4
                or g >= len(truth)
                or balls[g]["at"] > balls[g]["thrown"][1]
            ):
                continue
            later = next(w for w in truth[g] if w["n"] == who["n"])
            # The camera moves in the film, so compare on the field.
            start = np.array(who["yards"])
            real = np.array(later["yards"]) - start
            spot = view._ground.to_field(view._camera.fixed(line.points[[0, tenths]]))
            way = spot[1] - spot[0]
            ahead.append(
                (
                    tenths / 10,
                    min(np.hypot(*(way * [1, s] - real)) for s in (1, -1)),
                    np.hypot(*real),
                    np.hypot(*(pace(f, who["n"]) * tenths / 10 - real)),
                )
            )
    if f <= SNAP and view._ground is not None:  # where players really stand, through our camera
        feet = view._camera.fixed([w["feet"] for w in truth[f]])
        real = [w["yards"][0] for w in truth[f]]
        stretch = np.polyfit(real, view._ground.to_field(feet)[:, 0], 1)[0]
    if view._ground is not None:
        for t in live:
            who = nearest(t.feet, truth[f])
            spot = view._ground.to_field(view._camera.fixed(t.feet))[0]
            scale.append((*spot, *who["yards"], f))
    ball = balls[f]
    if shown.ball and shown.ball[-1][2]:
        ball_miss.append(
            (f, round(float(np.hypot(*(np.array(shown.ball[-1][:2]) - ball["spot"]))), 1))
        )
    if shown.lines:
        i, line = next(((i, x) for i, x in shown.lines.items() if x.chosen), (None, None))
        if line:
            who = nearest(next(t.feet for t in live if t.id == i), truth[f])["n"]
            log.append(
                (
                    f,
                    round(shown.seconds or -1, 1),
                    ball["at"].__round__(1),
                    round(shown.passing, 2),
                    who,
                    line.name,
                    round(line.target, 2),
                    shown.ball[-1][2] if shown.ball else None,
                )
            )
        name_of = ball["to"]

# Route names when the ball is thrown, against what the true path to then looks like.
over = SNAP + round((balls[-1]["thrown"][0] + 0.5) * fps)
book, right = RouteBook(), []
for n, said in told.items():
    spots = np.array(
        [next(w for w in people if w["n"] == n)["yards"] for people in truth[SNAP:over]]
    )
    times = np.arange(0, len(spots), fps / 10)
    path = np.stack([np.interp(times, np.arange(len(spots)), c) for c in spots.T], 1)
    if abs(path[0][1]) > 4.5 and said not in ("", "run", BLOCK):
        names = {name: 1 / 13 for name in set(book.names) - {BLOCK}}
        inside = -1 if path[0][1] > 0 else 1
        true, chance = read_route(book, path - path[0], inside, names).routes[0]
        right.append(said == true)
        print(f"route of {n}: shown {said}, truly {true} ({chance:.0%})")
print("thrown", balls[-1]["thrown"], "to", balls[-1]["to"])
for row in log[::2]:
    print(*row)
print("ball seen in frames, miss in pixels:", ball_miss)
scale = np.array(scale)
if len(scale):
    first = scale[scale[:, 4] == scale[0, 4]]
    print("yards read vs true at the first look\n", first[:, :4].round(1))
ahead = np.array(ahead)
for h in (0.5, 1, 1.5):
    rows = ahead[ahead[:, 0] == h]
    if len(rows):
        print(
            f"{h} s ahead: line is off by {rows[:, 1].mean():.1f} yards, players moved {rows[:, 2].mean():.1f}, straight on {rows[:, 3].mean():.1f}"
        )
jumps = np.array(jumps)
print(
    f"steadiness: the 1 s point moves {np.median(jumps):.1f} yards a second typically,"
    f" {np.percentile(jumps, 95):.0f} at worst (95th percentile), {renamed} route changes"
)
near = [miss for _, miss in ball_miss if miss < 5]
caught = [row for row in log if row[2] >= balls[-1]["thrown"][1]][:3]
print("ball followed in", len(near), "frames. Marked at the catch:", [row[4] for row in caught])
print(f"a yard downfield is read as {stretch:.2f} yards at the snap")
assert 0.85 < stretch < 1.15
assert len(near) >= 4 and any(row[4] == balls[-1]["to"] for row in caught)
print(f"{name}: found the throw and the player who caught it")
