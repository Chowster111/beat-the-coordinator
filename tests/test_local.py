"""The free reader: score graphics, commentary, who is who, and names on a filmed play.

    python tests/test_local.py          logic, plus score graphics if data/stills.json exists
    python tests/test_local.py names    also reads jerseys on data/f_back.mp4 through Ollama

The pictures are rendered by our own 3D view, so they check the code, not real broadcasts.
"""

import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, ".")
from coordinator.brain import Brain  # noqa: E402
from coordinator.listen import call_heard  # noqa: E402
from coordinator.local import (  # noqa: E402
    FreeWatcher,
    ScoreGraphic,
    ScoreReader,
    SideFinder,
    Word,
    parse_score,
)

brain = Brain()

for text, call in {
    "Goff throws deep for Williams, and it's caught": "Pass",
    "He's sacked back at the 40": "Pass",
    "Handoff to Gibbs, up the middle for four": "Inside run",
    "They toss it to Montgomery": "Outside run",
    "And they will punt it away": "Punt",
    "The field goal is good": "Field goal",
    "The passing game has been quiet today": None,
    "What a crowd here tonight": None,
}.items():
    assert call_heard(text) == call, (text, call_heard(text))

# A yard number and a sponsor's name are not part of the score graphic.
words = [
    Word("NYG 7", 300, 800, 380, 830),
    Word("DET", 420, 800, 480, 830),
    Word("14", 500, 800, 530, 830),
    Word("3rd", 560, 800, 600, 830),
    Word("4:12", 610, 800, 680, 830),
    Word("2nd & 7", 700, 800, 800, 830),
    Word("40", 900, 300, 960, 360),
    Word("LIONS", 100, 50, 300, 110),
]
graphic = parse_score(words)
assert graphic == ScoreGraphic(("NYG", "DET"), {"NYG": 7, "DET": 14}, 2, 7, 3, "4:12"), graphic
assert parse_score(words[:5]) is None


# Numbers from both sides settle who has the ball and who wears which color.
def numbers(team, groups):
    return [p.number for p in brain.rosters[team] if p.group in groups and p.number]


attack = [(1, n) for n in numbers("DET", ("ol", "qb"))[:4]]
defend = [(0, n) for n in numbers("NYG", ("dl", "db"))[:4]]
finder = SideFinder(brain.rosters, ("NYG", "DET"))
assert finder.solve(attack + defend) == ("DET", 1), finder.solve(attack + defend)
assert finder.solve([])[1] is None


# A series read only from the graphic and the commentary.
def score(down, distance, det=0, nyg=0, clock="10:00"):
    return ScoreGraphic(("DET", "NYG"), {"DET": det, "NYG": nyg}, down, distance, 1, clock)


watcher = FreeWatcher(brain)
watcher.apply_score(score(1, 10))
game = watcher.game
assert game.pending.offense == "DET" and "Guessing" in watcher.status
game.say("Handoff to Gibbs, up the middle")
watcher.apply_score(score(2, 6, clock="9:31"))
assert watcher.last_play == "Inside run. Gained 4 yards", watcher.last_play
assert game.pending.yards_to_goal == 56 and len(game.history) == 1
watcher.apply_score(score(2, 6, clock="9:20"))  # the same down again isn't a play
assert len(game.history) == 1
game.say("Goff is sacked")
watcher.apply_score(score(3, 13))
assert watcher.last_play == "Pass. Lost 7 yards" and len(game.history) == 2, watcher.last_play
watcher.apply_score(score(4, 13))  # nobody said what the play was, so it isn't counted
assert watcher.last_play == "Gained 0 yards" and len(game.history) == 2
watcher.apply_score(score(1, 10))
assert game.pending.offense == "NYG" and "Guessing" in watcher.status
watcher.swap_offense()
assert game.pending.offense == "DET" and watcher.status == "DET has the ball"
print("logic: passed")

if os.path.exists("data/stills.json"):
    right, took = [], []
    for i, still in enumerate(json.load(open("data/stills.json"))):
        reader, truth, began = ScoreReader(), still["play"], time.time()
        frame = cv2.imread(f"data/still_{i}.png")
        read = reader.read(frame)
        first = time.time() - began
        began = time.time()
        again = reader.read(frame)
        took.append((first, time.time() - began))
        want = {truth["o"]: truth["s"][0], truth["d"]: truth["s"][1]}
        clock = truth["t"].lstrip("0")
        good = read and (read.down, read.distance or truth["yd"]) == (truth["dn"], truth["yd"])
        good = good and set(read.teams) == set(want)
        full = good and read.scores == want and read.clock.lstrip("0") == clock
        right.append((bool(good), bool(full and read.quarter == truth["q"]), read == again))
        if not all(right[-1]):
            print(i, read, again, truth)
    print("graphic: down and teams, everything, same on second look", np.sum(right, 0), len(right))
    print("seconds, first and later:", np.mean(took, 0).round(2))
    assert np.mean(right, 0)[0] == 1

if "names" in sys.argv:
    truth, film = json.load(open("data/f_back.json")), cv2.VideoCapture("data/f_back.mp4")

    class Film:
        frame = 0

        def grab(self):
            ok, picture = film.read()
            self.frame += 1
            return (picture, self.frame / 12) if ok else None

    teams = {1: truth[0][0], 0: truth[0][-1]}
    watcher = FreeWatcher(brain, Film())
    watcher.apply_score(ScoreGraphic(("DET", "NYG"), {}, 1, 10, 1, "10:00"))  # wrong guess first
    assert not watcher._jerseys.problem(), watcher._jerseys.problem()
    began, reads = time.time(), 0
    for f in range(20):
        watcher.step()
        for _ in range(int(os.environ.get("READS", 3))):
            reads += watcher.read_one_jersey()
    each = (time.time() - began) / max(1, reads)
    named = [t for t in watcher._tracker.live() if t.name]
    right = 0
    for t in named:
        near = min(truth[f], key=lambda w: np.hypot(*(np.array(w["feet"]) - t.feet)))
        right += near["n"] == t.name
        print(t.name, "is", near["n"], near["j"], dict(watcher._votes[t.id]))
    print(f"{right} of {len(named)} names right, {reads} reads, {each:.1f} s per read")
    print(watcher.status, "|", watcher.game.pending.offense, watcher._side_color)
