"""Coverage: sensible chances, steady pairs, and what gets drawn before and after the snap.

python tests/test_coverage.py g_tv
"""

import sys

import cv2
import numpy as np

sys.path.insert(0, ".")
from coordinator import playview, track  # noqa: E402
from coordinator.coverage import KINDS, MAN, CoverageReader, call, followed  # noqa: E402
from coordinator.coverage import in_coverage, lined_up, who_guards  # noqa: E402
from coordinator.detect import PlayerDetector  # noqa: E402
from coordinator.models import Situation  # noqa: E402
from coordinator.playview import PlayView  # noqa: E402
from coordinator.screen import PlayClock  # noqa: E402
from coordinator.track import PlayerTracker  # noqa: E402

reader = CoverageReader()
is_man = np.array([k in MAN for k in KINDS])
open_field = Situation("CIN", "BAL", 1, 10, 65, 1, "10:00")
goal_line = Situation("CIN", "BAL", 3, 2, 2, 1, "10:00")


def man(*args, **more):
    return reader.chances(*args, **more)[is_man].sum()


assert man(goal_line) > man(open_field) + 0.15
# Tight and copied step for step, against loose, two deep and left alone.
gaps = np.array([[1.5, 0.5], [2, -0.5], [3, 1], [1, 0]])
went = np.array([[8, 3], [7, -4], [6, 5], [9, 0.0]])
tight = np.r_[lined_up(gaps, 1), followed(gaps, went, went * 0.95)]
loose = np.r_[lined_up(gaps + [5, 2], 2), followed(gaps + [5, 2], went, went * 0)]
chase = {"signs": tight, "seconds": 2.0}
sit = {"signs": loose, "seconds": 2.0}
assert man(open_field, **chase) > 0.6 > 0.2 > man(open_field, **sit)
assert call(reader.chances(open_field, **chase))[0].startswith("MAN")
assert call(reader.chances(open_field, **sit))[0].startswith("ZONE")
assert man(open_field, told="man") > 0.9 > 0.1 > man(open_field, told="zone")
assert KINDS[reader.chances(open_field, deep=1, dropped=3).argmax()] == "Cover 3"
assert KINDS[reader.chances(open_field, deep=2, dropped=4).argmax()] == "Cover 4"
receivers = np.array([[0, -20], [0, 20], [0, 9], [-5, 2.0]])
defenders = np.array([[7, -19], [6, 19], [5, 8], [4, 0], [13, 5], [1, 1], [1, -2.0]])
covering = in_coverage(defenders)
assert covering.tolist() == [True] * 5 + [False] * 2
assert who_guards(receivers, defenders, covering) == {0: 0, 1: 1, 2: 2, 3: 3}
print(f"coverage: man {man(open_field):.0%} on 1st and 10, {man(goal_line):.0%} at the goal line")

playview.PLAYER_YARDS = track.PLAYER_YARDS = 2.45  # the simulator's players are taller
name = sys.argv[1] if len(sys.argv) > 1 else "g_tv"
detector, frames = PlayerDetector(), []
film = cv2.VideoCapture(f"data/{name}.mp4")
fps = film.get(cv2.CAP_PROP_FPS)
while (got := film.read())[0]:
    frames.append(got[1])
found = []
tracker = PlayerTracker()
for f, frame in enumerate(frames[:60:2]):  # once, for both tries
    found.append(detector.find(frame, tracker.crowd()))
    tracker.update(frame, found[-1], 2 * f / fps)
for told in ("man", "zone"):
    tracker, clock, view = PlayerTracker(), PlayClock(), PlayView()
    early = late = None
    for f, frame in enumerate(frames[:60:2]):
        now = 2 * f / fps
        tracker.update(frame, found[f], now)
        clock.update(tracker.speeds(), now, tracker.scene_cut)
        shown = view.update(frame, tracker, clock.phase, now, situation=open_field, told=told)
        if shown.defense.words and shown.seconds is None:
            early = shown
        elif shown.seconds and shown.seconds > 0.5 and len(shown.lines) >= 3:
            late = late or shown
    for when, shown in (("before the snap", early), ("after it", late)):
        d = shown.defense
        print(
            f"{name}, told {told}, {when}: {d.words}. {len(shown.lines)} routes,"
            f" {len(d.guards)} pairs, {len(d.zones)} zones, {len(shown.paths)} other paths"
        )
        assert len(d.guards if told == "man" else d.zones) >= 3

# Real plays from 2017, acted out by the app's players. The first is man and the second zone
# on our chart. Once the play is under way, the call is right and never the opposite.
for name, truth, wrong in (("m_1130", "MAN", "ZONE"), ("z_2058", "ZONE", "MAN")):
    film = cv2.VideoCapture(f"data/{name}.mp4")
    tracker, clock, view, said = PlayerTracker(), PlayClock(), PlayView(), []
    for f in range(66):
        frame = film.read()[1]
        tracker.update(frame, detector.find(frame, tracker.crowd()), f / fps)
        clock.update(tracker.speeds(), f / fps, tracker.scene_cut)
        shown = view.update(frame, tracker, clock.phase, f / fps, situation=open_field)
        if shown.seconds and shown.defense.words:
            said.append(shown.defense.words)
    print(f"{name}, {truth.lower()} on the chart: {said[-1]}")
    assert said[-1].startswith(truth) and not any(words.startswith(wrong) for words in said)
