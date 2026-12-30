"""Detection, tracking and forecasting on filmed simulator plays, where the truth is known.

This is rendered video, not real football, so it checks the code and not real-world accuracy.
"""

import json
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, ".")
from coordinator.detect import PlayerDetector  # noqa: E402
from coordinator.track import PlayerTracker  # noqa: E402

name = sys.argv[1]
detector, tracker = PlayerDetector(), PlayerTracker()
truth, film = json.load(open(f"data/{name}.json")), cv2.VideoCapture(f"data/{name}.mp4")
fps = film.get(cv2.CAP_PROP_FPS)
found = total = false = same = pairs = 0
took, owner, miss, still, history = [], {}, [], [], []
for f in range(len(truth)):
    ok, frame = film.read()
    began = time.time()
    live = tracker.update(frame, detector.find(frame), f / fps)
    took.append(time.time() - began)
    height, width = frame.shape[:2]
    inside = [
        w
        for w in truth[f]
        if 15 < w["feet"][0] < width - 15 and 0 < w["head"][1] and w["feet"][1] < height - 3
    ]
    history.append({t.id: (t.feet.copy(), t.forecast, tracker.pan.copy()) for t in live})
    ahead = 6  # frames, half a second
    if f >= ahead + 6:
        for i, (feet, forecast, pan) in history[f - ahead].items():
            if forecast is None or i not in history[f]:
                continue
            yard = tracker.yard() * np.array([1, 0.5])
            moved = (history[f][i][0] - history[f][i][2] - feet + pan) / yard
            miss.append(np.linalg.norm(moved - forecast.path[0]))
            still.append(np.linalg.norm(moved))
    if f < 6:
        continue
    used = set()
    for w in inside:
        feet = np.array(w["feet"])
        tall = feet[1] - w["head"][1]
        near = [(np.linalg.norm(t.feet - feet), t) for t in live if t.id not in used]
        total += 1
        if near and (best := min(near, key=lambda x: x[0]))[0] < 0.45 * tall:
            found += 1
            used.add(best[1].id)
            who = owner.get(w["n"])
            pairs += who is not None
            same += who == best[1].id
            owner[w["n"]] = best[1].id
    false += len(live) - len(used)
    if f in (12, 45):
        for t in live:
            x1, y1, x2, y2 = t.box.astype(int)
            cv2.rectangle(frame, (x1, y1), (x2, y2), [(80, 200, 255), (255, 160, 60)][t.group], 1)
            cv2.putText(frame, str(t.id), (x1, y1 - 3), 0, 0.4, (255, 255, 255), 1)
            if t.forecast is not None:
                end = tracker.on_screen(t, t.forecast.path[1]).astype(int)
                cv2.line(frame, tuple(t.feet.astype(int)), tuple(end), (0, 255, 255), 2)
        cv2.imwrite(f"data/{name}_{f}.jpg", frame)
print(
    f"{name}: found {found / total:.0%} of players in view, {false / (len(truth) - 6):.1f} extra boxes a frame, kept the same id {same / pairs:.1%} of the time, {np.median(took) * 1000:.0f} ms a frame"
)
print(
    f"{name}: half a second ahead, forecasts missed by {np.median(miss):.2f} yards; assuming nobody moves misses by {np.median(still):.2f}"
)
