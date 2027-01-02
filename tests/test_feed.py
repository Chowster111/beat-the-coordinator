"""Steps through a finished game one play at a time, as the live app would see it."""

import json
import sys

import numpy as np

sys.path.insert(0, ".")
from coordinator.brain import Brain  # noqa: E402
from coordinator.feed import EspnFeed  # noqa: E402

data = json.load(open("data/espn_401873155.json"))
feed = EspnFeed(Brain(), data, replay=True)
steps = sum(len(drive["plays"]) for drive in data["drives"]["previous"])
for step in range(1, steps + 1):
    feed.update(data, step)
history = feed.game.history
plays = [p for p in history if not p.is_kick]
right = np.mean([(p.prediction.pass_chance > 0.5) == p.is_pass for p in plays])


def key(offense, quarter, down, distance, to_goal, clock):
    return offense, quarter, down, distance, to_goal, clock.lstrip("0")


reference = {
    key(p["o"], p["q"], p["dn"], p["yd"], p["y"], p["t"]): p
    for p in json.load(open("coordinator/web/game.json"))["plays"]
}
pairs = []
for p in history:
    s = p.prediction.situation
    k = key(s.offense, s.quarter, s.down, s.distance, s.yards_to_goal, s.clock)
    if k in reference:
        pairs.append((p, reference[k]))
points = np.corrcoef([p.points for p, _ in pairs], [r["e"] for _, r in pairs])[0, 1]
chance = np.corrcoef(
    [sum(p.prediction.chances[2:5]) for p, _ in pairs], [sum(r["p"][2:5]) for _, r in pairs]
)[0, 1]
print(f"feed: {len(history)} plays, run or pass right {right:.1%}")
print(f"feed: {len(pairs)} also in nflverse, points match {points:.3f}, chances match {chance:.3f}")
assert len(history) > 100 and right > 0.65 and points > 0.9 and chance > 0.95
