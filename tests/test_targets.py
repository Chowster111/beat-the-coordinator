"""Who the ball is going to, on plays made up so the answer is clear.

python tests/test_targets.py
"""

import sys

import numpy as np

sys.path.insert(0, ".")
from coordinator.targets import TargetPicker, how_open, runner_chances  # noqa: E402

picker, even = TargetPicker(), np.array([0.2, 0.2, 0.2])
# A covered receiver, one with room past the sticks, and a back standing in to block.
spots, speeds = [[9, -15], [9, 12], [-4, 2]], [[3, 0], [3, 0], [0, 0]]
rivals, still = [[10, -15], [15, 12], [12, 0]], np.zeros((3, 2))
seen = how_open(spots, speeds, rivals, still)
assert seen.still.tolist() == [False, False, True]
third = picker.chances(seen, even, 3, 8)
assert third.argmax() == 1 and third[2] < 0.15 and abs(third.sum() - 1) < 1e-9

# The same back, out of the backfield with everybody else covered.
out = how_open(
    [[9, -15], [9, 12], [1, 8]], [[3, 0], [3, 0], [4, 1]], [*rivals[:1], [10, 12]], still[:2]
)
assert picker.chances(out, even, 2, 3).argmax() == 2

# Depth counts for what the down needs: 10 yards on 3rd and 9, a short one on 3rd and 1.
deep = np.array([1.5, 11.0])
assert np.diff(picker.need(3, 9, deep)) > 0.3 and np.diff(picker.need(3, 1, deep)) < -0.3


def walk(start, end, steps=13):
    return np.linspace(start, end, steps)


# A run: the back goes one way, a receiver comes around and takes the ball.
passer = walk((-4, 0), (-5, 0))
paths = np.stack([walk((-5, 2), (0, 7)), walk((-1, -9), (-5, 0.5)), walk((-1, 20), (5, 20))])
pace = np.array([p[-1] - p[-2] for p in paths]) * 10
backs = np.array([True, False, False])
assert runner_chances(paths, pace, passer, np.zeros(2), backs).argmax() == 1
# Nobody comes near and the quarterback takes off.
keeps, away = walk((-4, 0), (3, 4)), paths.copy()
away[:2] = walk((-5, 5), (-5, 9)), walk((-1, -9), (4, -12))
assert runner_chances(away, pace, keeps, np.array([6.0, 2.0]), backs).argmax() == 3
print("targets: open beats blocking, depth fits the down, and runs by receivers are found")
