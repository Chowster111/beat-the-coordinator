"""Route names: every kind of route, run a little differently and seen with errors, is
recognized once it has been run, and the line drawn for it turns where the route does.

    python tests/test_routes.py
"""

import sys

import numpy as np

sys.path.insert(0, ".")
from coordinator.models import Situation  # noqa: E402
from coordinator.route_calls import RouteCaller  # noqa: E402
from coordinator.routes import BLOCK, ROUTES, STEP, RouteBook, read_route, run_routes  # noqa: E402

rng = np.random.default_rng(7)
book, caller = RouteBook(), RouteCaller()
assert set(caller.names) == set(ROUTES) - {BLOCK}
flat = dict.fromkeys(caller.names, 1 / len(caller.names))
late, every = [], []
for name in caller.names:
    got = []
    for legs in book.legs[book.names == name][rng.permutation(90)[:12]]:
        path = run_routes((legs + rng.normal(0, [0.4, 4, 0.4, 4, 0.2, 0.05]))[None])[0]
        path = path + rng.normal(0, 0.15, path.shape)
        path -= path[0]
        for side in (1, -1):
            seen = path[:36] * [1, side]
            got.append(read_route(book, seen, side, flat).routes[0][0] == name)
            late.append(read_route(book, seen[12:] - seen[12], side, flat, missed=12,
                                   deep=seen[12, 0] - 1).routes[0][0] == name)  # fmt: skip
    print(f"{name:20s} named right {np.mean(got):.0%}")
    every.append(np.mean(got))
# Short crosses, slants and digs overlap, so one kind may do worse than the rest.
assert np.mean(every) > 0.7 and min(every) > 0.4, every
print(f"all routes {np.mean(every):.0%}, first seen 1.2 seconds in: {np.mean(late):.0%}")


def turn(path):
    """Degrees between where the line starts out and where it ends up going."""
    step = np.diff(path, axis=0)
    step = step[np.linalg.norm(step, axis=1) > 0.05]
    a, b = step[2], step[-1]
    return np.degrees(np.arccos(a @ b / np.linalg.norm(a) / np.linalg.norm(b)))


for name, least in (("SLANT", 25), ("IN/DIG", 60), ("QUICK OUT", 55), ("POST", 15), ("GO", -1)):
    guess = read_route(book, np.zeros((1, 2)), 1, flat, first=name)
    assert guess.routes[0][0] == name
    print(f"{name} line turns {turn(guess.path):.0f} degrees")
    assert turn(guess.path) > least

s = Situation("CIN", "BAL", 3, 12, 50, 2, "8:00")
chances = [caller.chances("rec", y, False, s) for y in (-20, -12, -6, 20)]
assert all(abs(sum(c.values()) - 1) < 1e-6 for c in chances)
curl = read_route(book, np.zeros((1, 2)), 1, flat, first="HITCH/CURL").path
assert curl[:, 0].max() > curl[-1, 0] + 1 and curl[-1, 1] > 1, "the hook has to show"
assert caller.depth("HITCH/CURL", s) > 4 and STEP == 0.1
