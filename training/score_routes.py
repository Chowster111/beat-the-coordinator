"""Scores the route reader (coordinator/routes.py) on real NFL player tracking.

Chiefs at Patriots, September 7, 2017. Route names are compared with the league's own
charting of that game. The reader's shapes were written with this game at hand, so expect a
little less elsewhere.
"""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from coordinator import routes as R  # noqa: E402
from coordinator.route_calls import RouteCaller, lined_up  # noqa: E402
from tracked_plays import plays  # noqa: E402

# What the charters called each route in this game. Only targets are charted, and a few
# names were different then.
SAME = {
    "GO": ["GO"], "POST": ["POST"], "CORNER": ["CORNER"], "HITCH": ["HITCH/CURL"],
    "CROSS": ["SHALLOW CROSS/DRAG", "IN/DIG"], "IN": ["IN/DIG", "SHALLOW CROSS/DRAG"],
    "OUT": ["QUICK OUT", "DEEP OUT"], "FLAT": ["SWING", "QUICK OUT"], "SCREEN": ["SCREEN"],
    "SLANT": ["SLANT"], "WHEEL": ["WHEEL"], "ANGLE": ["TEXAS/ANGLE"],
}  # fmt: skip
chart = pd.read_parquet("data/pbp/pbp_participation_2017.parquet")
chart = chart[chart.nflverse_game_id == "2017_01_KC_NE"].set_index("play_id").route
book, caller = R.RouteBook(), RouteCaller()


def one_route(p, i):
    """One receiver's path from the snap, and what is known before it."""
    s, start = p["snap"], p["off"][p["snap"], i]
    last = min(len(p["off"]) - 1, (p["throw"] or s + 25) + 5, s + round(R.LONGEST / R.STEP))
    place = lined_up(start[1], start[0] < -2)
    return p["off"][s : last + 1, i] - start, -1 if start[1] > 0 else 1, start, place


if __name__ == "__main__":
    depths = {name: caller.depth(name) for name in R.CUTS_AT_CATCH}
    misses, named = [], []
    for p in plays:
        for i in p["roles"].runners if p["passed"] else []:
            throw = (p["throw"] or 0) - p["snap"]
            path, inside, start, place = one_route(p, i)
            true = SAME.get(chart.get(p["id"])) if i == p["target"] else None
            for now in (0, 5, 10, 15, 20, 25, throw):
                if not 0 <= now < len(path):
                    continue
                moved = path[: now + 1]
                expected = caller.chances(None, start[1], start[0] < -2, seconds=now / 10)
                guess = R.read_route(book, moved, inside, expected, R.STAYS_IN[place], depths)
                if true:
                    best = [name for name, _ in guess.routes]
                    named.append(
                        (
                            "at the throw" if now == throw else now / 10,
                            best[0] in true,
                            bool({*best[:2]} & {*true}),
                        )
                    )
                drift = (moved[-1] - moved[-4]) / 0.3 if now else np.zeros(2)
                for h in (5, 10, 15, 20):
                    if now != throw and now + h < len(path):
                        true_spot = path[now + h]
                        straight = np.linalg.norm(moved[-1] + drift * h / 10 - true_spot)
                        miss = np.linalg.norm(guess.path[h] - true_spot)
                        misses.append((now / 10, h / 10, miss, straight))
    misses = pd.DataFrame(misses, columns=["after_snap", "ahead", "route", "straight"])
    print("average miss in yards")
    print(misses.groupby(["after_snap", "ahead"]).mean().round(2).to_string())
    named = pd.DataFrame(named, columns=["after_snap", "right", "in_top_two"])
    print("route name against the charted one, for the player thrown to")
    named.after_snap = named.after_snap.astype(str)
    print(named.groupby("after_snap").agg(["mean", "size"]).round(2).to_string())
