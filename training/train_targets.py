"""Makes coordinator/data/target_needs.json, and checks coordinator/targets.py.

How much likelier a throw to each depth is for the down and the yards needed comes from every
pass in nflverse's play-by-play. The check is Chiefs at Patriots, September 7, 2017, where
player tracking shows who was open and the play description says who got the ball.
"""

import json
import re
import sys
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from tracked_plays import info, plays  # noqa: E402

EDGES, MIDDLES = [-99, 0, 5, 10, 15, 20, 99], [-3, 2.5, 7.5, 12.5, 17.5, 25]
TO_GO = [(1, 3), (4, 6), (7, 9), (10, 10), (11, 15), (16, 99)]
columns = ["play_type", "air_yards", "ydstogo", "down"]
files = sorted(glob("data/pbp/play_by_play_20*.parquet"))
thrown = pd.concat([pd.read_parquet(f, columns=columns) for f in files])
thrown = thrown[(thrown.play_type == "pass") & thrown.air_yards.notna() & thrown.down.notna()]


def depths(some):
    row = np.bincount(pd.cut(some.air_yards, EDGES, labels=False, right=False), minlength=6)
    return (row + 1) / (len(some) + 6)


needs = [
    [late, most, np.log(depths(some) / depths(thrown)).round(3).tolist()]
    for late in (False, True)
    for least, most in TO_GO
    for some in [thrown[((thrown.down >= 3) == late) & thrown.ydstogo.between(least, most)]]
]
Path("coordinator/data/target_needs.json").write_text(json.dumps(dict(depths=MIDDLES, needs=needs)))
print(len(thrown), "throws")

from coordinator.targets import TargetPicker, how_open, runner_chances  # noqa: E402

season = pd.read_parquet("data/fresh/play_by_play_2017.parquet")
season = season[(season.week > 1) & season.posteam.isin(["KC", "NE"])]  # other games than this
usual = season.groupby("posteam").receiver_player_name.value_counts(normalize=True)
picker, rows = TargetPicker(), []


def short(name):
    first, last = name.split(" ", 1)
    return f"{first[0]}.{last}"


def speed(track, k):
    return (track[k] - track[k - 3]) / 0.3


for p in plays:
    roles, row, snap = p["roles"], info.loc[p["id"]], p["snap"]
    who, q = roles.runners, roles.quarterback
    lined_up = p["off"][snap, who]
    backs = (lined_up[:, 0] < -2) & (np.abs(lined_up[:, 1]) < 6)
    shares = np.array([usual.get((p["team"], short(p["names"][i])), 0) for i in who])
    passed = p["target"] in who and bool(p["throw"])
    carrier = None
    if not p["passed"]:
        named = re.search(r"([A-Z])[a-z]*\.([A-Za-z\-']+) (left|right|up|to )", row.playDescription)
        fits = [
            i for i, n in enumerate(p["names"]) if named and short(n) == f"{named[1]}.{named[2]}"
        ]
        carrier = fits[0] if fits else None
    if not passed and (carrier is None or q is None or carrier == q):
        continue  # the quarterback in find_roles is sometimes the back standing beside them
    for tenths in (5, 10, 15, 20, 30):
        k = snap + tenths
        if k >= len(p["off"]) or (passed and k > p["throw"]):
            continue
        spots, speeds = p["off"][k, who], speed(p["off"][:, who], k)
        if passed:
            seen = how_open(spots, speeds, p["dfn"][k], speed(p["dfn"], k))
            chance = picker.chances(seen, shares, int(row.down), int(row.yardsToGo))
            old = np.exp(0.22 * seen.room) * np.maximum(shares, 0.02)
            truth, old = who.index(p["target"]), int(old.argmax())
        else:
            passer = p["off"][snap : k + 1, q]
            path = p["off"][snap : k + 1, who].swapaxes(0, 1)
            chance = runner_chances(path, speeds, passer, speed(p["off"][:, q], k), backs)
            truth = who.index(carrier) if carrier in who else -1
            old = int(np.where(backs, shares, -1).argmax())  # always a back
        best = int(chance.argmax())
        rows.append(
            dict(
                play="pass" if passed else "run", seconds=tenths / 10, right=best == truth,
                top_two=truth in chance.argsort()[-2:], before=old == truth, plays=1,
                picks_back=best < len(backs) and backs[best], was_back=backs[truth],
                trick=not passed and not backs[truth], trick_right=best == truth,
            )
        )  # fmt: skip
rows = pd.DataFrame(rows)
table = rows.groupby(["play", "seconds"]).agg(
    dict(plays="sum", right="mean", top_two="mean", before="mean", picks_back="mean", was_back="mean")
)  # fmt: skip
print(table.round(2).to_string())
tricks = rows[rows.trick].groupby("seconds").trick_right.agg(["sum", "size"])
print("runs by a receiver:\n", tricks.to_string())
