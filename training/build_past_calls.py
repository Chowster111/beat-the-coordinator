"""Counts what every current play caller called before, for coordinator/playbook.py."""

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from play_history import NAMES, guessed_routes, load  # noqa: E402

d = load()
d = d[d.off_caller.notna()].reset_index(drop=True)
d["deep"] = d.passed & (d.air_yards >= 15)
LOOK = ["gun", "need"]
callers = pd.read_csv("data/all_playcallers.csv")
callers = callers[(callers.season == 2026) & (callers.week == d.week[d.season == 2026].max() + 1)]
callers = callers.set_index("team")

# The routes of 2026 are guesses, so they count as parts of a route.
aimed = d.air_yards.notna() & d.group.notna()
charted = (aimed & d.route.notna()).values
rest = (aimed & (d.season == 2026)).values
ran = np.zeros((len(d), len(NAMES)))
ran[charted] = np.eye(len(NAMES))[d.route[charted].map(NAMES.index)]
ran[rest] = guessed_routes(d, rest, charted & (d.season >= 2023).values)
ran = pd.DataFrame(ran.astype(float), index=d.index)


def count(plays: pd.DataFrame) -> dict:
    out = {}
    for key, x in plays.groupby(["people", *LOOK]):
        row = [len(x), x.passed.sum(), x.is_play_action.eq(True).sum()]
        row += [x.is_screen_pass.eq(True).sum(), x.deep.sum()]
        out["|".join(key)] = [int(v) for v in row] + ran.loc[x.index].sum().round(1).tolist()
    return out


counts = {t: count(d[d.off_caller == who]) for t, who in callers.off_play_caller.items()}
teams = {t: count(d[(d.season == 2026) & (d.posteam == t)]) for t in callers.index}
json.dump(
    dict(
        routes=NAMES, callers=callers.off_play_caller.to_dict(),
        defenses=callers.def_play_caller.to_dict(), counts=counts, teams=teams,
    ),
    open("coordinator/data/past_calls.json", "w"), separators=(",", ":"),
)  # fmt: skip
for team, who in callers.off_play_caller.items():
    print(team, who, sum(row[0] for row in counts[team].values()), end="; ")
