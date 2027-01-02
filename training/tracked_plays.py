"""The plays of Chiefs at Patriots, September 7, 2017, lined up on the ball and the snap.

The one game whose player tracking the NFL still publishes.
"""

import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from coordinator import routes as R  # noqa: E402

t = pd.read_csv("data/track/tracking_gameId_2017090700.csv", low_memory=False)
info = pd.read_csv("data/track/plays.csv", low_memory=False)
info = info[info.gameId == 2017090700].set_index("playId")
rng = np.random.default_rng(0)
plays = []
for play, d in t.groupby("playId"):
    events = d.dropna(subset=["event"]).groupby("event")["frame.id"].first()
    row = info.loc[play]
    text = row.playDescription
    scrimmage = pd.notna(row.offenseFormation) and row.down > 0 and not row.isSTPlay
    if "ball_snap" not in events or not scrimmage or "kneel" in text or "spike" in text:
        continue
    people = d[d.nflId.notna()]
    grid = people.pivot_table(index="frame.id", columns="nflId", values=["x", "y"]).dropna(axis=1)
    pos = np.stack([grid["x"].values, grid["y"].values], -1)
    sides = people.drop_duplicates("nflId").set_index("nflId").team
    side = sides[grid["x"].columns].values
    home = row.possessionTeam == "NE"
    attack = side == ("home" if home else "away")
    if attack.sum() != 11 or (~attack).sum() < 10:
        continue
    snap = int(events["ball_snap"] - grid.index[0])
    way = R.downfield(pos[snap, attack], pos[snap, ~attack])
    pos = pos * way
    roles = R.find_roles(pos[snap, attack])
    origin = roles.ball
    pos = pos - origin
    roles.ball = np.zeros(2)
    names = people.drop_duplicates("nflId").set_index("nflId").displayName
    names = names[grid["x"].columns].values[attack]
    throw = next((events[e] for e in ("pass_forward", "pass_shovel") if e in events), None)
    caught = next((events[e] for e in ("pass_arrived", "pass_outcome_caught") if e in events), None)
    ball = d[d.team == "ball"].set_index("frame.id")[["x", "y"]].reindex(grid.index)
    # The play description names the receiver, also on incomplete passes.
    target = None
    named = (
        re.search(r" to ([A-Z])[a-z]*\.([A-Za-z\-']+)", text) if pd.notna(row.PassResult) else None
    )
    if named:
        fits = [
            i for i, n in enumerate(names) if n[0] == named[1] and n.split(" ", 1)[-1] == named[2]
        ]
        target = fits[0] if fits else None
    plays.append(
        dict(
            id=play, off=pos[:, attack], dfn=pos[:, ~attack], snap=snap, roles=roles, names=names,
            passed=pd.notna(row.PassResult), target=target, team=row.possessionTeam,
            ball=ball.values * way - origin,
            arrives=int(caught - grid.index[0]) if caught is not None else None,
            throw=int(throw - grid.index[0]) if throw is not None else None,
        )  # fmt: skip
    )
known = {"NE": "Tom Brady", "KC": "Alex Smith"}
hit = [
    p["roles"].quarterback is not None and p["names"][p["roles"].quarterback] == known[p["team"]]
    for p in plays
]
print(
    len(plays),
    "plays,",
    sum(p["passed"] for p in plays),
    "passes. Quarterback found:",
    np.mean(hit).round(3),
)
fold = rng.permutation(len(plays)) % 5
