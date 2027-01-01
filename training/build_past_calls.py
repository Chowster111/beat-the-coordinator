"""Counts what every current play caller called before, for coordinator/playbook.py.

Also checks how much a coordinator's own history moves the chance of a pass: the weight is
fitted on the first half of 2025 and scored on the second half.
"""

import json
import pickle
import sys

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from scipy.optimize import minimize_scalar

sys.path.insert(0, ".")
from play_history import NAMES, guessed_routes, load  # noqa: E402

d = load()
d = d[d.off_caller.notna()].reset_index(drop=True)
d["deep"] = d.passed & (d.air_yards >= 15)
LOOK = ["gun", "need"]
week = d.season * 100 + d.week


def rates(now: pd.Series) -> tuple[pd.Series, pd.Series]:
    """Each coordinator's share of passes in this look from earlier weeks, and everyone's."""
    usual = d[d.season < 2025].groupby(LOOK).passed.mean()
    usual = usual.reindex(pd.MultiIndex.from_frame(d[LOOK])).values
    before = np.zeros(len(d))
    for _, rows in d.groupby(["off_caller", *LOOK]).indices.items():
        total = np.r_[0, np.cumsum(d.passed.values[rows])]
        k = np.searchsorted(now.values[rows], now.values[rows])
        before[rows] = (total[k] + 30 * usual[rows]) / (k + 30)
    return before, usual


sys.path.insert(0, "training")
from feat import SIT, STR, TEN  # noqa: E402

b = pickle.load(open("data/features.pkl", "rb"))[0]
b = b[~b.call.isin(["Field goal", "Punt"])].drop_duplicates(["game_id", "play_id"])
own, usual = rates(week)
shift = np.log(own / (1 - own)) - np.log(usual / (1 - usual))
m = b.merge(d[["game_id", "play_id"]].assign(shift=shift), on=["game_id", "play_id"])
F, y = SIT + TEN + STR + ["shotgun"], (m.qb_dropback == 1).values
old = (m.season < 2025).values
model = LGBMClassifier(n_estimators=170, learning_rate=0.05, num_leaves=15, subsample=0.8,
                       subsample_freq=1, colsample_bytree=0.5, verbose=-1, n_jobs=4)  # fmt: skip
p = model.fit(m.loc[old, F], y[old]).predict_proba(m[F])[:, 1].clip(0.03, 0.97)


def loss(weight, rows):
    q = 1 / (1 + np.exp(-(np.log(p / (1 - p)) + weight * m["shift"].values)))[rows]
    return -np.log(np.where(y[rows], q, 1 - q)).mean(), ((q > 0.5) == y[rows]).mean()


first, second = ((m.season == 2025) & (m.week <= 9)).values, (
    (m.season == 2025) & (m.week > 9) | (m.season == 2026)
).values
weight = minimize_scalar(lambda w: loss(w, first)[0], bounds=(0, 1), method="bounded").x
print(f"weight {weight:.2f}. Later games: log loss {loss(0, second)[0]:.4f} without,"
      f" {loss(weight, second)[0]:.4f} with. Run or pass right {loss(0, second)[1]:.1%},"
      f" {loss(weight, second)[1]:.1%}, {second.sum()} plays")  # fmt: skip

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
league = d[d.season >= 2024].groupby(LOOK).passed.mean().round(3)
json.dump(
    dict(
        routes=NAMES, callers=callers.off_play_caller.to_dict(),
        defenses=callers.def_play_caller.to_dict(), counts=counts, teams=teams, weight=round(float(weight), 2),
        league={"|".join(k): v for k, v in league.items()},
    ),
    open("coordinator/data/past_calls.json", "w"), separators=(",", ":"),
)  # fmt: skip
for team, who in callers.off_play_caller.items():
    print(team, who, sum(row[0] for row in counts[team].values()), end="; ")
