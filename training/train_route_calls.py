"""Fits coordinator/route_calls.py: which route, and how deep, from what is known before the snap.

Uses the charted route of every pass from 2023 to 2025. Only the receiver who was thrown to
is charted, so a small correction for everyone else comes from Chiefs at Patriots, September
7, 2017. Scores are for 2025 plays, after fitting on 2023 and 2024.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression

sys.path.insert(0, ".")
from coordinator import route_calls as C  # noqa: E402

GROUP = {"WR": "rec", "TE": "te", "RB": "rb", "FB": "rb", "HB": "rb"}
PRIOR = 12  # routes of the position's average mixed into a player's habits, as in build_app.py
parts = []
for year in (2023, 2024, 2025):
    a = pd.read_parquet(f"data/pbp/pbp_participation_{year}.parquet")
    a = a.rename(columns={"nflverse_game_id": "game_id"})
    a = a[["game_id", "play_id", "route", "defense_man_zone_type", "n_offense"]]
    b = pd.read_parquet(
        f"data/pbp/play_by_play_{year}.parquet",
        columns=["game_id", "play_id", "week", "down", "ydstogo", "yardline_100", "air_yards",
                 "score_differential", "half_seconds_remaining", "receiver_player_id"],
    )  # fmt: skip
    r = pd.read_parquet(f"data/pbp/roster_weekly_{year}.parquet")
    r = r.drop_duplicates("gsis_id").set_index("gsis_id").position
    m = a.merge(b, on=["game_id", "play_id"]).assign(year=year)
    parts.append(m.assign(group=m.receiver_player_id.map(r).map(GROUP)))
d = pd.concat(parts).sort_values(["year", "week"]).reset_index(drop=True)
d = d[d.route.fillna("").ne("") & d.group.notna() & d.down.notna()].reset_index(drop=True)
names = json.load(open("coordinator/data/lineups.json"))["routes"]
d = d[d.route.isin(names)].reset_index(drop=True)
y = d.route.map(names.index).values
man = d.defense_man_zone_type.map({"MAN_COVERAGE": 1.0, "ZONE_COVERAGE": 0.0})
man = man.fillna(man.mean()).values
eye = np.eye(len(names))

usual = {g: eye[y[d.group == g]].mean(0) for g in C.GROUPS}
habits = np.zeros((len(d), len(names)))  # from each player's earlier weeks only
when = d.year * 100 + d.week
for _, rows in d.groupby("receiver_player_id").indices.items():
    ran, weeks = eye[y[rows]], when.values[rows]
    total = np.vstack([np.zeros(len(names)), ran.cumsum(0)])
    past = total[np.searchsorted(weeks, weeks)] + PRIOR * usual[d.group[rows[0]]]
    habits[rows] = past / past.sum(1, keepdims=True)


def table(use_habits=True, use_man=True):
    return np.array(
        [
            C.features(r.group, r.down, r.ydstogo, r.yardline_100, r.score_differential,
                       r.half_seconds_remaining, m if use_man else 0.3,
                       h if use_habits else usual[r.group])
            for r, m, h in zip(d.itertuples(), man, habits)
        ]
    )  # fmt: skip


def fit(X, rows):
    return LogisticRegression(C=0.1, max_iter=3000).fit(X[rows], y[rows])


old, new = (d.year < 2025).values, (d.year == 2025).values
print(f"{len(d)} charted routes, scored on {new.sum()} from 2025")


def score(label, chance):
    best = np.argsort(-chance, 1)
    first, two = best[:, 0] == y[new], (best[:, :2] == y[new, None]).any(1)
    three = (best[:, :3] == y[new, None]).any(1)
    print(
        f"{label:34s} right {first.mean():.1%}, top two {two.mean():.1%}, top three {three.mean():.1%}"
    )
    print("   by position:", {g: f"{first[d.group[new] == g].mean():.0%}" for g in C.GROUPS})


common = np.array([usual[g] for g in d.group[new]])
score("commonest for the position", common)
score("the player's own commonest", habits[new])
for label, options in (
    ("situation", (False, False)),
    ("and the player's habits", (True, False)),
    ("and man or zone", (True, True)),
):
    X = table(*options)
    model = fit(X, old)
    chance = model.predict_proba(X[new])
    score(label, chance)
best = chance.max(1)
for low, high in ((0, 0.25), (0.25, 0.35), (0.35, 0.5), (0.5, 1)):
    k = (best >= low) & (best < high)
    print(f"   said {low:.0%} to {high:.0%}: {k.mean():.0%} of routes, said {best[k].mean():.0%},"
          f" right {(chance.argmax(1) == y[new])[k].mean():.0%}")  # fmt: skip
if "--trees" in sys.argv:
    import lightgbm as lgb

    trees = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=15, verbose=-1)
    score("trees instead", trees.fit(X[old], y[old]).predict_proba(X[new]))
model = fit(X, np.ones(len(d), bool))

depth = []
for name in names:
    k = (d.route == name) & d.air_yards.between(-10, 50) & (d.yardline_100 > 20)
    A = np.c_[d.ydstogo[k].clip(upper=15), d.down[k] >= 3]
    line = LinearRegression().fit(A, d.air_yards[k])
    depth.append([line.intercept_, *line.coef_])
    print(f"{name:20s} caught {line.predict([[10, 0]])[0]:5.1f} yards deep on 1st and 10,"
          f" {line.predict([[3, 1]])[0]:5.1f} on 3rd and 3")  # fmt: skip

# ---- receivers who weren't thrown to ------------------------------------------
from tracked_plays import fold, plays  # noqa: E402

from coordinator import routes as R  # noqa: E402

caller = object.__new__(C.RouteCaller)
caller.names, caller._weights, caller._start = names, model.coef_, model.intercept_
caller._usual = usual
spots = ("back", "tight", "slot", "wide")
seen, book = [], R.RouteBook()
for n, p in enumerate(plays):
    for i in p["roles"].runners if p["passed"] else []:
        across, back = abs(p["off"][p["snap"], i][1]), p["off"][p["snap"], i][0] < -2
        start, last = p["off"][p["snap"], i], min(p["throw"] or p["snap"] + 25, p["snap"] + 40)
        path = p["off"][p["snap"] : last + 6, i] - start
        expected = dict.fromkeys(names, 1 / len(names))  # by now the movement says enough
        guess = R.read_route(book, path, -1 if start[1] > 0 else 1, expected, 0.05)
        name = guess.routes[0][0]
        if name in names:
            seen.append((fold[n], across, back, names.index(name)))


def correction(rows, shrink=4):
    """How much commoner each route is here than among charted targets, held near zero."""
    caller._untargeted = {k: np.zeros(len(names)) for k in spots}
    out = {}
    for k in spots:
        mine = [r for r in rows if C.lined_up(r[1], r[2]) == k]
        expected = sum((np.array(list(caller.chances(None, r[1], r[2]).values())) for r in mine),
                       np.zeros(len(names)))  # fmt: skip
        ran = np.bincount([r[3] for r in mine], minlength=len(names))
        out[k] = np.log((ran + shrink) / (expected + shrink))
    return out


for shrink in (1000, 15, 8, 4, 2):
    got = []
    for f in range(5):
        fixed = correction([r for r in seen if r[0] != f], shrink)
        for _, across, back, true in (r for r in seen if r[0] == f):
            caller._untargeted = fixed
            chance = np.array(list(caller.chances(None, across, back, seconds=1).values()))
            got.append(
                (np.log(chance[true]), chance.argmax() == true, true in np.argsort(-chance)[:2])
            )
    print(f"every receiver, by where they line up alone, shrink {shrink}:"
          " score, right, in the top two:", np.mean(got, 0).round(3), len(got))  # fmt: skip
json.dump(
    dict(names=names, weights=model.coef_.round(4).tolist(), start=model.intercept_.round(4).tolist(),
         usual={g: v.round(4).tolist() for g, v in usual.items()},
         untargeted={k: v.round(3).tolist() for k, v in correction(seen).items()},
         depth=np.round(depth, 3).tolist()),
    open("coordinator/data/route_calls.json", "w"), separators=(",", ":"),
)  # fmt: skip
