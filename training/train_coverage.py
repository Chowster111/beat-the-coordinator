"""Fits the coverage reader (coordinator/coverage.py).

Two parts. The chance of each coverage before the snap comes from every pass play charted
in 2025. Where defenders go and whom they follow comes from Chiefs at Patriots, September
7, 2017, the one game with public tracking. Its plays have no coverage labels.
"""

import json
import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, ".")
from coordinator import coverage as C  # noqa: E402
from tracked_plays import fold, plays  # noqa: E402

KIND = {
    "COVER_0": "Cover 0", "COVER_1": "Cover 1", "2_MAN": "2-man", "COVER_2": "Cover 2",
    "COVER_3": "Cover 3", "COVER_4": "Cover 4", "COVER_6": "Cover 4", "COVER_9": "Cover 3",
}  # fmt: skip
parts = []
for year in (2025,):
    a = pd.read_parquet(f"data/pbp/pbp_participation_{year}.parquet")
    b = pd.read_parquet(
        f"data/pbp/play_by_play_{year}.parquet",
        columns=["game_id", "play_id", "week", "defteam", "down", "ydstogo", "yardline_100",
                 "score_differential", "half_seconds_remaining"],
    )  # fmt: skip
    a = a.rename(columns={"nflverse_game_id": "game_id"})
    d = a[["game_id", "play_id", "defense_coverage_type"]].merge(b, on=["game_id", "play_id"])
    parts.append(d.assign(year=year))
d = pd.concat(parts)
d["kind"] = d.defense_coverage_type.map(KIND)
d = d.dropna(subset=["kind", "down", "defteam"]).reset_index(drop=True)
average = d.kind.value_counts(normalize=True)
kinds = list(C.KINDS)
y = d.kind.map(kinds.index).values


def habits(rows):
    """Each team's rate of every coverage, pulled toward the league's."""
    league = rows.kind.value_counts(normalize=True).reindex(kinds).fillna(0)
    out = {}
    for team, mine in rows.groupby("defteam"):
        count = mine.kind.value_counts().reindex(kinds).fillna(0)
        out[team] = ((count + C.SHRINK * league) / (len(mine) + C.SHRINK)).values
    return out, league.values


def table(rows, rates, league):
    return np.array(
        [
            C.situation_features(r.down, r.ydstogo, r.yardline_100,
                                 r.score_differential, r.half_seconds_remaining,
                                 rates.get(r.defteam, league))
            for r in rows.itertuples()
        ]
    )  # fmt: skip


def fit(rows, habit):
    return LogisticRegression(C=0.3, max_iter=2000).fit(
        table(rows, *habit), rows.kind.map(kinds.index).values
    )


# The people who chart coverage changed how they do it in 2023 and again in 2025, so older
# seasons only hurt. Fit on the first half of 2025, test on the second.
d = d[d.year == 2025]
early, late = d[d.week < 10], d[d.week > 9]
model, habit = fit(early, habits(early)), habits(early)
chance = model.predict_proba(table(late, *habit))
truth, is_man = late.kind.map(kinds.index).values, late.kind.isin(C.MAN).values
man = chance[:, [kinds.index(k) for k in C.MAN]].sum(1)
top = np.argsort(-chance, 1)
print(f"before the snap, {len(late)} passes the model had not seen")
print(f"  man or zone {((man > 0.5) == is_man).mean():.1%}, always zone {(~is_man).mean():.1%}")
print(
    f"  exact coverage {(top[:, 0] == truth).mean():.1%}, top two"
    f" {(top[:, :2] == truth[:, None]).any(1).mean():.1%}, always the commonest"
    f" {np.bincount(truth).max() / len(truth):.1%}"
)
for low, high in ((0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 1)):
    here = (man >= low) & (man < high)
    if here.sum() > 50:
        print(f"  said {man[here].mean():.0%} man: it was {is_man[here].mean():.0%} ({here.sum()})")
model, (latest, league) = fit(d, habits(d)), habits(d)

# ---- who guards whom, and where defenders go -------------------------------
rows, right, copies = [], [], []
for n, p in enumerate(plays):
    if not p["passed"]:
        continue
    snap, runners = p["snap"], p["roles"].runners
    off, dfn = p["off"][snap:, runners], p["dfn"][snap:]
    end = min(len(off) - 1, (p["throw"] - snap) if p["throw"] else 25)
    covering, pairs = C.in_coverage(dfn[0]), None
    for k, now in enumerate(C.NOWS):
        f = round(now * 10)
        if f >= end:
            break
        pairs = C.who_guards(off[f], dfn[f], covering, pairs)
        of = {d: r for r, d in pairs.items()}
        gaps = np.linalg.norm(off[end][:, None] - dfn[end][None], axis=2)
        for r, guard in pairs.items():
            right.append((now, gaps[r].argmin() == guard))
        back = max(0, f - 3)
        v_off = (off[f] - off[back]) / 0.3 if f else np.zeros_like(off[0])
        v_dfn = (dfn[f] - dfn[back]) / 0.3 if f else np.zeros_like(dfn[0])
        if now == 1.5:
            copies.append(
                C.mirroring(
                    [(dfn[f, g] - dfn[0, g], off[f, r] - off[0, r]) for r, g in pairs.items()]
                )
            )
        for g in np.flatnonzero(covering):
            r = of.get(g)
            row, side = C.follow_features(
                dfn[0, g], dfn[f, g] - dfn[0, g], v_dfn[g],
                None if r is None else off[f, r], None if r is None else v_off[r],
            )  # fmt: skip
            ahead = [f + round(10 * a) for a in C.AHEADS]
            if ahead[-1] < len(dfn):
                move = (dfn[ahead, g] - dfn[f, g]) * [1, side]
                straight = v_dfn[g] * [1, side] * np.array(C.AHEADS)[:, None]
                rows.append((fold[n], k, int(r is None), row, move.ravel(), straight.ravel()))


def ridge(X, Y, strength=30.0):
    keep = np.eye(X.shape[1]) * strength
    keep[0, 0] = 0.01
    return np.linalg.solve(X.T @ X + keep, X.T @ Y)


def fit_follow(rows):
    weights = []
    for k in range(len(C.NOWS)):
        for free in (0, 1):
            mine = [r for r in rows if r[1] == k and r[2] == free]
            weights.append(ridge(np.array([r[3] for r in mine]), np.array([r[4] for r in mine])))
    return np.array(weights).reshape(len(C.NOWS), 2, len(rows[0][3]), -1)


print("nearest defender when the ball is thrown was the one named")
print(
    pd.DataFrame(right, columns=["after_snap", "right"]).groupby("after_snap").right.mean().round(2)
)
scored = []
for f in range(5):
    weights = fit_follow([r for r in rows if r[0] != f])
    for _, k, free, row, move, straight in (r for r in rows if r[0] == f):
        guess = row @ weights[k, free]
        for a, ahead in enumerate(C.AHEADS):
            one = slice(2 * a, 2 * a + 2)
            scored.append(
                (C.NOWS[k], ahead, np.linalg.norm(guess[one] - move[one]),
                 np.linalg.norm(straight[one] - move[one]))
            )  # fmt: skip
scored = pd.DataFrame(scored, columns=["after_snap", "ahead", "line", "straight"])
print("defender lines, average miss in yards, on plays left out")
print(scored.groupby(["after_snap", "ahead"]).mean().round(2).to_string())

# No labels here, so split the plays in two by how closely defenders copied receivers, with
# the league's rate of man coverage as the share of the closer group.
copies = np.sort([c for c in copies if c is not None])
share = league[[k in C.MAN for k in kinds]].sum()
part = np.array(
    [[np.quantile(copies, share / 2), 0.15], [np.quantile(copies, (1 + share) / 2), 0.2]]
)
for _ in range(50):
    fits = np.exp(-(((copies[:, None] - part[:, 0]) / part[:, 1]) ** 2) / 2) / part[:, 1]
    fits *= [share, 1 - share]
    fits /= fits.sum(1, keepdims=True)
    part[:, 0] = (fits * copies[:, None]).sum(0) / fits.sum(0)
    spread = (fits * (copies[:, None] - part[:, 0]) ** 2).sum(0) / fits.sum(0)
    part[:, 1] = np.sqrt(spread + 0.05**2)
print("copying, mean and spread in man, then zone", part.round(2).tolist(), len(copies), "passes")
json.dump(
    dict(
        weights=model.coef_.T.round(3).tolist(),
        start=model.intercept_.round(3).tolist(),
        habits={team: row.round(3).tolist() for team, row in latest.items()},
        league=league.round(3).tolist(),
        follow=fit_follow(rows).round(3).tolist(),
        copying=part.round(3).tolist(),
    ),
    open("coordinator/data/coverage.json", "w"),
    separators=(",", ":"),
)
