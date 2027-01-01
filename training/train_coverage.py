"""Fits the coverage reader (coordinator/coverage.py).

Two parts. The chance of each coverage before the snap comes from every pass play charted
in 2025. Where defenders go and whom they follow comes from Chiefs at Patriots, September
7, 2017, the one game with public tracking. Nobody publishes coverage
labels for it, so man or zone is learned from our own chart (coverage_chart.py).
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, ".")
from coordinator import coverage as C  # noqa: E402
from coordinator.models import Situation  # noqa: E402
from coverage_chart import CHART  # noqa: E402
from tracked_plays import fold, info, plays  # noqa: E402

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
rows, right = [], []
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

# ---- man or zone from how defenders stand and move -------------------------
passes = [p for p in plays if p["passed"]]
info = info.assign(goal=np.where(info.yardlineSide == info.possessionTeam,
                                 100 - info.yardlineNumber, info.yardlineNumber))  # fmt: skip
is_man = np.array([c == "M" for c in CHART])
sure = np.flatnonzero([c != "?" for c in CHART])
rng = np.random.default_rng(3)


# Errors of positions read from video, from films with known positions: yards downfield and
# across, for where a player lined up and for how far they have moved. Some players are hidden.
START, MOVE, HIDDEN = (1.0, 0.5), (1.6, 0.7), 0.3


def signs(p, seconds, video=False):
    """The same signs the app reads. video adds the errors of positions read from video."""
    snap, runners = p["snap"], p["roles"].runners
    f = min(round(10 * seconds), (p["throw"] or 10**6) - snap)
    off, dfn = p["off"][snap : snap + f + 1, runners], p["dfn"][snap : snap + f + 1]
    if video:
        off, dfn = (a + rng.normal(0, START, a.shape[1:]) for a in (off, dfn))
    pairs = C.who_guards(off[0], dfn[0], C.in_coverage(dfn[0]))
    r, d = list(pairs), list(pairs.values())
    gaps, tell = dfn[0, d] - off[0, r], np.zeros(4)
    if seconds:
        theirs, mine = off[-1, r] - off[0, r], dfn[-1, d] - dfn[0, d]
        seen = np.full(len(r), True)
        if video:
            theirs, mine = (a + rng.normal(0, MOVE, a.shape) for a in (theirs, mine))
            seen = rng.random(len(r)) > HIDDEN
        tell = C.followed(gaps[seen], theirs[seen], mine[seen])
    deep = int(((dfn[0, :, 0] > C.DEEP[0]) & (np.abs(dfn[0, :, 1]) < 17)).sum())
    dropped = int((dfn[-1, :, 0] > C.DEEP[1]).sum()) if seconds > 1.4 else None
    return np.r_[C.lined_up(gaps, deep), tell], deep, dropped


def fit_tells(rows, labels):
    """Weights that turn the tells into how much likelier man became. The chart's own share of
    man is left out by weighting both sides the same."""
    spread = rows.std(0) + 0.1
    fit = LogisticRegression(C=0.1, class_weight="balanced", max_iter=1000)
    fit.fit(rows / spread, labels)
    return np.r_[fit.intercept_, fit.coef_[0] / spread]


COPIES = 20  # readings of each play to learn from, with different errors
seen = {
    t: np.array([[signs(p, t, True)[0] for _ in range(COPIES)] for p in passes])
    for t in C.TELL_TIMES
}


def learn(which):
    return [
        fit_tells(seen[t][which].reshape(-1, len(C.TYPICAL)), np.repeat(is_man[which], COPIES))
        for t in C.TELL_TIMES
    ]


saved = dict(
    weights=model.coef_.T.round(3).tolist(),
    start=model.intercept_.round(3).tolist(),
    habits={team: row.round(3).tolist() for team, row in latest.items()},
    league=league.round(3).tolist(),
    follow=fit_follow(rows).round(3).tolist(),
    tells=np.round(learn(sure), 3).tolist(),
)
Path("coordinator/data/coverage.json").write_text(json.dumps(saved, separators=(",", ":")))

# Score the whole reader on each play with weights that never saw it.
reader, scored = C.CoverageReader(), []
for n in sure:
    reader._tells = np.array(learn(sure[sure != n]))
    row = info.loc[passes[n]["id"]]
    s = Situation("KC", "NE", int(row.down), int(row.yardsToGo), int(row.goal), 2, "8:00")
    for video in [False] + [True] * 5:
        for t in C.TELL_TIMES:
            tell, deep, dropped = signs(passes[n], t, video)
            words, man = C.call(reader.chances(s, deep, dropped, tell, t))
            scored.append((video, t, is_man[n], man, words[:3]))
scored = pd.DataFrame(scored, columns=["video", "after_snap", "is_man", "man", "word"])
scored["right"] = (scored.man > 0.5) == scored.is_man
print(f"man or zone with the chart, {len(sure)} passes, {is_man[sure].mean():.0%} of them man")
for (video, t), g in scored.groupby(["video", "after_snap"]):
    man, zone = g[g.word == "MAN"], g[g.word == "ZON"]
    print(
        f"  {'like video' if video else 'exact'}, {t} s: leans right {g.right.mean():.0%}."
        f" Said man {len(man) / len(g):.0%}, right {man.is_man.mean():.0%}."
        f" Said zone {len(zone) / len(g):.0%}, right {1 - zone.is_man.mean():.0%}"
    )
