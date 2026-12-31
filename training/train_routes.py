"""Fits the live play reader (coordinator/routes.py) on real NFL player tracking.

Uses Chiefs at Patriots, September 7, 2017, the one game the NFL still publishes. Every
score printed is for plays left out of the fitting (five-fold).
"""

import json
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

# ---- routes ----------------------------------------------------------------
STEPS = round(R.LONGEST / R.STEP)
drawn_names, drawn = R.drawn_routes()


def real_route(p, i):
    """One receiver's path from the snap, mirrored so positive is toward the ball."""
    s, start = p["snap"], p["off"][p["snap"], i]
    last = min(len(p["off"]) - 1, (p["throw"] or s + 25) + 5, s + STEPS)
    path = p["off"][s : last + 1, i] - start
    speed = (path[-1] - path[-6]) / 5
    missing = np.arange(1, STEPS + 1 - (last - s))[:, None]
    path = np.concatenate([path, path[-1] + speed * missing]) * [1, -1 if start[1] > 0 else 1]
    seen = min(last - s, 30)
    back = bool(start[0] < -2)
    unusual = R.ONLY_WIDE if back else R.ONLY_BACKS
    miss = ((drawn[:, : seen + 1] - path[: seen + 1]) ** 2).sum(2).mean(1)
    miss[[name in unusual for name in drawn_names]] = np.inf
    return path, drawn_names[miss.argmin()], back, last - s


real = [
    (n, *real_route(p, i)) for n, p in enumerate(plays) if p["passed"] for i in p["roles"].runners
]
play_of = np.array([r[0] for r in real])
print(len(real), "real routes")
print(pd.Series([r[2] for r in real]).value_counts().to_string())


def build(rows, per_shape=4):
    """Average real routes with the same name into a few typical shapes (k-means)."""
    out = dict(names=[], paths=[], common=[], backfield=[])
    for name, back in sorted({(r[2], r[3]) for r in rows}):
        mine = np.array([r[1] for r in rows if (r[2], r[3]) == (name, back)])
        k = max(1, min(8, len(mine) // per_shape))
        centers = mine[np.linspace(0, len(mine) - 1, k).astype(int)]
        for _ in range(20):
            group = ((mine[:, None] - centers[None]) ** 2).sum((2, 3)).argmin(1)
            centers = np.array(
                [mine[group == g].mean(0) if (group == g).any() else centers[g] for g in range(k)]
            )
        for g in range(k):
            if (group == g).any():
                out["names"].append(name)
                out["paths"].append((centers[g] * 10).round().astype(int).tolist())
                out["common"].append(int((group == g).sum()))
                out["backfield"].append(int(back))
    return out


class Trial:
    def __init__(self, book):
        self.names, self.backfield = book["names"], np.array(book["backfield"], bool)
        self.paths, self.common = np.array(book["paths"]) / 10, np.array(book["common"], float)


rows = []
for f in range(5):
    learned = Trial(build([r for r in real if fold[r[0]] != f]))
    for n, path, name, back, seen in real:
        if fold[n] != f:
            continue
        for now in (0, 5, 10, 15):
            if now >= seen:
                continue
            moved = path[: now + 1]
            guess = R.read_route(learned, moved, 1, back, 1.0)
            drift = (moved[-1] - moved[-4]) / 0.3 if now else np.zeros(2)
            named = guess.routes[0][0] == name, name in [r for r, _ in guess.routes[:2]]
            for h in (5, 10, 15, 20):
                if now + h <= seen:
                    truth = path[now + h]
                    miss = np.linalg.norm(guess.path[h] - truth)
                    rows.append(
                        (
                            now / 10,
                            h / 10,
                            miss,
                            np.linalg.norm(moved[-1] + drift * h / 10 - truth),
                            *named,
                        )
                    )
rows = pd.DataFrame(
    rows, columns=["after_snap", "ahead", "route", "straight", "named", "in_top_two"]
)
print("average miss in yards, on plays left out")
print(rows.groupby(["after_snap", "ahead"])[["route", "straight"]].mean().round(2).to_string())
print(rows.groupby("after_snap")[["named", "in_top_two"]].mean().round(2).to_string())
book = build(real)

# ---- run or pass -----------------------------------------------------------
times = [0.3, 0.6, 0.9, 1.2, 1.6]
y = np.array([p["passed"] for p in plays], float)
base = y.mean()


def fit_logistic(X, y, offset, strength):
    A, w = np.c_[X, np.ones(len(X))], np.zeros(X.shape[1] + 1)
    for _ in range(30):
        q = 1 / (1 + np.exp(-(A @ w + offset)))
        H = (A * (q * (1 - q))[:, None]).T @ A + np.diag([strength] * X.shape[1] + [1e-3])
        w -= np.linalg.solve(H, A.T @ (q - y) + np.r_[w[:-1] * strength, 0])
    return w


weights = []
for sec in times:
    k = round(sec * 10)
    X = [
        R.pass_features(
            p["off"][p["snap"] + k] - p["off"][p["snap"]] + rng.normal(0, 0.15, (11, 2)),
            p["off"][p["snap"]],
            p["roles"],
        )
        for p in plays
    ]
    ok = np.array([x is not None for x in X])
    X = np.array([x if x is not None else np.zeros(5) for x in X])
    off = np.full(len(y), np.log(base / (1 - base)))
    out = np.zeros(len(y))
    for f in range(5):
        a = ok & (fold != f)
        w = fit_logistic(X[a], y[a], off[a], 2.0)
        out[fold == f] = 1 / (1 + np.exp(-(np.c_[X, np.ones(len(X))][fold == f] @ w + off[0])))
    print(
        f"run or pass {sec} s after the snap: {((out > 0.5) == y)[ok].mean():.0%} right of {ok.sum()}, always pass {base:.0%}"
    )
    weights.append(fit_logistic(X[ok], y[ok], off[ok], 2.0))

# ---- the target ------------------------------------------------------------
cases, thrown = [], []
for p, f in zip(plays, fold):
    r = p["roles"]
    if p["target"] is None or p["throw"] is None or p["target"] not in r.runners:
        continue
    who = r.runners.index(p["target"])

    def moving(k):
        now, before = p["off"][k, r.runners], p["off"][k - 3, r.runners]
        return now, (now - before) / 0.3, p["dfn"][k], (p["dfn"][k] - p["dfn"][k - 3]) / 0.3

    for back in (0, 5, 10):  # tenths of a second before the throw
        if p["throw"] - back >= p["snap"] + 3:
            now, speed, d, d_speed = moving(p["throw"] - back)
            gaps = np.array([R.openness(a, v, d, d_speed) for a, v in zip(now, speed)])
            cases.append((f, back, gaps, who))
    for after in (2, 4, 6):
        k = p["throw"] + after
        now, speed, *_ = moving(k)
        seen = p["ball"][p["throw"] : k + 1]
        fit = R.thrown_to(np.arange(len(seen)) / 10, seen, now, speed)
        thrown.append((after / 10, fit.argmax() == who))


def loss(weight, chosen):
    return -sum(np.log(np.exp(weight * g)[k] / np.exp(weight * g).sum()) for _, _, g, k in chosen)


def best_weight(chosen):
    return min(np.arange(0, 1.5, 0.02), key=lambda w: loss(w, chosen))


got = []
for f in range(5):
    weight = best_weight([c for c in cases if c[0] != f])
    got += [
        (b / 10, (weight * g).argmax() == k, k in g.argsort()[-2:], 1 / len(g))
        for g_, b, g, k in cases
        if g_ == f
    ]
got = pd.DataFrame(got, columns=["before_throw", "first", "top_two", "guessing"])
print(got.groupby("before_throw").mean().round(2).to_string(), "\npasses:", len(thrown) // 3)
print("target from the ball's line, seconds after the throw")
print(pd.DataFrame(thrown, columns=["after", "right"]).groupby("after").mean().round(2).to_string())
json.dump(
    dict(
        book, pass_times=times, pass_weights=np.round(weights, 4).tolist(),
        open_weight=round(float(best_weight(cases)), 3),
    ),  # fmt: skip
    open("coordinator/data/play_reader.json", "w"),
    separators=(",", ":"),
)
print("open weight", best_weight(cases))
