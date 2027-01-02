"""Fits the live play reader (coordinator/routes.py) on real NFL player tracking.

Uses Chiefs at Patriots, September 7, 2017, the one game the NFL still publishes. Every
score printed is for plays left out of the fitting (five-fold).
"""

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from coordinator import routes as R  # noqa: E402
from tracked_plays import fold, plays, rng  # noqa: E402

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

# ---- the target, once the ball is in the air ---------------------------------
# Before that, see coordinator/targets.py and training/train_targets.py.
thrown = []
for p in plays:
    r = p["roles"]
    if p["target"] is None or p["throw"] is None or p["target"] not in r.runners:
        continue
    who = r.runners.index(p["target"])
    for after in (2, 4, 6):
        k = p["throw"] + after
        now, before = p["off"][k, r.runners], p["off"][k - 3, r.runners]
        seen = p["ball"][p["throw"] : k + 1]
        fit = R.thrown_to(np.arange(len(seen)) / 10, seen, now, (now - before) / 0.3)
        thrown.append((after / 10, fit.argmax() == who))
print("target from the ball's line, seconds after the throw")
print(pd.DataFrame(thrown, columns=["after", "right"]).groupby("after").mean().round(2).to_string())
json.dump(
    dict(
        pass_times=times, pass_weights=np.round(weights, 4).tolist(),
    ),  # fmt: skip
    open("coordinator/data/play_reader.json", "w"),
    separators=(",", ":"),
)
