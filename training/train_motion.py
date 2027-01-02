"""Learns where a player will be in half a second to a second and a half.

Uses the one full game of tracking data the NFL still publishes (Chiefs at Patriots,
September 7, 2017). Plays, not frames, are split, so test plays are never seen in training.
Inputs are only things the on-screen tracker can also measure, with its kind of noise added.
"""

import json
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from coordinator.motion import HORIZONS, PAST, motion_features  # noqa: E402

RATE = 10  # tracking frames a second
NOISE = 0.12  # yards of jitter, about what a drawn box has after smoothing

t = pd.read_csv("data/track/tracking_gameId_2017090700.csv", low_memory=False)
events = t.dropna(subset=["event"]).groupby(["playId", "event"])["frame.id"].first().unstack()
people = t[t.nflId.notna()]
rng = np.random.default_rng(0)
X, Y, V, plays = [], [], [], []
steps = [round(h * RATE) for h in HORIZONS]
for play, d in people.groupby("playId"):
    snap = events["ball_snap"].get(play)
    if pd.isna(snap):
        continue
    grid = d.pivot_table(index="frame.id", columns="nflId", values=["x", "y"]).dropna(axis=1)
    if grid["x"].shape[1] < 18:
        continue
    pos = np.stack([grid["x"].values, grid["y"].values], -1)
    first = int(snap - grid.index[0])
    seen = pos + rng.normal(0, NOISE, pos.shape)
    for f in range(max(PAST, first + 5), len(pos) - steps[-1], 3):
        past = seen[f - PAST : f + 1]
        features, frame, velocity = motion_features(past, 1 / RATE)
        ahead = np.stack([pos[f + s] - pos[f] for s in steps], 1)
        X.append(features)
        Y.append(np.einsum("nij,nhj->nhi", frame, ahead))
        V.append(np.einsum("nij,nj->ni", frame, velocity))
        plays += [play] * len(features)
X, Y, V, plays = np.concatenate(X), np.concatenate(Y), np.concatenate(V), np.array(plays)
ids = rng.permutation(np.unique(plays))
test = np.isin(plays, ids[: len(ids) // 4])
print(len(ids), "plays,", len(X), "player moments,", test.sum(), "held out")


def fit(rows, strength=30.0):
    mean, scale = X[rows].mean(0), X[rows].std(0) + 1e-6
    A = np.c_[(X[rows] - mean) / scale, np.ones(rows.sum())]
    penalty = strength * np.eye(A.shape[1])
    penalty[-1, -1] = 0
    W = np.linalg.solve(A.T @ A + penalty, A.T @ Y[rows].reshape(rows.sum(), -1))
    return mean, scale, W


def predict(model, rows):
    mean, scale, W = model
    A = np.c_[(X[rows] - mean) / scale, np.ones(rows.sum())]
    return (A @ W).reshape(-1, len(HORIZONS), 2)


model = fit(~test)
said = predict(model, test)
speed = np.linalg.norm(V[test], axis=1)
fast = speed > 2
for h, seconds in enumerate(HORIZONS):
    miss = np.linalg.norm(said[:, h] - Y[test][:, h], axis=1)
    straight = np.linalg.norm(V[test] * seconds - Y[test][:, h], axis=1)
    still = np.linalg.norm(Y[test][:, h], axis=1)
    print(
        f"{seconds}s ahead, median miss in yards: learned {np.median(miss):.2f},"
        f" straight line {np.median(straight):.2f}, standing still {np.median(still):.2f}"
        f" | running players: {np.median(miss[fast]):.2f} vs {np.median(straight[fast]):.2f}"
    )
# circles that should hold the player half and 80% of the time, by speed, from training plays
bands = [0, 1, 2.5, 4.5, 20]
train_said, train_speed = predict(model, ~test), np.linalg.norm(V[~test], axis=1)
miss = np.linalg.norm(train_said - Y[~test], axis=2)
radius = [
    np.percentile(miss[(train_speed >= a) & (train_speed < b)], [50, 80], axis=0).tolist()
    for a, b in zip(bands, bands[1:])
]
band = np.clip(np.digitize(speed, bands) - 1, 0, 3)
held = np.linalg.norm(said - Y[test], axis=2)
inside = [(held <= np.array(radius)[band, k]).mean().round(3) for k in (0, 1)]
print("held-out players inside the 50% and 80% circles:", inside)
mean, scale, W = fit(np.ones(len(X), bool))
saved = dict(
    horizons=HORIZONS,
    mean=mean.round(5).tolist(),
    scale=scale.round(5).tolist(),
    weights=W.round(5).tolist(),
    bands=bands,
    radius=np.round(radius, 3).tolist(),
)
with open("coordinator/data/motion.json", "w") as handle:
    json.dump(saved, handle)
