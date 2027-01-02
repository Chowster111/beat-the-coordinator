"""Defender coverage ratings: yards allowed per target, shrunk hard because the stat barely repeats from year to year."""

import pandas as pd, numpy as np, json, sys

D = "data/pbp/"


def load():
    d = pd.concat([pd.read_parquet(D + f"adv_def_{y}.parquet") for y in (2023, 2024, 2025, 2026)])
    d["yd"] = d.def_yards_allowed.fillna(0)
    return d


def fit(d):
    """returns shrink weight K and points per yard, learned on earlier games only"""
    lg = d.yd.sum() / d.def_targets.sum()
    g = d.groupby(["pfr_player_id", "season"])[["yd", "def_targets"]].sum()
    g = g[g.def_targets >= 20].reset_index()
    n = g.merge(g.assign(season=g.season - 1), on=["pfr_player_id", "season"], suffixes=("", "2"))
    best = min(
        range(50, 1500, 50),
        key=lambda K: np.average(
            ((n.yd2 / n.def_targets2) - lg - (n.yd - lg * n.def_targets) / (n.def_targets + K))
            ** 2,
            weights=n.def_targets2,
        ),
    )
    return best, lg


def rate(d, K, lg, ppy=0.09):
    g = d.assign(w=np.where(d.season == d.season.max(), 1, 0.5))
    g = g.assign(a=g.w * g.yd, b=g.w * g.def_targets).groupby("pfr_player_id")[["a", "b"]].sum()
    cur = d[d.season == d.season.max()].groupby("pfr_player_id")[["yd", "def_targets"]].sum()
    e = (g.a - lg * g.b) / (g.b + K) * ppy
    return {
        i: dict(
            e=round(float(e[i]), 3),
            a=(
                round(float(cur.yd.get(i, 0) / cur.def_targets[i]), 1)
                if cur.def_targets.get(i, 0) >= 10
                else None
            ),
            n=int(cur.def_targets.get(i, 0)),
        )
        for i in e.index
    }


if __name__ == "__main__":
    d = load()
    h = d[(d.season < 2026) | (d.week < 9)]
    K, lg = fit(d[d.season < 2026])
    r = rate(h, K, lg)
    x = d[(d.season == 2026) & (d.week >= 9) & (d.def_targets > 0)]
    x = x[x.pfr_player_id.isin(r)]
    e = x.pfr_player_id.map(lambda i: r[i]["e"])
    y = x.yd / x.def_targets
    m = lambda v: np.average(v, weights=x.def_targets)
    q = pd.qcut(e, 3, labels=False, duplicates="drop")
    print("K", K, "league ypt", round(lg, 2), "targets", x.def_targets.sum())
    print(
        "yards per target allowed later, best to worst third",
        [round(x.yd[q == k].sum() / x.def_targets[q == k].sum(), 2) for k in range(3)],
        "corr",
        np.corrcoef(e, y)[0, 1].round(3),
        "effect sd",
        e.std().round(3),
    )
    p = pd.concat(
        [
            pd.read_parquet(
                D + f"play_by_play_{y}.parquet",
                columns=["epa", "yards_gained", "receiver_player_id", "air_yards"],
            )
            for y in (2024, 2025)
        ]
    ).dropna()
    print("points per yard on targets", np.polyfit(p.yards_gained, p.epa, 1)[0].round(3))
    R = rate(d[(d.season < 2026) | (d.week < 16)], K, lg)
    ro = pd.read_parquet(D + "roster_weekly_2026.parquet")
    n2 = {(t, n): i for t, n, i in zip(ro.team, ro.full_name, ro.pfr_id) if isinstance(i, str)}
    sn = pd.read_parquet(D + "snap_counts_2026.parquet")
    n2.update({(t, n): i for t, n, i in zip(sn.team, sn.player, sn.pfr_player_id)})
    G = json.load(open("coordinator/web/game.json"))
    for t, o in G["L"].items():
        for k in ("cb", "s", "lb"):
            for z in o[k]:
                z[4] = R.get(n2.get((t, z[0])), dict(e=0, a=None, n=0))
        print(t, [(z[0], z[4]) for k in ("cb", "s", "lb") for z in o[k]])
    json.dump(G, open("coordinator/web/game.json", "w"), separators=(",", ":"), allow_nan=False)
