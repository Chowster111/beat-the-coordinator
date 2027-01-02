"""Receiver against defense: where a player is targeted, and what this defense gives up there. Man/zone splits come from 2023-25."""

import pandas as pd, numpy as np

D = "data/pbp/"
C = [
    "game_id",
    "play_id",
    "season",
    "week",
    "posteam",
    "defteam",
    "receiver_player_id",
    "receiver_player_name",
    "rusher_player_id",
    "rusher_player_name",
    "air_yards",
    "pass_location",
    "run_location",
    "run_gap",
    "epa",
    "play_type",
    "complete_pass",
    "qb_dropback",
    "yards_gained",
]


def zone(d):
    return np.where(d.air_yards < 5, 0, np.where(d.air_yards < 15, 1, 2)) * 3 + d.pass_location.map(
        {"left": 0, "middle": 1, "right": 2}
    )


def load(ys):
    d = pd.concat([pd.read_parquet(D + f"play_by_play_{y}.parquet", columns=C) for y in ys])
    t = d[d.receiver_player_id.notna() & d.air_yards.notna() & d.pass_location.notna()].copy()
    t["z"] = zone(t).astype(int)
    t["y"] = t.epa.clip(-5, 5)
    pos = (
        pd.concat(
            [
                pd.read_parquet(D + f"roster_weekly_{y}.parquet", columns=["gsis_id", "position"])
                for y in ys
            ]
        )
        .dropna()
        .drop_duplicates("gsis_id", keep="last")
        .set_index("gsis_id")
        .position
    )
    t["pos"] = t.receiver_player_id.map(pos).where(lambda s: s.isin(["WR", "TE", "RB"]), "WR")
    return d, t


class Match:
    def __init__(s, h, kr=120, kd=120, kp=150):
        """h: earlier targets"""
        lz = h.groupby("z").y.mean()
        s.lz = lz.reindex(range(9)).fillna(h.y.mean()).values
        s.mu = h.y.mean()
        r = h.y - s.lz[h.z]
        g = r.groupby(h.receiver_player_id).agg(["sum", "count"])
        s.rec = (g["sum"] / (g["count"] + kr)).to_dict()
        s.n = g["count"].to_dict()
        r2 = r - h.receiver_player_id.map(s.rec)
        g = r2.groupby([h.defteam, h.z]).agg(["sum", "count"])
        s.dz = (g["sum"] / (g["count"] + kd)).to_dict()
        g = r2.groupby([h.defteam, h.pos]).agg(["sum", "count"])
        s.dp = (g["sum"] / (g["count"] + kp)).to_dict()
        lm = h.z.value_counts(normalize=True).reindex(range(9)).fillna(0).values
        c = (
            h.groupby(["receiver_player_id", "z"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=range(9), fill_value=0)
        )
        s.mix = {i: (v + 15 * lm) / (v.sum() + 15) for i, v in zip(c.index, c.values)}
        s.lm = lm
        s.pos = (
            h.drop_duplicates("receiver_player_id", keep="last")
            .set_index("receiver_player_id")
            .pos.to_dict()
        )

    def edge(s, pid, de):
        """points per target versus an average defense, for this player's own target map"""
        m = s.mix.get(pid, s.lm)
        return float(
            sum(m[z] * s.dz.get((de, z), 0) for z in range(9))
            + s.dp.get((de, s.pos.get(pid, "WR")), 0)
        )

    def base(s, pid):
        return float(s.mix.get(pid, s.lm) @ s.lz + s.rec.get(pid, 0))


if __name__ == "__main__":
    _, t = load([2024, 2025, 2026])
    R = []
    for w in range(6, 17):
        h = t[(t.season == 2026) & (t.week < w) | (t.season == 2025)]
        d = t[(t.season == 2026) & (t.week < w)]
        x = t[(t.season == 2026) & (t.week == w)]
        M = Match(h)
        # defense effects from this season only
        N = Match(d)
        M.dz, M.dp = N.dz, N.dp
        R.append(
            pd.DataFrame(
                dict(
                    y=x.y,
                    b=[M.base(i) for i in x.receiver_player_id],
                    e=[M.edge(i, k) for i, k in zip(x.receiver_player_id, x.defteam)],
                    g=x.game_id,
                    rid=x.receiver_player_id,
                )
            )
        )
    R = pd.concat(R)
    print(
        "targets",
        len(R),
        "corr player",
        R.y.corr(R.b).round(4),
        "corr edge",
        R.y.corr(R.e).round(4),
        "player+edge",
        R.y.corr(R.b + R.e).round(4),
        "edge sd",
        R.e.std().round(3),
    )
    q = pd.qcut(R.e, 4, labels=False)
    k = R.groupby(q).y.agg(["mean", "count", "std"])
    k["se"] = k["std"] / np.sqrt(k["count"])
    print(k.round(3))
    X = np.c_[np.ones(len(R)), R.b, R.e]
    be = np.linalg.lstsq(X, R.y, rcond=None)[0]
    print("slopes", be.round(2))
    # man/zone: does a receiver's own split repeat?
    p = pd.concat(
        [
            pd.read_parquet(
                D + f"pbp_participation_{y}.parquet",
                columns=[
                    "nflverse_game_id",
                    "play_id",
                    "route",
                    "defense_man_zone_type",
                    "defense_coverage_type",
                ],
            )
            for y in (2023, 2024, 2025)
        ]
    )
    _, u = load([2023, 2024, 2025])
    u = u.merge(p, left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "play_id"])
    u["man"] = u.defense_man_zone_type.map({"MAN_COVERAGE": 1, "ZONE_COVERAGE": 0})
    u = u.dropna(subset=["man"])
    s = u.groupby(["receiver_player_id", "season", "man"]).y.agg(["mean", "count"]).unstack()
    ok = (s["count"] >= 20).all(axis=1)
    dd = (s["mean"][1] - s["mean"][0])[ok].unstack()
    print(
        "man-zone split year to year corr",
        pd.concat(
            [
                dd[2023].rename("a").to_frame().join(dd[2024].rename("b")),
                dd[2024].rename("a").to_frame().join(dd[2025].rename("b")),
            ]
        )
        .dropna()
        .corr()
        .iloc[0, 1]
        .round(3),
        len(dd),
    )
