"""Pools of similar real plays, expected lineups, routes and matchup edges, for the play simulator."""

from model import *
from match import Match, load
from feat import GR, YRS
import json, re


def pool(b):
    d = pd.read_parquet(D + "play_by_play_2026.parquet", columns=["season"]).head(0)
    ex = pd.concat(
        [
            pd.read_parquet(
                D + f"play_by_play_{y}.parquet",
                columns=[
                    "game_id",
                    "play_id",
                    "pass_location",
                    "interception",
                    "fumble_lost",
                    "touchdown",
                    "return_touchdown",
                    "complete_pass",
                ],
            )
            for y in range(2022, 2027)
        ]
    ).rename(columns={"complete_pass": "cp", "touchdown": "tdx"})
    b = b.merge(ex, on=["game_id", "play_id"], how="left")
    b = b[b.ai < 5]
    # result: 0 catch 1 incomplete 2 interception 3 sack 4 scramble 5 run 6 fumble lost
    b["r"] = np.select(
        [
            b.interception == 1,
            b.fumble_lost == 1,
            b.sack == 1,
            b.qb_scramble == 1,
            (b.qb_dropback == 1) & (b.cp == 1),
            b.qb_dropback == 1,
        ],
        [2, 6, 3, 4, 0, 1],
        5,
    )
    b["air"] = b.air_yards.fillna(0).clip(-9, 60)
    b["side"] = (
        b.pass_location.fillna(b.run_location).map({"left": -1, "middle": 0, "right": 1}).fillna(0)
    )
    b["gain"] = b.yards_gained.fillna(0)
    return b[
        [
            "season",
            "game_id",
            "ai",
            "down",
            "ydstogo",
            "yardline_100",
            "gain",
            "air",
            "side",
            "r",
            "y",
        ]
    ].reset_index(drop=True)


class Pool:
    def __init__(s, b):
        s.g = {}
        for a, d in b.groupby("ai"):
            s.g[a] = (
                np.c_[d.down, np.log(d.ydstogo.clip(1, 25)), d.yardline_100].astype(float),
                d[["gain", "air", "side", "r"]].values.astype(int),
            )

    def near(s, a, dn, yd, y, k=300):
        X, V = s.g[a]
        q = (
            np.abs(X[:, 0] - dn) * np.where((dn < 3) & (X[:, 0] < 3), 0.5, 1.2)
            + np.abs(X[:, 1] - np.log(max(1, min(yd, 25)))) * 1.1
            + np.abs(X[:, 2] - y) / np.where(y <= 20, 8, 35)
        )
        V = V[np.argpartition(q, k)[:k]].copy()
        V[:, 0] = np.minimum(V[:, 0], y)
        return V

    def sim(s, a, dn, yd, y, rng, n=36):
        V = s.near(a, dn, yd, y)
        live = ~np.isin(V[:, 3], [2, 6])
        out = dict(
            m=round(float(np.mean(np.where(live, V[:, 0], 0))), 1),
            f=round(100 * float(((V[:, 0] >= yd) & live).mean())),
            t=round(100 * float(((V[:, 0] >= y) & live).mean())),
            x=round(100 * float((~live).mean())),
            q=[int(v) for v in np.percentile(V[:, 0], [10, 50, 90])],
        )
        out["b"] = [round(100 * float((V[:, 3] == r).mean()), 1) for r in (1, 3, 2, 6)]
        out["s"] = V[rng.permutation(len(V))[:n]].reshape(-1).tolist()
        return out


RT = [
    "CORNER",
    "DEEP OUT",
    "GO",
    "HITCH/CURL",
    "IN/DIG",
    "POST",
    "QUICK OUT",
    "SCREEN",
    "SHALLOW CROSS/DRAG",
    "SLANT",
    "SWING",
    "TEXAS/ANGLE",
    "WHEEL",
]


def routes():
    p = pd.concat(
        [
            pd.read_parquet(
                D + f"pbp_participation_{y}.parquet",
                columns=["nflverse_game_id", "play_id", "route"],
            )
            for y in (2023, 2024, 2025)
        ]
    )
    p = p[p.route.isin(RT)]
    _, u = load([2023, 2024, 2025])
    u = u.merge(p, left_on=["game_id", "play_id"], right_on=["nflverse_game_id", "play_id"])
    u["ri"] = u.route.map({r: i for i, r in enumerate(RT)})
    c = (
        u.groupby(["receiver_player_id", "ri"])
        .size()
        .unstack(fill_value=0)
        .reindex(columns=range(13), fill_value=0)
    )
    base = {k: np.bincount(v.ri, minlength=13) / len(v) for k, v in u.groupby("pos")}
    return {i: v for i, v in zip(c.index, c.values)}, base


SL = {"T": 0, "LT": 0, "RT": 0, "OT": 0, "G": 1, "LG": 1, "RG": 1, "OG": 1, "C": 2, "OL": 1}


def lineups(week, teams, extra_out=None):
    """Expected 11 on each side from the last six weeks of snaps, minus players not active."""
    s = pd.read_parquet(D + "snap_counts_2026.parquet")
    s = s[(s.week < week) & (s.week >= week - 6)]
    s["g"] = s.position.map(GR)
    s = s[s.g.notna()]
    s["pct"] = s[["offense_pct", "defense_pct"]].max(axis=1)
    s = s[s.pct > 0.1]
    ro = pd.read_parquet(D + "roster_weekly_2026.parquet")
    now = (
        ro[ro.week == week].dropna(subset=["pfr_id"]).drop_duplicates("pfr_id").set_index("pfr_id")
    )
    M, det = None, None
    j = pd.read_parquet(D + "injuries_2026.parquet")
    bad = set(j[(j.week == week) & j.report_status.isin(["Out", "Doubtful"])].gsis_id)
    out = {}
    for t in teams:
        q = []
        for pid, w in s[s.team == t].groupby("pfr_player_id"):
            if (
                pid in now.index
                and now.team[pid] == t
                and now.status[pid] == "ACT"
                and now.gsis_id[pid] not in bad
                and w.player.iloc[-1] not in (extra_out or {}).get(t, ())
            ):
                r = now.loc[pid]
                q.append(
                    dict(
                        n=w.player.iloc[-1],
                        g=w.g.iloc[-1],
                        p=w.position.iloc[-1],
                        u=float(w.pct.mean()) * min(1, len(w) / 3),
                        j=int(r.jersey_number) if pd.notna(r.jersey_number) else 0,
                        id=r.gsis_id,
                    )
                )
        q.sort(key=lambda z: -z["u"])
        use = set()

        def take(f, n):
            o = [z for z in q if f(z) and z["n"] not in use][:n]
            use.update(z["n"] for z in o)
            return [[z["n"], z["j"], z["p"], round(z["u"], 2), z["id"]] for z in o]

        o = dict(
            ol=take(lambda z: z["g"] == "ol", 5),
            qb=take(lambda z: z["g"] == "qb", 1),
            rb=take(lambda z: z["g"] == "rb", 1),
            te=take(lambda z: z["p"] == "TE", 1),
            wr=take(lambda z: z["p"] == "WR", 3),
        )
        o["te2"] = take(lambda z: z["p"] == "TE", 1)
        o["cb"] = take(lambda z: z["p"] in ("CB", "DB"), 3)
        o["s"] = take(lambda z: z["p"] in ("S", "FS", "SS", "SAF"), 2)
        o["dl"] = take(lambda z: z["g"] == "dl", 4)
        o["lb"] = take(lambda z: z["g"] == "lb", 2)
        if len(o["dl"]) < 4:
            o["dl"] += take(lambda z: z["g"] == "lb", 4 - len(o["dl"]))
        if len(o["cb"]) < 3:
            o["cb"] += take(lambda z: z["g"] == "db", 3 - len(o["cb"]))
        if len(o["lb"]) < 2:
            o["lb"] += take(lambda z: z["g"] in ("db", "dl"), 2 - len(o["lb"]))
        out[t] = o
    return out


if __name__ == "__main__":
    b, *_ = data()
    B = pool(b)
    tr = B[B.season < 2026]
    te = B[B.season == 2026].sample(3000, random_state=1)
    S = Pool(tr)
    lo = []
    for r in te.itertuples():
        V = S.near(r.ai, r.down, r.ydstogo, r.yardline_100)
        lo.append(
            (
                np.mean(V[:, 0]),
                (np.isin(V[:, 3], [0, 1, 4, 5, 3]) & (V[:, 0] >= r.ydstogo)).mean(),
                *np.percentile(V[:, 0], [10, 90]),
            )
        )
    lo = np.array(lo)
    g = te.gain.values
    ok = ~te.r.isin([2, 6]).values
    print(
        "mean gain real",
        g.mean().round(2),
        "sim",
        lo[:, 0].mean().round(2),
        "first down real",
        ((g >= te.ydstogo) & ok).mean().round(3),
        "sim",
        lo[:, 1].mean().round(3),
        "inside 80 band",
        ((g >= lo[:, 2]) & (g <= lo[:, 3])).mean().round(3),
    )
    fd = (g >= te.ydstogo) & ok
    c = pd.qcut(lo[:, 1], 5, labels=False, duplicates="drop")
    print(pd.DataFrame(dict(s=lo[:, 1], r=fd)).groupby(c).mean().round(3))
    d = json.load(open("coordinator/web/game.json"))
    rng = np.random.default_rng(0)
    for p in d["plays"]:
        p["sim"] = {
            i: S.sim(i, p["dn"], p["yd"], p["y"], rng) for i in range(5) if p["k"][i] or i == p["a"]
        }
    L = lineups(16, ["NYG", "DET"])
    R, base = routes()
    _, t = load([2025, 2026])
    h = t[(t.season == 2025) | (t.week < 16)]
    M = Match(h)
    N = Match(h[h.season == 2026])
    M.dz, M.dp = N.dz, N.dp
    ids = {}
    for tm, o in L.items():
        de = "DET" if tm == "NYG" else "NYG"
        for k in ("wr", "te", "rb"):
            for z in o[k]:
                pid = z[4]
                pos = k.upper()
                v = R.get(pid, np.zeros(13)) + 12 * base[pos]
                z[4] = dict(
                    r=[round(float(x), 3) for x in v / v.sum()],
                    b=round(0.85 * M.base(pid), 2),
                    e=round(0.43 * M.edge(pid, de), 3),
                )
        for k in ("ol", "qb", "te2", "cb", "s", "dl", "lb"):
            for z in o[k]:
                z[4] = None
    d["L"] = L
    d["routes"] = RT
    json.dump(d, open("coordinator/web/game.json", "w"), separators=(",", ":"), allow_nan=False)
    for tm, o in L.items():
        print(
            tm,
            {k: [(z[0], z[1]) for z in v] for k, v in o.items()},
            [(z[0], z[4]["b"], z[4]["e"]) for k in ("wr", "te", "rb") for z in o[k]],
        )
