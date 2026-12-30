"""Builds one row per offensive call, using only what was known before that snap."""

import pandas as pd, numpy as np

D = "data/pbp/"
YRS = range(2021, 2027)
CALLS = [
    "Inside run",
    "Outside run",
    "Short pass",
    "Medium pass",
    "Deep pass",
    "Field goal",
    "Punt",
]
C = [
    "game_id",
    "play_id",
    "season",
    "week",
    "game_date",
    "posteam",
    "defteam",
    "home_team",
    "qtr",
    "down",
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "shotgun",
    "no_huddle",
    "play_type",
    "qb_dropback",
    "qb_kneel",
    "qb_spike",
    "qb_scramble",
    "sack",
    "air_yards",
    "run_location",
    "run_gap",
    "epa",
    "wpa",
    "wp",
    "spread_line",
    "total_line",
    "roof",
    "wind",
    "temp",
    "xpass",
    "passer_player_id",
    "passer_player_name",
    "receiver_player_id",
    "receiver_player_name",
    "rusher_player_id",
    "rusher_player_name",
    "desc",
    "time",
    "order_sequence",
    "two_point_attempt",
    "complete_pass",
    "yards_gained",
    "success",
    "posteam_score",
    "defteam_score",
    "away_team",
    "touchdown",
]


def read():
    return pd.concat(
        [pd.read_parquet(D + f"play_by_play_{y}.parquet", columns=C) for y in YRS],
        ignore_index=True,
    )


def call(b):
    o = np.full(len(b), None, object)
    r = (b.play_type == "run") & (b.qb_dropback != 1)
    o[r & (b.run_gap.isin(["end", "tackle"]))] = "Outside run"
    o[r & ~b.run_gap.isin(["end", "tackle"])] = "Inside run"
    p = b.qb_dropback == 1
    a = b.air_yards
    o[p & (a < 5)] = "Short pass"
    o[p & (a >= 5) & (a < 15)] = "Medium pass"
    o[p & (a >= 15)] = "Deep pass"
    o[p & a.isna()] = "Dropback"  # sack or scramble: the intended throw is unknown
    o[b.play_type == "field_goal"] = "Field goal"
    o[b.play_type == "punt"] = "Punt"
    return o


GR = {
    "QB": "qb",
    "T": "ol",
    "G": "ol",
    "C": "ol",
    "OL": "ol",
    "OT": "ol",
    "OG": "ol",
    "WR": "rec",
    "TE": "rec",
    "RB": "rb",
    "FB": "rb",
    "HB": "rb",
    "DE": "dl",
    "DT": "dl",
    "NT": "dl",
    "DL": "dl",
    "LB": "lb",
    "OLB": "lb",
    "ILB": "lb",
    "MLB": "lb",
    "CB": "db",
    "S": "db",
    "DB": "db",
    "FS": "db",
    "SS": "db",
    "SAF": "db",
}


def missing():
    """Share of each unit's recent snaps that belongs to players ruled out or inactive this week."""
    s = pd.concat([pd.read_parquet(D + f"snap_counts_{y}.parquet") for y in YRS])
    r = pd.concat(
        [
            pd.read_parquet(
                D + f"roster_weekly_{y}.parquet",
                columns=[
                    "season",
                    "week",
                    "team",
                    "status",
                    "gsis_id",
                    "pfr_id",
                    "full_name",
                    "position",
                ],
            )
            for y in YRS
        ]
    )
    j = pd.concat(
        [
            pd.read_parquet(
                D + f"injuries_{y}.parquet",
                columns=[
                    "season",
                    "week",
                    "team",
                    "gsis_id",
                    "report_status",
                    "report_primary_injury",
                ],
            )
            for y in YRS
        ]
    )
    s["g"] = s.position.map(GR)
    s = s[s.g.notna()]
    s["pct"] = s[["offense_pct", "defense_pct"]].max(axis=1)
    out = {}
    r = r.merge(
        j.drop_duplicates(["season", "week", "team", "gsis_id"]),
        on=["season", "week", "team", "gsis_id"],
        how="left",
    )
    r["off"] = (~r.status.isin(["ACT"])) | r.report_status.isin(["Out", "Doubtful"])
    off = {
        k: dict(zip(v.pfr_id, v.off))
        for k, v in r[r.pfr_id.notna()].groupby(["season", "week", "team"])
    }
    det = {}
    for (y, t), d in s.groupby(["season", "team"]):
        P = d.pivot_table(index="pfr_player_id", columns="week", values="pct", aggfunc="max")
        gg = d.drop_duplicates("pfr_player_id").set_index("pfr_player_id")
        wk = sorted(P.columns)
        for w in sorted({k[1] for k in off if k[0] == y and k[2] == t}):
            past = [x for x in wk if x < w][-6:]
            if not past:
                continue
            q = P[past]
            u = q.where(q > 0.1).mean(axis=1).fillna(0) * (q.notna().sum(axis=1) > 0)
            o = off[(y, w, t)]
            # a player missing from the weekly roster is gone (cut, traded or on another list)
            m = pd.Series({i: (o.get(i, True)) for i in u.index})
            row = {}
            for g in set(GR.values()):
                k = u.index[(gg.g.reindex(u.index) == g) & (u >= 0.35)]
                row[g] = float(u[k][m[k].astype(bool)].sum())
            out[(y, w, t)] = row
            det[(y, w, t)] = [
                (gg.player[i], gg.g[i], round(float(u[i]), 2))
                for i in u.index
                if m[i] and u[i] >= 0.35
            ]
    M = pd.DataFrame.from_dict(out, orient="index")
    M.index = pd.MultiIndex.from_tuples(M.index, names=["season", "week", "team"])
    return M, det


def roll(df, keys, val, n0, mean, half=400):
    """Shrunken, decayed average of earlier GAMES only."""
    g = (
        df.groupby(keys + ["season", "week", "game_id"])[val]
        .agg(["sum", "count"])
        .reset_index()
        .sort_values(["season", "week"])
    )
    a = np.zeros(len(g))
    cur = {}
    res = []
    for k, s, c in zip(zip(*[g[x] for x in keys]), g["sum"], g["count"]):
        S, N = cur.get(k, (0.0, 0.0))
        res.append((S + n0 * mean) / (N + n0))
        f = 0.5 ** (c / half)
        cur[k] = (S * f + s, N * f + c)
    g["v"] = res
    return g.set_index(keys + ["game_id"]).v, {
        k: (S + n0 * mean) / (N + n0) for k, (S, N) in cur.items()
    }


def build():
    b = read()
    b["call"] = call(b)
    b = b[
        b.call.notna()
        & b.down.notna()
        & b.posteam.notna()
        & (b.two_point_attempt != 1)
        & b.epa.notna()
        & (b.qb_kneel != 1)
        & (b.qb_spike != 1)
    ].copy()
    b = b.sort_values(["season", "week", "game_id", "order_sequence", "play_id"]).reset_index(
        drop=True
    )
    M, det = missing()
    sc = b[~b.call.isin(["Field goal", "Punt"])]
    ps = sc[sc.qb_dropback == 1]
    ru = sc[sc.qb_dropback != 1]
    state = {}

    def put(name, src, key, val, n0, to=None, half=400):
        mean = float(src[val].mean())
        s, cur = roll(src.dropna(subset=[key]), [key], val, n0, mean, half)
        to = to or key
        ix = pd.MultiIndex.from_arrays([b[to], b.game_id])
        v = s.reindex(ix).values
        b[name] = (
            pd.Series(v, index=b.index).fillna(mean) if to != "qb" else pd.Series(v, index=b.index)
        )
        state[name] = (cur, mean)

    sc = sc.assign(poe=sc.qb_dropback - sc.xpass)
    ps = ps.assign(deep=(ps.air_yards >= 15) * 1.0, shortp=(ps.air_yards < 5) * 1.0)
    ru = ru.assign(ins=(ru.call == "Inside run") * 1.0)
    put("off_poe", sc.dropna(subset=["poe"]), "posteam", "poe", 150, half=350)
    put("def_poe", sc.dropna(subset=["poe"]), "defteam", "poe", 300)
    put("off_pass", ps, "posteam", "epa", 150)
    put("def_pass", ps, "defteam", "epa", 200)
    put("off_run", ru, "posteam", "epa", 150)
    put("def_run", ru, "defteam", "epa", 200)
    put("off_deep", ps, "posteam", "deep", 150)
    put("off_short", ps, "posteam", "shortp", 150)
    put("off_ins", ru, "posteam", "ins", 150)
    put("def_deep", ps, "defteam", "deep", 200)
    # quarterback this game: the first passer of the game for that team (known at kickoff)
    fp = (
        b[b.passer_player_id.notna()]
        .drop_duplicates(["game_id", "posteam"])
        .set_index(["game_id", "posteam"])
    )
    b["qb"] = fp.passer_player_id.reindex(pd.MultiIndex.from_arrays([b.game_id, b.posteam])).values
    b["qb_name"] = fp.passer_player_name.reindex(
        pd.MultiIndex.from_arrays([b.game_id, b.posteam])
    ).values
    put("qb_epa", ps, "passer_player_id", "epa", 150, to="qb", half=600)
    b["qb_epa"] = b.qb_epa.fillna(ps.epa.mean() - 0.08)
    for side, t in (("o", "posteam"), ("d", "defteam")):
        ix = pd.MultiIndex.from_arrays([b.season, b.week, b[t]])
        for g in (["ol", "rec", "rb"] if side == "o" else ["dl", "lb", "db"]):
            b[f"miss_{g}"] = M[g].reindex(ix).fillna(0).values
    # what has happened so far in this game, for this offense
    k = [b.game_id, b.posteam]
    isp = (b.qb_dropback == 1) * 1.0
    scr = (~b.call.isin(["Field goal", "Punt"])) * 1.0
    e = (isp - b.xpass.fillna(isp.mean())) * scr
    b["g_poe"] = (e.groupby(k).cumsum() - e) / (scr.groupby(k).cumsum() - scr + 12)
    for nm, mask in (("g_pass", isp * scr), ("g_run", (1 - isp) * scr)):
        v = b.epa * mask
        b[nm] = (v.groupby(k).cumsum() - v) / (mask.groupby(k).cumsum() - mask + 12)
    b["prev_pass"] = isp.groupby(k).shift(1).fillna(0.5)
    b["prev_epa"] = b.epa.groupby(k).shift(1).fillna(0).clip(-4, 4)
    b["prev2"] = isp.groupby(k).shift(2).fillna(0.5)
    b["home"] = (b.posteam == b.home_team) * 1
    b["spread"] = np.where(b.home == 1, b.spread_line, -b.spread_line)
    b["dome"] = b.roof.isin(["dome", "closed"]) * 1
    b["wind"] = b.wind.fillna(0) * (1 - b.dome)
    b["half"] = np.where(b.qtr <= 2, 1, 2)
    return b, state, det, M


SIT = [
    "down",
    "ydstogo",
    "yardline_100",
    "goal_to_go",
    "game_seconds_remaining",
    "half_seconds_remaining",
    "score_differential",
    "posteam_timeouts_remaining",
    "defteam_timeouts_remaining",
    "half",
    "spread",
    "total_line",
    "home",
    "dome",
    "wind",
]
TEN = [
    "off_poe",
    "def_poe",
    "off_deep",
    "off_short",
    "off_ins",
    "def_deep",
    "g_poe",
    "prev_pass",
    "prev2",
    "prev_epa",
]
STR = [
    "off_pass",
    "def_pass",
    "off_run",
    "def_run",
    "qb_epa",
    "g_pass",
    "g_run",
    "miss_ol",
    "miss_rec",
    "miss_rb",
    "miss_dl",
    "miss_lb",
    "miss_db",
]
if __name__ == "__main__":
    import pickle, time

    t = time.time()
    b, s, det, M = build()
    pickle.dump((b, s, det, M), open("data/features.pkl", "wb"))
    print(len(b), round(time.time() - t), b.call.value_counts(normalize=True).round(3).to_dict())
    print(b[TEN + STR].describe().T[["mean", "std", "min", "max"]].round(3).to_string())
    print(b.groupby(["season", "call"]).epa.mean().unstack().round(3).to_string())
    print(
        det.get((2026, 16, "DET")),
        "\n",
        {k: v for k, v in det.items() if k[0] == 2026 and k[1] == 17 and k[2] in ("BAL", "CIN")},
    )
