"""Files the live app needs beyond the models: pool of similar plays, every team's lineup order, jerseys and matchup numbers."""

from sim import *
import guard

W = int(pd.read_parquet(D + "roster_weekly_2026.parquet", columns=["week"]).week.max())
b, *_ = data()
B = pool(b)
np.savez_compressed(
    "coordinator/data/pool.npz",
    **{
        c: B[c].values.astype(np.int16)
        for c in ("ai", "down", "ydstogo", "yardline_100", "gain", "air", "side", "r")
    }
)
s = pd.read_parquet(D + "snap_counts_2026.parquet")
s = s[(s.week < W) & (s.week >= W - 6)]
s["g"] = s.position.map(GR)
s = s[s.g.notna()]
s["pct"] = s[["offense_pct", "defense_pct"]].max(axis=1)
s = s[s.pct > 0.05]
ro = pd.read_parquet(D + "roster_weekly_2026.parquet")
ro = ro[(ro.week == W) & (ro.status == "ACT")].drop_duplicates("gsis_id")
teams = sorted(ro.team.unique())
R, base = routes()
_, t = load([2025, 2026])
M = Match(t)
N = Match(t[t.season == 2026])
M.dz, M.dp = N.dz, N.dp
d = guard.load()
K, lg = guard.fit(d)
G = guard.rate(d, K, lg)
sg = {i: w for i, w in s.groupby("pfr_player_id")}
out = {}
for tm in teams:
    q = []
    for r in ro[ro.team == tm].itertuples():
        g = GR.get(r.position)
        g = g if isinstance(g, str) else None
        if g is None:
            continue
        w = sg.get(r.pfr_id)
        j = int(r.jersey_number) if pd.notna(r.jersey_number) else 0
        u = float(w.pct.mean()) * min(1, len(w) / 3) if w is not None else 0
        z = dict(
            n=r.full_name,
            j=j,
            p=(w.position.iloc[-1] if w is not None else r.position),
            g=w.g.iloc[-1] if w is not None else g,
            u=round(u, 2),
        )
        if z["p"] in ("WR", "TE", "RB", "FB", "HB"):
            pos = "RB" if z["p"] in ("RB", "FB", "HB") else z["p"]
            v = R.get(r.gsis_id, np.zeros(13)) + 12 * base[pos]
            z["r"] = [round(float(x), 3) for x in v / v.sum()]
            z["b"] = round(0.85 * M.base(r.gsis_id), 2)
            z["e"] = {o: round(0.43 * M.edge(r.gsis_id, o), 3) for o in teams if o != tm}
        elif z["g"] in ("lb", "db"):
            z["c"] = G.get(r.pfr_id, dict(e=0, a=None, n=0))
        q.append(z)
    out[tm] = sorted(q, key=lambda z: -z["u"])
json.dump(
    dict(week=W, routes=RT, teams=out),
    open("coordinator/data/lineups.json", "w"),
    separators=(",", ":"),
    allow_nan=False,
)
print(W, len(teams), len(B), {k: len(v) for k, v in list(out.items())[:4]})
