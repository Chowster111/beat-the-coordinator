"""Trains the files the live app needs. Tests on 2026 first, then refits on everything."""

from model import *
from feat import YRS, GR, read
import json
from lightgbm import LGBMRegressor

F = SIT + TEN + STR
b, state, det, M = data()
rng = np.random.default_rng(0)
b[VIS] = b[VIS].astype(float)


def mask(X):
    X = X.copy()
    u = rng.random(len(X))
    X.loc[u < 0.4, VIS] = np.nan
    for c in VIS:
        X.loc[(u >= 0.4) & (rng.random(len(X)) < 0.35), c] = np.nan
    return X


def fit(d):
    return clf(300).fit(pd.concat([mask(d[F + VIS]), mask(d[F + VIS])]), np.r_[d.ai, d.ai])


tr, te = b[b.season < 2026], b[b.season == 2026]
m = fit(tr)


def sc(X, n):
    p = m.predict_proba(X)
    k = (te.ai < 5).values
    y = te.ai.between(2, 4).values
    r = p[:, 2:5].sum(1) / p[:, :5].sum(1)
    print(
        n,
        "exact",
        round((p.argmax(1) == te.ai).mean(), 4),
        "run/pass",
        round(((r > 0.5) == y)[k].mean(), 4),
    )


X = te[F + VIS].copy()
sc(X, "all formation cues")
X1 = X.copy()
X1[["under", "box", "bf", "mot"]] = np.nan
sc(X1, "shotgun and tempo only")
X1[VIS] = np.nan
sc(X1, "no cues")
# expected points of a situation, for live grading
C = ["season", "ep", "down", "ydstogo", "yardline_100", "half_seconds_remaining", "goal_to_go"]
e = pd.concat(
    [pd.read_parquet(D + f"play_by_play_{y}.parquet", columns=C) for y in (2024, 2025, 2026)]
).dropna()
EF = C[2:6]
ep = LGBMRegressor(n_estimators=250, num_leaves=31, learning_rate=0.06, verbose=-1, n_jobs=4).fit(
    e[EF], e.ep
)
teams = {}
for t in b[b.season == 2026].posteam.unique():
    teams[t] = {k: float(cur[(t,)]) for k, (cur, mean) in state.items() if k != "qb_epa"}
h = pd.read_parquet(D + "play_by_play_2026.parquet")
h = h[h.week >= 11]
s = pd.read_parquet(D + "snap_counts_2026.parquet")
s = s[s.week >= 11]
s["g"] = s.position.map(GR)
s["pct"] = s[["offense_pct", "defense_pct"]].max(axis=1)
s = s[s.g.notna() & (s.pct > 0.1)]
ro = pd.read_parquet(D + "roster_weekly_2026.parquet")
W = ro.week.max()
now = ro[ro.week == W].drop_duplicates("pfr_id").set_index("pfr_id")
G2 = (
    ro.dropna(subset=["gsis_id"])
    .drop_duplicates("gsis_id", keep="last")
    .set_index("gsis_id")
    .full_name
)
P = {}
for t in teams:
    L = []
    for pid, w in s[s.team == t].groupby("pfr_player_id"):
        u = float(w.pct.mean())
        if u >= 0.35:
            st = now.status.get(pid) if now.team.get(pid) == t else "gone"
            L.append([w.player.iloc[-1], w.g.iloc[-1], round(u, 2), st != "ACT"])
    x = h[h.posteam == t]
    r = x[x.receiver_player_id.notna() & (x.play_type == "pass")]
    u = x[(x.play_type == "run") & x.rusher_player_id.notna()]
    on = set(ro[(ro.week == W) & (ro.team == t) & (ro.status == "ACT")].gsis_id)
    tab = lambda z, i, ex: sorted(
        [
            [
                G2.get(k, k),
                z[i.replace("_id", "_name")][w.index[-1]],
                len(w),
                round(float(w.epa.mean()), 2),
                round(100 * float(w[ex].mean())),
                k in on,
            ]
            for k, w in z.groupby(i)
        ],
        key=lambda q: -q[2],
    )[:8]
    P[t] = dict(
        line=L,
        rec=tab(r, "receiver_player_id", "complete_pass"),
        run=tab(u, "rusher_player_id", "success")[:5],
    )
qb, mean = state["qb_epa"]
Q = {G2[k[0]]: float(v) for k, v in qb.items() if k[0] in G2.index}
json.dump(
    dict(week=int(W), teams=teams, players=P, qb=Q, qb_new=float(mean - 0.08)),
    open("coordinator/data/teams.json", "w"),
)
import pickle

pickle.dump(
    dict(
        pred=fit(b).booster_.model_to_string(),
        ep=ep.booster_.model_to_string(),
        F=F,
        VIS=VIS,
        EF=EF,
        SIT=SIT,
        STR=STR,
        ridge=[
            (p[0].mean_.tolist(), p[0].scale_.tolist(), p[1].coef_.tolist(), float(p[1].intercept_))
            for p in Value("ridge").fit(b, b.ai, b.y).m
        ],
    ),
    open("coordinator/data/models.pkl", "wb"),
)
print(
    "week",
    W,
    P["CIN"]["line"][:3],
    P["CIN"]["rec"][:3],
    [x for x in P["BAL"]["line"] if x[3]],
    Q.get("Joe Burrow"),
    Q.get("Jacoby Brissett"),
)
