"""Trains the files the live app needs. Tests on 2026 first, then refits on everything."""

from model import *
from feat import YRS, GR, read
import json
import sys

sys.path.insert(0, ".")
from coordinator.habits import FEATURES  # noqa: E402
from habit_rates import add_last_call, add_rates  # noqa: E402
from lightgbm import LGBMRegressor

b, state, det, M = data()
b[VIS] = b[VIS].astype(float)
habits = add_rates(b)
add_last_call(b)
F = SIT + TEN + STR + ["last_call", "last_down"]
SHOWS = [f for f in FEATURES if f.startswith(("by_look", "by_caller_look", "by_caller_gun"))]
SHOWS += [f for f in FEATURES if f.startswith(("by_team_look", "by_defense_look"))]
SHOWS += [f"by_{who}_{what}" for who in ("caller", "team") for what in ("inside", "screen", "fake")]


def seen(d, how):
    """The plays as the app knows them: with no look at the formation, with shotgun or not,
    with what it counts on video, or with everything."""
    X = d[F + VIS + FEATURES].copy()
    if how == "nothing":
        X[VIS + SHOWS] = np.nan
    elif how == "shotgun":
        X[["under", "box", "bf", "mot", "by_look_box"]] = np.nan
    elif how == "video":
        X["mot"] = np.nan
    return X


def fit(d):
    u = np.random.default_rng(0).random(len(d))
    parts = [(u < 0.3, "nothing"), ((u >= 0.3) & (u < 0.65), "shotgun"), (u >= 0.65, "video")]
    X = pd.concat([seen(d[k], how) for k, how in parts] + [seen(d, "everything")])
    return clf(300).fit(X, np.r_[*(d.ai[k] for k, _ in parts), d.ai])


if "--score" in sys.argv:
    te = b[b.season == 2026]
    m = fit(b[b.season < 2026])
    for how in ("nothing", "shotgun", "video", "everything"):
        p = m.predict_proba(seen(te, how))
        run_or_pass = (te.ai < 5).values
        passing = p[:, 2:5].sum(1) / p[:, :5].sum(1) > 0.5
        print(f"2026, knowing {how:10s} exact {(p.argmax(1) == te.ai).mean():.1%},"
              f" run or pass {(passing == te.ai.between(2, 4))[run_or_pass].mean():.1%}")  # fmt: skip
    raise SystemExit
json.dump(habits, open("coordinator/data/habits.json", "w"), separators=(",", ":"))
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
        HABITS=FEATURES,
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
