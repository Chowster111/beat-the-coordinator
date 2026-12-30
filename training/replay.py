from model import *
import json

F = SIT + TEN + STR
b, state, det, M = data()
tr, te = b[b.season < 2026], b[b.season == 2026].reset_index(drop=True)
m = clf().fit(tr[F], tr.ai)
E = m.predict_proba(te[F])
V = Value("ridge").fit(tr, tr.ai, tr.y)
Q = V.predict(te)
# do strengths and injuries improve the value estimate? same ridge, fewer inputs
import model as MM

a, y, i = te.ai.values, te.y.values, np.arange(len(te))
mse = lambda q: ((y - q[i, a]) ** 2).mean()
base = mse(Q)
keep = list(STR)
for nm, s in (
    ("no injuries", [c for c in keep if not c.startswith("miss")]),
    ("situation only", []),
):
    MM.STR[:] = s
    print(
        nm,
        "extra error vs full: %.5f" % (mse(Value("ridge").fit(tr, tr.ai, tr.y).predict(te)) - base),
    )
MM.STR[:] = keep
print("mse", base, "var", y.var())
ok = np.where(E >= 0.04, np.where(kick(te, 0), Q, -9), -9)
te["pred"] = E.argmax(1)
te["opt"] = ok.argmax(1)
g = "2026_16_NYG_DET"
k = np.where(te.game_id == g)[0]
G = te.loc[k]
isp = lambda s: s.between(2, 4)
print(
    "game calls",
    len(G),
    "top1",
    (G.pred == G.ai).mean().round(3),
    "passrun",
    (isp(G.pred) == isp(G.ai))[G.ai < 5].mean(),
    "followed optimal",
    (G.opt == G.ai).mean(),
)
f = G.opt == G.ai
print("epa when matched", G.epa[f].mean(), "not", G.epa[~f].mean())
full = pd.read_parquet(D + "play_by_play_2026.parquet")
h = full[full.week.between(10, 15)]
ro = pd.read_parquet(D + "roster_weekly_2026.parquet")
st = ro[ro.week == 16].drop_duplicates("gsis_id").set_index("gsis_id").status
P = {}
for t in ("NYG", "DET"):
    x = h[h.posteam == t]
    r = x[x.receiver_player_id.notna() & (x.play_type == "pass")]
    u = x[(x.play_type == "run") & x.rusher_player_id.notna()]

    def tab(z, idc, nc, extra):
        o = []
        for pid, w in z.groupby(idc):
            act = st.get(pid, "?") == "ACT"
            o.append(
                [
                    w[nc].iloc[-1],
                    len(w),
                    round(float(w.epa.mean()), 2),
                    round(100 * float(w[extra].mean())),
                    act,
                ]
            )
        tot = sum(q[1] for q in o if q[4])
        o = [[n, round(100 * c / tot) if ac else None, e, s, c] for n, c, e, s, ac in o]
        return sorted(o, key=lambda q: -q[4])

    P[t] = dict(
        rec=tab(r, "receiver_player_id", "receiver_player_name", "complete_pass")[:7],
        run=tab(u, "rusher_player_id", "rusher_player_name", "success")[:4],
        out=[q for q in sorted(det[(2026, 16, t)], key=lambda q: -q[2])],
        qb=G[G.posteam == t].qb_name.iloc[0],
    )
rows = []
for j in k:
    r = te.loc[j]
    who = (
        r.receiver_player_name
        if isinstance(r.receiver_player_name, str)
        else r.rusher_player_name if isinstance(r.rusher_player_name, str) else ""
    )
    rows.append(
        dict(
            o=r.posteam,
            d=r.defteam,
            q=int(r.qtr),
            t=r.time,
            dn=int(r.down),
            yd=int(r.ydstogo),
            y=int(r.yardline_100),
            s=[int(r.posteam_score), int(r.defteam_score)],
            p=[round(100 * v, 1) for v in E[j]],
            v=[round(float(v), 2) for v in Q[j]],
            k=[int(v > -9) for v in ok[j]],
            a=int(r.ai),
            pr=int(r.pred),
            op=int(r.opt),
            e=round(float(r.epa), 2),
            x=r.desc,
            w=who,
            late=int(r.game_seconds_remaining < 300),
        )
    )
json.dump(
    dict(calls=A, plays=rows, P=P),
    open("coordinator/web/game.json", "w"),
    separators=(",", ":"),
    allow_nan=False,
)
print(json.dumps(P)[:2200])
print(rows[8])
pickle.dump(
    dict(
        clf=clf().fit(b[F], b.ai),
        clfv=clf().fit(b[F + VIS], b.ai),
        val=Value("ridge").fit(b, b.ai, b.y),
        state=state,
        F=F,
        VIS=VIS,
    ),
    open("data/replay_model.pkl", "wb"),
)
