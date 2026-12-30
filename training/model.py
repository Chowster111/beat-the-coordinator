import pickle, sys, warnings

warnings.filterwarnings("ignore")
import pandas as pd, numpy as np
from feat import D, SIT, TEN, STR
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss, roc_auc_score

A = [
    "Inside run",
    "Outside run",
    "Screen",
    "Play-action pass",
    "Dropback pass",
    "Field goal",
    "Punt",
]


def data():
    b, s, det, M = pickle.load(open("data/features.pkl", "rb"))
    f = pd.concat(
        [pd.read_parquet(D + f"ftn_charting_{y}.parquet") for y in range(2022, 2027)]
    ).drop_duplicates(["nflverse_game_id", "nflverse_play_id"])
    b = b[b.season >= 2022].merge(
        f[
            [
                "nflverse_game_id",
                "nflverse_play_id",
                "is_play_action",
                "is_screen_pass",
                "is_rpo",
                "is_motion",
                "n_defense_box",
                "n_offense_backfield",
                "qb_location",
            ]
        ],
        left_on=["game_id", "play_id"],
        right_on=["nflverse_game_id", "nflverse_play_id"],
        how="inner",
    )
    p = b.qb_dropback == 1
    b["a"] = np.select(
        [
            b.call == "Field goal",
            b.call == "Punt",
            b.call == "Inside run",
            b.call == "Outside run",
            p & (b.is_screen_pass == True),
            p & (b.is_play_action == True),
        ],
        ["Field goal", "Punt", "Inside run", "Outside run", "Screen", "Play-action pass"],
        "Dropback pass",
    )
    b["ai"] = b.a.map({x: i for i, x in enumerate(A)})
    b["y"] = b.epa.clip(-7, 7)
    b["box"] = b.n_defense_box
    b["under"] = (b.qb_location == "U") * 1
    b["mot"] = b.is_motion.astype(float)
    b["bf"] = b.n_offense_backfield
    return b.reset_index(drop=True), s, det, M


VIS = ["shotgun", "no_huddle", "under", "box", "bf", "mot"]
clf = lambda n=260: LGBMClassifier(
    n_estimators=n,
    learning_rate=0.04,
    num_leaves=24,
    min_child_samples=150,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.6,
    reg_lambda=5,
    verbose=-1,
    random_state=0,
    n_jobs=4,
)


def kick(X, a):  # which calls are allowed
    m = np.ones((len(X), 7), bool)
    d4 = (X.down == 4).values
    late = (X.half_seconds_remaining < 45).values
    m[:, 5] = (d4 | late) & (X.yardline_100 <= 45).values
    m[:, 6] = d4 & (X.yardline_100 >= 33).values
    return m


class Value:
    """Expected points added for each call. One ridge per call, plus a shared boosted model of the situation."""

    def __init__(s, kind):
        s.kind = kind

    def Z(s, X):
        Z = X[SIT + STR].copy().astype(float)
        y = np.log(X.ydstogo.clip(1, 25))
        Z["ly"] = y
        for d in (1, 2, 3, 4):
            Z[f"d{d}"] = (X.down == d) * 1.0
            Z[f"dy{d}"] = y * (X.down == d)
        Z["rz"] = (X.yardline_100 <= 20) * 1.0
        Z["gl"] = (X.yardline_100 <= 4) * 1.0
        Z["yl2"] = (X.yardline_100 / 50) ** 2
        Z["short"] = (X.ydstogo <= 2) * 1.0
        Z["short34"] = ((X.ydstogo <= 2) & (X.down >= 3)) * 1.0
        return Z

    def fit(s, X, a, y):
        if s.kind == "ridge":
            Z = s.Z(X)
            s.m = [
                make_pipeline(StandardScaler(), Ridge(3000 if i < 5 else 300)).fit(
                    Z[a == i], y[a == i]
                )
                for i in range(7)
            ]
        else:
            Z = X[SIT + STR].astype(float)
            s.m = [
                LGBMRegressor(
                    n_estimators=60,
                    learning_rate=0.04,
                    num_leaves=8,
                    min_child_samples=400,
                    reg_lambda=50,
                    subsample=0.8,
                    subsample_freq=1,
                    colsample_bytree=0.6,
                    verbose=-1,
                    random_state=0,
                    n_jobs=4,
                ).fit(Z[a == i], y[a == i])
                for i in range(7)
            ]
        return s

    def predict(s, X):
        Z = s.Z(X) if s.kind == "ridge" else X[SIT + STR].astype(float)
        return np.column_stack([m.predict(Z) for m in s.m])


def dr(te, q, e, pi, games):
    a = te.ai.values
    y = te.y.values
    i = np.arange(len(te))
    w = (a == pi) / np.clip(e[i, pi], 0.03, 1)
    g = q[i, pi] + w * (y - q[i, pi]) - y
    d = pd.Series(g).groupby(games).agg(["sum", "count"])
    r = d["sum"].sum() / d["count"].sum()
    se = np.sqrt(((d["sum"] - r * d["count"]) ** 2).sum()) / d["count"].sum()
    return r, se, (a == pi).mean()


if __name__ == "__main__":
    b, *_ = data()
    print(b.groupby("season").a.value_counts(normalize=True).unstack().round(3).to_string())
    print(b.groupby("a").epa.mean().round(3).to_dict())
    tr, te = b[b.season < 2026], b[b.season == 2026]
    F = SIT + TEN + STR
    for n, f in {"situation+history": F}.items():
        m = clf().fit(tr[f], tr.ai)
        p = m.predict_proba(te[f])
        ps = p[:, 2:5].sum(1)
        sc = (te.ai < 5).values
        y = (te.ai.between(2, 4)).values
        r = ps / (p[:, :5].sum(1))
        print(
            n,
            "top1",
            round((p.argmax(1) == te.ai).mean(), 4),
            "top2",
            round((np.argsort(-p, 1)[:, :2] == te.ai.values[:, None]).any(1).mean(), 4),
            "ll",
            round(log_loss(te.ai, p), 4),
            "| pass/run acc",
            round(((r > 0.5) == y)[sc].mean(), 4),
            "auc",
            round(roc_auc_score(y[sc], r[sc]), 4),
        )
        if n == "situation+history":
            E = p
    x = te.xpass.values
    k = sc & ~np.isnan(x)
    print(
        "public xpass acc",
        round(float(((x > 0.5) == y)[k].mean()), 4),
        "auc",
        round(roc_auc_score(y[k], x[k]), 4),
        "always pass",
        round(float(y[sc].mean()), 4),
    )
    v = b[b.season == 2025]
    t = b[b.season < 2025]
    Ev = clf().fit(t[F], t.ai).predict_proba(v[F])
    for yr, T_, S_, e in ((2025, t, v, Ev), (2026, tr, te, E)):
        for kind in ("ridge", "gbm"):
            q = Value(kind).fit(T_, T_.ai, T_.y).predict(S_)
            q2 = np.where(kick(S_, 0), q, -9)
            # only consider calls a team would plausibly make here
            q3 = np.where(e >= 0.04, q2, -9)
            pi = q3.argmax(1)
            r = dr(S_, q, e, pi, S_.game_id.values)
            sc3 = (S_.down < 4).values
            r3 = dr(S_[sc3], q[sc3], e[sc3], pi[sc3], S_.game_id.values[sc3])
            r4 = dr(S_[~sc3], q[~sc3], e[~sc3], pi[~sc3], S_.game_id.values[~sc3])
            print(
                yr,
                kind,
                "gain/play %.4f se %.4f agree %.3f" % r,
                "| downs1-3 %.4f se %.4f agree %.3f" % r3,
                "| 4th %.4f se %.4f agree %.3f" % r4,
                np.bincount(pi, minlength=7) / len(pi),
            )
