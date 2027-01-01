"""Fits coordinator/route_calls.py: which route, and how deep, from what is known before the snap.

Uses the charted route of every pass since 2021, with who called the play. Only the receiver
who was thrown to is charted, so a small correction for everyone else comes from Chiefs at
Patriots, September 7, 2017. Scores are for 2025, after fitting on earlier seasons, with the
routes of 2025 treated as unpublished, the way those of 2026 are today.
"""

import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LinearRegression

sys.path.insert(0, ".")
from coordinator import route_calls as C  # noqa: E402
from play_history import NAMES, guessed_routes, load  # noqa: E402

KINDS = {  # what the history is kept by: columns, plays of the base mixed in, and that base
    "spot_look": (["group", "people", "gun"], 60, "usual"),
    "spot": (["group", "people", "gun", "need"], 60, "spot_look"),
    "caller": (["off_caller", "group"], 60, "usual"),
    "caller_look": (["off_caller", "group", "people", "gun"], 30, "caller"),
    "caller_need": (["off_caller", "group", "gun", "need"], 30, "caller"),
    "team": (["team_year", "group"], 40, "usual"),
    "defense": (["def_caller", "group"], 60, "usual"),
    "player": (["receiver_player_id"], 12, "usual"),
    "player_caller": (["receiver_player_id", "off_caller"], 12, "player"),
}
USED = ["player", "player_caller", "spot", "caller_look", "caller_need", "team", "defense"]
COUNT = len(NAMES)
d = load()
d = d[d.air_yards.notna() & d.group.notna() & d.off_caller.notna()]
d = d[d.route.notna() | (d.season == 2026)].reset_index(drop=True)
d["team_year"] = d.season.astype(str) + d.posteam
charted = d.route.notna().values
y = np.array([NAMES.index(r) if isinstance(r, str) else 0 for r in d.route])
week = (d.season * 100 + d.week).values
man = d.defense_man_zone_type.map({"MAN_COVERAGE": 1.0, "ZONE_COVERAGE": 0.0}).fillna(0.3).values
X = np.stack(
    [
        C.features(r.group, r.down, r.ydstogo, r.yardline_100, r.score_differential,
                   r.half_seconds_remaining, m, r.people, r.gun)
        for r, m in zip(d.itertuples(), man)
    ]
)  # fmt: skip


def histories(ran: np.ndarray, known: np.ndarray, now=None) -> dict:
    """Shares from strictly earlier weeks for every row, or up to now for each key."""
    usual = {g: ran[known & (d.group == g)].mean(0) for g in C.GROUPS}
    rows = {"usual": np.stack([usual[g] for g in d.group])}
    for kind, (keys, prior, base) in KINDS.items():
        out = np.zeros_like(rows["usual"])
        for _, r in d.groupby(keys).indices.items():
            total = np.vstack([np.zeros(COUNT), ran[r].cumsum(0)])
            seen = np.searchsorted(week[r], week[r]) if now is None else np.full(len(r), len(r))
            out[r] = total[seen]
        out += prior * rows[base]
        rows[kind] = out / out.sum(1, keepdims=True)
    return rows | {"by_group": usual}


def fit(past: dict, rows: np.ndarray, used=USED, hold: float = 3.0):
    """Multinomial logistic regression. The log shares get one weight each, for all routes."""
    L = np.stack([np.log(np.maximum(past[k], C.LEAST)) for k in used], 2).astype(np.float32)
    A, B, Y = X[rows], L[rows], np.eye(COUNT, dtype=np.float32)[y[rows]]
    n, p, q = len(A), X.shape[1], len(used)

    def loss(theta):
        theta = theta.astype(np.float32)
        W, trust = theta[: p * COUNT].reshape(p, COUNT), theta[p * COUNT :]
        score = A @ W + B @ trust
        score = np.exp(score - score.max(1, keepdims=True))
        score /= score.sum(1, keepdims=True)
        off = score - Y
        slope = np.r_[(A.T @ off + 2 * hold * W).ravel(), off.ravel() @ B.reshape(-1, q)] / n
        value = -np.log((score * Y).sum(1) + 1e-12).mean() + hold * (W**2).sum() / n
        return float(value), slope.astype(float)

    best = minimize(loss, np.zeros(p * COUNT + q), jac=True, method="L-BFGS-B",
                    options=dict(maxiter=120)).x  # fmt: skip
    W, trust = best[: p * COUNT].reshape(p, COUNT), best[p * COUNT :]
    score = X @ W + L @ trust
    score = np.exp(score - score.max(1, keepdims=True))
    return W, dict(zip(used, trust)), score / score.sum(1, keepdims=True)


def report(label: str, chance: np.ndarray, rows: np.ndarray) -> None:
    order, true = np.argsort(-chance[rows], 1), y[rows][:, None]
    top = [(order[:, :k] == true).any(1).mean() for k in (1, 2, 3)]
    miss = -np.log(chance[rows][np.arange(rows.sum()), y[rows]]).mean()
    print(f"{label:38s} right {top[0]:.1%}, top two {top[1]:.1%}, top three {top[2]:.1%},"
          f" log loss {miss:.4f}", flush=True)  # fmt: skip


if "--score" in sys.argv:
    old, new = (d.season < 2025).values, (d.season == 2025).values & charted
    ran = np.eye(COUNT)[y]
    ran[new] = guessed_routes(d, new, old & (d.season >= 2023).values)
    print(f"{new.sum()} passes of 2025, {old.sum()} earlier ones")
    ran[d.season == 2026] = 0
    past = histories(ran, old)
    report("commonest for the position", past["usual"], new)
    for label, used in (
        ("situation and player", ["player"]),
        ("with who is on the field", ["player", "spot"]),
        ("with coordinator, team and defense", USED),
    ):
        W, trust, chance = fit(past, old, used)
        report(label, chance, new)
    print({k: round(float(v), 2) for k, v in trust.items()})
    best = chance.max(1)[new]
    hit = (chance.argmax(1) == y)[new]
    for low, high in ((0, 0.25), (0.25, 0.35), (0.35, 0.5), (0.5, 1)):
        k = (best >= low) & (best < high)
        print(
            f"   said {low:.0%} to {high:.0%}: {k.mean():.0%} of routes, right {hit[k].mean():.0%}"
        )
    raise SystemExit

ran = np.eye(COUNT)[y]
ran[~charted] = guessed_routes(d, ~charted, charted & (d.season >= 2023).values)
W, trust, _ = fit(histories(ran, charted), charted)
now = histories(ran, charted, now="today")

# ---- what the app looks up: everything keyed by today's teams ------------------
latest = d.week[d.season == 2026].max()
callers = pd.read_csv("data/all_playcallers.csv")
callers = callers[(callers.season == 2026) & (callers.week == latest + 1)].set_index("team")
roster = pd.read_parquet("data/pbp/roster_weekly_2026.parquet")
roster = roster[roster.week == roster.week.max()].drop_duplicates("gsis_id").set_index("gsis_id")


def table(kind, rows, *columns):
    """{"KC|rec|11|gun": shares}, one line per combination."""
    first = rows.drop_duplicates(list(columns))
    return {
        "|".join(str(v) for v in row[1:]): now[kind][row[0]].round(3).tolist()
        for row in first[list(columns)].itertuples()
    }


seen = {"spot": table("spot", d, "group", "people", "gun", "need")}
for kind in ("caller", "caller_look", "caller_need", "team", "defense", "player", "player_caller"):
    seen[kind] = {}
for team, row in callers.iterrows():
    mine = d[d.off_caller == row.off_play_caller].assign(team=team)
    seen["caller"] |= table("caller", mine, "team", "group")
    seen["caller_look"] |= table("caller_look", mine, "team", "group", "people", "gun")
    seen["caller_need"] |= table("caller_need", mine, "team", "group", "gun", "need")
    theirs = d[d.def_caller == row.def_play_caller].assign(team=team)
    seen["defense"] |= table("defense", theirs, "team", "group")
    seen["team"] |= table("team", d[d.team_year == f"2026{team}"], "posteam", "group")
    squad = roster.full_name[roster.team == team]
    people = d[d.receiver_player_id.isin(squad.index)].assign(team=team)
    people["receiver"] = people.receiver_player_id.map(squad)
    seen["player"] |= table("player", people, "team", "receiver")
    seen["player_caller"] |= table(
        "player_caller", people[people.off_caller == row.off_play_caller], "team", "receiver"
    )

depth = []
for name in NAMES:
    k = (d.route == name) & d.air_yards.between(-10, 50) & (d.yardline_100 > 20)
    A = np.c_[d.ydstogo[k].clip(upper=15), d.down[k] >= 3]
    line = LinearRegression().fit(A, d.air_yards[k])
    depth.append([line.intercept_, *line.coef_])
    print(f"{name:20s} caught {line.predict([[10, 0]])[0]:5.1f} yards deep on 1st and 10,"
          f" {line.predict([[3, 1]])[0]:5.1f} on 3rd and 3")  # fmt: skip

saved = dict(
    names=NAMES, weights=W.round(4).tolist(), trust={k: round(float(v), 4) for k, v in trust.items()},
    usual={g: v.round(4).tolist() for g, v in now["by_group"].items()}, seen=seen,
    untargeted={k: [0.0] * COUNT for k in ("back", "tight", "slot", "wide")},
    depth=np.round(depth, 3).tolist(),
)  # fmt: skip
path = "coordinator/data/route_calls.json"
json.dump(saved, open(path, "w"), separators=(",", ":"))

# ---- receivers who weren't thrown to ------------------------------------------
from tracked_plays import fold, plays  # noqa: E402

from coordinator import routes as R  # noqa: E402

caller = C.RouteCaller()
spots = ("back", "tight", "slot", "wide")
ran_in_game, book = [], R.RouteBook()
for n, p in enumerate(plays):
    for i in p["roles"].runners if p["passed"] else []:
        across, back = abs(p["off"][p["snap"], i][1]), p["off"][p["snap"], i][0] < -2
        start, last = p["off"][p["snap"], i], min(p["throw"] or p["snap"] + 25, p["snap"] + 40)
        path_run = p["off"][p["snap"] : last + 6, i] - start
        expected = dict.fromkeys(NAMES, 1 / COUNT)  # by now the movement says enough
        guess = R.read_route(book, path_run, -1 if start[1] > 0 else 1, expected, 0.05)
        name = guess.routes[0][0]
        if name in NAMES:
            ran_in_game.append((fold[n], across, back, NAMES.index(name)))


def correction(rows, shrink=4):
    """How much commoner each route is here than among charted targets, held near zero."""
    caller._untargeted = {k: np.zeros(COUNT) for k in spots}
    out = {}
    for k in spots:
        mine = [r for r in rows if C.lined_up(r[1], r[2]) == k]
        expected = sum((np.array(list(caller.chances(None, r[1], r[2]).values())) for r in mine),
                       np.zeros(COUNT))  # fmt: skip
        ran = np.bincount([r[3] for r in mine], minlength=COUNT)
        out[k] = np.log((ran + shrink) / (expected + shrink))
    return out


for shrink in (1000, 4):
    got = []
    for f in range(5):
        fixed = correction([r for r in ran_in_game if r[0] != f], shrink)
        for _, across, back, true in (r for r in ran_in_game if r[0] == f):
            caller._untargeted = fixed
            chance = np.array(list(caller.chances(None, across, back, seconds=1).values()))
            got.append((np.log(chance[true]), chance.argmax() == true))
    print(f"every receiver, by where they line up alone, shrink {shrink}: log score and right:",
          np.mean(got, 0).round(3), len(got))  # fmt: skip
saved["untargeted"] = {k: v.round(3).tolist() for k, v in correction(ran_in_game).items()}
json.dump(saved, open(path, "w"), separators=(",", ":"))
