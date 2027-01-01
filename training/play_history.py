"""Every scrimmage play since 2021 with who called it, who was on the field and the route thrown to.

The routes of 2026 aren't published yet. They are guessed from how deep and where each pass
went, which is right about half the time, and enter the history as chances.
"""

import re
import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from coordinator import route_calls as C  # noqa: E402

D = "data/pbp/"
YEARS = range(2021, 2027)
NAMES = [
    "HITCH/CURL", "QUICK OUT", "IN/DIG", "GO", "SCREEN", "SHALLOW CROSS/DRAG", "DEEP OUT",
    "SLANT", "POST", "SWING", "CORNER", "WHEEL", "TEXAS/ANGLE",
]  # fmt: skip
GROUP = {"WR": "rec", "TE": "te", "RB": "rb", "FB": "rb", "HB": "rb"}
COLUMNS = """game_id play_id season week posteam defteam down ydstogo yardline_100 air_yards
    pass_location score_differential half_seconds_remaining receiver_player_id shotgun qb_dropback
    play_type run_gap xpass two_point_attempt qb_kneel qb_spike""".split()


def personnel(text) -> str:
    """ "11" is one back and one tight end, and so on. Empty when it wasn't charted."""
    if not isinstance(text, str) or not text:
        return ""
    found = [(int(n), p) for n, p in re.findall(r"(\d+) ([A-Z]+)", text)]
    backs = sum(n for n, p in found if p in ("RB", "FB", "HB"))
    return f"{min(backs, 2)}{min(sum(n for n, p in found if p == 'TE'), 3)}"


def one_name(route, group, depth):
    """Names changed in 2023. The older ones, told apart by depth."""
    if route in NAMES:
        return route
    return {
        "HITCH": "HITCH/CURL", "FLAT": "SWING" if group == "rb" else "QUICK OUT",
        "CROSS": "SHALLOW CROSS/DRAG" if depth < 9 else "IN/DIG", "IN": "IN/DIG",
        "OUT": "QUICK OUT" if depth < 8 else "DEEP OUT", "ANGLE": "TEXAS/ANGLE",
    }.get(route)  # fmt: skip


def load() -> pd.DataFrame:
    callers = pd.read_csv("data/all_playcallers.csv").set_index(["game_id", "team"])
    years = []
    for year in YEARS:
        d = pd.read_parquet(f"{D}play_by_play_{year}.parquet", columns=COLUMNS)
        r = pd.read_parquet(f"{D}roster_weekly_{year}.parquet").drop_duplicates("gsis_id")
        r = r.set_index("gsis_id")
        d["group"] = d.receiver_player_id.map(r.position).map(GROUP)
        d["receiver"] = d.receiver_player_id.map(r.full_name)
        key = ["game_id", "play_id"]
        if year < YEARS[-1]:
            a = pd.read_parquet(f"{D}pbp_participation_{year}.parquet")
        else:  # comes out after the season
            a = pd.DataFrame(columns=["nflverse_game_id", "play_id", "route", "offense_personnel",
                                      "defense_man_zone_type"])  # fmt: skip
        a = a.rename(columns={"nflverse_game_id": "game_id"}).drop_duplicates(key)
        a["play_id"] = a.play_id.astype(float)
        d["play_id"] = d.play_id.astype(float)
        a = a[[*key, "route", "offense_personnel", "defense_man_zone_type"]]
        d = d.merge(a, on=key, how="left")
        if year >= 2022:
            f = pd.read_parquet(f"{D}ftn_charting_{year}.parquet")
            f = f.rename(columns={"nflverse_game_id": "game_id", "nflverse_play_id": "play_id"})
            f["play_id"] = f.play_id.astype(float)
            f = f[[*key, "is_play_action", "is_screen_pass"]].drop_duplicates(key)
            d = d.merge(f, on=key, how="left")
        years.append(d)
    d = pd.concat(years, ignore_index=True)
    scrimmage = d.down.notna() & (d.two_point_attempt != 1) & (d.qb_kneel != 1)
    scrimmage &= (d.qb_spike != 1) & (d.qb_dropback.eq(1) | d.play_type.eq("run"))
    d = d[scrimmage].sort_values(["season", "week"], kind="stable").reset_index(drop=True)
    for side, team in (("off", "posteam"), ("def", "defteam")):
        where = pd.MultiIndex.from_arrays([d.game_id, d[team]])
        d[f"{side}_caller"] = callers[f"{side}_play_caller"].reindex(where).values
    d["people"] = d.offense_personnel.map(personnel)
    d["gun"] = np.where(d.shotgun == 1, "gun", "under")
    d["need"] = [C.need(a, b) for a, b in zip(d.down, d.ydstogo)]
    d["passed"] = d.qb_dropback.eq(1)
    d["route"] = [one_name(*row) for row in zip(d.route, d.group, d.air_yards.fillna(0))]
    return d


def guessed_routes(d: pd.DataFrame, rows: np.ndarray, charted: np.ndarray) -> np.ndarray:
    """Chance of each route on the given rows, from the play by play alone."""
    side = d.pass_location.map({"left": 0, "middle": 1, "right": 0})
    X = np.c_[d.group.map({g: i for i, g in enumerate(C.GROUPS)}), d.air_yards, side,
              d.is_screen_pass.eq(True), d.is_play_action.eq(True), d.ydstogo,
              d.yardline_100].astype(float)  # fmt: skip
    y = d.route[charted].map(NAMES.index).values
    model = lgb.LGBMClassifier(
        n_estimators=60, learning_rate=0.08, num_leaves=15, verbose=-1, n_jobs=4
    )
    return model.fit(X[charted], y).predict_proba(X[rows])
