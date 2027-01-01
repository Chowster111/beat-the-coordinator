"""The rates of coordinator/habits.py for every past play, and the tables the live app reads."""

import sys

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from coordinator.habits import RATES, box_key  # noqa: E402
from coordinator.route_calls import need  # noqa: E402


def add_rates(b: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Adds one column per rate, from strictly earlier weeks. Returns today's tables.
    b comes from model.data(), in order of time."""
    callers = pd.read_csv("data/all_playcallers.csv")
    by_game = callers.set_index(["game_id", "team"])
    offense = pd.MultiIndex.from_arrays([b.game_id, b.posteam])
    defense = pd.MultiIndex.from_arrays([b.game_id, b.defteam])
    week = (b.season * 100 + b.week).values
    run, passed = b.ai < 2, b.ai.between(2, 4)
    keys = pd.DataFrame(
        {
            "need": [need(*row) for row in zip(b.down, b.ydstogo)],
            "gun": np.where(b.shotgun == 1, "gun", "under"),
            "box": [box_key(n) for n in b.box.fillna(6)],
            "backs": b.bf.fillna(1).clip(0, 2).astype(int).astype(str),
            "caller": by_game.off_play_caller.reindex(offense).values,
            "team": b.season.astype(str) + b.posteam,
            "defense": by_game.def_play_caller.reindex(defense).values,
        }
    )
    values = {
        "pass": np.where(run | passed, passed, np.nan),
        "gun": np.where(run | passed, b.shotgun, np.nan),
        "inside": np.where(run, b.ai == 0, np.nan),
        "screen": np.where(passed, b.ai == 2, np.nan),
        "fake": np.where(passed, b.ai == 3, np.nan),
    }
    now, mean = {}, {name: np.nanmean(v) for name, v in values.items()}
    for rate in RATES:
        value = values[rate.of]
        known = ~np.isnan(value)
        base = b["by_" + rate.base].values if rate.base else np.full(len(b), mean[rate.of])
        late = now[rate.base] if rate.base else base
        b["by_" + rate.name], now[rate.name] = base, late.copy()
        past = np.array(base)
        for _, r in keys.groupby(list(rate.by)).indices.items():
            total = np.r_[0, np.nancumsum(value[r])]
            plays = np.r_[0, np.cumsum(known[r])]
            k = np.searchsorted(week[r], week[r])
            past[r] = (total[k] + rate.prior * base[r]) / (plays[k] + rate.prior)
            now[rate.name][r] = (total[-1] + rate.prior * late[r]) / (plays[-1] + rate.prior)
        b["by_" + rate.name] = past

    last = b.week[b.season == 2026].max()
    today = callers[(callers.season == 2026) & (callers.week == last + 1)].set_index("team")
    owner = {
        "caller": [(t, who) for t, who in today.off_play_caller.items()],
        "defense": [(t, who) for t, who in today.def_play_caller.items()],
        "team": [(t, f"2026{t}") for t in today.index],
    }
    tables = {}
    for rate in RATES:
        rows = keys[list(rate.by)].assign(value=now[rate.name]).drop_duplicates(list(rate.by))
        first = rate.by[0]
        if first in owner:
            teams = pd.DataFrame(owner[first], columns=["today", first])
            rows = rows.merge(teams, on=first)
            rows[first] = rows.pop("today")
        tables[rate.name] = {
            "|".join(row[:-1]): round(float(row[-1]), 3)
            for row in rows[[*rate.by, "value"]].itertuples(index=False)
        }
    return tables


def add_last_call(b: pd.DataFrame) -> None:
    """What this offense did on its last snap of the game, and on which down."""
    game = [b.game_id, b.posteam]
    kind = b.ai.where(~b.ai.between(2, 4), 4)  # the feed doesn't tell kinds of passes apart
    b["last_call"] = kind.groupby(game).shift(1).fillna(-1)
    b["last_down"] = b.down.groupby(game).shift(1).fillna(0)
