"""Writes coordinator/data/seasons.json: each player's season and latest games, in words.

Needs training/download.py first. The player cards in the overlay show it.
"""

import json
import sys

import pandas as pd

sys.path.insert(0, ".")
from coordinator.brain import Brain  # noqa: E402

SEASON = 2026
d = pd.read_parquet(f"data/pbp/stats_player_week_{SEASON}.parquet")
d = d[d.season_type == "REG"].sort_values("week").fillna(0)


def count(number, word: str) -> str:
    number = round(float(number), 1)
    number = int(number) if number == int(number) else number
    plural = word + ("es" if word.endswith("ch") else "s")
    return f"{number:,} {word if number == 1 else plural}"


def scores(number) -> list[str]:
    return [f"{int(number)} TD"] if number else []


def in_words(r, group: str) -> list[str]:
    """One line for each thing the player does. r is a row of totals."""
    lines = []
    if group == "qb" and r.attempts:
        parts = [f"{int(r.completions)} of {int(r.attempts)}", count(r.passing_yards, "yard")]
        parts += [f"{int(r.passing_tds)} TD", f"{int(r.passing_interceptions)} INT"]
        lines.append(", ".join(parts + [count(r.sacks_suffered, "sack")]))
    if r.targets and group in ("rec", "rb"):
        caught = f"{count(r.receptions, 'catch')} on {count(r.targets, 'target')}"
        lines.append(
            ", ".join([caught, count(r.receiving_yards, "yard"), *scores(r.receiving_tds)])
        )
    if r.carries >= 1 and (group in ("rb", "qb") or r.carries >= 5):
        lines.append(
            ", ".join(
                [
                    count(r.carries, "carry").replace("carrys", "carries"),
                    count(r.rushing_yards, "yard"),
                    *scores(r.rushing_tds),
                ]
            )
        )
    if group in ("dl", "lb", "db"):
        tackles = r.def_tackles_solo + r.def_tackles_with_assist + r.def_tackle_assists
        parts = [count(tackles, "tackle")]
        for number, word in (
            (r.def_sacks, "sack"),
            (r.def_qb_hits, "QB hit"),
            (r.def_interceptions, "INT"),
            (r.def_pass_defended, "pass broken up"),
        ):
            if number:
                parts.append(
                    count(number, word)
                    .replace("INTs", "INT")
                    .replace("pass broken ups", "passes broken up")
                )
        lines.append(", ".join(parts))
    if group == "rb":  # what they do most comes first
        lines.reverse()
    return lines


out = {}
for team, players in Brain().rosters.items():
    for p in players:
        rows = d[d.player_display_name == p.name]
        ids = rows.player_id.unique()
        if len(ids) > 1:  # two players with one name
            here = rows[rows.team == team]
            rows = rows[rows.player_id == here.player_id.iloc[-1]] if len(here) else rows[:0]
        if p.group == "ol" or not len(rows):
            continue
        total, last = rows.sum(numeric_only=True), rows.iloc[-1]
        season = in_words(total, p.group)
        if not season:
            continue
        entry = dict(games=len(rows), season=season)
        entry["last"] = [f"Week {last.week} against {last.opponent_team}"]
        entry["last"] += in_words(last, p.group) or ["Nothing recorded"]
        if p.group in ("rec", "rb"):
            yards = rows.receiving_yards + rows.rushing_yards
            entry["form"] = [int(yards.tail(4).mean()), int(yards.mean())]
        out.setdefault(team, {})[p.name] = entry
json.dump(
    dict(season=SEASON, through=int(d.week.max()), players=out),
    open("coordinator/data/seasons.json", "w"),
    separators=(",", ":"),
)
print(sum(map(len, out.values())), "players, through week", d.week.max())
