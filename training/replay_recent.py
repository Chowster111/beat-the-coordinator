"""Steps the app through a finished game and writes what it said before every snap, next to
what was called, for coordinator/web/replay.html.

python training/replay_recent.py 401873156 2026_17_BAL_CIN

The models must not have learned from the game. Only the play-by-play is used, no video, so
the formation comes from the official play description ("Shotgun") and the lineups are the
usual ones.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, ".")
from coordinator.brain import Brain, plain  # noqa: E402
from coordinator.feed import EspnFeed, fetch  # noqa: E402
from coordinator.game import as_row  # noqa: E402
from coordinator.models import CALLS, Cues  # noqa: E402
from coordinator.playbook import Playbook, likely_plays, spots  # noqa: E402
from coordinator.route_calls import Look, RouteCaller  # noqa: E402
from coordinator.routes import CUTS_AT_CATCH, HOOKS, ROUTES  # noqa: E402

FRESH = Path("data/fresh")
CENTER, SIDE = 26.6, 52.3  # yards across the field: the ball, and the far sideline
PASS = len(CALLS)  # a pass whose type nobody has published yet
# Where web/field.js lines everyone up: yards behind the line, yards across the field
PLACES = {"wr": [(-0.6, 8), (-0.6, 45.3), (-1.6, 14.5)], "te": [(-1, 32)], "rb": [(-5.4, 29)]}


def route_line(name: str, start: tuple, depth, to_goal: int) -> list[list[float]]:
    """The route as corners: where they start, where they cut, where they end up."""
    first, turn, second, out, _ = (np.mean(span) for span in ROUTES[name][0])
    if name in HOOKS:
        second, out = HOOKS[name]
    if name in CUTS_AT_CATCH and depth:
        first = max(depth - start[0], 2)
    second = min(second, 22 if name == "GO" else 13)
    inside = 1 if start[1] < CENTER else -1
    line, at = [list(start)], np.array(start, float)
    for yards, angle in ((first, turn), (second, out)):
        turned = np.radians(angle)
        at = at + yards * np.array([np.cos(turned), inside * np.sin(turned)])
        at = np.array([min(at[0], to_goal + 8), np.clip(at[1], 53.3 - SIDE, SIDE)])
        line.append([round(float(v), 1) for v in at])
    return line


def route_plan(callers, prediction, lineup, gun: bool, shares: dict, out) -> dict:
    """The likeliest play and everyone's route in it, from the coordinator's history."""
    caller, playbook = callers
    s, look = prediction.situation, Look("", "gun" if gun else "under")
    who = [
        (row, kind, place)
        for kind, places in PLACES.items()
        for row, place in zip(lineup[kind], places)
    ]
    group = {"wr": "rec", "te": "te", "rb": "rb"}
    across = [place[1] - CENTER for _, _, place in who]
    chances = [
        caller.chances(
            group[kind], x, kind == "rb", s, 0.3, dict(zip(out["routes"], row[4]["r"])), 0.0,
            look, row[0],
        )
        for (row, kind, _), x in zip(who, across)
    ]  # fmt: skip
    plays = likely_plays(chances, spots(across, [kind == "rb" for _, kind, _ in who]))
    name, routes = plays[0]
    likely = sorted(who, key=lambda w: -shares.get(plain(w[0][0]), 0))[:3]
    past = playbook.past(s, look)
    return dict(
        play=name,
        next=[other for other, _ in plays[1:3]],
        routes={
            row[0]: [route, route_line(route, place, caller.depth(route, s), s.yards_to_goal)]
            for (row, _, place), route in zip(who, routes)
        },
        to=[row[0] for row, _, _ in likely],
        past=past and [past.who, past.where, past.plays, round(100 * past.passed)],
    )


def find(table: pd.DataFrame, s) -> pd.Series:
    """The same snap in nflverse. The clocks can be a few seconds apart."""
    minutes = table.time.str.split(":", expand=True).astype(float)
    near = (minutes[0] * 60 + minutes[1] - s.quarter_seconds).abs()
    same = (table.posteam == s.offense) & (table.qtr == s.quarter) & (table.down == s.down)
    return table.loc[near[same & (table.ydstogo == s.distance)].idxmin()]


def what_happened(row: pd.Series, names: pd.Series) -> dict:
    """For acting the play out: yards, yards in the air, side, and how it ended."""
    is_run = row.qb_dropback != 1
    who = row.receiver_player_id if isinstance(row.receiver_player_id, str) else None
    if row.qb_scramble == 1 or is_run:
        who = row.rusher_player_id
    ended = (
        2 if row.interception == 1
        else 6 if row.fumble_lost == 1
        else 3 if row.sack == 1
        else 4 if row.qb_scramble == 1
        else 5 if is_run
        else 0 if row.complete_pass == 1
        else 1
    )  # fmt: skip
    side = row.run_location if is_run else row.pass_location
    air = 0 if pd.isna(row.air_yards) else int(row.air_yards)
    side = {"left": -1, "right": 1}.get(side, 0)
    return dict(
        s=[int(row.yards_gained), air, side, ended],
        who=names.get(who, "") if isinstance(who, str) else "",
    )


def main(event: str, game_id: str) -> None:
    saved = Path(f"data/espn_{event}.json")
    if not saved.exists():
        saved.write_text(json.dumps(fetch(f"summary?event={event}")))
    data, brain = json.loads(saved.read_text()), Brain()
    table = pd.read_parquet(FRESH / "play_by_play_2026.parquet")
    table = table[(table.game_id == game_id) & table.down.notna()].reset_index(drop=True)
    roster = pd.read_parquet(FRESH / "roster_weekly_2026.parquet")
    names = roster.drop_duplicates("gsis_id", keep="last").set_index("gsis_id").full_name
    week = roster[roster.week == table.week.iloc[0]]

    feed = EspnFeed(brain, data, replay=True)
    game = feed.game
    for team in game.teams:  # inactive players are announced 90 minutes before kickoff
        active = week[(week.team == team) & (week.status == "ACT")].full_name.map(plain)
        known = [r[0] for r in brain.usage[team]["line"]] + [p.name for p in brain.rosters[team]]
        game.out[team] = {name for name in known if plain(name) not in set(active)}
    steps = sum(len(drive["plays"]) for drive in data["drives"]["previous"])
    for step in range(1, steps + 1):
        feed.update(data, step)

    everyone, lineups = list(game.history), game.lineups()
    out = dict(calls=[*CALLS, "Pass"], home=game.setting.home, away=game.setting.away)
    out.update(routes=brain.routes, L=lineups, P={t: game._players(t) for t in game.teams})
    out["all"] = {t: [[p.name, p.number] for p in brain.rosters[t]] for t in game.teams}
    callers, rows, rng = (RouteCaller(), Playbook()), [], np.random.default_rng(0)
    for number, play in enumerate(everyone):
        s = play.prediction.situation
        game.history = everyone[:number]  # only what had happened by then
        row, before = find(table, s), play.prediction
        gun = not play.is_kick and row.shotgun == 1
        cues = Cues() if play.is_kick else Cues(shotgun=float(gun), no_huddle=float(row.no_huddle))
        now = game.predict(s, cues)
        called = PASS if play.is_pass else CALLS.index(play.kind)
        shares = {plain(r[0]): r[2] for r in brain.usage[s.offense]["rec"]}
        kinds = [i for i in range(5) if now.allowed[i]]
        brain._rng = rng
        rows.append(
            dict(
                as_row(now), a=called, e=round(play.points, 2), x=play.text, w=play.player,
                late=int(now.late), gun=None if play.is_kick else int(gun),
                early=round(100 * before.pass_chance),
                sim={i: brain.simulate(i, s, shown=12) for i in kinds},
            )
        )  # fmt: skip
        if not play.is_kick:
            rows[-1]["real"] = what_happened(row, names)
            rows[-1]["plan"] = route_plan(callers, now, lineups[s.offense], gun, shares, out)
    out["plays"] = rows

    def is_pass(call):
        return 2 <= call <= 4 or call == PASS

    plays = [p for p in rows if p["a"] not in (5, 6)]
    thrown = [p for p in plays if p["a"] == PASS and p["real"]["s"][3] in (0, 1, 2, 6)]
    thrown = [p for p in thrown if p["real"]["who"]]
    right = [(p["xp"] > 0.5) == is_pass(p["a"]) for p in plays]
    sure = [max(p["xp"], 1 - p["xp"]) >= 0.7 for p in plays]
    to = [[plain(name) for name in p["plan"]["to"]] for p in thrown]
    caught = [plain(p["real"]["who"]) for p in thrown]
    out["score"] = dict(
        plays=len(plays),
        right=int(sum(right)),
        always=int(max(np.sum([is_pass(p["a"]) for p in plays]), 0)),
        early=int(sum((p["early"] > 50) == is_pass(p["a"]) for p in plays)),
        sure=int(sum(sure)),
        sure_right=int(np.sum(np.array(right)[sure])),
        kicks=[int(sum(p["pr"] == p["a"] for p in rows if p["a"] in (5, 6))),
               len(rows) - len(plays)],
        throws=len(thrown),
        first=int(sum(c == t[0] for c, t in zip(caught, to))),
        three=int(sum(c in t for c, t in zip(caught, to))),
    )  # fmt: skip
    path = Path("coordinator/web/recent.json")
    path.write_text(json.dumps(out, separators=(",", ":"), allow_nan=False))
    print(out["score"], f"{path.stat().st_size // 1000} KB")


if __name__ == "__main__":
    main(*sys.argv[1:])
