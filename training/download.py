"""Fetches the public nflverse files the training scripts read into data/pbp, plus one finished game from ESPN for the tests
and one game of player tracking from the NFL Big Data Bowl."""

import os, urllib.request

B = "https://github.com/nflverse/nflverse-data/releases/download/"
Y = range(2021, 2027)
F = [
    (f"{t}/{n}_{y}.parquet", f"{n}_{y}.parquet")
    for t, n, ys in (
        ("pbp", "play_by_play", Y),
        ("snap_counts", "snap_counts", Y),
        ("weekly_rosters", "roster_weekly", Y),
        ("injuries", "injuries", Y),
        ("ftn_charting", "ftn_charting", range(2022, 2027)),
        ("pbp_participation", "pbp_participation", [2017, *range(2021, 2026)]),
        ("stats_player", "stats_player_week", [2026]),
    )
    for y in ys
]
F += [
    (f"pfr_advstats/advstats_week_def_{y}.parquet", f"adv_def_{y}.parquet")
    for y in range(2023, 2027)
]


def get(u, o):
    if os.path.exists(o):
        return
    r = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(r, timeout=120) as i, open(o + ".part", "wb") as f:
        f.write(i.read())
    os.replace(o + ".part", o)
    print(o)


if __name__ == "__main__":
    os.makedirs("data/pbp", exist_ok=True)
    for a, b in F:
        get(B + a, "data/pbp/" + b)
    get(
        "https://site.api.espn.com/apis/site/v2/sports/football/nfl/summary?event=401873155",
        "data/espn_401873155.json",
    )
    get(  # who called the plays in every game, kept by Sam Hoppen
        "https://raw.githubusercontent.com/samhoppen/NFL_public/main/data/all_playcallers.csv",
        "data/all_playcallers.csv",
    )
    os.makedirs("data/track", exist_ok=True)
    get(
        "https://raw.githubusercontent.com/nfl-football-ops/Big-Data-Bowl/master/Data/tracking_gameId_2017090700.csv",
        "data/track/tracking_gameId_2017090700.csv",
    )
