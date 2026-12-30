# Beat the coordinator

Reads an NFL game as it happens and says, before each snap, which call the offense is most likely to make and which call is worth the most points. It can float over any football video on your screen, box and follow the players, show their names and stats, and forecast where they are heading. A 3D view acts out each call using real results, including incompletions, sacks, interceptions and fumbles.

Written in Python. The 3D view is JavaScript, because it runs in a browser.

[docs/DESIGN.md](docs/DESIGN.md) covers the data structures, classes and objects.

## Start it

Needs Python 3.11 or newer.

    pip install -r requirements.txt

| Command | What it does |
|---|---|
| `python -m coordinator watch` | Floats over any video on your screen |
| `python -m coordinator watch BAL` | The same, with the play feed for that team's live game |
| `python -m coordinator live BAL` | Follows a live game in the browser, without the overlay |
| `python -m coordinator replay 401873155` | Replays a finished game in the browser |
| `python -m coordinator games` | Lists games from yesterday to tomorrow |
| `python -m coordinator get-speech` | Downloads the speech model, about 480 MB, so it can listen |

The browser view is at http://localhost:8765 while the app runs. On a Mac, if lightgbm complains about libomp, run `brew install libomp`.

## The overlay

1. Run `watch` and drag a box around the video. The first run downloads the player detector, 36 MB.
2. Boxes and movement paths appear on their own. The shaded area is where the player ends up about half the time, 1.5 seconds on.
3. When both teams are set, it reads the formation and jersey numbers. Names appear a few seconds later.
4. Point at a player, or click a name in the panel, to expand their stats.

The overlay hides itself from screen capture on Windows and macOS so that it doesn't read its own drawing. That also hides it from recordings and screen shares. Add `--show-in-recordings` to record or share it. Newer macOS versions may capture it either way.

On a Mac, allow Screen Recording for your terminal in System Settings. To hear the computer's own sound there, install a loopback device such as BlackHole. Windows and most Linux systems need nothing extra.

Some streaming apps show a black picture to screen capture. The app tells you when that happens and doesn't try to get around it.

## Reading plays with Claude

Boxes, paths and listening are free and stay on your computer. Reading formations, jersey numbers and finished plays uses the Claude API, billed to your account:

    ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

It sends one still frame before a snap and five after the play to Claude Opus 5.6, which keeps requests for 30 days. If that model declines a frame, the API retries on another Claude model. The panel shows the estimated cost, and reading stops at $2 per run unless you set `--budget`.

## How well it works

| Part | Result | Tested on |
|---|---|---|
| Run or pass | 73% right, 77% with the formation known | 2026 plays the models had not seen |
| Exact call out of seven | 56% right | The same plays |
| Gain from the optimal call | about +0.07 points a play, give or take 0.03 | The same plays |
| Movement, 1 second ahead | typical miss 1.3 yards, 1.5 for a straight line | Held-out plays from one 2017 game |
| Finding players | 65% to 79% of players in view | Two films of the app's own 3D scene |
| Speech | 9 to 12 of 12 facts kept | A synthetic announcer over crowd noise |

The shipped models were then refit on all seasons, 2026 included.

## What is not proven

- It has not been used during a live game, on real broadcast video or on real broadcast sound.
- Formation and play reading were tested with a stand-in for the Claude API.
- The overlay ran on a virtual Linux screen, not yet on Windows or macOS.
- Players bunched at the line often share a box or get none.
- Speeds and paths are estimated from how tall players look on screen.
- Names cover current NFL rosters, from week 17 of 2026. Other football gets boxes and paths only.
- Defender ratings barely predict later results, so matchup edges are small and don't affect the optimal call.
- The optimal call leans on play-action for about half of snaps. Defenses would adjust to that.
- The movement in the 3D view is an illustration. Only the results come from real plays.

## Layout

| Folder | Contents |
|---|---|
| `coordinator/` | The app. Start with `models.py`, then `game.py` and `watch.py` |
| `coordinator/data/` | Trained models, rosters and the pool of real plays |
| `coordinator/web/` | The live page, and a finished game as a static page: `python -m http.server -d coordinator/web`, then open `/replay.html` |
| `training/` | Builds the models from public data |
| `tests/` | Checks for every part |

## Rebuild it

Run from the repository root.

    pip install -r training/requirements.txt
    python training/download.py      # public data, into data/
    python training/feat.py
    python training/replay.py        # the replay game, then two scripts that add to it
    python training/sim.py
    python training/guard.py
    python training/train_live.py    # models.pkl and teams.json
    python training/build_app.py     # lineups.json and pool.npz
    python training/train_motion.py  # motion.json

The season and the replay week are set in the scripts. `training/graphics/` builds the 3D player from MakeHuman and CMU motion capture files, which you place in `data/graphics/`.

## Test it

    python tests/test_listen.py
    python tests/test_game.py        # these two need training/download.py first
    python tests/test_feed.py

`test_pages.py` needs Chrome and Playwright. `test_ear.py` needs the speech model and clips from `make_speech_clips.py`. `test_tracking.py`, `test_overlay.py` and `test_screen.py` need films made with `film_scene.py`.

## Credits

- Play data: [nflverse](https://github.com/nflverse/nflverse-data), including FTN charting, and ESPN's unofficial feed, which can change without notice.
- Player tracking: [NFL Big Data Bowl](https://github.com/nfl-football-ops/Big-Data-Bowl).
- Player detector: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache 2.0).
- Speech: NVIDIA Parakeet TDT 0.6B v2 (CC BY 4.0) through sherpa-onnx.
- 3D: three.js (MIT). Player body from [MakeHuman](http://www.makehumancommunity.org) (CC0).
- The motion data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

Not affiliated with the NFL, its teams or ESPN.
