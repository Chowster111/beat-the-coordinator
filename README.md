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
| `python -m coordinator film clip.mp4 out.mp4` | Draws boxes, routes and the ball onto a saved clip |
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

## Routes, target and ball

- Before the snap, an arrow shows each receiver's most likely route. The arrows and the chance of a pass change as players move.
- Pink corner brackets mark the likeliest target. After the throw, they follow the ball's flight to the receiver it is heading for.
- An orange line traces the ball. It is solid where the ball was seen and dotted where its place is assumed.

If the arrows point the wrong way, press "Swap ball" in the panel. To draw all this onto a saved clip:

    python -m coordinator film clip.mp4 out.mp4 --offense NYG --defense DET

## Reading names and score

This is free and stays on your computer. [RapidOCR](https://github.com/RapidAI/RapidOCR) reads the score graphic. A small vision model, Qwen3.5 2B, reads jersey numbers through [Ollama](https://ollama.com):

    ollama pull qwen3.5:2b

Without Ollama, everything works except the names. Each number took about a second on a 4-core processor with no graphics card, so names fill in over a few snaps.

The free reader can't name coverages or describe a finished play from pictures. It takes play results from the next down, the commentary and the play feed. Claude can read those too, billed to your account:

    ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
    python -m coordinator watch --reader haiku    # or claude, for Claude Opus 5.6

It sends one still frame before a snap and five after the play. The panel shows the estimated cost, and reading stops at $2 per run unless you set `--budget`. Opus 5.6 keeps requests for 30 days, and if it declines a frame the API retries on another Claude model.

## How well it works

| Part | Result | Tested on |
|---|---|---|
| Run or pass | 73% right, 77% with the formation known | 2026 plays the models had not seen |
| Exact call out of seven | 56% right | The same plays |
| Gain from the optimal call | about +0.07 points a play, give or take 0.03 | The same plays |
| Movement, 1 second ahead | typical miss 1.3 yards, 1.5 for a straight line | Held-out plays from one 2017 game |
| Run or pass from movement | 81% right 0.6 seconds after the snap, 89% at 1.2 | Held-out plays from one 2017 game |
| Route lines before the snap | typical miss 5.6 yards after 2 seconds, 7.3 for a straight line | The same game |
| Likeliest target, before the throw | right about 1 time in 3, guessing gets 1 in 5 | 69 passes from the same game |
| Likeliest target, 0.4 seconds after the throw | 86% right | The same passes, with exact ball positions |
| Free reader, score graphic | down and teams 12 of 12, every detail 8 of 12 | Stills drawn by the app |
| Free reader, jersey numbers | 9 of 9 names shown were right | One film of the app's own 3D scene, from behind |
| Finding players | 65% to 79% of players in view | Two films of the app's own 3D scene |
| Speech | 9 to 12 of 12 facts kept | A synthetic announcer over crowd noise |

The shipped models were then refit on all seasons, 2026 included.

## What is not proven

- It has not been used during a live game, on real broadcast video or on real broadcast sound.
- Reading with Claude was tested with a stand-in for the API.
- Routes were learned from 134 plays of one 2017 game, the only full tracking data that is public.
- Route lines beat a straight line before the snap and just after it. From about one second in, they are no better. On the app's own films they were worse than a straight line.
- Jersey numbers were readable only from behind.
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
    python training/train_routes.py  # play_reader.json

The season and the replay week are set in the scripts. `training/graphics/` builds the 3D player from MakeHuman and CMU motion capture files, which you place in `data/graphics/`.

## Test it

    python tests/test_listen.py
    python tests/test_game.py        # these two need training/download.py first
    python tests/test_feed.py

`test_pages.py` needs Chrome and Playwright. `test_ear.py` needs the speech model and clips from `make_speech_clips.py`. `test_local.py` checks the free reader. `test_tracking.py`, `test_playview.py`, `test_overlay.py` and `test_screen.py` need films made with `film_scene.py`.

## Credits

- Play data: [nflverse](https://github.com/nflverse/nflverse-data), including FTN charting, and ESPN's unofficial feed, which can change without notice.
- Player tracking: [NFL Big Data Bowl](https://github.com/nfl-football-ops/Big-Data-Bowl).
- Player detector: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache 2.0).
- Free reading: RapidOCR and Qwen3.5 2B (both Apache 2.0).
- Speech: NVIDIA Parakeet TDT 0.6B v2 (CC BY 4.0) through sherpa-onnx.
- 3D: three.js (MIT). Player body from [MakeHuman](http://www.makehumancommunity.org) (CC0).
- The motion data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

Not affiliated with the NFL, its teams or ESPN.
