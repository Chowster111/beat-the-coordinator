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
| `python -m coordinator film clip.mp4 out.mp4` | Draws the same onto a saved clip |
| `python -m coordinator games` | Lists games from yesterday to tomorrow |
| `python -m coordinator get-speech` | Downloads the speech model, about 480 MB, so it can listen |

The browser view is at http://localhost:8765 while the app runs. On a Mac, if lightgbm complains about libomp, run `brew install libomp`.

## The overlay

1. Run `watch` and drag a box around the video. The first run downloads the player detector, 36 MB.
2. Boxes and movement paths appear on their own. The shaded area is where the player ends up about half the time, 1.5 seconds on.
3. When both teams are set, it reads the formation and jersey numbers. Names appear a few seconds later.
4. Point at a player for two lines about them, and keep pointing for the full card. Clicking a name in the panel keeps the card open in a corner.

The card covers this play, the matchup, today's stats, the season, recent form, role, last game and injuries. Today's stats need the play feed. Season stats run through week 16 of 2026.

The overlay hides itself from screen capture on Windows and macOS so that it doesn't read its own drawing. That also hides it from recordings and screen shares. Add `--show-in-recordings` to record or share it. Newer macOS versions may capture it either way.

On a Mac, allow Screen Recording for your terminal in System Settings. To hear the computer's own sound there, install a loopback device such as BlackHole. Windows and most Linux systems need nothing extra.

Some streaming apps show a black picture to screen capture. The app tells you when that happens and doesn't try to get around it.

## Routes and coverage

- Before the snap, each receiver and running back gets the likeliest of 13 routes, such as a slant, an out or a post. The whole route is drawn with its real cut, and its name, depth and chance at the tip.
- The pick rests on past NFL games: what the coordinator now calling the plays called before, for any team, since 2021; what this team throws to this season; who is on the field (backs and tight ends) and whether the quarterback is in the shotgun; the player's own routes, also under this coordinator; the other team's defensive coordinator; and the down, distance and coverage.
- The routes are chosen together, so they make up one common play such as mesh or smash. A box in the corner names it, with what this coordinator did in the same spot before.
- Play names are the app's own reading. Nobody publishes which play was called. During the play it is compared with how the player really moves, so the name, the chance and the line change.
- Yards are measured from the field's own paint: yard lines, hash marks and the sideline. Routes are drawn only when that works, which takes a high, wide view such as the main broadcast camera. From low or close cameras you get boxes only.
- Officials and people on the sideline are left out.
- A label in the corner says man or zone, with the likeliest type. It uses the situation, how close defenders stand to the receivers, how deep the safeties are and, after the snap, how closely defenders stay with the receiver they lined up on. It says "not sure" unless man reaches 60% or zone 80%.
- Before the snap, shaded patches show zones and dotted lines show who guards whom.
- When the play starts, every line, zone and arrow goes away. The boxes, names and the man or zone label stay.
- Pink marks the likeliest target. Once the play starts they glow, with a ring on the grass and how open and how deep they are. On a pass it weighs room, separation, depth and the yards needed, and on a run who is meeting the quarterback. After the throw, the highlight follows the ball's flight to the receiver it is heading for.

If the arrows point the wrong way, press "Swap ball" in the panel. To draw all this onto a saved clip:

    python -m coordinator film clip.mp4 out.mp4 --offense NYG --defense DET

Add `--open "Malachi Fields"` to keep one player's card open in the clip.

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
| Run or pass | 72% right, 76% knowing shotgun or under center, 77% when the box and backs are counted too | 2026 plays through week 16 the models had not seen |
| Exact call out of seven | 55% right, 60% and 61% with the same cues | The same plays |
| One recent game, Ravens at Bengals, December 31, 2026 | Run or pass right on 108 of 133 plays (81%). Always saying pass: 71%. 73 of 78 when at least 70% sure. 56 of 87 throws went to one of the three likeliest targets | Replayed from play-by-play, no video |
| Gain from the optimal call | about +0.07 points a play, give or take 0.03 | The same plays |
| Movement, 1 second ahead | typical miss 1.3 yards, 1.5 for a straight line | Held-out plays from one 2017 game |
| Run or pass from movement | 81% right 0.6 seconds after the snap, 89% at 1.2 | Held-out plays from one 2017 game |
| Route name before the snap, out of 13 | 26% right, in the top three 56%. Without coordinator, team, defense and personnel: 25.5% and 55.5%. Always saying the position's commonest: 21% and 51% | 17,324 charted routes from 2025 the model had not seen |
| Route name from movement | 46% right 1 second after the snap, 67% at the throw, in the top two 84% | About 69 throws in the 2017 game, against the league's charting, with exact positions |
| Route name from video, at the throw | 16 of 30 receivers | Eight real plays acted out by the app's 3D players |
| Man or zone from how defenders stand and move, 2 seconds after the snap | Says man on 51% of passes, right 94%. Says zone on 23%, right 87%. Not sure on the rest | 65 passes of the 2017 game, each scored by a reader that had not seen it. Charted by Claude from the players' paths, since nobody publishes labels |
| The same at the snap | Says man on 37%, right 92%. Says zone on 23%, right 80% | The same passes |
| Man or zone from video | 6 right, 0 wrong, 6 not sure | Six real plays acted out by the app's 3D players, each read at two frame rates |
| Real footage, high and wide view | Right offense in 3 of 3 clips, right quarterback and receivers in 2 of 2 that start early enough | College plays filmed from the stands. The app was adjusted on these same clips |
| Real footage, low or close view | No routes drawn in 8 of 8 clips | Clips the app was not adjusted on |
| Route lines before the snap | average miss 5.2 yards after 2 seconds, 7.3 for a straight line | The same 2017 game |
| Man or zone, before the snap | 71% right, 70% for always saying zone | 11,323 passes from 2025 the model had not seen |
| Exact coverage, before the snap | 34% right, 31% for always saying the commonest. In the top two 60% | The same passes |
| Who guards whom | 53% right at the snap, 62% after 2 seconds, judged by the nearest defender at the throw | 79 passes from the 2017 game |
| Likeliest target of a pass, before the throw | right 27% of the time from half a second to 3 seconds in, in the top two 54%. Openness and usual share alone: 26%. Guessing gets 1 in 5 | 70 passes from the same game |
| Who has the ball on a run | 85% right one second in, 91% after 1.5. Always picking a back: 64%. All 3 runs by a receiver found | 47 runs from the same game |
| Likeliest target, 0.4 seconds after the throw | 86% right | The same passes, with exact ball positions |
| Free reader, score graphic | down and teams 12 of 12, every detail 8 of 12 | Stills drawn by the app |
| Free reader, jersey numbers | 9 of 9 names shown were right | One film of the app's own 3D scene, from behind |
| Finding players | 65% to 79% of players in view | Two films of the app's own 3D scene |
| Speech | 9 to 12 of 12 facts kept | A synthetic announcer over crowd noise |

The shipped models were then refit on all seasons, 2026 included.

## What is not proven

- It has not been used during a live game, on a real NFL broadcast or on real broadcast sound. On real footage it has seen only short college clips filmed from the stands.
- On those clips the throw was not noticed. On one, the highlight stays on the open back and receivers. On the other it picks the back on a fake handoff, because the receivers leave the picture.
- Reading with Claude was tested with a stand-in for the API.
- A route can't be known before the snap. The line shows the likeliest one, which is right about 1 time in 4. Coordinators vary their calls on purpose, so their history adds less than you might expect.
- The routes of 2026 come out after the season. Until then this season's are estimated from how deep and where each pass went, which names the right route about half the time.
- Coordinators in their first year of calling plays have only this season behind them.
- Route shapes were written by hand and checked on one 2017 game, the only full tracking data that is public.
- After the first second of a play, a named route's line misses by more yards than a straight line would. That is the cost of showing a real route.
- On film, route names are weaker than on exact tracking, because players hide each other. The throw was missed in 9 of 10 readings of real plays.
- From the situation alone, man or zone is barely better than guessing. How defenders stand and move is what tells.
- Man or zone is learned from one 2017 game in which 68% of the charted passes were man. Teams disguise differently today, so expect it to be less accurate. Charted passes that were too short or mixed to label, 14 of 79, are left out of the scores.
- Today's stats were tested with one finished game's saved feed.
- Jersey numbers were readable only from behind.
- The overlay ran on a virtual Linux screen, not yet on Windows or macOS.
- Players bunched at the line often share a box or get none.
- Without visible yard lines, no routes are drawn, and speeds are estimated from how tall players look on screen.
- A team in white shirts and black pants could be taken for officials when only a few of them are in view.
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
    python training/train_live.py    # models.pkl, teams.json and habits.json. --score tests on 2026 first
    python training/train_targets.py    # target_needs.json, and a check of who gets the ball
    python training/replay_recent.py 401873156 2026_17_BAL_CIN    # recent.json, the game in replay.html
    python training/build_app.py     # lineups.json and pool.npz
    python training/train_motion.py  # motion.json
    python training/train_routes.py  # play_reader.json
    python training/train_route_calls.py  # route_calls.json. With --score, how well it does on 2025
    python training/build_past_calls.py   # past_calls.json
    python training/score_routes.py  # checks route names against the league's charting
    python training/train_coverage.py  # coverage.json
    python training/build_seasons.py   # seasons.json

The season and the replay week are set in the scripts. `training/graphics/` builds the 3D player from MakeHuman and CMU motion capture files, which you place in `data/graphics/`.

## Test it

    python tests/test_listen.py
    python tests/test_routes.py
    python tests/test_field.py
    python tests/test_playbook.py
    python tests/test_targets.py
    python tests/test_game.py        # these two need training/download.py first
    python tests/test_feed.py

`test_pages.py` needs Chrome and Playwright. `test_ear.py` needs the speech model and clips from `make_speech_clips.py`. `test_local.py` checks the free reader, and `test_cards.py` the player cards. `test_tracking.py`, `test_playview.py`, `test_coverage.py`, `test_overlay.py` and `test_screen.py` need films made with `film_scene.py`. Its `real` option films a real 2017 play from tracking data.

## Credits

- Play data: [nflverse](https://github.com/nflverse/nflverse-data), including FTN charting, and ESPN's unofficial feed, which can change without notice.
- Player tracking: [NFL Big Data Bowl](https://github.com/nfl-football-ops/Big-Data-Bowl).
- Player detector: [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) (Apache 2.0).
- Free reading: RapidOCR and Qwen3.5 2B (both Apache 2.0).
- Speech: NVIDIA Parakeet TDT 0.6B v2 (CC BY 4.0) through sherpa-onnx.
- 3D: three.js (MIT). Player body from [MakeHuman](http://www.makehumancommunity.org) (CC0).
- The motion data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.

Not affiliated with the NFL, its teams or ESPN.
