# Beat the coordinator: design document

The app predicts an NFL offense's next call and rates which call is worth the most points, before the snap. It runs on your computer in Python, over a live game, a finished game or any football video.

Four choices shape the design:

- **One `Game` object holds everything known about a game.** The play feed, the sound, the picture and you all write to it. The overlay and the web page only read from it.
- **Each fact remembers its source.** What you enter beats what is heard or seen, so a misheard word can't undo your correction.
- **Fast work stays local.** Finding, following and forecasting players never leaves the computer. Reading names and the score is local too. Still frames go to the Claude API only if you choose that reader, up to a spending limit.
- **Python does the work, JavaScript only draws.** Browsers can't run Python, so the 3D view is the one part in JavaScript.

The code is on [GitHub](https://github.com/Chowster111/beat-the-coordinator).

## How data flows

![Four inputs feed one Game, and both screens read from it](data-flow.png)

The overlay also takes box positions straight from the `Watcher`, because they change several times a second.

One snap goes through these steps:

1. `PlayClock` sees the players stand still and reports “set”.
2. `FreeWatcher` reads the score graphic and jersey close-ups on this computer. With `--reader claude` or `haiku`, `Watcher` sends one numbered frame to Claude and gets a `FormationReading`.
3. Jersey numbers are matched to the roster, and names stay attached to each `Track`.
4. `Game.observe` stores the cues, and `Brain.predict` makes a new `Prediction`.
5. `PlayClock` reports “snap”. `PlayView` updates the routes, the coverage, the chance of a pass, the likeliest target and the ball's path while the play runs. The overlay hides its lines, highlights the likeliest target, and keeps the boxes, names and the man or zone label.
6. `PlayClock` reports “over”. The free reader takes the result from the next down. Claude, if chosen, reads five frames and returns a `PlayReading`.

## Data structures

These are plain dataclasses in `models.py`, unless another file is named. They carry data between classes and hold almost no logic.

| Structure | What it represents | Main fields |
| --- | --- | --- |
| `Player` (frozen) | One rostered player | name, number, position, group, usage, routes, base\_value, zone\_edge, coverage |
| `Situation` (frozen) | The moment before a snap | offense, defense, down, distance, yards\_to\_goal, quarter, clock, scores, timeouts |
| `Cues` | What the formation shows, with None for not seen | shotgun, under, no\_huddle, box, bf (backs), mot (motion), source per cue |
| `Prediction` | The model's answer for one situation | chances and values per call, allowed, predicted, optimal, pass\_chance |
| `PlayRecord` | A finished play beside its prediction | prediction, kind, text, points, player |
| `Heard` | Facts in one sentence of commentary | cues, injuries, pairs, coverage |
| `Note` | One line in the heard and seen list | text, facts |
| `Setting` (`game.py`) | Facts fixed for the whole game | home, away, home\_spread, total, dome, wind |
| `HeldLook` (`game.py`) | A formation read before the feed caught up | offense, down, distance, cues, coverage, at |
| `Track` (`track.py`) | One person followed across frames | id, box, trail, velocity, group, side, jersey, name, team, forecast |
| `Forecast` (`motion.py`) | Where a player may go | path, likely, possible, speed |
| `ShownPlayer` (`watch.py`) | What the overlay draws for a player | box, velocity, label, ends, spread, card, route, target, chosen, why |
| `ScoreGraphic` (`local.py`) | What was read from the score graphic | teams, scores, down, distance, quarter, clock |
| `Roles` (`routes.py`) | Who lines up where | quarterback, line, receivers, backs |
| `RouteBook` (`routes.py`) | 90 versions of every route, each two straight legs and a cut | names, kinds, legs, paths, cut |
| `Look` (`route_calls.py`) | What the offense shows before the snap | people (backs and tight ends), gun |
| `PastCalls` (`playbook.py`) | What the coordinator did in the same spot before | who, where, plays, passed, fields, routes |
| `CallShown` (`playview.py`) | The likely play to show | plays, running, outside, look, past |
| `RouteGuess` (`routes.py`) | Where one receiver may run | routes (names and chances), path, other (the second route's path) |
| `PlayShown` (`playview.py`) | What the overlay draws for a play | lines, paths, passing, defense, ball, away, carrier |
| `CoverageShown` (`coverage.py`) | The coverage to draw | words, man, guards, zones |
| `Card` (`cards.py`) | One player's expandable card | title, brief, sections, alert |
| `Moment` (`cards.py`) | What a player is doing right now | speed, route, target, across, nearest, space |
| `FormationReading`, `PlayReading` (`vision.py`) | Claude's structured replies | the score graphic, jerseys by box, pairs; or call, concept, result, yards |

### Collections and why they were chosen

| Where | Structure | Reason |
| --- | --- | --- |
| `Brain.rosters` | dict of team to list of `Player` | Lineups and jersey lookups always start from a team |
| `Game.guards` | dict of offense to receiver to (defender, source) | One defender per receiver, found by name |
| `Game.out` | dict of team to set of names | Fast checks for who is missing |
| `Track.trail` | deque of 60 (time, x, y) points | Old positions fall off by themselves |
| `Brain._pool` | two NumPy arrays per call | Finds the 300 most similar plays among thousands in one pass |
| `SpeechListener` queue | bounded queue | Drops sound instead of falling behind |

## Classes and objects

Each class has one job. Most runs have one object of each class. `Track` has one object per person on screen.

| Class | File | Job | Main methods |
| --- | --- | --- | --- |
| `Brain` | `brain.py` | Loads the trained models and rosters. Never changes after that | predict, simulate, expected\_points, lineup |
| `Game` | `game.py` | Holds one game's state behind a lock | set\_pending, observe, say, mark\_player, record, matchups, view |
| `EspnFeed` | `feed.py` | Turns ESPN's play feed into changes to a `Game` | update, read\_injuries |
| `NameFinder` | `listen.py` | Finds player names in speech, including misspelled ones | find |
| `SpeechListener` | `listen.py` | Turns sound into sentences on this computer | add |
| `ScreenSource`, `FileSource` | `screen.py` | Supply pictures from the screen or a video file | grab |
| `SystemSound` | `screen.py` | Supplies whatever the computer is playing | stop |
| `PlayClock` | `screen.py` | Spots set, snap and end of play from player speeds | update |
| `PlayerDetector` | `detect.py` | Finds people in a frame | find |
| `PlayerTracker` | `track.py` | Follows people, removes camera movement, asks for forecasts | update, speeds, on\_screen |
| `MotionModel` | `motion.py` | Forecasts each player's next 1.5 seconds | predict |
| `FreeWatcher` | `local.py` | A `Watcher` that reads names, score and results without Claude | read\_formation, apply\_score, name\_players |
| `ScoreReader`, `JerseyReader`, `SideFinder` | `local.py` | Read the score graphic and numbers, and work out which team wears which color | read |
| `PlayView` | `playview.py` | Follows one play from set to finish: roles, routes, target and throw | update |
| `TargetPicker`, `Openness` | `targets.py` | Who the ball is going to after the snap: room, separation, depth and need on a pass. `runner_chances` does it for runs | chances, need |
| `Camera`, `Ground`, `BallFinder` | `playview.py` | Turn screen positions into yards, and find the ball in flight | update |
| `SmoothSpot` | `steady.py` | Steadies one player's position with an OpenCV Kalman filter | see, coast |
| `SteadyLine` | `steady.py` | Eases a drawn line toward each new forecast | update |
| `Held`, `HeldWord` | `steady.py` | Keep numbers and words on screen from flickering | update |
| `CoverageReader` | `coverage.py` | Predicts the coverage and where defenders go. `lined_up` and `followed` measure how defenders stand and move, and `call` words the answer | chances, path |
| `CardMaker` | `cards.py` | Builds a player's card from the game, season and matchup | make |
| `RouteCaller` | `route_calls.py` | Gives the chance of each route before the snap, from the coordinator, team, player, personnel and opposing coordinator | chances, history, depth |
| `Playbook` | `playbook.py` | Looks up a coordinator's past calls in the same spot. `likely_plays` picks the named play whose routes fit best | past, pass\_chance |
| `Learned` | `routes.py` | Holds the route book and the weights learned from tracking | |
| `FrameReader` | `vision.py` | Asks Claude about frames and counts the cost | before\_snap, after\_play |
| `Watcher` | `watch.py` | Runs the picture side and writes results to the `Game` | step, read\_formation, apply\_formation, apply\_play |
| `Overlay`, `Panel`, `BoxLayer`, `RegionPicker` | `overlay.py` | The floating windows | use, pin, pause, refresh |
| `App`, `FeedLoop` | `server.py`, `__main__.py` | The local page's actions, and polling the feed | state, act, start |

### Who owns whom

- `Overlay` owns one `Watcher` for each area you choose.
- `Watcher` owns a `PlayerDetector`, a `PlayerTracker` and a `PlayClock`. It borrows the `Brain`, the `FrameReader` and the `Game`.
- `PlayerTracker` owns the `Track` objects and the `MotionModel`.
- `EspnFeed` creates its `Game`. With video only, the `Watcher` creates the `Game` once it can read both teams.
- `Game` owns its `PlayRecord` history, current `Prediction`, `Cues` and `NameFinder`.

`ScreenSource` and `FileSource` share one interface, `PictureSource`. A new kind of input only needs a `grab` method.

## Threads and shared state

Slow work never blocks the boxes. `Game` is guarded by one lock, and every change goes through its methods.

| Thread | What it does | How often |
| --- | --- | --- |
| Main | Draws the overlay | Boxes 30 times a second, words 3 times |
| Watcher | Finds and follows players | As fast as the computer allows, about 5 times a second in testing |
| Reading | Reads the score and jerseys, or waits for Claude | Before the snap and after each play |
| Speech | Turns sound into sentences | Whenever someone speaks |
| Feed | Polls ESPN | Every 5 seconds |
| Web server | Answers the page | On request, from this computer only |

Between detections, the overlay slides each box along at the player's current speed.

## Models and stored files

| File | Contents | Learned from |
| --- | --- | --- |
| `models.pkl` | Call classifier (LightGBM), points per call (ridge regression), expected points | nflverse plays with FTN charting |
| `habits.json` | How often each coordinator and team passes, and runs outside, in each kind of spot. `Habits` (habits.py) turns it into inputs for the call classifier | nflverse plays and the public play-caller list |
| `web/recent.json` | One finished game: what the app said before each snap, and what was called | ESPN feed and nflverse, by training/replay_recent.py |
| `teams.json` | Team strength, player usage, quarterback ratings | nflverse, through week 17 of 2026 |
| `lineups.json` | Rosters with jersey numbers, routes and coverage results | nflverse rosters, snaps and participation |
| `pool.npz` | Real plays for simulations, failures included | nflverse plays |
| `motion.json` | Weights for the movement forecasts | One 2017 game of NFL Big Data Bowl tracking |
| `route_calls.json` | Weights for the route each receiver runs, and how often each coordinator, team and player used each route | 89,981 charted routes, 2021 to 2025, and estimates for 2026 |
| `past_calls.json` | What all 32 current coordinators called, by personnel, formation, down and distance | nflverse plays since 2021, with a public table of who called them |
| `play_reader.json` | Weights for run or pass | The same 2017 game, 134 plays |
| `target_needs.json` | How much likelier a throw to each depth is, by down and yards needed | 110,023 passes in nflverse play-by-play |
| `coverage.json` | Weights for the coverage by situation, for man or zone by how defenders stand and move, and for defender paths | 2025 charted passes, and the same 2017 game with our own chart |
| `seasons.json` | Season and last game stats for 1,234 players | nflverse, through week 16 of 2026 |

The player detector (YOLOX), the speech model (Parakeet) and the jersey reader (Qwen3.5 2B, through Ollama) are ready-made models, downloaded separately.

## What was measured, and what is untested

| Part | Result | Tested on |
| --- | --- | --- |
| Run or pass | 72% right, 76% knowing shotgun or under center, 77% when the box and backs are counted too | 2026 plays through week 16 the models had not seen |
| Exact call out of seven | 55% right, 60% and 61% with the same cues | The same plays |
| One recent game, Ravens at Bengals, December 31, 2026 | Run or pass right on 108 of 133 plays (81%). Always saying pass: 71%. 73 of 78 when at least 70% sure. 56 of 87 throws went to one of the three likeliest targets | Replayed from play-by-play, no video |
| Failure rates | Incompletions, sacks and interceptions within about 2 points of real rates | 6,000 real 2026 plays |
| Movement, 1 second ahead | Typical miss 1.3 yards, against 1.5 for a straight line | Held-out plays from the one 2017 game |
| Run or pass from movement | 81% right 0.6 seconds after the snap, 89% at 1.2 | Held-out plays from the same game |
| Likeliest target of a pass, before the throw | right 27% of the time from half a second to 3 seconds in, in the top two 54%. Openness and usual share alone: 26%. Guessing gets 1 in 5 | 70 passes from the same game |
| Who has the ball on a run | 85% right one second in, 91% after 1.5. Always picking a back: 64%. All 3 runs by a receiver found | 47 runs from the same game |
| Target, 0.4 seconds after the throw | 86% right | 69 passes from the same game |
| Route name before the snap, out of 13 | 26% right, in the top three 56%. Without coordinator, team, defense and personnel: 25.5% and 55.5%. Always saying the position's commonest: 21% and 51% | 17,324 charted routes from 2025 the model had not seen |
| Route name from movement | 46% right 1 second after the snap, 67% at the throw, in the top two 84% | About 69 throws in the 2017 game, against the league's charting, with exact positions |
| Route name from video, at the throw | 16 of 30 receivers | Eight real plays acted out by the app's 3D players |
| Man or zone from how defenders stand and move, 2 seconds after the snap | Says man on 51% of passes, right 94%. Says zone on 23%, right 87%. Not sure on the rest | 65 passes of the 2017 game, each scored by a reader that had not seen it. Charted by Claude from the players' paths, since nobody publishes labels |
| The same at the snap | Says man on 37%, right 92%. Says zone on 23%, right 80% | The same passes |
| Man or zone from video | 6 right, 0 wrong, 6 not sure | Six real plays acted out by the app's 3D players, each read at two frame rates |
| Route lines, 2 seconds ahead from before the snap | Average miss 5.2 yards, against 7.3 for a straight line | The same 2017 game |
| Man or zone, before the snap | 71% right, against 70% for always saying zone | 11,323 passes from 2025 the model had not seen |
| Exact coverage, before the snap | 34% right, against 31% for always saying the commonest | The same passes |
| Who guards whom | 53% right at the snap, 62% after 2 seconds | 79 passes from the 2017 game |
| Free reader | Down and teams 12 of 12 stills, 9 of 9 names shown | Pictures from the app's own 3D scene |
| Finding players | 65% to 79% of players in view | Two filmed plays from the app's own 3D scene |
| Keeping the right box on a player | 97% of frames | The same two films |
| Speech | 9 to 12 of 12 facts kept | A synthetic announcer over synthetic crowd noise |

**Not tested yet:**

- A real NFL broadcast, picture or sound, and a live game. Real footage so far is short college clips
- The names of plays. Nobody publishes which play was called, so they are the app's own reading
- A real Claude reply. Tests use a stand-in
- The overlay on Windows or macOS. It ran on a virtual Linux screen

**Known limits:**

- A route can't be known before the snap. The line shows the likeliest one, which is right about 1 time in 4. Coordinators vary their calls on purpose, so their history adds little.
- The league's route charting for 2026 isn't out, so this season's routes are estimated from how deep and where each pass went, right about half the time.
- Route shapes were written by hand and checked on one 2017 game, the only full tracking data that is public.
- After the first second of a play, a named route's line misses by more yards than a straight line would. That is the cost of showing a real route.
- On film, route names are weaker than on exact tracking, because players hide each other. The throw was missed in 9 of 10 readings of real plays.
- Man or zone is learned from one 2017 game in which 68% of the charted passes were man. Teams disguise differently today, so expect it to be less accurate. Charted passes that were too short or mixed to label, 14 of 79, are left out of the scores.
- Players bunched at the line of scrimmage often share a box or get none.
- Yards are measured from the field's yard lines (`field_lines.py`). That needs a high, wide camera. Otherwise only boxes are drawn.
- Names need a readable jersey number and a current NFL roster. College and older games get boxes and paths only.
- Some streaming apps black out screen capture. The app reports it and doesn't work around it.
