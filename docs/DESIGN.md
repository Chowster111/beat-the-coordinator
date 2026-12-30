# Beat the coordinator: design document

The app predicts an NFL offense's next call and rates which call is worth the most points, before the snap. It runs on your computer in Python, over a live game, a finished game or any football video.

Four choices shape the design:

- **One `Game` object holds everything known about a game.** The play feed, the sound, the picture and you all write to it. The overlay and the web page only read from it.
- **Each fact remembers its source.** What you enter beats what is heard or seen, so a misheard word can't undo your correction.
- **Fast work stays local.** Finding, following and forecasting players never leaves the computer. Only still frames go to the Claude API, up to a spending limit.
- **Python does the work, JavaScript only draws.** Browsers can't run Python, so the 3D view is the one part in JavaScript.

The code is on [GitHub](https://github.com/Chowster111/beat-the-coordinator).

## How data flows

![Four inputs feed one Game, and both screens read from it](data-flow.png)

The overlay also takes box positions straight from the `Watcher`, because they change several times a second.

One snap goes through these steps:

1. `PlayClock` sees the players stand still and reports “set”.
2. `Watcher` sends one frame with numbered boxes to Claude and gets a `FormationReading`.
3. Jersey numbers are matched to the roster, and names stay attached to each `Track`.
4. `Game.observe` stores the cues, and `Brain.predict` makes a new `Prediction`.
5. `PlayClock` reports “snap”. `MotionModel` forecasts every player's path while the play runs.
6. `PlayClock` reports “over”. Claude reads five frames of the play and returns a `PlayReading`.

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
| `ShownPlayer` (`watch.py`) | What the overlay draws for a player | box, velocity, label, ends, spread, card |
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
| Reading | Waits for Claude, one request at a time | Before the snap and after each play |
| Speech | Turns sound into sentences | Whenever someone speaks |
| Feed | Polls ESPN | Every 5 seconds |
| Web server | Answers the page | On request, from this computer only |

Between detections, the overlay slides each box along at the player's current speed.

## Models and stored files

| File | Contents | Learned from |
| --- | --- | --- |
| `models.pkl` | Call classifier (LightGBM), points per call (ridge regression), expected points | nflverse plays with FTN charting |
| `teams.json` | Team strength, player usage, quarterback ratings | nflverse, through week 17 of 2026 |
| `lineups.json` | Rosters with jersey numbers, routes and coverage results | nflverse rosters, snaps and participation |
| `pool.npz` | Real plays for simulations, failures included | nflverse plays |
| `motion.json` | Weights for the movement forecasts | One 2017 game of NFL Big Data Bowl tracking |

The player detector (YOLOX) and the speech model (Parakeet) are ready-made models. The app downloads them separately.

## What was measured, and what is untested

| Part | Result | Tested on |
| --- | --- | --- |
| Run or pass | 73% right, 77% with the formation known | 2026 plays the models had not seen |
| Exact call out of seven | 56% right | The same plays |
| Failure rates | Incompletions, sacks and interceptions within about 2 points of real rates | 6,000 real 2026 plays |
| Movement, 1 second ahead | Typical miss 1.3 yards, against 1.5 for a straight line | Held-out plays from the one 2017 game |
| Finding players | 65% to 79% of players in view | Two filmed plays from the app's own 3D scene |
| Keeping the right box on a player | 97% of frames | The same two films |
| Speech | 9 to 12 of 12 facts kept | A synthetic announcer over synthetic crowd noise |

**Not tested yet:**

- Real broadcast video or sound, and a live game
- A real Claude reply. Tests use a stand-in
- The overlay on Windows or macOS. It ran on a virtual Linux screen

**Known limits:**

- Players bunched at the line of scrimmage often share a box or get none.
- Yards on screen are estimated from player height, so speeds and paths are approximate.
- Names need a readable jersey number and a current NFL roster. College and older games get boxes and paths only.
- Some streaming apps black out screen capture. The app reports it and doesn't work around it.
