# Beat the coordinator, live

Runs on your own computer. Needs Python 3.11 or newer and Chrome.

## Start it

    pip install numpy lightgbm
    python live.py              # lists the games
    python live.py BAL          # follows that team's game

Then open http://localhost:8765. To try it on a finished game: `python live.py --replay 401873155`.
On a Mac, if lightgbm complains about libomp, run `brew install libomp`.

## Let it listen (free, stays on your computer)

    pip install sherpa-onnx
    python live.py --get-speech   # one 480 MB download

Restart the app, press **Share the game**, pick the browser tab showing the game and turn on its audio. It picks up formations, box counts, man or zone, injuries and "Phillips on St. Brown".

## Let it read formations (billed to your Claude API account)

    pip install anthropic
    ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart

Tick **Read formations from the picture**. It sends one still frame per snap to Claude Opus 5.6 and shows a running cost estimate. That model keeps requests for 30 days. If it declines a frame, the API retries on another Claude model (the `fallbacks` line in eyes.py).
Many streaming apps black out shared video. The app tells you if that happens; use **Use camera and mic** pointed at the screen instead.

## Good to know

- Plays come from ESPN's unofficial feed, which can lag or change without notice.
- If your stream runs behind the feed, raise "Hold the play feed back".
- Team strength, lineups and matchups are from week 17 of 2026. They need rebuilding for later weeks.
- Anything you tap or type beats what it hears, and what it hears never marks a player out until you confirm.
- Matchup edges are small and don't change the optimal call.

Data: nflverse (FTN charting included) and ESPN. Speech: NVIDIA Parakeet TDT 0.6B v2 (CC BY 4.0) through sherpa-onnx. 3D: three.js (MIT).
