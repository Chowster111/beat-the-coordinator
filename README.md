# Beat the coordinator

A live NFL play-call tool. Before each snap it shows the call the offense is most likely to make and the call it rates as worth the most points, then acts the play out in 3D.

- `app/`: the live app. It runs on your own computer. Start with [app/README.md](app/README.md).
- `replay/`: one finished game (Giants at Lions, 2026 week 16) as a static page. Serve it with `python -m http.server -d replay`.
- `training/`: builds the models and data files from public data.
- `tests/`: checks for the feed reader, the commentary parser and the live state.

## How well it works

Trained on 2022 to 2025 and tested on 2026, which the models had not seen:

| Measure | Result |
|---|---|
| Run or pass predicted correctly | 73% |
| Run or pass, once the formation is known | 77% |
| Exact call out of seven | 56% |
| Estimated gain from the optimal call | about +0.07 points per play (margin about 0.03) |

The files shipped in `app/` were then refit on all seasons, 2026 included.

## What is not proven

- It has not been used during a live game.
- Listening was tested on synthetic speech, not a real broadcast.
- Frame reading was tested against a stand-in reply, not real footage.
- Defender ratings barely predict later results, so matchup edges are small and don't affect the optimal call.
- The optimal call leans on play-action for about half of snaps. Defenses would adjust to that.
- The 3D movement is an illustration. Only the results come from real plays.

## Rebuild it

Run everything from the repository root.

    pip install -r training/requirements.txt
    python training/download.py     # public nflverse files, into data/
    python training/feat.py
    python training/replay.py       # replay game, then the two scripts that add to it
    python training/sim.py
    python training/guard.py
    python training/train_live.py   # app/models.pkl and app/teams.json
    python training/build_app.py    # app/lineups.json and app/pool.npz
    python training/make_page.py    # app/index.html

The season and replay week are written into the scripts, so change them there for a new season.

## Test it

    python tests/test_listen.py
    python tests/test_live.py       # needs training/download.py first
    python tests/test_state.py

`tests/test_ear.py` also needs the speech model, plus clips made by `tests/make_speech_clips.py`, which needs sherpa-onnx older than 2.0 and the `vits-piper-en_US-ryan-medium` voice in `data/`.

## Credits

Data from [nflverse](https://github.com/nflverse/nflverse-data), including FTN charting, and ESPN's unofficial feed. 3D by three.js (MIT). Speech by NVIDIA Parakeet TDT 0.6B v2 (CC BY 4.0) through sherpa-onnx. Not affiliated with the NFL, its teams or ESPN.
