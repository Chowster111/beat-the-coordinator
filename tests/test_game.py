"""Priority between sources, held formations, absences, and a game followed from video only."""

import json
import sys

sys.path.insert(0, ".")
from coordinator.brain import Brain  # noqa: E402
from coordinator.feed import EspnFeed  # noqa: E402
from coordinator.vision import FormationReading, PlayReading  # noqa: E402
from coordinator.watch import Watcher  # noqa: E402

BROWN = "Amon-Ra St. Brown"
SIZES = dict(ol=5, qb=1, rb=1, te=1, wr=3, cb=3, s=2, dl=4, lb=2)
brain = Brain()
number = {(t, p.name): p.number for t, ps in brain.rosters.items() for p in ps}
data = json.load(open("data/espn_401873155.json"))


def formation(**changes) -> FormationReading:
    fields = dict(
        view="presnap", offense="DET", defense="NYG", offense_score=7, defense_score=3,
        quarter=2, clock="8:41", down=2, distance=6, goal_to_go=False, yards_to_goal=44,
        quarterback="shotgun", backs=1, box=6, coverage="man",
        players=[
            dict(box=1, side="offense", jersey=number["DET", BROWN]),
            dict(box=2, side="defense", jersey=number["NYG", "Andru Phillips"]),
            dict(box=3, side="offense", jersey=99),
            dict(box=4, side="defense", jersey=98),
        ],
        pairs=[
            dict(receiver_box=1, defender_box=2),
            dict(receiver_box=3, defender_box=4),
        ],
    )  # fmt: skip
    return FormationReading(**{**fields, **changes})


# With the ESPN feed
feed = EspnFeed(brain, data, replay=True)
game, step = feed.game, 1
while not (game.pending and game.pending.offense == "DET" and game.pending.down < 4):
    feed.update(data, step)
    step += 1
watcher = Watcher(brain, game=game)
s = game.pending
before = game.prediction.pass_chance
watcher.apply_formation(formation(down=s.down, distance=s.distance), game.history_mark())
view = game.view()
json.dumps(view)
assert view["guard"][BROWN] == ["Andru Phillips", "video"], view["guard"]
assert len({d for d, _ in view["guard"].values()}) == len(view["guard"])
assert game.prediction.pass_chance != before and game.cues.bf == 1
print("game: a formation on screen changes the prediction and the matchups")

game.say("Man coverage, eight in the box", "typed")
game.say("looks like zone coverage, six in the box")
assert game.coverage == "man" and game.cues.box == 8
game.observe({}, None, [(BROWN, "Nic Jones")], "you")
game.say("Phillips on St. Brown")
assert game.view()["guard"][BROWN][0] == "Nic Jones"
print("game: what you enter beats what is heard")

# A formation read before the feed catches up waits for that down
start, target = step - 1, None
probe = EspnFeed(brain, data, replay=True)
k = start
probe.update(data, k)
while target is None:
    k += 1
    old = probe.game.pending
    probe.update(data, k)
    new = probe.game.pending
    if new and new.offense == "DET" and new.down < 4 and not new.same_down(s.down, s.distance):
        target = new
feed.update(data, start)
early = formation(down=target.down, distance=target.distance, players=[], pairs=[])
watcher.apply_formation(early, game.history_mark())
assert game.held is not None
for i in range(start + 1, k + 1):
    feed.update(data, i)
assert game.held is None and game.cues.bf == 1
print("game: an early formation is kept until the feed reaches that down")

game.mark_player("DET", "Jameson Williams", True)
view = game.view()
assert "Jameson Williams" not in [row[0] for row in view["L"]["DET"]["wr"]]
teams = list(brain.rosters)
for team in teams:
    eleven = brain.lineup(team, teams[0] if team != teams[0] else teams[1], set())
    assert all(len(eleven[spot]) == size for spot, size in SIZES.items()), team
print(f"game: absences leave the lineup, and all {len(teams)} teams fill one")

# Video only
solo = Watcher(brain)
solo.apply_formation(formation(offense="Ohio State"))
assert solo.game is None
solo.apply_formation(formation())
s = solo.game.pending
assert (s.offense, s.down, s.distance, s.yards_to_goal, s.quarter) == ("DET", 2, 6, 44, 2)
play = PlayReading(
    call="Dropback pass", concept="mesh", coverage="man", result="complete", yards=12,
    summary="Short crossing pass for a first down.",
)  # fmt: skip
solo.apply_play(play, solo.game.prediction)
assert len(solo.game.history) == 1 and 0.3 < solo.game.history[0].points < 2.5
worse = PlayReading(**{**play.model_dump(), "result": "intercepted"})
solo.apply_play(worse, solo.game.prediction)
assert solo.game.history[1].points < -2
json.dumps(solo.game.view())
print("game: video alone gives a situation, a prediction and finished plays")
