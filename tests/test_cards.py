"""Player cards: today's numbers from a real ESPN box score, season numbers, and injuries."""

import json
import sys

sys.path.insert(0, ".")
from coordinator.brain import Brain  # noqa: E402
from coordinator.cards import CardMaker, Moment  # noqa: E402
from coordinator.feed import EspnFeed  # noqa: E402

brain = Brain()
data = json.load(open("data/espn_401873155.json"))
feed = EspnFeed(brain, data)
feed.update(data)
game, maker = feed.game, CardMaker(brain)


def card(team, name, now=Moment()):
    player = next(p for p in brain.rosters[team] if p.name == name)
    return maker.make(team, player, game, now)


game.guards["DET"]["Jameson Williams"] = ("Colton Hood", "sound")
moment = Moment(speed=7.0, route="post", route_chance=0.6, target=0.31, space=2.4)
receiver = card("DET", "Jameson Williams", moment)
print(receiver.title, *receiver.brief, sep="\n  ")
for heading, lines in receiver.sections:
    print(f"  {heading}: {lines}")
sections = dict(receiver.sections)
assert sections["Today"] == ["6 caught, 6 targets, 94 yards", "1 carry, 6 yards"]
assert sections["This play"][:2] == ["31% to get the ball", "Looks like a post (60%)"]
assert sections["Matchup"][0] == "Guarded by Colton Hood"
assert dict(card("NYG", "Colton Hood").sections)["Matchup"][0] == "Guarding Jameson Williams"
assert card("DET", "Jahmyr Gibbs").alert == "Questionable, hip"
assert dict(card("NYG", "Arvell Reese").sections)["Today"][0].startswith("11 tackles, 1 sack")
replay = EspnFeed(brain, data, replay=True)
replay.update(data, 20)
assert not replay.game.tonight  # the final numbers would give away the ending
every = [maker.make(t, p, None, Moment()) for t, ps in brain.rosters.items() for p in ps]
filled = sum(len(c.sections) > 1 for c in every)
print(f"cards: {filled} of {len(every)} players have more than their role")
