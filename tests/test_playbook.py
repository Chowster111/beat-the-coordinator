"""The coordinator's past calls and the named plays.

python tests/test_playbook.py
"""

import sys

sys.path.insert(0, ".")
from coordinator.models import Situation  # noqa: E402
from coordinator.playbook import PLAYS, Playbook, likely_plays, spots  # noqa: E402
from coordinator.playview import CallShown  # noqa: E402
from coordinator.route_calls import Look, RouteCaller  # noqa: E402
from coordinator.watch import call_words  # noqa: E402

book, caller = Playbook(), RouteCaller()
assert len(book.callers) == 32
for groups in PLAYS.values():
    assert all(route in caller.names for row in groups for route in row)

# Three receivers on the right, one on the left, one back: outside in, strong side first.
across, backs = [20, -18, 8, 4, 1], [False, False, False, False, True]
where = spots(across, backs)
assert where == [(0, 0), (1, 0), (0, 1), (0, 2), (2, 0)]

# When everyone's routes point to one play, that is the play.
for name in ("Mesh", "Smash", "Four verticals"):
    sure = []
    for group, place in where:
        chances = dict.fromkeys(caller.names, 0.02)
        chances[PLAYS[name][group][place]] = 0.76
        sure.append(chances)
    assert likely_plays(sure, where)[0][0] == name

medium = Situation("KC", "BUF", 3, 6, 50, 2, "8:00")
first = Situation("KC", "BUF", 1, 10, 50, 2, "8:00")
look = Look("11", "gun")
for team in book.callers:  # also for someone who just took over, by what the team did
    past = book.past(Situation(team, "BUF", 1, 10, 50, 2, "8:00"), look)
    assert past and past.plays >= 25 and 0 < past.passed < 1, team
assert book.past(medium, look).passed > book.past(first, look).passed + 0.15
assert "11 personnel" in book.past(medium, look).where
for team in book.callers:  # a rare spot falls back to everything else this coordinator called
    book.past(Situation(team, "BUF", 2, 1, 50, 2, "8:00"), Look("", "under"))
assert book.past(Situation("XYZ", "BUF", 1, 10, 50, 2, "8:00"), look) is None

# The same receiver gets other chances from another coordinator, and with other people on.
run = {t: caller.chances("rec", 15, False, Situation(t, "BUF", 1, 10, 50, 2, "8:00"), look=look)
       for t in book.callers}  # fmt: skip
gos = sorted((c["GO"], t) for t, c in run.items())
print(
    f"1st and 10, outside receiver, go route: {gos[0][1]} {gos[0][0]:.0%} to {gos[-1][1]} {gos[-1][0]:.0%}"
)
assert gos[-1][0] > 1.2 * gos[0][0]
heavy = caller.chances("rec", 15, False, first, look=Look("13", "under"))
assert abs(sum(heavy.values()) - 1) < 1e-6 and heavy != run["KC"]

words = call_words(
    CallShown(["Mesh", "Stick", "Smash"], 0.1, False, look, {}, book.past(medium, look))
)
print("\n".join(words))
assert words[0] == "Likely pass, 90%: mesh" and "Andy Reid" in words[2]
assert call_words(CallShown(["Mesh", "Stick"], 0.7, True, look, {}))[0] == "Likely outside run, 70%"
