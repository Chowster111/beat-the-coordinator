"""Commentary sentences and the facts that should come out of them."""

import sys

sys.path.insert(0, ".")
from coordinator.brain import Brain  # noqa: E402
from coordinator.listen import NameFinder, hear  # noqa: E402

BROWN, LAPORTA, JAMO = "Amon-Ra St. Brown", "Sam LaPorta", "Jameson Williams"
CASES = [  # sentence, cues, injured, (receiver, defender), coverage
    ("Goff in the shotgun, Gibbs to his left.", dict(shotgun=1, under=0), [], [], None),
    (
        "They go no huddle here, under center.",
        dict(no_huddle=1, shotgun=0, under=1),
        [],
        [],
        None,
    ),
    ("Eight in the box for the Giants.", dict(box=8), [], [], None),
    ("Amon-Ra St. Brown is shaken up on the play.", {}, [BROWN], [], None),
    ("Saint Brown is limping off.", {}, [BROWN], [], None),
    ("Penei Sewell is not injured.", {}, [], [], None),
    (
        "Andru Phillips is lined up across from Jameson Williams.",
        {},
        [],
        [(JAMO, "Andru Phillips")],
        None,
    ),
    ("Phillips on St. Brown, man to man.", {}, [], [(BROWN, "Andru Phillips")], "man"),
    ("LaPorta covered by Reese.", {}, [], [(LAPORTA, "Arvell Reese")], None),
    ("La Porta matched up with Holland out there.", {}, [], [(LAPORTA, "Jevon Holland")], None),
    (
        "And it's Colton Hood one on one with Jameson Williams.",
        {},
        [],
        [(JAMO, "Colton Hood")],
        None,
    ),
    ("Goff throws to Williams, tackled by Phillips.", {}, [], [], None),
    ("Pass broken up by Hood. Williams wanted a flag.", {}, [], [], None),
    ("They like the inside zone run from here.", {}, [], [], None),
    ("The Giants drop into zone coverage.", {}, [], [], "zone"),
    ("Looks like cover two.", {}, [], [], "zone"),
    ("Gibbs gets to the end zone.", {}, [], [], None),
    ("under the hood for the review, a new branch of the family", {}, [], [], None),
    ("Gibs in the backfield, he's hurt.", {}, ["Jahmyr Gibbs"], [], None),
]

names = NameFinder(Brain().rosters, ("NYG", "DET"))
wrong = 0
for text, cues, hurt, pairs, coverage in CASES:
    h = hear(text, names, "DET")
    got = (h.cues, [name for _, name in h.injuries], h.pairs, h.coverage)
    if got != (cues, hurt, pairs, coverage):
        wrong += 1
        print("MISSED", text, got)
print(f"commentary: {len(CASES) - wrong} of {len(CASES)} right")
sys.exit(wrong > 0)
