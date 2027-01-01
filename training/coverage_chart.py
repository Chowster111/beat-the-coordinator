"""Man or zone on the 79 passes of Chiefs at Patriots, September 7, 2017, in order.

Nobody publishes coverage labels for this game. Claude charted it from drawings of every
player's path, snap to throw, before seeing what the model said. M is man, Z is zone and ?
is too short or too mixed to call. These are one reader's judgment, not official data.
"""

CHART = (
    "MMMM?MMMZMM?ZZMMMM"  # plays 0 to 17
    "MMMMMMMMMMZMZZMZZM"  # 18 to 35
    "Z???Z???MZMM?MMZM?"  # 36 to 53
    "MMM?MM?MMM?MMM?ZZZ"  # 54 to 71
    "ZMZZZZZ"  # 72 to 78
)
assert len(CHART) == 79
