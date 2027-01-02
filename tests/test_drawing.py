"""What is drawn over the video: routes and coverage before the snap, only boxes, names and
the word for the coverage after it.

python tests/test_drawing.py
"""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, ".")
from types import SimpleNamespace  # noqa: E402

import numpy as np  # noqa: E402
from PySide6.QtCore import QPoint  # noqa: E402
from PySide6.QtGui import QImage, QPainter  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from coordinator.overlay import BoxLayer  # noqa: E402
from coordinator.screen import Region  # noqa: E402
from coordinator.watch import Shown, ShownPlayer  # noqa: E402

app = QApplication([])
WIDTH, HEIGHT = 640, 360


def picture(phase: str, lines: bool, words="MAN 80%, likeliest Cover 1", chosen=False):
    receiver = ShownPlayer(1, (0.2, 0.5, 0.25, 0.7), (0, 0), 0, "Tee Higgins", [], (0, 0))
    defender = ShownPlayer(2, (0.2, 0.2, 0.25, 0.4), (0, 0), 1, "", [], (0, 0))
    receiver.target, receiver.chosen, receiver.why = 0.4, chosen, "4 yd open, 8 deep"
    shown = Shown(float("inf"), [receiver, defender], phase, coverage=words)
    if lines:
        receiver.route, receiver.route_name = [(0.22, 0.7), (0.3, 0.4), (0.6, 0.3)], "slant"
        shown.call = ["Likely pass, 60%: mesh", "Or stick or smash"]
        receiver.other = [(0.22, 0.7), (0.3, 0.4), (0.3, 0.1)]
        defender.ends = [(0.22, 0.4), (0.5, 0.35)]
        shown.guards, shown.zones = {2: 1}, {2: [(0.6, 0.6), (0.8, 0.6), (0.7, 0.9)]}
    layer = BoxLayer(SimpleNamespace(shown=shown), Region(0, 0, WIDTH, HEIGHT))
    image = QImage(WIDTH, HEIGHT, QImage.Format_RGB32)
    image.fill(0)
    painter = QPainter(image)
    layer.render(painter, QPoint(0, 0))
    painter.end()
    return np.frombuffer(image.constBits(), np.uint8).reshape(HEIGHT, WIDTH, 4).copy()


assert (picture("set", True) != picture("set", False)).any()
for phase in ("live", "waiting"):
    assert (picture(phase, True) == picture(phase, False)).all(), phase
assert (picture("live", True) != picture("live", True, "")).any()
marked = (picture("live", True, chosen=True) != picture("live", True)).any(2)
assert marked[252:280, 110:180].mean() > 0.3  # the ring on the grass, and how open they are
assert (picture("live", True, chosen=True) == picture("live", False, chosen=True)).all()
print("drawing: lines and zones before the snap only, then the target and the coverage")
