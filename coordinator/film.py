"""Draws the overlay onto a video file. Slower than live, so it can read every jersey."""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .brain import Brain
from .game import Game, Setting
from .local import FreeWatcher
from .models import Situation

READS = 8  # jerseys to read per frame while the teams are set


class Frames:
    """A video file one frame at a time, however long each one takes."""

    def __init__(self, path: str, every: int = 1):
        import cv2

        self._video, self._every, self._count = cv2.VideoCapture(path), every, 0
        self.rate = self._video.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame: Optional[np.ndarray] = None

    def grab(self) -> Optional[tuple[np.ndarray, float]]:
        for _ in range(self._every):
            good, self.frame = self._video.read()
            if not good:
                return None
            self._count += 1
        return self.frame, (self._count - 1) / self.rate


def draw_over(
    brain: Brain,
    video: str,
    out: str,
    offense: Optional[str] = None,
    defense: Optional[str] = None,
    every: int = 1,
    open_name: Optional[str] = None,
) -> FreeWatcher:
    import cv2

    if not os.environ.get("DISPLAY") and os.name == "posix":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPoint
    from PySide6.QtGui import QImage, QPainter
    from PySide6.QtWidgets import QApplication

    from .overlay import BoxLayer
    from .screen import Region

    app = QApplication.instance() or QApplication([])
    source = Frames(video, every)
    watcher = FreeWatcher(brain, source)
    if offense and defense:
        watcher.game = Game(brain, Setting(home=defense, away=offense))
        watcher.game.set_pending(Situation(offense, defense, 1, 10, 60, 1, "15:00"), True)
        watcher.auto_read = False
    can_read = not (problem := watcher._jerseys.problem())
    if problem:
        print(problem)
    writer, layer = None, None
    while watcher.step():
        frame = source.frame
        height, width = frame.shape[:2]
        if can_read and watcher.shown.phase == "set":
            for _ in range(READS):
                watcher.read_one_jersey()
        if writer is None:
            layer = BoxLayer(watcher, Region(0, 0, width, height))
            code = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out, code, source.rate / every, (width, height))
        if open_name:
            named = [p.id for p in watcher.shown.players if p.card and open_name in p.card.title]
            layer.pinned = named[0] if named else None
        watcher.shown.at = float("inf")  # the boxes belong to exactly this frame
        picture = QImage(frame.copy().data, width, height, 3 * width, QImage.Format_BGR888).copy()
        painter = QPainter(picture)
        layer.render(painter, QPoint(0, 0))
        painter.end()
        flat = np.frombuffer(picture.constBits(), np.uint8)
        writer.write(
            flat.reshape(height, picture.bytesPerLine())[:, : 3 * width].reshape(frame.shape)
        )
    if writer is None:
        raise SystemExit(f"Can't read {video}")
    writer.release()
    app.processEvents()
    print(f"Wrote {out}")
    return watcher
