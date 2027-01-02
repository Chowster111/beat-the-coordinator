"""The floating window: predictions, player boxes and names drawn over any video."""

from __future__ import annotations

import ctypes
import math
import sys
import time
import webbrowser
from typing import Callable, Optional

import numpy as np
from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetricsF, QPainter
from PySide6.QtGui import QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import (
    QApplication,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from .cards import Card
from .models import CALLS
from .screen import Region
from .watch import ShownPlayer, Watcher

COLORS = (QColor("#ffd166"), QColor("#5cc8ff"))  # the lighter jerseys, the darker jerseys
UNSURE = QColor("#d7dde3")
ROUTE = QColor("#f4f7fa")
FAINT = QColor(205, 215, 225, 190)  # the second likeliest route
TARGET = QColor("#ff5fa2")  # the player most likely to get the ball
MAN, ZONE = QColor("#ffb066"), QColor("#8fd0ff")
INK = QColor("#e8ecef")
OPEN_AFTER = 0.8  # seconds of pointing at a player before the whole card opens
GLIDE = 0.1  # seconds for a box to make most of a move
ON_TOP = Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint | Qt.Tool
STYLE = """
QWidget#panel { background: #15191e; }
QLabel { color: #e8ecef; font-size: 13px; }
QLabel#call { font-size: 20px; font-weight: 600; }
QLabel#quiet { color: #a3adb7; font-size: 12px; }
QPushButton { color: #e8ecef; background: #2a3138; border: 0; border-radius: 4px; padding: 6px 9px; }
QPushButton:hover { background: #38424b; }
QListWidget { color: #e8ecef; background: #1c2127; border: 0; font-size: 12px; }
QListWidget::item:selected { background: #38424b; }
"""


def leave_out_of_captures(window: QWidget) -> bool:
    """Keep a window out of screen captures, so the app doesn't read its own drawing.

    The same setting hides it from recordings and screen shares. Returns False where the
    system has no such setting.
    """
    try:
        if sys.platform == "win32":
            return bool(ctypes.windll.user32.SetWindowDisplayAffinity(int(window.winId()), 0x11))
        if sys.platform == "darwin":
            import objc

            objc.objc_object(c_void_p=int(window.winId())).window().setSharingType_(0)
            return True
    except Exception:
        pass
    return False


class RegionPicker(QWidget):
    """Drag a rectangle over the video. Escape cancels."""

    def __init__(self, on_done: Callable[[Optional[Region]], None]):
        super().__init__(None, ON_TOP)
        self._on_done = on_done
        self._start = self._end = None
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setCursor(Qt.CrossCursor)
        whole = QRect()
        for screen in QApplication.screens():
            whole = whole.united(screen.geometry())
        self.setGeometry(whole)

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(0, 0, 0, 110))
        painter.setPen(QColor("white"))
        painter.setFont(QFont(self.font().family(), 18))
        painter.drawText(self.rect(), Qt.AlignCenter, "Drag a box around the video")
        if self._start:
            box = QRect(self._start, self._end).normalized()
            painter.setCompositionMode(QPainter.CompositionMode_Source)
            painter.fillRect(box, QColor(0, 0, 0, 1))
            painter.setPen(QPen(COLORS[0], 2))
            painter.drawRect(box)

    def mousePressEvent(self, event):
        self._start = self._end = event.position().toPoint()

    def mouseMoveEvent(self, event):
        self._end = event.position().toPoint()
        self.update()

    def mouseReleaseEvent(self, event):
        box = QRect(self._start, event.position().toPoint()).normalized()
        corner = self.mapToGlobal(box.topLeft())
        big = box.width() > 200 and box.height() > 110
        self._finish(Region(corner.x(), corner.y(), box.width(), box.height()) if big else None)

    def keyPressEvent(self, event):
        if event.key() == Qt.Key_Escape:
            self._finish(None)

    def _finish(self, region: Optional[Region]) -> None:
        self.close()
        self._on_done(region)


class BoxLayer(QWidget):
    """A see-through sheet over the video. Clicks pass through to the player below."""

    def __init__(self, watcher: Watcher, region: Region):
        super().__init__(None, ON_TOP | Qt.WindowTransparentForInput)
        self.setAttribute(Qt.WA_TranslucentBackground)
        self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.setGeometry(region.left, region.top, region.width, region.height)
        self.watcher = watcher
        self.pinned: Optional[int] = None  # box id expanded from the panel's list
        self.show_paths = True
        self._pointed: tuple[Optional[int], float] = None, 0.0  # box under the mouse, since when
        self._eased: dict[int, tuple[np.ndarray, np.ndarray]] = {}  # last drawn box and route
        self._drawn_at = 0.0
        self._corner: tuple[Optional[int], bool] = None, False  # open card: whose, on the right

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        shown = self.watcher.shown
        # Boxes are a fraction of a second old, so slide them along at each player's speed.
        age = min(0.8, max(0.0, time.monotonic() - shown.at))
        mouse = self.mapFromGlobal(QCursor.pos())
        # Lines and zones are for reading the play before the snap. After it they are in the way.
        drawing = self.show_paths and shown.phase == "set"
        if drawing:
            self._coverage(painter, shown, age)
        expanded, pointed = None, None
        now = time.monotonic()
        passed, self._drawn_at = now - self._drawn_at, now
        for player in shown.players:
            box = self._ease(player, self._rect(player, age), passed)
            color = COLORS[player.group] if player.group in (0, 1) else UNSURE
            if drawing and len(player.route) > 1:
                self._route(painter, player, box)
            elif drawing and player.ends:
                self._path(painter, player, box, color)
            started = shown.phase == "live" and player.chosen
            if started:
                self._spotlight(painter, box)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(color, 1.6))
            painter.drawRect(box)
            if player.chosen:
                self._target_box(painter, box)
            if started and player.why:
                self._label(painter, player.why, box, TARGET, below=True)
            text, tint = self._words(player), TARGET if player.chosen else color
            label = self._label(painter, text, box, tint) if text else box
            if player.id == self.pinned or (
                player.card and (box.contains(mouse) or label.contains(mouse))
            ):
                expanded = player, box, color
                pointed = player.id
        if shown.coverage:
            self._call(painter, shown.coverage)
        if drawing and shown.call:
            self._play_call(painter, shown.call)
        if expanded:
            if pointed != self._pointed[0]:
                self._pointed = pointed, now
            opened = pointed == self.pinned or now - self._pointed[1] > OPEN_AFTER
            self._card(painter, *expanded, opened)
        else:
            self._pointed = None, now

    def _rect(self, player: ShownPlayer, age: float) -> QRectF:
        w, h = self.width(), self.height()
        x1, y1, x2, y2 = player.box
        dx, dy = player.velocity[0] * age, player.velocity[1] * age
        return QRectF((x1 + dx) * w, (y1 + dy) * h, (x2 - x1) * w, (y2 - y1) * h)

    def _ease(self, player: ShownPlayer, box: QRectF, passed: float) -> QRectF:
        """Glide to a new box and route instead of jumping. New ones come only a few times a
        second on a slow computer. A film is drawn frame by frame, so there it changes nothing."""
        if self.watcher.shown.at == float("inf"):
            return box
        to = np.array([box.x(), box.y(), box.width(), box.height()])
        route = np.array(player.route)
        old = self._eased.get(player.id)
        part = 1 - math.exp(-passed / GLIDE)
        if old is not None and passed < 0.5 and np.abs(old[0] - to)[:2].max() < box.height():
            to = old[0] + part * (to - old[0])
            if len(route) > 1 and old[1].shape == route.shape:
                shape, last = route - route[0], old[1] - old[1][0]
                route = route[0] + last + part * (shape - last)
        self._eased[player.id] = to, route
        if len(self._eased) > 200:
            here = {p.id for p in self.watcher.shown.players}
            self._eased = {i: e for i, e in self._eased.items() if i in here}
        return QRectF(*to)

    def _words(self, player: ShownPlayer) -> str:
        parts = [player.label] if player.label else []
        if self.show_paths and player.target is not None:
            if player.chosen or (player.target >= 0.1 and self.watcher.shown.phase == "set"):
                parts.append(f"{player.target:.0%}")
            if player.route_name == "run":
                parts.append("run")
        return " ".join(parts)

    def _route(self, painter: QPainter, player: ShownPlayer, box: QRectF) -> None:
        """Where a receiver is likely to run from here."""
        w, h = self.width(), self.height()
        eased = self._eased.get(player.id)
        route = player.route if eased is None or len(eased[1]) < 2 else eased[1]
        start = QPointF(box.center().x(), box.bottom())
        tint = QColor(TARGET if player.chosen else ROUTE)
        for points, name, chance, color, wide in (
            (player.other, player.other_name, player.other_chance, FAINT, 1.4),
            (route, player.route_name, player.route_chance, tint, 3.4 if player.chosen else 2.4),
        ):
            if len(points) < 2:
                continue
            x0, y0 = points[0]
            line = [start + QPointF((x - x0) * w, (y - y0) * h) for x, y in points]
            near = math.hypot(line[-1].x() - start.x(), line[-1].y() - start.y())
            if near > 0.3 * box.height():
                self._arrow(painter, line, color, wide)
            if name and name != "run":
                deep = f" at {player.depth}" if player.depth and points is route else ""
                self._tag(painter, line, f"{name}{deep}, {chance:.0%}", color)

    @staticmethod
    def _arrow(painter: QPainter, line: list[QPointF], color: QColor, wide: float) -> None:
        curve = QPainterPath(line[0])
        for a, b in zip(line[1:], line[2:]):  # bend through the points instead of joining them
            curve.quadTo(a, (a + b) / 2)
        curve.lineTo(line[-1])
        painter.setBrush(Qt.NoBrush)
        for ink, width in ((QColor(0, 0, 0, 90), wide + 2), (color, wide)):
            painter.setPen(QPen(ink, width, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
            painter.drawPath(curve)
        tip = line[-1]  # a route that stops has its last points in one spot
        back = next((p for p in reversed(line) if (tip - p).manhattanLength() > 8), line[0])
        way = tip - back
        length = math.hypot(way.x(), way.y())
        if length > 4:
            way = way / length
            side = QPointF(-way.y(), way.x())
            painter.setPen(Qt.NoPen)
            painter.setBrush(color)
            reach = 4 + 1.5 * wide
            painter.drawPolygon(QPolygonF([tip + way * reach, tip + side * 5, tip - side * 5]))

    def _tag(self, painter: QPainter, line: list[QPointF], text: str, color: QColor) -> None:
        """The route's name, just past the end of its line."""
        font = QFont(self.font().family())
        font.setPixelSize(12)
        font.setBold(color != FAINT)
        size = QFontMetricsF(font)
        wide, tip = size.horizontalAdvance(text), line[-1]
        right = tip.x() >= line[0].x()
        x = tip.x() + 10 if right else tip.x() - 10 - wide
        x = min(max(4.0, x), self.width() - wide - 4)
        y = min(max(14.0, tip.y() + 4), self.height() - 6.0)
        painter.setFont(font)
        painter.setPen(QColor(0, 0, 0, 190))
        for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            painter.drawText(QPointF(x + dx, y + dy), text)
        painter.setPen(color)
        painter.drawText(QPointF(x, y), text)

    def _coverage(self, painter: QPainter, shown, age: float) -> None:
        """Zones as shaded patches, man coverage as a dotted tie to the receiver."""
        w, h = self.width(), self.height()
        boxes = {p.id: p for p in shown.players}
        for i, outline in shown.zones.items():
            if i in boxes and boxes[i].group in (0, 1):
                tint = QColor(COLORS[boxes[i].group])
                tint.setAlpha(50)
                painter.setBrush(tint)
                tint.setAlpha(120)
                painter.setPen(QPen(tint, 1))
                painter.drawPolygon(QPolygonF([QPointF(x * w, y * h) for x, y in outline]))
        for defender, receiver in shown.guards.items():
            if defender in boxes and receiver in boxes and boxes[defender].group in (0, 1):
                a, b = (self._rect(boxes[i], age) for i in (defender, receiver))
                tint = QColor(COLORS[boxes[defender].group])
                tint.setAlpha(200)
                painter.setPen(QPen(tint, 1.8, Qt.DotLine, Qt.RoundCap))
                painter.drawLine(
                    QPointF(a.center().x(), a.bottom()), QPointF(b.center().x(), b.bottom())
                )

    def _call(self, painter: QPainter, words: str) -> None:
        """Man or zone, large enough to read at a glance. It stays up during the play."""
        side, rest = words.split(",", 1) if "," in words else ("", words)
        strong, plain = QFont(self.font().family()), QFont(self.font().family())
        strong.setPixelSize(20)
        strong.setBold(True)
        plain.setPixelSize(14)
        wide = QFontMetricsF(strong).horizontalAdvance(side) + 10 if side else 0
        rect = QRectF(8, self.height() - 46, 0, 38)
        rect.setWidth(wide + QFontMetricsF(plain).horizontalAdvance(rest.strip()) + 24)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(21, 25, 30, 225))
        painter.drawRoundedRect(rect, 4, 4)
        painter.setPen(MAN if side.startswith("MAN") else ZONE)
        painter.setFont(strong)
        painter.drawText(rect.adjusted(12, 0, 0, 0), Qt.AlignVCenter, side)
        painter.setPen(INK)
        painter.setFont(plain)
        painter.drawText(rect.adjusted(12 + wide, 0, 0, 0), Qt.AlignVCenter, rest.strip())

    def _play_call(self, painter: QPainter, lines: list[str]) -> None:
        """The likely play, and the past calls it rests on, above man or zone."""
        strong, plain = QFont(self.font().family()), QFont(self.font().family())
        strong.setPixelSize(18)
        strong.setBold(True)
        plain.setPixelSize(13)
        fonts = [strong] + [plain] * (len(lines) - 1)
        wide = max(QFontMetricsF(f).horizontalAdvance(t) for f, t in zip(fonts, lines)) + 24
        tall = 34 + 19 * (len(lines) - 1)
        rect = QRectF(8, self.height() - 52 - tall, wide, tall)
        painter.setPen(Qt.NoPen)
        painter.setBrush(QColor(21, 25, 30, 225))
        painter.drawRoundedRect(rect, 4, 4)
        y = rect.top() + 23
        for font, text in zip(fonts, lines):
            painter.setFont(font)
            painter.setPen(TARGET if font is strong else INK)
            painter.drawText(QPointF(rect.left() + 12, y), text)
            y += 19

    @staticmethod
    def _spotlight(painter: QPainter, box: QRectF) -> None:
        """A glow around the player and a ring on the grass, so the eye goes there first."""
        glow = QColor(TARGET)
        glow.setAlpha(70)
        painter.setPen(Qt.NoPen)
        painter.setBrush(glow)
        painter.drawRoundedRect(box.adjusted(-5, -5, 5, 5), 4, 4)
        wide = max(box.width(), 0.5 * box.height())
        glow.setAlpha(110)
        painter.setBrush(glow)
        painter.setPen(QPen(TARGET, 2.5))
        feet = QPointF(box.center().x(), box.bottom())
        painter.drawEllipse(feet, 1.1 * wide, 0.4 * wide)

    def _target_box(self, painter: QPainter, box: QRectF) -> None:
        """Corner brackets around the likely target, so it stands out without its color."""
        frame = box.adjusted(-5, -5, 5, 5)
        reach = min(frame.width(), frame.height()) * 0.35
        painter.setPen(QPen(TARGET, 3.2, Qt.SolidLine, Qt.RoundCap))
        for corner, sx, sy in (
            (frame.topLeft(), 1, 1),
            (frame.topRight(), -1, 1),
            (frame.bottomLeft(), 1, -1),
            (frame.bottomRight(), -1, -1),
        ):
            painter.drawLine(corner, corner + QPointF(sx * reach, 0))
            painter.drawLine(corner, corner + QPointF(0, sy * reach))

    def _path(self, painter: QPainter, player: ShownPlayer, box: QRectF, color: QColor) -> None:
        w, h = self.width(), self.height()
        points = [QPointF(box.center().x(), box.bottom())]
        points += [QPointF(x * w, y * h) for x, y in player.ends]
        moved = points[-1] - points[0]
        if moved.manhattanLength() < box.height() * 0.25:
            return  # standing still
        faint = QColor(color)
        if self.watcher.shown.passing is None:
            faint.setAlpha(45)
            painter.setPen(Qt.NoPen)
            painter.setBrush(faint)
            painter.drawEllipse(points[-1], player.spread[0] * w, player.spread[1] * h)
        faint.setAlpha(170)
        painter.setPen(QPen(faint, 1.8, Qt.SolidLine, Qt.RoundCap))
        painter.drawPolyline(points)

    def _label(self, painter, text: str, box: QRectF, color: QColor, below=False) -> QRectF:
        font = QFont(self.font().family())
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        width = QFontMetricsF(font).horizontalAdvance(text) + 8
        top = box.bottom() + 0.2 * box.height() if below else box.top() - 17
        rect = QRectF(box.center().x() - width / 2, top, width, 15)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRect(rect)
        painter.setPen(QColor("#111417"))
        painter.drawText(rect, Qt.AlignCenter, text)
        return rect

    def _card(self, painter, player: ShownPlayer, box: QRectF, color: QColor, opened: bool) -> None:
        """Two lines while pointing at someone. All of it once opened."""
        card = player.card or Card(player.label or "Name not read yet")
        plain, bold, small = (QFont(self.font().family()) for _ in range(3))
        plain.setPixelSize(13)
        bold.setPixelSize(14)
        bold.setBold(True)
        small.setPixelSize(11)
        small.setBold(True)
        # Each row: words, font, color, space above.
        rows = [(card.title, bold, color, 0)]
        if card.alert:
            rows.append((card.alert, plain, TARGET, 0))
        if opened:
            for heading, lines in card.sections:
                rows.append((heading, small, UNSURE, 7))
                rows += [(line, plain, INK, 0) for line in lines]
        else:
            rows += [(line, plain, INK, 0) for line in card.brief]
        width = max(QFontMetricsF(font).horizontalAdvance(text) for text, font, *_ in rows) + 24
        height = sum(18 + space for *_, space in rows) + 14
        left = box.right() + 8 if box.right() + 8 + width < self.width() else box.left() - 8 - width
        top = min(max(4.0, box.top()), max(4.0, self.height() - height - 4))
        if opened:  # in a top corner, over the crowd, so it doesn't chase the player around
            if self._corner[0] != player.id:
                self._corner = player.id, box.center().x() < self.width() / 2
            left, top = (self.width() - width - 8 if self._corner[1] else 8), 8
        rect = QRectF(max(4.0, left), top, width, height)
        painter.setPen(QPen(color, 1))
        painter.setBrush(QColor(21, 25, 30, 238))
        painter.drawRoundedRect(rect, 4, 4)
        y = rect.top() + 4
        for text, font, tint, space in rows:
            y += 18 + space
            painter.setFont(font)
            painter.setPen(tint)
            painter.drawText(QPointF(rect.left() + 12, y - 1), text)


class Panel(QWidget):
    """The small window with the prediction and the controls. Drag it anywhere."""

    def __init__(self, overlay: "Overlay"):
        super().__init__(None, ON_TOP)
        self.setObjectName("panel")
        self.setAttribute(Qt.WA_StyledBackground)
        self.setStyleSheet(STYLE)
        self.setWindowTitle("Beat the coordinator")
        self.setFixedWidth(330)
        self._overlay = overlay
        self._drag = None
        self._rows: list[tuple] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(14, 12, 14, 12)
        layout.setSpacing(5)

        def label(name=""):
            text = QLabel()
            text.setObjectName(name)
            text.setWordWrap(True)
            layout.addWidget(text)
            return text

        self.situation = label("quiet")
        self.predicted = label("call")
        self.optimal = label("call")
        self.chances = label()
        self.matchup = label()
        self.last_play = label()
        self.players = QListWidget()
        self.players.setFixedHeight(170)
        self.players.setWordWrap(True)
        self.players.setToolTip("Click a player to open their card, and again to close it")
        self.players.itemClicked.connect(self._pin)
        layout.addWidget(self.players)
        self.status = label("quiet")
        for row in (
            [("Choose area", overlay.choose), ("Read now", overlay.read), ("Pause", overlay.pause)],
            [
                ("Swap ball", overlay.swap),
                ("Paths", overlay.paths),
                ("3D view", overlay.open_page),
                ("Quit", overlay.quit),
            ],
        ):
            line = QHBoxLayout()
            for text, action in row:
                button = QPushButton(text)
                button.clicked.connect(lambda _=False, act=action: act())
                line.addWidget(button)
                if text == "Pause":
                    self.pause_button = button
            layout.addLayout(line)

    def mousePressEvent(self, event):
        self._drag = event.globalPosition().toPoint() - self.pos()

    def mouseMoveEvent(self, event):
        if self._drag is not None:
            self.move(event.globalPosition().toPoint() - self._drag)

    def mouseReleaseEvent(self, _):
        self._drag = None

    def _pin(self, item: QListWidgetItem) -> None:
        self._overlay.pin(item.data(Qt.UserRole))

    @staticmethod
    def _row(player: ShownPlayer) -> str:
        """Name, and what they have done so far. The part about this play changes too often."""
        card = player.card
        done = [line.split(": ", 1)[1] for line in card.brief if line.startswith(("Today", "Sea"))]
        name, position = card.title.split(", ")[:2] if ", " in card.title else (card.title, "")
        return "\n".join([f"{name}, {position}".rstrip(", "), *done])

    def refresh(self, watcher: Watcher) -> None:
        game = watcher.game
        p = game.prediction if game else None
        if p:
            s = p.situation
            place = f"{s.yards_to_goal} yards from the end zone"
            self.situation.setText(
                f"{s.offense} against {s.defense}, down {s.down}, {s.distance} to go, {place}"
            )
            self.predicted.setText(f"Predicted: {CALLS[p.predicted]}")
            self.optimal.setText(f"Best: {CALLS[p.optimal]}")
            ranked = sorted(range(len(CALLS)), key=lambda i: -p.chances[i])[:3]
            best = ", ".join(f"{CALLS[i].lower()} {p.chances[i]:.0%}" for i in ranked)
            gain = p.values[p.optimal] - p.values[p.predicted]
            worth = f"The best call is worth {gain:+.2f} points."
            if p.optimal == p.predicted:
                worth = "The likely call is also the best one."
            live = watcher.shown.passing if watcher.shown.phase == "live" else None
            passing = p.pass_chance if live is None else live
            now = "" if live is None else " now"
            self.chances.setText(f"Pass {passing:.0%}{now}. {best.capitalize()}. {worth}")
            pairs = [(r, d) for r, (d, how) in game.guards[s.offense].items() if how != "assumed"]
            self.matchup.setText("; ".join(f"{d} on {r}" for r, d in pairs[:3]))
        else:
            self.situation.setText("No formation read yet")
            self.predicted.setText("Predicted: waiting")
            self.optimal.setText("Best: waiting")
        self.last_play.setText(f"Last play: {watcher.last_play}" if watcher.last_play else "")
        for text in (self.chances, self.matchup, self.last_play):
            text.setVisible(bool(text.text()))
        cost = f", ${watcher.reader.dollars:.2f} spent" if watcher.reader else ""
        sound = self._overlay.sound_problem()
        count = len(watcher.shown.players)
        self.status.setText(f"{watcher.status}. Following {count} people{cost}. {sound}".strip())
        rows = [(p.id, self._row(p)) for p in watcher.shown.players if p.card]
        rows.sort(key=lambda row: row[1])
        if rows != self._rows:
            self._rows = rows
            self.players.clear()
            for number, text in rows:
                item = QListWidgetItem(text)
                item.setData(Qt.UserRole, number)
                self.players.addItem(item)
                item.setSelected(bool(self._overlay.layer) and number == self._overlay.layer.pinned)
        self.players.setVisible(bool(rows))
        self.layout().activate()
        self.setFixedHeight(self.layout().heightForWidth(self.width()))


class Overlay:
    """Owns the windows. make_watcher builds a Watcher for the chosen part of the screen."""

    def __init__(
        self,
        make_watcher: Callable[[Region, float], Watcher],
        page: str,
        show_in_recordings: bool = False,
        sound_problem: Callable[[], str] = lambda: "",
    ):
        self.app = QApplication.instance() or QApplication(sys.argv[:1])
        self.app.setQuitOnLastWindowClosed(False)
        self.watcher: Optional[Watcher] = None
        self.sound_problem = sound_problem
        self._make_watcher, self._page = make_watcher, page
        self._show_in_recordings = show_in_recordings
        self.layer: Optional[BoxLayer] = None
        self._picker: Optional[RegionPicker] = None
        self.panel = Panel(self)
        self.panel.move(30, 60)
        self.panel.show()
        self._protect(self.panel)
        self._frames, self._words = QTimer(), QTimer()
        self._frames.timeout.connect(lambda: self.layer and self.layer.update())
        self._words.timeout.connect(self._refresh)
        self._frames.start(33)
        self._words.start(300)

    def run(self) -> None:
        self.choose()
        self.app.exec()

    def _protect(self, window: QWidget) -> None:
        if not self._show_in_recordings:
            leave_out_of_captures(window)

    def _refresh(self) -> None:
        if self.watcher:
            self.panel.refresh(self.watcher)

    def choose(self) -> None:
        self._picker = RegionPicker(self.use)
        self._picker.show()
        self._picker.activateWindow()

    def use(self, region: Optional[Region]) -> None:
        if region is None:
            return
        self.close_layer()
        self.watcher = self._make_watcher(region, self.panel.devicePixelRatioF())
        self.layer = BoxLayer(self.watcher, region)
        self._move_panel_off(region)
        self.layer.show()
        self._protect(self.layer)
        self.watcher.start()

    def _move_panel_off(self, region: Region) -> None:
        """Put the panel beside the video when there is room."""
        screen = self.panel.screen().availableGeometry()
        right, width = region.left + region.width + 10, self.panel.width()
        if right + width <= screen.right():
            self.panel.move(right, max(screen.top(), region.top))
        elif region.left - 10 - width >= screen.left():
            self.panel.move(region.left - 10 - width, max(screen.top(), region.top))

    def close_layer(self) -> None:
        if self.watcher:
            self.watcher.stop()
        if self.layer:
            self.layer.close()
            self.layer = None

    def read(self) -> None:
        if self.watcher:
            self.watcher.read_formation()

    def pause(self) -> None:
        if self.watcher:
            self.watcher.paused = not self.watcher.paused
            self.panel.pause_button.setText("Resume" if self.watcher.paused else "Pause")
            self.layer.setVisible(not self.watcher.paused)

    def swap(self) -> None:
        if self.watcher and hasattr(self.watcher, "swap_offense"):
            self.watcher.swap_offense()

    def paths(self) -> None:
        if self.layer:
            self.layer.show_paths = not self.layer.show_paths

    def pin(self, number: int) -> None:
        if self.layer:
            self.layer.pinned = None if self.layer.pinned == number else number

    def open_page(self) -> None:
        webbrowser.open(self._page)

    def quit(self) -> None:
        self.close_layer()
        self.app.quit()
