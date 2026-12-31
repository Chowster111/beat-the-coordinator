"""The floating window: predictions, player boxes and names drawn over any video."""

from __future__ import annotations

import ctypes
import math
import sys
import time
import webbrowser
from typing import Callable, Optional

from PySide6.QtCore import QPointF, QRect, QRectF, Qt, QTimer
from PySide6.QtGui import QColor, QCursor, QFont, QFontMetricsF, QPainter, QPen, QPolygonF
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

from .models import CALLS
from .screen import Region
from .watch import ShownPlayer, Watcher

COLORS = (QColor("#ffd166"), QColor("#5cc8ff"))  # the lighter jerseys, the darker jerseys
UNSURE = QColor("#d7dde3")
ROUTE = QColor("#f4f7fa")
TARGET = QColor("#ff5fa2")  # the player most likely to get the ball
BALL = QColor("#ff8c2e")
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

    def paintEvent(self, _):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing)
        shown = self.watcher.shown
        # Boxes are a fraction of a second old, so slide them along at each player's speed.
        age = min(0.8, max(0.0, time.monotonic() - shown.at))
        mouse = self.mapFromGlobal(QCursor.pos())
        expanded = None
        for player in shown.players:
            box = self._rect(player, age)
            color = COLORS[player.group] if player.group in (0, 1) else UNSURE
            if self.show_paths and len(player.route) > 1:
                self._route(painter, player, box)
            elif self.show_paths and player.ends:
                self._path(painter, player, box, color)
            painter.setBrush(Qt.NoBrush)
            painter.setPen(QPen(color, 1.6))
            painter.drawRect(box)
            if player.chosen:
                self._target_box(painter, box)
            text, tint = self._words(player), TARGET if player.chosen else color
            label = self._label(painter, text, box, tint) if text else box
            if player.id == self.pinned or (
                player.card and (box.contains(mouse) or label.contains(mouse))
            ):
                expanded = player, box, color
        if self.show_paths and len(shown.ball) > 1:
            self._ball(painter, shown.ball)
        if expanded:
            self._card(painter, *expanded)

    def _rect(self, player: ShownPlayer, age: float) -> QRectF:
        w, h = self.width(), self.height()
        x1, y1, x2, y2 = player.box
        dx, dy = player.velocity[0] * age, player.velocity[1] * age
        return QRectF((x1 + dx) * w, (y1 + dy) * h, (x2 - x1) * w, (y2 - y1) * h)

    def _words(self, player: ShownPlayer) -> str:
        parts = [player.label] if player.label else []
        if self.show_paths and player.target is not None:
            if player.chosen or player.target >= 0.1:
                parts.append(f"{player.target:.0%}")
            if player.route_name:
                parts.append(player.route_name)
        return " ".join(parts)

    def _route(self, painter: QPainter, player: ShownPlayer, box: QRectF) -> None:
        """Where a receiver is likely to run from here, and the runner-up as a faint line."""
        w, h = self.width(), self.height()
        x0, y0 = player.route[0]
        start = QPointF(box.center().x(), box.bottom())
        for points, main in ((player.other_route, False), (player.route, True)):
            if len(points) < 2:
                continue
            line = QPolygonF([start + QPointF((x - x0) * w, (y - y0) * h) for x, y in points])
            tint = QColor(TARGET if player.chosen else ROUTE)
            tint.setAlpha(235 if main else 110)
            wide = (3.4 if player.chosen else 2.2) if main else 1.4
            dark = QPen(QColor(0, 0, 0, 90), wide + 2, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
            pen = QPen(tint, wide, Qt.SolidLine if main else Qt.DashLine, Qt.RoundCap)
            pen.setJoinStyle(Qt.RoundJoin)
            painter.setBrush(Qt.NoBrush)
            if main:
                painter.setPen(dark)
                painter.drawPolyline(line)
            painter.setPen(pen)
            painter.drawPolyline(line)
            tip, back = line[-1], line[max(0, len(line) - 6)]
            way = tip - back
            length = math.hypot(way.x(), way.y())
            if main and length > 4:
                way = way / length
                side = QPointF(-way.y(), way.x())
                painter.setPen(Qt.NoPen)
                painter.setBrush(tint)
                reach = 9 if player.chosen else 7
                painter.drawPolygon(QPolygonF([tip + way * reach, tip + side * 5, tip - side * 5]))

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

    def _ball(self, painter: QPainter, ball: list[tuple[float, float, bool]]) -> None:
        """The ball's path. Solid where it was seen, dotted where it is only assumed."""
        w, h = self.width(), self.height()
        points = [QPointF(x * w, y * h) for x, y, _ in ball]
        for a, b, before, after in zip(points, points[1:], ball, ball[1:]):
            seen = before[2] and after[2]
            painter.setPen(QPen(BALL, 3 if seen else 2, Qt.SolidLine if seen else Qt.DotLine))
            painter.drawLine(a, b)
        painter.setPen(QPen(QColor(40, 20, 5), 1.5))
        painter.setBrush(BALL)
        painter.drawEllipse(points[-1], 5, 4)

    def _path(self, painter: QPainter, player: ShownPlayer, box: QRectF, color: QColor) -> None:
        w, h = self.width(), self.height()
        points = [QPointF(box.center().x(), box.bottom())]
        points += [QPointF(x * w, y * h) for x, y in player.ends]
        moved = points[-1] - points[0]
        if moved.manhattanLength() < box.height() * 0.35:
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

    def _label(self, painter: QPainter, text: str, box: QRectF, color: QColor) -> QRectF:
        font = QFont(self.font().family())
        font.setPixelSize(12)
        font.setBold(True)
        painter.setFont(font)
        width = QFontMetricsF(font).horizontalAdvance(text) + 8
        rect = QRectF(box.center().x() - width / 2, box.top() - 17, width, 15)
        painter.setPen(Qt.NoPen)
        painter.setBrush(color)
        painter.drawRect(rect)
        painter.setPen(QColor("#111417"))
        painter.drawText(rect, Qt.AlignCenter, text)
        return rect

    def _card(self, painter: QPainter, player: ShownPlayer, box: QRectF, color: QColor) -> None:
        lines = player.card or [player.label or "Name not read yet"]
        font = QFont(self.font().family())
        font.setPixelSize(13)
        bold = QFont(font)
        bold.setBold(True)
        width = max(QFontMetricsF(bold).horizontalAdvance(line) for line in lines) + 22
        height = 19 * len(lines) + 14
        left = box.right() + 8 if box.right() + 8 + width < self.width() else box.left() - 8 - width
        top = min(max(4.0, box.top()), max(4.0, self.height() - height - 4))
        rect = QRectF(max(4.0, left), top, width, height)
        painter.setPen(QPen(color, 1))
        painter.setBrush(QColor(21, 25, 30, 238))
        painter.drawRect(rect)
        for i, line in enumerate(lines):
            painter.setFont(font if i else bold)
            painter.setPen(QColor("#e8ecef") if i else color)
            painter.drawText(QPointF(rect.left() + 11, rect.top() + 21 + 19 * i), line)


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
        self.players.setFixedHeight(130)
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
        rows = [(p.id, p.card[0]) for p in watcher.shown.players if p.card]
        if rows != self._rows:
            self._rows = rows
            self.players.clear()
            for number, text in rows:
                item = QListWidgetItem(text)
                item.setData(Qt.UserRole, number)
                self.players.addItem(item)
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
