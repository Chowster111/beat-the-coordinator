"""Where pictures and sound come from: part of the screen, or a video file."""

from __future__ import annotations

import sys
import threading
import time
from dataclasses import dataclass
from typing import Callable, Optional, Protocol

import numpy as np

SAMPLE_RATE = 16_000


@dataclass
class Region:
    """Part of the screen, in the units the window system uses."""

    left: int
    top: int
    width: int
    height: int


class PictureSource(Protocol):
    def grab(self) -> Optional[tuple[np.ndarray, float]]:
        """The current picture as BGR and its time in seconds, or None when finished."""


class ScreenSource:
    def __init__(self, region: Region, pixel_ratio: float = 1.0):
        self.region = region
        # Windows and Linux capture in real pixels. macOS takes points, like the window system.
        self._ratio = 1.0 if sys.platform == "darwin" else pixel_ratio
        self._local = threading.local()  # screen handles belong to the thread that made them

    def grab(self) -> tuple[np.ndarray, float]:
        import mss

        if not hasattr(self._local, "screen"):
            self._local.screen = mss.MSS()
        r, k = self.region, self._ratio
        area = dict(
            left=int(r.left * k),
            top=int(r.top * k),
            width=int(r.width * k),
            height=int(r.height * k),
        )
        picture = np.asarray(self._local.screen.grab(area))[:, :, :3]
        return np.ascontiguousarray(picture), time.monotonic()


class FileSource:
    """Plays a video file at normal speed, skipping frames when the computer falls behind."""

    def __init__(self, path: str, speed: float = 1.0):
        import cv2

        self._film = cv2.VideoCapture(path)
        if not self._film.isOpened():
            raise ValueError(f"Can't open the video {path}")
        self._rate = self._film.get(cv2.CAP_PROP_FPS) or 30.0
        self._speed, self._shown, self._began = speed, -1, None

    def grab(self) -> Optional[tuple[np.ndarray, float]]:
        now = time.monotonic()
        self._began = self._began or now
        due = int((now - self._began) * self._speed * self._rate)
        while self._shown < due - 1:
            if not self._film.grab():
                return None
            self._shown += 1
        ok, frame = self._film.read()
        self._shown += 1
        return (frame, self._shown / self._rate) if ok else None


class SystemSound:
    """Sends whatever the computer is playing to a listener, as 16-bit samples."""

    def __init__(self, on_samples: Callable[[bytes], None]):
        self.problem = ""
        self._on_samples = on_samples
        self._stop = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()

    def _run(self) -> None:
        try:
            import soundcard

            speaker = soundcard.default_speaker()
            inputs = soundcard.all_microphones(include_loopback=True)
            loops = [m for m in inputs if getattr(m, "isloopback", False)]
            loops += [m for m in inputs if "blackhole" in m.name.lower()]  # macOS has no loopback
            match = [m for m in loops if speaker.name in m.name] or loops
            if not match:
                self.problem = "No way to hear this computer's own sound. See the README."
                return
            size = SAMPLE_RATE // 4
            with match[0].recorder(samplerate=SAMPLE_RATE, channels=1) as recorder:
                while not self._stop.is_set():
                    samples = recorder.record(numframes=size)[:, 0]
                    self._on_samples((samples.clip(-1, 1) * 32767).astype(np.int16).tobytes())
        except Exception as error:  # sound is optional, so report it and carry on
            self.problem = f"Can't hear this computer's sound ({type(error).__name__})"


class PlayClock:
    """Works out when teams are set, when the ball is snapped and when the play is over,
    from how fast the tracked players are moving."""

    def __init__(self):
        self.phase = "waiting"  # waiting, set or live
        self._since: Optional[float] = None
        self._snapped = 0.0

    def update(self, speeds: np.ndarray, now: float, cut: bool = False) -> Optional[str]:
        """speeds are in yards a second. Returns "set", "snap" or "over" when that happens."""
        if cut or len(speeds) < 10:
            was, self.phase, self._since = self.phase, "waiting", None
            return "over" if was == "live" and now - self._snapped > 1.5 else None
        moving = float((speeds > 1.8).mean())
        if self.phase == "waiting":
            if self._held(moving < 0.2, now, 0.8):
                self.phase = "set"
                return "set"
        elif self.phase == "set":
            # Speeds are averaged over half a second, so don't wait for anyone's full speed.
            if self._held(float((speeds > 1.2).mean()) > 0.33, now, 0.1):
                self.phase, self._snapped = "live", now
                return "snap"
        elif self._held(moving < 0.2, now, 1.0) or now - self._snapped > 14:
            self.phase, self._since = "waiting", None
            return "over"
        return None

    def _held(self, condition: bool, now: float, seconds: float) -> bool:
        if not condition:
            self._since = None
        elif self._since is None:
            self._since = now
        done = self._since is not None and now - self._since >= seconds
        if done:
            self._since = None
        return done
