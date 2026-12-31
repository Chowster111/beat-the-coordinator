"""Plays a film in a real window on a virtual screen, and runs the whole app over it the way
`python -m coordinator watch` does, with the free local reader.

    xvfb-run -s "-screen 0 1700x760x24" python tests/test_screen.py
"""

import argparse
import subprocess
import sys
import time

sys.path.insert(0, ".")
from PySide6.QtCore import QTimer  # noqa: E402

from coordinator import __main__ as cli  # noqa: E402
from coordinator import overlay  # noqa: E402
from coordinator.screen import Region  # noqa: E402

windows = [subprocess.Popen(["xcompmgr"])]
player = "ffplay -loglevel error -noborder -left 0 -top 0 -loop 0 data/f_tv.mp4"
windows.append(subprocess.Popen(player.split()))
seen = {}


class Scripted(overlay.Overlay):
    """The real overlay, with the area chosen by the test instead of the mouse."""

    def choose(self):
        self.use(Region(0, 0, 1280, 620))
        QTimer.singleShot(14_000, self.finish)

    def finish(self):
        import mss
        import mss.tools

        with mss.MSS() as screen:
            shot = screen.grab(screen.monitors[0])
        mss.tools.to_png(shot.rgb, shot.size, output="data/screen.png")
        seen.update(count=len(self.watcher.shown.players), status=self.watcher.status)
        self.quit()


overlay.Overlay = Scripted
time.sleep(2)
try:
    cli.run_overlay(
        argparse.Namespace(
            team=None, mute=True, port=8793, budget=1, reader="local", show_in_recordings=True
        )
    )
finally:
    for window in windows:
        window.terminate()
print(f"screen: following {seen['count']} people in a real window. {seen['status']}")
assert seen["count"] >= 8
