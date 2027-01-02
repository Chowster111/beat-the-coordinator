"""Reading the field: a drawn field seen from known cameras, and telling officials apart.

python tests/test_field.py
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from coordinator.field_lines import find_camera, find_marks  # noqa: E402
from coordinator.track import FieldEdge, looks_official  # noqa: E402


def draw(height: float, away: float, size: float, turn: float):
    """A field from a camera so many yards up and away, size pixels to a yard in the middle of
    the picture. turn is the way downfield. Returns the picture and a function to place points."""
    import cv2

    width, tall = 1280, 720
    slope, slant = 1 / height, height / away
    picture = np.full((tall, width, 3), (50, 110, 50), np.uint8)

    def place(down, across):
        x = down * np.cos(turn) - across * np.sin(turn)
        depth = down * np.sin(turn) + across * np.cos(turn)
        scale = 1 / (1 / size - depth * slope * slant / size)
        return width / 2 + x * scale, tall / 2 + (scale - size) / slope

    def line(a, b, thick):
        ends = [tuple(int(round(v)) for v in place(*p)) for p in (a, b)]
        cv2.line(picture, *ends, (235, 235, 235), thick, cv2.LINE_AA)

    for yard in range(-15, 16):
        if yard % 5 == 0:
            line((yard, -14), (yard, 14), 3)
        else:
            for row in (-3, 3):  # the hash marks
                line((yard, row - 0.33), (yard, row + 0.33), 2)
    return picture, place


def test_cameras():
    for name, height, away, size, turn in (
        ("sideline", 20, 60, 38, 0.0),
        ("behind", 22, 70, 42, 1.55),
        ("diagonal", 25, 75, 42, 0.8),
    ):
        picture, _ = draw(height, away, size, turn)
        lines, dashes = find_marks(picture, np.zeros((0, 4)))
        found = find_camera(lines, dashes, 1.1 * size, 1 / height, 360, 640)
        assert found is not None, name
        yard, slope, slant, way = found
        off = abs(np.angle(np.exp(2j * (way - turn)))) / 2
        print(f"{name}: a yard is {yard:.0f} pixels (truth {size}), direction off by {off:.2f}")
        assert abs(yard / size - 1) < 0.15 and off < 0.1, name
    nothing = find_marks(np.full((720, 1280, 3), (50, 110, 50), np.uint8), np.zeros((0, 4)))
    assert find_camera(*nothing, 40, 0.05, 360, 640) is None


def test_officials():
    stripes = np.array([[230, 230, 230], [25, 25, 25]] * 50)
    black, white = np.full((100, 3), 25), np.full((100, 3), 225)
    navy = np.tile([90, 40, 30], (100, 1))  # blue, green, red
    assert looks_official(stripes, black)
    assert not looks_official(white, white)
    assert not looks_official(white, navy)
    assert not looks_official(black, black)


def test_sideline():
    import cv2

    picture = np.full((720, 1280, 3), (50, 110, 50), np.uint8)
    cv2.line(picture, (0, 110), (1279, 90), (235, 235, 235), 16)
    feet = [(150 + 110 * i, 420 + 40 * (i % 4)) for i in range(10)] + [(300, 80), (700, 65)]
    boxes = np.array([[x - 15, y - 80, x + 15, y, 0.9] for x, y in feet], float)
    inside = FieldEdge().inside(picture, boxes, np.zeros(2), 0.0)
    assert inside.tolist() == [True] * 10 + [False] * 2


if __name__ == "__main__":
    test_cameras()
    test_officials()
    test_sideline()
    print("field: cameras, officials and the sideline are read right")
