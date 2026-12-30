"""Finds people in a frame, on this computer, with the YOLOX detector (Apache 2.0)."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np

MODEL_FILE = Path(__file__).parent / "downloads" / "yolox_s.onnx"
MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.onnx"
SIZE = 640


def download_detector() -> None:
    MODEL_FILE.parent.mkdir(exist_ok=True)
    if not MODEL_FILE.exists():
        print("Downloading the player detector (36 MB)")
        urllib.request.urlretrieve(MODEL_URL, MODEL_FILE)


def keep_best(boxes: np.ndarray, scores: np.ndarray, overlap: float) -> np.ndarray:
    """Drop boxes that mostly cover a better-scoring one."""
    order, keep = scores.argsort()[::-1], []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        best, rest = order[0], order[1:]
        keep.append(best)
        low = np.maximum(boxes[best, :2], boxes[rest, :2])
        high = np.minimum(boxes[best, 2:], boxes[rest, 2:])
        shared = np.clip(high - low, 0, None).prod(1)
        # Measured against the smaller box, so half a player cut by a tile edge goes too.
        smaller = np.minimum(area[best], area[rest])
        union = area[best] + area[rest] - shared
        order = rest[(shared / union < overlap) & (shared / smaller < 0.88)]
    return np.array(keep, int)


class PlayerDetector:
    def __init__(self, path: Path = MODEL_FILE, threads: int = 3, minimum: float = 0.2):
        import onnxruntime

        options = onnxruntime.SessionOptions()
        options.intra_op_num_threads = threads
        self._session = onnxruntime.InferenceSession(
            str(path), options, providers=onnxruntime.get_available_providers()
        )
        self._input = self._session.get_inputs()[0].name
        self.minimum = minimum
        cells, strides = [], []
        for stride in (8, 16, 32):
            n = SIZE // stride
            y, x = np.mgrid[:n, :n]
            cells.append(np.stack([x.ravel(), y.ravel()], 1))
            strides.append(np.full((n * n, 1), stride))
        self._cells, self._strides = np.concatenate(cells), np.concatenate(strides)

    def find(self, frame: np.ndarray) -> np.ndarray:
        """frame is BGR. Returns rows of x1, y1, x2, y2, score.

        Wide frames are read as overlapping square tiles, since players are small.
        """
        height, width = frame.shape[:2]
        tiles = max(1, round(width / height + 0.2))
        starts = np.linspace(0, max(0, width - height), tiles).round().astype(int)
        found = [self._tile(frame[:, x : x + height], x) for x in starts]
        rows = np.concatenate(found)
        if not len(rows):
            return rows
        return rows[keep_best(rows[:, :4], rows[:, 4], 0.6)]

    def _tile(self, tile: np.ndarray, left: int) -> np.ndarray:
        import cv2

        height, width = tile.shape[:2]
        scale = SIZE / max(height, width)
        small = cv2.resize(tile, (round(width * scale), round(height * scale)))
        square = np.full((SIZE, SIZE, 3), 114, np.float32)
        square[: small.shape[0], : small.shape[1]] = small
        out = self._session.run(None, {self._input: square.transpose(2, 0, 1)[None]})[0][0]
        score = out[:, 4] * out[:, 5]  # class 0 is "person"
        good = score > self.minimum
        center = (out[good, :2] + self._cells[good]) * self._strides[good]
        size = np.exp(out[good, 2:4]) * self._strides[good]
        boxes = np.c_[center - size / 2, center + size / 2] / scale
        boxes[:, [0, 2]] += left
        rows = np.c_[boxes, score[good]]
        shape = (boxes[:, 3] - boxes[:, 1]) / np.maximum(boxes[:, 2] - boxes[:, 0], 1)
        return rows[(shape > 0.55) & (shape < 5)]
