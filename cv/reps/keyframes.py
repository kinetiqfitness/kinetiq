"""Ring buffer of recent frames, so the bottom of a rep can be fetched after the
state machine confirms it (a few frames late)."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class BufferedFrame:
    idx: int
    t: float
    image: np.ndarray       # BGR, downscaled to at most max_height_px
    scale: float            # image_px = full_frame_px * scale


def downscale(bgr: np.ndarray, max_h: int) -> tuple[np.ndarray, float]:
    h = bgr.shape[0]
    if h <= max_h:
        return bgr, 1.0
    s = max_h / h
    return cv2.resize(bgr, (int(round(bgr.shape[1] * s)), max_h), interpolation=cv2.INTER_AREA), s


class KeyframeBuffer:
    def __init__(self, fps: float, buffer_s: float = 3.0, max_height_px: int = 720):
        self.max_h = int(max_height_px)
        self.buf: deque[BufferedFrame] = deque(maxlen=max(int(buffer_s * fps), 8))

    def push(self, idx: int, t: float, bgr: np.ndarray) -> BufferedFrame:
        img, s = downscale(bgr, self.max_h)
        bf = BufferedFrame(idx, t, img, s)
        self.buf.append(bf)
        return bf

    def window(self, center_idx: int, half: int = 2) -> list[BufferedFrame]:
        """Frames center-half .. center+half that are still in the buffer.
        If center+half has not arrived yet, returns what exists."""
        lo, hi = center_idx - half, center_idx + half
        return [f for f in self.buf if lo <= f.idx <= hi]
