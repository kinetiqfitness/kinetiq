"""SpinePose on keyframes only.

Why RTMPose directly instead of SpinePoseEstimator:
  In spinepose 2.1.0, SpinePoseEstimator.__init__ ALWAYS builds a person detector
  (RF-DETR or YOLOX), even when you pass boxes yourself. We already have the
  person box from MediaPipe, so we build only the pose model. Same weights,
  same pre/post-processing, no detector download, less memory.

Notes from reading spinepose 2.1.0 source (pin that version, we use its internals):
  * There is no .predict() method; the public call is estimator(image, bboxes).
  * Boxes are xyxy in pixels. RTMPose pads them x1.25 and fixes the aspect
    ratio itself, so pass a TIGHT box.
  * Images are fed as BGR, exactly as cv2.imread returns them (as in the model card).
  * Weights are downloaded on first use to ~/.cache/spinepose/hub (needs internet once).
  * Only ONNX files are used. Never torch.load the flagged .pth files from the HF repo.

Debug / index check (plan Step 6b):
  python cv/pose/spinepose_runner.py some_frame.jpg  -> writes some_frame_idx.jpg
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from core.config import SPINE_DRAW_CHAIN  # noqa: E402


def _model_url(mode: str, version: str) -> tuple[str, tuple[int, int]]:
    from spinepose import SpinePoseEstimator

    cfg = SpinePoseEstimator.MODE[mode]
    url = cfg["pose"]
    if "%s" in url:
        url = url % ("spinetrack" if version == "v1" else "simspine")
    return url, tuple(cfg["pose_input_size"])


class SpinePoseRunner:
    def __init__(self, mode: str = "small", version: str = "latest",
                 hardware_acceleration: bool = False, warmup: bool = True, **_):
        from spinepose.tools.pose_estimation import RTMPose

        url, input_size = _model_url(mode, version)
        self.model = RTMPose(url, model_input_size=input_size,
                             hardware_acceleration=hardware_acceleration)
        self.mode, self.version = mode, version
        if warmup:                       # the first call is always slow; keep it out of timings
            dummy = np.zeros((256, 192, 3), dtype=np.uint8)
            self.model(dummy, bboxes=[[0, 0, 192, 256]])

    def infer(self, images: list[np.ndarray], bboxes: list[list[float]]
              ) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
        """One person per image. Returns [(kps (37,2), scores (37,))] in each
        image's own pixel coordinates, plus total wall time in ms."""
        t0 = time.perf_counter()
        out = []
        for img, box in zip(images, bboxes):
            k, s = self.model(img, bboxes=[box])
            out.append((k[0].astype(np.float32), s[0].astype(np.float32)))
        return out, (time.perf_counter() - t0) * 1000.0


def bbox_from_mediapipe(kps: np.ndarray, vis_min: float = 0.5,
                        frame_wh: tuple[int, int] | None = None) -> list[float] | None:
    """Tight xyxy box around visible MediaPipe landmarks (full-frame pixels)."""
    if kps is None:
        return None
    vis = kps[:, 3] >= vis_min
    if vis.sum() < 8:
        return None
    pts = kps[vis, :2]
    x1, y1 = pts.min(axis=0)
    x2, y2 = pts.max(axis=0)
    if frame_wh is not None:
        w, h = frame_wh
        x1, y1 = max(0.0, x1), max(0.0, y1)
        x2, y2 = min(float(w - 1), x2), min(float(h - 1), y2)
    if x2 - x1 < 10 or y2 - y1 < 10:
        return None
    return [float(x1), float(y1), float(x2), float(y2)]


def draw_spine(img: np.ndarray, kps: np.ndarray, scores: np.ndarray | None = None,
               color=(255, 0, 255), min_score: float = 0.0) -> np.ndarray:
    pts = [tuple(int(round(v)) for v in kps[i]) for i in SPINE_DRAW_CHAIN]
    for a, b, ia, ib in zip(pts, pts[1:], SPINE_DRAW_CHAIN, SPINE_DRAW_CHAIN[1:]):
        if scores is None or (scores[ia] >= min_score and scores[ib] >= min_score):
            cv2.line(img, a, b, color, 2, cv2.LINE_AA)
    for p in pts:
        cv2.circle(img, p, 4, color, -1, cv2.LINE_AA)
    return img


def _debug_indices(image_path: str) -> None:
    """Draw every SpinePose keypoint with its index (plan Step 6b)."""
    img = cv2.imread(image_path)
    if img is None:
        raise SystemExit(f"cannot read {image_path}")
    runner = SpinePoseRunner(warmup=False)
    h, w = img.shape[:2]
    (k, s), ms = runner.infer([img], [[0, 0, w, h]])
    k, s = k[0], s[0]
    for i, (x, y) in enumerate(k):
        cv2.circle(img, (int(x), int(y)), 4, (0, 255, 255), -1)
        cv2.putText(img, str(i), (int(x) + 5, int(y) - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 255, 255), 1, cv2.LINE_AA)
    draw_spine(img, k)
    out = str(Path(image_path).with_name(Path(image_path).stem + "_idx.jpg"))
    cv2.imwrite(out, img)
    print(f"wrote {out}  ({ms:.0f} ms, whole image used as the box)")
    print("spine scores:", {i: round(float(s[i]), 2) for i in SPINE_DRAW_CHAIN})


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("usage: python cv/pose/spinepose_runner.py <image.jpg>")
    _debug_indices(sys.argv[1])
